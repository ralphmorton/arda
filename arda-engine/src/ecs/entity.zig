const std = @import("std");

// An entity. Never construct directly - always use
// `EntityAllocator`. See comments there for details.
pub const Entity = packed struct {
    const Self = @This();

    index: u32,
    version: u32,

    fn init(index: u32, version: u32) Self {
        return .{
            .index = index,
            .version = version,
        };
    }

    pub fn eql(self: Entity, other: Entity) bool {
        return self.index == other.index and self.version == other.version;
    }
};

// Entity allocator - only a single instance should exist,
// and all entity allocation should be performed through
// it. Thread-safe.
pub const EntityAllocator = struct {
    const Self = @This();

    const Slot = struct {
        version: u32,
        next_free: u32,
    };

    const SENTINEL: u32 = std.math.maxInt(u32);

    allocator: std.mem.Allocator,
    // A packed pointer to the first freed entity in `slots`.
    // Consists of:
    // - (low-32) index into `slots`
    // - (high-32) counter. This is a witness to all world
    //   changes, preventing A-B-A world state from causing
    //   incorrect CAS successes.
    // If `index == SENTINEL`, there are no freed entities
    // available for reuse - need to allocate from
    // `next_fresh`.
    head: std.atomic.Value(u64) align(std.atomic.cache_line),
    slots: []Slot,
    // The index of the next fresh entity index available
    // for allocation.
    next_fresh: std.atomic.Value(u32) align(std.atomic.cache_line),

    pub fn init(allocator: std.mem.Allocator, entity_cap: usize) !Self {
        const head = std.atomic.Value(u64).init(pack(SENTINEL, 0));

        const slots = try allocator.alloc(Slot, entity_cap);
        for (slots) |*s| s.* = .{ .version = 1, .next_free = SENTINEL };

        const next_fresh = std.atomic.Value(u32).init(0);

        return .{
            .allocator = allocator,
            .head = head,
            .slots = slots,
            .next_fresh = next_fresh,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.slots);
    }

    // Allocate an entity.
    pub fn alloc(self: *Self) Entity {
        var head = self.head.load(.acquire);

        while (true) {
            const ix = unpackIndex(head);

            // No freed entities available, allocate a fresh one.
            if (ix == SENTINEL) break;

            // There is a freed entity available - attempt to
            // claim it. New head should be current slot's
            // `next_free` (`SENTINEL` if none). `release`
            // ensures that any freed slot points to next
            // correctly.
            const next = self.slots[ix].next_free;
            const new_head = pack(next, unpackCounter(head) +% 1);
            if (self.head.cmpxchgWeak(head, new_head, .acq_rel, .acquire)) |updated| {
                // Lost the CAS - try again with the actual head.
                head = updated;
                continue;
            }

            // Won the CAS, return the entity.
            return Entity.init(ix, self.slots[ix].version);
        }

        const ix = self.next_fresh.fetchAdd(1, .monotonic);
        if (ix >= self.slots.len) @panic("entity cap exceeded");
        return Entity.init(ix, self.slots[ix].version);
    }

    // Free an entity.
    pub fn free(self: *Self, e: Entity) void {
        const ix = e.index;

        if (self.slots[ix].version != e.version) {
            if (std.debug.runtime_safety) @panic("free of stale entity");
            return;
        }

        // Bump version so stale copies of this entity can
        // no longer correspond to it if it is later
        // re-allocated.
        self.slots[ix].version +%= 1;

        // Update the entity slot to point to the current
        // head's slot index, and push a new head.
        var head = self.head.load(.acquire);
        while (true) {
            // Set next free for the entities slot to the
            // index pointed at by `head`. This may be an
            // actual slot, or `SENTINEL` if there are no
            // previously freed entities.
            self.slots[ix].next_free = unpackIndex(head);

            // Construct a new head pointing at the entity.
            const new_head = pack(ix, unpackCounter(head) +% 1);
            // CAS it in.
            if (self.head.cmpxchgWeak(head, new_head, .release, .acquire)) |updated| {
                // CAS failed - loop and try again with the
                // actual head.
                head = updated;
                continue;
            }

            return;
        }
    }

    // Check whether the specified entity is live.
    // IMPORTANT: performs a non-atomic read, so this
    // is not thread-safe. Since `EntityAllocator`
    // should only be used internally by the ECS
    // system, and structural mutation happens only
    // during `flush`es, this is currently fine.
    pub fn isLive(self: *const Self, e: Entity) bool {
        if (e.index >= self.slots.len) return false;

        return self.slots[e.index].version == e.version;
    }

    // Pack a new `head` value.
    fn pack(ix: u32, counter: u32) u64 {
        return (@as(u64, counter) << 32) | ix;
    }

    // Unpack slot index from a packed `head` value.
    fn unpackIndex(h: u64) u32 {
        return @truncate(h);
    }

    // Unpack ABA counter from a packed `head` value.
    fn unpackCounter(h: u64) u32 {
        return @truncate(h >> 32);
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

const TEST_CAP: usize = 200_000;

test "init / deinit" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
}

test "alloc returns a valid entity" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
    const e = a.alloc();
    try testing.expect(e.index < TEST_CAP);
    try testing.expect(e.version >= 1);
}

test "successive allocs return distinct indices" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
    const e1 = a.alloc();
    const e2 = a.alloc();
    const e3 = a.alloc();
    try testing.expect(e1.index != e2.index);
    try testing.expect(e2.index != e3.index);
    try testing.expect(e1.index != e3.index);
}

test "free / alloc reuses the freed slot" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
    const e1 = a.alloc();
    a.free(e1);
    const e2 = a.alloc();
    try testing.expectEqual(e1.index, e2.index);
}

test "recycle bumps version by 1" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
    const e1 = a.alloc();
    try testing.expectEqual(@as(u32, 1), e1.version);
    a.free(e1);
    const e2 = a.alloc();
    try testing.expectEqual(@as(u32, 2), e2.version);
    a.free(e2);
    const e3 = a.alloc();
    try testing.expectEqual(@as(u32, 3), e3.version);
}

test "stale handle is not eql to recycled entity" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();
    const e1 = a.alloc();
    a.free(e1);
    const e2 = a.alloc();
    try testing.expect(!e1.eql(e2));
}

test "isLive across alloc/free/recycle" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();

    const e1 = a.alloc();
    try testing.expect(a.isLive(e1));

    // A fabricated handle at the same index but a different version
    // must not be considered live.
    try testing.expect(!a.isLive(.{ .index = e1.index, .version = e1.version + 1 }));

    a.free(e1);
    try testing.expect(!a.isLive(e1));

    // Recycled handle at the same index has a fresh version. The new
    // handle is live; the prior handle is not.
    const e2 = a.alloc();
    try testing.expectEqual(e1.index, e2.index);
    try testing.expect(a.isLive(e2));
    try testing.expect(!a.isLive(e1));
}

test "freelist correctness over many alloc/free cycles" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();

    const batch_size = 1000;
    var entities: [batch_size]Entity = undefined;

    // Three rounds of alloc-all then free-all. Confirms the freelist remains
    // walkable and allocates every distinct slot it should.
    var round: usize = 0;
    while (round < 3) : (round += 1) {
        for (&entities) |*e| e.* = a.alloc();

        // All indices in this batch must be unique.
        var seen = std.AutoHashMap(u32, void).init(testing.allocator);
        defer seen.deinit();
        for (entities) |e| {
            const r = try seen.getOrPut(e.index);
            try testing.expect(!r.found_existing);
        }

        for (entities) |e| a.free(e);
    }
}

fn allocWorker(a: *EntityAllocator, out: []Entity) void {
    for (out) |*e| e.* = a.alloc();
}

test "concurrent alloc - all results are unique" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();

    const num_threads = 8;
    const per_thread = 1000;

    var results: [num_threads][per_thread]Entity = undefined;
    var threads: [num_threads]std.Thread = undefined;

    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, allocWorker, .{ &a, results[i][0..] });
    }
    for (threads) |t| t.join();

    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();

    for (results) |batch| {
        for (batch) |e| {
            const r = try seen.getOrPut(e.index);
            try testing.expect(!r.found_existing);
        }
    }
    try testing.expectEqual(@as(usize, num_threads * per_thread), seen.count());
}

fn churnWorker(a: *EntityAllocator, rounds: usize) void {
    var i: usize = 0;
    while (i < rounds) : (i += 1) {
        const e = a.alloc();
        a.free(e);
    }
}

test "concurrent alloc/free stress, then verify integrity" {
    var a = try EntityAllocator.init(testing.allocator, TEST_CAP);
    defer a.deinit();

    const num_threads = 8;
    const rounds = 10_000;

    var threads: [num_threads]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, churnWorker, .{ &a, rounds });
    }
    for (threads) |t| t.join();

    // After the storm: allocate a large batch and confirm all indices are
    // unique. A corrupt freelist (cycle, duplicate) would surface here.
    const verify_count = 50_000;
    const batch = try testing.allocator.alloc(Entity, verify_count);
    defer testing.allocator.free(batch);

    for (batch) |*e| e.* = a.alloc();

    var seen = std.AutoHashMap(u32, void).init(testing.allocator);
    defer seen.deinit();
    for (batch) |e| {
        const r = try seen.getOrPut(e.index);
        try testing.expect(!r.found_existing);
    }
}
