const std = @import("std");

// A work-stealing deque designed for lock-free concurrent operation.
// One owner thread does push/pop at the "bottom" end (LIFO).
// N thief threads do steal at the "top" end (FIFO).
pub fn Spmc(comptime T: type) type {
    return struct {
        const Self = @This();

        const Buffer = struct {
            cap: usize,
            mask: usize,
            slots: [*]T,
        };

        allocator: std.mem.Allocator,
        buffer: std.atomic.Value(*Buffer),
        top: std.atomic.Value(i64) align(std.atomic.cache_line) = .init(0),
        bottom: std.atomic.Value(i64) align(std.atomic.cache_line) = .init(0),
        old_buffers: std.ArrayList(*Buffer) = .empty,

        pub fn init(allocator: std.mem.Allocator, cap: usize) !Self {
            std.debug.assert(std.math.isPowerOfTwo(cap));

            const slots = try allocator.alloc(T, cap);
            const buf = try allocator.create(Buffer);
            buf.* = .{ .cap = cap, .mask = cap - 1, .slots = slots.ptr };

            return .{
                .allocator = allocator,
                .buffer = .init(buf),
            };
        }

        pub fn deinit(self: *Self) void {
            const buf = self.buffer.load(.monotonic);
            self.allocator.free(buf.slots[0..buf.cap]);
            self.allocator.destroy(buf);

            for (self.old_buffers.items) |b| {
                self.allocator.free(b.slots[0..b.cap]);
                self.allocator.destroy(b);
            }

            self.old_buffers.deinit(self.allocator);
        }

        // Push a value to the bottom of the deque. This function should be
        // called *only* by the owning thread.
        pub fn pushBottom(self: *Self, item: T) !void {
            const b = self.bottom.load(.monotonic);
            const t = self.top.load(.acquire);

            var buf = self.buffer.load(.monotonic);
            if (b - t >= @as(i64, @intCast(buf.cap))) {
                buf = try self.grow(b, t);
            }

            // Map onto ring slot.
            const ix = @as(usize, @intCast(b)) & buf.mask;
            buf.slots[ix] = item;
            self.bottom.store(b + 1, .release);
        }

        // Pop a value from the bottom of the deque. This function should
        // be called *only* by the owning thread.
        // There are three distinct conditions to consider:
        // 1. `top == bottom` - empty
        // 2. `bottom - top > 1` - there are at least two items
        //    enqueued, and it is safe to take the bottom item
        // 3. `bottom - top == 1` - there is a single item
        //    enqueued, and it is necessary to CAS the claim to
        //    prevent racing thieves
        // Local `b` is `load(bottom) - 1`, yielding:
        // 1. t > b   : empty (after the provisional decrement of bottom)
        // 2. t < b   : at least one slot below the one we're claiming — safe take
        // 3. t == b  : the slot we're claiming is exactly top — race the thief via CAS
        // Sequential semantics are essential on bottom store and
        // top load, so the guarantee is made that either thieves
        // saw the bottom move and aborted, or had yet to begin
        // the CAS operation.
        pub fn popBottom(self: *Self) ?T {
            const b = self.bottom.load(.monotonic) - 1;
            const buf = self.buffer.load(.monotonic);

            // `.seq_cst` essential on both.
            self.bottom.store(b, .seq_cst);
            const t = self.top.load(.seq_cst);

            if (t > b) {
                // Deque is empty - restore bottom and return null.
                self.bottom.store(b + 1, .monotonic);
                return null;
            }

            const ix: usize = @as(usize, @intCast(b)) & buf.mask;
            const item = buf.slots[ix];

            // We already decremented `bottom` to initialize `b` -
            // there are multiple items enqueued. Safe to grab the
            // bottom.
            if (t < b) return item;

            // There is a single item enqueued - we must do a CAS
            // exchange and return `null` or a result depending on
            // the outcome. Either we or the winning thief have
            // incremented `top`. An empty deque has `top == bottom`
            // so we increment `bottom` to match `top`.
            const won = self.top.cmpxchgStrong(t, t + 1, .seq_cst, .monotonic) == null;
            self.bottom.store(b + 1, .monotonic);
            return if (won) item else null;
        }

        // Steal an item from the top of the deque, returning it.
        // Returns `null` if the deque is empty or the CAS race
        // is lost.
        // The sequential semantics on top load are essential to
        // prevent thieves reading a stale top / fresh bottom pair.
        pub fn steal(self: *Self) ?T {
            const t = self.top.load(.seq_cst);
            const b = self.bottom.load(.acquire);
            if (t >= b) return null;

            const buf = self.buffer.load(.acquire);
            const ix: usize = @as(usize, @intCast(t)) & buf.mask;
            const item = buf.slots[ix];

            if (self.top.cmpxchgStrong(t, t + 1, .seq_cst, .monotonic) == null) {
                return item;
            }

            return null;
        }

        // Grow buffer size. This is done by allocating a new buffer
        // and copying all live items from the old buffer into it.
        // It does *not* free the old buffer, which is a memory leak.
        // This is intentional, as freeing the old buffer would need
        // to be coordinated with all subscribers. Instead, we accept
        // the leak - it grows exponentially so the total leakage
        // before reaching a stable capacity is relatively low.
        // The old buffer is pushed to `old_buffers` for destruction
        // at `deinit`, to bound the memory leak.
        pub fn grow(self: *Self, b: i64, t: i64) !*Buffer {
            const old = self.buffer.load(.monotonic);
            const cap = old.cap * 2;

            const slots = try self.allocator.alloc(T, cap);
            errdefer self.allocator.free(slots);

            const new = try self.allocator.create(Buffer);
            errdefer self.allocator.destroy(new);

            new.* = .{ .cap = cap, .mask = cap - 1, .slots = slots.ptr };

            var i = t;
            while (i < b) : (i += 1) {
                const oi = @as(usize, @intCast(i)) & old.mask;
                const ni = @as(usize, @intCast(i)) & new.mask;
                new.slots[ni] = old.slots[oi];
            }

            try self.old_buffers.append(self.allocator, old);

            self.buffer.store(new, .release);
            return new;
        }
    };
}

// ---- Tests ----------------------------------------------------------------

test "empty deque" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try std.testing.expect(d.popBottom() == null);
    try std.testing.expect(d.steal() == null);
}

test "popBottom is LIFO" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try d.pushBottom(1);
    try d.pushBottom(2);
    try d.pushBottom(3);
    try std.testing.expectEqual(@as(?i32, 3), d.popBottom());
    try std.testing.expectEqual(@as(?i32, 2), d.popBottom());
    try std.testing.expectEqual(@as(?i32, 1), d.popBottom());
    try std.testing.expect(d.popBottom() == null);
}

test "steal is FIFO" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try d.pushBottom(1);
    try d.pushBottom(2);
    try d.pushBottom(3);
    try std.testing.expectEqual(@as(?i32, 1), d.steal());
    try std.testing.expectEqual(@as(?i32, 2), d.steal());
    try std.testing.expectEqual(@as(?i32, 3), d.steal());
    try std.testing.expect(d.steal() == null);
}

// Single-item popBottom in the absence of thieves still drives case (c),
// because the algorithm doesn't know there are no thieves.
test "single item: popBottom takes it via case (c)" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try d.pushBottom(42);
    try std.testing.expectEqual(@as(?i32, 42), d.popBottom());
    try std.testing.expect(d.popBottom() == null);
    try std.testing.expect(d.steal() == null);
}

test "single item: steal takes it" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try d.pushBottom(42);
    try std.testing.expectEqual(@as(?i32, 42), d.steal());
    try std.testing.expect(d.popBottom() == null);
    try std.testing.expect(d.steal() == null);
}

test "interleaved push/pop/steal" {
    var d = try Spmc(i32).init(std.testing.allocator, 8);
    defer d.deinit();
    try d.pushBottom(1);
    try d.pushBottom(2);
    try d.pushBottom(3);
    try std.testing.expectEqual(@as(?i32, 3), d.popBottom()); // LIFO
    try std.testing.expectEqual(@as(?i32, 1), d.steal()); // FIFO
    try d.pushBottom(4);
    try std.testing.expectEqual(@as(?i32, 4), d.popBottom());
    try std.testing.expectEqual(@as(?i32, 2), d.steal());
    try std.testing.expect(d.popBottom() == null);
    try std.testing.expect(d.steal() == null);
}

test "grow preserves order under sequential push pressure" {
    var d = try Spmc(i32).init(std.testing.allocator, 4);
    defer d.deinit();
    var i: i32 = 0;
    while (i < 64) : (i += 1) try d.pushBottom(i);
    i = 0;
    while (i < 64) : (i += 1) try std.testing.expectEqual(@as(?i32, i), d.steal());
    try std.testing.expect(d.steal() == null);
}

// Force a grow while the live range wraps the old buffer end. This is the
// case where a flat memcpy would silently corrupt — the per-element remap
// in grow() must put each item at i & new.mask, not at its old slot.
test "grow with wrap-around live range" {
    var d = try Spmc(i32).init(std.testing.allocator, 4);
    defer d.deinit();

    // Push 2, steal 2 — top advances to 2, deque is empty but t != 0.
    try d.pushBottom(0);
    try d.pushBottom(1);
    try std.testing.expectEqual(@as(?i32, 0), d.steal());
    try std.testing.expectEqual(@as(?i32, 1), d.steal());

    // Push 4 more; slots wrap (used slots become [2,3,0,1] in monotonic order).
    try d.pushBottom(2);
    try d.pushBottom(3);
    try d.pushBottom(4);
    try d.pushBottom(5);

    // Next push triggers grow with wrapped live range.
    try d.pushBottom(6);
    try d.pushBottom(7);

    // Verify FIFO via steal yields 2..7 in order.
    var expected: i32 = 2;
    while (expected <= 7) : (expected += 1) {
        try std.testing.expectEqual(@as(?i32, expected), d.steal());
    }
    try std.testing.expect(d.steal() == null);
}

// ---- Concurrent tests -----------------------------------------------------
// These exercise the lock-free synchronisation paths. They are best run
// under ThreadSanitizer; passing without TSan only proves the algorithm
// happens to be working on the schedule the OS picked, not that it's
// correct on all schedules.

test "concurrent: single producer, multiple stealers" {
    const N: u32 = 10_000;
    const num_thieves = 4;
    const Deque = Spmc(u32);

    var d = try Deque.init(std.testing.allocator, 32);
    defer d.deinit();

    var stolen_count: std.atomic.Value(u32) = .init(0);
    var stolen_sum: std.atomic.Value(u64) = .init(0);

    const Thief = struct {
        fn run(deque: *Deque, count: *std.atomic.Value(u32), sum: *std.atomic.Value(u64), target: u32) void {
            while (count.load(.monotonic) < target) {
                if (deque.steal()) |v| {
                    _ = count.fetchAdd(1, .monotonic);
                    _ = sum.fetchAdd(v, .monotonic);
                }
            }
        }
    };

    var threads: [num_thieves]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Thief.run, .{ &d, &stolen_count, &stolen_sum, N });
    }

    var expected_sum: u64 = 0;
    var i: u32 = 0;
    while (i < N) : (i += 1) {
        try d.pushBottom(i);
        expected_sum += i;
    }

    for (&threads) |*t| t.join();

    try std.testing.expect(d.steal() == null);
    try std.testing.expect(d.popBottom() == null);
    try std.testing.expectEqual(N, stolen_count.load(.monotonic));
    try std.testing.expectEqual(expected_sum, stolen_sum.load(.monotonic));
}

// Owner pushes and intermittently pops. The pops compete with thieves for
// the bottom item, exercising the case-(c) CAS race many times across the
// run.
test "concurrent: producer + popping owner + stealers" {
    const N: u32 = 10_000;
    const num_thieves = 4;
    const Deque = Spmc(u32);

    var d = try Deque.init(std.testing.allocator, 32);
    defer d.deinit();

    var consumed_count: std.atomic.Value(u32) = .init(0);
    var consumed_sum: std.atomic.Value(u64) = .init(0);

    const Thief = struct {
        fn run(deque: *Deque, count: *std.atomic.Value(u32), sum: *std.atomic.Value(u64), target: u32) void {
            while (count.load(.monotonic) < target) {
                if (deque.steal()) |v| {
                    _ = count.fetchAdd(1, .monotonic);
                    _ = sum.fetchAdd(v, .monotonic);
                }
            }
        }
    };

    var threads: [num_thieves]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Thief.run, .{ &d, &consumed_count, &consumed_sum, N });
    }

    var expected_sum: u64 = 0;
    var i: u32 = 0;
    while (i < N) : (i += 1) {
        try d.pushBottom(i);
        expected_sum += i;
        if (i % 3 == 0) {
            if (d.popBottom()) |v| {
                _ = consumed_count.fetchAdd(1, .monotonic);
                _ = consumed_sum.fetchAdd(v, .monotonic);
            }
        }
    }

    // Owner helps drain.
    while (consumed_count.load(.monotonic) < N) {
        if (d.popBottom()) |v| {
            _ = consumed_count.fetchAdd(1, .monotonic);
            _ = consumed_sum.fetchAdd(v, .monotonic);
        }
    }

    for (&threads) |*t| t.join();

    try std.testing.expectEqual(N, consumed_count.load(.monotonic));
    try std.testing.expectEqual(expected_sum, consumed_sum.load(.monotonic));
}
