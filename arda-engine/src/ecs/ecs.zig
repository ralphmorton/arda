const builtin = @import("builtin");
const std = @import("std");
const Access = @import("access.zig").Access;
const component = @import("component.zig");
const entity = @import("entity.zig");
const query = @import("query.zig");
const res = @import("resource.zig");
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;

const COMMANDS_MAX_CHUNKS: usize = 10_000;
const COMMANDS_CHUNK_CAPACITY: usize = 128_000;

pub const Entity = entity.Entity;

// The interface surface for the ECS system. It is not exposed
// directly to users - instead, the engine instantiates and
// manages an `Ecs` instance. Users define "systems" - functions
// that accept access-controlled parameters like queries and
// resources. Such systems may accept a `Commands` parameter,
// via which they can indirectly drive the ECS (eg. spawning
// and destroying entities, inserting and removing components).
// Commands issued in this way are deferred while systems are
// run (in parallel), and then applied to the `Ecs` by the
// engine during a subsequent "flush" (single-threaded). This
// allows systems to run in parallel (via an implicit DAG
// driven by access masking).
pub const Ecs = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    entity_allocator: *entity.EntityAllocator,
    commands: Commands,
    resources: std.AutoHashMap(TypeId, res.ResourceSlot),
    pools: std.AutoHashMap(TypeId, component.ComponentPool),
    access_bits: std.AutoHashMap(TypeId, u7),
    next_access_bit: u8 = 0,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        entity_cap: usize,
    ) !Self {
        const entity_allocator = try allocator.create(entity.EntityAllocator);
        errdefer allocator.destroy(entity_allocator);
        entity_allocator.* = try .init(allocator, entity_cap);
        errdefer entity_allocator.deinit();

        const commands = try Commands.init(
            io,
            allocator,
            entity_allocator,
            COMMANDS_MAX_CHUNKS,
            COMMANDS_CHUNK_CAPACITY,
        );

        const resources = std.AutoHashMap(TypeId, res.ResourceSlot).init(allocator);
        const pools = std.AutoHashMap(TypeId, component.ComponentPool).init(allocator);
        const access_bits = std.AutoHashMap(TypeId, u7).init(allocator);

        return .{
            .allocator = allocator,
            .entity_allocator = entity_allocator,
            .commands = commands,
            .resources = resources,
            .pools = pools,
            .access_bits = access_bits,
        };
    }

    pub fn deinit(self: *Self) void {
        var res_iter = self.resources.iterator();
        while (res_iter.next()) |e| {
            const slot = e.value_ptr.*;
            if (slot.vtable.deinit) |d| d(slot.ptr);
            slot.vtable.free(slot.ptr, self.allocator);
        }

        var pool_iter = self.pools.iterator();
        while (pool_iter.next()) |e| e.value_ptr.*.deinit();

        self.entity_allocator.deinit();
        self.commands.deinit();
        self.resources.deinit();
        self.pools.deinit();
        self.access_bits.deinit();

        self.allocator.destroy(self.entity_allocator);
    }

    // Add a resource to the ECS. Resources are singletons,
    // and attempting to add a second resource of the same
    // type will result in a panic. This should be called
    // only from the main engine thread.
    pub fn addResource(self: *Self, comptime T: type, value: T) !void {
        const type_id = typeId(T);

        if (self.resources.contains(type_id)) @panic("resource already added");
        if (self.next_access_bit == 128) @panic("access bit cap exceeded");

        const box = try self.allocator.create(T);
        errdefer self.allocator.destroy(box);
        box.* = value;

        const has_deinit = comptime switch (@typeInfo(T)) {
            .@"struct", .@"union", .@"enum", .@"opaque" => @hasDecl(T, "deinit"),
            else => false,
        };

        const vtable: res.ResourceVTable = .{
            .deinit = if (has_deinit) struct {
                fn f(p: *anyopaque) void {
                    const t: *T = @ptrCast(@alignCast(p));
                    t.deinit();
                }
            }.f else null,
            .free = struct {
                fn f(p: *anyopaque, a: std.mem.Allocator) void {
                    const t: *T = @ptrCast(@alignCast(p));
                    a.destroy(t);
                }
            }.f,
        };

        try self.resources.put(type_id, .{
            .ptr = @ptrCast(box),
            .vtable = vtable,
        });
        errdefer _ = self.resources.remove(type_id);

        try self.access_bits.put(type_id, @intCast(self.next_access_bit));
        self.next_access_bit += 1;
    }

    // Get the resource of the specified type, or `null`
    // if no such resource exists.
    pub fn getResource(self: *Self, comptime T: type) ?*T {
        const slot = self.resources.get(typeId(T)) orelse return null;
        return @ptrCast(@alignCast(slot.ptr));
    }

    // Register a component with the ECS. This creates a pool for
    // components of the specified type. All components must be
    // registered against the ECS - attempting to insert an
    // unregistered component type will result in a panic.
    pub fn registerComponent(self: *Self, comptime T: type) !void {
        const type_id = typeId(T);

        // Type already registered - nothing to do.
        if (self.pools.contains(type_id)) return;

        if (self.next_access_bit == 128) @panic("component cap exceeded");

        const vtable = component.ComponentVTable.of(T);
        var pool = try component.ComponentPool.init(self.allocator, vtable);
        errdefer pool.deinit();

        try self.pools.put(type_id, pool);
        errdefer _ = self.pools.remove(type_id);

        try self.access_bits.put(type_id, @intCast(self.next_access_bit));
        self.next_access_bit += 1;
    }

    // Get the pool for the specified component type. Panics if
    // the component type is not registered.
    pub fn getComponentPool(self: *Self, type_id: TypeId) *component.ComponentPool {
        const pool = self.pools.getPtr(type_id) orelse @panic("unregistered component type");
        return pool;
    }

    // Apply all commands, and then reset the command buffer.
    pub fn applyCommands(self: *Self) void {
        var iter = self.commands.iter();
        while (iter.next()) |command| {
            switch (command) {
                .destroy => |e| {
                    if (!self.entity_allocator.isLive(e)) continue;
                    self.destroy(e);
                },
                .insert => |px| {
                    if (!self.entity_allocator.isLive(px.entity)) continue;
                    self.insert(px.entity, px.type_id, px.payload.ptr);
                },
                .remove => |px| {
                    if (!self.entity_allocator.isLive(px.entity)) continue;
                    self.remove(px.entity, px.type_id);
                },
            }
        }

        self.commands.reset();
    }

    // Destroy an entity, clean up all of its components, and
    // `free` the entity.
    fn destroy(self: *Self, e: Entity) void {
        var iter = self.pools.iterator();
        while (iter.next()) |entry| _ = entry.value_ptr.remove(e);
        self.entity_allocator.free(e);
    }

    // Insert a component for an entity, replacing the existing
    // one (if any). Panics if the component type is not registered.
    fn insert(self: *Self, e: Entity, type_id: TypeId, payload: *const anyopaque) void {
        const pool = self.getComponentPool(type_id);
        pool.insert(e, payload);
    }

    // Remove a component of the specified type from an entity.
    // No-op if the entity has no such component. Panics if the
    // component type is not registered.
    fn remove(self: *Self, e: Entity, type_id: TypeId) void {
        const pool = self.getComponentPool(type_id);
        _ = pool.remove(e);
    }
};

pub const Command = union(enum) {
    destroy: Entity,
    insert: struct { entity: Entity, type_id: TypeId, payload: []const u8 },
    remove: struct { entity: Entity, type_id: TypeId },
};

// A deferred command buffer.
// This does not own the supplied `entity_allocator` will not
// deinit it. `max_chunks` is a hard cap - pushing beyond
// `max_chunks * chunk_capacity` commands will result in a
// panic.
pub const Commands = struct {
    const Self = @This();
    pub const __system_param_sentinel = .{};

    io: std.Io,
    allocator: std.mem.Allocator,
    payload_allocator: std.heap.ArenaAllocator,
    entity_allocator: *entity.EntityAllocator,
    buffer: []std.atomic.Value(?[*]Command),
    chunk_capacity: usize,
    head: std.atomic.Value(usize),
    mutex: std.Io.Mutex,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        entity_allocator: *entity.EntityAllocator,
        max_chunks: usize,
        chunk_capacity: usize,
    ) !Self {
        std.debug.assert(max_chunks > 0);
        std.debug.assert(chunk_capacity > 0);

        const buffer = try allocator.alloc(std.atomic.Value(?[*]Command), max_chunks);
        for (buffer) |*c| c.* = .init(null);

        const first = try allocator.alloc(Command, chunk_capacity);
        buffer[0] = .init(first.ptr);

        return .{
            .io = io,
            .allocator = allocator,
            .entity_allocator = entity_allocator,
            .payload_allocator = std.heap.ArenaAllocator.init(allocator),
            .buffer = buffer,
            .chunk_capacity = chunk_capacity,
            .head = .init(0),
            .mutex = std.Io.Mutex.init,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.buffer) |slot| {
            if (slot.load(.monotonic)) |ptr| {
                self.allocator.free(ptr[0..self.chunk_capacity]);
            }
        }

        self.allocator.free(self.buffer);
        self.payload_allocator.deinit();
    }

    pub fn access(_: *const std.AutoHashMap(TypeId, u7)) Access {
        return .none();
    }

    // Spawn a new entity. There is no associated `Command` since `Ecs`
    // doesnt need to know about the new entity until components are
    // inserted for it.
    pub fn spawn(self: *Self) Entity {
        return self.entity_allocator.alloc();
    }

    // Destroy an existing entity.
    pub fn destroy(self: *Self, e: Entity) void {
        const command = self.nextCommand();
        command.* = Command{ .destroy = e };
    }

    // Insert a component into an entity.
    // Panics on OOM error.
    pub fn insert(self: *Self, e: Entity, comptime T: type, value: T) void {
        const command = self.nextCommand();

        const payload = self.payload_allocator.allocator().create(T) catch @panic("OOM");
        payload.* = value;

        command.* = Command{ .insert = .{
            .entity = e,
            .type_id = typeId(T),
            .payload = std.mem.asBytes(payload),
        } };
    }

    // Remove a component from an entity.
    // No-op if the specified entity has
    // no such component.
    pub fn remove(self: *Self, e: Entity, comptime T: type) void {
        const command = self.nextCommand();
        command.* = Command{ .remove = .{
            .entity = e,
            .type_id = typeId(T),
        } };
    }

    // Get a pointer to the next command to write.
    // Panics if all chunks are allocated and full.
    fn nextCommand(self: *Self) *Command {
        const ix = self.head.fetchAdd(1, .monotonic);

        const chunk_ix = ix / self.chunk_capacity;
        const command_ix = ix % self.chunk_capacity;
        if (chunk_ix >= self.buffer.len) @panic("chunk capacity exceeded");

        // If there is already a chunk allocated, return a
        // pointer to the indexed command.
        const existing = self.buffer[chunk_ix].load(.acquire);
        if (existing) |chunk| return &chunk[command_ix];

        // Otherwise, allocate the chunk, add it to the buffer,
        // and a pointer to the indexed command.
        const chunk = self.allocChunk(chunk_ix);

        return &chunk[command_ix];
    }

    // Called after each `flush` - resets `head` and
    // the payload allocator.
    fn reset(self: *Self) void {
        _ = self.payload_allocator.reset(.retain_capacity);

        // Resetting `head` has the effect of effectively
        // resetting everything, because walking buffered
        // commands is done via iterating up to `head` and
        // mapping each value onto chunk->index.
        self.head.store(0, .seq_cst);
    }

    fn iter(self: *const Self) Iterator {
        return .{
            .commands = self,
            .cursor = 0,
            .head = self.head.load(.monotonic),
        };
    }

    // Allocate a new chunk and index it in the buffer. This
    // is guarded by a mutex to prevent races. Performance
    // is expected to be acceptable since the vast majority
    // of writes will not need to allocate a chunk.
    fn allocChunk(self: *Self, chunk_ix: usize) [*]Command {
        self.mutex.lock(self.io) catch @panic("commands grow lock failed");
        defer self.mutex.unlock(self.io);

        // Another writer thread won, chunk already allocated.
        const existing = self.buffer[chunk_ix].load(.acquire);
        if (existing) |chunk| return chunk;

        const chunk = self.allocator.alloc(Command, self.chunk_capacity) catch @panic("OOM");
        self.buffer[chunk_ix].store(chunk.ptr, .release);

        return chunk.ptr;
    }

    const Iterator = struct {
        commands: *const Commands,
        cursor: usize,
        head: usize,

        fn next(self: *@This()) ?Command {
            if (self.cursor >= self.head) return null;

            const chunk_ix = self.cursor / self.commands.chunk_capacity;
            const command_ix = self.cursor % self.commands.chunk_capacity;

            self.cursor += 1;

            return self.commands.buffer[chunk_ix].load(.monotonic).?[command_ix];
        }
    };
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "Ecs init/deinit" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
}

test "Ecs registerComponent" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    const S2 = struct { value: bool };
    const S3 = struct { value: usize };

    try ecs.registerComponent(S1);
    try ecs.registerComponent(S2);

    try testing.expect(ecs.pools.getPtr(typeId(S1)) != null);
    try testing.expect(ecs.pools.getPtr(typeId(S2)) != null);
    try testing.expect(ecs.pools.getPtr(typeId(S3)) == null);

    try testing.expect(ecs.access_bits.get(typeId(S1)) == 0b0000000);
    try testing.expect(ecs.access_bits.get(typeId(S2)) == 0b0000001);
}

// ---- Resources ----

test "Ecs addResource/getResource: round-trip a value" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Counter = struct { value: u32 };
    try ecs.addResource(Counter, .{ .value = 42 });

    const r = ecs.getResource(Counter).?;
    try testing.expectEqual(@as(u32, 42), r.value);
}

test "Ecs getResource: returns null for unregistered type" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Foo = struct { v: u32 };
    try testing.expectEqual(@as(?*Foo, null), ecs.getResource(Foo));
}

test "Ecs getResource: mutation through pointer is observable" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const State = struct { count: u32 };
    try ecs.addResource(State, .{ .count = 0 });

    ecs.getResource(State).?.count = 100;
    try testing.expectEqual(@as(u32, 100), ecs.getResource(State).?.count);
}

test "Ecs addResource: multiple resources of different types coexist" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const A = struct { v: u32 };
    const B = struct { v: bool };
    const C = struct { v: f64 };

    try ecs.addResource(A, .{ .v = 1 });
    try ecs.addResource(B, .{ .v = true });
    try ecs.addResource(C, .{ .v = 3.14 });

    try testing.expectEqual(@as(u32, 1), ecs.getResource(A).?.v);
    try testing.expectEqual(true, ecs.getResource(B).?.v);
    try testing.expectEqual(@as(f64, 3.14), ecs.getResource(C).?.v);
}

test "Ecs addResource: shares access bit space with components" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const C1 = struct { v: u32 };
    const R1 = struct { v: u32 };
    const C2 = struct { v: u32 };
    const R2 = struct { v: u32 };

    try ecs.registerComponent(C1);
    try ecs.addResource(R1, .{ .v = 0 });
    try ecs.registerComponent(C2);
    try ecs.addResource(R2, .{ .v = 0 });

    // Bits assigned in registration order across both kinds.
    try testing.expectEqual(@as(u7, 0), ecs.access_bits.get(typeId(C1)).?);
    try testing.expectEqual(@as(u7, 1), ecs.access_bits.get(typeId(R1)).?);
    try testing.expectEqual(@as(u7, 2), ecs.access_bits.get(typeId(C2)).?);
    try testing.expectEqual(@as(u7, 3), ecs.access_bits.get(typeId(R2)).?);
}

test "Ecs addResource: over-aligned resource preserves alignment" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Aligned = struct { value: u32 align(64) };
    comptime std.debug.assert(@alignOf(Aligned) == 64);

    try ecs.addResource(Aligned, .{ .value = 0xDEADBEEF });

    const r = ecs.getResource(Aligned).?;
    try testing.expectEqual(@as(u32, 0xDEADBEEF), r.value);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(r) % 64);
}

test "Ecs deinit: frees the boxed resource (no leak)" {
    // testing.allocator detects leaks at fixture teardown. If the
    // box (or the inner heap memory it owns) isn't freed, this test
    // fails with a leak report — which is exactly the regression
    // path for the original bug where deinit destroyed the wrong
    // pointer and leaked the box.
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);

    const Big = struct { data: [256]u8 = @splat(0) };
    try ecs.addResource(Big, .{});

    ecs.deinit();
}

test "Ecs deinit: calls T.deinit for resources that define it" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);

    const Marker = struct {
        flag: *bool,
        pub fn deinit(self: *@This()) void {
            self.flag.* = true;
        }
    };

    var deinited = false;
    try ecs.addResource(Marker, .{ .flag = &deinited });

    ecs.deinit();
    try testing.expectEqual(true, deinited);
}

test "Ecs deinit: resources with inner allocations are freed via T.deinit" {
    // The composite check: T.deinit must run AND the box must be
    // freed. testing.allocator will report a leak if either step is
    // missing — both for the inner ArrayList heap (caught by the
    // missing T.deinit call) and the box itself (caught by the
    // missing free).
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);

    const Owned = struct {
        list: std.ArrayList(u32),
        allocator: std.mem.Allocator,
        pub fn deinit(self: *@This()) void {
            self.list.deinit(self.allocator);
        }
    };

    var list: std.ArrayList(u32) = .empty;
    try list.append(testing.allocator, 1);
    try list.append(testing.allocator, 2);
    try list.append(testing.allocator, 3);

    try ecs.addResource(Owned, .{ .list = list, .allocator = testing.allocator });

    ecs.deinit();
}

test "Ecs deinit: multiple resources with mixed deinit shapes all clean up" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);

    const NoDeinit = struct { value: u64 };

    const WithDeinit = struct {
        flag: *bool,
        pub fn deinit(self: *@This()) void {
            self.flag.* = true;
        }
    };

    var flag: bool = false;

    try ecs.addResource(NoDeinit, .{ .value = 99 });
    try ecs.addResource(WithDeinit, .{ .flag = &flag });

    ecs.deinit();
    try testing.expectEqual(true, flag);
}

test "Ecs addResource: zero-sized resource works" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Empty = struct {};
    comptime std.debug.assert(@sizeOf(Empty) == 0);

    try ecs.addResource(Empty, .{});
    try testing.expect(ecs.getResource(Empty) != null);
}

test "Ecs addResource: resource accessed via Read/Write maps to the assigned bit" {
    // The bit-assignment story is what makes Res(T)/ResMut(T) work
    // in the access mask. Verifying that Read/Write resolve the
    // resource type id pins down the contract that resources and
    // components share the same bit table.
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const A = struct { value: u32 };
    try ecs.addResource(A, .{ .value = 0 });

    const read_a = query.Read(A).access(&ecs.access_bits);
    try testing.expectEqual(@as(u128, 0b1), read_a.read);
    try testing.expectEqual(@as(u128, 0), read_a.write);

    const write_a = query.Write(A).access(&ecs.access_bits);
    try testing.expectEqual(@as(u128, 0), write_a.read);
    try testing.expectEqual(@as(u128, 0b1), write_a.write);
}

test "Ecs apply" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    const S2 = struct { value: bool };

    try ecs.registerComponent(S1);
    try ecs.registerComponent(S2);

    const n: usize = 10;
    var entities: [n]entity.Entity = undefined;
    for (0..n) |i| {
        entities[i] = ecs.commands.spawn();
        ecs.commands.insert(entities[i], S1, S1{ .value = @intCast(i) });
        ecs.commands.insert(entities[i], S2, S2{ .value = i % 2 == 0 });
    }

    ecs.applyCommands();

    for (0..n) |i| {
        const s1_pool = ecs.getComponentPool(typeId(S1));
        const s2_pool = ecs.getComponentPool(typeId(S2));
        const s1: *const S1 = @ptrCast(@alignCast(s1_pool.get(entities[i]).?));
        const s2: *const S2 = @ptrCast(@alignCast(s2_pool.get(entities[i]).?));
        try testing.expectEqual(S1{ .value = @intCast(i) }, s1.*);
        try testing.expectEqual(S2{ .value = i % 2 == 0 }, s2.*);
    }

    for (0..n) |i| {
        ecs.commands.remove(entities[i], S2);
    }

    ecs.applyCommands();

    for (0..n) |i| {
        const s1_pool = ecs.getComponentPool(typeId(S1));
        const s2_pool = ecs.getComponentPool(typeId(S2));

        const s1: *const S1 = @ptrCast(@alignCast(s1_pool.get(entities[i]).?));

        try testing.expectEqual(null, s2_pool.get(entities[i]));
        try testing.expectEqual(S1{ .value = @intCast(i) }, s1.*);
    }
}

test "Ecs apply ignores commands for stale entities" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    try ecs.registerComponent(S1);

    const e = ecs.commands.spawn();

    ecs.commands.insert(e, S1, S1{ .value = 123 });
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(S1));

    var v: *const S1 = @ptrCast(@alignCast(pool.get(e).?));
    try testing.expectEqual(123, v.value);

    // Stale entity, should not be conflated with live
    ecs.commands.remove(Entity{ .index = e.index, .version = e.version + 1 }, S1);
    ecs.applyCommands();

    v = @ptrCast(@alignCast(pool.get(e).?));
    try testing.expectEqual(123, v.value);

    ecs.commands.destroy(e);
    ecs.applyCommands();

    try testing.expectEqual(null, pool.get(e));
}

test "Ecs apply: destroy frees entity in EntityAllocator" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const e = ecs.commands.spawn();
    try testing.expect(ecs.entity_allocator.isLive(e));

    ecs.commands.destroy(e);
    ecs.applyCommands();

    try testing.expect(!ecs.entity_allocator.isLive(e));
}

test "Ecs apply: same-buffer destroy then insert skips insert" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    try ecs.registerComponent(S1);

    const e = ecs.commands.spawn();
    ecs.commands.insert(e, S1, S1{ .value = 1 });
    ecs.applyCommands();

    // destroy bumps the version mid-buffer; the trailing insert
    // must observe the stale handle and be skipped.
    ecs.commands.destroy(e);
    ecs.commands.insert(e, S1, S1{ .value = 2 });
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(S1));
    try testing.expectEqual(null, pool.get(e));
    try testing.expect(!ecs.entity_allocator.isLive(e));
}

test "Ecs apply: same-buffer insert then destroy ends empty" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    try ecs.registerComponent(S1);

    const e = ecs.commands.spawn();
    ecs.commands.insert(e, S1, S1{ .value = 7 });
    ecs.commands.destroy(e);
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(S1));
    try testing.expectEqual(null, pool.get(e));
    try testing.expect(!ecs.entity_allocator.isLive(e));
}

test "Ecs apply: last insert wins for repeated inserts" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    try ecs.registerComponent(S1);

    const e = ecs.commands.spawn();
    ecs.commands.insert(e, S1, S1{ .value = 1 });
    ecs.commands.insert(e, S1, S1{ .value = 2 });
    ecs.commands.insert(e, S1, S1{ .value = 3 });
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(S1));
    const v: *const S1 = @ptrCast(@alignCast(pool.get(e).?));
    try testing.expectEqual(3, v.value);
}

test "Ecs apply: stale ops do not ghost on recycled slot" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 128);
    defer ecs.deinit();

    const S1 = struct { value: u32 };
    try ecs.registerComponent(S1);

    // Spawn, give a component, destroy.
    const e1 = ecs.commands.spawn();
    ecs.commands.insert(e1, S1, S1{ .value = 100 });
    ecs.commands.destroy(e1);
    ecs.applyCommands();

    // Recycle the slot.
    const e2 = ecs.commands.spawn();
    try testing.expectEqual(e1.index, e2.index);
    try testing.expect(e1.version != e2.version);
    ecs.applyCommands();

    // A stale insert against the old handle must not produce a ghost
    // component for the new occupant of the slot.
    ecs.commands.insert(e1, S1, S1{ .value = 999 });
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(S1));
    try testing.expectEqual(null, pool.get(e2));
    try testing.expectEqual(null, pool.get(e1));
}

test "Commands init/deinit" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 8);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 1, 8);
    defer commands.deinit();
}

test "Commands spawn/destroy" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 8);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 1, 8);
    defer commands.deinit();

    const e = commands.spawn();
    commands.destroy(e);

    var iter = commands.iter();
    try testing.expectEqual(1, commands.head.load(.acquire));
    try testing.expectEqual(Command{ .destroy = e }, iter.next().?);
}

test "Commands serialization" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 8);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 1, 8);
    defer commands.deinit();

    const S1 = struct { value: u32 };
    const e = commands.spawn();
    const s1 = S1{ .value = 123 };
    commands.insert(e, S1, s1);

    var iter = commands.iter();
    switch (iter.next().?) {
        .insert => |px| {
            var pool = try component.ComponentPool.init(testing.allocator, component.ComponentVTable.of(S1));
            defer pool.deinit();

            pool.insert(e, px.payload.ptr);
            const s1_recovered: *const S1 = @ptrCast(@alignCast(pool.get(e)));
            try testing.expectEqual(s1.value, s1_recovered.value);
        },
        else => @panic("expected .insert"),
    }
}

test "Commands insert/remove" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 8);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 1, 8);
    defer commands.deinit();

    const e = commands.spawn();
    commands.insert(e, u32, 1);
    commands.insert(e, usize, 2);
    commands.remove(e, bool);

    var iter = commands.iter();

    try testing.expectEqual(3, commands.head.load(.acquire));
    switch (iter.next().?) {
        .insert => |px| {
            try testing.expectEqual(e, px.entity);
            try testing.expectEqual(typeId(u32), px.type_id);
            try testing.expectEqual(1, std.mem.readInt(u32, px.payload[0..4], builtin.cpu.arch.endian()));
        },
        else => @panic("expected .insert"),
    }
    switch (iter.next().?) {
        .insert => |px| {
            try testing.expectEqual(e, px.entity);
            try testing.expectEqual(typeId(usize), px.type_id);
            try testing.expectEqual(2, std.mem.readInt(usize, px.payload[0..8], builtin.cpu.arch.endian()));
        },
        else => @panic("expected .insert"),
    }
    switch (iter.next().?) {
        .remove => |px| {
            try testing.expectEqual(e, px.entity);
            try testing.expectEqual(typeId(bool), px.type_id);
        },
        else => @panic("expected .remove"),
    }
}

test "Commands reset" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 9);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 2, 8);
    defer commands.deinit();

    const e = commands.spawn();

    for (0..9) |_| {
        commands.destroy(e);
    }

    try testing.expectEqual(9, commands.head.load(.acquire));
    try testing.expectEqual(2, commands.buffer.len);

    commands.reset();

    try testing.expectEqual(0, commands.head.load(.acquire));
    try testing.expectEqual(2, commands.buffer.len);
}

test "Commands spans multiple chunks preserving order" {
    const chunk_capacity: usize = 8;
    const max_chunks: usize = 16;
    const total: usize = chunk_capacity * 5 + 3;

    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, total);
    defer entity_allocator.deinit();

    var commands = try Commands.init(
        testing.io,
        testing.allocator,
        &entity_allocator,
        max_chunks,
        chunk_capacity,
    );
    defer commands.deinit();

    var entities: [total]entity.Entity = undefined;
    for (0..total) |i| {
        entities[i] = commands.spawn();
        commands.insert(entities[i], usize, i);
    }

    try testing.expectEqual(total, commands.head.load(.acquire));

    var iter = commands.iter();
    var i: usize = 0;
    while (iter.next()) |command| : (i += 1) {
        switch (command) {
            .insert => |px| {
                try testing.expectEqual(entities[i], px.entity);
                try testing.expectEqual(typeId(usize), px.type_id);
                try testing.expectEqual(
                    i,
                    std.mem.readInt(usize, px.payload[0..8], builtin.cpu.arch.endian()),
                );
            },
            else => @panic("expected .insert"),
        }
    }
    try testing.expectEqual(total, i);
}

test "stress: Commands concurrent operation" {
    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, 128_000);
    defer entity_allocator.deinit();

    var commands = try Commands.init(testing.io, testing.allocator, &entity_allocator, 64, 128_000);
    defer commands.deinit();

    var threads: [10]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, spawnAndInsertN, .{ &commands, 10_000 });
    }

    for (&threads) |*t| t.join();

    try testing.expectEqual(100_000, commands.head.load(.acquire));

    var found: u32 = 0;
    var iter = commands.iter();
    while (iter.next()) |command| {
        found += 1;
        switch (command) {
            .insert => {},
            else => @panic("expected .insert"),
        }
    }

    try testing.expectEqual(100_000, found);
}

test "stress: Commands concurrent operation across many chunks" {
    // Small chunks so the contended `allocChunk` path actually fires.
    const chunk_capacity: usize = 256;
    const max_chunks: usize = 512;
    const num_threads: usize = 10;
    const per_thread: usize = 10_000;
    const total: usize = num_threads * per_thread;

    std.debug.assert(total <= max_chunks * chunk_capacity);

    var entity_allocator = try entity.EntityAllocator.init(testing.allocator, total);
    defer entity_allocator.deinit();

    var commands = try Commands.init(
        testing.io,
        testing.allocator,
        &entity_allocator,
        max_chunks,
        chunk_capacity,
    );
    defer commands.deinit();

    var threads: [num_threads]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, spawnAndInsertN, .{ &commands, per_thread });
    }
    for (&threads) |*t| t.join();

    try testing.expectEqual(total, commands.head.load(.acquire));

    // Confirm every slot is reachable through the iterator: we must
    // have actually allocated enough chunks to cover `total`.
    var found: usize = 0;
    var iter = commands.iter();
    while (iter.next()) |command| {
        found += 1;
        switch (command) {
            .insert => {},
            else => @panic("expected .insert"),
        }
    }
    try testing.expectEqual(total, found);

    // Sanity: more than one chunk should have been allocated.
    var allocated: usize = 0;
    for (commands.buffer) |*slot| {
        if (slot.load(.monotonic) != null) allocated += 1;
    }
    const expected_chunks = (total + chunk_capacity - 1) / chunk_capacity;
    try testing.expectEqual(expected_chunks, allocated);
}

fn spawnAndInsertN(commands: *Commands, n: usize) void {
    for (0..n) |i| {
        const e = commands.spawn();
        commands.insert(e, usize, i);
    }
}

const StressComponent = struct { value: u32, thread_id: u32 };
const StressRecord = struct { entity: Entity, value: u32, thread_id: u32 };

fn stressSpawnInsertWorker(ecs: *Ecs, records: []StressRecord, thread_id: u32) void {
    for (records, 0..) |*rec, i| {
        const e = ecs.commands.spawn();
        const value: u32 = @intCast(i);
        ecs.commands.insert(e, StressComponent, .{ .value = value, .thread_id = thread_id });
        rec.* = .{ .entity = e, .value = value, .thread_id = thread_id };
    }
}

test "stress: parallel push + apply preserves all entities and payloads" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 100_000);
    defer ecs.deinit();
    try ecs.registerComponent(StressComponent);

    const num_threads = 8;
    const per_thread = 1000;
    var records: [num_threads * per_thread]StressRecord = undefined;

    var threads: [num_threads]std.Thread = undefined;
    for (&threads, 0..) |*t, i| {
        const slice = records[i * per_thread .. (i + 1) * per_thread];
        t.* = try std.Thread.spawn(.{}, stressSpawnInsertWorker, .{ &ecs, slice, @as(u32, @intCast(i)) });
    }
    for (&threads) |t| t.join();

    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(StressComponent));
    var seen_entities = std.AutoHashMap(Entity, void).init(testing.allocator);
    defer seen_entities.deinit();

    for (records) |rec| {
        const stored: *const StressComponent = @ptrCast(@alignCast(pool.get(rec.entity).?));
        try testing.expectEqual(rec.value, stored.value);
        try testing.expectEqual(rec.thread_id, stored.thread_id);

        const r = try seen_entities.getOrPut(rec.entity);
        try testing.expect(!r.found_existing);
    }
    try testing.expectEqual(@as(usize, num_threads * per_thread), seen_entities.count());
}

test "Ecs apply: over-aligned component round-trips through Commands" {
    const Aligned = struct {
        value: u32 align(64),
    };
    comptime std.debug.assert(@alignOf(Aligned) == 64);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(Aligned);

    const e = ecs.commands.spawn();
    ecs.commands.insert(e, Aligned, .{ .value = 0xDEADBEEF });
    ecs.applyCommands();

    const pool = ecs.getComponentPool(typeId(Aligned));
    const stored: *const Aligned = @ptrCast(@alignCast(pool.get(e).?));
    try testing.expectEqual(@as(u32, 0xDEADBEEF), stored.value);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(stored) % 64);
}
