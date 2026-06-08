const std = @import("std");
const Access = @import("access.zig").Access;
const Mask = @import("access.zig").Mask;
const Ecs = @import("ecs.zig").Ecs;
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;

pub const ResourceVTable = struct {
    deinit: ?*const fn (ptr: *anyopaque) void,
    free: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) void,
};

pub const ResourceSlot = struct {
    ptr: *anyopaque,
    vtable: ResourceVTable,
};

// Immutable access to an ECS resource.
pub fn Res(comptime T: type) type {
    return struct {
        const Self = @This();
        pub const __system_param_sentinel = .{};

        ptr: *const T,

        pub fn init(ecs: *Ecs) Self {
            const slot = ecs.resources.get(typeId(T)) orelse {
                @panic("Unregistered resource " ++ @typeName(T));
            };

            return .{ .ptr = @ptrCast(@alignCast(slot.ptr)) };
        }

        pub fn access(bits: *const std.AutoHashMap(TypeId, u7)) Access {
            const shift = bits.get(typeId(T)) orelse {
                @panic("Unregistered resource " ++ @typeName(T));
            };

            return .{ .read = @as(Mask, 1) << shift, .write = 0 };
        }

        pub fn get(self: *const Self) *const T {
            return self.ptr;
        }
    };
}

// Mutable access to an ECS resource.
pub fn ResMut(comptime T: type) type {
    return struct {
        const Self = @This();
        pub const __system_param_sentinel = .{};

        ptr: *T,

        pub fn init(ecs: *Ecs) Self {
            const slot = ecs.resources.get(typeId(T)) orelse {
                @panic("Unregistered resource " ++ @typeName(T));
            };

            return .{ .ptr = @ptrCast(@alignCast(slot.ptr)) };
        }

        pub fn access(bits: *const std.AutoHashMap(TypeId, u7)) Access {
            const shift = bits.get(typeId(T)) orelse {
                @panic("Unregistered resource " ++ @typeName(T));
            };

            return .{ .read = 0, .write = @as(Mask, 1) << shift };
        }

        pub fn get(self: *Self) *T {
            return self.ptr;
        }
    };
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;
const sys = @import("system.zig");

// ---- access() -------------------------------------------------------------

test "Res.access: read bit set, write bit zero" {
    const A = struct { v: u32 };

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 5);

    const a = Res(A).access(&bits);
    try testing.expectEqual(@as(Mask, 1) << 5, a.read);
    try testing.expectEqual(@as(Mask, 0), a.write);
}

test "ResMut.access: write bit set, read bit zero" {
    const A = struct { v: u32 };

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 7);

    const a = ResMut(A).access(&bits);
    try testing.expectEqual(@as(Mask, 0), a.read);
    try testing.expectEqual(@as(Mask, 1) << 7, a.write);
}

test "Res/ResMut.access: bit at upper bound (127) does not overflow" {
    const A = struct { v: u32 };

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 127);

    try testing.expectEqual(@as(Mask, 1) << 127, Res(A).access(&bits).read);
    try testing.expectEqual(@as(Mask, 1) << 127, ResMut(A).access(&bits).write);
}

// ---- init() ---------------------------------------------------------------

test "Res.init: aliases the registered resource" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Counter = struct { value: u32 };
    try ecs.addResource(Counter, .{ .value = 17 });

    const r = Res(Counter).init(&ecs);
    try testing.expectEqual(@as(u32, 17), r.ptr.value);
    try testing.expectEqual(
        @intFromPtr(ecs.getResource(Counter).?),
        @intFromPtr(r.ptr),
    );
}

test "ResMut.init: writes propagate to the registered resource" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Counter = struct { value: u32 };
    try ecs.addResource(Counter, .{ .value = 0 });

    const w = ResMut(Counter).init(&ecs);
    w.ptr.value = 42;
    try testing.expectEqual(@as(u32, 42), ecs.getResource(Counter).?.value);
}

test "Res.init: independent calls return the same pointer" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const T = struct { v: u32 };
    try ecs.addResource(T, .{ .v = 0 });

    const r1 = Res(T).init(&ecs);
    const r2 = Res(T).init(&ecs);
    try testing.expectEqual(@intFromPtr(r1.ptr), @intFromPtr(r2.ptr));
}

test "Res/ResMut.init: share the same backing storage" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const State = struct { value: u32 };
    try ecs.addResource(State, .{ .value = 0 });

    const w = ResMut(State).init(&ecs);
    w.ptr.value = 100;

    const r = Res(State).init(&ecs);
    try testing.expectEqual(@as(u32, 100), r.ptr.value);
    try testing.expectEqual(@intFromPtr(w.ptr), @intFromPtr(r.ptr));
}

test "Res.init: pointer respects T's natural alignment" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Aligned = struct { value: u32 align(64) };
    comptime std.debug.assert(@alignOf(Aligned) == 64);

    try ecs.addResource(Aligned, .{ .value = 0xC0FFEE });

    const r = Res(Aligned).init(&ecs);
    try testing.expectEqual(@as(usize, 0), @intFromPtr(r.ptr) % 64);
    try testing.expectEqual(@as(u32, 0xC0FFEE), r.ptr.value);
}

test "Res/ResMut.init: zero-sized resource works" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const Empty = struct {};
    comptime std.debug.assert(@sizeOf(Empty) == 0);

    try ecs.addResource(Empty, .{});

    _ = Res(Empty).init(&ecs);
    _ = ResMut(Empty).init(&ecs);
}

// ---- get() ----------------------------------------------------------------

test "Res.get: returns the underlying *const T" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const T = struct { v: u32 };
    try ecs.addResource(T, .{ .v = 7 });

    const r = Res(T).init(&ecs);
    try testing.expectEqual(@intFromPtr(r.ptr), @intFromPtr(r.get()));
    try testing.expectEqual(@as(u32, 7), r.get().v);
}

test "ResMut.get: returns the underlying *T (mutable)" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const T = struct { v: u32 };
    try ecs.addResource(T, .{ .v = 0 });

    var w = ResMut(T).init(&ecs);
    w.get().v = 99;
    try testing.expectEqual(@as(u32, 99), ecs.getResource(T).?.v);
}

// ---- System integration ---------------------------------------------------

const ResProbe = struct { value: u32 };
const ResMutProbe = struct { value: u32 };
const ResIn = struct { input: u32 };
const ResOut = struct { output: u32 };

var probe_observed: u32 = 0;

fn resReadSystem(r: *Res(ResProbe)) void {
    probe_observed = r.ptr.value;
}

fn resMutWriteSystem(w: *ResMut(ResMutProbe)) void {
    w.ptr.value += 1;
}

fn resCopySystem(r: *Res(ResIn), w: *ResMut(ResOut)) void {
    w.ptr.output = r.ptr.input * 2;
}

test "System: thunk binds *Res(T) to the registered resource" {
    probe_observed = 0;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.addResource(ResProbe, .{ .value = 31337 });

    const thunk = sys.System(resReadSystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expectEqual(@as(u32, 31337), probe_observed);
}

test "System: thunk binds *ResMut(T) and mutations persist" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.addResource(ResMutProbe, .{ .value = 0 });

    const thunk = sys.System(resMutWriteSystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expectEqual(@as(u32, 3), ecs.getResource(ResMutProbe).?.value);
}

test "System: thunk binds combined *Res + *ResMut on different resources" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.addResource(ResIn, .{ .input = 21 });
    try ecs.addResource(ResOut, .{ .output = 0 });

    const thunk = sys.System(resCopySystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expectEqual(@as(u32, 42), ecs.getResource(ResOut).?.output);
}

// ---- systemAccess --------------------------------------------------------

test "systemAccess: *Res(T) contributes a read bit" {
    const A = struct { v: u32 };

    const f = struct {
        fn run(_: *Res(A)) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 3);

    const a = sys.systemAccess(f)(&bits);
    try testing.expectEqual(@as(Mask, 1) << 3, a.read);
    try testing.expectEqual(@as(Mask, 0), a.write);
}

test "systemAccess: *ResMut(T) contributes a write bit" {
    const A = struct { v: u32 };

    const f = struct {
        fn run(_: *ResMut(A)) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 9);

    const a = sys.systemAccess(f)(&bits);
    try testing.expectEqual(@as(Mask, 0), a.read);
    try testing.expectEqual(@as(Mask, 1) << 9, a.write);
}

test "systemAccess: *Res(A) + *ResMut(B) aggregates correctly" {
    const A = struct { v: u32 };
    const B = struct { v: u32 };

    const f = struct {
        fn run(_: *Res(A), _: *ResMut(B)) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(A), 1);
    try bits.put(typeId(B), 2);

    const a = sys.systemAccess(f)(&bits);
    try testing.expectEqual(@as(Mask, 1) << 1, a.read);
    try testing.expectEqual(@as(Mask, 1) << 2, a.write);
}

// ---- systemRegistration --------------------------------------------------

test "systemRegistration: Res/ResMut do not auto-register the resource" {
    const A = struct { v: u32 };

    const f = struct {
        fn run(_: *Res(A), _: *ResMut(A)) void {}
    }.run;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    sys.systemRegistration(f)(&ecs);

    // Resources are an explicit registration; the system param init
    // path must not add them. The bit space remains untouched.
    try testing.expect(!ecs.resources.contains(typeId(A)));
    try testing.expect(!ecs.access_bits.contains(typeId(A)));
}
