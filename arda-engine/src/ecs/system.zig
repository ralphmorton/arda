const std = @import("std");
const Access = @import("access.zig").Access;
const Commands = @import("ecs.zig").Commands;
const Ecs = @import("ecs.zig").Ecs;
const Entity = @import("ecs.zig").Entity;
const SystemCtx = @import("schedule.zig").SystemCtx;
const query = @import("query.zig");
const View = query.View;
const Read = query.Read;
const Write = query.Write;
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;

// Generate a function to calculate total system
// access.
pub fn systemAccess(
    comptime func: anytype,
) fn (*const std.AutoHashMap(TypeId, u7)) Access {
    const Fn = @TypeOf(func);
    const info = @typeInfo(Fn).@"fn";

    return struct {
        fn f(bits: *const std.AutoHashMap(TypeId, u7)) Access {
            var a = Access.none();

            inline for (info.params) |p| {
                const P = p.type.?;
                ensureSystemParam(P);

                const Inner = comptime accessParamInner(P);

                if (@hasDecl(Inner, "access")) {
                    a = a.plus(Inner.access(bits));
                }
            }

            return a;
        }
    }.f;
}

// Generate a function to register component types mentioned
// in a system with the ECS.
pub fn systemRegistration(
    comptime func: anytype,
) fn (*Ecs) void {
    const Fn = @TypeOf(func);
    const info = @typeInfo(Fn).@"fn";

    return struct {
        fn f(ecs: *Ecs) void {
            inline for (info.params) |p| {
                const P = p.type.?;
                ensureSystemParam(P);

                const Inner = accessParamInner(P);

                // Not a view - dont register child types.
                if (!@hasDecl(Inner, "__view_sentinel")) continue;

                inline for (std.meta.fields(Inner.Result), 0..) |field, i| {
                    // View result's first field is `Entity`, which
                    // we dont want to register as a component.
                    if (i == 0) continue;

                    ecs.registerComponent(accessParamInner(field.type)) catch {
                        @panic("component registration failed");
                    };
                }
            }
        }
    }.f;
}

// Ensure that a system parameter type is valid,
// raising a compilation error if not.
fn ensureSystemParam(comptime P: type) void {
    const Inner = accessParamInner(P);

    const has_brand = switch (@typeInfo(Inner)) {
        .@"struct", .@"union", .@"enum", .@"opaque" => @hasDecl(Inner, "__system_param_sentinel"),
        else => false,
    };

    if (!has_brand) @compileError("Invalid system parameter " ++ @typeName(P));
}

fn accessParamInner(comptime P: type) type {
    return switch (@typeInfo(P)) {
        .pointer => |ptr| ptr.child,
        else => P,
    };
}

// Wrap a function into a system. The returned thunk owns
// per-call storage for parameters that need it (`View`),
// and binds `Commands` directly to `ctx.ecs.commands`.
pub fn System(comptime func: anytype) *const fn (SystemCtx) void {
    const Fn = @TypeOf(func);
    const info = @typeInfo(Fn).@"fn";

    return struct {
        fn thunk(ctx: SystemCtx) void {
            var args: std.meta.ArgsTuple(Fn) = undefined;
            // Per-call storage. `View` instances live here so the
            // pointer in `args[i]` outlives the system body.
            // `Commands` slots are zero-sized and unused.
            var storage: ParamStorage(Fn) = undefined;

            inline for (info.params, 0..) |p, i| {
                const P = p.type.?;
                ensureSystemParam(P);

                const Inner = accessParamInner(P);
                if (Inner == Commands) {
                    args[i] = &ctx.ecs.commands;
                } else {
                    const slot = comptime std.fmt.comptimePrint("p{d}", .{i});
                    @field(storage, slot) = Inner.init(ctx.ecs);
                    args[i] = &@field(storage, slot);
                }
            }

            @call(.auto, func, args);
        }
    }.thunk;
}

// Comptime-built struct with one field per system parameter,
// used as thunk-local storage for parameters that must be
// constructed (currently only `View`). Slots for parameters
// that don't need storage (`Commands`) are typed as `void`
// and contribute no bytes.
fn ParamStorage(comptime Fn: type) type {
    const info = @typeInfo(Fn).@"fn";
    const N = info.params.len;

    var field_names: [N][]const u8 = undefined;
    var field_types: [N]type = undefined;
    var field_attrs: [N]std.builtin.Type.StructField.Attributes = undefined;

    for (info.params, 0..) |p, i| {
        const P = p.type.?;
        const Inner = accessParamInner(P);
        field_names[i] = std.fmt.comptimePrint("p{d}", .{i});
        field_types[i] = Inner;
        field_attrs[i] = .{
            .@"comptime" = false,
            .@"align" = @alignOf(Inner),
            .default_value_ptr = null,
        };
    }

    return @Struct(.auto, null, &field_names, &field_types, &field_attrs);
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

const TypeA = struct { v: u32 };
const TypeB = struct { v: u64 };

// systemAccess --------------------------------------------------------------

test "systemAccess: zero params returns none" {
    const f = struct {
        fn run() void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();

    try testing.expectEqual(Access.none(), systemAccess(f)(&bits));
}

test "systemAccess: Commands contributes none" {
    const f = struct {
        fn run(_: *Commands) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();

    try testing.expectEqual(Access.none(), systemAccess(f)(&bits));
}

test "systemAccess: View(.{Read(A)}) matches Read.access" {
    const f = struct {
        fn run(_: *View(&[_]type{Read(TypeA)})) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(TypeA), 0);

    const expected = Read(TypeA).access(&bits);
    try testing.expectEqual(expected, systemAccess(f)(&bits));
}

test "systemAccess: View(.{Write(A)}) matches Write.access" {
    const f = struct {
        fn run(_: *View(&[_]type{Write(TypeA)})) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(TypeA), 3);

    const expected = Write(TypeA).access(&bits);
    try testing.expectEqual(expected, systemAccess(f)(&bits));
}

test "systemAccess: Commands + View aggregates correctly" {
    const f = struct {
        fn run(
            _: *Commands,
            _: *View(&[_]type{ Read(TypeA), Write(TypeB) }),
        ) void {}
    }.run;

    var bits = std.AutoHashMap(TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typeId(TypeA), 0);
    try bits.put(typeId(TypeB), 1);

    const expected = Read(TypeA).access(&bits).plus(Write(TypeB).access(&bits));
    try testing.expectEqual(expected, systemAccess(f)(&bits));
}

// System --------------------------------------------------------------------

// File-scope state lets system bodies (which are free fns and only
// see SystemCtx) communicate observations back to the test.
var probe_spawned: ?Entity = null;
var probe_view_sum: u32 = 0;

fn commandsProbeSystem(commands: *Commands) void {
    probe_spawned = commands.spawn();
}

test "System: thunk binds Commands to ctx.ecs.commands" {
    probe_spawned = null;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const thunk = System(commandsProbeSystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expect(probe_spawned != null);
    try testing.expect(ecs.entity_allocator.isLive(probe_spawned.?));
}

fn viewProbeSystem(view: *View(&[_]type{Read(TypeA)})) void {
    probe_view_sum = 0;
    while (view.next()) |r| {
        probe_view_sum += r.c0.v;
    }
}

test "System: thunk binds View with thunk-owned storage" {
    probe_view_sum = 0;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(TypeA);

    const e1 = ecs.commands.spawn();
    ecs.commands.insert(e1, TypeA, .{ .v = 10 });
    const e2 = ecs.commands.spawn();
    ecs.commands.insert(e2, TypeA, .{ .v = 20 });
    ecs.applyCommands();

    const thunk = System(viewProbeSystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expectEqual(@as(u32, 30), probe_view_sum);
}

fn combinedProbeSystem(
    commands: *Commands,
    view: *View(&[_]type{Read(TypeA)}),
) void {
    var sum: u32 = 0;
    while (view.next()) |r| sum += r.c0.v;

    probe_spawned = commands.spawn();
    probe_view_sum = sum;
}

test "System: thunk binds combined Commands + View" {
    probe_spawned = null;
    probe_view_sum = 0;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(TypeA);

    const e = ecs.commands.spawn();
    ecs.commands.insert(e, TypeA, .{ .v = 42 });
    ecs.applyCommands();

    const thunk = System(combinedProbeSystem);
    thunk(.{ .id = 0, .ecs = &ecs, .schedule = undefined, .frame = undefined });

    try testing.expectEqual(@as(u32, 42), probe_view_sum);
    try testing.expect(probe_spawned != null);
}
