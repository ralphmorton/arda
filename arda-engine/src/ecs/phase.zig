const std = @import("std");
const Access = @import("access.zig").Access;
const Ecs = @import("ecs.zig").Ecs;
const FrameState = @import("frame_state.zig").FrameState;
const Schedule = @import("schedule.zig").Schedule;
const SystemCtx = @import("schedule.zig").SystemCtx;
const SystemId = @import("schedule.zig").SystemId;
const SystemEntry = @import("schedule.zig").SystemEntry;
const Scheduler = @import("../tasks.zig").Scheduler;

// An ECS phase, which consists of:
// 1. `n` specified systems.
// 2. A `flush` system which runs `Ecs.applyCommands`.
// The top level engine loop runs each defined
// phase sequentially.
pub const Phase = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    scheduler: *Scheduler,
    ecs: *Ecs,
    schedule: Schedule,
    state: FrameState,
    systems_storage: []SystemEntry,
    dependencies: []SystemId,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        scheduler: *Scheduler,
        ecs: *Ecs,
        systems: []const SystemEntry,
    ) !Self {
        const n = systems.len;

        var all_systems = try allocator.alloc(SystemEntry, n + 1);
        errdefer allocator.free(all_systems);
        @memcpy(all_systems[0..n], systems);

        var total_deps: usize = n;
        for (systems) |s| total_deps += s.dependencies.len;

        const dependencies = try allocator.alloc(SystemId, total_deps);
        errdefer allocator.free(dependencies);

        var offset: usize = 0;
        for (systems, 0..) |s, i| {
            const slot = dependencies[offset .. offset + s.dependencies.len];
            @memcpy(slot, s.dependencies);

            all_systems[i] = .{
                .name = s.name,
                .access = s.access,
                .dependencies = slot,
                .run = s.run,
            };

            offset += s.dependencies.len;
        }

        const flush_deps = dependencies[offset .. offset + n];
        for (0..n) |i| flush_deps[i] = @intCast(i);

        all_systems[n] = .{
            .name = "flush",
            .access = Access.exclusive(),
            .dependencies = flush_deps,
            .run = flushTask,
        };

        var schedule = try Schedule.init(allocator, all_systems);
        errdefer schedule.deinit();
        const state = try FrameState.init(io, allocator, &schedule);

        return .{
            .allocator = allocator,
            .scheduler = scheduler,
            .ecs = ecs,
            .schedule = schedule,
            .state = state,
            .systems_storage = all_systems,
            .dependencies = dependencies,
        };
    }

    pub fn deinit(self: *Self) void {
        self.state.deinit();
        self.schedule.deinit();
        self.allocator.free(self.dependencies);
        self.allocator.free(self.systems_storage);
    }

    // Run the phase.
    pub fn run(self: *Self) void {
        self.schedule.run(self.ecs, &self.state, self.scheduler);
    }
};

fn flushTask(ctx: SystemCtx) void {
    ctx.ecs.applyCommands();
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;
const Commands = @import("ecs.zig").Commands;
const ScheduleError = @import("schedule.zig").ScheduleError;

const Tag = struct { v: u32 };

// File-scope state so system bodies (free fns) can communicate with tests.
var probe_spawned: u32 = 0;
var probe_inserted_value: u32 = 0;

fn spawnAndInsertSystem(commands: *Commands) void {
    const e = commands.spawn();
    commands.insert(e, Tag, .{ .v = probe_inserted_value });
    probe_spawned += 1;
}

test "Phase init/deinit" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    const sys = [_]SystemEntry{.{
        .name = "noop",
        .access = Access.none(),
        .dependencies = &[_]SystemId{},
        .run = struct {
            fn run(_: SystemCtx) void {}
        }.run,
    }};

    var phase = try Phase.init(testing.io, testing.allocator, s, &ecs, &sys);
    defer phase.deinit();
}

test "Phase init: empty user systems still wires up flush" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try Phase.init(testing.io, testing.allocator, s, &ecs, &[_]SystemEntry{});
    defer phase.deinit();

    // Schedule should contain exactly one system: the flush.
    try testing.expectEqual(@as(usize, 1), phase.schedule.systems.len);
    try testing.expectEqualStrings("flush", phase.schedule.systems[0].name);
}

test "Phase init: flush depends on every user system" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    const noop = struct {
        fn run(_: SystemCtx) void {}
    }.run;

    const sys = [_]SystemEntry{
        .{ .name = "a", .access = Access.none(), .dependencies = &[_]SystemId{}, .run = noop },
        .{ .name = "b", .access = Access.none(), .dependencies = &[_]SystemId{}, .run = noop },
        .{ .name = "c", .access = Access.none(), .dependencies = &[_]SystemId{}, .run = noop },
    };

    var phase = try Phase.init(testing.io, testing.allocator, s, &ecs, &sys);
    defer phase.deinit();

    const flush = phase.schedule.systems[3];
    try testing.expectEqualStrings("flush", flush.name);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{ 0, 1, 2 }, flush.dependencies);
}

test "Phase run: flush applies commands queued during the phase" {
    probe_spawned = 0;
    probe_inserted_value = 42;

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(Tag);

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    const sys = [_]SystemEntry{.{
        .name = "spawn_and_insert",
        .access = Access.none(),
        .dependencies = &[_]SystemId{},
        .run = @import("system.zig").System(spawnAndInsertSystem),
    }};

    var phase = try Phase.init(testing.io, testing.allocator, s, &ecs, &sys);
    defer phase.deinit();

    phase.run();

    // The system ran...
    try testing.expectEqual(@as(u32, 1), probe_spawned);

    // ...and flush applied its commands - the Tag pool now has one entry.
    const pool = ecs.pools.getPtr(@import("../util/type.zig").typeId(Tag)).?;
    try testing.expectEqual(@as(usize, 1), pool.getEntities().items.len);
}

test "Phase run: reusable across frames" {
    probe_spawned = 0;
    probe_inserted_value = 7;

    var ecs = try Ecs.init(testing.io, testing.allocator, 16);
    defer ecs.deinit();
    try ecs.registerComponent(Tag);

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    const sys = [_]SystemEntry{.{
        .name = "spawn_and_insert",
        .access = Access.none(),
        .dependencies = &[_]SystemId{},
        .run = @import("system.zig").System(spawnAndInsertSystem),
    }};

    var phase = try Phase.init(testing.io, testing.allocator, s, &ecs, &sys);
    defer phase.deinit();

    phase.run();
    phase.run();
    phase.run();

    try testing.expectEqual(@as(u32, 3), probe_spawned);

    const pool = ecs.pools.getPtr(@import("../util/type.zig").typeId(Tag)).?;
    try testing.expectEqual(@as(usize, 3), pool.getEntities().items.len);
}

test "Phase init: cycle in user systems propagates from Schedule" {
    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();

    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    const noop = struct {
        fn run(_: SystemCtx) void {}
    }.run;

    // 0 needs 1; 1 needs 0.
    const sys = [_]SystemEntry{
        .{ .name = "a", .access = Access.none(), .dependencies = &[_]SystemId{1}, .run = noop },
        .{ .name = "b", .access = Access.none(), .dependencies = &[_]SystemId{0}, .run = noop },
    };

    try testing.expectError(
        ScheduleError.ScheduleCycle,
        Phase.init(testing.io, testing.allocator, s, &ecs, &sys),
    );
}
