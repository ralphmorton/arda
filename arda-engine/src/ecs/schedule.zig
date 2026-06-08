const std = @import("std");
const Ecs = @import("ecs.zig").Ecs;
const Access = @import("access.zig").Access;
const FrameState = @import("frame_state.zig").FrameState;
const tasks = @import("../tasks.zig");

pub const SystemId = u32;

pub const ScheduleError = error{ScheduleCycle};

// System execution schedule, built by examining inter-system
// dependencies to generate a dependency graph.
pub const Schedule = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    systems: []const SystemEntry,
    // Inter-system edges. Stored in `dependents_flat` and
    // referenced by `dependents` for cache locality.
    dependents: [][]const SystemId,
    dependents_flat: []const SystemId,
    // Dependency counts for each system. Stored to save
    // computation when resetting `FrameState` between
    // frames.
    dependency_counts: []const u32,

    pub fn init(allocator: std.mem.Allocator, systems: []const SystemEntry) !Self {
        const n = systems.len;

        // Validate after-edges point in-range.
        for (systems) |sys| for (sys.dependencies) |dep| std.debug.assert(dep < n);

        // Per system dependent counts.
        const counts = try allocator.alloc(u32, n);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (systems) |sys| {
            for (sys.dependencies) |dep| counts[dep] += 1;
        }

        // Get total length required for flat dependents
        // slice.
        var total_deps: usize = 0;
        for (counts) |c| total_deps += c;

        // Allocate flat dependents slice and dependents index.
        const dependents = try allocator.alloc([]const SystemId, n);
        errdefer allocator.free(dependents);
        const dependents_flat = try allocator.alloc(SystemId, total_deps);
        errdefer allocator.free(dependents_flat);

        // Map `dependents` to `dependents_flat` sub-slices.
        {
            var offset: usize = 0;
            for (counts, 0..) |c, i| {
                dependents[i] = dependents_flat[offset..(offset + c)];
                offset += c;
            }
        }

        // Now `count` gets reused as a storage for per-system
        // indices into `dependents`.
        @memset(counts, 0);

        // Set dependents for each system.
        for (systems, 0..) |sys, i| {
            for (sys.dependencies) |dep| {
                const deps: []SystemId = @constCast(dependents[dep]);
                deps[counts[dep]] = @intCast(i);
                counts[dep] += 1;
            }
        }

        // Initialise dependency counts for each system.
        const dependency_counts = try allocator.alloc(u32, n);
        errdefer allocator.free(dependency_counts);
        for (systems, 0..) |sys, i| dependency_counts[i] = @intCast(sys.dependencies.len);

        // Cycle detection via Kahn's algorithm.
        {
            const remaining = try allocator.alloc(u32, n);
            defer allocator.free(remaining);
            @memcpy(remaining, dependency_counts);

            const ready = try allocator.alloc(SystemId, n);
            defer allocator.free(ready);

            var tail: usize = 0;
            for (remaining, 0..) |c, i| if (c == 0) {
                ready[tail] = @intCast(i);
                tail += 1;
            };

            var head: usize = 0;
            var processed: usize = 0;
            while (head < tail) : (head += 1) {
                processed += 1;

                for (dependents[ready[head]]) |dependent| {
                    remaining[dependent] -= 1;

                    if (remaining[dependent] == 0) {
                        ready[tail] = dependent;
                        tail += 1;
                    }
                }
            }

            if (processed != n) return ScheduleError.ScheduleCycle;
        }

        return .{
            .allocator = allocator,
            .systems = systems,
            .dependents = dependents,
            .dependents_flat = dependents_flat,
            .dependency_counts = dependency_counts,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.dependency_counts);
        self.allocator.free(self.dependents);
        self.allocator.free(self.dependents_flat);
    }

    // Run the schedule, executing systems via the scheduler
    // while respecting dependency ordering and access
    // conflicts. Should only be run by the main engine
    // thread.
    // The `frame` mutex is held throughout dispatch and is
    // only released via `cond.wait`, which is signalled by
    // systems completion.
    pub fn run(
        self: *const Self,
        ecs: *Ecs,
        frame: *FrameState,
        scheduler: *tasks.Scheduler,
    ) void {
        frame.reset(self);
        frame.mutex.lockUncancelable(frame.io);
        defer frame.mutex.unlock(frame.io);

        // Write system context into `frame.ctx`
        for (frame.ctx, 0..) |*ctx, i| {
            ctx.* = .{
                .id = @intCast(i),
                .ecs = ecs,
                .schedule = self,
                .frame = frame,
            };
        }

        while (!frame.done(self)) {
            var dispatched = false;

            for (self.systems, 0..) |sys, ix| {
                const i: SystemId = @intCast(ix);
                // System not pending, dont start.
                if (frame.status[i] != .pending) continue;
                // System dependencies are not done, dont start.
                if (frame.remaining_dep_counts[i] != 0) continue;
                // System conflicts with in-flight systems, dont start.
                if (frame.in_flight.conflicts(sys.access)) continue;

                // System is ready to start - start it.
                dispatched = true;

                // Update frame state accordingly.
                frame.in_flight.start(sys.access);
                frame.status[i] = .running;
                frame.in_flight_count += 1;

                // Schedule a task to execute this system. No `Stage`
                // required - the schedule DAG is used for
                // synchronisation.
                scheduler.submit(
                    .compute,
                    &.{.{
                        .func = runSystemTask,
                        .data = &frame.ctx[i],
                    }},
                    null,
                );
            }

            if (!dispatched and frame.in_flight_count == 0) {
                @panic("schedule deadlock - edge cycle or stuck dispatch");
            }

            frame.cond.wait(frame.io, &frame.mutex) catch unreachable;
        }
    }

    fn runSystemTask(data: ?*anyopaque) void {
        // Get the `SystemEntry`.
        const ctx: *SystemCtx = @ptrCast(@alignCast(data.?));
        const sys = &ctx.schedule.systems[ctx.id];

        // Run the system.
        sys.run(ctx.*);
        // Mark the frame complete - this signals `run` via
        // `frame.mutex`.
        ctx.frame.complete(ctx.schedule, ctx.id);
    }
};

// Context for systems - passed to the reflection
// based dispatcher which calls system functions.
pub const SystemCtx = struct {
    id: SystemId,
    ecs: *Ecs,
    schedule: *const Schedule,
    frame: *FrameState,
};

pub const SystemEntry = struct {
    name: []const u8,
    access: Access,
    dependencies: []const SystemId,
    run: *const fn (SystemCtx) void,
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

fn testRun(_: SystemCtx) void {}

fn entry(name: []const u8, deps: []const SystemId) SystemEntry {
    return .{
        .name = name,
        .access = Access.none(),
        .dependencies = deps,
        .run = testRun,
    };
}

test "Schedule init/deinit" {
    const entries = try testing.allocator.alloc(SystemEntry, 1);
    defer testing.allocator.free(entries);

    entries[0] = entry("foo", &[_]SystemId{});

    var schedule = try Schedule.init(testing.allocator, entries);
    defer schedule.deinit();
}

test "Schedule init: empty" {
    var schedule = try Schedule.init(testing.allocator, &[_]SystemEntry{});
    defer schedule.deinit();

    try testing.expectEqual(@as(usize, 0), schedule.systems.len);
    try testing.expectEqual(@as(usize, 0), schedule.dependents.len);
    try testing.expectEqual(@as(usize, 0), schedule.dependents_flat.len);
    try testing.expectEqual(@as(usize, 0), schedule.dependency_counts.len);
}

test "Schedule init: linear chain inverts edges" {
    // 0 has no deps; 1 depends on 0; 2 depends on 0 and 1.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{}),
        entry("b", &[_]SystemId{0}),
        entry("c", &[_]SystemId{ 0, 1 }),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    try testing.expectEqualSlices(SystemId, &[_]SystemId{ 1, 2 }, schedule.dependents[0]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{2}, schedule.dependents[1]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, schedule.dependents[2]);

    try testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2 }, schedule.dependency_counts);
}

test "Schedule init: fan-in" {
    // 3 depends on all of 0, 1, 2.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{}),
        entry("b", &[_]SystemId{}),
        entry("c", &[_]SystemId{}),
        entry("sink", &[_]SystemId{ 0, 1, 2 }),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    try testing.expectEqualSlices(SystemId, &[_]SystemId{3}, schedule.dependents[0]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{3}, schedule.dependents[1]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{3}, schedule.dependents[2]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, schedule.dependents[3]);

    try testing.expectEqualSlices(u32, &[_]u32{ 0, 0, 0, 3 }, schedule.dependency_counts);
}

test "Schedule init: disjoint groups don't cross-contaminate" {
    // Two independent chains: 0->1 and 2->3.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{}),
        entry("b", &[_]SystemId{0}),
        entry("c", &[_]SystemId{}),
        entry("d", &[_]SystemId{2}),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    try testing.expectEqualSlices(SystemId, &[_]SystemId{1}, schedule.dependents[0]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, schedule.dependents[1]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{3}, schedule.dependents[2]);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, schedule.dependents[3]);

    try testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 0, 1 }, schedule.dependency_counts);
}

test "Schedule init: diamond is acyclic" {
    // 0 -> {1, 2} -> 3.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{}),
        entry("b", &[_]SystemId{0}),
        entry("c", &[_]SystemId{0}),
        entry("d", &[_]SystemId{ 1, 2 }),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();
}

test "Schedule init: 3-cycle rejected" {
    // 0 needs 2; 1 needs 0; 2 needs 1.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{2}),
        entry("b", &[_]SystemId{0}),
        entry("c", &[_]SystemId{1}),
    };

    try testing.expectError(
        ScheduleError.ScheduleCycle,
        Schedule.init(testing.allocator, &entries),
    );
}

test "Schedule init: self-edge rejected" {
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{0}),
    };

    try testing.expectError(
        ScheduleError.ScheduleCycle,
        Schedule.init(testing.allocator, &entries),
    );
}

test "Schedule init: cycle disjoint from a clean DAG is rejected" {
    // 0<->1 cycle; 2->3 clean. Cycle must still be detected.
    const entries = [_]SystemEntry{
        entry("a", &[_]SystemId{1}),
        entry("b", &[_]SystemId{0}),
        entry("c", &[_]SystemId{}),
        entry("d", &[_]SystemId{2}),
    };

    try testing.expectError(
        ScheduleError.ScheduleCycle,
        Schedule.init(testing.allocator, &entries),
    );
}

// ---- Dispatcher (Schedule.run) tests --------------------------------------

// File-scope log so system bodies (which only see SystemCtx) can record
// their completion. Tests run sequentially; each test resets the log
// before use.
var run_log: [16]std.atomic.Value(u32) = blk: {
    var arr: [16]std.atomic.Value(u32) = undefined;
    for (&arr) |*v| v.* = .init(0);
    break :blk arr;
};
var run_log_head: std.atomic.Value(u32) = .init(0);

fn resetRunLog() void {
    run_log_head.store(0, .seq_cst);
    for (&run_log) |*v| v.store(0, .seq_cst);
}

fn logRun(ctx: SystemCtx) void {
    const idx = run_log_head.fetchAdd(1, .seq_cst);
    run_log[idx].store(ctx.id, .seq_cst);
}

fn logEntry(name: []const u8, deps: []const SystemId) SystemEntry {
    return .{
        .name = name,
        .access = Access.none(),
        .dependencies = deps,
        .run = logRun,
    };
}

test "Schedule run: empty schedule returns immediately" {
    var schedule = try Schedule.init(testing.allocator, &[_]SystemEntry{});
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    const s = try tasks.Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ecs: Ecs = undefined;
    schedule.run(&ecs, &fs, s);

    try testing.expectEqual(true, fs.done(&schedule));
}

test "Schedule run: single system runs once" {
    resetRunLog();

    const entries = [_]SystemEntry{logEntry("a", &[_]SystemId{})};

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    const s = try tasks.Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ecs: Ecs = undefined;
    schedule.run(&ecs, &fs, s);

    try testing.expectEqual(@as(u32, 1), run_log_head.load(.seq_cst));
    try testing.expectEqual(@as(u32, 0), run_log[0].load(.seq_cst));
    try testing.expectEqual(SystemStatusDone, fs.status[0]);
    try testing.expectEqual(true, fs.done(&schedule));
}

test "Schedule run: linear chain runs in dependency order" {
    resetRunLog();

    // 0 -> 1 -> 2 (each depends on the previous).
    const entries = [_]SystemEntry{
        logEntry("a", &[_]SystemId{}),
        logEntry("b", &[_]SystemId{0}),
        logEntry("c", &[_]SystemId{1}),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    const s = try tasks.Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ecs: Ecs = undefined;
    schedule.run(&ecs, &fs, s);

    try testing.expectEqual(@as(u32, 3), run_log_head.load(.seq_cst));
    try testing.expectEqual(@as(u32, 0), run_log[0].load(.seq_cst));
    try testing.expectEqual(@as(u32, 1), run_log[1].load(.seq_cst));
    try testing.expectEqual(@as(u32, 2), run_log[2].load(.seq_cst));
    try testing.expectEqual(true, fs.done(&schedule));
}

test "Schedule run: fan-in respects dependency edges" {
    resetRunLog();

    // {0, 1, 2} are independent; 3 depends on all of them.
    const entries = [_]SystemEntry{
        logEntry("a", &[_]SystemId{}),
        logEntry("b", &[_]SystemId{}),
        logEntry("c", &[_]SystemId{}),
        logEntry("sink", &[_]SystemId{ 0, 1, 2 }),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    const s = try tasks.Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ecs: Ecs = undefined;
    schedule.run(&ecs, &fs, s);

    try testing.expectEqual(@as(u32, 4), run_log_head.load(.seq_cst));

    // The first three slots are {0, 1, 2} in some order (independent).
    var seen = [_]bool{ false, false, false };
    for (run_log[0..3]) |*slot| {
        const id = slot.load(.seq_cst);
        try testing.expect(id < 3);
        try testing.expect(!seen[id]);
        seen[id] = true;
    }

    // Sink must be last - all its deps had to complete first.
    try testing.expectEqual(@as(u32, 3), run_log[3].load(.seq_cst));
    try testing.expectEqual(true, fs.done(&schedule));
}

test "Schedule run: reusable across frames" {
    resetRunLog();

    const entries = [_]SystemEntry{
        logEntry("a", &[_]SystemId{}),
        logEntry("b", &[_]SystemId{0}),
    };

    var schedule = try Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    const s = try tasks.Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ecs: Ecs = undefined;

    schedule.run(&ecs, &fs, s);
    try testing.expectEqual(@as(u32, 2), run_log_head.load(.seq_cst));
    try testing.expectEqual(true, fs.done(&schedule));

    schedule.run(&ecs, &fs, s);
    try testing.expectEqual(@as(u32, 4), run_log_head.load(.seq_cst));
    try testing.expectEqual(true, fs.done(&schedule));

    // Each frame ran the chain in order: 0, 1.
    try testing.expectEqual(@as(u32, 0), run_log[0].load(.seq_cst));
    try testing.expectEqual(@as(u32, 1), run_log[1].load(.seq_cst));
    try testing.expectEqual(@as(u32, 0), run_log[2].load(.seq_cst));
    try testing.expectEqual(@as(u32, 1), run_log[3].load(.seq_cst));
}

const SystemStatusDone = @import("frame_state.zig").SystemStatus.done;
