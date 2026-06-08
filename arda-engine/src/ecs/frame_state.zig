const std = @import("std");
const InFlight = @import("in_flight.zig").InFlight;
const sched = @import("schedule.zig");

pub const SystemStatus = enum(u8) { pending, running, done };

// Mutable frame state. Used by the `Schedule` to drive systems
// forward
pub const FrameState = struct {
    const Self = @This();

    io: std.Io,
    allocator: std.mem.Allocator,
    status: []SystemStatus,
    ctx: []sched.SystemCtx,
    remaining_dep_counts: []u32,
    in_flight: InFlight,
    in_flight_count: u32,
    done_count: u32,

    mutex: std.Io.Mutex,
    cond: std.Io.Condition,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        schedule: *const sched.Schedule,
    ) !Self {
        const status = try allocator.alloc(SystemStatus, schedule.systems.len);
        errdefer allocator.free(status);
        const ctx = try allocator.alloc(sched.SystemCtx, schedule.systems.len);
        errdefer allocator.free(ctx);
        const remaining_dep_counts = try allocator.alloc(u32, schedule.systems.len);

        var self = Self{
            .io = io,
            .allocator = allocator,
            .status = status,
            .ctx = ctx,
            .remaining_dep_counts = remaining_dep_counts,
            .in_flight = .{},
            .in_flight_count = 0,
            .done_count = 0,
            .mutex = std.Io.Mutex.init,
            .cond = std.Io.Condition.init,
        };

        self.reset(schedule);
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.status);
        self.allocator.free(self.ctx);
        self.allocator.free(self.remaining_dep_counts);
    }

    pub fn reset(self: *Self, schedule: *const sched.Schedule) void {
        @memset(self.status, .pending);
        @memcpy(self.remaining_dep_counts, schedule.dependency_counts);
        self.in_flight = .{};
        self.in_flight_count = 0;
        self.done_count = 0;
    }

    // Check whether the frame is done. Must be run under
    // `mutex`. In practice this is executed solely by
    // `Schedule.run`.
    pub fn done(self: *const Self, schedule: *const sched.Schedule) bool {
        return self.done_count == schedule.systems.len;
    }

    // System callback - updates frame state and signals `Schedule`
    // to move forward.
    pub fn complete(self: *Self, schedule: *const sched.Schedule, id: sched.SystemId) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const system = &schedule.systems[id];
        self.in_flight.finish(system.access);
        self.status[id] = .done;
        self.in_flight_count -= 1;
        self.done_count += 1;

        for (schedule.dependents[id]) |sys| {
            self.remaining_dep_counts[sys] -= 1;
        }

        self.cond.signal(self.io);
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

fn testRun(_: sched.SystemCtx) void {}

fn entry(name: []const u8, deps: []const sched.SystemId) sched.SystemEntry {
    return .{
        .name = name,
        .access = .none(),
        .dependencies = deps,
        .run = testRun,
    };
}

// Simulate the dispatcher's start path: mark running, start the
// access in InFlight, bump in_flight_count. Used to set up state
// in tests that exercise `complete`.
fn simulateDispatch(fs: *FrameState, schedule: *const sched.Schedule, id: sched.SystemId) void {
    fs.status[id] = .running;
    fs.in_flight.start(schedule.systems[id].access);
    fs.in_flight_count += 1;
}

test "FrameState init/deinit" {
    const entries = try testing.allocator.alloc(sched.SystemEntry, 1);
    defer testing.allocator.free(entries);

    entries[0] = entry("foo", &[_]sched.SystemId{});

    var schedule = try sched.Schedule.init(testing.allocator, entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();
}

test "FrameState init: returns valid post-reset state" {
    const entries = [_]sched.SystemEntry{
        entry("a", &[_]sched.SystemId{}),
        entry("b", &[_]sched.SystemId{0}),
        entry("c", &[_]sched.SystemId{ 0, 1 }),
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    for (fs.status) |s| try testing.expectEqual(SystemStatus.pending, s);
    try testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2 }, fs.remaining_dep_counts);
    try testing.expectEqual(@as(u32, 0), fs.in_flight_count);
    try testing.expectEqual(@as(u32, 0), fs.done_count);
    try testing.expectEqual(false, fs.done(&schedule));
}

test "FrameState reset: returns mutated state to clean" {
    const entries = [_]sched.SystemEntry{
        entry("a", &[_]sched.SystemId{}),
        entry("b", &[_]sched.SystemId{0}),
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    // Dirty all the mutable state.
    fs.status[0] = .done;
    fs.status[1] = .running;
    fs.remaining_dep_counts[1] = 0;
    fs.in_flight_count = 1;
    fs.done_count = 1;
    fs.in_flight.start(.exclusive());

    fs.reset(&schedule);

    for (fs.status) |s| try testing.expectEqual(SystemStatus.pending, s);
    try testing.expectEqualSlices(u32, &[_]u32{ 0, 1 }, fs.remaining_dep_counts);
    try testing.expectEqual(@as(u32, 0), fs.in_flight_count);
    try testing.expectEqual(@as(u32, 0), fs.done_count);
    // InFlight is fully zeroed - exclusive access no longer in flight.
    try testing.expectEqual(false, fs.in_flight.conflicts(.exclusive()));
}

test "FrameState complete: updates state and decrements dependents" {
    // 1 and 2 both depend on 0; completing 0 should clear their counts.
    const entries = [_]sched.SystemEntry{
        entry("a", &[_]sched.SystemId{}),
        entry("b", &[_]sched.SystemId{0}),
        entry("c", &[_]sched.SystemId{0}),
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    simulateDispatch(&fs, &schedule, 0);
    fs.complete(&schedule, 0);

    try testing.expectEqual(SystemStatus.done, fs.status[0]);
    try testing.expectEqual(@as(u32, 0), fs.in_flight_count);
    try testing.expectEqual(@as(u32, 1), fs.done_count);
    try testing.expectEqual(@as(u32, 0), fs.remaining_dep_counts[1]);
    try testing.expectEqual(@as(u32, 0), fs.remaining_dep_counts[2]);
}

test "FrameState complete: threads system.access through to InFlight.finish" {
    const entries = [_]sched.SystemEntry{
        .{
            .name = "writer",
            .access = .exclusive(),
            .dependencies = &[_]sched.SystemId{},
            .run = testRun,
        },
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    simulateDispatch(&fs, &schedule, 0);
    try testing.expectEqual(true, fs.in_flight.conflicts(.exclusive()));

    fs.complete(&schedule, 0);
    try testing.expectEqual(false, fs.in_flight.conflicts(.exclusive()));
}

test "FrameState done: flips when last system completes" {
    const entries = [_]sched.SystemEntry{
        entry("a", &[_]sched.SystemId{}),
        entry("b", &[_]sched.SystemId{}),
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    try testing.expectEqual(false, fs.done(&schedule));

    simulateDispatch(&fs, &schedule, 0);
    simulateDispatch(&fs, &schedule, 1);

    fs.complete(&schedule, 0);
    try testing.expectEqual(false, fs.done(&schedule));
    fs.complete(&schedule, 1);
    try testing.expectEqual(true, fs.done(&schedule));
}

test "FrameState done: empty schedule is immediately done" {
    var schedule = try sched.Schedule.init(testing.allocator, &[_]sched.SystemEntry{});
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    try testing.expectEqual(true, fs.done(&schedule));
}

test "FrameState reset: reusable across frames" {
    const entries = [_]sched.SystemEntry{
        entry("a", &[_]sched.SystemId{}),
        entry("b", &[_]sched.SystemId{0}),
    };

    var schedule = try sched.Schedule.init(testing.allocator, &entries);
    defer schedule.deinit();

    var fs = try FrameState.init(testing.io, testing.allocator, &schedule);
    defer fs.deinit();

    // Frame 1: run both systems to completion.
    simulateDispatch(&fs, &schedule, 0);
    fs.complete(&schedule, 0);
    simulateDispatch(&fs, &schedule, 1);
    fs.complete(&schedule, 1);
    try testing.expectEqual(true, fs.done(&schedule));

    // Frame 2: reset, expect identical starting state.
    fs.reset(&schedule);
    for (fs.status) |s| try testing.expectEqual(SystemStatus.pending, s);
    try testing.expectEqualSlices(u32, &[_]u32{ 0, 1 }, fs.remaining_dep_counts);
    try testing.expectEqual(@as(u32, 0), fs.in_flight_count);
    try testing.expectEqual(@as(u32, 0), fs.done_count);
    try testing.expectEqual(false, fs.done(&schedule));
}
