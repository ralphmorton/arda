const std = @import("std");
const spmc = @import("util/spmc.zig");
const mpmc = @import("util/mpmc.zig");

const MPMC_CAP: usize = 65_536;
const INITIAL_SPMC_CAP: usize = 4_096;

pub const Pool = enum { io, compute };

// The synchronization primitive for the task system. The stage
// counter is incremented whenever a task is added, and
// decremented whenever a task is completed. When the counter
// hits 0, the stage is complete.
// IMPORTANT: stage must outlive all tasks submitted to it. This
// can be enforced with `Scheduler.wait`.
pub const Stage = struct {
    counter: u32 = 0,

    pub fn pending(self: *const Stage) u32 {
        return @atomicLoad(u32, &self.counter, .acquire);
    }

    pub fn increment(self: *Stage, n: u32) u32 {
        return @atomicRmw(u32, &self.counter, .Add, n, .release);
    }

    pub fn decrement(self: *Stage) u32 {
        const prev = @atomicRmw(u32, &self.counter, .Sub, 1, .release);
        std.debug.assert(prev > 0);
        return prev;
    }
};

// A task function
pub const TaskFn = *const fn (data: ?*anyopaque) void;

// A task, containing the function and the data it operates on
pub const Task = struct {
    func: TaskFn,
    data: ?*anyopaque = null,
};

const Inbox = mpmc.Mpmc(ScheduledTask);

// A scheduled task, with the stage it belongs to
const ScheduledTask = struct {
    func: TaskFn,
    data: ?*anyopaque,
    stage: ?*Stage,
};

// The task scheduler. Only a single scheduler should be
// created (due to the use of a thread-local global to
// track installed worker).
pub const Scheduler = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    io: std.Io,
    workers: []Worker,
    threads: []std.Thread,
    compute_inbox: Inbox,
    io_inbox: Inbox,
    idle_futex: u32 = 0,
    running: std.atomic.Value(bool) = .init(true),

    pub fn init(allocator: std.mem.Allocator, io: std.Io) !*Self {
        // Per docs, `getCpuCount` is guaranteed to return >=1
        const cpu_count = try std.Thread.getCpuCount();
        const num_io = @max(cpu_count / 4, 1);
        const num_compute = @max(cpu_count -| num_io, 1);
        const num_workers = num_io + num_compute;

        const workers = try allocator.alloc(Worker, num_workers);
        errdefer allocator.free(workers);

        const threads = try allocator.alloc(std.Thread, num_workers);
        errdefer allocator.free(threads);

        const scheduler = try allocator.create(Self);
        errdefer allocator.destroy(scheduler);

        var compute_inbox = try Inbox.init(allocator, MPMC_CAP);
        errdefer compute_inbox.deinit();

        var io_inbox = try Inbox.init(allocator, MPMC_CAP);
        errdefer io_inbox.deinit();

        scheduler.* = Self{
            .allocator = allocator,
            .io = io,
            .workers = workers,
            .threads = threads,
            .compute_inbox = compute_inbox,
            .io_inbox = io_inbox,
        };

        // Two-phase init: every worker must be fully constructed
        // before any thread starts running, otherwise a freshly
        // spawned worker can see uninitialized peers in `trySteal`
        // and load garbage out of their queues.
        for (0..num_workers) |n| {
            scheduler.workers[n] = try .init(
                allocator,
                io,
                @intCast(n),
                if (n < num_compute) .compute else .io,
                scheduler,
            );
        }

        for (0..num_workers) |n| {
            scheduler.threads[n] = try std.Thread.spawn(.{}, Worker.run, .{&scheduler.workers[n]});
        }

        return scheduler;
    }

    pub fn deinit(self: *Self) void {
        self.running.store(false, .release);

        // Bump `idle_futex` to ensure that all waiting workers are
        // woken so they can observe the flip of `running` state.
        self.bumpIdle();

        for (self.threads) |t| t.join();
        for (self.workers) |*w| w.queue.deinit();

        self.allocator.free(self.workers);
        self.allocator.free(self.threads);

        self.io_inbox.deinit();
        self.compute_inbox.deinit();

        self.allocator.destroy(self);
    }

    // Submit a batch of tasks for processing. Behavior varies depending
    // on whether the caller is itself a task, or not. If so, the tasks
    // will be enqueued on the workers queue. If not, they will be added
    // to the global inbox queue. If the task is associated with a stage,
    // increment the stage counter. This is done before enqueuing tasks
    // to avoid race conditions with waits.
    // Tasks are submitted to a specific pool, and are run by workers of
    // that pool only.
    // Panics if called from a worker and the worker queue enqueue fails
    // (OOM), or if the batch overflows the global inbox queue. For the
    // latter reason, ensure than `tasks.len <= MPMC_CAP`.
    pub fn submit(
        self: *Self,
        pool: Pool,
        tasks: []const Task,
        stage: ?*Stage,
    ) void {
        if (stage) |s| _ = s.increment(@intCast(tasks.len));

        var enqueued = false;

        if (currentWorker()) |w| {
            if (w.pool == pool) {
                // If called from a task, and the submitted tasks are on
                // the same pool as the task (which should be typical),
                // push to the operating worker's queue, since related
                // tasks often rely on related data this helps with cache
                // locality.

                for (tasks) |t| {
                    w.queue.pushBottom(.{
                        .func = t.func,
                        .data = t.data,
                        .stage = stage,
                    }) catch @panic("worker queue OOM");
                }

                enqueued = true;
            }
        }

        if (!enqueued) {
            // If called outside a task, or from a task of the
            // another pool, push them to the appropriate global
            // scheduler queue.
            for (tasks) |t| {
                const ok = self.inboxFor(pool).tryEnqueue(&.{
                    .func = t.func,
                    .data = t.data,
                    .stage = stage,
                });

                // NOTE: This means that the global inbox queue has
                // choked. Since we `bumpIdle` only after enqueueing
                // all tasks, enqueueing more than `MPMC_CAP` in a
                // single batch may cause this. In other cases it
                // indicates that enqueueing is happening faster
                // than dequeueing - throughput problem.
                if (!ok) @panic("global queue overflow");
            }
        }

        // Signal idle workers that work is available on the global
        // scheduler queue.
        self.bumpIdle();
    }

    // Wait for a stage to complete. Completion is signalled via the
    // stage counter - when it hits 0, all stage tasks are complete.
    // This behaves differently depending on whether it is called
    // from within a task. If so, it actively drains job from the
    // operating worker's queue until empty to avoid spinning on
    // a worker thread that could otherwise be working through its
    // queue. If not, it loops on the counter futex until it hits
    // 0, and then returns.
    pub fn wait(self: *Scheduler, stage: *Stage) void {
        if (currentWorker()) |w| {
            // Called from a task - keep draining the queue.
            while (true) {
                const v = stage.pending();

                // Done when counter hits 0
                if (v == 0) return;

                // If we successfully completed a task, loop
                if (w.tryRunOne()) continue;

                // There is no more queued work, but the stage
                // counter is not yet 0 - wait for it.
                self.io.futexWaitUncancelable(u32, &stage.counter, v);
            }
        } else {
            while (true) {
                const v = stage.pending();

                // Done when the counter hits 0
                if (v == 0) return;

                // There is no more queued work, but the stage
                // counter is not yet 0 - wait for it.
                self.io.futexWaitUncancelable(u32, &stage.counter, v);
            }
        }
    }

    // Try to steal work from another worker's local queue,
    // returning the stolen task, or `null` if no work is
    // available on any other worker's queue.
    pub fn trySteal(self: *Self, worker_id: u32, pool: Pool) ?ScheduledTask {
        const start_id: usize = @intCast(worker_id);
        for (start_id..(start_id + self.workers.len)) |id| {
            const ix = id % self.workers.len;
            const worker = &self.workers[ix];

            // No point checking the calling worker, its the one
            // that is out of work.
            if (worker.id == worker_id) continue;

            // Don't steal tasks from workers of another pool.
            if (worker.pool != pool) continue;

            const ms = worker.queue.steal();
            if (ms) |s| return s;
        }

        return null;
    }

    // Return the appropriate inbox for the specified pool.
    fn inboxFor(self: *Self, pool: Pool) *Inbox {
        return switch (pool) {
            .compute => &self.compute_inbox,
            .io => &self.io_inbox,
        };
    }

    // Bump the idle futex to notify any sleeping workers that
    // work is available.
    fn bumpIdle(self: *Self) void {
        _ = @atomicRmw(u32, &self.idle_futex, .Add, 1, .release);
        self.io.futexWake(u32, &self.idle_futex, @intCast(self.workers.len));
    }
};

threadlocal var tls_worker: ?*Worker = null;

pub fn currentWorker() ?*Worker {
    return tls_worker;
}

pub const Worker = struct {
    const Self = @This();

    io: std.Io,
    id: u32,
    pool: Pool,
    scheduler: *Scheduler,
    queue: spmc.Spmc(ScheduledTask),

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        id: u32,
        pool: Pool,
        scheduler: *Scheduler,
    ) !Self {
        const queue = try spmc.Spmc(ScheduledTask).init(allocator, INITIAL_SPMC_CAP);

        return .{
            .io = io,
            .id = id,
            .pool = pool,
            .scheduler = scheduler,
            .queue = queue,
        };
    }

    pub fn run(self: *Self) void {
        // Install this worker into the thread-local `tls_worker`.
        // This allows us to distinguish when in the context of a
        // worker, and when not, for scheduling.
        tls_worker = self;

        // While the scheduler is running, perform work
        while (true) {
            // Read `idle_futex` before checking scheduler running state
            // to avoid a race condition with `Scheduler.deinit`.
            const v = @atomicLoad(u32, &self.scheduler.idle_futex, .acquire);
            if (!self.scheduler.running.load(.acquire)) break;

            if (!self.tryRunOne()) {
                // If `tryRunOne` returns false, there is no
                // work available on either the local or the
                // global queue - wait on the scheduler's
                // idle futex.
                self.io.futexWaitUncancelable(u32, &self.scheduler.idle_futex, v);
            }
        }
    }

    // Try run the next available task, returning a boolean indicating
    // whether any work was done.
    fn tryRunOne(self: *Worker) bool {
        // If there is a task available on the local queue, run it
        if (self.queue.popBottom()) |s| return self.runScheduled(s);

        // If there is a task available on the global queue, run it
        var sg: ScheduledTask = undefined;
        if (self.scheduler.inboxFor(self.pool).tryDequeue(&sg)) return self.runScheduled(sg);

        // Finally, try to steal work from another worker's local queue
        if (self.scheduler.trySteal(self.id, self.pool)) |s| return self.runScheduled(s);

        // No work available anywhere.
        return false;
    }

    fn runScheduled(self: *Self, s: ScheduledTask) bool {
        s.func(s.data);

        if (s.stage) |st| {
            const prev = st.decrement();

            // `decrement` returns the previous value. If it was 1,
            // we just hit zero — stage is complete.
            if (prev == 1) {
                // Benign race: the waiter may observe counter=0 (via
                // the .release decrement above) and unwind its stack
                // — taking `st` with it — before we reach this wake.
                // The kernel uses the address only as a hash key, so
                // the worst case is a spurious wake of whatever futex
                // happens to live at the reused address; its own loop
                // re-checks and ignores it. Fixing properly would need
                // an in-flight-wakers refcount on every Stage and an
                // atomic on every task completion, which isn't worth
                // it for this workload.
                self.io.futexWake(u32, &st.counter, @intCast(self.scheduler.workers.len));
            }
        }

        return true;
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

const Counter = struct {
    value: std.atomic.Value(u32) = .init(0),

    fn bump(d: ?*anyopaque) void {
        const self: *Counter = @ptrCast(@alignCast(d.?));
        _ = self.value.fetchAdd(1, .monotonic);
    }
};

test "submit then wait from outside a worker" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var stage: Stage = .{};
    var counter: Counter = .{};

    var batch: [256]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.compute, &batch, &stage);
    s.wait(&stage);

    try testing.expectEqual(@as(u32, batch.len), counter.value.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), stage.pending());
}

test "submit to io pool from outside a worker" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var stage: Stage = .{};
    var counter: Counter = .{};

    var batch: [256]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.io, &batch, &stage);
    s.wait(&stage);

    try testing.expectEqual(@as(u32, batch.len), counter.value.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), stage.pending());
}

test "tasks with null stage still run" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var counter: Counter = .{};
    var batch: [64]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.compute, &batch, null);

    // No stage to wait on; busy-wait for completion.
    while (counter.value.load(.monotonic) < batch.len) std.atomic.spinLoopHint();
    try testing.expectEqual(@as(u32, batch.len), counter.value.load(.monotonic));
}

test "many sequential batches leave no leaks" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var counter: Counter = .{};

    var iter: u32 = 0;
    while (iter < 32) : (iter += 1) {
        var stage: Stage = .{};
        var batch: [64]Task = undefined;
        for (&batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

        s.submit(.compute, &batch, &stage);
        s.wait(&stage);
    }

    try testing.expectEqual(@as(u32, 32 * 64), counter.value.load(.monotonic));
}

test "independent stages do not interfere" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var stage_a: Stage = .{};
    var stage_b: Stage = .{};
    var counter_a: Counter = .{};
    var counter_b: Counter = .{};

    var batch_a: [128]Task = undefined;
    var batch_b: [200]Task = undefined;
    for (&batch_a) |*t| t.* = .{ .func = Counter.bump, .data = &counter_a };
    for (&batch_b) |*t| t.* = .{ .func = Counter.bump, .data = &counter_b };

    s.submit(.compute, &batch_a, &stage_a);
    s.submit(.compute, &batch_b, &stage_b);

    s.wait(&stage_a);
    s.wait(&stage_b);

    try testing.expectEqual(@as(u32, batch_a.len), counter_a.value.load(.monotonic));
    try testing.expectEqual(@as(u32, batch_b.len), counter_b.value.load(.monotonic));
}

// Submit batches to both pools at once and verify each pool drains its
// own work without interference. Exercises the per-pool inbox split.
test "independent pools do not interfere" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var stage_compute: Stage = .{};
    var stage_io: Stage = .{};
    var counter_compute: Counter = .{};
    var counter_io: Counter = .{};

    var batch_compute: [128]Task = undefined;
    var batch_io: [128]Task = undefined;
    for (&batch_compute) |*t| t.* = .{ .func = Counter.bump, .data = &counter_compute };
    for (&batch_io) |*t| t.* = .{ .func = Counter.bump, .data = &counter_io };

    s.submit(.compute, &batch_compute, &stage_compute);
    s.submit(.io, &batch_io, &stage_io);

    s.wait(&stage_compute);
    s.wait(&stage_io);

    try testing.expectEqual(@as(u32, batch_compute.len), counter_compute.value.load(.monotonic));
    try testing.expectEqual(@as(u32, batch_io.len), counter_io.value.load(.monotonic));
}

test "stage.pending reports zero before submit and after wait" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var stage: Stage = .{};
    try testing.expectEqual(@as(u32, 0), stage.pending());

    var counter: Counter = .{};
    var batch: [16]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.compute, &batch, &stage);
    s.wait(&stage);

    try testing.expectEqual(@as(u32, 0), stage.pending());
}

const NestedCtx = struct {
    s: *Scheduler,
    counter: std.atomic.Value(u32) = .init(0),
};

fn leafTask(d: ?*anyopaque) void {
    const ctx: *NestedCtx = @ptrCast(@alignCast(d.?));
    _ = ctx.counter.fetchAdd(1, .monotonic);
}

fn parentTask(d: ?*anyopaque) void {
    const ctx: *NestedCtx = @ptrCast(@alignCast(d.?));
    var inner: Stage = .{};
    var batch: [16]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = leafTask, .data = ctx };
    ctx.s.submit(.compute, &batch, &inner);
    ctx.s.wait(&inner);
}

// Compute task that submits leaves to the *io* pool. Exercises the
// cross-pool path in `submit` (worker pool != submit pool falls through
// to the global inbox), and verifies that `wait` from a compute worker
// still completes when the work it is waiting on runs on io workers.
fn parentTaskCrossPool(d: ?*anyopaque) void {
    const ctx: *NestedCtx = @ptrCast(@alignCast(d.?));
    var inner: Stage = .{};
    var batch: [16]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = leafTask, .data = ctx };
    ctx.s.submit(.io, &batch, &inner);
    ctx.s.wait(&inner);
}

// Submit from inside a task pushes to the worker's local deque, and
// `wait` from inside a task drains the local queue. Each parent waits
// on its own per-call inner stage so completion is bounded.
test "submit and wait from within a task" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ctx: NestedCtx = .{ .s = s };
    var outer: Stage = .{};

    var batch: [8]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = parentTask, .data = &ctx };

    s.submit(.compute, &batch, &outer);
    s.wait(&outer);

    try testing.expectEqual(@as(u32, batch.len * 16), ctx.counter.load(.monotonic));
}

test "submit to other pool from within a task" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var ctx: NestedCtx = .{ .s = s };
    var outer: Stage = .{};

    var batch: [8]Task = undefined;
    for (&batch) |*t| t.* = .{ .func = parentTaskCrossPool, .data = &ctx };

    s.submit(.compute, &batch, &outer);
    s.wait(&outer);

    try testing.expectEqual(@as(u32, batch.len * 16), ctx.counter.load(.monotonic));
}

// Force enough work that the inbox cycles and steal paths fire.
test "stress: many tasks exercise steal paths" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var counter: Counter = .{};
    const N: usize = MPMC_CAP;

    const batch = try testing.allocator.alloc(Task, N);
    defer testing.allocator.free(batch);
    for (batch) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    var stage: Stage = .{};
    s.submit(.compute, batch, &stage);
    s.wait(&stage);

    try testing.expectEqual(@as(u32, N), counter.value.load(.monotonic));
}

// Submit several batches back-to-back without waiting between them, then
// wait once at the end. Verifies the stage counter accumulates correctly
// and `wait` only returns once every batch is drained.
test "concurrent submits to a single stage" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var counter: Counter = .{};
    var stage: Stage = .{};

    var batch_a: [64]Task = undefined;
    var batch_b: [64]Task = undefined;
    var batch_c: [64]Task = undefined;
    for (&batch_a) |*t| t.* = .{ .func = Counter.bump, .data = &counter };
    for (&batch_b) |*t| t.* = .{ .func = Counter.bump, .data = &counter };
    for (&batch_c) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.compute, &batch_a, &stage);
    s.submit(.compute, &batch_b, &stage);
    s.submit(.compute, &batch_c, &stage);

    s.wait(&stage);

    try testing.expectEqual(@as(u32, batch_a.len + batch_b.len + batch_c.len), counter.value.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), stage.pending());
}

// Single stage spans both pools — `wait` should return only once both
// pools have drained their share.
test "single stage spans both pools" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var counter: Counter = .{};
    var stage: Stage = .{};

    var batch_compute: [64]Task = undefined;
    var batch_io: [64]Task = undefined;
    for (&batch_compute) |*t| t.* = .{ .func = Counter.bump, .data = &counter };
    for (&batch_io) |*t| t.* = .{ .func = Counter.bump, .data = &counter };

    s.submit(.compute, &batch_compute, &stage);
    s.submit(.io, &batch_io, &stage);

    s.wait(&stage);

    try testing.expectEqual(@as(u32, batch_compute.len + batch_io.len), counter.value.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), stage.pending());
}

test "scheduler with no submitted work shuts down cleanly" {
    const s = try Scheduler.init(testing.allocator, testing.io);
    s.deinit();
}
