const std = @import("std");

// Multi-producer, multi-consumer concurrent queue.
pub fn Mpmc(comptime T: type) type {
    return struct {
        const Self = @This();

        const Slot = struct {
            turn: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
            data: T = undefined,
        };

        allocator: std.mem.Allocator,
        head: std.atomic.Value(usize) align(std.atomic.cache_line),
        tail: std.atomic.Value(usize) align(std.atomic.cache_line),
        slots: []Slot align(std.atomic.cache_line),

        pub fn init(allocator: std.mem.Allocator, capacity: usize) !Self {
            const slots = try allocator.alloc(Slot, capacity);
            for (slots) |*ptr| ptr.* = .{};

            return .{
                .allocator = allocator,
                .head = .init(0),
                .tail = .init(0),
                .slots = slots,
            };
        }

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.slots);
        }

        // Enqueue an item:
        // - Atomically acquires rights to write to the slot
        //   associated with `head`
        // - Spins until the slot is free (signaled by `dequeue`
        //   via `turn`)
        // - Writes to the slot
        // - Releases the slot to dequeue by incrementing `turn`
        pub inline fn enqueue(self: *Self, item: *const T) void {
            // Get next slot
            const head = self.head.fetchAdd(1, .acq_rel);

            // Spin till acquired
            const slot = &self.slots[head % self.slots.len];
            while (slot.turn.load(.acquire) != (head / self.slots.len) * 2) {
                std.atomic.spinLoopHint();
            }

            // Write into slot data
            slot.data = item.*;

            // Release slot
            slot.turn.store((head / self.slots.len) * 2 + 1, .release);
        }

        // Dequeue an item:
        // - Atomically acquires rights to read from the slot
        //   associated with `tail`
        // - Spins until the slot is free (signaled by `enqueue`
        //   via `turn`)
        // - Copies slot data into the destination pointer
        // - Releases the slot for enqueues at matching `head`
        //   values (mapped modulo `slots`)
        pub inline fn dequeue(self: *Self, item: *T) void {
            // Get next slot
            const tail = self.tail.fetchAdd(1, .acq_rel);

            // Spin till acquired
            const slot = &self.slots[tail % self.slots.len];
            while (slot.turn.load(.acquire) != (tail / self.slots.len) * 2 + 1) {
                std.atomic.spinLoopHint();
            }

            // Copy slot data into destination pointer
            item.* = slot.data;

            // Release slot
            slot.turn.store((tail / self.slots.len) * 2 + 2, .release);
        }

        // Try to enqueue an item, returning a boolean indicating
        // whether enqueue was successful rather than spin-waiting
        // until the slot is acquired. If the queue is choked (as
        // indicated by `head` not moving over two iterations),
        // returns `false`.
        pub inline fn tryEnqueue(self: *Self, item: *const T) bool {
            // Get head
            var head = self.head.load(.acquire);

            while (true) {
                // Get associated slot
                const slot = &self.slots[head % self.slots.len];
                if (slot.turn.load(.acquire) == (head / self.slots.len) * 2) {
                    // Slot free, try acquire
                    if (self.head.cmpxchgStrong(head, head + 1, .acq_rel, .acquire)) |_| {
                        // Lost, get next head
                        head = self.head.load(.acquire);
                    } else {
                        // Acquired - write and release
                        slot.data = item.*;
                        slot.turn.store((head / self.slots.len) * 2 + 1, .release);

                        return true;
                    }
                } else {
                    // No free slot. Try get head again - if it hasnt changed, queue is
                    // choked so return `false`.

                    const prev_head = head;
                    head = self.head.load(.acquire);

                    if (head == prev_head) return false;
                }
            }
        }

        pub inline fn tryDequeue(self: *Self, item: *T) bool {
            // Get tail
            var tail = self.tail.load(.acquire);

            while (true) {
                // Get associated slot
                const slot = &self.slots[tail % self.slots.len];
                if (slot.turn.load(.acquire) == (tail / self.slots.len) * 2 + 1) {
                    // Slot in use, try acquire
                    if (self.tail.cmpxchgStrong(tail, tail + 1, .acq_rel, .acquire)) |_| {
                        // Lost, get next tail
                        tail = self.tail.load(.acquire);
                    } else {
                        // Acquired, read and release
                        item.* = slot.data;
                        slot.turn.store((tail / self.slots.len) * 2 + 2, .release);

                        return true;
                    }
                } else {
                    // No in-use slot. Try get tail again - if it hasnt changed,
                    // return `false`.

                    const prev_tail = tail;
                    tail = self.tail.load(.acquire);

                    if (tail == prev_tail) return false;
                }
            }
        }
    };
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "empty queue" {
    var q: Mpmc(i32) = try .init(testing.allocator, 8);
    defer q.deinit();

    var v: i32 = 0;
    try std.testing.expect(q.tryDequeue(&v) == false);
}

test "queue is fifo" {
    var q: Mpmc(i32) = try .init(testing.allocator, 8);
    defer q.deinit();

    q.enqueue(&1);
    q.enqueue(&2);
    q.enqueue(&3);
    var v: i32 = 0;
    q.dequeue(&v);
    try std.testing.expect(v == 1);
    q.dequeue(&v);
    try std.testing.expect(v == 2);
    q.dequeue(&v);
    try std.testing.expect(v == 3);
}

test "non-blocking queue operations" {
    var q: Mpmc(i32) = try .init(testing.allocator, 4);
    defer q.deinit();

    try std.testing.expect(q.tryEnqueue(&1) == true);
    try std.testing.expect(q.tryEnqueue(&2) == true);
    try std.testing.expect(q.tryEnqueue(&3) == true);
    try std.testing.expect(q.tryEnqueue(&4) == true);
    try std.testing.expect(q.tryEnqueue(&5) == false);
    var v: i32 = 0;
    try std.testing.expect(q.tryDequeue(&v) == true);
    try std.testing.expect(v == 1);
    try std.testing.expect(q.tryDequeue(&v) == true);
    try std.testing.expect(v == 2);
    try std.testing.expect(q.tryDequeue(&v) == true);
    try std.testing.expect(v == 3);
    try std.testing.expect(q.tryDequeue(&v) == true);
    try std.testing.expect(v == 4);
    try std.testing.expect(q.tryDequeue(&v) == false);
}

test "queue interleaved" {
    var q: Mpmc(i32) = try .init(testing.allocator, 8);
    defer q.deinit();

    q.enqueue(&1);
    q.enqueue(&2);
    var v: i32 = 0;
    q.dequeue(&v);
    try std.testing.expect(v == 1);
    q.dequeue(&v);
    try std.testing.expect(v == 2);
    q.enqueue(&3);
    q.dequeue(&v);
    try std.testing.expect(v == 3);
}

test "queue wrap" {
    var q: Mpmc(i32) = try .init(testing.allocator, 4);
    defer q.deinit();

    q.enqueue(&1);
    q.enqueue(&2);
    q.enqueue(&3);
    q.enqueue(&4);
    var v: i32 = 0;
    q.dequeue(&v);
    try std.testing.expect(v == 1);
    q.dequeue(&v);
    try std.testing.expect(v == 2);
    q.dequeue(&v);
    try std.testing.expect(v == 3);
    q.dequeue(&v);
    try std.testing.expect(v == 4);
    q.enqueue(&5);
    q.enqueue(&6);
    q.enqueue(&7);
    q.enqueue(&8);
    q.dequeue(&v);
    try std.testing.expect(v == 5);
    q.dequeue(&v);
    try std.testing.expect(v == 6);
    q.dequeue(&v);
    try std.testing.expect(v == 7);
    q.dequeue(&v);
    try std.testing.expect(v == 8);
}

test "queue concurrency: multiple writers, multiple readers" {
    var q: Mpmc(i32) = try .init(testing.allocator, 128);
    defer q.deinit();

    const in = [16]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var out: std.atomic.Value(i32) = .init(0);

    const Writer = struct {
        fn run(queue: *Mpmc(i32), items: []const i32) void {
            for (items) |item| {
                queue.enqueue(&item);
            }
        }
    };

    const Reader = struct {
        fn run(queue: *Mpmc(i32), n: usize, sum: *std.atomic.Value(i32)) void {
            var res: i32 = 0;
            var i: i32 = 0;
            while (i < n) : (i += 1) {
                queue.dequeue(&res);
                _ = sum.fetchAdd(res, .monotonic);
            }
        }
    };

    var writer_threads = [2]std.Thread{
        try std.Thread.spawn(.{}, Writer.run, .{ &q, in[0..8] }),
        try std.Thread.spawn(.{}, Writer.run, .{ &q, in[8..] }),
    };

    var reader_threads = [2]std.Thread{
        try std.Thread.spawn(.{}, Reader.run, .{ &q, 8, &out }),
        try std.Thread.spawn(.{}, Reader.run, .{ &q, 8, &out }),
    };

    for (&writer_threads) |*t| t.join();
    for (&reader_threads) |*t| t.join();

    try std.testing.expectEqual(136, out.load(.monotonic));
}
