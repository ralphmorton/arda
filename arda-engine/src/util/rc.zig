const std = @import("std");

// Thread-safe reference counted pointer.
pub fn Rc(comptime T: type) type {
    return struct {
        const Self = @This();

        const Inner = struct {
            allocator: std.mem.Allocator,
            value: T,
            refs: std.atomic.Value(i32),
        };

        ptr: *Inner,

        pub fn init(allocator: std.mem.Allocator, val: T) !Self {
            const inner = try allocator.create(Inner);
            inner.* = .{
                .allocator = allocator,
                .value = val,
                .refs = .init(1),
            };

            return .{ .ptr = inner };
        }

        pub fn deinit(self: Self) void {
            const last = self.ptr.refs.fetchSub(1, .acq_rel);
            if (last == 1) {
                self.ptr.value.deinit();
                self.ptr.allocator.destroy(self.ptr);
            }
        }

        pub fn retain(self: Self) Self {
            _ = self.ptr.refs.fetchAdd(1, .monotonic);
            return self;
        }

        // Like retain, but fails if the Rc is mid-destruction
        // (refs has already reached 0). This is not possible
        // with usual and correct usage, but may be triggered
        // if a non-`retain`ed copy of an `Rc` is made (which
        // can be useful in some cases for caching - see the
        // asset server for an example).
        pub fn tryRetain(self: Self) ?Self {
            var current = self.ptr.refs.load(.acquire);
            while (true) {
                if (current <= 0) return null;
                if (self.ptr.refs.cmpxchgWeak(
                    current,
                    current + 1,
                    .acq_rel,
                    .acquire,
                )) |observed| {
                    current = observed;
                } else {
                    return self;
                }
            }
        }

        pub fn value(self: *const Self) *T {
            return &self.ptr.value;
        }
    };
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

const Test = struct {
    counter: *std.atomic.Value(i32),

    pub fn init(c: *std.atomic.Value(i32)) @This() {
        return .{ .counter = c };
    }

    pub fn deinit(self: *@This()) void {
        _ = self.counter.fetchAdd(1, .monotonic);
    }
};

test "Rc single-threaded" {
    var counter: std.atomic.Value(i32) = .init(0);

    var rc = try Rc(Test).init(testing.allocator, Test.init(&counter));
    try testing.expectEqual(rc.ptr.refs.load(.monotonic), 1);
    try testing.expectEqual(counter.load(.monotonic), 0);

    var rc2 = rc.retain();
    try testing.expectEqual(rc2.ptr.refs.load(.monotonic), 2);
    try testing.expectEqual(counter.load(.monotonic), 0);

    var rc3 = rc2.retain();
    try testing.expectEqual(rc3.ptr.refs.load(.monotonic), 3);
    try testing.expectEqual(counter.load(.monotonic), 0);

    rc.deinit();
    try testing.expectEqual(rc3.ptr.refs.load(.monotonic), 2);
    try testing.expectEqual(counter.load(.monotonic), 0);

    rc3.deinit();
    try testing.expectEqual(rc2.ptr.refs.load(.monotonic), 1);
    try testing.expectEqual(counter.load(.monotonic), 0);

    rc2.deinit();
    try testing.expectEqual(counter.load(.monotonic), 1);
}

fn kill(r: Rc(Test)) void {
    for (0..10_000) |_| {
        var c = r.retain();
        c.deinit();
    }

    r.deinit();
}

test "Rc multi-threaded" {
    var counter: std.atomic.Value(i32) = .init(0);

    var rc = try Rc(Test).init(testing.allocator, Test.init(&counter));

    var threads: [10]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, kill, .{rc.retain()});

    rc.deinit();

    for (&threads) |*t| t.join();

    try testing.expectEqual(1, counter.load(.monotonic));
}

const Mutable = struct {
    n: i32,

    pub fn deinit(self: *@This()) void {
        _ = self;
    }
};

test "Rc value access" {
    var rc = try Rc(Mutable).init(testing.allocator, .{ .n = 7 });
    defer rc.deinit();

    try testing.expectEqual(@as(i32, 7), rc.value().n);

    rc.value().n = 42;
    try testing.expectEqual(@as(i32, 42), rc.value().n);
}

test "Rc retained handles share inner value" {
    var rc1 = try Rc(Mutable).init(testing.allocator, .{ .n = 0 });
    defer rc1.deinit();
    var rc2 = rc1.retain();
    defer rc2.deinit();

    rc1.value().n = 100;
    try testing.expectEqual(@as(i32, 100), rc2.value().n);

    rc2.value().n = 200;
    try testing.expectEqual(@as(i32, 200), rc1.value().n);
}

const Shared = struct {
    n: std.atomic.Value(i32),
    deinit_count: *std.atomic.Value(i32),

    pub fn deinit(self: *@This()) void {
        _ = self.deinit_count.fetchAdd(1, .monotonic);
    }
};

fn mutate(r: Rc(Shared)) void {
    for (0..1_000) |_| {
        _ = r.value().n.fetchAdd(1, .monotonic);
    }
    r.deinit();
}

test "Rc tryRetain succeeds on a live Rc" {
    var counter: std.atomic.Value(i32) = .init(0);

    var rc = try Rc(Test).init(testing.allocator, Test.init(&counter));
    defer rc.deinit();

    var retained = rc.tryRetain().?;
    defer retained.deinit();

    try testing.expectEqual(rc.ptr, retained.ptr);
    try testing.expectEqual(@as(i32, 2), rc.ptr.refs.load(.monotonic));
}

test "Rc tryRetain fails when refs is zero" {
    var counter: std.atomic.Value(i32) = .init(0);

    var rc = try Rc(Test).init(testing.allocator, Test.init(&counter));

    // Simulate the dying-Rc state: refs at 0, value/inner not yet freed.
    rc.ptr.refs.store(0, .release);

    try testing.expect(rc.tryRetain() == null);

    // Manual cleanup since the standard deinit path expects refs > 0.
    rc.ptr.value.deinit();
    rc.ptr.allocator.destroy(rc.ptr);
}

test "Rc concurrent value mutation" {
    var deinit_count: std.atomic.Value(i32) = .init(0);

    var rc = try Rc(Shared).init(testing.allocator, .{
        .n = .init(0),
        .deinit_count = &deinit_count,
    });

    var threads: [10]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, mutate, .{rc.retain()});

    for (&threads) |*t| t.join();

    try testing.expectEqual(@as(i32, 10_000), rc.value().n.load(.monotonic));
    try testing.expectEqual(@as(i32, 0), deinit_count.load(.monotonic));

    rc.deinit();
    try testing.expectEqual(@as(i32, 1), deinit_count.load(.monotonic));
}
