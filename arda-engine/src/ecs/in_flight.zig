const std = @import("std");
const Access = @import("access.zig").Access;
const Mask = @import("access.zig").Mask;

// In-flight schedule state, describing what access
// is required by in-flight systems. Used by the
// schedule to ensure that access conflicts are
// avoided.
pub const InFlight = struct {
    const Self = @This();

    const Direction = enum { up, down };

    read_count: [@bitSizeOf(Mask)]u16 = @splat(0),
    write_count: [@bitSizeOf(Mask)]u16 = @splat(0),

    access: Access = Access.none(),

    // Determine whether the specified access conflicts
    // with in-flight accesses.
    pub fn conflicts(self: *const Self, a: Access) bool {
        return self.access.conflicts(a);
    }

    // Mark the specified access as in-flight.
    pub fn start(self: *Self, a: Access) void {
        bump(&self.read_count, &self.access.read, a.read, .up);
        bump(&self.write_count, &self.access.write, a.write, .up);
    }

    // Mark the specified access as done.
    pub fn finish(self: *Self, a: Access) void {
        bump(&self.read_count, &self.access.read, a.read, .down);
        bump(&self.write_count, &self.access.write, a.write, .down);
    }

    fn bump(bits: *[@bitSizeOf(Mask)]u16, dst: *Mask, src: Mask, dir: Direction) void {
        var rest = src;

        while (rest != 0) {
            // Get the bit to update and drop it from the mask.
            const bit = @ctz(rest);
            rest &= rest - 1;

            const val = &bits[bit];
            switch (dir) {
                .up => {
                    // Bump the count for the bit up.
                    val.* += 1;
                    // If the bit count *was* 0, update the
                    // in-flight mask appropriately - the
                    // bit is now in-flight.
                    if (val.* == 1) dst.* |= @as(Mask, 1) << @intCast(bit);
                },
                .down => {
                    std.debug.assert(val.* > 0);

                    // Bump the count for the bit down.
                    val.* -= 1;
                    // If the bit count *is* 0, update the
                    // in-flight mask appropriately - the
                    // bit is no longer in-flight.
                    if (val.* == 0) dst.* &= ~(@as(Mask, 1) << @intCast(bit));
                },
            }
        }
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "conflicts against empty in-flight always false" {
    var empty: InFlight = .{};
    try testing.expectEqual(false, empty.conflicts(Access.none()));
    try testing.expectEqual(false, empty.conflicts(Access.exclusive()));
}

test "start makes own access conflict" {
    var f: InFlight = .{};
    const a = Access{ .read = 0b0010, .write = 0b0001 };

    try testing.expectEqual(false, f.conflicts(a));
    f.start(a);
    try testing.expectEqual(true, f.conflicts(a));
}

test "start/finish round-trips to empty" {
    var f: InFlight = .{};
    const a = Access{ .read = 0b1010, .write = 0b0101 };

    f.start(a);
    f.finish(a);
    try testing.expectEqual(Access.none(), f.access);
    try testing.expectEqual(false, f.conflicts(Access.exclusive()));
}

test "two readers of the same bit are ref-counted" {
    var f: InFlight = .{};
    const r = Access{ .read = 0b0001, .write = 0 };
    const w = Access{ .read = 0, .write = 0b0001 };

    f.start(r);
    f.start(r);
    try testing.expectEqual(true, f.conflicts(w));

    // One reader still in flight - writer remains blocked.
    f.finish(r);
    try testing.expectEqual(true, f.conflicts(w));

    // Last reader gone - writer is unblocked, mask cleared.
    f.finish(r);
    try testing.expectEqual(false, f.conflicts(w));
    try testing.expectEqual(Access.none(), f.access);
}

test "reader and writer of the same bit conflict in both directions" {
    const r = Access{ .read = 0b0001, .write = 0 };
    const w = Access{ .read = 0, .write = 0b0001 };

    {
        var f: InFlight = .{};
        f.start(r);
        try testing.expectEqual(true, f.conflicts(w));
    }
    {
        var f: InFlight = .{};
        f.start(w);
        try testing.expectEqual(true, f.conflicts(r));
        try testing.expectEqual(true, f.conflicts(w));
    }
}

test "disjoint accesses do not conflict" {
    var f: InFlight = .{};
    const a = Access{ .read = 0b0010, .write = 0b0001 };
    const b = Access{ .read = 0b1000, .write = 0b0100 };

    f.start(a);
    try testing.expectEqual(false, f.conflicts(b));
    f.start(b);

    f.finish(a);
    f.finish(b);
    try testing.expectEqual(Access.none(), f.access);
}

test "exclusive is blocked by any non-zero in-flight" {
    var f: InFlight = .{};
    const r = Access{ .read = 0b0001, .write = 0 };

    f.start(r);
    try testing.expectEqual(true, f.conflicts(Access.exclusive()));

    f.finish(r);
    try testing.expectEqual(false, f.conflicts(Access.exclusive()));
}

test "none() is a no-op" {
    var f: InFlight = .{};

    f.start(Access.none());
    try testing.expectEqual(Access.none(), f.access);
    try testing.expectEqual(false, f.conflicts(Access.exclusive()));

    // Must not underflow the per-bit counts.
    f.finish(Access.none());
    try testing.expectEqual(Access.none(), f.access);
}

test "high bit round-trips" {
    var f: InFlight = .{};
    const high: Mask = @as(Mask, 1) << (@bitSizeOf(Mask) - 1);
    const a = Access{ .read = high, .write = 0 };

    f.start(a);
    try testing.expectEqual(high, f.access.read);

    f.finish(a);
    try testing.expectEqual(Access.none(), f.access);
}
