const std = @import("std");

pub const AccessKind = enum { read, write };

// Each access-controlled type (component, engine resource)
// that corresponds to a unique bit within a `Mask`. This
// means only 128 access-controlled types can exist. If this
// proves insufficient, bump this.
pub const Mask = u128;

// Describes the access required by a query or view. Access
// happens in two modes (read and write). Reads on a given
// type can run in parallel, but writes must happen
// sequentially.
pub const Access = struct {
    const Self = @This();

    read: Mask,
    write: Mask,

    // No access to anything.
    pub fn none() Self {
        return .{
            .read = 0,
            .write = 0,
        };
    }

    // Exclusive access to everything.
    pub fn exclusive() Self {
        return .{
            .read = std.math.maxInt(u128),
            .write = std.math.maxInt(u128),
        };
    }

    pub fn plus(self: Access, other: Access) Access {
        return .{
            .read = self.read | other.read,
            .write = self.write | other.write,
        };
    }

    // All types accessed in any way
    pub fn accessed(self: Self) Mask {
        return self.read | self.write;
    }

    // Return a boolean indicating whether an access
    // conflict exists.
    pub fn conflicts(self: Self, other: Self) bool {
        return (self.write & other.accessed() != 0) or (other.write & self.read != 0);
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "plus" {
    const access1 = Access{ .read = 0b1010, .write = 0b0001 };
    const access2 = Access{ .read = 0b0101, .write = 0b0010 };
    const access3 = Access{ .read = 0b1000, .write = 0b0100 };
    const sum = access1.plus(access2).plus(access3);

    const expected = Access{ .read = 0b1111, .write = 0b0111 };
    try testing.expectEqual(expected, sum);
}

test "accessed" {
    const access = Access{ .read = 0b0010, .write = 0b0001 };
    try testing.expectEqual(0b0011, access.accessed());
}

test "conflicts" {
    // ABCD
    const access1 = Access{ .read = 0b1010, .write = 0b0001 };
    const access2 = Access{ .read = 0b0101, .write = 0b0010 };
    const access3 = Access{ .read = 0b1000, .write = 0b0100 };
    const none = Access.none();
    const exclusive = Access.exclusive();

    // `access1` reads C, `access2` writes C.
    try testing.expectEqual(true, access1.conflicts(access2));
    try testing.expectEqual(true, access2.conflicts(access1));
    // `access2` reads B, `access3` writes B.
    try testing.expectEqual(true, access2.conflicts(access3));
    try testing.expectEqual(true, access3.conflicts(access2));
    // No conflict
    try testing.expectEqual(false, access1.conflicts(access3));
    try testing.expectEqual(false, access3.conflicts(access1));
    // `none` conflicts with nothing
    try testing.expectEqual(false, none.conflicts(access1));
    try testing.expectEqual(false, none.conflicts(access2));
    try testing.expectEqual(false, none.conflicts(access3));
    try testing.expectEqual(false, none.conflicts(exclusive));
    // `exclusive` conflicts with everything except none
    try testing.expectEqual(true, exclusive.conflicts(access1));
    try testing.expectEqual(true, exclusive.conflicts(access2));
    try testing.expectEqual(true, exclusive.conflicts(access3));
    try testing.expectEqual(false, exclusive.conflicts(none));
}
