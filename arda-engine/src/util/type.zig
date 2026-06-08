const std = @import("std");

pub const TypeId = usize;

pub fn typeId(comptime T: type) TypeId {
    const Tag = struct {
        var name: u8 = @typeName(T)[0];
        inline fn id() TypeId {
            return @intFromPtr(&name);
        }
    };
    return Tag.id();
}

// ---- Tests ----------------------------------------------------------------

test "TypeId unique and stable" {
    const S1 = struct { value: u32 };
    const S2 = struct { value: bool };
    const S3 = struct { value: usize };

    try std.testing.expect(typeId(S1) == typeId(S1));
    try std.testing.expect(typeId(S2) == typeId(S2));
    try std.testing.expect(typeId(S3) == typeId(S3));
    try std.testing.expect(typeId(S1) != typeId(S2));
    try std.testing.expect(typeId(S2) != typeId(S3));
    try std.testing.expect(typeId(S3) != typeId(S1));
}
