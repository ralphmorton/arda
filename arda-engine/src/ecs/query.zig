const std = @import("std");
const component = @import("component.zig");
const entity = @import("entity.zig");
const typ = @import("../util/type.zig");
const Access = @import("access.zig").Access;
const Ecs = @import("ecs.zig").Ecs;
const AccessKind = @import("access.zig").AccessKind;
const Mask = @import("access.zig").Mask;

// An ECS query. All type parameters must be either `Read(T)`
// or `Write(T)` where `Ecs.registerComponent` has been called
// on `T`.
// - Passing a non-Read/Write type parameter will result in a
//   compile error.
// - Passing an empty type parameter array will result in a
//   compile error.
// - Passing a duplicate inner type (eg. `&[Read(A), Write(A)]`)
//   will result in a compile error.
// - Initializing a `View` containing an unregistered component
//   will result in a runtime panic.
// IMPORTANT: During iteration of `View`s, no structural
// mutation of ECS component pools is permitted. This will
// be enforced by the engine scheduler.
pub fn View(comptime types: []const type) type {
    if (types.len == 0) {
        @compileError("View requires at least one component type");
    }

    inline for (types, 0..) |T, i| {
        const has_brand = switch (@typeInfo(T)) {
            .@"struct", .@"union", .@"enum", .@"opaque" => @hasDecl(T, "__access_kind_sentinel"),
            else => false,
        };
        if (!has_brand) @compileError("View parameter must be Read(T) or Write(T), got " ++ @typeName(T));

        if (i > 0) {
            for (0..i) |j| {
                if (types[j].Inner == T.Inner) {
                    @compileError("Duplicate view parameter type " ++ @typeName(T.Inner));
                }
            }
        }
    }

    return struct {
        const Self = @This();
        pub const __system_param_sentinel = .{};
        pub const __view_sentinel = .{};
        const N = types.len;

        pub const Result = mk: {
            var field_names: [N + 1][]const u8 = undefined;
            var field_types: [N + 1]type = undefined;
            var field_attrs: [N + 1]std.builtin.Type.StructField.Attributes = undefined;

            field_names[0] = "entity";
            field_types[0] = entity.Entity;
            field_attrs[0] = .{
                .@"comptime" = false,
                .@"align" = @alignOf(entity.Entity),
                .default_value_ptr = null,
            };

            for (types, 0..) |T, i| {
                field_names[i + 1] = std.fmt.comptimePrint("c{d}", .{i});
                field_types[i + 1] = if (T.__access_kind_sentinel == .read) *const T.Inner else *T.Inner;
                field_attrs[i + 1] = .{
                    .@"comptime" = false,
                    .@"align" = @alignOf(*T.Inner),
                    .default_value_ptr = null,
                };
            }

            break :mk @Struct(
                .auto,
                null,
                &field_names,
                &field_types,
                &field_attrs,
            );
        };

        pools: [N]*component.ComponentPool = undefined,
        entities: ?*const std.ArrayList(entity.Entity) = null,
        index: usize = 0,

        pub fn init(ecs: *Ecs) Self {
            var self: Self = .{};

            inline for (types, 0..) |T, i| {
                const pool = ecs.pools.getPtr(typ.typeId(T.Inner)) orelse {
                    @panic("Unregistered component " ++ @typeName(T.Inner));
                };

                self.pools[i] = pool;

                // Use the entity list from the smallest pool
                // to minimize redundant work.
                const entities = pool.getEntities();
                if (self.entities) |ex| {
                    if (ex.items.len > entities.items.len) self.entities = entities;
                } else {
                    self.entities = entities;
                }
            }

            return self;
        }

        // Get the access mask for the view.
        pub fn access(bits: *const std.AutoHashMap(typ.TypeId, u7)) Access {
            var a = Access.none();
            inline for (types) |T| {
                a = a.plus(T.access(bits));
            }

            return a;
        }

        // Get the next result in the view.
        pub fn next(self: *Self) ?Result {
            const entities = self.entities orelse return null;

            while (self.index < entities.items.len) {
                const ix = self.index;
                const e = entities.items[ix];
                self.index += 1;

                var result: Result = undefined;
                result.entity = e;

                var ok = true;
                inline for (types, 0..) |T, k| {
                    if (self.pools[k].getAs(T.Inner, e)) |v| {
                        @field(result, std.fmt.comptimePrint("c{d}", .{k})) = v;
                    } else {
                        ok = false;
                    }
                }

                if (ok) return result;
            }

            return null;
        }
    };
}

// Read access to an access-controlled type.
pub fn Read(comptime T: type) type {
    return struct {
        pub const Inner: type = T;
        pub const __access_kind_sentinel = AccessKind.read;

        pub fn access(bits: *const std.AutoHashMap(typ.TypeId, u7)) Access {
            const shift = bits.get(typ.typeId(T)) orelse {
                @panic("Attempting to read unregistered type " ++ @typeName(T));
            };

            return .{
                .read = @as(Mask, 1) << shift,
                .write = 0,
            };
        }
    };
}

// Write access to an access-controlled type.
pub fn Write(comptime T: type) type {
    return struct {
        pub const Inner: type = T;
        pub const __access_kind_sentinel = AccessKind.write;

        pub fn access(bits: *const std.AutoHashMap(typ.TypeId, u7)) Access {
            const shift = bits.get(typ.typeId(T)) orelse {
                @panic("Attempting to write unregistered type " ++ @typeName(T));
            };

            return .{
                .read = 0,
                .write = @as(Mask, 1) << shift,
            };
        }
    };
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "View: single component returns all matching entities" {
    const A = struct { value: u32 };

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(A);
    const pool_a = ecs.getComponentPool(typ.typeId(A));

    const e1 = ecs.entity_allocator.alloc();
    const e2 = ecs.entity_allocator.alloc();
    const e3 = ecs.entity_allocator.alloc();
    pool_a.insert(e1, &A{ .value = 10 });
    pool_a.insert(e2, &A{ .value = 20 });
    pool_a.insert(e3, &A{ .value = 30 });

    var v = View(&[_]type{Read(A)}).init(&ecs);

    var sum: u32 = 0;
    var count: usize = 0;
    while (v.next()) |r| : (count += 1) {
        sum += r.c0.value;
    }

    try testing.expectEqual(@as(usize, 3), count);
    try testing.expectEqual(@as(u32, 60), sum);
}

test "View: skips entities missing a queried component" {
    const A = struct { value: u32 };
    const B = struct { value: u32 };

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(A);
    try ecs.registerComponent(B);
    const pool_a = ecs.getComponentPool(typ.typeId(A));
    const pool_b = ecs.getComponentPool(typ.typeId(B));

    const e_both = ecs.entity_allocator.alloc();
    const e_only_a = ecs.entity_allocator.alloc();
    const e_only_b = ecs.entity_allocator.alloc();

    pool_a.insert(e_both, &A{ .value = 1 });
    pool_b.insert(e_both, &B{ .value = 100 });
    pool_a.insert(e_only_a, &A{ .value = 2 });
    pool_b.insert(e_only_b, &B{ .value = 200 });

    var v = View(&[_]type{ Read(A), Read(B) }).init(&ecs);

    var seen_both = false;
    var count: usize = 0;
    while (v.next()) |r| : (count += 1) {
        try testing.expect(r.entity.eql(e_both));
        try testing.expectEqual(@as(u32, 1), r.c0.value);
        try testing.expectEqual(@as(u32, 100), r.c1.value);
        seen_both = true;
    }

    try testing.expectEqual(@as(usize, 1), count);
    try testing.expect(seen_both);
}

test "View: iteration is driven by the smallest pool" {
    const A = struct { value: u32 };
    const B = struct { value: u32 };

    var ecs = try Ecs.init(testing.io, testing.allocator, 1024);
    defer ecs.deinit();
    try ecs.registerComponent(A);
    try ecs.registerComponent(B);
    const pool_a = ecs.getComponentPool(typ.typeId(A));
    const pool_b = ecs.getComponentPool(typ.typeId(B));

    var entities_a: [100]entity.Entity = undefined;
    for (&entities_a) |*e| {
        e.* = ecs.entity_allocator.alloc();
        pool_a.insert(e.*, &A{ .value = 1 });
    }
    for (entities_a[0..3]) |e| {
        pool_b.insert(e, &B{ .value = 2 });
    }

    var v = View(&[_]type{ Read(A), Read(B) }).init(&ecs);
    try testing.expect(v.entities != null);
    try testing.expectEqual(@as(usize, 3), v.entities.?.items.len);

    var count: usize = 0;
    while (v.next()) |_| : (count += 1) {}
    try testing.expectEqual(@as(usize, 3), count);
}

test "View: empty primary pool yields no results" {
    const A = struct { value: u32 };

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(A);

    var v = View(&[_]type{Read(A)}).init(&ecs);
    try testing.expect(v.next() == null);
}

test "View: result pointers reference live pool storage" {
    const A = struct { value: u32 };

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    try ecs.registerComponent(A);
    const pool_a = ecs.getComponentPool(typ.typeId(A));

    const e = ecs.entity_allocator.alloc();
    pool_a.insert(e, &A{ .value = 1 });

    var v = View(&[_]type{Write(A)}).init(&ecs);
    const r = v.next().?;
    r.c0.value = 42;

    const stored = pool_a.getAs(A, e).?;
    try testing.expectEqual(@as(u32, 42), stored.value);
}

test "View: Result field types reflect Read/Write" {
    const A = struct { value: u32 };
    const B = struct { value: u32 };

    const V = View(&[_]type{ Read(A), Write(B) });
    const fields = std.meta.fields(V.Result);

    try testing.expectEqual(@as(usize, 3), fields.len);
    try testing.expect(fields[0].type == entity.Entity);
    try testing.expect(fields[1].type == *const A);
    try testing.expect(fields[2].type == *B);
}

test "View.access: aggregates Read/Write contributions" {
    const A = struct { value: u32 };
    const B = struct { value: u32 };
    const C = struct { value: u32 };

    var bits = std.AutoHashMap(typ.TypeId, u7).init(testing.allocator);
    defer bits.deinit();
    try bits.put(typ.typeId(A), 0);
    try bits.put(typ.typeId(B), 1);
    try bits.put(typ.typeId(C), 2);

    {
        const a = View(&[_]type{Read(A)}).access(&bits);
        try testing.expectEqual(@as(u128, 0b001), a.read);
        try testing.expectEqual(@as(u128, 0), a.write);
    }
    {
        const a = View(&[_]type{Write(A)}).access(&bits);
        try testing.expectEqual(@as(u128, 0), a.read);
        try testing.expectEqual(@as(u128, 0b001), a.write);
    }
    {
        const a = View(&[_]type{ Read(A), Write(B), Read(C) }).access(&bits);
        try testing.expectEqual(@as(u128, 0b101), a.read);
        try testing.expectEqual(@as(u128, 0b010), a.write);
    }
}
