const std = @import("std");
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;
const AssetSlot = @import("asset.zig").AssetSlot;
const RawHandle = @import("asset.zig").RawHandle;
const Server = @import("server.zig").Server;

// Asset loader interface, via which loading logic
// for various asset types can be registered with
// the asset server. Asset loaders are selected
// according to the asset type specified in calls
// to `Server.load`.
// On load failure, any loaded sub-assets should
// be cleaned up by the loader impl itself.
pub const Loader = struct {
    const Self = @This();

    const VTable = struct {
        load: *const fn (
            ptr: *anyopaque,
            context: *LoadContext,
            bytes: []const u8,
        ) LoadResult(anyopaque),
        deinit: ?*const fn (*anyopaque) void,
    };

    type_id: TypeId,
    ptr: *anyopaque,
    vtable: *const VTable,

    pub fn init(
        comptime A: type,
        comptime L: type,
        impl: *L,
    ) Self {
        if (!std.meta.hasMethod(L, "load")) {
            @compileError("Invalid loader " ++ @typeName(L) ++ " - must define load");
        }

        const Fn = @TypeOf(@field(L, "load"));
        const info = @typeInfo(Fn).@"fn";

        if (info.params.len != 3 or
            info.params[0].type != *L or
            info.params[1].type != *LoadContext or
            info.params[2].type != []const u8)
        {
            @compileError(
                "Invalid loader " ++
                    @typeName(L) ++
                    " - load must accept (*L, *LoadContext, []const u8)",
            );
        }

        if (info.return_type != LoadResult(A)) {
            @compileError(
                "Invalid loader " ++
                    @typeName(L) ++
                    " - load must return LoadResult(" ++
                    @typeName(A) ++ ")",
            );
        }

        const has_deinit = std.meta.hasMethod(L, "deinit");

        const gen = struct {
            fn load_(
                ptr: *anyopaque,
                context: *LoadContext,
                bytes: []const u8,
            ) LoadResult(anyopaque) {
                const v: *L = @ptrCast(@alignCast(ptr));
                // `A` is in scope here, so this is the only layer that
                // can erase the typed `*A` payload to `*anyopaque`.
                return switch (v.load(context, bytes)) {
                    .success => |p| .{ .success = @ptrCast(p) },
                    .load_failed => .load_failed,
                };
            }

            fn deinit_(ptr: *anyopaque) void {
                const v: *L = @ptrCast(@alignCast(ptr));
                v.deinit();
            }

            const vt: VTable = .{
                .load = load_,
                .deinit = if (has_deinit) deinit_ else null,
            };
        };

        return .{
            .type_id = typeId(A),
            .ptr = impl,
            .vtable = &gen.vt,
        };
    }

    pub fn deinit(self: *const Self) void {
        if (self.vtable.deinit) |d| d(self.ptr);
    }

    pub fn load(
        self: *const Self,
        context: *LoadContext,
        bytes: []const u8,
    ) LoadResult(anyopaque) {
        return self.vtable.load(self.ptr, context, bytes);
    }
};

pub const LoadContext = struct {
    allocator: std.mem.Allocator,
    server: *Server,
    // The URL the asset was loaded from (e.g. "file://a/b.gltf"),
    // so loaders can resolve relative sub-asset references. Empty
    // for contexts constructed outside the server pipeline.
    url: []const u8 = "",

    // Resolve a reference relative to this asset's URL directory:
    // "file://models/x.gltf" + "tex/a.png" -> "file://models/tex/a.png".
    // Caller owns the returned slice.
    pub fn resolve(self: *const LoadContext, allocator: std.mem.Allocator, ref: []const u8) []u8 {
        // Already a full URL?
        if (std.mem.indexOf(u8, ref, "://") != null) {
            return allocator.dupe(u8, ref) catch @panic("OOM");
        }

        const dir_end = std.mem.lastIndexOfScalar(u8, self.url, '/') orelse {
            return allocator.dupe(u8, ref) catch @panic("OOM");
        };

        return std.fmt.allocPrint(allocator, "{s}/{s}", .{ self.url[0..dir_end], ref }) catch @panic("OOM");
    }
};

// The result of a loader parsing an asset's bytes. The bytes were already
// fetched by the io pool, so the only outcomes are a parsed payload or a
// parse failure — "not found" and "read failed" are decided earlier on the io
// stage and recorded on the slot state, never returned here.
pub fn LoadResult(comptime T: type) type {
    return union(enum) {
        success: *T,
        load_failed,
    };
}

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

fn ctx(server: *Server) LoadContext {
    return .{ .allocator = testing.allocator, .server = server };
}

// Casts an erased success payload back to *T and frees it, mirroring what the
// server does once it owns the install path. Keeping this in the tests means
// std.testing.allocator flags any ownership mistake in a loader.
fn takeAndFree(comptime T: type, result: LoadResult(anyopaque)) T {
    const p: *T = @ptrCast(@alignCast(result.success));
    defer testing.allocator.destroy(p);

    return p.*;
}

// Parses a little-endian u32 from the byte slice. The payload is a standalone
// `allocator.create(u32)` — the ownership shape `AssetSlot.deinit_payload`
// expects. The loader does not own `bytes`; the io stage read and owns them.
const U32Loader = struct {
    pub fn load(_: *@This(), c: *LoadContext, bytes: []const u8) LoadResult(u32) {
        if (bytes.len < 4) return .load_failed;

        const v = c.allocator.create(u32) catch @panic("OOM");
        v.* =
            @as(u32, bytes[0]) |
            @as(u32, bytes[1]) << 8 |
            @as(u32, bytes[2]) << 16 |
            @as(u32, bytes[3]) << 24;

        return .{ .success = v };
    }
};

// Records what it observed so tests can assert context threading + deinit.
const SpyLoader = struct {
    deinited: bool = false,
    last_payload: ?usize = null,

    pub fn load(self: *@This(), c: *LoadContext, bytes: []const u8) LoadResult(u8) {
        if (bytes.len < 1) return .load_failed;

        const v = c.allocator.create(u8) catch @panic("OOM");
        v.* = bytes[0];
        self.last_payload = @intFromPtr(v);

        return .{ .success = v };
    }

    pub fn deinit(self: *@This()) void {
        self.deinited = true;
    }
};

const NoDeinitLoader = struct {
    pub fn load(_: *@This(), _: *LoadContext, _: []const u8) LoadResult(u8) {
        return .load_failed;
    }
};

test "Loader.load success erases *T and round-trips through *anyopaque" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var impl: U32Loader = .{};
    const loader = Loader.init(u32, U32Loader, &impl);
    defer loader.deinit();

    var c = ctx(&server);
    const result = loader.load(&c, &[_]u8{ 0x78, 0x56, 0x34, 0x12 });
    try testing.expect(result == .success);
    try testing.expectEqual(@as(u32, 0x12345678), takeAndFree(u32, result));
}

test "Loader.load erases the exact pointer (no copy of the payload)" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var impl: SpyLoader = .{};
    const loader = Loader.init(u8, SpyLoader, &impl);
    defer loader.deinit();

    var c = ctx(&server);
    const result = loader.load(&c, &[_]u8{42});
    try testing.expect(result == .success);
    try testing.expectEqual(impl.last_payload.?, @intFromPtr(result.success));
    try testing.expectEqual(@as(u8, 42), takeAndFree(u8, result));
}

test "Loader.load reports load_failed on a parse error" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var impl: U32Loader = .{};
    const loader = Loader.init(u32, U32Loader, &impl);
    defer loader.deinit();

    var c = ctx(&server);
    // Two bytes is too short for a u32.
    try testing.expect(loader.load(&c, &[_]u8{ 1, 2 }) == .load_failed);
}

test "Loader.deinit invokes impl deinit when present" {
    var impl: SpyLoader = .{};
    const loader = Loader.init(u8, SpyLoader, &impl);
    try testing.expect(!impl.deinited);
    loader.deinit();
    try testing.expect(impl.deinited);
}

test "Loader.deinit is a safe no-op when the impl has no deinit" {
    var impl: NoDeinitLoader = .{};
    const loader = Loader.init(u8, NoDeinitLoader, &impl);
    loader.deinit(); // must not crash
}

test "Loader.type_id is stamped from the asset type, not the loader type" {
    var u: U32Loader = .{};
    var s: SpyLoader = .{};
    const lu = Loader.init(u32, U32Loader, &u);
    const ls = Loader.init(u8, SpyLoader, &s);
    defer lu.deinit();
    defer ls.deinit();

    try testing.expectEqual(typeId(u32), lu.type_id);
    try testing.expectEqual(typeId(u8), ls.type_id);
    try testing.expect(lu.type_id != ls.type_id);
}

test "Distinct Loader instances of the same type are independent" {
    var a_impl: SpyLoader = .{};
    var b_impl: SpyLoader = .{};
    const la = Loader.init(u8, SpyLoader, &a_impl);
    const lb = Loader.init(u8, SpyLoader, &b_impl);

    try testing.expect(la.ptr != lb.ptr);

    la.deinit();
    try testing.expect(a_impl.deinited);
    try testing.expect(!b_impl.deinited);

    lb.deinit();
    try testing.expect(b_impl.deinited);
}
