const std = @import("std");

// Asset source interface, via which different sourcing
// mechanisms can be made available. Each asset source
// is associated with a URL schema, by which they are
// selected by the asset server when `load` is called.
pub const Source = struct {
    const Self = @This();

    const VTable = struct {
        open: *const fn (
            i: *anyopaque,
            io: std.Io,
            allocator: std.mem.Allocator,
            path: []const u8,
        ) OpenResult,
        deinit: ?*const fn (*anyopaque) void,
    };

    ptr: *anyopaque,
    vtable: *const VTable,

    pub fn init(
        comptime T: type,
        impl: *T,
    ) Self {
        if (!std.meta.hasMethod(T, "open")) {
            @compileError("Invalid source " ++ @typeName(T) ++ " - must define open");
        }

        const Fn = @TypeOf(@field(T, "open"));
        const info = @typeInfo(Fn).@"fn";

        if (info.params.len != 4 or
            info.params[0].type != *T or
            info.params[1].type != std.Io or
            info.params[2].type != std.mem.Allocator or
            info.params[3].type != []const u8)
        {
            @compileError("Invalid source " ++ @typeName(T) ++ " - open must accept (*T, Io, Allocator, []const u8)");
        }

        if (info.return_type != OpenResult) {
            @compileError("Invalid source " ++ @typeName(T) ++ " - open must return OpenResult");
        }

        const has_deinit = std.meta.hasMethod(T, "deinit");

        const gen = struct {
            fn open_(
                ptr: *anyopaque,
                io: std.Io,
                allocator: std.mem.Allocator,
                path: []const u8,
            ) OpenResult {
                const v: *T = @ptrCast(@alignCast(ptr));
                return v.open(io, allocator, path);
            }

            fn deinit_(ptr: *anyopaque) void {
                const v: *T = @ptrCast(@alignCast(ptr));
                v.deinit();
            }

            const vt: VTable = .{
                .open = open_,
                .deinit = if (has_deinit) deinit_ else null,
            };
        };

        return .{ .ptr = impl, .vtable = &gen.vt };
    }

    pub fn deinit(self: *const Self) void {
        if (self.vtable.deinit) |d| d(self.ptr);
    }

    pub fn open(
        self: *const Self,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        return self.vtable.open(self.ptr, io, allocator, path);
    }
};

pub const OpenResult = union(enum) {
    success: AssetReader,
    not_found,
    open_error: anyerror,
};

// An asset reader, from which raw asset data can be read.
pub const AssetReader = struct {
    const Self = @This();

    reader: *std.Io.Reader,
    size_hint: ?u64,
    ctx: ?*anyopaque,
    close: ?*const fn (ptr: *anyopaque) void,

    pub fn deinit(self: *const Self) void {
        if (self.close) |close| {
            if (self.ctx) |ctx| close(ctx);
        }
    }

    pub fn readAll(self: *const Self, allocator: std.mem.Allocator) ?[]u8 {
        return self.reader.allocRemaining(allocator, .unlimited) catch |e| switch (e) {
            error.OutOfMemory => @panic("OOM"),
            error.ReadFailed, error.StreamTooLong => null,
        };
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

// Source backed by a fixed in-memory byte slice. Owns the Reader so the
// pointer handed out in AssetReader stays valid until close().
const MockSource = struct {
    payload: []const u8,
    reader: std.Io.Reader = undefined,
    closed: bool = false,
    deinited: bool = false,

    fn closeCb(ptr: *anyopaque) void {
        const self: *MockSource = @ptrCast(@alignCast(ptr));
        self.closed = true;
    }

    pub fn open(
        self: *MockSource,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        _ = io;
        _ = allocator;
        if (std.mem.eql(u8, path, "missing")) return .not_found;
        if (std.mem.eql(u8, path, "boom")) return .{ .open_error = error.AccessDenied };

        self.reader = std.Io.Reader.fixed(self.payload);
        return .{ .success = .{
            .reader = &self.reader,
            .size_hint = self.payload.len,
            .ctx = self,
            .close = closeCb,
        } };
    }

    pub fn deinit(self: *MockSource) void {
        self.deinited = true;
    }
};

// Source with no deinit method — exercises the optional-vtable branch.
const NoDeinitSource = struct {
    pub fn open(
        self: *NoDeinitSource,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        _ = self;
        _ = io;
        _ = allocator;
        _ = path;
        return .not_found;
    }
};

test "Source.open dispatches through the vtable and AssetReader.readAll slurps" {
    var mock: MockSource = .{ .payload = "hello asset system" };
    const src = Source.init(MockSource, &mock);

    const res = src.open(testing.io, testing.allocator, "any/path");
    try testing.expect(res == .success);

    const reader = res.success;
    try testing.expectEqual(@as(?u64, mock.payload.len), reader.size_hint);

    const bytes = reader.readAll(testing.allocator) orelse return error.TestUnexpectedResult;
    defer testing.allocator.free(bytes);
    try testing.expectEqualSlices(u8, "hello asset system", bytes);
}

test "AssetReader.deinit routes close(ctx) to the owning source" {
    var mock: MockSource = .{ .payload = "x" };
    const src = Source.init(MockSource, &mock);

    const reader = src.open(testing.io, testing.allocator, "p").success;
    try testing.expect(!mock.closed);
    reader.deinit();
    try testing.expect(mock.closed);
}

test "AssetReader.readAll returns null on read failure (no error, no panic)" {
    var failing = std.Io.Reader.failing;
    const reader: AssetReader = .{
        .reader = &failing,
        .size_hint = null,
        .ctx = null,
        .close = null,
    };
    try testing.expectEqual(@as(?[]u8, null), reader.readAll(testing.allocator));
}

test "AssetReader supports chunked reads; readAll consumes only the remainder" {
    var r = std.Io.Reader.fixed("0123456789");
    const reader: AssetReader = .{
        .reader = &r,
        .size_hint = 10,
        .ctx = null,
        .close = null,
    };

    const head = try reader.reader.take(4);
    try testing.expectEqualSlices(u8, "0123", head);

    const rest = reader.readAll(testing.allocator) orelse return error.TestUnexpectedResult;
    defer testing.allocator.free(rest);
    try testing.expectEqualSlices(u8, "456789", rest);
}

test "AssetReader.deinit is a safe no-op when close or ctx is null" {
    var r = std.Io.Reader.fixed("");

    const no_close: AssetReader = .{ .reader = &r, .size_hint = null, .ctx = null, .close = null };
    no_close.deinit();

    // close present but ctx null must not invoke the callback.
    const Trap = struct {
        fn cb(_: *anyopaque) void {
            std.debug.panic("close invoked with null ctx", .{});
        }
    };
    const no_ctx: AssetReader = .{ .reader = &r, .size_hint = null, .ctx = null, .close = Trap.cb };
    no_ctx.deinit();
}

test "Source.open propagates not_found and open_error payload" {
    var mock: MockSource = .{ .payload = "" };
    const src = Source.init(MockSource, &mock);

    try testing.expect(src.open(testing.io, testing.allocator, "missing") == .not_found);

    const res = src.open(testing.io, testing.allocator, "boom");
    try testing.expect(res == .open_error);
    try testing.expectEqual(@as(anyerror, error.AccessDenied), res.open_error);
}

test "Source.deinit invokes impl deinit when present" {
    var mock: MockSource = .{ .payload = "" };
    const src = Source.init(MockSource, &mock);
    try testing.expect(!mock.deinited);
    src.deinit();
    try testing.expect(mock.deinited);
}

test "Source.deinit is a safe no-op when the impl has no deinit" {
    var impl: NoDeinitSource = .{};
    const src = Source.init(NoDeinitSource, &impl);
    src.deinit();
}
