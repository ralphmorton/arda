const std = @import("std");
const Rc = @import("../util/rc.zig").Rc;
const Server = @import("server.zig").Server;
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;

// A typed handle to an asset loaded by the asset
// server.
pub fn Handle(comptime T: type) type {
    return struct {
        const Self = @This();

        raw: RawHandle,

        pub fn deinit(self: Self) void {
            self.raw.deinit();
        }

        // Copy this handle, bumping the reference
        // count.
        pub fn retain(self: Self) Self {
            return .{ .raw = self.raw.retain() };
        }

        // Get an erased copy of this handle,
        // bumping the reference count.
        pub fn erase(self: Self) RawHandle {
            return self.raw.retain();
        }

        // Get the underlying asset for the handle.
        pub fn get(self: *const Self) Asset(T) {
            const v = self.raw.value();
            return v.server.getTyped(T, v.id).?;
        }
    };
}

// A raw handle to an asset loaded by the asset
// server.
pub const RawHandle = Rc(struct {
    server: *Server,
    id: u64,
    pub fn deinit(self: @This()) void {
        self.server.destroy(self.id);
    }
});

// An asset loaded by the asset server. Asset
// handles are returned synchronousl, but
// asset loading is asynchronous - this type
// reflects the current state of the asset.
pub fn Asset(comptime T: type) type {
    return union(enum) {
        pending,
        not_found,
        read_failed,
        load_failed,
        ready: *const T,
    };
}

// An asset slot for use in the asset server's
// storage.
pub const AssetSlot = struct {
    const Self = @This();

    pub const State = enum(u8) { pending, ready, not_found, read_failed, load_failed };

    id: u64,
    type_id: TypeId,
    type_name: []const u8,
    url: []const u8,
    state: std.atomic.Value(State),
    payload: std.atomic.Value(?*anyopaque),
    deinit_payload: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) void,

    pub fn init(
        comptime T: type,
        id: u64,
        url: []const u8,
    ) Self {
        const deinit_payload = struct {
            fn f(ptr: *anyopaque, allocator: std.mem.Allocator) void {
                const v: *T = @ptrCast(@alignCast(ptr));
                if (std.meta.hasMethod(T, "deinit")) v.deinit();
                allocator.destroy(v);
            }
        }.f;

        return .{
            .id = id,
            .type_id = typeId(T),
            .type_name = @typeName(T),
            .url = url,
            .state = .init(.pending),
            .payload = .init(null),
            .deinit_payload = deinit_payload,
        };
    }

    pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
        // If the asset data has been loaded, deinit it.
        if (self.payload.load(.acquire)) |p| self.deinit_payload(p, allocator);

        // Free url
        allocator.free(self.url);
    }

    pub fn into(self: *const Self, comptime T: type) Asset(T) {
        switch (self.state.load(.acquire)) {
            .pending => return .pending,
            .ready => {
                const ptr = self.payload.load(.acquire).?;
                return .{ .ready = @ptrCast(@alignCast(ptr)) };
            },
            .not_found => return .not_found,
            .read_failed => return .read_failed,
            .load_failed => return .load_failed,
        }
    }
};
