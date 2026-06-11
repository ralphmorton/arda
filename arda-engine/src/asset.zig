const std = @import("std");
pub const Asset = @import("asset/asset.zig").Asset;
pub const Handle = @import("asset/asset.zig").Handle;
pub const RawHandle = @import("asset/asset.zig").RawHandle;
pub const Server = @import("asset/server.zig").Server;
pub const FileSource = @import("asset/file.zig").FileSource;
pub const LoadContext = @import("asset/loader.zig").LoadContext;
pub const LoadResult = @import("asset/loader.zig").LoadResult;

// Non-owning view onto the engine-owned `Server`, registered as
// an ECS resource so systems can take `Res(AssetServer)`. It has
// no `deinit`, so `Ecs.deinit` won't tear the server down — the
// engine deinits the real `Server` *after* the ECS has dropped
// all handle-holding components (see Engine.deinit ordering).
pub const AssetServer = struct {
    ptr: *Server,

    pub fn load(self: *const AssetServer, comptime T: type, url: []const u8) Handle(T) {
        return self.ptr.load(T, url);
    }

    // Insert a code-built asset. The payload is copied into
    // server-owned memory; the handle is immediately ready.
    pub fn insert(self: *const AssetServer, comptime T: type, value: T) Handle(T) {
        const payload = self.ptr.allocator.create(T) catch @panic("OOM");
        payload.* = value;
        return self.ptr.insert(T, payload);
    }
};

// ---- Tests ----------------------------------------------------------------

test {
    _ = @import("asset/asset.zig");
    _ = @import("asset/file.zig");
    _ = @import("asset/loader.zig");
    _ = @import("asset/server.zig");
    _ = @import("asset/source.zig");
}
