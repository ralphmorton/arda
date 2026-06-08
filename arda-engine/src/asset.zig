const std = @import("std");
pub const Asset = @import("asset/asset.zig").Asset;
pub const Handle = @import("asset/asset.zig").Handle;
pub const RawHandle = @import("asset/asset.zig").RawHandle;
pub const Server = @import("asset/server.zig").Server;

// ---- Tests ----------------------------------------------------------------

test {
    _ = @import("asset/asset.zig");
    _ = @import("asset/file.zig");
    _ = @import("asset/loader.zig");
    _ = @import("asset/server.zig");
    _ = @import("asset/source.zig");
}
