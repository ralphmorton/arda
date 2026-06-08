const std = @import("std");

test {
    _ = @import("asset.zig");
    _ = @import("ecs.zig");
    _ = @import("math.zig");
    _ = @import("render.zig");
    _ = @import("root.zig");
    _ = @import("tasks.zig");
    _ = @import("util/mpmc.zig");
    _ = @import("util/rc.zig");
    _ = @import("util/spmc.zig");
    _ = @import("util/type.zig");
}
