const std = @import("std");
pub const Commands = @import("ecs/ecs.zig").Commands;
pub const Ecs = @import("ecs/ecs.zig").Ecs;
pub const Entity = @import("ecs/entity.zig").Entity;
pub const SystemGraph = @import("ecs/graph.zig").SystemGraph;
pub const Phase = @import("ecs/phase.zig").Phase;
pub const Read = @import("ecs/query.zig").Read;
pub const View = @import("ecs/query.zig").View;
pub const Write = @import("ecs/query.zig").Write;
pub const Res = @import("ecs/resource.zig").Res;
pub const ResMut = @import("ecs/resource.zig").ResMut;

// ---- Tests ----------------------------------------------------------------

test {
    _ = @import("ecs/access.zig");
    _ = @import("ecs/component.zig");
    _ = @import("ecs/ecs.zig");
    _ = @import("ecs/entity.zig");
    _ = @import("ecs/frame_state.zig");
    _ = @import("ecs/graph.zig");
    _ = @import("ecs/in_flight.zig");
    _ = @import("ecs/phase.zig");
    _ = @import("ecs/query.zig");
    _ = @import("ecs/resource.zig");
    _ = @import("ecs/schedule.zig");
    _ = @import("ecs/system.zig");
}
