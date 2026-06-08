const std = @import("std");
const ecs = @import("ecs.zig");
const gpu = @import("render/gpu.zig");

pub const Gpu = gpu.Gpu;
pub const Error = gpu.Error;

// Temp
pub const triangle = @import("render/triangle.zig");

/// Render graph, built by the engine and run at the
/// end of every tick.
pub fn buildGraph(allocator: std.mem.Allocator) ecs.SystemGraph {
    var graph = ecs.SystemGraph.init(allocator);
    graph.addSystem("render", render);

    return graph;
}

fn render(
    g: *ecs.ResMut(Gpu),
    // Temp
    tri: *ecs.ResMut(triangle.Triangle),
) void {
    tri.get().render(g.get()) catch |e| std.log.err("render: {}", .{e});
}

// ---- Tests ----------------------------------------------------------------

test {
    _ = @import("render/gpu.zig");
}
