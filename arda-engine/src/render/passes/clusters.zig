const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// Light-assignment compute dispatch. Skipped entirely when no
// local lights were extracted this frame (the forward shader's
// cluster path is gated on scene.light_count).
pub fn record(r: *Renderer, gpu: *Gpu) void {
    const frame = &r.frame;
    if (!frame.active) return;
    if (frame.scene.light_count == 0) return;
    const pipeline = r.pip_cluster orelse return;

    var entries: [5]c.WGPUBindGroupEntry = undefined;
    for (&entries, 0..) |*e, i| {
        e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
        e.binding = @intCast(i);
        e.size = c.WGPU_WHOLE_SIZE;
    }
    entries[0].buffer = r.camera_ubo;
    entries[1].buffer = r.scene_ubo;
    entries[2].buffer = r.lights_buf;
    entries[3].buffer = r.cluster_ranges_buf;
    entries[4].buffer = r.cluster_indices_buf;

    const bgl = c.wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    defer c.wgpuBindGroupLayoutRelease(bgl);

    var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
    bg_desc.label = renderer_mod.wgpuStr("cluster bind group");
    bg_desc.layout = bgl;
    bg_desc.entryCount = entries.len;
    bg_desc.entries = &entries;
    const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
    defer c.wgpuBindGroupRelease(bg);

    const tsw = r.hud.timestampWrites(.clusters);
    const pass = c.wgpuCommandEncoderBeginComputePass(frame.encoder, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("light assignment"),
        .timestampWrites = &tsw,
    });

    const dims = r.settings.cluster_dims;
    const cluster_count = dims[0] * dims[1] * dims[2];

    c.wgpuComputePassEncoderSetPipeline(pass, pipeline);
    c.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, null);
    c.wgpuComputePassEncoderDispatchWorkgroups(pass, (cluster_count + 63) / 64, 1, 1);
    c.wgpuComputePassEncoderEnd(pass);
    c.wgpuComputePassEncoderRelease(pass);
}
