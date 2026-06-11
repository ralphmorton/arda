const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// Camera depth pre-pass into the single-sample prepass target.
// Drives SSAO; with MSAA off it could also seed the forward pass
// depth, but the forward pass keeps its own (possibly MSAA) depth
// for simplicity.
pub fn record(r: *Renderer, gpu: *Gpu) void {
    _ = gpu;
    const frame = &r.frame;
    if (!frame.active) return;
    const pipeline = r.pip_prepass orelse return;

    var depth = std.mem.zeroes(c.WGPURenderPassDepthStencilAttachment);
    depth.view = r.targets.prepass_depth.view;
    depth.depthLoadOp = c.WGPULoadOp_Clear;
    depth.depthStoreOp = c.WGPUStoreOp_Store;
    depth.depthClearValue = 0.0; // reverse-Z

    const tsw = r.hud.timestampWrites(.prepass);

    var desc = std.mem.zeroes(c.WGPURenderPassDescriptor);
    desc.label = renderer_mod.wgpuStr("depth prepass");
    desc.depthStencilAttachment = &depth;
    desc.timestampWrites = &tsw;

    const pass = c.wgpuCommandEncoderBeginRenderPass(frame.encoder, &desc);

    c.wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 0, r.bg_frame, 0, null);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 1, r.bg_default_material, 0, null);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 2, r.bg_draw, 0, null);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 3, r.pass_bgs[0], 0, null);

    for (frame.batches) |batch| {
        c.wgpuRenderPassEncoderSetVertexBuffer(pass, 0, batch.vbuf, 0, c.WGPU_WHOLE_SIZE);
        c.wgpuRenderPassEncoderSetIndexBuffer(pass, batch.ibuf, c.WGPUIndexFormat_Uint32, 0, c.WGPU_WHOLE_SIZE);
        c.wgpuRenderPassEncoderDrawIndexed(pass, batch.index_count, batch.instance_count, 0, 0, batch.first_instance);
    }

    c.wgpuRenderPassEncoderEnd(pass);
    c.wgpuRenderPassEncoderRelease(pass);
}
