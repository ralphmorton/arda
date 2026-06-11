const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// Depth-only passes over the shadow casters, one per cascade.
// Reuses the frame's instance buffer and batches; the per-cascade
// view-proj comes from the group-3 pass UBO.
pub fn record(r: *Renderer, gpu: *Gpu) void {
    _ = gpu;
    const frame = &r.frame;
    if (!frame.active) return;
    if (frame.scene.sun_shadows == 0) return;
    const pipeline = r.pip_shadow orelse return;

    const count = r.cascadeCount();
    for (0..count) |ci| {
        var depth = std.mem.zeroes(c.WGPURenderPassDepthStencilAttachment);
        depth.view = r.shadow_layer_views[ci];
        depth.depthLoadOp = c.WGPULoadOp_Clear;
        depth.depthStoreOp = c.WGPUStoreOp_Store;
        depth.depthClearValue = 0.0; // reverse-Z

        // One HUD slot covers the whole cascade set; timestamp only
        // the first pass begin and the last pass end would need two
        // descriptors, so just measure cascade 0.
        var tsw: c.WGPUPassTimestampWrites = undefined;
        var desc = std.mem.zeroes(c.WGPURenderPassDescriptor);
        desc.label = renderer_mod.wgpuStr("shadow cascade");
        desc.colorAttachmentCount = 0;
        desc.colorAttachments = null;
        desc.depthStencilAttachment = &depth;
        if (ci == 0) {
            tsw = r.hud.timestampWrites(.shadow);
            desc.timestampWrites = &tsw;
        }

        const pass = c.wgpuCommandEncoderBeginRenderPass(frame.encoder, &desc);

        c.wgpuRenderPassEncoderSetPipeline(pass, pipeline);
        // Groups 0/1 are empty placeholders: the frame group must
        // not be bound here (it samples the atlas being written).
        c.wgpuRenderPassEncoderSetBindGroup(pass, 0, r.bg_empty, 0, null);
        c.wgpuRenderPassEncoderSetBindGroup(pass, 1, r.bg_empty, 0, null);
        c.wgpuRenderPassEncoderSetBindGroup(pass, 2, r.bg_draw, 0, null);
        c.wgpuRenderPassEncoderSetBindGroup(pass, 3, r.pass_bgs[1 + ci], 0, null);

        for (frame.batches) |batch| {
            c.wgpuRenderPassEncoderSetVertexBuffer(pass, 0, batch.vbuf, 0, c.WGPU_WHOLE_SIZE);
            c.wgpuRenderPassEncoderSetIndexBuffer(pass, batch.ibuf, c.WGPUIndexFormat_Uint32, 0, c.WGPU_WHOLE_SIZE);
            c.wgpuRenderPassEncoderDrawIndexed(pass, batch.index_count, batch.instance_count, 0, 0, batch.first_instance);
        }

        c.wgpuRenderPassEncoderEnd(pass);
        c.wgpuRenderPassEncoderRelease(pass);
    }
}
