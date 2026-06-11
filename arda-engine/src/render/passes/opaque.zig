const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const hud_mod = @import("../hud.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// Forward opaque pass: HDR (+ depth) cleared, every batch drawn
// instanced. With MSAA the pass resolves into the single-sample
// HDR target.
pub fn record(r: *Renderer, gpu: *Gpu) void {
    _ = gpu;
    const frame = &r.frame;
    if (!frame.active) return;
    const pipeline = r.pip_forward orelse return;

    var color = std.mem.zeroes(c.WGPURenderPassColorAttachment);
    color.view = r.targets.hdr.view;
    color.depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED;
    color.resolveTarget = if (r.targets.hdr_resolved) |t| t.view else null;
    color.loadOp = c.WGPULoadOp_Clear;
    color.storeOp = c.WGPUStoreOp_Store;
    color.clearValue = .{ .r = 0.0, .g = 0.0, .b = 0.0, .a = 1.0 };

    var depth = std.mem.zeroes(c.WGPURenderPassDepthStencilAttachment);
    depth.view = r.targets.depth.view;
    depth.depthLoadOp = c.WGPULoadOp_Clear;
    depth.depthStoreOp = c.WGPUStoreOp_Store;
    depth.depthClearValue = 0.0; // reverse-Z

    const tsw = r.hud.timestampWrites(.opaque_);

    var desc = std.mem.zeroes(c.WGPURenderPassDescriptor);
    desc.label = renderer_mod.wgpuStr("opaque");
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = @ptrCast(&color);
    desc.depthStencilAttachment = &depth;
    desc.timestampWrites = &tsw;

    const pass = c.wgpuCommandEncoderBeginRenderPass(frame.encoder, &desc);
    defer {
        c.wgpuRenderPassEncoderEnd(pass);
        c.wgpuRenderPassEncoderRelease(pass);
    }

    c.wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 0, r.bg_frame, 0, null);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 2, r.bg_draw, 0, null);

    var bound_material: c.WGPUBindGroup = null;
    for (frame.batches) |batch| {
        if (batch.material_bg != bound_material) {
            c.wgpuRenderPassEncoderSetBindGroup(pass, 1, batch.material_bg, 0, null);
            bound_material = batch.material_bg;
        }
        c.wgpuRenderPassEncoderSetVertexBuffer(pass, 0, batch.vbuf, 0, c.WGPU_WHOLE_SIZE);
        c.wgpuRenderPassEncoderSetIndexBuffer(pass, batch.ibuf, c.WGPUIndexFormat_Uint32, 0, c.WGPU_WHOLE_SIZE);
        c.wgpuRenderPassEncoderDrawIndexed(pass, batch.index_count, batch.instance_count, 0, 0, batch.first_instance);
    }
}
