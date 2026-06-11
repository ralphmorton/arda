const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// Tonemap + present: samples the (resolved) HDR scene color, adds
// bloom, and writes the swapchain. The bind group is created per
// frame: it is cheap, and the sources can be transients.
pub fn record(r: *Renderer, gpu: *Gpu, source_view: c.WGPUTextureView, bloom_view: ?c.WGPUTextureView) void {
    const frame = &r.frame;
    if (!frame.active) return;
    const pipeline = r.pip_tonemap orelse return;

    var entries: [4]c.WGPUBindGroupEntry = undefined;
    for (&entries, 0..) |*e, i| {
        e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
        e.binding = @intCast(i);
        e.size = c.WGPU_WHOLE_SIZE;
    }
    entries[0].buffer = r.scene_ubo;
    entries[1].textureView = source_view;
    entries[2].sampler = r.sampler_clamp;
    entries[3].textureView = bloom_view orelse r.tex_black.view;

    var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
    bg_desc.label = renderer_mod.wgpuStr("tonemap bind group");
    bg_desc.layout = r.bgl_post;
    bg_desc.entryCount = entries.len;
    bg_desc.entries = &entries;

    const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
    defer c.wgpuBindGroupRelease(bg);

    var color = std.mem.zeroes(c.WGPURenderPassColorAttachment);
    color.view = frame.surface_view;
    color.depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp = c.WGPULoadOp_Clear;
    color.storeOp = c.WGPUStoreOp_Store;
    color.clearValue = .{ .r = 0, .g = 0, .b = 0, .a = 1 };

    const tsw = r.hud.timestampWrites(.tonemap);

    var desc = std.mem.zeroes(c.WGPURenderPassDescriptor);
    desc.label = renderer_mod.wgpuStr("tonemap");
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = @ptrCast(&color);
    desc.timestampWrites = &tsw;

    const pass = c.wgpuCommandEncoderBeginRenderPass(frame.encoder, &desc);
    c.wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, null);
    c.wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    c.wgpuRenderPassEncoderEnd(pass);
    c.wgpuRenderPassEncoderRelease(pass);
}
