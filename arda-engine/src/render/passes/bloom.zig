const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");
const targets_mod = @import("../targets.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

const MAX_LEVELS: usize = 5;

// Bloom chain on the resolved HDR: threshold + progressive
// downsample, then additive tent upsample. Returns the half-res
// bloom texture view for the tonemap composite, or null when
// disabled/unavailable. Textures come from the transient pool.
pub fn record(r: *Renderer, gpu: *Gpu) ?c.WGPUTextureView {
    const frame = &r.frame;
    if (!frame.active) return null;
    if (!r.settings.bloom_enabled) return null;
    const pip_first = r.pip_bloom_first orelse return null;
    const pip_down = r.pip_bloom_down orelse return null;
    const pip_up = r.pip_bloom_up orelse return null;

    // Mip chain sizes: w/2, w/4, ... (stop before tiny).
    var levels: [MAX_LEVELS]targets_mod.Target = undefined;
    var count: usize = 0;
    var w = r.targets.w / 2;
    var h = r.targets.h / 2;
    while (count < MAX_LEVELS and w >= 8 and h >= 8) : (count += 1) {
        levels[count] = r.targets.pool.acquire(gpu, .{
            .w = w,
            .h = h,
            .format = targets_mod.HDR_FORMAT,
            .usage = c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding,
        });
        w /= 2;
        h /= 2;
    }
    if (count == 0) return null;

    const first_tsw = r.hud.timestampWrites(.bloom);

    // Downsample chain.
    for (0..count) |i| {
        const src_view = if (i == 0) r.targets.sceneColor().view else levels[i - 1].view;
        const pipeline = if (i == 0) pip_first else pip_down;
        runPass(r, gpu, pipeline, src_view, levels[i].view, false, if (i == 0) &first_tsw else null);
    }

    // Additive upsample back down the chain.
    var i: usize = count - 1;
    while (i > 0) : (i -= 1) {
        runPass(r, gpu, pip_up, levels[i].view, levels[i - 1].view, true, null);
    }

    return levels[0].view;
}

fn runPass(
    r: *Renderer,
    gpu: *Gpu,
    pipeline: c.WGPURenderPipeline,
    src: c.WGPUTextureView,
    dst: c.WGPUTextureView,
    additive: bool,
    tsw: ?*const c.WGPUPassTimestampWrites,
) void {
    var entries: [2]c.WGPUBindGroupEntry = undefined;
    for (&entries) |*e| e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
    entries[0].binding = 0;
    entries[0].textureView = src;
    entries[1].binding = 1;
    entries[1].sampler = r.sampler_clamp;

    var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
    bg_desc.label = renderer_mod.wgpuStr("bloom bind group");
    bg_desc.layout = r.bgl_bloom;
    bg_desc.entryCount = entries.len;
    bg_desc.entries = &entries;
    const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
    defer c.wgpuBindGroupRelease(bg);

    var color = std.mem.zeroes(c.WGPURenderPassColorAttachment);
    color.view = dst;
    color.depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp = if (additive) c.WGPULoadOp_Load else c.WGPULoadOp_Clear;
    color.storeOp = c.WGPUStoreOp_Store;
    color.clearValue = .{ .r = 0, .g = 0, .b = 0, .a = 1 };

    var desc = std.mem.zeroes(c.WGPURenderPassDescriptor);
    desc.label = renderer_mod.wgpuStr("bloom");
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = @ptrCast(&color);
    if (tsw) |t| desc.timestampWrites = t;

    const pass = c.wgpuCommandEncoderBeginRenderPass(r.frame.encoder, &desc);
    c.wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    c.wgpuRenderPassEncoderSetBindGroup(pass, 0, bg, 0, null);
    c.wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    c.wgpuRenderPassEncoderEnd(pass);
    c.wgpuRenderPassEncoderRelease(pass);
}
