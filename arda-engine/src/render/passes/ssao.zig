const std = @import("std");
const c = @import("c");
const gpu_mod = @import("../gpu.zig");
const renderer_mod = @import("../renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;

// SSAO compute: occlusion from the prepass depth, then a box blur.
// Output lands in targets.ssao, bound at group-0 binding 12 by the
// forward pass (which multiplies it into the ambient/IBL term).
pub fn record(r: *Renderer, gpu: *Gpu) void {
    const frame = &r.frame;
    if (!frame.active) return;
    if (!r.settings.ssao_enabled) return;
    const pip_ssao = r.pip_ssao orelse return;
    const pip_blur = r.pip_ssao_blur orelse return;

    const w = r.targets.w;
    const h = r.targets.h;

    const tsw = r.hud.timestampWrites(.ssao);
    const pass = c.wgpuCommandEncoderBeginComputePass(frame.encoder, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("ssao"),
        .timestampWrites = &tsw,
    });

    // Main pass: bindings 0 (camera), 1 (depth), 2 (raw out).
    {
        var entries: [3]c.WGPUBindGroupEntry = undefined;
        for (&entries) |*e| e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
        entries[0].binding = 0;
        entries[0].buffer = r.camera_ubo;
        entries[0].size = c.WGPU_WHOLE_SIZE;
        entries[1].binding = 1;
        entries[1].textureView = r.targets.prepass_depth.view;
        entries[2].binding = 2;
        entries[2].textureView = r.targets.ssao_raw.view;

        const bgl = c.wgpuComputePipelineGetBindGroupLayout(pip_ssao, 0);
        defer c.wgpuBindGroupLayoutRelease(bgl);
        var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
        bg_desc.label = renderer_mod.wgpuStr("ssao bind group");
        bg_desc.layout = bgl;
        bg_desc.entryCount = entries.len;
        bg_desc.entries = &entries;
        const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
        defer c.wgpuBindGroupRelease(bg);

        c.wgpuComputePassEncoderSetPipeline(pass, pip_ssao);
        c.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, null);
        c.wgpuComputePassEncoderDispatchWorkgroups(pass, (w + 7) / 8, (h + 7) / 8, 1);
    }

    // Blur: bindings 3 (raw in), 4 (blurred out).
    {
        var entries: [2]c.WGPUBindGroupEntry = undefined;
        for (&entries) |*e| e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
        entries[0].binding = 3;
        entries[0].textureView = r.targets.ssao_raw.view;
        entries[1].binding = 4;
        entries[1].textureView = r.targets.ssao.view;

        const bgl = c.wgpuComputePipelineGetBindGroupLayout(pip_blur, 0);
        defer c.wgpuBindGroupLayoutRelease(bgl);
        var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
        bg_desc.label = renderer_mod.wgpuStr("ssao blur bind group");
        bg_desc.layout = bgl;
        bg_desc.entryCount = entries.len;
        bg_desc.entries = &entries;
        const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
        defer c.wgpuBindGroupRelease(bg);

        c.wgpuComputePassEncoderSetPipeline(pass, pip_blur);
        c.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, null);
        c.wgpuComputePassEncoderDispatchWorkgroups(pass, (w + 7) / 8, (h + 7) / 8, 1);
    }

    c.wgpuComputePassEncoderEnd(pass);
    c.wgpuComputePassEncoderRelease(pass);
}
