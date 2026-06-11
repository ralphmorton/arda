const std = @import("std");
const c = @import("c");
const caches_mod = @import("caches.zig");
const gpu_mod = @import("gpu.zig");
const renderer_mod = @import("renderer.zig");

const Gpu = gpu_mod.Gpu;
const Renderer = renderer_mod.Renderer;
const wgpuStr = renderer_mod.wgpuStr;

pub const ENV_CUBE_SIZE: u32 = 128;
pub const IRRADIANCE_SIZE: u32 = 32;
pub const PREFILTER_SIZE: u32 = 128;
pub const PREFILTER_MIPS: u32 = 6; // 128 .. 4
pub const BRDF_LUT_SIZE: u32 = 512;

// Bake the three IBL products from an equirect environment view:
// diffuse irradiance cube, GGX-prefiltered specular cube (roughness
// over mips), and the split-sum BRDF LUT. One submit; results are
// installed on the renderer (group 0 rebinds next frame).
pub fn bake(r: *Renderer, gpu: *Gpu, equirect_view: c.WGPUTextureView) void {
    const module = r.shaders.createModule(gpu, "ibl.wgsl") orelse {
        std.log.err("ibl: bake shader failed to compile; keeping placeholders", .{});
        return;
    };
    defer c.wgpuShaderModuleRelease(module);

    const pip_equirect = computePipeline(gpu, module, "equirect_to_cube") orelse return;
    defer c.wgpuComputePipelineRelease(pip_equirect);
    const pip_irradiance = computePipeline(gpu, module, "irradiance") orelse return;
    defer c.wgpuComputePipelineRelease(pip_irradiance);
    const pip_prefilter = computePipeline(gpu, module, "prefilter") orelse return;
    defer c.wgpuComputePipelineRelease(pip_prefilter);
    const pip_brdf = computePipeline(gpu, module, "brdf_lut") orelse return;
    defer c.wgpuComputePipelineRelease(pip_brdf);

    // Working env cube (released after the bake) + the products.
    const env_cube = createCube(gpu, "ibl env cube", ENV_CUBE_SIZE, 1);
    defer c.wgpuTextureRelease(env_cube);
    const irradiance_cube = createCube(gpu, "ibl irradiance", IRRADIANCE_SIZE, 1);
    const prefiltered_cube = createCube(gpu, "ibl prefiltered", PREFILTER_SIZE, PREFILTER_MIPS);
    const brdf_lut = createLut(gpu);

    const env_cube_view = cubeView(env_cube, "env cube view", 0, 1);
    defer c.wgpuTextureViewRelease(env_cube_view);

    const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, &.{
        .nextInChain = null,
        .label = wgpuStr("ibl bake"),
    });

    // Per-mip roughness params for the prefilter dispatches.
    var param_bufs: [PREFILTER_MIPS]c.WGPUBuffer = undefined;
    for (0..PREFILTER_MIPS) |m| {
        const params = [4]f32{
            @as(f32, @floatFromInt(m)) / @as(f32, @floatFromInt(PREFILTER_MIPS - 1)),
            0,
            0,
            0,
        };
        param_bufs[m] = caches_mod.createBuffer(gpu, "prefilter params", 16, c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        c.wgpuQueueWriteBuffer(gpu.queue, param_bufs[m], 0, &params, 16);
    }
    defer for (param_bufs) |b| c.wgpuBufferRelease(b);

    // equirect -> env cube.
    {
        const dst = arrayView(env_cube, "env storage", 0);
        defer c.wgpuTextureViewRelease(dst);
        // No sampler: the kernel uses textureLoad (rgba32float is
        // not filterable on the portable floor).
        const entries = [_]BgEntry{
            .{ .binding = 0, .texture = equirect_view },
            .{ .binding = 2, .texture = dst },
        };
        dispatch(gpu, encoder, pip_equirect, &entries, ENV_CUBE_SIZE, ENV_CUBE_SIZE, 6);
    }

    // Irradiance convolution.
    {
        const dst = arrayView(irradiance_cube, "irradiance storage", 0);
        defer c.wgpuTextureViewRelease(dst);
        const entries = [_]BgEntry{
            .{ .binding = 3, .texture = env_cube_view },
            .{ .binding = 1, .sampler = r.sampler_clamp },
            .{ .binding = 4, .texture = dst },
        };
        dispatch(gpu, encoder, pip_irradiance, &entries, IRRADIANCE_SIZE, IRRADIANCE_SIZE, 6);
    }

    // Specular prefilter, one dispatch per mip.
    for (0..PREFILTER_MIPS) |m| {
        const dst = arrayView(prefiltered_cube, "prefilter storage", @intCast(m));
        defer c.wgpuTextureViewRelease(dst);
        const size = PREFILTER_SIZE >> @intCast(m);
        const entries = [_]BgEntry{
            .{ .binding = 3, .texture = env_cube_view },
            .{ .binding = 1, .sampler = r.sampler_clamp },
            .{ .binding = 5, .texture = dst },
            .{ .binding = 6, .buffer = param_bufs[m] },
        };
        dispatch(gpu, encoder, pip_prefilter, &entries, size, size, 6);
    }

    // BRDF LUT.
    const lut_view = c.wgpuTextureCreateView(brdf_lut, null) orelse @panic("view create failed");
    {
        const entries = [_]BgEntry{
            .{ .binding = 7, .texture = lut_view },
        };
        dispatch(gpu, encoder, pip_brdf, &entries, BRDF_LUT_SIZE, BRDF_LUT_SIZE, 1);
    }

    const cmd = c.wgpuCommandEncoderFinish(encoder, &.{
        .nextInChain = null,
        .label = wgpuStr("ibl bake cmd"),
    });
    c.wgpuCommandEncoderRelease(encoder);
    const cmds = [_]c.WGPUCommandBuffer{cmd};
    c.wgpuQueueSubmit(gpu.queue, cmds.len, &cmds);
    c.wgpuCommandBufferRelease(cmd);

    // Install the products (releasing any previous bake).
    r.installIbl(
        irradiance_cube,
        cubeView(irradiance_cube, "irradiance cube", 0, 1),
        prefiltered_cube,
        cubeView(prefiltered_cube, "prefiltered cube", 0, PREFILTER_MIPS),
        brdf_lut,
        lut_view,
        PREFILTER_MIPS,
    );

    std.log.info("ibl: environment baked", .{});
}

// Generate a simple procedural sky (equirect, float) so the IBL
// path works without an authored HDR. Released after the bake.
pub fn bakeProceduralSky(r: *Renderer, gpu: *Gpu) void {
    const w: u32 = 64;
    const h: u32 = 32;

    var pixels: [w * h * 4]f32 = undefined;
    for (0..h) |y| {
        // v: 0 at zenith, 1 at nadir.
        const v = (@as(f32, @floatFromInt(y)) + 0.5) / @as(f32, @floatFromInt(h));
        for (0..w) |x| {
            const i = (y * w + x) * 4;
            if (v < 0.5) {
                // Sky: zenith blue to warm horizon.
                const t = v / 0.5;
                pixels[i + 0] = 0.16 + (0.55 - 0.16) * t;
                pixels[i + 1] = 0.30 + (0.60 - 0.30) * t;
                pixels[i + 2] = 0.60 + (0.66 - 0.60) * t;
            } else {
                // Ground bounce.
                pixels[i + 0] = 0.20;
                pixels[i + 1] = 0.17;
                pixels[i + 2] = 0.14;
            }
            pixels[i + 3] = 1.0;
        }
    }

    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = wgpuStr("procedural sky");
    desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopyDst;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = w, .height = h, .depthOrArrayLayers = 1 };
    desc.format = c.WGPUTextureFormat_RGBA32Float;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;
    const tex = c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");
    defer c.wgpuTextureRelease(tex);

    var dst = std.mem.zeroes(c.WGPUTexelCopyTextureInfo);
    dst.texture = tex;
    const layout: c.WGPUTexelCopyBufferLayout = .{ .offset = 0, .bytesPerRow = w * 16, .rowsPerImage = h };
    const extent: c.WGPUExtent3D = .{ .width = w, .height = h, .depthOrArrayLayers = 1 };
    c.wgpuQueueWriteTexture(gpu.queue, &dst, &pixels, pixels.len * 4, &layout, &extent);

    const view = c.wgpuTextureCreateView(tex, null) orelse @panic("view create failed");
    defer c.wgpuTextureViewRelease(view);

    bake(r, gpu, view);
}

// ── Helpers ─────────────────────────────────────────────────────────────────

const BgEntry = struct {
    binding: u32,
    texture: c.WGPUTextureView = null,
    sampler: c.WGPUSampler = null,
    buffer: c.WGPUBuffer = null,
};

fn computePipeline(gpu: *Gpu, module: c.WGPUShaderModule, entry: []const u8) ?c.WGPUComputePipeline {
    var desc = std.mem.zeroes(c.WGPUComputePipelineDescriptor);
    desc.label = wgpuStr(entry);
    desc.layout = null; // auto: exactly the bindings the entry uses
    desc.compute = .{
        .nextInChain = null,
        .module = module,
        .entryPoint = wgpuStr(entry),
        .constantCount = 0,
        .constants = null,
    };
    const pip = c.wgpuDeviceCreateComputePipeline(gpu.device, &desc);
    if (pip == null) std.log.err("ibl: compute pipeline '{s}' failed", .{entry});
    return pip;
}

fn dispatch(
    gpu: *Gpu,
    encoder: c.WGPUCommandEncoder,
    pipeline: c.WGPUComputePipeline,
    entries: []const BgEntry,
    w: u32,
    h: u32,
    layers: u32,
) void {
    var wgpu_entries: [4]c.WGPUBindGroupEntry = undefined;
    for (entries, 0..) |e, i| {
        wgpu_entries[i] = std.mem.zeroes(c.WGPUBindGroupEntry);
        wgpu_entries[i].binding = e.binding;
        wgpu_entries[i].textureView = e.texture;
        wgpu_entries[i].sampler = e.sampler;
        wgpu_entries[i].buffer = e.buffer;
        wgpu_entries[i].size = c.WGPU_WHOLE_SIZE;
    }

    const bgl = c.wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    defer c.wgpuBindGroupLayoutRelease(bgl);

    var bg_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
    bg_desc.label = wgpuStr("ibl bind group");
    bg_desc.layout = bgl;
    bg_desc.entryCount = entries.len;
    bg_desc.entries = &wgpu_entries;
    const bg = c.wgpuDeviceCreateBindGroup(gpu.device, &bg_desc) orelse @panic("bind group create failed");
    defer c.wgpuBindGroupRelease(bg);

    const pass = c.wgpuCommandEncoderBeginComputePass(encoder, &.{
        .nextInChain = null,
        .label = wgpuStr("ibl pass"),
        .timestampWrites = null,
    });
    c.wgpuComputePassEncoderSetPipeline(pass, pipeline);
    c.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, null);
    c.wgpuComputePassEncoderDispatchWorkgroups(pass, (w + 7) / 8, (h + 7) / 8, layers);
    c.wgpuComputePassEncoderEnd(pass);
    c.wgpuComputePassEncoderRelease(pass);
}

fn createCube(gpu: *Gpu, label: []const u8, size: u32, mips: u32) c.WGPUTexture {
    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = wgpuStr(label);
    desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_StorageBinding;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = size, .height = size, .depthOrArrayLayers = 6 };
    desc.format = c.WGPUTextureFormat_RGBA16Float;
    desc.mipLevelCount = mips;
    desc.sampleCount = 1;
    return c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");
}

fn createLut(gpu: *Gpu) c.WGPUTexture {
    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = wgpuStr("brdf lut");
    desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_StorageBinding;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = BRDF_LUT_SIZE, .height = BRDF_LUT_SIZE, .depthOrArrayLayers = 1 };
    desc.format = c.WGPUTextureFormat_RGBA16Float;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;
    return c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");
}

fn cubeView(tex: c.WGPUTexture, label: []const u8, base_mip: u32, mips: u32) c.WGPUTextureView {
    var desc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
    desc.label = wgpuStr(label);
    desc.format = c.WGPUTextureFormat_RGBA16Float;
    desc.dimension = c.WGPUTextureViewDimension_Cube;
    desc.baseMipLevel = base_mip;
    desc.mipLevelCount = mips;
    desc.baseArrayLayer = 0;
    desc.arrayLayerCount = 6;
    desc.aspect = c.WGPUTextureAspect_All;
    return c.wgpuTextureCreateView(tex, &desc) orelse @panic("view create failed");
}

fn arrayView(tex: c.WGPUTexture, label: []const u8, mip: u32) c.WGPUTextureView {
    var desc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
    desc.label = wgpuStr(label);
    desc.format = c.WGPUTextureFormat_RGBA16Float;
    desc.dimension = c.WGPUTextureViewDimension_2DArray;
    desc.baseMipLevel = mip;
    desc.mipLevelCount = 1;
    desc.baseArrayLayer = 0;
    desc.arrayLayerCount = 6;
    desc.aspect = c.WGPUTextureAspect_All;
    return c.wgpuTextureCreateView(tex, &desc) orelse @panic("view create failed");
}
