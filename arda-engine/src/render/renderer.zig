const std = @import("std");
const c = @import("c");
const assets = @import("../asset.zig");
const math = @import("../math.zig");
const caches_mod = @import("caches.zig");
const gpu_mod = @import("gpu.zig");
const hud_mod = @import("hud.zig");
const shader_mod = @import("shader.zig");
const targets_mod = @import("targets.zig");
const types = @import("types.zig");

const CameraUbo = types.CameraUbo;
const CascadesUbo = types.CascadesUbo;
const FrameTargets = targets_mod.FrameTargets;
const Gpu = gpu_mod.Gpu;
const GpuCaches = caches_mod.GpuCaches;
const InstanceData = types.InstanceData;
const Mat4 = math.Mat4;
const RenderSettings = types.RenderSettings;
const SceneUbo = types.SceneUbo;
const ShaderLib = shader_mod.ShaderLib;
const TimestampHud = hud_mod.TimestampHud;

pub fn wgpuStr(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

const INITIAL_INSTANCE_CAP: u32 = 1024;

// One instanced draw: a primitive's buffers + material bind group
// and a contiguous range in the frame's instance buffer.
pub const Batch = struct {
    vbuf: c.WGPUBuffer,
    ibuf: c.WGPUBuffer,
    index_count: u32,
    material_bg: c.WGPUBindGroup,
    first_instance: u32,
    instance_count: u32,
};

// Per-frame state, valid between begin_frame and present. Slices
// point into the FrameArena.
pub const FrameState = struct {
    active: bool = false,
    surface_tex: c.WGPUTexture = null,
    surface_view: c.WGPUTextureView = null,
    encoder: c.WGPUCommandEncoder = null,
    camera: CameraUbo = std.mem.zeroes(CameraUbo),
    scene: SceneUbo = std.mem.zeroes(SceneUbo),
    fov_y: f32 = 0,
    aspect: f32 = 1,
    batches: []Batch = &.{},
    instance_count: u32 = 0,
    // R2: per-frame cascade data, written by the shadow system.
    cascades: CascadesUbo = std.mem.zeroes(CascadesUbo),
    sun_dir: math.Vec3 = .init(0, -1, 0),
    has_sun: bool = false,
    // R3: number of lights uploaded this frame.
    light_count: u32 = 0,
};

// All renderer-internal state, registered as a single cohesive ECS
// resource (P4: don't shard the bit budget). Render systems take
// ResMut(Renderer) + ResMut(Gpu), which serializes them; strict
// order comes from the render graph chain.
pub const Renderer = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    settings: RenderSettings,
    shaders: ShaderLib,
    targets: FrameTargets,
    caches: GpuCaches,
    hud: TimestampHud,
    frame: FrameState = .{},

    // Bind group layouts (the §3.1 convention).
    bgl_frame: c.WGPUBindGroupLayout,
    bgl_material: c.WGPUBindGroupLayout,
    bgl_draw: c.WGPUBindGroupLayout,
    bgl_pass: c.WGPUBindGroupLayout,
    bgl_post: c.WGPUBindGroupLayout,
    // Zero-entry placeholder for pipeline layouts that skip a group
    // index (the shadow pipeline must not bind group 0 — it writes
    // the very atlas group 0 samples).
    bgl_empty: c.WGPUBindGroupLayout,
    bg_empty: c.WGPUBindGroup,
    bgl_bloom: c.WGPUBindGroupLayout,

    layout_forward: c.WGPUPipelineLayout,
    layout_depth: c.WGPUPipelineLayout,
    layout_shadow: c.WGPUPipelineLayout,
    layout_post: c.WGPUPipelineLayout,
    layout_bloom: c.WGPUPipelineLayout,

    // Samplers.
    sampler_material: c.WGPUSampler, // filtering, repeat, aniso
    sampler_clamp: c.WGPUSampler, // filtering, clamp (env/post)
    sampler_shadow: c.WGPUSampler, // comparison, GreaterEqual

    // Placeholder / default resources.
    tex_white: caches_mod.GpuTexture,
    tex_normal: caches_mod.GpuTexture,
    tex_black: caches_mod.GpuTexture,
    tex_black_cube: c.WGPUTexture,
    view_black_cube: c.WGPUTextureView,
    tex_brdf_placeholder: caches_mod.GpuTexture,
    tex_ssao_white: caches_mod.GpuTexture,

    // IBL outputs (placeholders until the R1 bake replaces them).
    ibl_irradiance: ?c.WGPUTextureView = null,
    ibl_prefiltered: ?c.WGPUTextureView = null,
    ibl_brdf_lut: ?c.WGPUTextureView = null,
    ibl_prefiltered_mips: u32 = 1,
    ibl_textures: [3]c.WGPUTexture = .{ null, null, null },
    ibl_baked: bool = false,
    // Optional authored environment (settings.environment_url).
    env_handle: ?assets.Handle(@import("texture.zig").TextureAsset) = null,

    // Shadow atlas (R2): depth array, one layer per cascade.
    shadow_atlas: c.WGPUTexture,
    shadow_atlas_view: c.WGPUTextureView,
    shadow_layer_views: [types.MAX_CASCADES]c.WGPUTextureView,

    // Persistent buffers.
    camera_ubo: c.WGPUBuffer,
    scene_ubo: c.WGPUBuffer,
    cascades_ubo: c.WGPUBuffer,
    instance_buf: c.WGPUBuffer,
    instance_cap: u32,
    lights_buf: c.WGPUBuffer,
    cluster_ranges_buf: c.WGPUBuffer,
    cluster_indices_buf: c.WGPUBuffer,
    // Per-pass view-proj UBOs: [0] camera prepass (unused dummy),
    // [1..] one per shadow cascade.
    pass_ubos: [types.MAX_CASCADES + 1]c.WGPUBuffer,
    pass_bgs: [types.MAX_CASCADES + 1]c.WGPUBindGroup,

    // Bind groups.
    bg_frame: c.WGPUBindGroup = null,
    bg_draw: c.WGPUBindGroup = null,
    bg_frame_dirty: bool = true,
    default_material_ubo: c.WGPUBuffer,
    bg_default_material: c.WGPUBindGroup,

    // Pipelines (null until first build, kept on failed rebuild).
    pip_forward: c.WGPURenderPipeline = null,
    pip_shadow: c.WGPURenderPipeline = null,
    pip_prepass: c.WGPURenderPipeline = null,
    pip_tonemap: c.WGPURenderPipeline = null,
    pip_cluster: c.WGPUComputePipeline = null,
    pip_ssao: c.WGPUComputePipeline = null,
    pip_ssao_blur: c.WGPUComputePipeline = null,
    pip_bloom_first: c.WGPURenderPipeline = null,
    pip_bloom_down: c.WGPURenderPipeline = null,
    pip_bloom_up: c.WGPURenderPipeline = null,
    built_generation: u64 = 0,
    last_reload_check: f64 = 0,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        gpu: *Gpu,
        settings: RenderSettings,
    ) Self {
        const shaders = ShaderLib.init(io, allocator, settings.shader_dir);

        const samples = if (settings.msaa_samples > 1) settings.msaa_samples else 1;
        const targets = FrameTargets.init(
            gpu,
            allocator,
            @max(gpu.configured_w, 1),
            @max(gpu.configured_h, 1),
            samples,
        );

        const bgl_frame = createFrameBgl(gpu);
        const bgl_material = createMaterialBgl(gpu);
        const bgl_draw = createDrawBgl(gpu);
        const bgl_pass = createPassBgl(gpu);
        const bgl_post = createPostBgl(gpu);

        const bgl_empty = createBgl(gpu, "empty bgl", &.{});
        var empty_desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
        empty_desc.label = wgpuStr("empty bind group");
        empty_desc.layout = bgl_empty;
        const bg_empty = c.wgpuDeviceCreateBindGroup(gpu.device, &empty_desc) orelse @panic("bind group create failed");

        const layout_forward = createPipelineLayout(gpu, "forward layout", &.{ bgl_frame, bgl_material, bgl_draw });
        const layout_depth = createPipelineLayout(gpu, "depth layout", &.{ bgl_frame, bgl_material, bgl_draw, bgl_pass });
        const layout_shadow = createPipelineLayout(gpu, "shadow layout", &.{ bgl_empty, bgl_empty, bgl_draw, bgl_pass });
        const layout_post = createPipelineLayout(gpu, "post layout", &.{bgl_post});
        const bgl_bloom = createBloomBgl(gpu);
        const layout_bloom = createPipelineLayout(gpu, "bloom layout", &.{bgl_bloom});

        const sampler_material = createSampler(gpu, .repeat, false);
        const sampler_clamp = createSampler(gpu, .clamp, false);
        const sampler_shadow = createSampler(gpu, .clamp, true);

        const tex_white = createPixelTexture(gpu, c.WGPUTextureFormat_RGBA8Unorm, .{ 255, 255, 255, 255 });
        const tex_normal = createPixelTexture(gpu, c.WGPUTextureFormat_RGBA8Unorm, .{ 128, 128, 255, 255 });
        const tex_black = createPixelTexture(gpu, c.WGPUTextureFormat_RGBA8Unorm, .{ 0, 0, 0, 255 });
        const black_cube = createBlackCube(gpu);
        const tex_brdf_placeholder = createPixelTexture(gpu, c.WGPUTextureFormat_RGBA8Unorm, .{ 0, 0, 0, 0 });
        const tex_ssao_white = createPixelTexture(gpu, c.WGPUTextureFormat_R8Unorm, .{ 255, 0, 0, 0 });

        // Shadow atlas.
        const cascade_count: u32 = @min(settings.cascade_count, types.MAX_CASCADES);
        var sdesc = std.mem.zeroes(c.WGPUTextureDescriptor);
        sdesc.label = wgpuStr("shadow atlas");
        sdesc.usage = c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding;
        sdesc.dimension = c.WGPUTextureDimension_2D;
        sdesc.size = .{
            .width = settings.shadow_resolution,
            .height = settings.shadow_resolution,
            .depthOrArrayLayers = @max(cascade_count, 1),
        };
        sdesc.format = targets_mod.DEPTH_FORMAT;
        sdesc.mipLevelCount = 1;
        sdesc.sampleCount = 1;
        const shadow_atlas = c.wgpuDeviceCreateTexture(gpu.device, &sdesc) orelse @panic("shadow atlas create failed");

        var av_desc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
        av_desc.label = wgpuStr("shadow atlas array");
        av_desc.format = targets_mod.DEPTH_FORMAT;
        av_desc.dimension = c.WGPUTextureViewDimension_2DArray;
        av_desc.baseMipLevel = 0;
        av_desc.mipLevelCount = 1;
        av_desc.baseArrayLayer = 0;
        av_desc.arrayLayerCount = @max(cascade_count, 1);
        av_desc.aspect = c.WGPUTextureAspect_DepthOnly;
        const shadow_atlas_view = c.wgpuTextureCreateView(shadow_atlas, &av_desc) orelse @panic("view create failed");

        var shadow_layer_views: [types.MAX_CASCADES]c.WGPUTextureView = undefined;
        for (0..types.MAX_CASCADES) |i| {
            var lv = std.mem.zeroes(c.WGPUTextureViewDescriptor);
            lv.label = wgpuStr("shadow cascade layer");
            lv.format = targets_mod.DEPTH_FORMAT;
            lv.dimension = c.WGPUTextureViewDimension_2D;
            lv.baseMipLevel = 0;
            lv.mipLevelCount = 1;
            lv.baseArrayLayer = @intCast(@min(i, @max(cascade_count, 1) - 1));
            lv.arrayLayerCount = 1;
            lv.aspect = c.WGPUTextureAspect_DepthOnly;
            shadow_layer_views[i] = c.wgpuTextureCreateView(shadow_atlas, &lv) orelse @panic("view create failed");
        }

        // Persistent buffers.
        const camera_ubo = caches_mod.createBuffer(gpu, "camera ubo", @sizeOf(CameraUbo), c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        const scene_ubo = caches_mod.createBuffer(gpu, "scene ubo", @sizeOf(SceneUbo), c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        const cascades_ubo = caches_mod.createBuffer(gpu, "cascades ubo", @sizeOf(CascadesUbo), c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        const instance_buf = caches_mod.createBuffer(gpu, "instances", INITIAL_INSTANCE_CAP * @sizeOf(InstanceData), c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst);

        const cluster_count = settings.cluster_dims[0] * settings.cluster_dims[1] * settings.cluster_dims[2];
        const lights_buf = caches_mod.createBuffer(gpu, "lights", @max(settings.max_lights, 1) * @sizeOf(types.GpuLight), c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst);
        const cluster_ranges_buf = caches_mod.createBuffer(gpu, "cluster ranges", cluster_count * 8, c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst);
        const cluster_indices_buf = caches_mod.createBuffer(gpu, "cluster indices", cluster_count * settings.max_indices_per_cluster * 4, c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst);

        var pass_ubos: [types.MAX_CASCADES + 1]c.WGPUBuffer = undefined;
        var pass_bgs: [types.MAX_CASCADES + 1]c.WGPUBindGroup = undefined;
        for (0..pass_ubos.len) |i| {
            pass_ubos[i] = caches_mod.createBuffer(gpu, "pass ubo", 64, c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);

            var entry = std.mem.zeroes(c.WGPUBindGroupEntry);
            entry.binding = 0;
            entry.buffer = pass_ubos[i];
            entry.size = c.WGPU_WHOLE_SIZE;

            var bgdesc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
            bgdesc.label = wgpuStr("pass bind group");
            bgdesc.layout = bgl_pass;
            bgdesc.entryCount = 1;
            bgdesc.entries = &entry;
            pass_bgs[i] = c.wgpuDeviceCreateBindGroup(gpu.device, &bgdesc) orelse @panic("bind group create failed");
        }

        // Default material (group 1) for meshes without one.
        const default_material_ubo = caches_mod.createBuffer(gpu, "default material", @sizeOf(@import("material.zig").MaterialUbo), c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        const default_ubo_data: @import("material.zig").MaterialUbo = .{
            .base_color = .init(0.8, 0.8, 0.8, 1.0),
            .emissive = .init(0, 0, 0),
            .metallic = 0.0,
            .roughness = 0.7,
            .normal_scale = 1.0,
            .occlusion_strength = 1.0,
            .flags = 0,
        };
        c.wgpuQueueWriteBuffer(gpu.queue, default_material_ubo, 0, &default_ubo_data, @sizeOf(@TypeOf(default_ubo_data)));

        var self: Self = .{
            .allocator = allocator,
            .settings = settings,
            .shaders = shaders,
            .targets = targets,
            .caches = GpuCaches.init(allocator),
            .hud = TimestampHud.init(gpu, settings.hud_log_interval),
            .bgl_frame = bgl_frame,
            .bgl_material = bgl_material,
            .bgl_draw = bgl_draw,
            .bgl_pass = bgl_pass,
            .bgl_post = bgl_post,
            .bgl_empty = bgl_empty,
            .bg_empty = bg_empty,
            .bgl_bloom = bgl_bloom,
            .layout_forward = layout_forward,
            .layout_depth = layout_depth,
            .layout_shadow = layout_shadow,
            .layout_post = layout_post,
            .layout_bloom = layout_bloom,
            .sampler_material = sampler_material,
            .sampler_clamp = sampler_clamp,
            .sampler_shadow = sampler_shadow,
            .tex_white = tex_white,
            .tex_normal = tex_normal,
            .tex_black = tex_black,
            .tex_black_cube = black_cube.tex,
            .view_black_cube = black_cube.view,
            .tex_brdf_placeholder = tex_brdf_placeholder,
            .tex_ssao_white = tex_ssao_white,
            .shadow_atlas = shadow_atlas,
            .shadow_atlas_view = shadow_atlas_view,
            .shadow_layer_views = shadow_layer_views,
            .camera_ubo = camera_ubo,
            .scene_ubo = scene_ubo,
            .cascades_ubo = cascades_ubo,
            .instance_buf = instance_buf,
            .instance_cap = INITIAL_INSTANCE_CAP,
            .lights_buf = lights_buf,
            .cluster_ranges_buf = cluster_ranges_buf,
            .cluster_indices_buf = cluster_indices_buf,
            .pass_ubos = pass_ubos,
            .pass_bgs = pass_bgs,
            .default_material_ubo = default_material_ubo,
            .bg_default_material = undefined,
        };

        const env = self.materialEnv();
        self.bg_default_material = caches_mod.createMaterialBindGroup(gpu, &env, default_material_ubo, .{
            tex_white.view, tex_normal.view, tex_white.view, tex_white.view, tex_black.view,
        });

        self.rebuildFrameBindGroup(gpu);
        self.rebuildDrawBindGroup(gpu);
        self.buildPipelines(gpu);

        return self;
    }

    pub fn deinit(self: *Self) void {
        self.caches.deinit();
        self.shaders.deinit();
        self.hud.deinit();
        self.targets.deinit();

        if (self.pip_forward != null) c.wgpuRenderPipelineRelease(self.pip_forward);
        if (self.pip_shadow != null) c.wgpuRenderPipelineRelease(self.pip_shadow);
        if (self.pip_prepass != null) c.wgpuRenderPipelineRelease(self.pip_prepass);
        if (self.pip_tonemap != null) c.wgpuRenderPipelineRelease(self.pip_tonemap);
        if (self.pip_cluster != null) c.wgpuComputePipelineRelease(self.pip_cluster);
        if (self.pip_ssao != null) c.wgpuComputePipelineRelease(self.pip_ssao);
        if (self.pip_ssao_blur != null) c.wgpuComputePipelineRelease(self.pip_ssao_blur);
        if (self.pip_bloom_first != null) c.wgpuRenderPipelineRelease(self.pip_bloom_first);
        if (self.pip_bloom_down != null) c.wgpuRenderPipelineRelease(self.pip_bloom_down);
        if (self.pip_bloom_up != null) c.wgpuRenderPipelineRelease(self.pip_bloom_up);

        if (self.bg_frame != null) c.wgpuBindGroupRelease(self.bg_frame);
        if (self.bg_draw != null) c.wgpuBindGroupRelease(self.bg_draw);
        c.wgpuBindGroupRelease(self.bg_default_material);
        for (self.pass_bgs) |bg| c.wgpuBindGroupRelease(bg);

        c.wgpuBufferRelease(self.camera_ubo);
        c.wgpuBufferRelease(self.scene_ubo);
        c.wgpuBufferRelease(self.cascades_ubo);
        c.wgpuBufferRelease(self.instance_buf);
        c.wgpuBufferRelease(self.lights_buf);
        c.wgpuBufferRelease(self.cluster_ranges_buf);
        c.wgpuBufferRelease(self.cluster_indices_buf);
        for (self.pass_ubos) |b| c.wgpuBufferRelease(b);
        c.wgpuBufferRelease(self.default_material_ubo);

        releaseTex(self.tex_white);
        releaseTex(self.tex_normal);
        releaseTex(self.tex_black);
        releaseTex(self.tex_brdf_placeholder);
        releaseTex(self.tex_ssao_white);
        c.wgpuTextureViewRelease(self.view_black_cube);
        c.wgpuTextureRelease(self.tex_black_cube);

        if (self.ibl_irradiance) |v| c.wgpuTextureViewRelease(v);
        if (self.ibl_prefiltered) |v| c.wgpuTextureViewRelease(v);
        if (self.ibl_brdf_lut) |v| c.wgpuTextureViewRelease(v);
        for (self.ibl_textures) |t| {
            if (t != null) c.wgpuTextureRelease(t);
        }
        if (self.env_handle) |h| h.deinit();

        for (self.shadow_layer_views) |v| c.wgpuTextureViewRelease(v);
        c.wgpuTextureViewRelease(self.shadow_atlas_view);
        c.wgpuTextureRelease(self.shadow_atlas);

        c.wgpuSamplerRelease(self.sampler_material);
        c.wgpuSamplerRelease(self.sampler_clamp);
        c.wgpuSamplerRelease(self.sampler_shadow);

        c.wgpuPipelineLayoutRelease(self.layout_forward);
        c.wgpuPipelineLayoutRelease(self.layout_depth);
        c.wgpuPipelineLayoutRelease(self.layout_shadow);
        c.wgpuPipelineLayoutRelease(self.layout_post);
        c.wgpuPipelineLayoutRelease(self.layout_bloom);
        c.wgpuBindGroupLayoutRelease(self.bgl_bloom);

        c.wgpuBindGroupRelease(self.bg_empty);
        c.wgpuBindGroupLayoutRelease(self.bgl_frame);
        c.wgpuBindGroupLayoutRelease(self.bgl_material);
        c.wgpuBindGroupLayoutRelease(self.bgl_draw);
        c.wgpuBindGroupLayoutRelease(self.bgl_pass);
        c.wgpuBindGroupLayoutRelease(self.bgl_post);
        c.wgpuBindGroupLayoutRelease(self.bgl_empty);

        self.* = undefined;
    }

    pub fn materialEnv(self: *const Self) caches_mod.MaterialEnv {
        return .{
            .bgl_material = self.bgl_material,
            .default_white = self.tex_white.view,
            .default_normal = self.tex_normal.view,
            .default_black = self.tex_black.view,
            .sampler = self.sampler_material,
        };
    }

    pub fn cascadeCount(self: *const Self) u32 {
        return @min(self.settings.cascade_count, types.MAX_CASCADES);
    }

    // Install bake products, releasing the previous generation, and
    // schedule a group-0 rebind.
    pub fn installIbl(
        self: *Self,
        irradiance_tex: c.WGPUTexture,
        irradiance_view: c.WGPUTextureView,
        prefiltered_tex: c.WGPUTexture,
        prefiltered_view: c.WGPUTextureView,
        brdf_tex: c.WGPUTexture,
        brdf_view: c.WGPUTextureView,
        prefiltered_mips: u32,
    ) void {
        if (self.ibl_irradiance) |v| c.wgpuTextureViewRelease(v);
        if (self.ibl_prefiltered) |v| c.wgpuTextureViewRelease(v);
        if (self.ibl_brdf_lut) |v| c.wgpuTextureViewRelease(v);
        for (self.ibl_textures) |t| {
            if (t != null) c.wgpuTextureRelease(t);
        }

        self.ibl_textures = .{ irradiance_tex, prefiltered_tex, brdf_tex };
        self.ibl_irradiance = irradiance_view;
        self.ibl_prefiltered = prefiltered_view;
        self.ibl_brdf_lut = brdf_view;
        self.ibl_prefiltered_mips = prefiltered_mips;
        self.bg_frame_dirty = true;
    }

    // Bake IBL once an environment is available: the authored HDR
    // if configured (waits for its load), else a procedural sky.
    pub fn ensureEnvironment(self: *Self, gpu: *Gpu) void {
        if (self.ibl_baked) return;
        const ibl = @import("ibl.zig");

        if (self.env_handle) |*h| {
            switch (h.get()) {
                .pending => return, // keep placeholders this frame
                .ready => {
                    if (self.caches.ensureTexture(gpu, h)) |gt| {
                        ibl.bake(self, gpu, gt.view);
                        self.ibl_baked = true;
                        return;
                    }
                },
                else => {
                    std.log.err("ibl: environment failed to load; using procedural sky", .{});
                },
            }
        }

        ibl.bakeProceduralSky(self, gpu);
        self.ibl_baked = true;
    }

    // ── Bind groups ─────────────────────────────────────────────────────────

    pub fn rebuildFrameBindGroup(self: *Self, gpu: *Gpu) void {
        if (self.bg_frame != null) c.wgpuBindGroupRelease(self.bg_frame);

        var entries: [13]c.WGPUBindGroupEntry = undefined;
        for (&entries, 0..) |*e, i| {
            e.* = std.mem.zeroes(c.WGPUBindGroupEntry);
            e.binding = @intCast(i);
            e.size = c.WGPU_WHOLE_SIZE;
        }

        entries[0].buffer = self.camera_ubo;
        entries[1].buffer = self.scene_ubo;
        entries[2].textureView = self.ibl_irradiance orelse self.view_black_cube;
        entries[3].textureView = self.ibl_prefiltered orelse self.view_black_cube;
        entries[4].textureView = self.ibl_brdf_lut orelse self.tex_brdf_placeholder.view;
        entries[5].sampler = self.sampler_clamp;
        entries[6].textureView = self.shadow_atlas_view;
        entries[7].sampler = self.sampler_shadow;
        entries[8].buffer = self.cascades_ubo;
        entries[9].buffer = self.lights_buf;
        entries[10].buffer = self.cluster_ranges_buf;
        entries[11].buffer = self.cluster_indices_buf;
        entries[12].textureView = if (self.settings.ssao_enabled)
            self.targets.ssao.view
        else
            self.tex_ssao_white.view;

        var desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
        desc.label = wgpuStr("frame bind group");
        desc.layout = self.bgl_frame;
        desc.entryCount = entries.len;
        desc.entries = &entries;

        self.bg_frame = c.wgpuDeviceCreateBindGroup(gpu.device, &desc) orelse @panic("bind group create failed");
        self.bg_frame_dirty = false;
    }

    pub fn rebuildDrawBindGroup(self: *Self, gpu: *Gpu) void {
        if (self.bg_draw != null) c.wgpuBindGroupRelease(self.bg_draw);

        var entry = std.mem.zeroes(c.WGPUBindGroupEntry);
        entry.binding = 0;
        entry.buffer = self.instance_buf;
        entry.size = c.WGPU_WHOLE_SIZE;

        var desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
        desc.label = wgpuStr("draw bind group");
        desc.layout = self.bgl_draw;
        desc.entryCount = 1;
        desc.entries = &entry;

        self.bg_draw = c.wgpuDeviceCreateBindGroup(gpu.device, &desc) orelse @panic("bind group create failed");
    }

    // Grow the instance buffer to hold at least `count` instances.
    pub fn ensureInstanceCapacity(self: *Self, gpu: *Gpu, count: u32) void {
        if (count <= self.instance_cap) return;
        var cap = self.instance_cap;
        while (cap < count) cap *= 2;

        c.wgpuBufferRelease(self.instance_buf);
        self.instance_buf = caches_mod.createBuffer(gpu, "instances", cap * @sizeOf(InstanceData), c.WGPUBufferUsage_Storage | c.WGPUBufferUsage_CopyDst);
        self.instance_cap = cap;
        self.rebuildDrawBindGroup(gpu);
    }

    // ── Pipelines ───────────────────────────────────────────────────────────

    pub fn buildPipelines(self: *Self, gpu: *Gpu) void {
        if (self.shaders.createModule(gpu, "forward.wgsl")) |module| {
            defer c.wgpuShaderModuleRelease(module);
            if (self.createForwardPipeline(gpu, module)) |pip| {
                if (self.pip_forward != null) c.wgpuRenderPipelineRelease(self.pip_forward);
                self.pip_forward = pip;
            }
        }

        if (self.shaders.createModule(gpu, "depth.wgsl")) |module| {
            defer c.wgpuShaderModuleRelease(module);
            if (self.createDepthPipeline(gpu, module, "vs_pass", true)) |pip| {
                if (self.pip_shadow != null) c.wgpuRenderPipelineRelease(self.pip_shadow);
                self.pip_shadow = pip;
            }
            if (self.createDepthPipeline(gpu, module, "vs_cam", false)) |pip| {
                if (self.pip_prepass != null) c.wgpuRenderPipelineRelease(self.pip_prepass);
                self.pip_prepass = pip;
            }
        }

        if (self.shaders.createModule(gpu, "cluster.wgsl")) |module| {
            defer c.wgpuShaderModuleRelease(module);
            if (createComputePipeline(gpu, module, "assign")) |pip| {
                if (self.pip_cluster != null) c.wgpuComputePipelineRelease(self.pip_cluster);
                self.pip_cluster = pip;
            }
        }

        if (self.shaders.createModule(gpu, "ssao.wgsl")) |module| {
            defer c.wgpuShaderModuleRelease(module);
            if (createComputePipeline(gpu, module, "ssao")) |pip| {
                if (self.pip_ssao != null) c.wgpuComputePipelineRelease(self.pip_ssao);
                self.pip_ssao = pip;
            }
            if (createComputePipeline(gpu, module, "blur")) |pip| {
                if (self.pip_ssao_blur != null) c.wgpuComputePipelineRelease(self.pip_ssao_blur);
                self.pip_ssao_blur = pip;
            }
        }

        if (self.shaders.createModule(gpu, "bloom.wgsl")) |module| {
            defer c.wgpuShaderModuleRelease(module);
            if (self.createBloomPipeline(gpu, module, "fs_down_first", false)) |pip| {
                if (self.pip_bloom_first != null) c.wgpuRenderPipelineRelease(self.pip_bloom_first);
                self.pip_bloom_first = pip;
            }
            if (self.createBloomPipeline(gpu, module, "fs_down", false)) |pip| {
                if (self.pip_bloom_down != null) c.wgpuRenderPipelineRelease(self.pip_bloom_down);
                self.pip_bloom_down = pip;
            }
            if (self.createBloomPipeline(gpu, module, "fs_up", true)) |pip| {
                if (self.pip_bloom_up != null) c.wgpuRenderPipelineRelease(self.pip_bloom_up);
                self.pip_bloom_up = pip;
            }
        }

        // Headless (tests) has no surface format to target.
        if (gpu.surface_format != c.WGPUTextureFormat_Undefined) {
            if (self.shaders.createModule(gpu, "tonemap.wgsl")) |module| {
                defer c.wgpuShaderModuleRelease(module);
                if (self.createTonemapPipeline(gpu, module)) |pip| {
                    if (self.pip_tonemap != null) c.wgpuRenderPipelineRelease(self.pip_tonemap);
                    self.pip_tonemap = pip;
                }
            }
        }

        self.built_generation = self.shaders.generation;
    }

    fn vertexLayout() struct { attrs: [4]c.WGPUVertexAttribute, layout: c.WGPUVertexBufferLayout } {
        const attrs = [4]c.WGPUVertexAttribute{
            .{ .nextInChain = null, .format = c.WGPUVertexFormat_Float32x3, .offset = 0, .shaderLocation = 0 },
            .{ .nextInChain = null, .format = c.WGPUVertexFormat_Float32x3, .offset = 12, .shaderLocation = 1 },
            .{ .nextInChain = null, .format = c.WGPUVertexFormat_Float32x4, .offset = 24, .shaderLocation = 2 },
            .{ .nextInChain = null, .format = c.WGPUVertexFormat_Float32x2, .offset = 40, .shaderLocation = 3 },
        };
        return .{
            .attrs = attrs,
            .layout = .{
                .nextInChain = null,
                .stepMode = c.WGPUVertexStepMode_Vertex,
                .arrayStride = 48,
                .attributeCount = attrs.len,
                .attributes = undefined, // caller patches to point at attrs
            },
        };
    }

    fn createForwardPipeline(self: *Self, gpu: *Gpu, module: c.WGPUShaderModule) ?c.WGPURenderPipeline {
        var vl = vertexLayout();
        vl.layout.attributes = &vl.attrs;

        var color_target = std.mem.zeroes(c.WGPUColorTargetState);
        color_target.format = targets_mod.HDR_FORMAT;
        color_target.writeMask = c.WGPUColorWriteMask_All;

        var fragment = std.mem.zeroes(c.WGPUFragmentState);
        fragment.module = module;
        fragment.entryPoint = wgpuStr("fs");
        fragment.targetCount = 1;
        fragment.targets = @ptrCast(&color_target);

        var depth_stencil = std.mem.zeroes(c.WGPUDepthStencilState);
        depth_stencil.format = targets_mod.DEPTH_FORMAT;
        depth_stencil.depthWriteEnabled = c.WGPUOptionalBool_True;
        depth_stencil.depthCompare = c.WGPUCompareFunction_Greater;
        depth_stencil.stencilFront = defaultStencilFace();
        depth_stencil.stencilBack = defaultStencilFace();
        depth_stencil.stencilReadMask = 0xFFFFFFFF;
        depth_stencil.stencilWriteMask = 0xFFFFFFFF;

        var desc = std.mem.zeroes(c.WGPURenderPipelineDescriptor);
        desc.label = wgpuStr("forward");
        desc.layout = self.layout_forward;
        desc.vertex = .{
            .nextInChain = null,
            .module = module,
            .entryPoint = wgpuStr("vs"),
            .constantCount = 0,
            .constants = null,
            .bufferCount = 1,
            .buffers = @ptrCast(&vl.layout),
        };
        desc.primitive = .{
            .nextInChain = null,
            .topology = c.WGPUPrimitiveTopology_TriangleList,
            .stripIndexFormat = c.WGPUIndexFormat_Undefined,
            .frontFace = c.WGPUFrontFace_CCW,
            .cullMode = c.WGPUCullMode_Back,
            .unclippedDepth = 0,
        };
        desc.depthStencil = &depth_stencil;
        desc.multisample = .{
            .nextInChain = null,
            .count = self.targets.samples,
            .mask = 0xFFFFFFFF,
            .alphaToCoverageEnabled = 0,
        };
        desc.fragment = &fragment;

        return createPipelineChecked(gpu, &desc, "forward");
    }

    fn createDepthPipeline(self: *Self, gpu: *Gpu, module: c.WGPUShaderModule, entry: []const u8, shadow_bias: bool) ?c.WGPURenderPipeline {
        var vl = vertexLayout();
        vl.layout.attributes = &vl.attrs;

        var depth_stencil = std.mem.zeroes(c.WGPUDepthStencilState);
        depth_stencil.format = targets_mod.DEPTH_FORMAT;
        depth_stencil.depthWriteEnabled = c.WGPUOptionalBool_True;
        depth_stencil.depthCompare = c.WGPUCompareFunction_Greater;
        depth_stencil.stencilFront = defaultStencilFace();
        depth_stencil.stencilBack = defaultStencilFace();
        depth_stencil.stencilReadMask = 0xFFFFFFFF;
        depth_stencil.stencilWriteMask = 0xFFFFFFFF;
        if (shadow_bias) {
            // Reverse-Z: pushing the stored occluder *away* from the
            // light means a smaller depth value, so biases negate.
            depth_stencil.depthBias = -2;
            depth_stencil.depthBiasSlopeScale = -2.0;
        }

        var desc = std.mem.zeroes(c.WGPURenderPipelineDescriptor);
        desc.label = wgpuStr("depth-only");
        // The shadow variant must not have group 0 in its layout:
        // binding the frame group would register the shadow atlas
        // as sampled inside the very pass that writes it.
        desc.layout = if (shadow_bias) self.layout_shadow else self.layout_depth;
        desc.vertex = .{
            .nextInChain = null,
            .module = module,
            .entryPoint = wgpuStr(entry),
            .constantCount = 0,
            .constants = null,
            .bufferCount = 1,
            .buffers = @ptrCast(&vl.layout),
        };
        desc.primitive = .{
            .nextInChain = null,
            .topology = c.WGPUPrimitiveTopology_TriangleList,
            .stripIndexFormat = c.WGPUIndexFormat_Undefined,
            .frontFace = c.WGPUFrontFace_CCW,
            // Shadow casters render without culling to reduce light
            // leaks through thin geometry; the prepass matches the
            // forward pass exactly.
            .cullMode = if (shadow_bias) c.WGPUCullMode_None else c.WGPUCullMode_Back,
            .unclippedDepth = 0,
        };
        desc.depthStencil = &depth_stencil;
        desc.multisample = .{
            .nextInChain = null,
            .count = 1,
            .mask = 0xFFFFFFFF,
            .alphaToCoverageEnabled = 0,
        };
        desc.fragment = null;

        return createPipelineChecked(gpu, &desc, "depth-only");
    }

    fn createBloomPipeline(self: *Self, gpu: *Gpu, module: c.WGPUShaderModule, entry: []const u8, additive: bool) ?c.WGPURenderPipeline {
        var blend: c.WGPUBlendState = .{
            .color = .{ .operation = c.WGPUBlendOperation_Add, .srcFactor = c.WGPUBlendFactor_One, .dstFactor = c.WGPUBlendFactor_One },
            .alpha = .{ .operation = c.WGPUBlendOperation_Add, .srcFactor = c.WGPUBlendFactor_One, .dstFactor = c.WGPUBlendFactor_One },
        };

        var color_target = std.mem.zeroes(c.WGPUColorTargetState);
        color_target.format = targets_mod.HDR_FORMAT;
        color_target.writeMask = c.WGPUColorWriteMask_All;
        if (additive) color_target.blend = &blend;

        var fragment = std.mem.zeroes(c.WGPUFragmentState);
        fragment.module = module;
        fragment.entryPoint = wgpuStr(entry);
        fragment.targetCount = 1;
        fragment.targets = @ptrCast(&color_target);

        var desc = std.mem.zeroes(c.WGPURenderPipelineDescriptor);
        desc.label = wgpuStr(entry);
        desc.layout = self.layout_bloom;
        desc.vertex = .{
            .nextInChain = null,
            .module = module,
            .entryPoint = wgpuStr("vs"),
            .constantCount = 0,
            .constants = null,
            .bufferCount = 0,
            .buffers = null,
        };
        desc.primitive = .{
            .nextInChain = null,
            .topology = c.WGPUPrimitiveTopology_TriangleList,
            .stripIndexFormat = c.WGPUIndexFormat_Undefined,
            .frontFace = c.WGPUFrontFace_CCW,
            .cullMode = c.WGPUCullMode_None,
            .unclippedDepth = 0,
        };
        desc.depthStencil = null;
        desc.multisample = .{
            .nextInChain = null,
            .count = 1,
            .mask = 0xFFFFFFFF,
            .alphaToCoverageEnabled = 0,
        };
        desc.fragment = &fragment;

        return createPipelineChecked(gpu, &desc, entry);
    }

    fn createTonemapPipeline(self: *Self, gpu: *Gpu, module: c.WGPUShaderModule) ?c.WGPURenderPipeline {
        var color_target = std.mem.zeroes(c.WGPUColorTargetState);
        color_target.format = gpu.surface_format;
        color_target.writeMask = c.WGPUColorWriteMask_All;

        var fragment = std.mem.zeroes(c.WGPUFragmentState);
        fragment.module = module;
        fragment.entryPoint = wgpuStr("fs");
        fragment.targetCount = 1;
        fragment.targets = @ptrCast(&color_target);

        var desc = std.mem.zeroes(c.WGPURenderPipelineDescriptor);
        desc.label = wgpuStr("tonemap");
        desc.layout = self.layout_post;
        desc.vertex = .{
            .nextInChain = null,
            .module = module,
            .entryPoint = wgpuStr("vs"),
            .constantCount = 0,
            .constants = null,
            .bufferCount = 0,
            .buffers = null,
        };
        desc.primitive = .{
            .nextInChain = null,
            .topology = c.WGPUPrimitiveTopology_TriangleList,
            .stripIndexFormat = c.WGPUIndexFormat_Undefined,
            .frontFace = c.WGPUFrontFace_CCW,
            .cullMode = c.WGPUCullMode_None,
            .unclippedDepth = 0,
        };
        desc.depthStencil = null;
        desc.multisample = .{
            .nextInChain = null,
            .count = 1,
            .mask = 0xFFFFFFFF,
            .alphaToCoverageEnabled = 0,
        };
        desc.fragment = &fragment;

        return createPipelineChecked(gpu, &desc, "tonemap");
    }
};

fn releaseTex(t: caches_mod.GpuTexture) void {
    c.wgpuTextureViewRelease(t.view);
    c.wgpuTextureRelease(t.tex);
}

fn defaultStencilFace() c.WGPUStencilFaceState {
    return .{
        .compare = c.WGPUCompareFunction_Always,
        .failOp = c.WGPUStencilOperation_Keep,
        .depthFailOp = c.WGPUStencilOperation_Keep,
        .passOp = c.WGPUStencilOperation_Keep,
    };
}

fn createComputePipeline(gpu: *Gpu, module: c.WGPUShaderModule, entry: []const u8) ?c.WGPUComputePipeline {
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
    if (pip == null) std.log.err("compute pipeline '{s}' creation failed", .{entry});
    return pip;
}

fn createPipelineChecked(gpu: *Gpu, desc: *const c.WGPURenderPipelineDescriptor, label: []const u8) ?c.WGPURenderPipeline {
    const pip = c.wgpuDeviceCreateRenderPipeline(gpu.device, desc);
    if (pip == null) std.log.err("pipeline '{s}' creation failed", .{label});
    return pip;
}

fn createPipelineLayout(gpu: *Gpu, label: []const u8, bgls: []const c.WGPUBindGroupLayout) c.WGPUPipelineLayout {
    var desc = std.mem.zeroes(c.WGPUPipelineLayoutDescriptor);
    desc.label = wgpuStr(label);
    desc.bindGroupLayoutCount = bgls.len;
    desc.bindGroupLayouts = bgls.ptr;
    return c.wgpuDeviceCreatePipelineLayout(gpu.device, &desc) orelse @panic("pipeline layout create failed");
}

const AddressMode = enum { repeat, clamp };

fn createSampler(gpu: *Gpu, mode: AddressMode, comparison: bool) c.WGPUSampler {
    const am: c.WGPUAddressMode = switch (mode) {
        .repeat => c.WGPUAddressMode_Repeat,
        .clamp => c.WGPUAddressMode_ClampToEdge,
    };

    var desc = std.mem.zeroes(c.WGPUSamplerDescriptor);
    desc.label = wgpuStr("sampler");
    desc.addressModeU = am;
    desc.addressModeV = am;
    desc.addressModeW = am;
    desc.magFilter = c.WGPUFilterMode_Linear;
    desc.minFilter = c.WGPUFilterMode_Linear;
    desc.mipmapFilter = c.WGPUMipmapFilterMode_Linear;
    desc.lodMinClamp = 0;
    desc.lodMaxClamp = 32;
    // Reverse-Z shadows: the fragment is lit when its depth toward
    // the light >= the stored occluder depth.
    desc.compare = if (comparison) c.WGPUCompareFunction_GreaterEqual else c.WGPUCompareFunction_Undefined;
    desc.maxAnisotropy = 1;

    return c.wgpuDeviceCreateSampler(gpu.device, &desc) orelse @panic("sampler create failed");
}

fn createPixelTexture(gpu: *Gpu, format: c.WGPUTextureFormat, rgba: [4]u8) caches_mod.GpuTexture {
    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = wgpuStr("1x1");
    desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopyDst;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = 1, .height = 1, .depthOrArrayLayers = 1 };
    desc.format = format;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    const tex = c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");

    const bpp: usize = if (format == c.WGPUTextureFormat_R8Unorm) 1 else 4;
    var dst = std.mem.zeroes(c.WGPUTexelCopyTextureInfo);
    dst.texture = tex;
    const layout: c.WGPUTexelCopyBufferLayout = .{ .offset = 0, .bytesPerRow = @intCast(bpp), .rowsPerImage = 1 };
    const extent: c.WGPUExtent3D = .{ .width = 1, .height = 1, .depthOrArrayLayers = 1 };
    c.wgpuQueueWriteTexture(gpu.queue, &dst, &rgba, bpp, &layout, &extent);

    const view = c.wgpuTextureCreateView(tex, null) orelse @panic("view create failed");
    return .{ .tex = tex, .view = view, .view_srgb = view };
}

fn createBlackCube(gpu: *Gpu) caches_mod.GpuTexture {
    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = wgpuStr("black cube");
    desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopyDst;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = 1, .height = 1, .depthOrArrayLayers = 6 };
    desc.format = c.WGPUTextureFormat_RGBA16Float;
    desc.mipLevelCount = 1;
    desc.sampleCount = 1;

    const tex = c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");

    const zero: [6][8]u8 = @splat(@splat(0));
    var dst = std.mem.zeroes(c.WGPUTexelCopyTextureInfo);
    dst.texture = tex;
    const layout: c.WGPUTexelCopyBufferLayout = .{ .offset = 0, .bytesPerRow = 8, .rowsPerImage = 1 };
    const extent: c.WGPUExtent3D = .{ .width = 1, .height = 1, .depthOrArrayLayers = 6 };
    c.wgpuQueueWriteTexture(gpu.queue, &dst, &zero, 48, &layout, &extent);

    var vdesc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
    vdesc.label = wgpuStr("black cube view");
    vdesc.format = c.WGPUTextureFormat_RGBA16Float;
    vdesc.dimension = c.WGPUTextureViewDimension_Cube;
    vdesc.baseMipLevel = 0;
    vdesc.mipLevelCount = 1;
    vdesc.baseArrayLayer = 0;
    vdesc.arrayLayerCount = 6;
    vdesc.aspect = c.WGPUTextureAspect_All;
    const view = c.wgpuTextureCreateView(tex, &vdesc) orelse @panic("view create failed");

    return .{ .tex = tex, .view = view, .view_srgb = view };
}

// ── Bind group layouts ──────────────────────────────────────────────────────

fn bglEntry(binding: u32, visibility: c.WGPUShaderStage) c.WGPUBindGroupLayoutEntry {
    var e = std.mem.zeroes(c.WGPUBindGroupLayoutEntry);
    e.binding = binding;
    e.visibility = visibility;
    return e;
}

fn createBgl(gpu: *Gpu, label: []const u8, entries: []const c.WGPUBindGroupLayoutEntry) c.WGPUBindGroupLayout {
    var desc = std.mem.zeroes(c.WGPUBindGroupLayoutDescriptor);
    desc.label = wgpuStr(label);
    desc.entryCount = entries.len;
    desc.entries = entries.ptr;
    return c.wgpuDeviceCreateBindGroupLayout(gpu.device, &desc) orelse @panic("bgl create failed");
}

fn createFrameBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    const VF = c.WGPUShaderStage_Vertex | c.WGPUShaderStage_Fragment;
    const F = c.WGPUShaderStage_Fragment;

    var e: [13]c.WGPUBindGroupLayoutEntry = undefined;

    e[0] = bglEntry(0, VF);
    e[0].buffer.type = c.WGPUBufferBindingType_Uniform;
    e[1] = bglEntry(1, VF);
    e[1].buffer.type = c.WGPUBufferBindingType_Uniform;
    e[2] = bglEntry(2, F);
    e[2].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[2].texture.viewDimension = c.WGPUTextureViewDimension_Cube;
    e[3] = bglEntry(3, F);
    e[3].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[3].texture.viewDimension = c.WGPUTextureViewDimension_Cube;
    e[4] = bglEntry(4, F);
    e[4].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[4].texture.viewDimension = c.WGPUTextureViewDimension_2D;
    e[5] = bglEntry(5, F);
    e[5].sampler.type = c.WGPUSamplerBindingType_Filtering;
    e[6] = bglEntry(6, F);
    e[6].texture.sampleType = c.WGPUTextureSampleType_Depth;
    e[6].texture.viewDimension = c.WGPUTextureViewDimension_2DArray;
    e[7] = bglEntry(7, F);
    e[7].sampler.type = c.WGPUSamplerBindingType_Comparison;
    e[8] = bglEntry(8, F);
    e[8].buffer.type = c.WGPUBufferBindingType_Uniform;
    e[9] = bglEntry(9, F);
    e[9].buffer.type = c.WGPUBufferBindingType_ReadOnlyStorage;
    e[10] = bglEntry(10, F);
    e[10].buffer.type = c.WGPUBufferBindingType_ReadOnlyStorage;
    e[11] = bglEntry(11, F);
    e[11].buffer.type = c.WGPUBufferBindingType_ReadOnlyStorage;
    e[12] = bglEntry(12, F);
    e[12].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[12].texture.viewDimension = c.WGPUTextureViewDimension_2D;

    return createBgl(gpu, "frame bgl", &e);
}

fn createMaterialBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    const F = c.WGPUShaderStage_Fragment;

    var e: [7]c.WGPUBindGroupLayoutEntry = undefined;
    e[0] = bglEntry(0, F);
    e[0].buffer.type = c.WGPUBufferBindingType_Uniform;
    for (1..6) |i| {
        e[i] = bglEntry(@intCast(i), F);
        e[i].texture.sampleType = c.WGPUTextureSampleType_Float;
        e[i].texture.viewDimension = c.WGPUTextureViewDimension_2D;
    }
    e[6] = bglEntry(6, F);
    e[6].sampler.type = c.WGPUSamplerBindingType_Filtering;

    return createBgl(gpu, "material bgl", &e);
}

fn createDrawBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    var e: [1]c.WGPUBindGroupLayoutEntry = undefined;
    e[0] = bglEntry(0, c.WGPUShaderStage_Vertex);
    e[0].buffer.type = c.WGPUBufferBindingType_ReadOnlyStorage;
    return createBgl(gpu, "draw bgl", &e);
}

fn createPassBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    var e: [1]c.WGPUBindGroupLayoutEntry = undefined;
    e[0] = bglEntry(0, c.WGPUShaderStage_Vertex);
    e[0].buffer.type = c.WGPUBufferBindingType_Uniform;
    return createBgl(gpu, "pass bgl", &e);
}

fn createPostBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    const F = c.WGPUShaderStage_Fragment;

    var e: [4]c.WGPUBindGroupLayoutEntry = undefined;
    e[0] = bglEntry(0, F);
    e[0].buffer.type = c.WGPUBufferBindingType_Uniform;
    e[1] = bglEntry(1, F);
    e[1].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[1].texture.viewDimension = c.WGPUTextureViewDimension_2D;
    e[2] = bglEntry(2, F);
    e[2].sampler.type = c.WGPUSamplerBindingType_Filtering;
    // Bloom composite source (1x1 black when bloom is off).
    e[3] = bglEntry(3, F);
    e[3].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[3].texture.viewDimension = c.WGPUTextureViewDimension_2D;

    return createBgl(gpu, "post bgl", &e);
}

fn createBloomBgl(gpu: *Gpu) c.WGPUBindGroupLayout {
    const F = c.WGPUShaderStage_Fragment;

    var e: [2]c.WGPUBindGroupLayoutEntry = undefined;
    e[0] = bglEntry(0, F);
    e[0].texture.sampleType = c.WGPUTextureSampleType_Float;
    e[0].texture.viewDimension = c.WGPUTextureViewDimension_2D;
    e[1] = bglEntry(1, F);
    e[1].sampler.type = c.WGPUSamplerBindingType_Filtering;

    return createBgl(gpu, "bloom bgl", &e);
}
