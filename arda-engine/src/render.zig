const std = @import("std");
const c = @import("c");
const ecs = @import("ecs.zig");
const assets = @import("asset.zig");
const math = @import("math.zig");
const Time = @import("time.zig").Time;

const gpu_mod = @import("render/gpu.zig");
const renderer_mod = @import("render/renderer.zig");
const shadows = @import("render/shadows.zig");
const types = @import("render/types.zig");
const bloom_pass = @import("render/passes/bloom.zig");
const cluster_pass = @import("render/passes/clusters.zig");
const opaque_pass = @import("render/passes/opaque.zig");
const prepass_pass = @import("render/passes/prepass.zig");
const shadow_pass = @import("render/passes/shadow.zig");
const ssao_pass = @import("render/passes/ssao.zig");
const tonemap_pass = @import("render/passes/tonemap.zig");

pub const Gpu = gpu_mod.Gpu;
pub const Error = gpu_mod.Error;
pub const Renderer = renderer_mod.Renderer;

pub const mesh = @import("render/mesh.zig");
pub const material = @import("render/material.zig");
pub const texture = @import("render/texture.zig");

pub const loaders = struct {
    pub const GltfLoader = @import("render/loaders/gltf.zig").GltfLoader;
    pub const ImageLoader = @import("render/loaders/image.zig").ImageLoader;
};

// Components.
pub const Transform = types.Transform;
pub const Camera = types.Camera;
pub const DirectionalLight = types.DirectionalLight;
pub const PointLight = types.PointLight;
pub const SpotLight = types.SpotLight;
pub const MeshHandle = types.MeshHandle;

// Resources.
pub const RenderSettings = types.RenderSettings;
pub const FrameArena = types.FrameArena;

pub const MeshAsset = mesh.MeshAsset;
pub const MaterialAsset = material.MaterialAsset;
pub const TextureAsset = texture.TextureAsset;

const Res = ecs.Res;
const ResMut = ecs.ResMut;
const Read = ecs.Read;
const View = ecs.View;

const HOT_RELOAD_INTERVAL_S: f64 = 0.5;

/// Render graph, built by the engine and run at the end of every
/// tick. Pass order must be strict, so each stage is a child of
/// the previous one — the compiler turns that into hard deps.
pub fn buildGraph(allocator: std.mem.Allocator) ecs.SystemGraph {
    var graph = ecs.SystemGraph.init(allocator);
    graph.addSystem("render:begin", beginFrame);

    const extract_node = graph.addChild();
    extract_node.addSystem("render:extract", extract);

    const shadow_node = extract_node.addChild();
    shadow_node.addSystem("render:shadow", shadowPass);

    const cluster_node = shadow_node.addChild();
    cluster_node.addSystem("render:clusters", clusterPass);

    const ssao_node = cluster_node.addChild();
    ssao_node.addSystem("render:ssao", ssaoPass);

    const opaque_node = ssao_node.addChild();
    opaque_node.addSystem("render:opaque", opaquePass);

    const present_node = opaque_node.addChild();
    present_node.addSystem("render:present", present);

    return graph;
}

// ── begin_frame ─────────────────────────────────────────────────────────────
//
// Pump wgpu events, hot-reload shaders, handle resize, acquire the
// surface, create the frame encoder, and write the camera UBO.

fn beginFrame(
    g: *ResMut(Gpu),
    r: *ResMut(Renderer),
    time: *Res(Time),
    cams: *View(&.{ Read(Camera), Read(Transform) }),
    suns: *View(&.{Read(DirectionalLight)}),
) void {
    const gpu = g.get();
    const renderer = r.get();
    const frame = &renderer.frame;

    frame.* = .{};

    c.wgpuInstanceProcessEvents(gpu.instance);
    renderer.hud.beginFrame();
    renderer.targets.pool.beginFrame();

    // Bake IBL once an environment source is available.
    renderer.ensureEnvironment(gpu);

    // Shader hot reload (dev only; no-op without a shader dir).
    const now = time.get().real.elapsed;
    if (now - renderer.last_reload_check > HOT_RELOAD_INTERVAL_S) {
        renderer.last_reload_check = now;
        if (renderer.shaders.pollChanged()) {
            std.log.info("shaders changed; rebuilding pipelines", .{});
            renderer.buildPipelines(gpu);
        }
    }

    // Resize: poll the window pixel size; reconfigure surface and
    // rebuild size-derived targets together (stale-size depth is an
    // instant validation error).
    if (gpu.sdl_window) |window| {
        var pw: c_int = 0;
        var ph: c_int = 0;
        _ = c.SDL_GetWindowSizeInPixels(window, &pw, &ph);
        const w: u32 = @intCast(@max(pw, 0));
        const h: u32 = @intCast(@max(ph, 0));
        if (w == 0 or h == 0) return; // minimized: skip the frame
        if (w != gpu.configured_w or h != gpu.configured_h) {
            gpu.reconfigure(w, h);
            renderer.targets.resize(gpu, w, h);
            // The SSAO target is bound in group 0 — rebind.
            renderer.bg_frame_dirty = true;
        }
    }

    // Acquire the surface texture (statuses per the R0 pitfall).
    const surface = (gpu.surface orelse return).surface;
    var surface_tex: c.WGPUSurfaceTexture = undefined;
    c.wgpuSurfaceGetCurrentTexture(surface, &surface_tex);

    switch (surface_tex.status) {
        c.WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal,
        c.WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal,
        => {},
        else => {
            if (surface_tex.texture != null) c.wgpuTextureRelease(surface_tex.texture);
            if (surface_tex.status == c.WGPUSurfaceGetCurrentTextureStatus_Outdated or
                surface_tex.status == c.WGPUSurfaceGetCurrentTextureStatus_Lost)
            {
                gpu.reconfigure(gpu.configured_w, gpu.configured_h);
            }
            return; // skip the frame
        },
    }

    var view_desc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
    view_desc.label = renderer_mod.wgpuStr("surface view");
    view_desc.format = gpu.surface_format;
    view_desc.dimension = c.WGPUTextureViewDimension_2D;
    view_desc.mipLevelCount = 1;
    view_desc.arrayLayerCount = 1;
    view_desc.aspect = c.WGPUTextureAspect_All;
    view_desc.usage = c.WGPUTextureUsage_RenderAttachment;

    const surface_view = c.wgpuTextureCreateView(surface_tex.texture, &view_desc) orelse {
        c.wgpuTextureRelease(surface_tex.texture);
        return;
    };

    const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("frame encoder"),
    });

    frame.active = true;
    frame.surface_tex = surface_tex.texture;
    frame.surface_view = surface_view;
    frame.encoder = encoder;

    // Camera UBO from the first Camera + Transform entity. Without
    // one the frame still presents (cleared), using a zero camera.
    const fw: f32 = @floatFromInt(gpu.configured_w);
    const fh: f32 = @floatFromInt(gpu.configured_h);
    if (cams.next()) |cam_entity| {
        const camera = cam_entity.c0;
        const transform = cam_entity.c1;

        const world = transform.toMat4();
        const view = world.inverse();
        const aspect = fw / fh;
        const proj = math.Mat4.perspectiveReverseZ(camera.fov_y, aspect, camera.znear);
        const view_proj = proj.mul(view);

        frame.camera = .{
            .view = view,
            .proj = proj,
            .view_proj = view_proj,
            .inv_view = world,
            .inv_proj = proj.inverse(),
            .inv_view_proj = view_proj.inverse(),
            .cam_pos = transform.pos,
            .znear = camera.znear,
            .viewport = .init(fw, fh, 1.0 / fw, 1.0 / fh),
        };
        frame.fov_y = camera.fov_y;
        frame.aspect = aspect;
    }
    c.wgpuQueueWriteBuffer(gpu.queue, renderer.camera_ubo, 0, &frame.camera, @sizeOf(types.CameraUbo));

    // Scene constants from the first sun + settings. The scene UBO
    // itself is written in extract, once light counts are known.
    const settings = &renderer.settings;
    var scene = std.mem.zeroes(types.SceneUbo);
    scene.ambient = settings.ambient;
    scene.ibl_intensity = settings.ibl_intensity;
    scene.exposure = settings.exposure;
    scene.time = @floatCast(time.get().virtual.elapsed);
    scene.bloom_strength = if (settings.bloom_enabled) settings.bloom_strength else 0.0;
    scene.flags = @intFromEnum(settings.tonemap) << 1;
    if (!gpu.surface_is_srgb) scene.flags |= types.SCENE_FLAG_SRGB_ENCODE;

    // Cluster grid constants (R3). Exponential Z slicing: slice =
    // log2(depth) * scale + bias, inverted by the assignment kernel.
    const dims = settings.cluster_dims;
    scene.cluster_dims = .{ dims[0], dims[1], dims[2], settings.max_indices_per_cluster };
    const cnear = frame.camera.znear;
    const cfar = settings.cluster_far;
    if (cnear > 0 and cfar > cnear) {
        const log_ratio = std.math.log2(cfar / cnear);
        const fz: f32 = @floatFromInt(dims[2]);
        scene.cluster_z = .init(
            cnear,
            cfar,
            fz / log_ratio,
            -fz * std.math.log2(cnear) / log_ratio,
        );
    }
    if (suns.next()) |sun_entity| {
        const sun = sun_entity.c0;
        scene.sun_dir = sun.dir.normalize();
        scene.sun_color = sun.color;
        scene.sun_intensity = sun.intensity;
        frame.has_sun = true;
        frame.sun_dir = scene.sun_dir;
        if (settings.shadows_enabled and renderer.pip_shadow != null) {
            scene.sun_shadows = 1;
        }
    }
    frame.scene = scene;

    if (renderer.bg_frame_dirty) renderer.rebuildFrameBindGroup(gpu);
}

// ── extract ─────────────────────────────────────────────────────────────────
//
// Collect visible instances into the frame instance buffer, batch
// them by (material, primitive), and write the scene UBO.

const DrawItem = struct {
    vbuf: c.WGPUBuffer,
    ibuf: c.WGPUBuffer,
    index_count: u32,
    material_bg: c.WGPUBindGroup,
    instance: types.InstanceData,
};

fn extract(
    g: *ResMut(Gpu),
    r: *ResMut(Renderer),
    arena_res: *ResMut(FrameArena),
    meshes: *View(&.{ Read(Transform), Read(MeshHandle) }),
    point_lights: *View(&.{ Read(Transform), Read(PointLight) }),
    spot_lights: *View(&.{ Read(Transform), Read(SpotLight) }),
) void {
    const gpu = g.get();
    const renderer = r.get();
    const frame = &renderer.frame;
    if (!frame.active) return;

    const arena = arena_res.get().allocator();
    const env = renderer.materialEnv();

    var items: std.ArrayList(DrawItem) = .empty;

    while (meshes.next()) |entity| {
        const transform = entity.c0;
        const mesh_handle = entity.c1;

        const gpu_mesh = renderer.caches.ensureMesh(gpu, &mesh_handle.mesh) orelse continue;

        const model = transform.toMat4();
        const instance: types.InstanceData = .{
            .model = model,
            .normal_mat = model.normalMatrix(),
            // TODO(R4/TAA): track previous-frame transforms.
            .prev_model = model,
        };

        for (gpu_mesh.prims) |*prim| {
            // Material priority: component override, then the
            // primitive's authored material, then default.
            var material_bg = renderer.bg_default_material;
            const mat_handle: ?*const assets.Handle(MaterialAsset) = if (mesh_handle.material) |*h| h else if (prim.material) |*h| h else null;
            if (mat_handle) |h| {
                if (renderer.caches.ensureMaterial(gpu, &env, h)) |m| {
                    material_bg = m.bind_group;
                }
            }

            items.append(arena, .{
                .vbuf = prim.vbuf,
                .ibuf = prim.ibuf,
                .index_count = prim.index_count,
                .material_bg = material_bg,
                .instance = instance,
            }) catch @panic("OOM");
        }
    }

    // Sort by material, then geometry, for maximal batching.
    std.mem.sort(DrawItem, items.items, {}, struct {
        fn lt(_: void, a: DrawItem, b: DrawItem) bool {
            const am = @intFromPtr(a.material_bg);
            const bm = @intFromPtr(b.material_bg);
            if (am != bm) return am < bm;
            return @intFromPtr(a.vbuf) < @intFromPtr(b.vbuf);
        }
    }.lt);

    // Upload instances in sorted order and emit contiguous batches.
    const count: u32 = @intCast(items.items.len);
    renderer.ensureInstanceCapacity(gpu, @max(count, 1));

    const instances = arena.alloc(types.InstanceData, @max(count, 1)) catch @panic("OOM");
    var batches: std.ArrayList(renderer_mod.Batch) = .empty;

    var i: usize = 0;
    while (i < items.items.len) {
        const head = items.items[i];
        const first: u32 = @intCast(i);
        var n: u32 = 0;
        while (i < items.items.len and
            items.items[i].vbuf == head.vbuf and
            items.items[i].material_bg == head.material_bg) : (i += 1)
        {
            instances[i] = items.items[i].instance;
            n += 1;
        }
        batches.append(arena, .{
            .vbuf = head.vbuf,
            .ibuf = head.ibuf,
            .index_count = head.index_count,
            .material_bg = head.material_bg,
            .first_instance = first,
            .instance_count = n,
        }) catch @panic("OOM");
    }

    if (count > 0) {
        c.wgpuQueueWriteBuffer(gpu.queue, renderer.instance_buf, 0, instances.ptr, count * @sizeOf(types.InstanceData));
    }

    frame.batches = batches.items;
    frame.instance_count = count;

    // Local lights -> GPU light buffer (clamped to the budget).
    var lights: std.ArrayList(types.GpuLight) = .empty;
    const max_lights = renderer.settings.max_lights;

    while (point_lights.next()) |entity| {
        if (lights.items.len >= max_lights) break;
        const light = entity.c1;
        lights.append(arena, .{
            .pos = entity.c0.pos,
            .radius = light.radius,
            .color = light.color,
            .intensity = light.intensity,
            .dir = .init(0, -1, 0),
            .kind = 0,
            .cos_inner = 0,
            .cos_outer = 0,
        }) catch @panic("OOM");
    }
    while (spot_lights.next()) |entity| {
        if (lights.items.len >= max_lights) break;
        const light = entity.c1;
        // Spot direction: the transform's local -Z.
        const dir = entity.c0.rot.toMat4().mulDir(.init(0, 0, -1));
        lights.append(arena, .{
            .pos = entity.c0.pos,
            .radius = light.radius,
            .color = light.color,
            .intensity = light.intensity,
            .dir = dir,
            .kind = 1,
            .cos_inner = @cos(light.inner_angle * 0.5),
            .cos_outer = @cos(light.outer_angle * 0.5),
        }) catch @panic("OOM");
    }

    if (lights.items.len > 0) {
        c.wgpuQueueWriteBuffer(
            gpu.queue,
            renderer.lights_buf,
            0,
            lights.items.ptr,
            lights.items.len * @sizeOf(types.GpuLight),
        );
    }
    frame.scene.light_count = @intCast(lights.items.len);
    frame.light_count = @intCast(lights.items.len);

    // Scene UBO is final now (light counts included).
    c.wgpuQueueWriteBuffer(gpu.queue, renderer.scene_ubo, 0, &frame.scene, @sizeOf(types.SceneUbo));
}

// ── shadow ──────────────────────────────────────────────────────────────────

fn shadowPass(g: *ResMut(Gpu), r: *ResMut(Renderer)) void {
    shadows.prepare(r.get(), g.get());
    shadow_pass.record(r.get(), g.get());
}

// ── clusters ────────────────────────────────────────────────────────────────

fn clusterPass(g: *ResMut(Gpu), r: *ResMut(Renderer)) void {
    cluster_pass.record(r.get(), g.get());
}

// ── depth prepass + ssao ────────────────────────────────────────────────────

fn ssaoPass(g: *ResMut(Gpu), r: *ResMut(Renderer)) void {
    if (!r.get().settings.ssao_enabled) return;
    prepass_pass.record(r.get(), g.get());
    ssao_pass.record(r.get(), g.get());
}

// ── opaque ──────────────────────────────────────────────────────────────────

fn opaquePass(g: *ResMut(Gpu), r: *ResMut(Renderer)) void {
    opaque_pass.record(r.get(), g.get());
}

// ── present ─────────────────────────────────────────────────────────────────

fn present(g: *ResMut(Gpu), r: *ResMut(Renderer)) void {
    const gpu = g.get();
    const renderer = r.get();
    const frame = &renderer.frame;
    if (!frame.active) return;

    const bloom_view = bloom_pass.record(renderer, gpu);
    tonemap_pass.record(renderer, gpu, renderer.targets.sceneColor().view, bloom_view);

    renderer.hud.resolve(frame.encoder);

    const cmd = c.wgpuCommandEncoderFinish(frame.encoder, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("frame cmd"),
    });
    c.wgpuCommandEncoderRelease(frame.encoder);

    const cmds = [_]c.WGPUCommandBuffer{cmd};
    c.wgpuQueueSubmit(gpu.queue, cmds.len, &cmds);
    c.wgpuCommandBufferRelease(cmd);

    if (gpu.surface) |s| _ = c.wgpuSurfacePresent(s.surface);

    c.wgpuTextureViewRelease(frame.surface_view);
    c.wgpuTextureRelease(frame.surface_tex);

    renderer.hud.poll();
    frame.* = .{};
}

// ── Tests ───────────────────────────────────────────────────────────────────

test {
    _ = @import("render/gpu.zig");
    _ = @import("render/headless_test.zig");
    _ = @import("render/loaders/gltf.zig");
    _ = @import("render/loaders/image.zig");
    _ = @import("render/mesh.zig");
    _ = @import("render/shader.zig");
    _ = @import("render/shadows.zig");
    _ = @import("render/texture.zig");
    _ = @import("render/types.zig");
}
