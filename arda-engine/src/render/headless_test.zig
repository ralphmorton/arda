// Headless readback harness (the R0 "best long-term investment"):
// drives the real opaque pass against a headless device, reads the
// HDR target back, and asserts on actual pixels. No window, no
// swapchain — runs in CI wherever a GPU exists, skips elsewhere.

const std = @import("std");
const c = @import("c");
const math = @import("../math.zig");
const caches_mod = @import("caches.zig");
const gpu_mod = @import("gpu.zig");
const mesh_mod = @import("mesh.zig");
const cluster_pass = @import("passes/clusters.zig");
const opaque_pass = @import("passes/opaque.zig");
const prepass_pass = @import("passes/prepass.zig");
const renderer_mod = @import("renderer.zig");
const shadow_pass = @import("passes/shadow.zig");
const ssao_pass = @import("passes/ssao.zig");
const shadows = @import("shadows.zig");
const targets_mod = @import("targets.zig");
const types = @import("types.zig");

const testing = std.testing;

const SIZE: u32 = 256;

fn initHeadlessGpu() ?gpu_mod.Gpu {
    return gpu_mod.Gpu.initHeadless() catch |e| switch (e) {
        gpu_mod.Error.AdapterRequestFailed, gpu_mod.Error.DeviceRequestFailed => null,
        else => @panic("unexpected gpu init failure"),
    };
}

const Fixture = struct {
    sun_intensity: f32 = 3.0,
    ambient: f32 = 0.1,
    // Bake the procedural-sky IBL before rendering.
    bake_ibl: bool = false,
    ibl_intensity: f32 = 0.0,
    // Shadow scene: ground plane + sphere above it, sun straight
    // down, full shadow path (cascade fit + depth passes).
    shadow_scene: bool = false,
    // Local lights, run through the real cluster assignment.
    point_lights: []const types.GpuLight = &.{},
    // Run the depth prepass + SSAO computes (otherwise SSAO is
    // disabled so the AO binding is the white placeholder).
    run_ssao: bool = false,
};

// Camera matrices for a fixture (shared with tests so they can
// project world points to pixels).
fn fixtureCamera(fx: Fixture) struct { view: math.Mat4, proj: math.Mat4, eye: math.Vec3 } {
    const eye: math.Vec3 = if (fx.shadow_scene) .init(0, 5, 7) else .init(0, 0, 4);
    const target: math.Vec3 = if (fx.shadow_scene) .init(0, 0.5, 0) else .init(0, 0, 0);
    return .{
        .view = math.Mat4.lookAtRH(eye, target, .init(0, 1, 0)),
        .proj = math.Mat4.perspectiveReverseZ(std.math.pi / 3.0, 1.0, 0.1),
        .eye = eye,
    };
}

fn projectToPixel(fx: Fixture, p: math.Vec3) [2]u32 {
    const cam = fixtureCamera(fx);
    const clip = cam.proj.mul(cam.view).mulVec4(.init(p.x, p.y, p.z, 1));
    const fsize: f32 = @floatFromInt(SIZE);
    const x = (clip.x / clip.w * 0.5 + 0.5) * fsize;
    const y = (0.5 - clip.y / clip.w * 0.5) * fsize;
    return .{
        @intFromFloat(std.math.clamp(x, 0, fsize - 1)),
        @intFromFloat(std.math.clamp(y, 0, fsize - 1)),
    };
}

// Render one frame of a fixed scene (sphere at the origin, camera
// on +Z) and return the resolved HDR pixels as RGBA f32.
fn renderFixture(gpu: *gpu_mod.Gpu, allocator: std.mem.Allocator, fx: Fixture, out: []f32) !void {
    // Pretend the "window" is SIZE x SIZE; headless has no surface,
    // so the renderer's surface-driven paths are bypassed and we
    // drive the frame state by hand.
    gpu.configured_w = SIZE;
    gpu.configured_h = SIZE;

    var renderer = renderer_mod.Renderer.init(testing.io, allocator, gpu, .{
        .msaa_samples = 4,
        .ssao_enabled = fx.run_ssao,
    });
    defer renderer.deinit();

    try testing.expect(renderer.pip_forward != null);

    // Every pipeline must have compiled (a WGSL regression in any
    // pass shader fails here, not silently at runtime).
    try testing.expect(renderer.pip_cluster != null);
    try testing.expect(renderer.pip_shadow != null);
    try testing.expect(renderer.pip_prepass != null);
    try testing.expect(renderer.pip_ssao != null);
    try testing.expect(renderer.pip_ssao_blur != null);
    try testing.expect(renderer.pip_bloom_first != null);
    try testing.expect(renderer.pip_bloom_down != null);
    try testing.expect(renderer.pip_bloom_up != null);

    if (fx.bake_ibl) {
        renderer.ensureEnvironment(gpu);
        try testing.expect(renderer.ibl_irradiance != null);
    }
    if (renderer.bg_frame_dirty) renderer.rebuildFrameBindGroup(gpu);

    // Geometry: unit sphere (+ a ground plane in the shadow scene).
    const sphere_prim = mesh_mod.sphere(allocator, 1.0, 16, 24);
    const plane_prim = mesh_mod.plane(allocator, 20.0);
    var prims = [_]mesh_mod.Primitive{ sphere_prim, plane_prim };
    const asset: mesh_mod.MeshAsset = .{ .allocator = allocator, .primitives = &prims };
    const gpu_mesh = renderer.caches.uploadMesh(gpu, &asset);
    defer for (prims) |p| {
        allocator.free(p.vertices);
        allocator.free(p.indices);
    };
    // The cache owns nothing here (uploadMesh used directly) — track
    // and release the buffers ourselves.
    defer {
        for (gpu_mesh.prims) |p| {
            c.wgpuBufferRelease(p.vbuf);
            c.wgpuBufferRelease(p.ibuf);
        }
        allocator.free(gpu_mesh.prims);
    }

    const cam_mats = fixtureCamera(fx);
    const view = cam_mats.view;
    const proj = cam_mats.proj;
    const view_proj = proj.mul(view);

    const fsize: f32 = @floatFromInt(SIZE);
    var camera = std.mem.zeroes(types.CameraUbo);
    camera.view = view;
    camera.proj = proj;
    camera.view_proj = view_proj;
    camera.inv_view = view.inverse();
    camera.inv_proj = proj.inverse();
    camera.inv_view_proj = view_proj.inverse();
    camera.cam_pos = cam_mats.eye;
    camera.znear = 0.1;
    camera.viewport = .init(fsize, fsize, 1.0 / fsize, 1.0 / fsize);
    c.wgpuQueueWriteBuffer(gpu.queue, renderer.camera_ubo, 0, &camera, @sizeOf(types.CameraUbo));

    var scene = std.mem.zeroes(types.SceneUbo);
    // Shadow scene: sun straight down; otherwise behind the camera.
    scene.sun_dir = if (fx.shadow_scene) math.Vec3.init(0, -1, 0) else math.Vec3.init(0, 0, -1);
    scene.sun_color = .init(1, 1, 1);
    scene.sun_intensity = fx.sun_intensity;
    scene.ambient = .init(fx.ambient, fx.ambient, fx.ambient);
    scene.ibl_intensity = fx.ibl_intensity;
    if (fx.shadow_scene) scene.sun_shadows = 1;

    // Cluster constants + lights (mirrors begin_frame/extract).
    if (fx.point_lights.len > 0) {
        const dims = renderer.settings.cluster_dims;
        scene.cluster_dims = .{ dims[0], dims[1], dims[2], renderer.settings.max_indices_per_cluster };
        const cnear: f32 = 0.1;
        const cfar: f32 = renderer.settings.cluster_far;
        const log_ratio = std.math.log2(cfar / cnear);
        const fz: f32 = @floatFromInt(dims[2]);
        scene.cluster_z = .init(cnear, cfar, fz / log_ratio, -fz * std.math.log2(cnear) / log_ratio);
        scene.light_count = @intCast(fx.point_lights.len);
        c.wgpuQueueWriteBuffer(gpu.queue, renderer.lights_buf, 0, fx.point_lights.ptr, fx.point_lights.len * @sizeOf(types.GpuLight));
    }
    c.wgpuQueueWriteBuffer(gpu.queue, renderer.scene_ubo, 0, &scene, @sizeOf(types.SceneUbo));

    // Instance 0: sphere (resting on the plane in the shadow
    // scene, so there is a real contact crease); instance 1:
    // ground plane at the origin.
    const sphere_model = if (fx.shadow_scene)
        math.Mat4.fromTRS(.init(0, 1.0, 0), .identity(), .init(1, 1, 1))
    else
        math.Mat4.identity();
    const instances = [2]types.InstanceData{
        .{ .model = sphere_model, .normal_mat = .identity(), .prev_model = sphere_model },
        .{ .model = .identity(), .normal_mat = .identity(), .prev_model = .identity() },
    };
    c.wgpuQueueWriteBuffer(gpu.queue, renderer.instance_buf, 0, &instances, @sizeOf(@TypeOf(instances)));

    var batches_buf: [2]renderer_mod.Batch = undefined;
    var batch_count: usize = 1;
    batches_buf[0] = .{
        .vbuf = gpu_mesh.prims[0].vbuf,
        .ibuf = gpu_mesh.prims[0].ibuf,
        .index_count = gpu_mesh.prims[0].index_count,
        .material_bg = renderer.bg_default_material,
        .first_instance = 0,
        .instance_count = 1,
    };
    if (fx.shadow_scene) {
        batches_buf[1] = .{
            .vbuf = gpu_mesh.prims[1].vbuf,
            .ibuf = gpu_mesh.prims[1].ibuf,
            .index_count = gpu_mesh.prims[1].index_count,
            .material_bg = renderer.bg_default_material,
            .first_instance = 1,
            .instance_count = 1,
        };
        batch_count = 2;
    }

    const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("headless encoder"),
    });

    renderer.frame.active = true;
    renderer.frame.encoder = encoder;
    renderer.frame.batches = batches_buf[0..batch_count];
    renderer.frame.instance_count = @intCast(batch_count);
    renderer.frame.camera = camera;
    renderer.frame.scene = scene;
    renderer.frame.fov_y = std.math.pi / 3.0;
    renderer.frame.aspect = 1.0;
    renderer.frame.has_sun = true;
    renderer.frame.sun_dir = scene.sun_dir;

    if (fx.shadow_scene) {
        shadows.prepare(&renderer, gpu);
        shadow_pass.record(&renderer, gpu);
    }
    cluster_pass.record(&renderer, gpu);
    if (fx.run_ssao) {
        prepass_pass.record(&renderer, gpu);
        ssao_pass.record(&renderer, gpu);
    }
    opaque_pass.record(&renderer, gpu);

    // Copy the resolved HDR target into a mappable buffer.
    const bpr: u32 = SIZE * 8; // RGBA16Float; 2048 is 256-aligned
    var bdesc = std.mem.zeroes(c.WGPUBufferDescriptor);
    bdesc.label = renderer_mod.wgpuStr("readback");
    bdesc.usage = c.WGPUBufferUsage_CopyDst | c.WGPUBufferUsage_MapRead;
    bdesc.size = bpr * SIZE;
    const readback = c.wgpuDeviceCreateBuffer(gpu.device, &bdesc) orelse @panic("buffer create failed");
    defer c.wgpuBufferRelease(readback);

    var src = std.mem.zeroes(c.WGPUTexelCopyTextureInfo);
    src.texture = renderer.targets.sceneColor().tex;
    var dst = std.mem.zeroes(c.WGPUTexelCopyBufferInfo);
    dst.layout = .{ .offset = 0, .bytesPerRow = bpr, .rowsPerImage = SIZE };
    dst.buffer = readback;
    const extent: c.WGPUExtent3D = .{ .width = SIZE, .height = SIZE, .depthOrArrayLayers = 1 };
    c.wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &extent);

    const cmd = c.wgpuCommandEncoderFinish(encoder, &.{
        .nextInChain = null,
        .label = renderer_mod.wgpuStr("headless cmd"),
    });
    c.wgpuCommandEncoderRelease(encoder);
    const cmds = [_]c.WGPUCommandBuffer{cmd};
    c.wgpuQueueSubmit(gpu.queue, cmds.len, &cmds);
    c.wgpuCommandBufferRelease(cmd);

    // Map synchronously (pump until the callback fires).
    var done = false;
    _ = c.wgpuBufferMapAsync(readback, c.WGPUMapMode_Read, 0, bpr * SIZE, .{
        .nextInChain = null,
        .mode = c.WGPUCallbackMode_AllowProcessEvents,
        .callback = onMapped,
        .userdata1 = &done,
        .userdata2 = null,
    });
    var spins: u64 = 0;
    while (!done) : (spins += 1) {
        if (spins > 1 << 24) return error.MapTimeout;
        c.wgpuInstanceProcessEvents(gpu.instance);
    }

    const range = c.wgpuBufferGetConstMappedRange(readback, 0, bpr * SIZE) orelse return error.MapFailed;
    const halves: [*]const f16 = @ptrCast(@alignCast(range));
    for (0..SIZE * SIZE * 4) |i| out[i] = @floatCast(halves[i]);
    c.wgpuBufferUnmap(readback);
}

fn onMapped(
    status: c.WGPUMapAsyncStatus,
    _: c.WGPUStringView,
    userdata1: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    const done: *bool = @ptrCast(@alignCast(userdata1.?));
    if (status == c.WGPUMapAsyncStatus_Success) done.* = true;
}

fn px(pixels: []const f32, x: u32, y: u32) [4]f32 {
    const i = (@as(usize, y) * SIZE + x) * 4;
    return pixels[i..][0..4].*;
}

test "headless: sun-lit sphere renders with correct light falloff" {
    var gpu = initHeadlessGpu() orelse return error.SkipZigTest;
    defer gpu.deinit();

    const pixels = try testing.allocator.alloc(f32, SIZE * SIZE * 4);
    defer testing.allocator.free(pixels);

    try renderFixture(&gpu, testing.allocator, .{}, pixels);

    // Background (corner) is the clear color: black.
    const corner = px(pixels, 2, 2);
    try testing.expectApproxEqAbs(@as(f32, 0.0), corner[0], 1e-3);

    // Sphere centre is lit by the head-on sun: clearly non-black,
    // alpha 1.
    const centre = px(pixels, SIZE / 2, SIZE / 2);
    try testing.expect(centre[0] > 0.2);
    try testing.expectApproxEqAbs(@as(f32, 1.0), centre[3], 1e-3);

    // Default material is grey (albedo 0.8): roughly neutral chroma.
    try testing.expectApproxEqAbs(centre[0], centre[1], 0.05);
    try testing.expectApproxEqAbs(centre[1], centre[2], 0.05);

    // Lighting falls off toward the silhouette (N·L shrinks). The
    // unit sphere at distance 4 under a 60° fov spans ~55px of
    // half-width; +44px is ~80% of the way to the silhouette.
    const edge = px(pixels, SIZE / 2 + 44, SIZE / 2);
    try testing.expect(edge[0] < centre[0]);
    try testing.expect(edge[0] > 0.0); // but still inside + ambient-lit
}

test "headless: sun shadow darkens the plane under the sphere" {
    var gpu = initHeadlessGpu() orelse return error.SkipZigTest;
    defer gpu.deinit();

    const pixels = try testing.allocator.alloc(f32, SIZE * SIZE * 4);
    defer testing.allocator.free(pixels);

    const fx: Fixture = .{ .shadow_scene = true, .ambient = 0.05 };
    try renderFixture(&gpu, testing.allocator, fx, pixels);

    // The sun is straight down; the sphere (r=1 at y=1.5) casts a
    // unit-disc shadow around the plane origin. Sample a plane
    // point inside the disc and one well outside it.
    const shadowed_px = projectToPixel(fx, .init(0.5, 0, 0.5));
    const lit_px = projectToPixel(fx, .init(4.0, 0, 0.5));

    const shadowed = px(pixels, shadowed_px[0], shadowed_px[1]);
    const lit = px(pixels, lit_px[0], lit_px[1]);

    // Lit plane sees the full sun; the shadowed point only ambient.
    try testing.expect(lit[0] > 0.3);
    try testing.expect(shadowed[0] < lit[0] * 0.5);
    // No peter-panning sanity: the shadow must actually reach the
    // contact region under the sphere (already covered by the
    // sample point at r≈0.7).
}

test "headless: clustered point lights illuminate their own regions" {
    var gpu = initHeadlessGpu() orelse return error.SkipZigTest;
    defer gpu.deinit();

    const pixels = try testing.allocator.alloc(f32, SIZE * SIZE * 4);
    defer testing.allocator.free(pixels);

    // Dark plane lit only by two local lights: red on the left,
    // blue on the right, through the real assignment compute.
    const lights = [_]types.GpuLight{
        .{ .pos = .init(-3, 1, 0), .radius = 4, .color = .init(1, 0, 0), .intensity = 12, .dir = .init(0, -1, 0), .kind = 0, .cos_inner = 0, .cos_outer = 0 },
        .{ .pos = .init(3, 1, 0), .radius = 4, .color = .init(0, 0, 1), .intensity = 12, .dir = .init(0, -1, 0), .kind = 0, .cos_inner = 0, .cos_outer = 0 },
    };

    const fx: Fixture = .{
        .shadow_scene = true, // plane + camera framing
        .sun_intensity = 0.0,
        .ambient = 0.0,
        .point_lights = &lights,
    };
    try renderFixture(&gpu, testing.allocator, fx, pixels);

    const left_px = projectToPixel(fx, .init(-3, 0, 0));
    const right_px = projectToPixel(fx, .init(3, 0, 0));

    const left = px(pixels, left_px[0], left_px[1]);
    const right = px(pixels, right_px[0], right_px[1]);

    // Each region is dominated by its own light's color.
    try testing.expect(left[0] > 0.05);
    try testing.expect(left[0] > left[2] * 4.0);
    try testing.expect(right[2] > 0.05);
    try testing.expect(right[2] > right[0] * 4.0);

    // Outside both radii the plane is black (no sun, no ambient):
    // proves fragments only evaluate their own froxel's lights.
    const far_px = projectToPixel(fx, .init(0, 0, -6));
    const far = px(pixels, far_px[0], far_px[1]);
    try testing.expect(far[0] < 0.01 and far[2] < 0.01);
}

test "headless: SSAO darkens the sphere-plane contact region" {
    var gpu = initHeadlessGpu() orelse return error.SkipZigTest;
    defer gpu.deinit();

    const pixels = try testing.allocator.alloc(f32, SIZE * SIZE * 4);
    defer testing.allocator.free(pixels);

    // Ambient-only scene so brightness differences come purely from
    // the AO term. The sphere sits at y=1.5 (r=1): its underside
    // and the plane beneath form the crease SSAO must darken.
    const fx: Fixture = .{
        .shadow_scene = true,
        .sun_intensity = 0.0,
        .ambient = 0.5,
        .run_ssao = true,
    };
    try renderFixture(&gpu, testing.allocator, fx, pixels);

    // Plane point right at the contact crease vs one far away.
    const crease_px = projectToPixel(fx, .init(0.5, 0, 0.5));
    const open_px = projectToPixel(fx, .init(5.0, 0, 0.5));

    const crease = px(pixels, crease_px[0], crease_px[1]);
    const open = px(pixels, open_px[0], open_px[1]);

    // AO darkens only the crease (no haloing on open ground).
    try testing.expect(open[0] > 0.2);
    try testing.expect(crease[0] < open[0] * 0.92);
}

test "headless: IBL alone lights the sphere after the bake" {
    var gpu = initHeadlessGpu() orelse return error.SkipZigTest;
    defer gpu.deinit();

    const pixels = try testing.allocator.alloc(f32, SIZE * SIZE * 4);
    defer testing.allocator.free(pixels);

    // No sun, no constant ambient: any light on the sphere comes
    // from the baked procedural-sky environment.
    try renderFixture(&gpu, testing.allocator, .{
        .sun_intensity = 0.0,
        .ambient = 0.0,
        .bake_ibl = true,
        .ibl_intensity = 1.0,
    }, pixels);

    const centre = px(pixels, SIZE / 2, SIZE / 2);
    try testing.expect(centre[0] > 0.01);
    // The procedural sky is blue-ish at the zenith; a point on the
    // upper hemisphere should skew blue over red.
    const upper = px(pixels, SIZE / 2, SIZE / 2 - 40);
    try testing.expect(upper[2] > upper[0]);
    // Background stays black (no skybox pass yet).
    const corner = px(pixels, 2, 2);
    try testing.expectApproxEqAbs(@as(f32, 0.0), corner[0], 1e-3);
}
