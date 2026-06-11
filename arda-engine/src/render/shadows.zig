const std = @import("std");
const c = @import("c");
const math = @import("../math.zig");
const gpu_mod = @import("gpu.zig");
const renderer_mod = @import("renderer.zig");
const types = @import("types.zig");

const Gpu = gpu_mod.Gpu;
const Mat4 = math.Mat4;
const Renderer = renderer_mod.Renderer;
const Vec3 = math.Vec3;
const Vec4 = math.Vec4;

// Practical split scheme blend factor (0 = uniform, 1 = log).
const SPLIT_LAMBDA: f32 = 0.6;

// Fit one stabilized cascade: bound the frustum slice with a
// sphere (orientation-invariant -> constant ortho size), snap the
// centre to shadow-texel increments in light space (kills crawling
// on camera motion), and build the reverse-Z ortho light matrix.
pub fn fitCascade(
    inv_view: *const Mat4,
    fov_y: f32,
    aspect: f32,
    slice_near: f32,
    slice_far: f32,
    sun_dir: Vec3,
    resolution: u32,
) Mat4 {
    // Slice corners in view space.
    const tan_half = @tan(fov_y * 0.5);
    var corners: [8]Vec3 = undefined;
    for ([2]f32{ slice_near, slice_far }, 0..) |d, di| {
        const hh = d * tan_half;
        const hw = hh * aspect;
        corners[di * 4 + 0] = .init(-hw, -hh, -d);
        corners[di * 4 + 1] = .init(hw, -hh, -d);
        corners[di * 4 + 2] = .init(hw, hh, -d);
        corners[di * 4 + 3] = .init(-hw, hh, -d);
    }

    // World-space bounding sphere: centre on the view ray, radius
    // from the farthest corner (computed in view space, transformed
    // out). Using the sphere keeps the ortho extent constant as the
    // camera rotates.
    const centre_vs = Vec3.init(0, 0, -(slice_near + slice_far) * 0.5);
    var radius: f32 = 0;
    for (corners) |corner| {
        radius = @max(radius, corner.sub(centre_vs).len());
    }
    // Round the radius up slightly so it doesn't change with tiny
    // fov/aspect jitter.
    radius = @ceil(radius * 16.0) / 16.0;

    var centre_ws = inv_view.mulPoint(centre_vs);

    const dir = sun_dir.normalize();
    const up: Vec3 = if (@abs(dir.y) > 0.95) .init(0, 0, 1) else .init(0, 1, 0);

    // Snap the centre to texel increments in light space.
    const texel = (2.0 * radius) / @as(f32, @floatFromInt(resolution));
    const light_rot = Mat4.lookAtRH(.init(0, 0, 0), dir, up);
    var centre_ls = light_rot.mulPoint(centre_ws);
    centre_ls.x = @floor(centre_ls.x / texel) * texel;
    centre_ls.y = @floor(centre_ls.y / texel) * texel;
    centre_ws = light_rot.inverse().mulPoint(centre_ls);

    // Pull the light eye back far enough to catch casters outside
    // the slice (towers shadowing the slice from far above).
    const backup = @max(radius * 2.0, 25.0);
    const eye = centre_ws.sub(dir.scale(backup));
    const view = Mat4.lookAtRH(eye, centre_ws, up);
    const proj = Mat4.orthoReverseZ(-radius, radius, -radius, radius, 0.0, backup + radius);

    return proj.mul(view);
}

// Compute per-frame cascade matrices + splits into the frame state
// and upload the cascade/pass UBOs. Runs before the shadow passes.
pub fn prepare(r: *Renderer, gpu: *Gpu) void {
    const frame = &r.frame;
    if (!frame.active) return;
    if (frame.scene.sun_shadows == 0) return;

    const settings = &r.settings;
    const count = r.cascadeCount();
    const near = frame.camera.znear;
    const far = settings.shadow_max_distance;

    var splits: [types.MAX_CASCADES]f32 = @splat(far);
    for (0..count) |i| {
        const p = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(count));
        const uniform = near + (far - near) * p;
        const log = near * std.math.pow(f32, far / near, p);
        splits[i] = uniform + (log - uniform) * SPLIT_LAMBDA;
    }

    var cascades = std.mem.zeroes(types.CascadesUbo);
    var slice_near = near;
    for (0..count) |i| {
        cascades.light_view_proj[i] = fitCascade(
            &frame.camera.inv_view,
            frame.fov_y,
            frame.aspect,
            slice_near,
            splits[i],
            frame.sun_dir,
            settings.shadow_resolution,
        );
        slice_near = splits[i];
    }
    cascades.splits = .init(splits[0], splits[1], splits[2], splits[3]);
    cascades.params = .init(
        @floatFromInt(count),
        1.0 / @as(f32, @floatFromInt(settings.shadow_resolution)),
        1.0, // pcf radius in texels
        0,
    );

    frame.cascades = cascades;
    c.wgpuQueueWriteBuffer(gpu.queue, r.cascades_ubo, 0, &cascades, @sizeOf(types.CascadesUbo));

    // Per-cascade pass UBOs drive the depth-only vertex shader.
    for (0..count) |i| {
        c.wgpuQueueWriteBuffer(gpu.queue, r.pass_ubos[1 + i], 0, &cascades.light_view_proj[i], 64);
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "fitCascade: slice corners land inside the light clip volume" {
    const view = Mat4.lookAtRH(.init(3, 2, 5), .init(0, 0, 0), .init(0, 1, 0));
    const inv_view = view.inverse();
    const fov: f32 = std.math.pi / 3.0;
    const aspect: f32 = 16.0 / 9.0;
    const sun = Vec3.init(-0.4, -1.0, -0.3);

    const lvp = fitCascade(&inv_view, fov, aspect, 0.1, 12.0, sun, 2048);

    // Every slice corner must project inside the ortho volume.
    const tan_half = @tan(fov * 0.5);
    for ([2]f32{ 0.1, 12.0 }) |d| {
        const hh = d * tan_half;
        const hw = hh * aspect;
        for ([4][2]f32{ .{ -1, -1 }, .{ 1, -1 }, .{ 1, 1 }, .{ -1, 1 } }) |sgn| {
            const ws = inv_view.mulPoint(.init(sgn[0] * hw, sgn[1] * hh, -d));
            const clip = lvp.mulVec4(.init(ws.x, ws.y, ws.z, 1));
            try testing.expect(@abs(clip.x) <= clip.w + 1e-3);
            try testing.expect(@abs(clip.y) <= clip.w + 1e-3);
            try testing.expect(clip.z >= -1e-3 and clip.z <= clip.w + 1e-3);
        }
    }
}

test "fitCascade: stable under camera rotation (texel-snapped origin)" {
    const fov: f32 = std.math.pi / 3.0;
    const sun = Vec3.init(-0.3, -1.0, -0.2);

    // Two slightly different camera orientations at the same spot.
    const v1 = Mat4.lookAtRH(.init(0, 2, 0), .init(1, 2, 0.0), .init(0, 1, 0));
    const v2 = Mat4.lookAtRH(.init(0, 2, 0), .init(1, 2, 0.02), .init(0, 1, 0));

    const m1 = fitCascade(&v1.inverse(), fov, 1.5, 0.1, 10.0, sun, 1024);
    const m2 = fitCascade(&v2.inverse(), fov, 1.5, 0.1, 10.0, sun, 1024);

    // A fixed world point's shadow-map texel must not crawl: the
    // projected positions differ by an exact texel multiple (the
    // snap), i.e. their fractional texel coordinates match.
    const p = Vec4.init(2, 0, 1, 1);
    const c1 = m1.mulVec4(p);
    const c2 = m2.mulVec4(p);
    const res: f32 = 1024;
    // NDC -> texel coordinates.
    const t1x = (c1.x / c1.w * 0.5 + 0.5) * res;
    const t2x = (c2.x / c2.w * 0.5 + 0.5) * res;
    const fract1 = t1x - @floor(t1x);
    const fract2 = t2x - @floor(t2x);
    try testing.expectApproxEqAbs(fract1, fract2, 0.02);
}
