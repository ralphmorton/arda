const std = @import("std");
const math = @import("../math.zig");
const assets = @import("../asset.zig");
const mesh = @import("mesh.zig");
const material = @import("material.zig");

const Vec2 = math.Vec2;
const Vec3 = math.Vec3;
const Vec4 = math.Vec4;
const Quat = math.Quat;
const Mat4 = math.Mat4;

// ── Components ──────────────────────────────────────────────────────────────

pub const Transform = extern struct {
    pos: Vec3 = .init(0, 0, 0),
    rot: Quat = .identity(),
    scale: Vec3 = .init(1, 1, 1),

    pub fn toMat4(self: *const Transform) Mat4 {
        return .fromTRS(self.pos, self.rot, self.scale);
    }
};

pub const Camera = struct {
    fov_y: f32 = std.math.pi / 3.0,
    znear: f32 = 0.1,
    projection: enum { perspective } = .perspective,
};

pub const DirectionalLight = extern struct {
    // Direction the light travels (i.e. from sun toward scene).
    dir: Vec3 = .init(-0.4, -1.0, -0.3),
    _pad: f32 = 0,
    color: Vec3 = .init(1, 1, 1),
    intensity: f32 = 4.0,
};

// Local lights (R3). Position comes from the entity's Transform;
// a spot light points down the transform's local -Z.
pub const PointLight = extern struct {
    color: Vec3 = .init(1, 1, 1),
    intensity: f32 = 20.0,
    radius: f32 = 10.0,
};

pub const SpotLight = extern struct {
    color: Vec3 = .init(1, 1, 1),
    intensity: f32 = 30.0,
    radius: f32 = 15.0,
    // Cone angles in radians (full hotspot / falloff edge).
    inner_angle: f32 = 0.4,
    outer_angle: f32 = 0.6,
};

// A renderable: a mesh plus an optional whole-mesh material
// override. The component owns its handles; they are released
// when the component is removed or the pool is torn down.
pub const MeshHandle = struct {
    mesh: assets.Handle(mesh.MeshAsset),
    material: ?assets.Handle(material.MaterialAsset) = null,

    pub fn deinit(self: *MeshHandle) void {
        self.mesh.deinit();
        if (self.material) |m| m.deinit();
    }
};

// ── Resources ───────────────────────────────────────────────────────────────

pub const RenderSettings = struct {
    // Exposure applied in the tonemap pass (EV-ish multiplier).
    exposure: f32 = 1.0,
    // Constant ambient term until IBL is baked (linear RGB).
    ambient: Vec3 = .init(0.03, 0.03, 0.035),
    // Optional directory to hot-reload WGSL from. When null the
    // embedded shader sources are used (ship mode).
    shader_dir: ?[]const u8 = null,
    // Optional equirect .hdr environment to drive IBL. When null
    // a procedural sky is generated and prefiltered instead.
    environment_url: ?[]const u8 = null,
    ibl_intensity: f32 = 1.0,
    // R2 — sun shadows.
    shadows_enabled: bool = true,
    shadow_resolution: u32 = 2048,
    cascade_count: u32 = 4,
    shadow_max_distance: f32 = 80.0,
    // R3 — clustered lighting.
    cluster_dims: [3]u32 = .{ 16, 9, 24 },
    max_lights: u32 = 4096,
    max_indices_per_cluster: u32 = 64,
    cluster_far: f32 = 200.0,
    // R4 — post stack toggles.
    ssao_enabled: bool = true,
    bloom_enabled: bool = true,
    bloom_strength: f32 = 0.04,
    tonemap: Tonemap = .aces,
    msaa_samples: u32 = 4,
    // Timestamp HUD: log per-pass GPU ms every N frames (0 = off).
    hud_log_interval: u32 = 0,

    pub const Tonemap = enum(u32) { linear = 0, aces = 1, agx = 2 };
};

// Per-frame CPU scratch. Reset by the engine at the top of every
// tick — allocations live until the same point next tick. Render
// systems use it for draw/light lists; game systems may use it for
// per-tick scratch but must not retain pointers across ticks, and
// must not allocate from parallel systems (it is not thread-safe).
pub const FrameArena = struct {
    arena: std.heap.ArenaAllocator,

    pub fn init(child: std.mem.Allocator) FrameArena {
        return .{ .arena = std.heap.ArenaAllocator.init(child) };
    }

    pub fn deinit(self: *FrameArena) void {
        self.arena.deinit();
    }

    pub fn allocator(self: *FrameArena) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn reset(self: *FrameArena) void {
        _ = self.arena.reset(.retain_capacity);
    }
};

// ── GPU-mirrored structs ────────────────────────────────────────────────────
//
// Every struct here mirrors a WGSL uniform/storage declaration in
// shaders/common.wgsl. extern layout + explicit padding, with
// comptime size/offset asserts so a drift fails the build, not a
// debugging session (§3.3 of the plan).

pub const CameraUbo = extern struct {
    view: Mat4,
    proj: Mat4,
    view_proj: Mat4,
    inv_view: Mat4,
    inv_proj: Mat4,
    inv_view_proj: Mat4,
    cam_pos: Vec3,
    znear: f32,
    // viewport: w, h, 1/w, 1/h
    viewport: Vec4,
};

comptime {
    std.debug.assert(@sizeOf(CameraUbo) == 6 * 64 + 16 + 16);
    std.debug.assert(@offsetOf(CameraUbo, "cam_pos") == 384);
    std.debug.assert(@offsetOf(CameraUbo, "viewport") == 400);
}

pub const SceneUbo = extern struct {
    sun_dir: Vec3,
    sun_shadows: u32, // 1 when the cascade atlas is valid
    sun_color: Vec3,
    sun_intensity: f32,
    ambient: Vec3,
    ibl_intensity: f32,
    exposure: f32,
    time: f32,
    light_count: u32,
    flags: u32, // bit0: encode sRGB in tonemap
    // Clustering (R3): dims xyz, max indices per cluster in w.
    cluster_dims: [4]u32,
    // x: znear, y: cluster_far, z/w: exponential slice scale/bias.
    cluster_z: Vec4,
    // R4 post.
    bloom_strength: f32,
    _pad: [3]f32 = .{ 0, 0, 0 },
};

pub const SCENE_FLAG_SRGB_ENCODE: u32 = 1;

comptime {
    std.debug.assert(@sizeOf(SceneUbo) == 112);
    std.debug.assert(@offsetOf(SceneUbo, "cluster_dims") == 64);
    std.debug.assert(@offsetOf(SceneUbo, "cluster_z") == 80);
    std.debug.assert(@offsetOf(SceneUbo, "bloom_strength") == 96);
}

pub const InstanceData = extern struct {
    model: Mat4,
    normal_mat: Mat4,
    prev_model: Mat4,
};

comptime {
    std.debug.assert(@sizeOf(InstanceData) == 192);
}

// R2: cascade matrices + split depths.
pub const MAX_CASCADES: usize = 4;

pub const CascadesUbo = extern struct {
    light_view_proj: [MAX_CASCADES]Mat4,
    // View-space depth at which each cascade ends.
    splits: Vec4,
    // x: cascade count, y: atlas texel size, z: pcf radius in texels.
    params: Vec4,
};

comptime {
    std.debug.assert(@sizeOf(CascadesUbo) == 4 * 64 + 32);
}

// R3: one GPU light. Matches `Light` in common.wgsl (std430).
pub const GpuLight = extern struct {
    pos: Vec3,
    radius: f32,
    color: Vec3,
    intensity: f32,
    dir: Vec3,
    kind: u32, // 0 = point, 1 = spot
    cos_inner: f32,
    cos_outer: f32,
    _pad: [2]f32 = .{ 0, 0 },
};

comptime {
    std.debug.assert(@sizeOf(GpuLight) == 64);
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "Transform.toMat4 composes TRS" {
    const t = Transform{ .pos = .init(1, 2, 3) };
    const m = t.toMat4();
    try testing.expectApproxEqAbs(@as(f32, 1), m.c[3].x, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 2), m.c[3].y, 1e-6);
}
