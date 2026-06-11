// Shared struct declarations. Every struct here is mirrored by an
// extern struct in render/types.zig (or material.zig) with comptime
// layout asserts — keep them in lockstep.

struct Camera {
    view: mat4x4f,
    proj: mat4x4f,
    view_proj: mat4x4f,
    inv_view: mat4x4f,
    inv_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    cam_pos: vec3f,
    znear: f32,
    // w, h, 1/w, 1/h
    viewport: vec4f,
}

struct Scene {
    sun_dir: vec3f,
    sun_shadows: u32,
    sun_color: vec3f,
    sun_intensity: f32,
    ambient: vec3f,
    ibl_intensity: f32,
    exposure: f32,
    time: f32,
    light_count: u32,
    // bit0: encode sRGB in tonemap; bits 1-2: tonemap operator.
    flags: u32,
    // xyz: cluster grid dims, w: max light indices per cluster.
    cluster_dims: vec4u,
    // x: znear, y: cluster far, z/w: exponential slice scale/bias.
    cluster_z: vec4f,
    bloom_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

struct Cascades {
    light_view_proj: array<mat4x4f, 4>,
    // View-space depth at which each cascade ends.
    splits: vec4f,
    // x: cascade count, y: atlas texel size, z: pcf radius in texels.
    params: vec4f,
}

struct Light {
    pos: vec3f,
    radius: f32,
    color: vec3f,
    intensity: f32,
    dir: vec3f,
    kind: u32, // 0 = point, 1 = spot
    cos_inner: f32,
    cos_outer: f32,
    _pad: vec2f,
}

struct Instance {
    model: mat4x4f,
    normal_mat: mat4x4f,
    prev_model: mat4x4f,
}

struct Material {
    base_color: vec4f,
    emissive: vec3f,
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    occlusion_strength: f32,
    // bit0: has normal texture.
    flags: u32,
}
