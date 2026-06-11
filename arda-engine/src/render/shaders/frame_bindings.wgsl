// Group 0: per-frame resources, fixed for every scene pipeline
// (§3.1 of the plan). The bind group layout in renderer.zig must
// match this exactly. Group 1 is per-material, group 2 per-draw.

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<uniform> scene: Scene;
@group(0) @binding(2) var irradiance_map: texture_cube<f32>;
@group(0) @binding(3) var prefiltered_map: texture_cube<f32>;
@group(0) @binding(4) var brdf_lut: texture_2d<f32>;
@group(0) @binding(5) var env_sampler: sampler;
@group(0) @binding(6) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;
@group(0) @binding(8) var<uniform> cascades: Cascades;
@group(0) @binding(9) var<storage, read> lights: array<Light>;
@group(0) @binding(10) var<storage, read> cluster_ranges: array<vec2u>;
@group(0) @binding(11) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(12) var ssao_tex: texture_2d<f32>;

@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var mr_tex: texture_2d<f32>;
@group(1) @binding(4) var ao_tex: texture_2d<f32>;
@group(1) @binding(5) var emissive_tex: texture_2d<f32>;
@group(1) @binding(6) var mat_sampler: sampler;

@group(2) @binding(0) var<storage, read> instances: array<Instance>;
