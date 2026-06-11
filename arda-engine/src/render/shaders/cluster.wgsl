// Froxel light assignment (R3). One thread per cluster: compute
// the cluster's view-space AABB analytically, test every light,
// and write a fixed-stride index slice. Fixed stride means no
// atomics and overflow clamps instead of corrupting memory.

#include "types.wgsl"

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<uniform> scene: Scene;
@group(0) @binding(2) var<storage, read> lights: array<Light>;
@group(0) @binding(3) var<storage, read_write> ranges: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> cluster_indices: array<u32>;

@compute @workgroup_size(64)
fn assign(@builtin(global_invocation_id) gid: vec3u) {
    let dims = scene.cluster_dims.xyz;
    let cluster_count = dims.x * dims.y * dims.z;
    let ci = gid.x;
    if (ci >= cluster_count) {
        return;
    }

    let cx = ci % dims.x;
    let cy = (ci / dims.x) % dims.y;
    let cz = ci / (dims.x * dims.y);

    // Exponential Z slices: depth(z) = near * (far/near)^(z/dims.z).
    let znear = scene.cluster_z.x;
    let zfar = scene.cluster_z.y;
    let z0 = znear * pow(zfar / znear, f32(cz) / f32(dims.z));
    let z1 = znear * pow(zfar / znear, f32(cz + 1u) / f32(dims.z));

    // Tile bounds in NDC. Cluster y is screen-space (top-down), NDC
    // y is bottom-up.
    let nx0 = (f32(cx) / f32(dims.x)) * 2.0 - 1.0;
    let nx1 = (f32(cx + 1u) / f32(dims.x)) * 2.0 - 1.0;
    let ny0 = 1.0 - 2.0 * f32(cy + 1u) / f32(dims.y);
    let ny1 = 1.0 - 2.0 * f32(cy) / f32(dims.y);

    // Unproject: for the projection used here, view.x at depth d is
    // ndc.x * d / proj[0][0] (and likewise y), view.z = -d.
    let p00 = cam.proj[0][0];
    let p11 = cam.proj[1][1];

    var aabb_min = vec3f(1e30);
    var aabb_max = vec3f(-1e30);
    for (var i = 0u; i < 8u; i++) {
        let d = select(z0, z1, (i & 4u) != 0u);
        let nx = select(nx0, nx1, (i & 1u) != 0u);
        let ny = select(ny0, ny1, (i & 2u) != 0u);
        let p = vec3f(nx * d / p00, ny * d / p11, -d);
        aabb_min = min(aabb_min, p);
        aabb_max = max(aabb_max, p);
    }

    let stride = scene.cluster_dims.w;
    let base = ci * stride;
    var count = 0u;

    for (var l = 0u; l < scene.light_count; l++) {
        let pos_vs = (cam.view * vec4f(lights[l].pos, 1.0)).xyz;
        let closest = clamp(pos_vs, aabb_min, aabb_max);
        let delta = closest - pos_vs;
        let r = lights[l].radius;
        if (dot(delta, delta) <= r * r) {
            if (count < stride) {
                cluster_indices[base + count] = l;
                count += 1u;
            }
            // Overflow: clamp — drop the light rather than corrupt.
        }
    }

    ranges[ci] = vec2u(base, count);
}
