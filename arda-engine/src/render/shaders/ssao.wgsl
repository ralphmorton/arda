// SSAO (R4): hemisphere occlusion from the single-sample depth
// pre-pass, plus a depth-aware blur. View-space position is
// reconstructed from reverse-Z depth; normals from depth
// gradients (no normal target needed).

#include "types.wgsl"

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var ao_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var ao_in: texture_2d<f32>;
@group(0) @binding(4) var blur_out: texture_storage_2d<rgba8unorm, write>;

const SAMPLE_COUNT: u32 = 16u;
const RADIUS: f32 = 0.6;
const BIAS: f32 = 0.02;
const INTENSITY: f32 = 1.0;

// Precomputed hemisphere kernel (cosine-ish weighted spiral).
const KERNEL = array<vec3f, 16>(
    vec3f(0.5381, 0.1856, 0.4319),
    vec3f(0.1379, 0.2486, 0.4430),
    vec3f(0.3371, 0.5679, 0.0057),
    vec3f(-0.6999, -0.0451, 0.0019),
    vec3f(0.0689, -0.1598, 0.8547),
    vec3f(0.0560, 0.0069, 0.1843),
    vec3f(-0.0146, 0.1402, 0.0762),
    vec3f(0.0100, -0.1924, 0.0344),
    vec3f(-0.3577, -0.5301, 0.4358),
    vec3f(-0.3169, 0.1063, 0.0158),
    vec3f(0.0103, -0.5869, 0.0046),
    vec3f(-0.0897, -0.4940, 0.3287),
    vec3f(0.7119, -0.0154, 0.0918),
    vec3f(-0.0533, 0.0596, 0.5411),
    vec3f(0.0352, -0.0631, 0.5460),
    vec3f(-0.4776, 0.2847, 0.0271),
);

// Reverse-Z infinite projection: ndc.z = znear / view_distance.
fn view_depth_at(coord: vec2i, dims: vec2i) -> f32 {
    let cl = clamp(coord, vec2i(0), dims - 1);
    let d = textureLoad(depth_tex, cl, 0);
    if (d <= 1e-7) {
        return 1e8; // sky
    }
    return cam.znear / d;
}

fn view_pos_at(coord: vec2i, dims: vec2i) -> vec3f {
    let vd = view_depth_at(coord, dims);
    let uv = (vec2f(coord) + 0.5) / vec2f(dims);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let p00 = cam.proj[0][0];
    let p11 = cam.proj[1][1];
    return vec3f(ndc.x * vd / p00, ndc.y * vd / p11, -vd);
}

fn hash12(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@compute @workgroup_size(8, 8, 1)
fn ssao(@builtin(global_invocation_id) gid: vec3u) {
    let dims = vec2i(textureDimensions(ao_out));
    let coord = vec2i(gid.xy);
    if (coord.x >= dims.x || coord.y >= dims.y) {
        return;
    }

    let centre_depth = view_depth_at(coord, dims);
    if (centre_depth > 1e7) {
        textureStore(ao_out, coord, vec4f(1.0));
        return;
    }

    let p = view_pos_at(coord, dims);

    // Normal from depth gradients, picking the smaller-delta side
    // to avoid edge artifacts.
    let px1 = view_pos_at(coord + vec2i(1, 0), dims);
    let px2 = view_pos_at(coord - vec2i(1, 0), dims);
    let py1 = view_pos_at(coord + vec2i(0, 1), dims);
    let py2 = view_pos_at(coord - vec2i(0, 1), dims);
    var dx = px1 - p;
    if (abs(px2.z - p.z) < abs(px1.z - p.z)) {
        dx = p - px2;
    }
    var dy = py1 - p;
    if (abs(py2.z - p.z) < abs(py1.z - p.z)) {
        dy = p - py2;
    }
    let n = normalize(cross(dy, dx));

    // Random per-pixel rotation for the kernel.
    let angle = hash12(vec2f(coord)) * 6.28318;
    let s = sin(angle);
    let cgl = cos(angle);
    var up = vec3f(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.99) {
        up = vec3f(1.0, 0.0, 0.0);
    }
    var t = normalize(cross(up, n));
    let b0 = cross(n, t);
    let tr = t * cgl + b0 * s;
    let br = b0 * cgl - t * s;

    let p00 = cam.proj[0][0];
    let p11 = cam.proj[1][1];

    var occlusion = 0.0;
    for (var i = 0u; i < SAMPLE_COUNT; i++) {
        let k = KERNEL[i];
        let sample_vs = p + (tr * k.x + br * k.y + n * k.z) * RADIUS;

        // Project to screen.
        let sd = -sample_vs.z;
        if (sd < 0.01) {
            continue;
        }
        let ndc = vec2f(sample_vs.x * p00 / sd, sample_vs.y * p11 / sd);
        let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
            continue;
        }
        let scoord = vec2i(uv * vec2f(dims));
        let stored = view_depth_at(scoord, dims);

        // Occluded when the stored surface is in front of the
        // sample point; range check avoids haloing.
        if (stored < sd - BIAS) {
            let range = smoothstep(0.0, 1.0, RADIUS / max(abs(centre_depth - stored), 1e-4));
            occlusion += range;
        }
    }

    let ao = clamp(1.0 - INTENSITY * occlusion / f32(SAMPLE_COUNT) * 2.0, 0.0, 1.0);
    textureStore(ao_out, coord, vec4f(ao));
}

@compute @workgroup_size(8, 8, 1)
fn blur(@builtin(global_invocation_id) gid: vec3u) {
    let dims = vec2i(textureDimensions(blur_out));
    let coord = vec2i(gid.xy);
    if (coord.x >= dims.x || coord.y >= dims.y) {
        return;
    }

    var sum = 0.0;
    for (var dy = -2; dy <= 1; dy++) {
        for (var dx = -2; dx <= 1; dx++) {
            let cl = clamp(coord + vec2i(dx, dy), vec2i(0), dims - 1);
            sum += textureLoad(ao_in, cl, 0).r;
        }
    }
    textureStore(blur_out, coord, vec4f(sum / 16.0));
}
