// IBL bake compute kernels (run once at startup / on environment
// change): equirect -> cubemap, diffuse irradiance convolution,
// GGX specular prefilter, and the split-sum BRDF LUT.

const PI: f32 = 3.14159265359;

// WebGPU cube face convention.
fn dir_for_face(face: u32, uv: vec2f) -> vec3f {
    let u = uv.x;
    let v = uv.y;
    switch face {
        case 0u: { return normalize(vec3f(1.0, -v, -u)); }
        case 1u: { return normalize(vec3f(-1.0, -v, u)); }
        case 2u: { return normalize(vec3f(u, 1.0, v)); }
        case 3u: { return normalize(vec3f(u, -1.0, -v)); }
        case 4u: { return normalize(vec3f(u, -v, 1.0)); }
        default: { return normalize(vec3f(-u, -v, -1.0)); }
    }
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2f {
    return vec2f(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2f, n: vec3f, roughness: f32) -> vec3f {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

    let h = vec3f(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);

    var up = vec3f(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.999) {
        up = vec3f(1.0, 0.0, 0.0);
    }
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

// ── equirect -> cube ────────────────────────────────────────────────────────

@group(0) @binding(0) var eq_src: texture_2d<f32>;
@group(0) @binding(1) var eq_sampler: sampler;
@group(0) @binding(2) var eq_dst: texture_storage_2d_array<rgba16float, write>;

// Manual bilinear: rgba32float sources are not filterable on the
// portable floor, so sample with textureLoad. Longitude wraps,
// latitude clamps.
fn sample_equirect(uv: vec2f) -> vec3f {
    let dims = vec2f(textureDimensions(eq_src));
    let p = uv * dims - 0.5;
    let p0 = floor(p);
    let f = p - p0;

    let w = i32(dims.x);
    let h = i32(dims.y);
    let x0 = (i32(p0.x) % w + w) % w;
    let x1 = (x0 + 1) % w;
    let y0 = clamp(i32(p0.y), 0, h - 1);
    let y1 = clamp(y0 + 1, 0, h - 1);

    let c00 = textureLoad(eq_src, vec2i(x0, y0), 0).rgb;
    let c10 = textureLoad(eq_src, vec2i(x1, y0), 0).rgb;
    let c01 = textureLoad(eq_src, vec2i(x0, y1), 0).rgb;
    let c11 = textureLoad(eq_src, vec2i(x1, y1), 0).rgb;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

@compute @workgroup_size(8, 8, 1)
fn equirect_to_cube(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(eq_dst).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    let uv = (vec2f(gid.xy) + 0.5) / f32(size) * 2.0 - 1.0;
    let dir = dir_for_face(gid.z, uv);

    let eq_uv = vec2f(
        atan2(dir.z, dir.x) / (2.0 * PI) + 0.5,
        acos(clamp(dir.y, -1.0, 1.0)) / PI,
    );
    let color = sample_equirect(eq_uv);
    textureStore(eq_dst, vec2i(gid.xy), i32(gid.z), vec4f(color, 1.0));
}

// ── diffuse irradiance ──────────────────────────────────────────────────────

@group(0) @binding(3) var ir_src: texture_cube<f32>;
@group(0) @binding(4) var ir_dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn irradiance(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(ir_dst).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    let uv = (vec2f(gid.xy) + 0.5) / f32(size) * 2.0 - 1.0;
    let n = dir_for_face(gid.z, uv);

    var up = vec3f(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.999) {
        up = vec3f(1.0, 0.0, 0.0);
    }
    let right = normalize(cross(up, n));
    let fwd = cross(n, right);

    var acc = vec3f(0.0);
    var count = 0.0;
    let dphi = 0.05;
    let dtheta = 0.025;
    for (var phi = 0.0; phi < 2.0 * PI; phi += dphi) {
        for (var theta = 0.0; theta < 0.5 * PI; theta += dtheta) {
            let tangent_dir = vec3f(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
            let dir = right * tangent_dir.x + fwd * tangent_dir.y + n * tangent_dir.z;
            acc += textureSampleLevel(ir_src, eq_sampler, dir, 0.0).rgb * cos(theta) * sin(theta);
            count += 1.0;
        }
    }
    let color = PI * acc / count;
    textureStore(ir_dst, vec2i(gid.xy), i32(gid.z), vec4f(color, 1.0));
}

// ── specular prefilter ──────────────────────────────────────────────────────

struct PrefilterParams {
    roughness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(5) var pf_dst: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(6) var<uniform> pf_params: PrefilterParams;

@compute @workgroup_size(8, 8, 1)
fn prefilter(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(pf_dst).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    let uv = (vec2f(gid.xy) + 0.5) / f32(size) * 2.0 - 1.0;
    let n = dir_for_face(gid.z, uv);
    let v = n;

    let sample_count = 256u;
    var acc = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < sample_count; i++) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, pf_params.roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let n_dot_l = dot(n, l);
        if (n_dot_l > 0.0) {
            acc += textureSampleLevel(ir_src, eq_sampler, l, 0.0).rgb * n_dot_l;
            weight += n_dot_l;
        }
    }
    let color = acc / max(weight, 1e-4);
    textureStore(pf_dst, vec2i(gid.xy), i32(gid.z), vec4f(color, 1.0));
}

// ── BRDF LUT (split-sum) ────────────────────────────────────────────────────

@group(0) @binding(7) var lut_dst: texture_storage_2d<rgba16float, write>;

fn geometry_schlick_ggx_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) / 2.0;
    return n_dot_v / (n_dot_v * (1.0 - k) + k);
}

@compute @workgroup_size(8, 8, 1)
fn brdf_lut(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(lut_dst).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    let n_dot_v = max((f32(gid.x) + 0.5) / f32(size), 1e-3);
    let roughness = (f32(gid.y) + 0.5) / f32(size);

    let v = vec3f(sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v);
    let n = vec3f(0.0, 0.0, 1.0);

    let sample_count = 1024u;
    var a = 0.0;
    var b = 0.0;
    for (var i = 0u; i < sample_count; i++) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);

        let n_dot_l = max(l.z, 0.0);
        let n_dot_h = max(h.z, 0.0);
        let v_dot_h = max(dot(v, h), 0.0);

        if (n_dot_l > 0.0) {
            let g = geometry_schlick_ggx_ibl(n_dot_v, roughness) * geometry_schlick_ggx_ibl(n_dot_l, roughness);
            let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v);
            let fc = pow(1.0 - v_dot_h, 5.0);
            a += (1.0 - fc) * g_vis;
            b += fc * g_vis;
        }
    }
    textureStore(lut_dst, vec2i(gid.xy), vec4f(a / f32(sample_count), b / f32(sample_count), 0.0, 1.0));
}
