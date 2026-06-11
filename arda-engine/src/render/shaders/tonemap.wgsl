// Fullscreen tonemap + present: exposure, operator (linear / ACES /
// AgX via scene.flags bits 1-2), optional sRGB OETF (bit 0) when the
// swapchain is not an sRGB format.

#include "types.wgsl"

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    // Single fullscreen triangle.
    let uv = vec2f(f32((vid << 1u) & 2u), f32(vid & 2u));
    var out: VsOut;
    out.clip = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(uv.x, 1.0 - uv.y);
    return out;
}

// Narkowicz ACES fit.
fn aces(x: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

// Minimal AgX (Benjamin Wrensch's approximation): keeps highlight
// hue better than ACES at the cost of a flatter look.
fn agx_default_contrast(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(color: vec3f) -> vec3f {
    let agx_mat = mat3x3f(
        vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3f(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3f(
        vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var v = agx_mat * max(color, vec3f(1e-10));
    v = clamp(log2(v), vec3f(min_ev), vec3f(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast(v);
    v = agx_mat_inv * v;
    return clamp(v, vec3f(0.0), vec3f(1.0));
}

fn srgb_encode(x: vec3f) -> vec3f {
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3f(0.0031308));
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    var color = textureSample(hdr_tex, hdr_sampler, in.uv).rgb;
    color += textureSampleLevel(bloom_tex, hdr_sampler, in.uv, 0.0).rgb * scene.bloom_strength;
    color *= scene.exposure;

    let op = (scene.flags >> 1u) & 3u;
    if (op == 1u) {
        color = aces(color);
    } else if (op == 2u) {
        color = agx(color);
    } else {
        color = clamp(color, vec3f(0.0), vec3f(1.0));
    }

    if ((scene.flags & 1u) != 0u) {
        color = srgb_encode(color);
    }

    return vec4f(color, 1.0);
}
