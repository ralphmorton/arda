// Bloom (R4): bright-pass + progressive downsample, then additive
// upsample (dual-filter style). Operates on resolved HDR; the
// result composites in the tonemap pass.

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let uv = vec2f(f32((vid << 1u) & 2u), f32(vid & 2u));
    var out: VsOut;
    out.clip = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(uv.x, 1.0 - uv.y);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

const THRESHOLD: f32 = 1.0;
const KNEE: f32 = 0.5;

fn downsample_13tap(uv: vec2f) -> vec3f {
    let texel = 1.0 / vec2f(textureDimensions(src_tex));
    // 4 inner + 9 outer taps (Jimenez-style weights, simplified).
    var c = textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb * 0.25;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(-1.0, -1.0), 0.0).rgb * 0.125;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(1.0, -1.0), 0.0).rgb * 0.125;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(-1.0, 1.0), 0.0).rgb * 0.125;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(1.0, 1.0), 0.0).rgb * 0.125;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(-2.0, 0.0), 0.0).rgb * 0.0625;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(2.0, 0.0), 0.0).rgb * 0.0625;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(0.0, -2.0), 0.0).rgb * 0.0625;
    c += textureSampleLevel(src_tex, src_sampler, uv + texel * vec2f(0.0, 2.0), 0.0).rgb * 0.0625;
    return c;
}

// First downsample: soft-threshold the brights.
@fragment
fn fs_down_first(in: VsOut) -> @location(0) vec4f {
    let c = downsample_13tap(in.uv);
    let brightness = max(c.r, max(c.g, c.b));
    let soft = clamp(brightness - THRESHOLD + KNEE, 0.0, 2.0 * KNEE);
    let contribution = max(brightness - THRESHOLD, soft * soft / (4.0 * KNEE + 1e-4)) / max(brightness, 1e-4);
    return vec4f(c * contribution, 1.0);
}

@fragment
fn fs_down(in: VsOut) -> @location(0) vec4f {
    return vec4f(downsample_13tap(in.uv), 1.0);
}

// Upsample: 9-tap tent, rendered with additive blending into the
// next-larger level.
@fragment
fn fs_up(in: VsOut) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(src_tex));
    var c = textureSampleLevel(src_tex, src_sampler, in.uv, 0.0).rgb * 4.0;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(-1.0, 0.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(1.0, 0.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(0.0, -1.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(0.0, 1.0), 0.0).rgb * 2.0;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(-1.0, -1.0), 0.0).rgb;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(1.0, -1.0), 0.0).rgb;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(-1.0, 1.0), 0.0).rgb;
    c += textureSampleLevel(src_tex, src_sampler, in.uv + texel * vec2f(1.0, 1.0), 0.0).rgb;
    return vec4f(c / 16.0, 1.0);
}
