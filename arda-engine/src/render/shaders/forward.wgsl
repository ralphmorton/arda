// Forward opaque shading: Cook-Torrance sun + IBL ambient +
// clustered local lights + cascaded sun shadows. Shadow and
// cluster paths are inert until their stages publish data
// (scene.sun_shadows / scene.light_count).

#include "types.wgsl"
#include "frame_bindings.wgsl"
#include "pbr.wgsl"

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) ws_pos: vec3f,
    @location(1) ws_normal: vec3f,
    @location(2) ws_tangent: vec4f,
    @location(3) uv: vec2f,
}

@vertex
fn vs(
    @builtin(instance_index) ii: u32,
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
) -> VsOut {
    let inst = instances[ii];
    let ws = inst.model * vec4f(pos, 1.0);

    var out: VsOut;
    out.clip = cam.view_proj * ws;
    out.ws_pos = ws.xyz;
    out.ws_normal = normalize((inst.normal_mat * vec4f(normal, 0.0)).xyz);
    out.ws_tangent = vec4f(normalize((inst.model * vec4f(tangent.xyz, 0.0)).xyz), tangent.w);
    out.uv = uv;
    return out;
}

// ── Shadows (R2) ────────────────────────────────────────────────────────────

fn cascade_for_depth(view_depth: f32) -> i32 {
    let count = i32(cascades.params.x);
    for (var i = 0; i < count; i++) {
        if (view_depth < cascades.splits[i]) {
            return i;
        }
    }
    return count - 1;
}

fn sun_shadow_factor(ws_pos: vec3f, n: vec3f, view_depth: f32) -> f32 {
    if (scene.sun_shadows == 0u) {
        return 1.0;
    }

    let ci = cascade_for_depth(view_depth);

    // Normal-offset bias: push the sample point off the surface
    // proportionally to the slope and cascade texel size.
    let l = -normalize(scene.sun_dir);
    let n_dot_l = max(dot(n, l), 0.0);
    let texel_ws = cascades.params.y * (cascades.splits[ci] * 0.05 + 1.0);
    let offset_pos = ws_pos + n * texel_ws * (1.0 - n_dot_l) * 2.0;

    let lp = cascades.light_view_proj[ci] * vec4f(offset_pos, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = ndc.xy * vec2f(0.5, -0.5) + vec2f(0.5, 0.5);

    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
        return 1.0;
    }

    // Reverse-Z: the fragment is lit when its depth (toward the
    // light) is >= the stored occluder depth. Slope-scaled bias.
    let bias = 0.002 + 0.004 * (1.0 - n_dot_l);
    let ref_depth = ndc.z + bias;

    // 3x3 PCF.
    let atlas_texel = cascades.params.y;
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let o = vec2f(f32(dx), f32(dy)) * atlas_texel * cascades.params.z;
            sum += textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv + o, ci, ref_depth);
        }
    }
    return sum / 9.0;
}

// ── Clustered lights (R3) ───────────────────────────────────────────────────

fn cluster_index(frag_xy: vec2f, view_depth: f32) -> u32 {
    let dims = scene.cluster_dims.xyz;
    let tile = vec2u(frag_xy / cam.viewport.xy * vec2f(f32(dims.x), f32(dims.y)));
    let tx = min(tile.x, dims.x - 1u);
    let ty = min(tile.y, dims.y - 1u);
    let slice_f = log2(max(view_depth, 1e-4)) * scene.cluster_z.z + scene.cluster_z.w;
    let tz = u32(clamp(slice_f, 0.0, f32(dims.z) - 1.0));
    return tx + ty * dims.x + tz * dims.x * dims.y;
}

fn local_light_contribution(
    frag_xy: vec2f,
    view_depth: f32,
    ws_pos: vec3f,
    n: vec3f,
    v: vec3f,
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
) -> vec3f {
    if (scene.light_count == 0u) {
        return vec3f(0.0);
    }

    let ci = cluster_index(frag_xy, view_depth);
    let range = cluster_ranges[ci];

    var acc = vec3f(0.0);
    for (var i = 0u; i < range.y; i++) {
        let light = lights[cluster_indices[range.x + i]];

        let to_light = light.pos - ws_pos;
        let dist = length(to_light);
        if (dist > light.radius) {
            continue;
        }
        let l = to_light / max(dist, 1e-4);

        // Smooth inverse-square falloff, zero at the radius.
        let dr = dist / light.radius;
        let window = clamp(1.0 - dr * dr * dr * dr, 0.0, 1.0);
        var atten = (window * window) / (dist * dist + 1.0);

        if (light.kind == 1u) {
            let cos_angle = dot(normalize(light.dir), -l);
            atten *= clamp((cos_angle - light.cos_outer) / max(light.cos_inner - light.cos_outer, 1e-4), 0.0, 1.0);
        }

        let radiance = light.color * light.intensity * atten;
        acc += brdf_direct(n, v, l, albedo, metallic, roughness, radiance);
    }
    return acc;
}

// ── Fragment ────────────────────────────────────────────────────────────────

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    let base = textureSample(albedo_tex, mat_sampler, in.uv) * material.base_color;
    let albedo = base.rgb;

    let mr = textureSample(mr_tex, mat_sampler, in.uv);
    let metallic = mr.b * material.metallic;
    let roughness = clamp(mr.g * material.roughness, 0.04, 1.0);

    let tex_ao = textureSample(ao_tex, mat_sampler, in.uv).r;
    let ao_strength = mix(1.0, tex_ao, material.occlusion_strength);
    let screen_uv = in.clip.xy * cam.viewport.zw;
    let ssao = textureSampleLevel(ssao_tex, env_sampler, screen_uv, 0.0).r;
    let ao = ao_strength * ssao;

    // Normal, with optional tangent-space normal map. The texture
    // is sampled unconditionally (implicit-derivative sampling is
    // invalid in non-uniform control flow); the flag only gates
    // whether the result is applied.
    let nm_sample = textureSample(normal_tex, mat_sampler, in.uv).xyz * 2.0 - 1.0;
    var n = normalize(in.ws_normal);
    if ((material.flags & 1u) != 0u) {
        let t = normalize(in.ws_tangent.xyz - n * dot(in.ws_tangent.xyz, n));
        let b = cross(n, t) * in.ws_tangent.w;
        let nm = vec3f(nm_sample.xy * material.normal_scale, nm_sample.z);
        n = normalize(mat3x3f(t, b, n) * nm);
    }

    let v = normalize(cam.cam_pos - in.ws_pos);
    let view_depth = -(cam.view * vec4f(in.ws_pos, 1.0)).z;

    // Sun.
    let l = -normalize(scene.sun_dir);
    let shadow = sun_shadow_factor(in.ws_pos, n, view_depth);
    let sun_radiance = scene.sun_color * scene.sun_intensity * shadow;
    var color = brdf_direct(n, v, l, albedo, metallic, roughness, sun_radiance);

    // Local lights (clustered).
    color += local_light_contribution(in.clip.xy, view_depth, in.ws_pos, n, v, albedo, metallic, roughness);

    // Ambient: constant term + IBL (placeholder-black until baked).
    let n_dot_v = max(dot(n, v), 1e-4);
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let f = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let k_d = (vec3f(1.0) - f) * (1.0 - metallic);

    let irradiance = textureSample(irradiance_map, env_sampler, n).rgb;
    let diffuse_ibl = irradiance * albedo * k_d;

    let r = reflect(-v, n);
    let mips = f32(textureNumLevels(prefiltered_map) - 1u);
    let prefiltered = textureSampleLevel(prefiltered_map, env_sampler, r, roughness * mips).rgb;
    let brdf = textureSampleLevel(brdf_lut, env_sampler, vec2f(n_dot_v, roughness), 0.0).rg;
    let specular_ibl = prefiltered * (f * brdf.x + brdf.y);

    color += (scene.ambient * albedo + (diffuse_ibl + specular_ibl) * scene.ibl_intensity) * ao;

    // Emissive.
    color += textureSample(emissive_tex, mat_sampler, in.uv).rgb * material.emissive;

    return vec4f(color, 1.0);
}
