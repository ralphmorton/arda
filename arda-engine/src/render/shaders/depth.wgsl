// Depth-only vertex shaders: `vs_cam` for the camera depth
// pre-pass (R3), `vs_pass` for shadow cascades (R2), which take
// their view-projection from the per-pass UBO in group 3.

#include "types.wgsl"
#include "frame_bindings.wgsl"

struct PassData {
    view_proj: mat4x4f,
}

@group(3) @binding(0) var<uniform> pass_data: PassData;

@vertex
fn vs_cam(
    @builtin(instance_index) ii: u32,
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
) -> @builtin(position) vec4f {
    return cam.view_proj * instances[ii].model * vec4f(pos, 1.0);
}

@vertex
fn vs_pass(
    @builtin(instance_index) ii: u32,
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
) -> @builtin(position) vec4f {
    return pass_data.view_proj * instances[ii].model * vec4f(pos, 1.0);
}
