const std = @import("std");
const math = @import("../math.zig");
const assets = @import("../asset.zig");
const texture = @import("texture.zig");

const Vec3 = math.Vec3;
const Vec4 = math.Vec4;

// A material's reference to a texture: either a server asset
// (external file) or CPU data owned by the material itself (e.g.
// images embedded in a GLB).
pub const TextureRef = union(enum) {
    handle: assets.Handle(texture.TextureAsset),
    owned: *texture.TextureAsset,
};

// Metallic-roughness material: factors plus optional texture
// references. CPU-side; the render cache resolves it to a group-1
// bind group lazily (caches.zig). Color space is per slot: albedo
// and emissive sample through sRGB views, the data maps (normal /
// MR / AO) through linear views.
pub const MaterialAsset = struct {
    base_color: Vec4 = .init(1, 1, 1, 1),
    metallic: f32 = 0.0,
    roughness: f32 = 1.0,
    emissive: Vec3 = .init(0, 0, 0),
    normal_scale: f32 = 1.0,
    occlusion_strength: f32 = 1.0,

    albedo_tex: ?TextureRef = null,
    normal_tex: ?TextureRef = null,
    // glTF metallic-roughness map (B = metallic, G = roughness).
    mr_tex: ?TextureRef = null,
    ao_tex: ?TextureRef = null,
    emissive_tex: ?TextureRef = null,

    // Required when any TextureRef is `owned` (frees the payloads).
    allocator: ?std.mem.Allocator = null,

    pub fn deinit(self: *MaterialAsset) void {
        releaseRef(self.allocator, self.albedo_tex);
        releaseRef(self.allocator, self.normal_tex);
        releaseRef(self.allocator, self.mr_tex);
        releaseRef(self.allocator, self.ao_tex);
        releaseRef(self.allocator, self.emissive_tex);
    }

    fn releaseRef(allocator: ?std.mem.Allocator, ref: ?TextureRef) void {
        const r = ref orelse return;
        switch (r) {
            .handle => |h| h.deinit(),
            .owned => |t| {
                t.deinit();
                allocator.?.destroy(t);
            },
        }
    }
};

// GPU mirror of `Material` in shaders/common.wgsl.
pub const MaterialUbo = extern struct {
    base_color: Vec4,
    emissive: Vec3,
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    occlusion_strength: f32,
    flags: u32,
};

pub const MAT_FLAG_HAS_NORMAL_TEX: u32 = 1;

comptime {
    std.debug.assert(@sizeOf(MaterialUbo) == 48);
    std.debug.assert(@offsetOf(MaterialUbo, "flags") == 44);
}
