const std = @import("std");
const c = @import("c");
const assets = @import("../../asset.zig");
const math = @import("../../math.zig");
const image = @import("image.zig");
const material_mod = @import("../material.zig");
const mesh_mod = @import("../mesh.zig");
const texture_mod = @import("../texture.zig");

const MaterialAsset = material_mod.MaterialAsset;
const MeshAsset = mesh_mod.MeshAsset;
const Primitive = mesh_mod.Primitive;
const TextureAsset = texture_mod.TextureAsset;
const TextureRef = material_mod.TextureRef;
const Vertex = mesh_mod.Vertex;
const Mat4 = math.Mat4;
const Vec2 = math.Vec2;
const Vec3 = math.Vec3;
const Vec4 = math.Vec4;

// glTF / GLB mesh loader (cgltf). CPU-only: produces a MeshAsset
// whose primitives carry MaterialAssets (inserted into the server
// so shared materials dedupe). Node transforms are baked into the
// vertices — the MeshAsset is the whole file in model space.
//
// Buffers: GLB bin chunks and data: URIs are supported. External
// .bin files are not (the loader has no file access by design) —
// ship GLB.
// Images: GLB-embedded images decode inline (owned by the
// material); external image URIs load through the asset server
// relative to the model's URL.
pub const GltfLoader = struct {
    pub fn load(
        _: *GltfLoader,
        ctx: *assets.LoadContext,
        bytes: []const u8,
    ) assets.LoadResult(MeshAsset) {
        var options = std.mem.zeroes(c.cgltf_options);
        var data: ?*c.cgltf_data = null;

        if (c.cgltf_parse(&options, bytes.ptr, bytes.len, &data) != c.cgltf_result_success) {
            std.log.warn("gltf: parse failed for '{s}'", .{ctx.url});
            return .load_failed;
        }
        defer c.cgltf_free(data);

        // Null path: external .bin buffers fail cleanly; GLB bin
        // chunks and data: URIs load fine.
        if (c.cgltf_load_buffers(&options, data, null) != c.cgltf_result_success) {
            std.log.warn("gltf: buffer load failed for '{s}' (external .bin? ship GLB)", .{ctx.url});
            return .load_failed;
        }

        var loader = FileLoad{
            .ctx = ctx,
            .data = data.?,
            .materials = std.AutoHashMap(usize, assets.Handle(MaterialAsset)).init(ctx.allocator),
        };
        defer loader.deinit();

        return loader.run();
    }
};

const FileLoad = struct {
    ctx: *assets.LoadContext,
    data: *c.cgltf_data,
    // cgltf material ptr -> inserted handle (dedupes shared mats).
    materials: std.AutoHashMap(usize, assets.Handle(MaterialAsset)),
    primitives: std.ArrayList(Primitive) = .empty,

    fn deinit(self: *FileLoad) void {
        // The per-file dedupe map owns one ref per material; the
        // primitives hold their own retained refs.
        var it = self.materials.iterator();
        while (it.next()) |e| e.value_ptr.deinit();
        self.materials.deinit();
        self.primitives.deinit(self.ctx.allocator);
    }

    fn fail(self: *FileLoad) assets.LoadResult(MeshAsset) {
        for (self.primitives.items) |*p| {
            self.ctx.allocator.free(p.vertices);
            self.ctx.allocator.free(p.indices);
            if (p.material) |h| h.deinit();
        }
        self.primitives.clearRetainingCapacity();
        return .load_failed;
    }

    fn run(self: *FileLoad) assets.LoadResult(MeshAsset) {
        const allocator = self.ctx.allocator;

        // Walk every node with a mesh, baking the node's world
        // transform into the primitive's vertices.
        for (0..self.data.nodes_count) |ni| {
            const node = &self.data.nodes[ni];
            const mesh = node.mesh orelse continue;

            var world: [16]f32 = undefined;
            c.cgltf_node_transform_world(node, &world);
            const model: Mat4 = @bitCast(world); // both column-major
            const normal_mat = model.normalMatrix();

            const prims: [*]c.cgltf_primitive = @ptrCast(mesh.*.primitives orelse continue);
            for (0..mesh.*.primitives_count) |pi| {
                const prim = &prims[pi];
                if (prim.@"type" != c.cgltf_primitive_type_triangles) continue;

                const built = self.buildPrimitive(prim, &model, &normal_mat) orelse return self.fail();
                self.primitives.append(allocator, built) catch @panic("OOM");
            }
        }

        if (self.primitives.items.len == 0) {
            std.log.warn("gltf: no triangle primitives in '{s}'", .{self.ctx.url});
            return self.fail();
        }

        const out = allocator.create(MeshAsset) catch @panic("OOM");
        out.* = .{
            .allocator = allocator,
            .primitives = self.primitives.toOwnedSlice(allocator) catch @panic("OOM"),
        };
        return .{ .success = out };
    }

    fn findAttr(prim: *const c.cgltf_primitive, attr_type: c.cgltf_attribute_type) ?*c.cgltf_accessor {
        for (0..prim.attributes_count) |i| {
            if (prim.attributes[i].@"type" == attr_type) return prim.attributes[i].data;
        }
        return null;
    }

    fn buildPrimitive(
        self: *FileLoad,
        prim: *const c.cgltf_primitive,
        model: *const Mat4,
        normal_mat: *const Mat4,
    ) ?Primitive {
        const allocator = self.ctx.allocator;

        const pos_acc = findAttr(prim, c.cgltf_attribute_type_position) orelse {
            std.log.warn("gltf: primitive without POSITION in '{s}'", .{self.ctx.url});
            return null;
        };
        const count: usize = pos_acc.count;

        const vertices = allocator.alloc(Vertex, count) catch @panic("OOM");
        errdefer allocator.free(vertices);

        // Positions (required).
        {
            const floats = allocator.alloc(f32, count * 3) catch @panic("OOM");
            defer allocator.free(floats);
            if (c.cgltf_accessor_unpack_floats(pos_acc, floats.ptr, count * 3) == 0) return null;
            for (0..count) |i| {
                const p = Vec3.init(floats[i * 3], floats[i * 3 + 1], floats[i * 3 + 2]);
                vertices[i].pos = model.mulPoint(p);
            }
        }

        // Normals (computed flat if absent — rare in practice).
        if (findAttr(prim, c.cgltf_attribute_type_normal)) |acc| {
            const floats = allocator.alloc(f32, count * 3) catch @panic("OOM");
            defer allocator.free(floats);
            if (c.cgltf_accessor_unpack_floats(acc, floats.ptr, count * 3) == 0) return null;
            for (0..count) |i| {
                const n = Vec3.init(floats[i * 3], floats[i * 3 + 1], floats[i * 3 + 2]);
                vertices[i].normal = normal_mat.mulDir(n).normalize();
            }
        } else {
            for (0..count) |i| vertices[i].normal = .init(0, 1, 0);
        }

        // UVs.
        if (findAttr(prim, c.cgltf_attribute_type_texcoord)) |acc| {
            const floats = allocator.alloc(f32, count * 2) catch @panic("OOM");
            defer allocator.free(floats);
            if (c.cgltf_accessor_unpack_floats(acc, floats.ptr, count * 2) == 0) return null;
            for (0..count) |i| vertices[i].uv = .init(floats[i * 2], floats[i * 2 + 1]);
        } else {
            for (0..count) |i| vertices[i].uv = .init(0, 0);
        }

        // Indices (sequential when absent).
        const indices = blk: {
            if (prim.indices) |acc| {
                const idx = allocator.alloc(u32, acc.*.count) catch @panic("OOM");
                for (0..acc.*.count) |i| idx[i] = @intCast(c.cgltf_accessor_read_index(acc, i));
                break :blk idx;
            }
            const idx = allocator.alloc(u32, count) catch @panic("OOM");
            for (0..count) |i| idx[i] = @intCast(i);
            break :blk idx;
        };
        errdefer allocator.free(indices);

        // Tangents: authored if present, otherwise generated from
        // UV-space edge derivatives (averaged per vertex).
        if (findAttr(prim, c.cgltf_attribute_type_tangent)) |acc| {
            const floats = allocator.alloc(f32, count * 4) catch @panic("OOM");
            defer allocator.free(floats);
            if (c.cgltf_accessor_unpack_floats(acc, floats.ptr, count * 4) == 0) return null;
            for (0..count) |i| {
                const t = Vec3.init(floats[i * 4], floats[i * 4 + 1], floats[i * 4 + 2]);
                const tw = model.mulDir(t).normalize();
                // Respect the glTF handedness sign (w).
                vertices[i].tangent = .init(tw.x, tw.y, tw.z, floats[i * 4 + 3]);
            }
        } else {
            generateTangents(vertices, indices);
        }

        // Material.
        const material: ?assets.Handle(MaterialAsset) = if (prim.material) |m|
            self.ensureMaterial(m) orelse return null
        else
            null;

        return .{ .vertices = vertices, .indices = indices, .material = material };
    }

    fn ensureMaterial(self: *FileLoad, m: *c.cgltf_material) ?assets.Handle(MaterialAsset) {
        const key = @intFromPtr(m);
        if (self.materials.get(key)) |h| return h.retain();

        const allocator = self.ctx.allocator;
        var out: MaterialAsset = .{ .allocator = allocator };

        if (m.has_pbr_metallic_roughness != 0) {
            const pbr = &m.pbr_metallic_roughness;
            out.base_color = .init(
                pbr.base_color_factor[0],
                pbr.base_color_factor[1],
                pbr.base_color_factor[2],
                pbr.base_color_factor[3],
            );
            out.metallic = pbr.metallic_factor;
            out.roughness = pbr.roughness_factor;
            out.albedo_tex = self.textureRef(pbr.base_color_texture.texture);
            out.mr_tex = self.textureRef(pbr.metallic_roughness_texture.texture);
        }

        out.emissive = .init(m.emissive_factor[0], m.emissive_factor[1], m.emissive_factor[2]);
        out.emissive_tex = self.textureRef(m.emissive_texture.texture);
        out.normal_tex = self.textureRef(m.normal_texture.texture);
        if (out.normal_tex != null) out.normal_scale = m.normal_texture.scale;
        out.ao_tex = self.textureRef(m.occlusion_texture.texture);
        if (out.ao_tex != null) out.occlusion_strength = m.occlusion_texture.scale;

        const payload = allocator.create(MaterialAsset) catch @panic("OOM");
        payload.* = out;

        const handle = self.ctx.server.insert(MaterialAsset, payload);
        self.materials.put(key, handle) catch @panic("OOM");
        return handle.retain();
    }

    fn textureRef(self: *FileLoad, tex: ?*c.cgltf_texture) ?TextureRef {
        const t = tex orelse return null;
        const img = t.image orelse return null;
        const allocator = self.ctx.allocator;

        // External URI: load through the server, relative to the
        // model URL.
        if (img.*.uri != null) {
            const uri = std.mem.span(img.*.uri);
            if (!std.mem.startsWith(u8, uri, "data:")) {
                const url = self.ctx.resolve(allocator, uri);
                defer allocator.free(url);
                return .{ .handle = self.ctx.server.load(TextureAsset, url) };
            }
        }

        // Embedded (GLB buffer view or data: URI already decoded by
        // cgltf into the buffer): decode the image bytes inline.
        if (img.*.buffer_view) |bv| {
            const ptr: [*]const u8 = @ptrCast(c.cgltf_buffer_view_data(bv) orelse return null);
            const bytes = ptr[0..bv.*.size];
            const decoded = image.decode(allocator, bytes) orelse return null;
            const owned = allocator.create(TextureAsset) catch @panic("OOM");
            owned.* = decoded;
            return .{ .owned = owned };
        }

        return null;
    }
};

// Per-vertex tangents from UV-space edge derivatives, averaged
// over incident triangles then orthogonalized in the shader.
fn generateTangents(vertices: []Vertex, indices: []const u32) void {
    for (vertices) |*v| v.tangent = .init(0, 0, 0, 1);

    var i: usize = 0;
    while (i + 2 < indices.len) : (i += 3) {
        const ia = indices[i];
        const ib = indices[i + 1];
        const ic = indices[i + 2];

        const p0 = vertices[ia].pos;
        const e1 = vertices[ib].pos.sub(p0);
        const e2 = vertices[ic].pos.sub(p0);

        const uv0 = vertices[ia].uv;
        const du1 = vertices[ib].uv.x - uv0.x;
        const dv1 = vertices[ib].uv.y - uv0.y;
        const du2 = vertices[ic].uv.x - uv0.x;
        const dv2 = vertices[ic].uv.y - uv0.y;

        const det = du1 * dv2 - du2 * dv1;
        if (@abs(det) < 1e-8) continue;
        const f = 1.0 / det;

        const t = Vec3.init(
            f * (dv2 * e1.x - dv1 * e2.x),
            f * (dv2 * e1.y - dv1 * e2.y),
            f * (dv2 * e1.z - dv1 * e2.z),
        );

        for ([3]u32{ ia, ib, ic }) |vi| {
            const cur = vertices[vi].tangent;
            vertices[vi].tangent = .init(cur.x + t.x, cur.y + t.y, cur.z + t.z, 1);
        }
    }

    for (vertices) |*v| {
        const t = Vec3.init(v.tangent.x, v.tangent.y, v.tangent.z);
        if (t.len() < 1e-6) {
            v.tangent = .init(1, 0, 0, 1);
        } else {
            const n = t.normalize();
            v.tangent = .init(n.x, n.y, n.z, 1);
        }
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;
const Server = @import("../../asset/server.zig").Server;

// Build a minimal valid GLB in memory: one node (translated by
// (1,2,3)) holding one triangle with POSITION + NORMAL + indices.
fn tinyGlb(allocator: std.mem.Allocator) []u8 {
    const json =
        \\{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        \\"nodes":[{"mesh":0,"translation":[1,2,3]}],
        \\"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],
        \\"accessors":[
        \\{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
        \\{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},
        \\{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
        \\"bufferViews":[
        \\{"buffer":0,"byteOffset":0,"byteLength":36},
        \\{"buffer":0,"byteOffset":36,"byteLength":36},
        \\{"buffer":0,"byteOffset":72,"byteLength":6}],
        \\"buffers":[{"byteLength":80}]}
    ;

    var bin: [80]u8 = @splat(0);
    const positions = [9]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
    const normals = [9]f32{ 0, 0, 1, 0, 0, 1, 0, 0, 1 };
    const indices = [3]u16{ 0, 1, 2 };
    @memcpy(bin[0..36], std.mem.sliceAsBytes(&positions));
    @memcpy(bin[36..72], std.mem.sliceAsBytes(&normals));
    @memcpy(bin[72..78], std.mem.sliceAsBytes(&indices));

    const json_padded_len = (json.len + 3) & ~@as(usize, 3);
    const total = 12 + 8 + json_padded_len + 8 + bin.len;

    var out = allocator.alloc(u8, total) catch @panic("OOM");
    std.mem.writeInt(u32, out[0..4], 0x46546C67, .little); // "glTF"
    std.mem.writeInt(u32, out[4..8], 2, .little);
    std.mem.writeInt(u32, out[8..12], @intCast(total), .little);

    std.mem.writeInt(u32, out[12..16], @intCast(json_padded_len), .little);
    std.mem.writeInt(u32, out[16..20], 0x4E4F534A, .little); // "JSON"
    @memcpy(out[20..][0..json.len], json);
    @memset(out[20 + json.len ..][0 .. json_padded_len - json.len], ' ');

    const bin_off = 20 + json_padded_len;
    std.mem.writeInt(u32, out[bin_off..][0..4], @intCast(bin.len), .little);
    std.mem.writeInt(u32, out[bin_off + 4 ..][0..4], 0x004E4942, .little); // "BIN\0"
    @memcpy(out[bin_off + 8 ..][0..bin.len], &bin);

    return out;
}

test "GltfLoader: minimal GLB loads with baked node transform" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    const glb = tinyGlb(testing.allocator);
    defer testing.allocator.free(glb);

    var loader: GltfLoader = .{};
    var ctx = assets.LoadContext{
        .allocator = testing.allocator,
        .server = &server,
        .url = "file://fixtures/tri.glb",
    };

    switch (loader.load(&ctx, glb)) {
        .success => |asset| {
            defer {
                asset.deinit();
                testing.allocator.destroy(asset);
            }

            try testing.expectEqual(@as(usize, 1), asset.primitives.len);
            const prim = asset.primitives[0];
            try testing.expectEqual(@as(usize, 3), prim.vertices.len);
            try testing.expectEqual(@as(usize, 3), prim.indices.len);
            try testing.expect(prim.material == null);

            // Node translation (1,2,3) is baked into positions.
            try testing.expectApproxEqAbs(@as(f32, 1), prim.vertices[0].pos.x, 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 2), prim.vertices[0].pos.y, 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 3), prim.vertices[0].pos.z, 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 2), prim.vertices[1].pos.x, 1e-6);

            // Normals pass through (translation does not bend them).
            try testing.expectApproxEqAbs(@as(f32, 1), prim.vertices[0].normal.z, 1e-6);

            // No TANGENT and degenerate UVs: the fallback tangent.
            try testing.expectApproxEqAbs(@as(f32, 1), prim.vertices[0].tangent.x, 1e-6);
        },
        .load_failed => return error.TestUnexpectedResult,
    }
}

test "GltfLoader: garbage bytes fail cleanly" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var loader: GltfLoader = .{};
    var ctx = assets.LoadContext{
        .allocator = testing.allocator,
        .server = &server,
        .url = "file://fixtures/bad.glb",
    };

    try testing.expect(loader.load(&ctx, "definitely not gltf") == .load_failed);
}
