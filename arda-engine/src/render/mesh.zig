const std = @import("std");
const math = @import("../math.zig");
const assets = @import("../asset.zig");
const material = @import("material.zig");

const Vec2 = math.Vec2;
const Vec3 = math.Vec3;
const Vec4 = math.Vec4;

// Interleaved vertex, uploaded verbatim — layout is mirrored by
// the vertex buffer layout in the pipeline setup.
pub const Vertex = extern struct {
    pos: Vec3,
    normal: Vec3,
    // xyz tangent, w handedness sign (glTF convention).
    tangent: Vec4,
    uv: Vec2,
};

comptime {
    std.debug.assert(@sizeOf(Vertex) == 48);
    std.debug.assert(@offsetOf(Vertex, "normal") == 12);
    std.debug.assert(@offsetOf(Vertex, "tangent") == 24);
    std.debug.assert(@offsetOf(Vertex, "uv") == 40);
}

// One draw's worth of geometry: a vertex/index range plus the
// material it was authored with (null = engine default material).
pub const Primitive = struct {
    vertices: []Vertex,
    indices: []u32,
    material: ?assets.Handle(material.MaterialAsset) = null,
};

// CPU-side mesh data, produced by loaders on the compute pool.
// Strictly GPU-agnostic: upload happens lazily on the render
// thread (see caches.zig).
pub const MeshAsset = struct {
    allocator: std.mem.Allocator,
    primitives: []Primitive,

    pub fn deinit(self: *MeshAsset) void {
        for (self.primitives) |*p| {
            self.allocator.free(p.vertices);
            self.allocator.free(p.indices);
            if (p.material) |m| m.deinit();
        }
        self.allocator.free(self.primitives);
    }
};

// ── Procedural meshes ───────────────────────────────────────────────────────
//
// Exposed through the asset server as `proc://<shape>.mesh` so
// procedural and file-loaded meshes flow through the same handle
// machinery. The source echoes the path back as bytes; the loader
// parses the shape name.

pub const ProcSource = struct {
    const source_mod = @import("../asset/source.zig");

    pub fn open(
        _: *ProcSource,
        _: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) source_mod.OpenResult {
        const Echo = struct {
            allocator: std.mem.Allocator,
            reader: std.Io.Reader,
            bytes: []u8,

            fn close(ptr: *anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(ptr));
                self.allocator.free(self.bytes);
                self.allocator.destroy(self);
            }
        };

        const bytes = allocator.dupe(u8, path) catch @panic("OOM");
        const echo = allocator.create(Echo) catch @panic("OOM");
        echo.* = .{
            .allocator = allocator,
            .reader = std.Io.Reader.fixed(bytes),
            .bytes = bytes,
        };

        return .{ .success = .{
            .reader = &echo.reader,
            .size_hint = bytes.len,
            .ctx = echo,
            .close = Echo.close,
        } };
    }
};

pub const ProcMeshLoader = struct {
    pub fn load(
        _: *ProcMeshLoader,
        ctx: *assets.LoadContext,
        bytes: []const u8,
    ) assets.LoadResult(MeshAsset) {
        // bytes is the URL path, e.g. "cube.mesh".
        const dot = std.mem.lastIndexOfScalar(u8, bytes, '.') orelse bytes.len;
        const shape = bytes[0..dot];

        const prim: Primitive = blk: {
            if (std.mem.eql(u8, shape, "cube")) break :blk cube(ctx.allocator, 1.0);
            if (std.mem.eql(u8, shape, "sphere")) break :blk sphere(ctx.allocator, 0.5, 32, 48);
            if (std.mem.eql(u8, shape, "plane")) break :blk plane(ctx.allocator, 1.0);
            std.log.err("proc mesh: unknown shape '{s}'", .{shape});
            return .load_failed;
        };

        const prims = ctx.allocator.alloc(Primitive, 1) catch @panic("OOM");
        prims[0] = prim;

        const out = ctx.allocator.create(MeshAsset) catch @panic("OOM");
        out.* = .{ .allocator = ctx.allocator, .primitives = prims };
        return .{ .success = out };
    }
};

// Axis-aligned cube centred at origin, `size` on a side.
pub fn cube(allocator: std.mem.Allocator, size: f32) Primitive {
    const h = size * 0.5;

    // pos, normal, tangent per face; 4 verts + 6 indices per face.
    const faces = [6]struct { n: Vec3, t: Vec3, u: Vec3, v: Vec3 }{
        .{ .n = .init(0, 0, 1), .t = .init(1, 0, 0), .u = .init(1, 0, 0), .v = .init(0, 1, 0) },
        .{ .n = .init(0, 0, -1), .t = .init(-1, 0, 0), .u = .init(-1, 0, 0), .v = .init(0, 1, 0) },
        .{ .n = .init(1, 0, 0), .t = .init(0, 0, -1), .u = .init(0, 0, -1), .v = .init(0, 1, 0) },
        .{ .n = .init(-1, 0, 0), .t = .init(0, 0, 1), .u = .init(0, 0, 1), .v = .init(0, 1, 0) },
        .{ .n = .init(0, 1, 0), .t = .init(1, 0, 0), .u = .init(1, 0, 0), .v = .init(0, 0, -1) },
        .{ .n = .init(0, -1, 0), .t = .init(1, 0, 0), .u = .init(1, 0, 0), .v = .init(0, 0, 1) },
    };

    const vertices = allocator.alloc(Vertex, 24) catch @panic("OOM");
    const indices = allocator.alloc(u32, 36) catch @panic("OOM");

    for (faces, 0..) |f, fi| {
        const base: u32 = @intCast(fi * 4);
        const corners = [4][2]f32{ .{ -1, -1 }, .{ 1, -1 }, .{ 1, 1 }, .{ -1, 1 } };
        for (corners, 0..) |cnr, ci| {
            const p = f.n.scale(h).add(f.u.scale(cnr[0] * h)).add(f.v.scale(cnr[1] * h));
            vertices[base + ci] = .{
                .pos = p,
                .normal = f.n,
                .tangent = .init(f.t.x, f.t.y, f.t.z, 1.0),
                .uv = .init((cnr[0] + 1) * 0.5, 1.0 - (cnr[1] + 1) * 0.5),
            };
        }
        const idx = [6]u32{ 0, 1, 2, 0, 2, 3 };
        for (idx, 0..) |k, i| indices[fi * 6 + i] = base + k;
    }

    return .{ .vertices = vertices, .indices = indices };
}

// UV sphere centred at origin.
pub fn sphere(allocator: std.mem.Allocator, radius: f32, rings: u32, segments: u32) Primitive {
    const vert_count = (rings + 1) * (segments + 1);
    const idx_count = rings * segments * 6;

    const vertices = allocator.alloc(Vertex, vert_count) catch @panic("OOM");
    const indices = allocator.alloc(u32, idx_count) catch @panic("OOM");

    var vi: usize = 0;
    for (0..rings + 1) |r| {
        const v = @as(f32, @floatFromInt(r)) / @as(f32, @floatFromInt(rings));
        const phi = v * std.math.pi;
        for (0..segments + 1) |s| {
            const u = @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(segments));
            const theta = u * 2.0 * std.math.pi;

            const n = Vec3.init(
                @sin(phi) * @cos(theta),
                @cos(phi),
                @sin(phi) * @sin(theta),
            );
            const tan = Vec3.init(-@sin(theta), 0, @cos(theta));

            vertices[vi] = .{
                .pos = n.scale(radius),
                .normal = n,
                .tangent = .init(tan.x, tan.y, tan.z, 1.0),
                .uv = .init(u, v),
            };
            vi += 1;
        }
    }

    var ii: usize = 0;
    for (0..rings) |r| {
        for (0..segments) |s| {
            const a: u32 = @intCast(r * (segments + 1) + s);
            const b: u32 = a + segments + 1;
            // CCW from outside (outward geometric normals).
            indices[ii + 0] = a;
            indices[ii + 1] = a + 1;
            indices[ii + 2] = b;
            indices[ii + 3] = a + 1;
            indices[ii + 4] = b + 1;
            indices[ii + 5] = b;
            ii += 6;
        }
    }

    return .{ .vertices = vertices, .indices = indices };
}

// XZ plane centred at origin, normal +Y, `size` on a side.
pub fn plane(allocator: std.mem.Allocator, size: f32) Primitive {
    const h = size * 0.5;
    const vertices = allocator.alloc(Vertex, 4) catch @panic("OOM");
    const indices = allocator.alloc(u32, 6) catch @panic("OOM");

    const corners = [4][2]f32{ .{ -1, -1 }, .{ 1, -1 }, .{ 1, 1 }, .{ -1, 1 } };
    for (corners, 0..) |cnr, i| {
        vertices[i] = .{
            .pos = .init(cnr[0] * h, 0, cnr[1] * h),
            .normal = .init(0, 1, 0),
            .tangent = .init(1, 0, 0, 1),
            .uv = .init((cnr[0] + 1) * 0.5, (cnr[1] + 1) * 0.5),
        };
    }
    // +Y normal: wind CCW when viewed from above.
    indices[0] = 0;
    indices[1] = 2;
    indices[2] = 1;
    indices[3] = 0;
    indices[4] = 3;
    indices[5] = 2;

    return .{ .vertices = vertices, .indices = indices };
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

fn freePrim(p: Primitive) void {
    testing.allocator.free(p.vertices);
    testing.allocator.free(p.indices);
}

test "cube: 24 verts, 36 indices, unit normals" {
    const p = cube(testing.allocator, 2.0);
    defer freePrim(p);

    try testing.expectEqual(@as(usize, 24), p.vertices.len);
    try testing.expectEqual(@as(usize, 36), p.indices.len);
    for (p.vertices) |v| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), v.normal.len(), 1e-5);
        // All corners lie on the half-size box surface.
        try testing.expectApproxEqAbs(@as(f32, 1.0), @max(@abs(v.pos.x), @max(@abs(v.pos.y), @abs(v.pos.z))), 1e-5);
    }
}

test "sphere: vertex positions lie on the radius, normals point outward" {
    const p = sphere(testing.allocator, 2.0, 8, 12);
    defer freePrim(p);

    try testing.expectEqual(@as(usize, 9 * 13), p.vertices.len);
    try testing.expectEqual(@as(usize, 8 * 12 * 6), p.indices.len);
    for (p.vertices) |v| {
        try testing.expectApproxEqAbs(@as(f32, 2.0), v.pos.len(), 1e-4);
        try testing.expectApproxEqAbs(@as(f32, 1.0), v.normal.dot(v.pos.normalize()), 1e-4);
    }
    for (p.indices) |i| try testing.expect(i < p.vertices.len);

    // Winding: every non-degenerate triangle's geometric normal
    // must point outward, or backface culling eats the mesh.
    var ti: usize = 0;
    while (ti < p.indices.len) : (ti += 3) {
        const a = p.vertices[p.indices[ti]].pos;
        const b = p.vertices[p.indices[ti + 1]].pos;
        const cc = p.vertices[p.indices[ti + 2]].pos;
        const n = b.sub(a).cross(cc.sub(a));
        if (n.len() < 1e-6) continue; // pole-degenerate
        const centroid = a.add(b).add(cc).scale(1.0 / 3.0);
        try testing.expect(n.dot(centroid) > 0);
    }
}

test "cube: triangles wind CCW viewed from outside" {
    const p = cube(testing.allocator, 2.0);
    defer freePrim(p);

    var ti: usize = 0;
    while (ti < p.indices.len) : (ti += 3) {
        const a = p.vertices[p.indices[ti]].pos;
        const b = p.vertices[p.indices[ti + 1]].pos;
        const cc = p.vertices[p.indices[ti + 2]].pos;
        const n = b.sub(a).cross(cc.sub(a));
        const centroid = a.add(b).add(cc).scale(1.0 / 3.0);
        try testing.expect(n.dot(centroid) > 0);
    }
}

test "plane: face normal up, CCW winding from above" {
    const p = plane(testing.allocator, 4.0);
    defer freePrim(p);

    const a = p.vertices[p.indices[0]].pos;
    const b = p.vertices[p.indices[1]].pos;
    const c = p.vertices[p.indices[2]].pos;
    const n = b.sub(a).cross(c.sub(a)).normalize();
    try testing.expectApproxEqAbs(@as(f32, 1.0), n.y, 1e-5);
}
