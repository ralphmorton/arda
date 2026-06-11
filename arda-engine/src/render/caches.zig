const std = @import("std");
const c = @import("c");
const assets = @import("../asset.zig");
const gpu_mod = @import("gpu.zig");
const mesh_mod = @import("mesh.zig");
const material_mod = @import("material.zig");
const texture_mod = @import("texture.zig");

const Gpu = gpu_mod.Gpu;
const MeshAsset = mesh_mod.MeshAsset;
const MaterialAsset = material_mod.MaterialAsset;
const MaterialUbo = material_mod.MaterialUbo;
const TextureAsset = texture_mod.TextureAsset;

fn wgpuStr(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

pub const GpuPrimitive = struct {
    vbuf: c.WGPUBuffer,
    ibuf: c.WGPUBuffer,
    index_count: u32,
    // Retained so the material asset outlives the cached mesh.
    material: ?assets.Handle(MaterialAsset),
};

pub const GpuMesh = struct {
    prims: []GpuPrimitive,
};

pub const GpuTexture = struct {
    tex: c.WGPUTexture,
    // Linear-interpretation view (also the only view for float
    // formats).
    view: c.WGPUTextureView,
    // sRGB-decoding view for 8-bit data; equals `view` for float
    // formats (kept non-null so call sites don't branch).
    view_srgb: c.WGPUTextureView,
};

pub const GpuMaterial = struct {
    ubo: c.WGPUBuffer,
    bind_group: c.WGPUBindGroup,
};

// What ensureMaterial needs from the renderer to build a group-1
// bind group; passed in to keep caches.zig free of renderer deps.
pub const MaterialEnv = struct {
    bgl_material: c.WGPUBindGroupLayout,
    default_white: c.WGPUTextureView,
    default_normal: c.WGPUTextureView,
    default_black: c.WGPUTextureView,
    sampler: c.WGPUSampler,
};

// Asset-id keyed GPU caches: the boundary where CPU asset data
// becomes WGPUBuffer/WGPUTexture, always on the render thread.
pub const GpuCaches = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    meshes: std.AutoHashMap(u64, GpuMesh),
    textures: std.AutoHashMap(u64, GpuTexture),
    // Material-owned (GLB-embedded) textures, keyed by payload ptr;
    // the material handle retained by the mesh cache keeps the
    // payload alive.
    owned_textures: std.AutoHashMap(usize, GpuTexture),
    materials: std.AutoHashMap(u64, GpuMaterial),
    // Asset ids whose load failed; logged once, then skipped.
    failed: std.AutoHashMap(u64, void),

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .allocator = allocator,
            .meshes = std.AutoHashMap(u64, GpuMesh).init(allocator),
            .textures = std.AutoHashMap(u64, GpuTexture).init(allocator),
            .owned_textures = std.AutoHashMap(usize, GpuTexture).init(allocator),
            .materials = std.AutoHashMap(u64, GpuMaterial).init(allocator),
            .failed = std.AutoHashMap(u64, void).init(allocator),
        };
    }

    pub fn deinit(self: *Self) void {
        var mi = self.meshes.iterator();
        while (mi.next()) |e| {
            for (e.value_ptr.prims) |p| {
                c.wgpuBufferRelease(p.vbuf);
                c.wgpuBufferRelease(p.ibuf);
                if (p.material) |h| h.deinit();
            }
            self.allocator.free(e.value_ptr.prims);
        }
        self.meshes.deinit();

        var ti = self.textures.iterator();
        while (ti.next()) |e| releaseGpuTexture(e.value_ptr);
        self.textures.deinit();

        var oi = self.owned_textures.iterator();
        while (oi.next()) |e| releaseGpuTexture(e.value_ptr);
        self.owned_textures.deinit();

        var mati = self.materials.iterator();
        while (mati.next()) |e| {
            c.wgpuBufferRelease(e.value_ptr.ubo);
            c.wgpuBindGroupRelease(e.value_ptr.bind_group);
        }
        self.materials.deinit();

        self.failed.deinit();
    }

    // Resolve a mesh handle to uploaded GPU buffers. Returns null
    // while the asset is pending (caller draws nothing this frame)
    // or after a failure (logged once).
    pub fn ensureMesh(
        self: *Self,
        gpu: *Gpu,
        handle: *const assets.Handle(MeshAsset),
    ) ?*GpuMesh {
        const id = handle.raw.value().id;

        if (self.meshes.getPtr(id)) |m| return m;
        if (self.failed.contains(id)) return null;

        switch (handle.get()) {
            .pending => return null,
            .ready => |m| {
                const gm = self.uploadMesh(gpu, m);
                self.meshes.put(id, gm) catch @panic("OOM");
                return self.meshes.getPtr(id).?;
            },
            .not_found, .read_failed, .load_failed => {
                std.log.err("mesh asset {d} failed to load", .{id});
                self.failed.put(id, {}) catch @panic("OOM");
                return null;
            },
        }
    }

    // Public for the headless test harness; production code goes
    // through ensureMesh.
    pub fn uploadMesh(self: *Self, gpu: *Gpu, m: *const MeshAsset) GpuMesh {
        const prims = self.allocator.alloc(GpuPrimitive, m.primitives.len) catch @panic("OOM");

        for (m.primitives, 0..) |*p, i| {
            const vbytes = std.mem.sliceAsBytes(p.vertices);
            const ibytes = std.mem.sliceAsBytes(p.indices);

            const vbuf = createBuffer(gpu, "mesh vertices", vbytes.len, c.WGPUBufferUsage_Vertex | c.WGPUBufferUsage_CopyDst);
            c.wgpuQueueWriteBuffer(gpu.queue, vbuf, 0, vbytes.ptr, vbytes.len);

            const ibuf = createBuffer(gpu, "mesh indices", ibytes.len, c.WGPUBufferUsage_Index | c.WGPUBufferUsage_CopyDst);
            c.wgpuQueueWriteBuffer(gpu.queue, ibuf, 0, ibytes.ptr, ibytes.len);

            prims[i] = .{
                .vbuf = vbuf,
                .ibuf = ibuf,
                .index_count = @intCast(p.indices.len),
                .material = if (p.material) |h| h.retain() else null,
            };
        }

        return .{ .prims = prims };
    }

    // Resolve a texture handle to an uploaded GPU texture with its
    // full mip chain. Null while pending/failed.
    pub fn ensureTexture(
        self: *Self,
        gpu: *Gpu,
        handle: *const assets.Handle(TextureAsset),
    ) ?*GpuTexture {
        const id = handle.raw.value().id;

        if (self.textures.getPtr(id)) |t| return t;
        if (self.failed.contains(id)) return null;

        switch (handle.get()) {
            .pending => return null,
            .ready => |t| {
                const gt = uploadTexture(gpu, t);
                self.textures.put(id, gt) catch @panic("OOM");
                return self.textures.getPtr(id).?;
            },
            .not_found, .read_failed, .load_failed => {
                std.log.err("texture asset {d} failed to load", .{id});
                self.failed.put(id, {}) catch @panic("OOM");
                return null;
            },
        }
    }

    // Material-owned (embedded) texture path: keyed by payload ptr.
    pub fn ensureOwnedTexture(self: *Self, gpu: *Gpu, t: *const TextureAsset) *GpuTexture {
        const key = @intFromPtr(t);
        if (self.owned_textures.getPtr(key)) |gt| return gt;

        const gt = uploadTexture(gpu, t);
        self.owned_textures.put(key, gt) catch @panic("OOM");
        return self.owned_textures.getPtr(key).?;
    }

    fn uploadTexture(gpu: *Gpu, t: *const TextureAsset) GpuTexture {
        const format: c.WGPUTextureFormat = switch (t.format) {
            .rgba8 => c.WGPUTextureFormat_RGBA8Unorm,
            .rgba32_float => c.WGPUTextureFormat_RGBA32Float,
        };

        // 8-bit data gets both interpretations as view formats; the
        // material slot decides which view to bind (sRGB for albedo
        // and emissive, linear for data maps).
        const view_formats = [2]c.WGPUTextureFormat{
            c.WGPUTextureFormat_RGBA8Unorm,
            c.WGPUTextureFormat_RGBA8UnormSrgb,
        };

        var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
        desc.label = wgpuStr("asset texture");
        desc.usage = c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopyDst;
        desc.dimension = c.WGPUTextureDimension_2D;
        desc.size = .{ .width = t.width, .height = t.height, .depthOrArrayLayers = 1 };
        desc.format = format;
        desc.mipLevelCount = @intCast(t.levels.len);
        desc.sampleCount = 1;
        if (t.format == .rgba8) {
            desc.viewFormatCount = view_formats.len;
            desc.viewFormats = &view_formats;
        }

        const tex = c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");

        const bpp = t.format.bytesPerPixel();
        var w = t.width;
        var h = t.height;
        for (t.levels, 0..) |level, mip| {
            var dst = std.mem.zeroes(c.WGPUTexelCopyTextureInfo);
            dst.texture = tex;
            dst.mipLevel = @intCast(mip);

            const layout: c.WGPUTexelCopyBufferLayout = .{
                .offset = 0,
                .bytesPerRow = @intCast(w * bpp),
                .rowsPerImage = h,
            };
            const extent: c.WGPUExtent3D = .{ .width = w, .height = h, .depthOrArrayLayers = 1 };
            c.wgpuQueueWriteTexture(gpu.queue, &dst, level.ptr, level.len, &layout, &extent);

            w = @max(w / 2, 1);
            h = @max(h / 2, 1);
        }

        const view = c.wgpuTextureCreateView(tex, null) orelse @panic("texture view create failed");

        var view_srgb = view;
        if (t.format == .rgba8) {
            var vdesc = std.mem.zeroes(c.WGPUTextureViewDescriptor);
            vdesc.label = wgpuStr("srgb view");
            vdesc.format = c.WGPUTextureFormat_RGBA8UnormSrgb;
            vdesc.dimension = c.WGPUTextureViewDimension_2D;
            vdesc.baseMipLevel = 0;
            vdesc.mipLevelCount = @intCast(t.levels.len);
            vdesc.baseArrayLayer = 0;
            vdesc.arrayLayerCount = 1;
            vdesc.aspect = c.WGPUTextureAspect_All;
            view_srgb = c.wgpuTextureCreateView(tex, &vdesc) orelse @panic("texture view create failed");
        }

        return .{ .tex = tex, .view = view, .view_srgb = view_srgb };
    }

    // Resolve a material handle to a group-1 bind group. Falls back
    // to null while the material or any referenced texture is still
    // loading; the caller binds the default material meanwhile.
    pub fn ensureMaterial(
        self: *Self,
        gpu: *Gpu,
        env: *const MaterialEnv,
        handle: *const assets.Handle(MaterialAsset),
    ) ?*GpuMaterial {
        const id = handle.raw.value().id;

        if (self.materials.getPtr(id)) |m| return m;
        if (self.failed.contains(id)) return null;

        const mat: *const MaterialAsset = switch (handle.get()) {
            .pending => return null,
            .ready => |m| m,
            .not_found, .read_failed, .load_failed => {
                std.log.err("material asset {d} failed to load", .{id});
                self.failed.put(id, {}) catch @panic("OOM");
                return null;
            },
        };

        // All referenced textures must be resolvable before the bind
        // group can be built. Failed textures fall back to defaults.
        // Slots 0 (albedo) and 4 (emissive) bind sRGB views; the
        // data maps bind linear views.
        var views: [5]c.WGPUTextureView = .{
            env.default_white, // albedo
            env.default_normal, // normal
            env.default_white, // metallic-roughness
            env.default_white, // ao
            env.default_black, // emissive
        };
        const refs = [5]?material_mod.TextureRef{
            mat.albedo_tex, mat.normal_tex, mat.mr_tex, mat.ao_tex, mat.emissive_tex,
        };
        var has_normal_tex = false;
        for (refs, 0..) |maybe_ref, i| {
            const ref = maybe_ref orelse continue;
            const srgb = (i == 0 or i == 4);

            const gt: ?*GpuTexture = switch (ref) {
                .owned => |t| self.ensureOwnedTexture(gpu, t),
                .handle => |h| blk: {
                    switch (h.get()) {
                        .pending => return null, // try again next frame
                        .ready => break :blk self.ensureTexture(gpu, &h),
                        else => {
                            // Missing: log once, keep the default.
                            break :blk self.ensureTexture(gpu, &h);
                        },
                    }
                },
            };

            if (gt) |t| {
                views[i] = if (srgb) t.view_srgb else t.view;
                if (i == 1) has_normal_tex = true;
            }
        }

        var flags: u32 = 0;
        if (has_normal_tex) flags |= material_mod.MAT_FLAG_HAS_NORMAL_TEX;

        const ubo_data: MaterialUbo = .{
            .base_color = mat.base_color,
            .emissive = mat.emissive,
            .metallic = mat.metallic,
            .roughness = mat.roughness,
            .normal_scale = mat.normal_scale,
            .occlusion_strength = mat.occlusion_strength,
            .flags = flags,
        };

        const ubo = createBuffer(gpu, "material ubo", @sizeOf(MaterialUbo), c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
        c.wgpuQueueWriteBuffer(gpu.queue, ubo, 0, &ubo_data, @sizeOf(MaterialUbo));

        const bind_group = createMaterialBindGroup(gpu, env, ubo, views);

        self.materials.put(id, .{ .ubo = ubo, .bind_group = bind_group }) catch @panic("OOM");
        return self.materials.getPtr(id).?;
    }
};

fn releaseGpuTexture(t: *const GpuTexture) void {
    if (t.view_srgb != t.view) c.wgpuTextureViewRelease(t.view_srgb);
    c.wgpuTextureViewRelease(t.view);
    c.wgpuTextureRelease(t.tex);
}

pub fn createBuffer(gpu: *Gpu, label: []const u8, size: usize, usage: c.WGPUBufferUsage) c.WGPUBuffer {
    var desc = std.mem.zeroes(c.WGPUBufferDescriptor);
    desc.label = wgpuStr(label);
    desc.usage = usage;
    desc.size = size;
    return c.wgpuDeviceCreateBuffer(gpu.device, &desc) orelse @panic("buffer create failed");
}

pub fn createMaterialBindGroup(
    gpu: *Gpu,
    env: *const MaterialEnv,
    ubo: c.WGPUBuffer,
    views: [5]c.WGPUTextureView,
) c.WGPUBindGroup {
    var entries: [7]c.WGPUBindGroupEntry = undefined;
    for (&entries) |*e| e.* = std.mem.zeroes(c.WGPUBindGroupEntry);

    entries[0].binding = 0;
    entries[0].buffer = ubo;
    entries[0].size = c.WGPU_WHOLE_SIZE;
    for (views, 0..) |v, i| {
        entries[i + 1].binding = @intCast(i + 1);
        entries[i + 1].textureView = v;
        entries[i + 1].size = c.WGPU_WHOLE_SIZE;
    }
    entries[6].binding = 6;
    entries[6].sampler = env.sampler;
    entries[6].size = c.WGPU_WHOLE_SIZE;

    var desc = std.mem.zeroes(c.WGPUBindGroupDescriptor);
    desc.label = wgpuStr("material bind group");
    desc.layout = env.bgl_material;
    desc.entryCount = entries.len;
    desc.entries = &entries;

    return c.wgpuDeviceCreateBindGroup(gpu.device, &desc) orelse @panic("bind group create failed");
}
