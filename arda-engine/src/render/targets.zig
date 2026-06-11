const std = @import("std");
const c = @import("c");
const gpu_mod = @import("gpu.zig");

const Gpu = gpu_mod.Gpu;

pub const HDR_FORMAT: c.WGPUTextureFormat = c.WGPUTextureFormat_RGBA16Float;
pub const DEPTH_FORMAT: c.WGPUTextureFormat = c.WGPUTextureFormat_Depth32Float;

pub const Target = struct {
    tex: c.WGPUTexture,
    view: c.WGPUTextureView,

    pub fn release(self: *Target) void {
        c.wgpuTextureViewRelease(self.view);
        c.wgpuTextureRelease(self.tex);
        self.* = undefined;
    }
};

pub fn createTarget(
    gpu: *Gpu,
    label: []const u8,
    w: u32,
    h: u32,
    format: c.WGPUTextureFormat,
    usage: c.WGPUTextureUsage,
    samples: u32,
) Target {
    var desc = std.mem.zeroes(c.WGPUTextureDescriptor);
    desc.label = .{ .data = label.ptr, .length = label.len };
    desc.usage = usage;
    desc.dimension = c.WGPUTextureDimension_2D;
    desc.size = .{ .width = w, .height = h, .depthOrArrayLayers = 1 };
    desc.format = format;
    desc.mipLevelCount = 1;
    desc.sampleCount = samples;

    const tex = c.wgpuDeviceCreateTexture(gpu.device, &desc) orelse @panic("texture create failed");
    const view = c.wgpuTextureCreateView(tex, null) orelse @panic("texture view create failed");
    return .{ .tex = tex, .view = view };
}

// Size-derived render targets, rebuilt on resize. With MSAA the
// scene renders into multisampled HDR/depth and resolves into
// `hdr_resolved`; post passes always consume single-sample HDR.
pub const FrameTargets = struct {
    const Self = @This();

    w: u32 = 0,
    h: u32 = 0,
    samples: u32,
    // Multisampled when samples > 1, otherwise the only HDR target.
    hdr: Target,
    // Resolve destination; null when samples == 1 (use `hdr`).
    hdr_resolved: ?Target,
    depth: Target,
    // Single-sample depth pre-pass target (R3+: clustering aid and
    // SSAO input). Always single-sample regardless of MSAA.
    prepass_depth: Target,
    // SSAO chain (R4): raw occlusion + blurred result. rgba8unorm
    // because it must be both a storage texture and filterable.
    ssao_raw: Target,
    ssao: Target,
    pool: TransientPool,

    pub fn init(gpu: *Gpu, allocator: std.mem.Allocator, w: u32, h: u32, samples: u32) Self {
        var self: Self = .{
            .samples = samples,
            .hdr = undefined,
            .hdr_resolved = null,
            .depth = undefined,
            .prepass_depth = undefined,
            .ssao_raw = undefined,
            .ssao = undefined,
            .pool = TransientPool.init(allocator),
        };
        self.create(gpu, w, h);
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.destroy();
        self.pool.deinit();
    }

    pub fn resize(self: *Self, gpu: *Gpu, w: u32, h: u32) void {
        if (w == self.w and h == self.h) return;
        if (w == 0 or h == 0) return;
        self.destroy();
        self.pool.clear();
        self.create(gpu, w, h);
    }

    // The single-sample HDR texture post passes read from.
    pub fn sceneColor(self: *const Self) *const Target {
        if (self.hdr_resolved) |*t| return t;
        return &self.hdr;
    }

    fn create(self: *Self, gpu: *Gpu, w: u32, h: u32) void {
        self.w = w;
        self.h = h;

        // CopySrc on the single-sample HDR enables the headless
        // readback harness and frame captures.
        self.hdr = createTarget(
            gpu,
            "hdr",
            w,
            h,
            HDR_FORMAT,
            c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding |
                (if (self.samples == 1) c.WGPUTextureUsage_CopySrc else 0),
            self.samples,
        );
        self.hdr_resolved = if (self.samples > 1) createTarget(
            gpu,
            "hdr resolved",
            w,
            h,
            HDR_FORMAT,
            c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding | c.WGPUTextureUsage_CopySrc,
            1,
        ) else null;
        self.depth = createTarget(
            gpu,
            "depth",
            w,
            h,
            DEPTH_FORMAT,
            c.WGPUTextureUsage_RenderAttachment,
            self.samples,
        );
        self.prepass_depth = createTarget(
            gpu,
            "prepass depth",
            w,
            h,
            DEPTH_FORMAT,
            c.WGPUTextureUsage_RenderAttachment | c.WGPUTextureUsage_TextureBinding,
            1,
        );
        self.ssao_raw = createTarget(
            gpu,
            "ssao raw",
            w,
            h,
            c.WGPUTextureFormat_RGBA8Unorm,
            c.WGPUTextureUsage_StorageBinding | c.WGPUTextureUsage_TextureBinding,
            1,
        );
        self.ssao = createTarget(
            gpu,
            "ssao",
            w,
            h,
            c.WGPUTextureFormat_RGBA8Unorm,
            c.WGPUTextureUsage_StorageBinding | c.WGPUTextureUsage_TextureBinding,
            1,
        );
    }

    fn destroy(self: *Self) void {
        if (self.w == 0) return;
        self.hdr.release();
        if (self.hdr_resolved) |*t| t.release();
        self.hdr_resolved = null;
        self.depth.release();
        self.prepass_depth.release();
        self.ssao_raw.release();
        self.ssao.release();
    }
};

// Reusable per-frame textures (bloom mips, SSAO buffers, …), keyed
// by their full description so passes never allocate per frame.
pub const TransientPool = struct {
    const Self = @This();

    pub const Desc = struct {
        w: u32,
        h: u32,
        format: c.WGPUTextureFormat,
        usage: c.WGPUTextureUsage,
        samples: u32 = 1,
    };

    const Entry = struct {
        desc: Desc,
        target: Target,
        last_used: u64,
        in_use: bool,
    };

    allocator: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,
    frame: u64 = 0,

    const EVICT_AFTER_FRAMES: u64 = 120;

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Self) void {
        self.clear();
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *Self) void {
        for (self.entries.items) |*e| e.target.release();
        self.entries.clearRetainingCapacity();
    }

    // Start a new frame: everything becomes reusable, textures idle
    // for a long time are destroyed.
    pub fn beginFrame(self: *Self) void {
        self.frame += 1;

        var i: usize = 0;
        while (i < self.entries.items.len) {
            const e = &self.entries.items[i];
            e.in_use = false;
            if (self.frame - e.last_used > EVICT_AFTER_FRAMES) {
                e.target.release();
                _ = self.entries.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    // Returned by value (handles are refcounted pointers); the pool
    // retains ownership and the texture stays valid for the frame.
    pub fn acquire(self: *Self, gpu: *Gpu, desc: Desc) Target {
        for (self.entries.items) |*e| {
            if (!e.in_use and std.meta.eql(e.desc, desc)) {
                e.in_use = true;
                e.last_used = self.frame;
                return e.target;
            }
        }

        const target = createTarget(gpu, "transient", desc.w, desc.h, desc.format, desc.usage, desc.samples);
        self.entries.append(self.allocator, .{
            .desc = desc,
            .target = target,
            .last_used = self.frame,
            .in_use = true,
        }) catch @panic("OOM");
        return target;
    }
};
