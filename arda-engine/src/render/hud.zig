const std = @import("std");
const c = @import("c");
const gpu_mod = @import("gpu.zig");

const Gpu = gpu_mod.Gpu;

fn wgpuStr(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

// Fixed per-pass timestamp slots; each consumes two query indices
// (begin/end of pass).
pub const PassSlot = enum(u32) {
    shadow = 0,
    prepass,
    clusters,
    opaque_,
    ssao,
    bloom,
    tonemap,

    pub const count = @typeInfo(PassSlot).@"enum".fields.len;

    pub fn label(self: PassSlot) []const u8 {
        return switch (self) {
            .shadow => "shadow",
            .prepass => "prepass",
            .clusters => "clusters",
            .opaque_ => "opaque",
            .ssao => "ssao",
            .bloom => "bloom",
            .tonemap => "tonemap",
        };
    }
};

const QUERY_COUNT: u32 = PassSlot.count * 2;
const BUF_SIZE: usize = QUERY_COUNT * @sizeOf(u64);

// Per-pass GPU timing via timestamp queries, logged periodically.
// Passes attach `timestampWrites(slot)` to their descriptors; the
// present pass calls `resolve` before finishing the encoder, and
// `poll` kicks the async readback.
pub const TimestampHud = struct {
    const Self = @This();

    query_set: c.WGPUQuerySet,
    resolve_buf: c.WGPUBuffer,
    map_buf: c.WGPUBuffer,
    period_ns: f32,
    mapping: bool = false,
    map_done: bool = false,
    // Which slots were written this frame (cleared in beginFrame).
    written: [PassSlot.count]bool = @splat(false),
    // Latest readings, exponentially smoothed.
    ms: [PassSlot.count]f32 = @splat(0),
    frame: u64 = 0,
    log_interval: u32,

    pub fn init(gpu: *Gpu, log_interval: u32) Self {
        var qdesc = std.mem.zeroes(c.WGPUQuerySetDescriptor);
        qdesc.label = wgpuStr("pass timestamps");
        qdesc.type = c.WGPUQueryType_Timestamp;
        qdesc.count = QUERY_COUNT;
        const query_set = c.wgpuDeviceCreateQuerySet(gpu.device, &qdesc) orelse @panic("query set create failed");

        var rdesc = std.mem.zeroes(c.WGPUBufferDescriptor);
        rdesc.label = wgpuStr("timestamp resolve");
        rdesc.usage = c.WGPUBufferUsage_QueryResolve | c.WGPUBufferUsage_CopySrc;
        rdesc.size = BUF_SIZE;
        const resolve_buf = c.wgpuDeviceCreateBuffer(gpu.device, &rdesc) orelse @panic("buffer create failed");

        var mdesc = std.mem.zeroes(c.WGPUBufferDescriptor);
        mdesc.label = wgpuStr("timestamp readback");
        mdesc.usage = c.WGPUBufferUsage_CopyDst | c.WGPUBufferUsage_MapRead;
        mdesc.size = BUF_SIZE;
        const map_buf = c.wgpuDeviceCreateBuffer(gpu.device, &mdesc) orelse @panic("buffer create failed");

        return .{
            .query_set = query_set,
            .resolve_buf = resolve_buf,
            .map_buf = map_buf,
            .period_ns = c.wgpuQueueGetTimestampPeriod(gpu.queue),
            .log_interval = log_interval,
        };
    }

    pub fn deinit(self: *Self) void {
        c.wgpuQuerySetRelease(self.query_set);
        c.wgpuBufferRelease(self.resolve_buf);
        c.wgpuBufferRelease(self.map_buf);
        self.* = undefined;
    }

    pub fn beginFrame(self: *Self) void {
        self.frame += 1;
        self.written = @splat(false);
    }

    // Timestamp writes for a pass descriptor. Returned by value;
    // store it for the duration of the begin-pass call.
    pub fn timestampWrites(self: *Self, slot: PassSlot) c.WGPUPassTimestampWrites {
        self.written[@intFromEnum(slot)] = true;
        const base = @intFromEnum(slot) * 2;
        return .{
            .nextInChain = null,
            .querySet = self.query_set,
            .beginningOfPassWriteIndex = base,
            .endOfPassWriteIndex = base + 1,
        };
    }

    // Record the resolve + copy into the frame encoder. Skipped
    // while a previous readback is still in flight.
    pub fn resolve(self: *Self, encoder: c.WGPUCommandEncoder) void {
        if (self.mapping) return;
        c.wgpuCommandEncoderResolveQuerySet(encoder, self.query_set, 0, QUERY_COUNT, self.resolve_buf, 0);
        c.wgpuCommandEncoderCopyBufferToBuffer(encoder, self.resolve_buf, 0, self.map_buf, 0, BUF_SIZE);
    }

    // Kick/advance the async readback. Call after submit.
    pub fn poll(self: *Self) void {
        if (self.map_done) {
            self.readBack();
            c.wgpuBufferUnmap(self.map_buf);
            self.mapping = false;
            self.map_done = false;
        }

        if (!self.mapping) {
            self.mapping = true;
            _ = c.wgpuBufferMapAsync(self.map_buf, c.WGPUMapMode_Read, 0, BUF_SIZE, .{
                .nextInChain = null,
                .mode = c.WGPUCallbackMode_AllowProcessEvents,
                .callback = onMapped,
                .userdata1 = &self.map_done,
                .userdata2 = null,
            });
        }

        if (self.log_interval > 0 and self.frame % self.log_interval == 0) {
            self.log();
        }
    }

    fn readBack(self: *Self) void {
        const range = c.wgpuBufferGetConstMappedRange(self.map_buf, 0, BUF_SIZE) orelse return;
        const stamps: [*]const u64 = @ptrCast(@alignCast(range));

        for (0..PassSlot.count) |i| {
            if (!self.written[i]) continue;
            const begin = stamps[i * 2];
            const end = stamps[i * 2 + 1];
            if (end <= begin) continue;
            const ms = @as(f32, @floatFromInt(end - begin)) * self.period_ns / 1e6;
            // Light smoothing so the log isn't jumpy.
            self.ms[i] = if (self.ms[i] == 0) ms else self.ms[i] * 0.9 + ms * 0.1;
        }
    }

    fn log(self: *const Self) void {
        var buf: [256]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        var total: f32 = 0;
        for (0..PassSlot.count) |i| {
            const slot: PassSlot = @enumFromInt(i);
            if (self.ms[i] == 0) continue;
            total += self.ms[i];
            w.print("{s} {d:.2}ms  ", .{ slot.label(), self.ms[i] }) catch break;
        }
        std.log.info("gpu: {s}total {d:.2}ms", .{ w.buffered(), total });
    }
};

fn onMapped(
    status: c.WGPUMapAsyncStatus,
    _: c.WGPUStringView,
    userdata1: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    const done: *bool = @ptrCast(@alignCast(userdata1.?));
    if (status == c.WGPUMapAsyncStatus_Success) done.* = true;
}
