const std = @import("std");
const c = @import("c");
const gpu_mod = @import("gpu.zig");

const Gpu = gpu_mod.Gpu;

// Embedded WGSL sources, used in ship mode and as the hot-reload
// fallback. Names are the on-disk file names so the same #include
// directives resolve in both modes.
const embedded = [_]struct { name: []const u8, src: []const u8 }{
    .{ .name = "types.wgsl", .src = @embedFile("shaders/types.wgsl") },
    .{ .name = "frame_bindings.wgsl", .src = @embedFile("shaders/frame_bindings.wgsl") },
    .{ .name = "pbr.wgsl", .src = @embedFile("shaders/pbr.wgsl") },
    .{ .name = "forward.wgsl", .src = @embedFile("shaders/forward.wgsl") },
    .{ .name = "depth.wgsl", .src = @embedFile("shaders/depth.wgsl") },
    .{ .name = "tonemap.wgsl", .src = @embedFile("shaders/tonemap.wgsl") },
    .{ .name = "ibl.wgsl", .src = @embedFile("shaders/ibl.wgsl") },
    .{ .name = "cluster.wgsl", .src = @embedFile("shaders/cluster.wgsl") },
    .{ .name = "ssao.wgsl", .src = @embedFile("shaders/ssao.wgsl") },
    .{ .name = "bloom.wgsl", .src = @embedFile("shaders/bloom.wgsl") },
};

const MAX_INCLUDE_DEPTH: usize = 8;

// WGSL source management: resolves #include lines, loads from an
// optional override directory (hot reload) or the embedded table,
// and builds shader modules inside a validation error scope so a
// broken edit logs and keeps the previous module instead of
// crashing the engine (§3.4 of the plan).
pub const ShaderLib = struct {
    const Self = @This();

    io: std.Io,
    allocator: std.mem.Allocator,
    dir: ?[]const u8,
    // Last successfully *seen* raw disk contents per file, used to
    // detect changes without a stat API. Keys are embedded names.
    seen: std.StringHashMap([]u8),
    // Bumped every time pollChanged detects an edit; pipeline owners
    // compare against this to know when to rebuild.
    generation: u64 = 1,

    pub fn init(io: std.Io, allocator: std.mem.Allocator, dir: ?[]const u8) Self {
        return .{
            .io = io,
            .allocator = allocator,
            .dir = dir,
            .seen = std.StringHashMap([]u8).init(allocator),
        };
    }

    pub fn deinit(self: *Self) void {
        var it = self.seen.iterator();
        while (it.next()) |e| self.allocator.free(e.value_ptr.*);
        self.seen.deinit();
    }

    // Raw (un-preprocessed) source for `name`. Disk wins when a
    // shader dir is configured and the file is readable. Returned
    // slice is owned by the caller when `allocated` is true.
    fn rawSource(self: *Self, name: []const u8) struct { src: []const u8, allocated: bool } {
        if (self.dir) |dir| {
            if (self.readDiskFile(dir, name)) |bytes| {
                return .{ .src = bytes, .allocated = true };
            }
        }

        inline for (embedded) |e| {
            if (std.mem.eql(u8, e.name, name)) return .{ .src = e.src, .allocated = false };
        }

        std.debug.panic("unknown shader source '{s}'", .{name});
    }

    fn readDiskFile(self: *Self, dir: []const u8, name: []const u8) ?[]u8 {
        var path_buf: [512]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, name }) catch return null;

        const file = std.Io.Dir.cwd().openFile(self.io, path, .{ .mode = .read_only }) catch return null;
        defer file.close(self.io);

        var read_buf: [4096]u8 = undefined;
        var reader = file.reader(self.io, &read_buf);
        return reader.interface.allocRemaining(self.allocator, .unlimited) catch null;
    }

    // Preprocessed source: lines of the form
    //   #include "file.wgsl"
    // are replaced with the (recursively preprocessed) contents of
    // that file. Caller owns the returned slice.
    pub fn source(self: *Self, name: []const u8) []u8 {
        var out: std.ArrayList(u8) = .empty;
        self.appendPreprocessed(&out, name, 0);
        return out.toOwnedSlice(self.allocator) catch @panic("OOM");
    }

    fn appendPreprocessed(self: *Self, out: *std.ArrayList(u8), name: []const u8, depth: usize) void {
        if (depth > MAX_INCLUDE_DEPTH) std.debug.panic("shader include depth exceeded at '{s}'", .{name});

        const raw = self.rawSource(name);
        defer if (raw.allocated) self.allocator.free(@constCast(raw.src));

        var lines = std.mem.splitScalar(u8, raw.src, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.mem.startsWith(u8, trimmed, "#include")) {
                const rest = std.mem.trim(u8, trimmed["#include".len..], " \t\"");
                self.appendPreprocessed(out, rest, depth + 1);
            } else {
                out.appendSlice(self.allocator, line) catch @panic("OOM");
            }
            out.append(self.allocator, '\n') catch @panic("OOM");
        }
    }

    // Re-read all shader files from disk and bump `generation` if
    // anything changed. No-op (false) when no shader dir is set.
    pub fn pollChanged(self: *Self) bool {
        const dir = self.dir orelse return false;

        var changed = false;
        inline for (embedded) |e| {
            if (self.readDiskFile(dir, e.name)) |bytes| {
                const entry = self.seen.getOrPut(e.name) catch @panic("OOM");
                if (entry.found_existing) {
                    if (!std.mem.eql(u8, entry.value_ptr.*, bytes)) {
                        self.allocator.free(entry.value_ptr.*);
                        entry.value_ptr.* = bytes;
                        changed = true;
                    } else {
                        self.allocator.free(bytes);
                    }
                } else {
                    // First sighting establishes the baseline.
                    entry.value_ptr.* = bytes;
                }
            }
        }

        if (changed) self.generation +%= 1;
        return changed;
    }

    // Build a shader module from the preprocessed source of `name`,
    // inside a validation error scope. Returns null (and logs) on a
    // WGSL compile error so the caller can keep its old pipeline.
    pub fn createModule(self: *Self, gpu: *Gpu, name: []const u8) ?c.WGPUShaderModule {
        const src = self.source(name);
        defer self.allocator.free(src);

        var wgsl: c.WGPUShaderSourceWGSL = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_ShaderSourceWGSL },
            .code = .{ .data = src.ptr, .length = src.len },
        };

        const desc: c.WGPUShaderModuleDescriptor = .{
            .nextInChain = @ptrCast(&wgsl.chain),
            .label = .{ .data = name.ptr, .length = name.len },
        };

        c.wgpuDevicePushErrorScope(gpu.device, c.WGPUErrorFilter_Validation);
        const module = c.wgpuDeviceCreateShaderModule(gpu.device, &desc);

        var result: ScopeResult = .{};
        _ = c.wgpuDevicePopErrorScope(gpu.device, .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowProcessEvents,
            .callback = onScopePopped,
            .userdata1 = &result,
            .userdata2 = null,
        });

        var spins: u32 = 0;
        while (!result.done) : (spins += 1) {
            if (spins > 1 << 20) break;
            c.wgpuInstanceProcessEvents(gpu.instance);
        }

        if (result.had_error) {
            std.log.err("shader '{s}' failed to compile; keeping previous version", .{name});
            if (module != null) c.wgpuShaderModuleRelease(module);
            return null;
        }

        return module;
    }
};

const ScopeResult = struct {
    done: bool = false,
    had_error: bool = false,
};

fn onScopePopped(
    _: c.WGPUPopErrorScopeStatus,
    error_type: c.WGPUErrorType,
    message: c.WGPUStringView,
    userdata1: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    const result: *ScopeResult = @ptrCast(@alignCast(userdata1.?));

    if (error_type != c.WGPUErrorType_NoError) {
        result.had_error = true;
        if (message.data != null and message.length > 0) {
            std.log.err("WGSL error: {s}", .{message.data[0..message.length]});
        }
    }

    result.done = true;
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "ShaderLib.source resolves includes from the embedded table" {
    var lib = ShaderLib.init(testing.io, testing.allocator, null);
    defer lib.deinit();

    const src = lib.source("forward.wgsl");
    defer testing.allocator.free(src);

    // The include directive must be gone, replaced by the included
    // declarations (Camera comes from types.wgsl).
    try testing.expect(std.mem.indexOf(u8, src, "#include") == null);
    try testing.expect(std.mem.indexOf(u8, src, "struct Camera") != null);
    try testing.expect(std.mem.indexOf(u8, src, "fn vs") != null);
}
