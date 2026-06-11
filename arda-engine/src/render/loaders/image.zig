const std = @import("std");
const c = @import("c");
const assets = @import("../../asset.zig");
const texture = @import("../texture.zig");

const TextureAsset = texture.TextureAsset;

// stb_image-backed texture loader. Runs on the compute pool; GPU
// upload happens later on the render thread (caches.zig). Register
// for "png" / "jpg" / "jpeg" (8-bit) and "hdr" (float).
pub const ImageLoader = struct {
    pub fn load(
        _: *ImageLoader,
        ctx: *assets.LoadContext,
        bytes: []const u8,
    ) assets.LoadResult(TextureAsset) {
        if (decode(ctx.allocator, bytes)) |asset| {
            const out = ctx.allocator.create(TextureAsset) catch @panic("OOM");
            out.* = asset;
            return .{ .success = out };
        }
        return .load_failed;
    }
};

// Decode image bytes into a TextureAsset (shared with the glTF
// loader for GLB-embedded images). Returns null on decode failure.
pub fn decode(allocator: std.mem.Allocator, bytes: []const u8) ?TextureAsset {
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;

    if (c.stbi_is_hdr_from_memory(bytes.ptr, @intCast(bytes.len)) != 0) {
        const data = c.stbi_loadf_from_memory(bytes.ptr, @intCast(bytes.len), &w, &h, &channels, 4) orelse {
            logStbError();
            return null;
        };
        defer c.stbi_image_free(data);

        const len = @as(usize, @intCast(w)) * @as(usize, @intCast(h)) * 16;
        const levels = allocator.alloc([]u8, 1) catch @panic("OOM");
        levels[0] = allocator.dupe(u8, @as([*]const u8, @ptrCast(data))[0..len]) catch @panic("OOM");

        return .{
            .allocator = allocator,
            .width = @intCast(w),
            .height = @intCast(h),
            .format = .rgba32_float,
            .levels = levels,
        };
    }

    const data = c.stbi_load_from_memory(bytes.ptr, @intCast(bytes.len), &w, &h, &channels, 4) orelse {
        logStbError();
        return null;
    };
    defer c.stbi_image_free(data);

    const len = @as(usize, @intCast(w)) * @as(usize, @intCast(h)) * 4;
    const levels = texture.generateMipsRgba8(allocator, data[0..len], @intCast(w), @intCast(h));

    return .{
        .allocator = allocator,
        .width = @intCast(w),
        .height = @intCast(h),
        .format = .rgba8,
        .levels = levels,
    };
}

// Warn (not err): the failure surfaces as load_failed upstream,
// where it is reported once per asset.
fn logStbError() void {
    const reason = c.stbi_failure_reason();
    if (reason != null) {
        std.log.warn("stb_image: {s}", .{std.mem.span(reason)});
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

// Build a minimal 24-bit BMP (a format stb_image reads) so the
// decode path is tested without binary fixtures.
fn tinyBmp(comptime w: u32, comptime h: u32, rgb: [3]u8) [54 + ((w * 3 + 3) & ~@as(u32, 3)) * h]u8 {
    const row = (w * 3 + 3) & ~@as(u32, 3);
    var out: [54 + row * h]u8 = @splat(0);

    out[0] = 'B';
    out[1] = 'M';
    std.mem.writeInt(u32, out[2..6], @intCast(out.len), .little); // file size
    std.mem.writeInt(u32, out[10..14], 54, .little); // pixel offset
    std.mem.writeInt(u32, out[14..18], 40, .little); // header size
    std.mem.writeInt(i32, out[18..22], @intCast(w), .little);
    std.mem.writeInt(i32, out[22..26], @intCast(h), .little);
    std.mem.writeInt(u16, out[26..28], 1, .little); // planes
    std.mem.writeInt(u16, out[28..30], 24, .little); // bpp

    for (0..h) |y| {
        for (0..w) |x| {
            const o = 54 + y * row + x * 3;
            out[o + 0] = rgb[2]; // BGR order
            out[o + 1] = rgb[1];
            out[o + 2] = rgb[0];
        }
    }
    return out;
}

test "decode: 2x2 bmp decodes to rgba8 with a full mip chain" {
    const bmp = tinyBmp(2, 2, .{ 255, 0, 0 });
    var asset = decode(testing.allocator, &bmp) orelse return error.TestUnexpectedResult;
    defer asset.deinit();

    try testing.expectEqual(@as(u32, 2), asset.width);
    try testing.expectEqual(@as(u32, 2), asset.height);
    try testing.expectEqual(TextureAsset.Format.rgba8, asset.format);
    // 2x2 -> 1x1.
    try testing.expectEqual(@as(usize, 2), asset.levels.len);
    try testing.expectEqual(@as(usize, 16), asset.levels[0].len);
    // First pixel is red, alpha forced opaque.
    try testing.expectEqual(@as(u8, 255), asset.levels[0][0]);
    try testing.expectEqual(@as(u8, 0), asset.levels[0][1]);
    try testing.expectEqual(@as(u8, 255), asset.levels[0][3]);
}

test "decode: garbage bytes fail cleanly" {
    try testing.expect(decode(testing.allocator, "not an image") == null);
}
