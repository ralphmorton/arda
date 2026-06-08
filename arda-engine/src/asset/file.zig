const std = @import("std");
const AssetReader = @import("source.zig").AssetReader;
const OpenResult = @import("source.zig").OpenResult;

const FILE_READER_BUFFER_SIZE: u64 = 128_000;

const Error = std.Io.File.OpenError || std.Io.File.StatError;

// A source that reads from local file paths relative
// to `cwd`.
pub const FileSource = struct {
    const Self = @This();

    pub fn open(
        _: *Self,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        const reader = openImpl(io, allocator, path) catch |err| {
            switch (err) {
                Error.FileNotFound => return .not_found,
                else => return .{ .open_error = err },
            }
        };

        return .{ .success = reader };
    }

    fn openImpl(
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) Error!AssetReader {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);

        const stat = try file.stat(io);
        const buffer = allocator.alloc(u8, FILE_READER_BUFFER_SIZE) catch @panic("OOM");

        const file_reader = allocator.create(FileReader) catch @panic("OOM");
        file_reader.* = .{
            .allocator = allocator,
            .reader = file.reader(io, buffer),
            .buffer = buffer,
        };

        return .{
            .reader = &file_reader.reader.interface,
            .size_hint = stat.size,
            .ctx = file_reader,
            .close = FileReader.close,
        };
    }
};

const FileReader = struct {
    allocator: std.mem.Allocator,
    reader: std.Io.File.Reader,
    buffer: []u8,

    fn close(ptr: *anyopaque) void {
        const self: *FileReader = @ptrCast(@alignCast(ptr));

        self.allocator.free(self.buffer);
        self.reader.file.close(self.reader.io);

        self.allocator.destroy(self);
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

// `testing.tmpDir` lives at `.zig-cache/tmp/<sub_path>` — cwd-relative, the same
// cwd FileSource resolves against — so a generated fixture can be handed
// straight to `open`. Lets the streaming paths run at sizes the committed
// fixtures don't cover, without checking large blobs into the repo.
fn tmpRelPath(buf: []u8, tmp: *const testing.TmpDir, name: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path[0..], name }) catch unreachable;
}

test "nonexistent" {
    var src: FileSource = .{};
    const res = src.open(testing.io, testing.allocator, "notarealfile");
    try testing.expectEqual(.not_found, res);
}

test "existing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "foo.txt", .data = "foo" });

    var path_buf: [128]u8 = undefined;
    const path = tmpRelPath(&path_buf, &tmp, "foo.txt");

    var src: FileSource = .{};
    switch (src.open(testing.io, testing.allocator, path)) {
        .success => |reader| {
            defer reader.deinit();

            const data = reader.readAll(testing.allocator).?;
            defer testing.allocator.free(data);

            try testing.expect(std.mem.eql(u8, data, "foo"));
        },
        else => @panic("Expected .success"),
    }
}

test "reads a file larger than the staging buffer in full" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Span several refills of the bounded staging buffer, and cover the whole
    // byte range so any text/NUL-termination assumption would corrupt the read.
    const size: u64 = FILE_READER_BUFFER_SIZE * 2 + 1234;
    const content = try testing.allocator.alloc(u8, size);
    defer testing.allocator.free(content);
    for (content, 0..) |*b, i| b.* = @truncate(i);

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "big.bin", .data = content });

    var path_buf: [128]u8 = undefined;
    const path = tmpRelPath(&path_buf, &tmp, "big.bin");

    var src: FileSource = .{};
    switch (src.open(testing.io, testing.allocator, path)) {
        .success => |reader| {
            defer reader.deinit();
            try testing.expectEqual(@as(?u64, size), reader.size_hint);

            const data = reader.readAll(testing.allocator).?;
            defer testing.allocator.free(data);
            try testing.expectEqualSlices(u8, content, data);
        },
        else => @panic("Expected .success"),
    }
}

test "empty file yields a non-null empty read" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "empty.bin", .data = "" });

    var path_buf: [128]u8 = undefined;
    const path = tmpRelPath(&path_buf, &tmp, "empty.bin");

    var src: FileSource = .{};
    switch (src.open(testing.io, testing.allocator, path)) {
        .success => |reader| {
            defer reader.deinit();
            try testing.expectEqual(@as(?u64, 0), reader.size_hint);

            const data = reader.readAll(testing.allocator).?;
            defer testing.allocator.free(data);
            try testing.expectEqual(@as(usize, 0), data.len);
        },
        else => @panic("Expected .success"),
    }
}

test "partial take then readAll consumes only the remainder" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "chunk.txt", .data = "0123456789" });

    var path_buf: [128]u8 = undefined;
    const path = tmpRelPath(&path_buf, &tmp, "chunk.txt");

    var src: FileSource = .{};
    switch (src.open(testing.io, testing.allocator, path)) {
        .success => |reader| {
            defer reader.deinit();

            // Drives the real File.Reader backend through a buffered partial
            // read; source.zig only covers this against Reader.fixed.
            const head = try reader.reader.take(4);
            try testing.expectEqualSlices(u8, "0123", head);

            const rest = reader.readAll(testing.allocator).?;
            defer testing.allocator.free(rest);
            try testing.expectEqualSlices(u8, "456789", rest);
        },
        else => @panic("Expected .success"),
    }
}
