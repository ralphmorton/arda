const std = @import("std");
const a = @import("asset.zig");
const LoadContext = @import("loader.zig").LoadContext;
const LoadResult = @import("loader.zig").LoadResult;
const Loader = @import("loader.zig").Loader;
const Source = @import("source.zig").Source;
const Scheduler = @import("../tasks.zig").Scheduler;
const Stage = @import("../tasks.zig").Stage;
const typeId = @import("../util/type.zig").typeId;
const TypeId = @import("../util/type.zig").TypeId;

// The asset server, via which all asset management
// happens. Users load assets via the server directly,
// and manage asset lifecycle via the smart pointers
// returned from `load`. Thread-safe.
// Note: all handles must be deinited before server
// is deinited.
pub const Server = struct {
    const Self = @This();

    io: std.Io,
    allocator: std.mem.Allocator,
    scheduler: *Scheduler,
    inflight: Stage,
    sources: std.StringHashMap(*Source),
    loaders: std.AutoHashMap(TypeId, std.StringHashMap(*Loader)),
    slots: std.AutoHashMap(u64, *a.AssetSlot),
    urls: std.StringHashMap(a.RawHandle),
    head: std.atomic.Value(u64),
    mutex: std.Io.RwLock,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        scheduler: *Scheduler,
    ) !Self {
        const slots = std.AutoHashMap(u64, *a.AssetSlot).init(allocator);
        const sources = std.StringHashMap(*Source).init(allocator);
        const loaders = std.AutoHashMap(TypeId, std.StringHashMap(*Loader)).init(allocator);
        const urls = std.StringHashMap(a.RawHandle).init(allocator);

        return .{
            .io = io,
            .allocator = allocator,
            .scheduler = scheduler,
            .inflight = .{},
            .sources = sources,
            .loaders = loaders,
            .slots = slots,
            .urls = urls,
            .head = .init(0),
            .mutex = std.Io.RwLock.init,
        };
    }

    pub fn deinit(self: *Self) void {
        self.scheduler.wait(&self.inflight);

        std.debug.assert(self.slots.count() == 0);

        self.urls.deinit();
        self.slots.deinit();

        var source_iter = self.sources.iterator();
        while (source_iter.next()) |e| {
            const source = e.value_ptr.*;
            source.deinit();
            self.allocator.destroy(source);
        }

        self.sources.deinit();

        var loaders_iter = self.loaders.iterator();
        while (loaders_iter.next()) |e| {
            var loaders = e.value_ptr.*;

            var loader_iter = loaders.iterator();
            while (loader_iter.next()) |e2| {
                const loader = e2.value_ptr.*;
                loader.deinit();
                self.allocator.destroy(loader);
            }

            loaders.deinit();
        }

        self.loaders.deinit();
    }

    // Register an asset source associated with the
    // specified URL scheme. Panics on OOM or if the
    // specified scheme is already associated with a
    // registered asset source.
    // Scheme slice must outlive `Server`.
    pub fn registerSource(
        self: *Self,
        scheme: []const u8,
        comptime T: type,
        impl: *T,
    ) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        if (self.sources.getPtr(scheme)) |_| {
            std.debug.panic("Scheme {s} is already associated with a registered source", .{scheme});
        }

        const source = self.allocator.create(Source) catch @panic("OOM");
        source.* = Source.init(T, impl);

        self.sources.put(scheme, source) catch @panic("OOM");
    }

    // Register an asset loader associated with the
    // specified asset type and extension. Multiple
    // loaders may be registered for one asset type,
    // keyed by extension (e.g. PNG and JPEG both
    // producing a texture). Panics on OOM, or if a
    // loader is already registered for this exact
    // (asset type, extension) pair.
    // Extension slice must outlive `Server`.
    pub fn registerLoader(
        self: *Self,
        comptime A: type,
        extension: []const u8,
        comptime L: type,
        impl: *L,
    ) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const type_id = typeId(A);

        const loaders_res = self.loaders.getOrPut(type_id) catch @panic("OOM");
        if (!loaders_res.found_existing) {
            loaders_res.value_ptr.* = std.StringHashMap(*Loader).init(self.allocator);
        }

        const loaders = loaders_res.value_ptr;

        if (loaders.get(extension)) |_| {
            std.debug.panic(
                "A loader is already registered for asset type {s} and extension {s}",
                .{ @typeName(A), extension },
            );
        }

        const loader = self.allocator.create(Loader) catch @panic("OOM");
        loader.* = Loader.init(A, L, impl);

        loaders.put(extension, loader) catch @panic("OOM");
    }

    // Load an asset from a specific url. The asset
    // source is chosen according to the the scheme
    // of the supplied URL, and the loader is chosen
    // according to the specified asset type. Two
    // successive `load`s of the same URL will
    // result in two handles to the same underlying
    // asset. If the disparate calls to `load` do
    // not agree on asset type, a panic will occur.
    pub fn load(self: *Self, comptime T: type, url: []const u8) a.Handle(T) {
        const id = self.head.fetchAdd(1, .monotonic);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        // If we have an existing asset at this URL,
        // we should return a handle to it instead
        // of loading another copy. However, it is
        // possible for a resurrection race to occur
        // in which another thread has dropped the
        // ref count of the asset handle to zero and
        // is queued up behind the mutex to destroy
        // it. Ordinarily this should not be
        // possible without double-freeing a handle
        // but in this case we have stored a copy of
        // the handle *without* `retain`ing (when
        // the original `load` happened).
        // So we use `tryRetain` to ensure that
        // the cached asset is only used if it is
        // not about to be destroyed.
        if (self.urls.get(url)) |existing| {
            if (existing.tryRetain()) |retained| {
                const slot = self.slots.get(retained.value().id).?;

                // Latest call to `load` disagrees with prior
                // call on asset type.
                if (slot.type_id != typeId(T)) {
                    std.debug.panic(
                        "Asset at URL '{s}', loaded as {s} was previously declared to be {s}",
                        .{ url, @typeName(T), slot.type_name },
                    );
                }

                return a.Handle(T){ .raw = retained };
            }
        }

        const url_owned = self.allocator.dupe(u8, url) catch @panic("OOM");
        const data = self.allocator.create(a.AssetSlot) catch @panic("OOM");
        data.* = a.AssetSlot.init(T, id, url_owned);

        const raw = a.RawHandle.init(self.allocator, .{ .server = self, .id = id }) catch {
            @panic("handle initialization failed");
        };

        self.slots.put(id, data) catch @panic("OOM");
        // The handle is copied in here without `retain`, which
        // avoids the ref count bump. This allows the smart
        // pointer to deinit appropriately, destroying the asset.
        //
        // If a concurrent `destroy` is happening, the URL
        // key may already exist, owned by an asser slot
        // which will shortly destroy it. Using `put` would
        // cause the hashmap to keep the pointer to the old
        // key, leading to subsequent UAFs. So instead, the
        // key is explicitly updated.
        const entry = self.urls.getOrPut(url_owned) catch @panic("OOM");
        entry.key_ptr.* = url_owned;
        entry.value_ptr.* = raw;

        const url_info = Url.parse(url_owned) orelse std.debug.panic("Invalid URL {s}", .{url});

        const source = self.sourceFor(&url_info) orelse {
            std.debug.panic("No source registered for scheme {s}", .{url_info.scheme});
        };

        const loader = self.loaderFor(T, &url_info) orelse {
            std.debug.panic(
                "No loader registered for type {s} and extension {s}",
                .{ @typeName(T), url_info.extension },
            );
        };

        const handle = a.Handle(T){ .raw = raw };

        const ctx = self.allocator.create(RootReadContext) catch @panic("OOM");
        ctx.* = .{
            .server = self,
            .source = source,
            .loader = loader,
            .url = url_info,
            .slot = data,
            .handle = handle.erase(),
        };

        self.scheduler.submit(
            .io,
            &.{.{
                .func = read,
                .data = ctx,
            }},
            &self.inflight,
        );

        return handle;
    }

    // Insert an already-built asset, bypassing the source/loader
    // pipeline. The payload must have been allocated with this
    // server's allocator (`create(T)`); ownership transfers to the
    // server. The handle is immediately `ready`. Useful for
    // procedural assets built in code (e.g. materials).
    pub fn insert(self: *Self, comptime T: type, payload: *T) a.Handle(T) {
        const id = self.head.fetchAdd(1, .monotonic);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        // Synthetic unique URL so the slot machinery (which keys
        // url -> handle) stays consistent.
        const url = std.fmt.allocPrint(self.allocator, "mem://{d}.asset", .{id}) catch @panic("OOM");

        const data = self.allocator.create(a.AssetSlot) catch @panic("OOM");
        data.* = a.AssetSlot.init(T, id, url);
        data.payload.store(payload, .release);
        data.state.store(.ready, .release);

        const raw = a.RawHandle.init(self.allocator, .{ .server = self, .id = id }) catch {
            @panic("handle initialization failed");
        };

        self.slots.put(id, data) catch @panic("OOM");
        const entry = self.urls.getOrPut(url) catch @panic("OOM");
        entry.key_ptr.* = url;
        entry.value_ptr.* = raw;

        return a.Handle(T){ .raw = raw };
    }

    // Destroy the asset with the specified ID. This is not
    // called directly by users, but instead by handle's
    // on last deinit.
    pub fn destroy(self: *Self, id: u64) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slot = self.slots.get(id) orelse return;
        self.destroy_slot(slot);
    }

    // Get the asset at the specified ID as the specified
    // type. Not called directly by users - instead accessed
    // through `Handle.get`.
    pub fn getTyped(self: *Self, comptime T: type, id: u64) ?a.Asset(T) {
        self.mutex.lockSharedUncancelable(self.io);
        defer self.mutex.unlockShared(self.io);

        const slot = self.slots.get(id) orelse return null;
        return slot.into(T);
    }

    // Destroy an asset slot and associated data.
    fn destroy_slot(self: *Self, slot: *a.AssetSlot) void {
        // Only remove the urls entry if it still points at
        // this slot. This may not be the case if a destroy
        // and a load are racing on the mutex from different
        // threads.
        if (self.urls.get(slot.url)) |existing| {
            if (existing.value().id == slot.id) {
                _ = self.urls.remove(slot.url);
            }
        }
        _ = self.slots.remove(slot.id);

        slot.deinit(self.allocator);
        self.allocator.destroy(slot);
    }

    // Get the appropriate source to load the asset at the
    // specified URL. Returns `null` if no such source exists.
    fn sourceFor(self: *const Self, url: *const Url) ?*Source {
        return self.sources.get(url.scheme);
    }

    // Get the appropriate loader for the specified asset
    // type and extension. Returns `null` if no such loader
    // exists.
    fn loaderFor(self: *const Self, comptime T: type, url: *const Url) ?*Loader {
        if (self.loaders.getPtr(typeId(T))) |loaders| {
            return loaders.get(url.extension);
        }

        return null;
    }
};

const RootReadContext = struct {
    const Self = @This();

    server: *Server,
    source: *Source,
    loader: *Loader,
    url: Url,
    slot: *a.AssetSlot,
    handle: a.RawHandle,

    pub fn deinit(self: *const Self) void {
        self.handle.deinit();
    }
};

fn read(data: ?*anyopaque) void {
    const ctx: *RootReadContext = @ptrCast(@alignCast(data.?));
    defer ctx.server.allocator.destroy(ctx);
    defer ctx.deinit();

    switch (ctx.source.open(ctx.server.io, ctx.server.allocator, ctx.url.path)) {
        .success => |reader| {
            // Drain the whole stream here on the io pool, then release the
            // source's resource. The compute stage sees only the in-memory
            // bytes, so no blocking I/O lands on the compute pool.
            defer reader.deinit();
            const bytes = reader.readAll(ctx.server.allocator) orelse {
                ctx.slot.state.store(.read_failed, .release);
                return;
            };

            const load_ctx = ctx.server.allocator.create(RootLoadContext) catch @panic("OOM");
            load_ctx.* = .{
                .server = ctx.server,
                .bytes = bytes,
                .loader = ctx.loader,
                .slot = ctx.slot,
                .handle = ctx.handle.retain(),
            };

            ctx.server.scheduler.submit(
                .compute,
                &.{.{
                    .func = load,
                    .data = load_ctx,
                }},
                &ctx.server.inflight,
            );
        },
        .not_found => {
            ctx.slot.state.store(.not_found, .release);
        },
        .open_error => {
            ctx.slot.state.store(.read_failed, .release);
        },
    }
}

const RootLoadContext = struct {
    const Self = @This();

    server: *Server,
    bytes: []u8,
    loader: *Loader,
    slot: *a.AssetSlot,
    handle: a.RawHandle,

    pub fn deinit(self: *const Self) void {
        self.server.allocator.free(self.bytes);
        self.handle.deinit();
    }
};

fn load(data: ?*anyopaque) void {
    const ctx: *RootLoadContext = @ptrCast(@alignCast(data.?));
    defer ctx.server.allocator.destroy(ctx);
    defer ctx.deinit();

    var lctx = LoadContext{
        .allocator = ctx.server.allocator,
        .server = ctx.server,
        // The slot outlives the load (the chain holds a handle).
        .url = ctx.slot.url,
    };

    switch (ctx.loader.load(&lctx, ctx.bytes)) {
        .success => |res| {
            ctx.slot.payload.store(res, .release);
            ctx.slot.state.store(.ready, .release);
        },
        .load_failed => {
            ctx.slot.state.store(.load_failed, .release);
        },
    }
}

const Url = struct {
    const Self = @This();

    // URL scheme
    scheme: []const u8,
    // URL path, excluding scheme, including extension
    path: []const u8,
    // URL extension
    extension: []const u8,

    pub fn parse(url: []const u8) ?Self {
        var parts = std.mem.splitSequence(u8, url, "://");

        if (parts.next()) |scheme| {
            if (parts.next()) |path| {
                const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
                if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| {
                    if (dot + 1 < base.len) {
                        const extension = base[dot + 1 ..];
                        return .{
                            .scheme = scheme,
                            .path = path,
                            .extension = extension,
                        };
                    }
                }
            }
        }

        return null;
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

const TestAsset = struct {
    n: i32,
};

test "Server init/deinit" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();
}

// ---- Load pipeline harness -------------------------------------------------
//
// `load` now kicks off a real io -> compute chain, so these tests stand up a
// real Scheduler, register a synthetic source + loader, and drive each load to
// a terminal state. The chain holds a RawHandle for its duration, so a slot is
// not freed the instant the caller drops its handle; `Server.deinit` waits on
// the server's in-flight Stage so every chain drains before its slot-table
// assert. (Registration/lookup tests below never load, so their Stage stays
// empty and deinit's wait is a no-op — `undefined` for the scheduler is safe.)

// Heap-allocated reader storage, freed when the compute stage closes the
// AssetReader. Per-open allocation keeps concurrent loads of different URLs
// from clobbering a shared reader.
const OpenedReader = struct {
    allocator: std.mem.Allocator,
    reader: std.Io.Reader,

    fn close(ptr: *anyopaque) void {
        const self: *OpenedReader = @ptrCast(@alignCast(ptr));
        self.allocator.destroy(self);
    }
};

// In-memory source. `mode` selects the open outcome; an optional `gate` parks
// `open` until the test releases it (so `pending` can be observed
// deterministically). `opens` counts calls so dedup can be asserted.
const BytesSource = struct {
    const Mode = enum { ok, not_found, open_error };

    bytes: []const u8 = &.{},
    mode: Mode = .ok,
    opens: std.atomic.Value(u32) = .init(0),
    gate: ?*const std.atomic.Value(bool) = null,

    pub fn open(self: *@This(), io: std.Io, allocator: std.mem.Allocator, path: []const u8) OpenResult {
        _ = io;
        _ = path;
        _ = self.opens.fetchAdd(1, .monotonic);
        if (self.gate) |g| while (!g.load(.acquire)) std.atomic.spinLoopHint();
        switch (self.mode) {
            .not_found => return .not_found,
            .open_error => return .{ .open_error = error.AccessDenied },
            .ok => {
                const o = allocator.create(OpenedReader) catch @panic("OOM");
                o.* = .{ .allocator = allocator, .reader = std.Io.Reader.fixed(self.bytes) };
                return .{ .success = .{
                    .reader = &o.reader,
                    .size_hint = self.bytes.len,
                    .ctx = o,
                    .close = OpenedReader.close,
                } };
            },
        }
    }
};

// Parses a little-endian u32 into a TestAsset. `fail` forces load_failed;
// fewer than four bytes is reported as load_failed too. `loads` counts calls.
const IntLoader = struct {
    const Mode = enum { ok, fail };

    mode: Mode = .ok,
    loads: std.atomic.Value(u32) = .init(0),

    pub fn load(self: *@This(), c: *LoadContext, bytes: []const u8) LoadResult(TestAsset) {
        _ = self.loads.fetchAdd(1, .monotonic);
        if (self.mode == .fail) return .load_failed;
        if (bytes.len < 4) return .load_failed;

        const n =
            @as(u32, bytes[0]) |
            @as(u32, bytes[1]) << 8 |
            @as(u32, bytes[2]) << 16 |
            @as(u32, bytes[3]) << 24;

        const v = c.allocator.create(TestAsset) catch @panic("OOM");
        v.* = .{ .n = @bitCast(n) };

        return .{ .success = v };
    }
};

// Four little-endian bytes decoding to 42.
const le42 = [_]u8{ 42, 0, 0, 0 };

// Spin until `h` leaves the pending state, returning the terminal Asset.
fn awaitTerminal(comptime T: type, h: *const a.Handle(T)) a.Asset(T) {
    while (true) {
        const v = h.get();
        switch (v) {
            .pending => std.atomic.spinLoopHint(),
            else => return v,
        }
    }
}

fn slotCount(server: *Server) usize {
    server.mutex.lockSharedUncancelable(server.io);
    defer server.mutex.unlockShared(server.io);
    return server.slots.count();
}

test "load drives an asset to ready with the parsed payload" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://asset.bin");
    switch (awaitTerminal(TestAsset, &h)) {
        .ready => |p| try testing.expectEqual(@as(i32, 42), p.n),
        else => return error.TestUnexpectedResult,
    }
    try testing.expectEqual(@as(u32, 1), ldr.loads.load(.monotonic));

    h.deinit();
}

test "load returns pending until the pipeline publishes" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var gate: std.atomic.Value(bool) = .init(false);
    var src: BytesSource = .{ .bytes = &le42, .gate = &gate };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://gated.bin");
    // The io task is parked in `open`, so the asset is observably pending.
    try testing.expectEqual(a.Asset(TestAsset).pending, h.get());

    gate.store(true, .release);
    switch (awaitTerminal(TestAsset, &h)) {
        .ready => |p| try testing.expectEqual(@as(i32, 42), p.n),
        else => return error.TestUnexpectedResult,
    }

    h.deinit();
}

test "load surfaces not_found from the source" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .mode = .not_found };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://missing.bin");
    try testing.expectEqual(a.Asset(TestAsset).not_found, awaitTerminal(TestAsset, &h));
    // The loader never runs when the source cannot open the asset.
    try testing.expectEqual(@as(u32, 0), ldr.loads.load(.monotonic));

    h.deinit();
}

test "load surfaces read_failed when the source open errors" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .mode = .open_error };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://boom.bin");
    try testing.expectEqual(a.Asset(TestAsset).read_failed, awaitTerminal(TestAsset, &h));

    h.deinit();
}

test "load surfaces load_failed when the loader rejects the bytes" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    // Two bytes is too short for the u32 the loader expects.
    var src: BytesSource = .{ .bytes = &[_]u8{ 1, 2 } };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://truncated.bin");
    try testing.expectEqual(a.Asset(TestAsset).load_failed, awaitTerminal(TestAsset, &h));
    try testing.expectEqual(@as(u32, 1), ldr.loads.load(.monotonic));

    h.deinit();
}

test "load deduplicates by URL onto one slot" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h1 = server.load(TestAsset, "test://shared.bin");
    var h2 = server.load(TestAsset, "test://shared.bin");

    // Both handles point at the same slot; only one was actually created.
    try testing.expectEqual(h1.raw.ptr, h2.raw.ptr);
    try testing.expectEqual(@as(usize, 1), slotCount(&server));

    h1.deinit();
    h2.deinit();
}

test "loads of different URLs create independent slots" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h1 = server.load(TestAsset, "test://a.bin");
    var h2 = server.load(TestAsset, "test://b.bin");

    try testing.expect(h1.raw.ptr != h2.raw.ptr);
    try testing.expectEqual(@as(usize, 2), slotCount(&server));

    h1.deinit();
    h2.deinit();
}

test "retain shares the underlying slot" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h1 = server.load(TestAsset, "test://r.bin");
    var h2 = h1.retain();

    try testing.expectEqual(h1.raw.ptr, h2.raw.ptr);
    try testing.expectEqual(@as(usize, 1), slotCount(&server));

    h1.deinit();
    h2.deinit();
}

test "erase keeps the slot alive after the typed handle drops" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://e.bin");
    var raw = h.erase();
    h.deinit();

    // The erased copy still holds a ref, so the slot survives the typed drop.
    try testing.expectEqual(@as(usize, 1), slotCount(&server));

    raw.deinit();
}

test "Server.deinit drains in-flight loads before tearing down" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    // Gate the source so the io task parks mid-open, keeping the chain
    // in-flight across the caller's drop.
    var gate: std.atomic.Value(bool) = .init(false);
    var src: BytesSource = .{ .bytes = &le42, .gate = &gate };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    var h = server.load(TestAsset, "test://drain.bin");
    h.deinit();

    // The caller handle is gone, but the io task's context still holds a ref,
    // so the slot survives. Without the drain, server.deinit would trip its
    // slot-table assert (or the chain would UAF the torn-down server).
    try testing.expectEqual(@as(usize, 1), slotCount(&server));

    // Release the chain; server.deinit (deferred) must wait it out before the
    // assert. A missing drain would hang or fail here.
    gate.store(true, .release);
}

fn race_loader(server: *Server, iters: usize) void {
    var buf: [32]u8 = undefined;
    for (0..iters) |i| {
        const url = std.fmt.bufPrint(&buf, "test://url-{d}.bin", .{i % 3}) catch unreachable;
        var h = server.load(TestAsset, url);
        h.deinit();
    }
}

test "concurrent load + drop is thread-safe" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    const N = 8;
    const ITERS = 256;

    var threads: [N]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, race_loader, .{ &server, ITERS });
    for (&threads) |*t| t.join();

    // server.deinit drains the in-flight chains before its slot-table assert;
    // testing.allocator then catches any leaked ref, and this is the test most
    // likely to surface a resurrection-race UAF between load() and destroy.
}

fn shared_url_loader(server: *Server, iters: usize) void {
    for (0..iters) |_| {
        var h = server.load(TestAsset, "test://shared.bin");
        h.deinit();
    }
}

test "concurrent loads on a shared URL deduplicate onto one slot" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .bytes = &le42 };
    server.registerSource("test", BytesSource, &src);
    var ldr: IntLoader = .{};
    server.registerLoader(TestAsset, "bin", IntLoader, &ldr);

    // Keeper holds the slot alive for the whole race, so every concurrent
    // load hits the dedup path and exactly one chain ever executes.
    var keeper = server.load(TestAsset, "test://shared.bin");

    const N = 8;
    const ITERS = 1_000;

    var threads: [N]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, shared_url_loader, .{ &server, ITERS });
    for (&threads) |*t| t.join();

    try testing.expectEqual(@as(usize, 1), slotCount(&server));
    try testing.expectEqual(keeper.raw.ptr, server.urls.get("test://shared.bin").?.ptr);

    // Despite the storm of loads, exactly one open + one load ran.
    _ = awaitTerminal(TestAsset, &keeper);
    try testing.expectEqual(@as(u32, 1), src.opens.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), ldr.loads.load(.monotonic));

    keeper.deinit();
}

const TextureAsset = struct {
    width: u32,
    height: u32,
};

const MeshAsset = struct {
    vertex_count: u32,
};

test "distinct typed handles occupy independent slots" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    // A not_found source lets the chain settle without a payload, which is all
    // these slot-identity assertions need. Loaders must still be registered —
    // `load` resolves them up front and panics if they are missing.
    var src: BytesSource = .{ .mode = .not_found };
    server.registerSource("test", BytesSource, &src);
    var tex_loader: TextureLoader = .{};
    var mesh_loader: MeshLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &tex_loader);
    server.registerLoader(MeshAsset, "obj", MeshLoader, &mesh_loader);

    var tex = server.load(TextureAsset, "test://hero.png");
    var mesh = server.load(MeshAsset, "test://hero.obj");

    try testing.expect(tex.raw.ptr != mesh.raw.ptr);
    try testing.expectEqual(@as(usize, 2), slotCount(&server));

    tex.deinit();
    mesh.deinit();
}

test "Handle.retain preserves the asset type" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .mode = .not_found };
    server.registerSource("test", BytesSource, &src);
    var tex_loader: TextureLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &tex_loader);

    var h1 = server.load(TextureAsset, "test://hero.png");
    // A wrong annotation here would fail to compile.
    var h2: a.Handle(TextureAsset) = h1.retain();

    try testing.expectEqual(h1.raw.ptr, h2.raw.ptr);

    h1.deinit();
    h2.deinit();
}

test "erased handles store heterogeneously and keep slots alive" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    var src: BytesSource = .{ .mode = .not_found };
    server.registerSource("test", BytesSource, &src);
    var tex_loader: TextureLoader = .{};
    var mesh_loader: MeshLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &tex_loader);
    server.registerLoader(MeshAsset, "obj", MeshLoader, &mesh_loader);

    var tex = server.load(TextureAsset, "test://hero.png");
    var mesh = server.load(MeshAsset, "test://hero.obj");

    var erased: std.ArrayList(a.RawHandle) = .empty;
    defer erased.deinit(testing.allocator);

    try erased.append(testing.allocator, tex.erase());
    try erased.append(testing.allocator, mesh.erase());

    // Drop the typed handles. The erased copies keep both slots alive.
    tex.deinit();
    mesh.deinit();
    try testing.expectEqual(@as(usize, 2), slotCount(&server));

    for (erased.items) |raw| raw.deinit();
}

// ---- Source registration --------------------------------------------------

const OpenResult = @import("source.zig").OpenResult;

// Records what it observed so tests can assert dispatch + deinit. `open`
// returns `.not_found` to avoid having to stand up a real reader.
const RecordingSource = struct {
    deinited: bool = false,
    opened_path: ?[]const u8 = null,

    pub fn open(
        self: *@This(),
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        _ = io;
        _ = allocator;
        self.opened_path = path;
        return .not_found;
    }

    pub fn deinit(self: *@This()) void {
        self.deinited = true;
    }
};

// No deinit method — exercises Source's optional-deinit vtable branch and
// asserts the server still frees the box.
const NoDeinitSource = struct {
    pub fn open(
        self: *@This(),
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) OpenResult {
        _ = self;
        _ = io;
        _ = allocator;
        _ = path;
        return .not_found;
    }
};

test "registerSource resolves a scheme and dispatches to the registered source" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var fs: RecordingSource = .{};
    server.registerSource("file", RecordingSource, &fs);

    const url = Url.parse("file://models/tree.obj").?;
    const src = server.sourceFor(&url);
    try testing.expect(src != null);

    // sourceFor returns only the source; the caller supplies the
    // scheme-stripped path from the parsed URL. Opening through the box
    // must reach our impl.
    _ = src.?.open(testing.io, testing.allocator, url.path);
    try testing.expectEqualStrings("models/tree.obj", fs.opened_path.?);
}

test "sourceFor returns null for an unregistered scheme" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var fs: RecordingSource = .{};
    server.registerSource("file", RecordingSource, &fs);

    const url = Url.parse("pak://archive/x.dat").?;
    try testing.expect(server.sourceFor(&url) == null);
}

test "sourceFor routes each scheme to its own source" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var fs: RecordingSource = .{};
    var pak: RecordingSource = .{};
    server.registerSource("file", RecordingSource, &fs);
    server.registerSource("pak", RecordingSource, &pak);

    const file_url = Url.parse("file://a.bin").?;
    _ = server.sourceFor(&file_url).?.open(testing.io, testing.allocator, file_url.path);
    try testing.expectEqualStrings("a.bin", fs.opened_path.?);
    try testing.expect(pak.opened_path == null);

    const pak_url = Url.parse("pak://b.bin").?;
    _ = server.sourceFor(&pak_url).?.open(testing.io, testing.allocator, pak_url.path);
    try testing.expectEqualStrings("b.bin", pak.opened_path.?);
}

test "sourceFor treats an empty scheme as unregistered" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var fs: RecordingSource = .{};
    server.registerSource("file", RecordingSource, &fs);

    // An empty scheme parses (it's just ""), but nothing is registered
    // under it, so the lookup misses.
    const url = Url.parse("://x.png").?;
    try testing.expectEqualStrings("", url.scheme);
    try testing.expect(server.sourceFor(&url) == null);
}

test "Server.deinit runs each source's deinit and frees the boxes" {
    var fs: RecordingSource = .{};
    var pak: RecordingSource = .{};

    {
        var server = try Server.init(testing.io, testing.allocator, undefined);
        defer server.deinit();
        server.registerSource("file", RecordingSource, &fs);
        server.registerSource("pak", RecordingSource, &pak);
        try testing.expect(!fs.deinited and !pak.deinited);
    }

    // deinit ran on scope exit; testing.allocator also asserts the
    // heap-allocated Source boxes were freed (no leak).
    try testing.expect(fs.deinited);
    try testing.expect(pak.deinited);
}

test "Server.deinit frees a source that defines no deinit" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var impl: NoDeinitSource = .{};
    server.registerSource("file", NoDeinitSource, &impl);
    // No assertion needed: testing.allocator flags a leak if the box isn't
    // freed, and Source.deinit must tolerate a null deinit vtable.
}

// ---- URL parsing -----------------------------------------------------------

test "Url.parse splits scheme, path, and extension" {
    const url = Url.parse("file://models/tree.obj").?;
    try testing.expectEqualStrings("file", url.scheme);
    try testing.expectEqualStrings("models/tree.obj", url.path);
    try testing.expectEqualStrings("obj", url.extension);
}

test "Url.parse keeps a leading slash in absolute paths" {
    const url = Url.parse("file:///foo/bar.png").?;
    try testing.expectEqualStrings("file", url.scheme);
    try testing.expectEqualStrings("/foo/bar.png", url.path);
    try testing.expectEqualStrings("png", url.extension);
}

test "Url.parse takes the extension from the basename, not a directory" {
    // The dot in the directory component must not leak into the extension.
    const url = Url.parse("file://assets/v1.2/tree.obj").?;
    try testing.expectEqualStrings("obj", url.extension);
}

test "Url.parse takes the last extension of a multi-dot basename" {
    const url = Url.parse("file://tex.albedo.png").?;
    try testing.expectEqualStrings("png", url.extension);
}

test "Url.parse returns null when the scheme delimiter is missing" {
    try testing.expect(Url.parse("models/tree.obj") == null);
}

test "Url.parse returns null when the basename has no extension" {
    try testing.expect(Url.parse("file://models/tree") == null);
    try testing.expect(Url.parse("file://config") == null);
    // Dot lives in a directory, the basename has none.
    try testing.expect(Url.parse("file://v1.2/tree") == null);
}

test "Url.parse returns null on a trailing dot" {
    try testing.expect(Url.parse("file://foo.") == null);
}

test "Url.parse accepts an empty scheme when otherwise well-formed" {
    const url = Url.parse("://x.png").?;
    try testing.expectEqualStrings("", url.scheme);
    try testing.expectEqualStrings("png", url.extension);
}

// ---- Loader registration ---------------------------------------------------

// Minimal loaders for registration + dispatch tests. `load` is never invoked
// here (these tests exercise registration and lookup only), so it just reports
// not_found. The asset type passed to registerLoader is what stamps type_id.
const TextureLoader = struct {
    deinited: bool = false,
    pub fn load(_: *@This(), _: *LoadContext, _: []const u8) LoadResult(TextureAsset) {
        return .load_failed;
    }
    pub fn deinit(self: *@This()) void {
        self.deinited = true;
    }
};

// No deinit method — exercises Loader's optional-deinit vtable branch.
const MeshLoader = struct {
    pub fn load(_: *@This(), _: *LoadContext, _: []const u8) LoadResult(MeshAsset) {
        return .load_failed;
    }
};

test "registerLoader resolves a type + extension and dispatches to the registered loader" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var png: TextureLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &png);

    const url = Url.parse("file://textures/wood.png").?;
    const loader = server.loaderFor(TextureAsset, &url);
    try testing.expect(loader != null);
    // The box points at our impl, and carries the asset type's id (not the
    // loader type's).
    try testing.expectEqual(@intFromPtr(&png), @intFromPtr(loader.?.ptr));
    try testing.expectEqual(typeId(TextureAsset), loader.?.type_id);
}

test "loaderFor returns null for an unregistered extension" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var png: TextureLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &png);

    const url = Url.parse("file://textures/wood.jpg").?;
    try testing.expect(server.loaderFor(TextureAsset, &url) == null);
}

test "loaderFor returns null for an asset type with no registered loaders" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var png: TextureLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &png);

    // Extension matches a registered loader, but the asset type does not.
    const url = Url.parse("file://meshes/tree.png").?;
    try testing.expect(server.loaderFor(MeshAsset, &url) == null);
}

test "registerLoader keeps multiple loaders per asset type keyed by extension" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var png: TextureLoader = .{};
    var jpg: TextureLoader = .{};
    server.registerLoader(TextureAsset, "png", TextureLoader, &png);
    server.registerLoader(TextureAsset, "jpg", TextureLoader, &jpg);

    const png_url = Url.parse("file://a.png").?;
    const jpg_url = Url.parse("file://b.jpg").?;
    try testing.expectEqual(@intFromPtr(&png), @intFromPtr(server.loaderFor(TextureAsset, &png_url).?.ptr));
    try testing.expectEqual(@intFromPtr(&jpg), @intFromPtr(server.loaderFor(TextureAsset, &jpg_url).?.ptr));
}

test "Server.deinit runs each loader's deinit and frees the boxes" {
    var png: TextureLoader = .{};
    var jpg: TextureLoader = .{};

    {
        var server = try Server.init(testing.io, testing.allocator, undefined);
        defer server.deinit();
        server.registerLoader(TextureAsset, "png", TextureLoader, &png);
        server.registerLoader(TextureAsset, "jpg", TextureLoader, &jpg);
        try testing.expect(!png.deinited and !jpg.deinited);
    }

    // Both boxes live in the same type's inner map; deinit must walk it and
    // free each. testing.allocator also asserts no leak.
    try testing.expect(png.deinited);
    try testing.expect(jpg.deinited);
}

test "Server.deinit frees a loader that defines no deinit" {
    var server = try Server.init(testing.io, testing.allocator, undefined);
    defer server.deinit();

    var mesh: MeshLoader = .{};
    server.registerLoader(MeshAsset, "obj", MeshLoader, &mesh);
    // testing.allocator flags a leak if the box isn't freed, and Loader.deinit
    // must tolerate a null deinit vtable.
}

test "insert publishes a ready asset and round-trips through handles" {
    const sched = try Scheduler.init(testing.allocator, testing.io);
    defer sched.deinit();
    var server = try Server.init(testing.io, testing.allocator, sched);
    defer server.deinit();

    const payload = try testing.allocator.create(TestAsset);
    payload.* = .{ .n = 7 };

    const h = server.insert(TestAsset, payload);
    switch (h.get()) {
        .ready => |p| try testing.expectEqual(@as(i32, 7), p.n),
        else => return error.TestUnexpectedResult,
    }

    // Retained copies behave like any other handle.
    const h2 = h.retain();
    try testing.expectEqual(h.raw.ptr, h2.raw.ptr);
    try testing.expectEqual(@as(usize, 1), slotCount(&server));

    h2.deinit();
    h.deinit();
    // Slot (and payload, via deinit_payload) destroyed on last drop;
    // testing.allocator catches any leak.
    try testing.expectEqual(@as(usize, 0), slotCount(&server));
}

test "LoadContext.resolve: relative refs resolve against the asset URL" {
    var ctx = LoadContext{
        .allocator = testing.allocator,
        .server = undefined,
        .url = "file://models/town/house.gltf",
    };

    const rel = ctx.resolve(testing.allocator, "textures/wall.png");
    defer testing.allocator.free(rel);
    try testing.expectEqualStrings("file://models/town/textures/wall.png", rel);

    const abs = ctx.resolve(testing.allocator, "pak://other.png");
    defer testing.allocator.free(abs);
    try testing.expectEqualStrings("pak://other.png", abs);
}
