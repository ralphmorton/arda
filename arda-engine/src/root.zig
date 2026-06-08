const std = @import("std");
pub const c = @import("c");
pub const tasks = @import("tasks.zig");
pub const ecs = @import("ecs.zig");
pub const assets = @import("asset.zig");
pub const render = @import("render.zig");
pub const Time = @import("time.zig").Time;

const ENTITY_CAP: usize = 500_000;

pub const Error = error{
    SdlInitFailed,
    WindowCreateFailed,
};

pub const Engine = struct {
    const Self = @This();

    io: std.Io,
    allocator: std.mem.Allocator,
    params: EngineParams,
    window: *c.SDL_Window,
    scheduler: *tasks.Scheduler,
    ecs_: *ecs.Ecs,
    asset_server: *assets.Server,
    phases: CompiledPhases,
    last_tick_ns: i96 = 0,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        params: EngineParams,
    ) !Self {
        if (!c.SDL_Init(c.SDL_INIT_VIDEO)) {
            std.log.err("SDL_Init failed: {s}", .{std.mem.span(c.SDL_GetError())});
            return Error.SdlInitFailed;
        }
        errdefer c.SDL_Quit();

        // Window is hidden on creation, shown when the engine
        // is `run`.
        const window = c.SDL_CreateWindow(
            params.title.ptr,
            @intCast(params.width),
            @intCast(params.height),
            c.SDL_WINDOW_RESIZABLE | c.SDL_WINDOW_HIGH_PIXEL_DENSITY | c.SDL_WINDOW_HIDDEN,
        ) orelse {
            std.log.err("SDL_CreateWindow failed: {s}", .{std.mem.span(c.SDL_GetError())});
            return Error.WindowCreateFailed;
        };
        errdefer c.SDL_DestroyWindow(window);

        var scheduler = try tasks.Scheduler.init(allocator, io);
        errdefer scheduler.deinit();

        const ecs_ = try allocator.create(ecs.Ecs);
        errdefer allocator.destroy(ecs_);

        ecs_.* = try .init(io, allocator, ENTITY_CAP);
        errdefer ecs_.deinit();

        const asset_server = try allocator.create(assets.Server);
        errdefer allocator.destroy(asset_server);

        asset_server.* = try .init(io, allocator, scheduler);
        errdefer asset_server.deinit();

        // Builtin resources
        try ecs_.addResource(Shutdown, .{});
        try ecs_.addResource(Time, .{
            .fixed = .{ .delta = params.fixed_dt },
            .max_frame_dt = params.max_frame_dt,
        });
        var gpu = try render.Gpu.init(window);
        ecs_.addResource(render.Gpu, gpu) catch |e| {
            gpu.deinit();
            return e;
        };

        // Temporary triangle resource so theres something
        // on screen.
        const gpu_ptr = ecs_.getResource(render.Gpu).?;
        var tri = try render.triangle.Triangle.init(gpu_ptr, gpu_ptr.surface_format);
        ecs_.addResource(render.triangle.Triangle, tri) catch |e| {
            tri.deinit();
            return e;
        };

        const phases = try CompiledPhases.init(io, allocator, scheduler, ecs_, &params.phases);

        return .{
            .io = io,
            .allocator = allocator,
            .params = params,
            .window = window,
            .scheduler = scheduler,
            .ecs_ = ecs_,
            .asset_server = asset_server,
            .phases = phases,
        };
    }

    pub fn deinit(self: *Self) void {
        // Note: ECS must be deinited before the window
        // is destroyed, as the ECS will destroy all its
        // registered resources, including render resources
        // that refer to the window.
        self.phases.deinit();
        self.ecs_.deinit();
        self.asset_server.deinit();
        self.scheduler.deinit();

        self.allocator.destroy(self.ecs_);
        self.allocator.destroy(self.asset_server);

        c.SDL_DestroyWindow(self.window);
        c.SDL_Quit();
    }

    pub fn addResource(self: *Self, comptime T: type, value: T) !void {
        try self.ecs_.addResource(T, value);
    }

    pub fn run(self: *Self) !void {
        _ = c.SDL_ShowWindow(self.window);

        self.phases.start.run();

        while (true) {
            self.eventPump();
            if (self.ecs_.getResource(Shutdown).?.requested) break;
            self.tick();
        }

        self.phases.shutdown.run();
    }

    fn eventPump(self: *Self) void {
        var event: c.SDL_Event = undefined;
        while (c.SDL_PollEvent(&event)) {
            switch (event.type) {
                c.SDL_EVENT_QUIT => self.ecs_.getResource(Shutdown).?.request(),
                else => {},
            }
        }
    }

    fn tick(self: *Self) void {
        const time = self.ecs_.getResource(Time).?;

        // Update real clock
        const now: i96 = std.Io.Clock.real.now(self.io).nanoseconds;
        const raw_dt: f64 = @as(f64, @floatFromInt(now - self.last_tick_ns)) / 1e9;
        self.last_tick_ns = now;
        time.real.delta = @min(raw_dt, time.max_frame_dt);
        time.real.elapsed += time.real.delta;

        // Update virtual clock
        time.virtual.delta = if (time.paused) 0.0 else time.real.delta * time.time_scale;
        time.virtual.elapsed += time.virtual.delta;

        // Pre-update
        self.phases.pre_update.run();

        // Fixed-step updates
        time.fixed.accumulator += time.virtual.delta;
        while (time.fixed.accumulator >= time.fixed.delta) {
            time.fixed.elapsed += time.fixed.delta;
            time.fixed.accumulator -= time.fixed.delta;

            self.phases.fixed_update.run();
        }

        // Store the fixed-update interpolation factor allowing
        // stuff like animations to be lerped smoothly.
        time.fixed.alpha = time.fixed.accumulator / time.fixed.delta;

        // Variable step update
        self.phases.update.run();

        // Render
        self.phases.render.run();
    }
};

pub const Shutdown = struct {
    pub const __system_param_sentinel = .{};
    requested: bool = false,
    pub fn request(self: *Shutdown) void {
        self.requested = true;
    }
};

pub const EngineParams = struct {
    title: []const u8,
    width: u16,
    height: u16,
    fixed_dt: f64 = 1.0 / 60.0,
    max_frame_dt: f64 = 4.0 / 60.0,
    phases: EnginePhases,
};

pub const EnginePhases = struct {
    start: ecs.SystemGraph,
    pre_update: ecs.SystemGraph,
    fixed_update: ecs.SystemGraph,
    update: ecs.SystemGraph,
    shutdown: ecs.SystemGraph,
};

const CompiledPhases = struct {
    const Self = @This();

    start: ecs.Phase,
    pre_update: ecs.Phase,
    fixed_update: ecs.Phase,
    update: ecs.Phase,
    shutdown: ecs.Phase,
    render: ecs.Phase,

    pub fn init(
        io: std.Io,
        allocator: std.mem.Allocator,
        scheduler: *tasks.Scheduler,
        ecs_: *ecs.Ecs,
        src: *const EnginePhases,
    ) !Self {
        var start = try src.start.compile(io, allocator, scheduler, ecs_);
        errdefer start.deinit();

        var pre_update = try src.pre_update.compile(io, allocator, scheduler, ecs_);
        errdefer pre_update.deinit();

        var fixed_update = try src.fixed_update.compile(io, allocator, scheduler, ecs_);
        errdefer fixed_update.deinit();

        var update = try src.update.compile(io, allocator, scheduler, ecs_);
        errdefer update.deinit();

        var shutdown = try src.shutdown.compile(io, allocator, scheduler, ecs_);
        errdefer shutdown.deinit();

        // Engine-owned render phase. The render graph is destroyed
        // after it is compiled into a phase because the compilation
        // copies all associated data - nothing refers back to the
        // source graph.
        var render_graph = render.buildGraph(allocator);
        defer render_graph.deinit();

        const render_phase = try render_graph.compile(io, allocator, scheduler, ecs_);
        errdefer render_phase.deinit();

        return .{
            .start = start,
            .pre_update = pre_update,
            .fixed_update = fixed_update,
            .update = update,
            .shutdown = shutdown,
            .render = render_phase,
        };
    }

    pub fn deinit(self: *Self) void {
        self.render.deinit();
        self.shutdown.deinit();
        self.update.deinit();
        self.fixed_update.deinit();
        self.pre_update.deinit();
        self.start.deinit();
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

test "Engine init/deinit" {
    // Spins up a hidden window + GPU device; skip where neither is available
    // (e.g. headless CI) rather than failing.
    var engine = Engine.init(
        testing.io,
        testing.allocator,
        .{
            .title = "arda",
            .width = 1024,
            .height = 768,
            .phases = .{
                .start = ecs.SystemGraph.init(testing.allocator),
                .pre_update = ecs.SystemGraph.init(testing.allocator),
                .fixed_update = ecs.SystemGraph.init(testing.allocator),
                .update = ecs.SystemGraph.init(testing.allocator),
                .shutdown = ecs.SystemGraph.init(testing.allocator),
            },
        },
    ) catch |e| switch (e) {
        Error.WindowCreateFailed,
        render.Error.AdapterRequestFailed,
        render.Error.DeviceRequestFailed,
        => return error.SkipZigTest,
        else => return e,
    };

    defer engine.deinit();
}
