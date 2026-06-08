const std = @import("std");
const c = @import("c");

pub const Error = error{
    InstanceCreateFailed,
    SurfaceCreateFailed,
    AdapterRequestFailed,
    DeviceRequestFailed,
    ShaderModuleCreateFailed,
    PipelineCreateFailed,
    SurfaceTextureFailed,
};

const Surface = struct {
    const Self = @This();

    surface: c.WGPUSurface,
    // macOS only — must outlive `surface`, freed with `SDL_Metal_DestroyView`.
    metal_view: c.SDL_MetalView = null,

    pub fn deinit(self: *const Self) void {
        c.wgpuSurfaceRelease(self.surface);
        if (self.metal_view) |v| c.SDL_Metal_DestroyView(v);
    }
};

// GPU management.
pub const Gpu = struct {
    const Self = @This();

    instance: c.WGPUInstance,
    adapter: c.WGPUAdapter,
    device: c.WGPUDevice,
    queue: c.WGPUQueue,
    surface: ?Surface, // `null` in headless mode (tests)
    surface_format: c.WGPUTextureFormat,
    surface_is_srgb: bool,
    configured_w: u32,
    configured_h: u32,
    sdl_window: ?*c.SDL_Window, // non-owning; null in headless

    pub fn init(window: *c.SDL_Window) Error!Self {
        setupLogging();

        const instance = c.wgpuCreateInstance(null) orelse return Error.InstanceCreateFailed;
        errdefer c.wgpuInstanceRelease(instance);

        const surface = try buildSurface(instance, window);
        errdefer surface.deinit();

        const adapter = try requestAdapter(instance, surface.surface);
        errdefer c.wgpuAdapterRelease(adapter);

        const device = try requestDevice(instance, adapter);
        errdefer c.wgpuDeviceRelease(device);

        const queue = c.wgpuDeviceGetQueue(device);
        errdefer c.wgpuQueueRelease(queue);

        // Prefer SRGB surface formats if available. If not,
        // conversion from linear must be done in shader.
        var caps: c.WGPUSurfaceCapabilities = std.mem.zeroes(c.WGPUSurfaceCapabilities);
        _ = c.wgpuSurfaceGetCapabilities(surface.surface, adapter, &caps);
        var surface_format = caps.formats[0];
        var surface_is_srgb = false;
        for (caps.formats[0..caps.formatCount]) |f| {
            if (isSrgbFormat(f)) {
                surface_format = f;
                surface_is_srgb = true;
                break;
            }
        }
        c.wgpuSurfaceCapabilitiesFreeMembers(caps);

        var pixel_w: c_int = 0;
        var pixel_h: c_int = 0;
        _ = c.SDL_GetWindowSizeInPixels(window, &pixel_w, &pixel_h);

        var self: Self = .{
            .instance = instance,
            .adapter = adapter,
            .device = device,
            .queue = queue,
            .surface = surface,
            .surface_format = surface_format,
            .surface_is_srgb = surface_is_srgb,
            .configured_w = 0,
            .configured_h = 0,
            .sdl_window = window,
        };

        self.configureSurface(@intCast(pixel_w), @intCast(pixel_h));
        return self;
    }

    pub fn initHeadless() Error!Self {
        setupLogging();

        const instance = c.wgpuCreateInstance(null) orelse return Error.InstanceCreateFailed;
        errdefer c.wgpuInstanceRelease(instance);

        const adapter = try requestAdapter(instance, null);
        errdefer c.wgpuAdapterRelease(adapter);

        const device = try requestDevice(instance, adapter);
        errdefer c.wgpuDeviceRelease(device);

        const queue = c.wgpuDeviceGetQueue(device);
        errdefer c.wgpuQueueRelease(queue);

        return .{
            .instance = instance,
            .adapter = adapter,
            .device = device,
            .queue = queue,
            .surface = null,
            .surface_format = c.WGPUTextureFormat_Undefined,
            .surface_is_srgb = false,
            .configured_w = 0,
            .configured_h = 0,
            .sdl_window = null,
        };
    }

    pub fn deinit(self: *Self) void {
        c.wgpuQueueRelease(self.queue);
        c.wgpuDeviceRelease(self.device);
        c.wgpuAdapterRelease(self.adapter);
        if (self.surface) |s| s.deinit();
        c.wgpuInstanceRelease(self.instance);
        self.* = undefined;
    }

    /// Re-allocate the swapchain images for a new window size.
    /// Call when the window resizes.
    /// No-op in headless mode or when minimised (zero-sized).
    pub fn reconfigure(self: *Self, w: u32, h: u32) void {
        if (self.surface == null) return;
        if (w == 0 or h == 0) return;
        self.configureSurface(w, h);
    }

    fn configureSurface(self: *Self, w: u32, h: u32) void {
        const surf = self.surface.?.surface;

        var caps: c.WGPUSurfaceCapabilities = std.mem.zeroes(c.WGPUSurfaceCapabilities);
        _ = c.wgpuSurfaceGetCapabilities(surf, self.adapter, &caps);
        defer c.wgpuSurfaceCapabilitiesFreeMembers(caps);

        const config: c.WGPUSurfaceConfiguration = .{
            .nextInChain = null,
            .device = self.device,
            .format = self.surface_format,
            .usage = c.WGPUTextureUsage_RenderAttachment,
            .width = w,
            .height = h,
            .viewFormatCount = 0,
            .viewFormats = null,
            .alphaMode = caps.alphaModes[0],
            .presentMode = c.WGPUPresentMode_Fifo, // vsync
        };
        c.wgpuSurfaceConfigure(surf, &config);

        self.configured_w = w;
        self.configured_h = h;
    }
};

fn buildSurface(instance: c.WGPUInstance, window: *c.SDL_Window) Error!Surface {
    const props = c.SDL_GetWindowProperties(window);
    if (props == 0) return Error.SurfaceCreateFailed;

    const driver = std.mem.span(c.SDL_GetCurrentVideoDriver() orelse return Error.SurfaceCreateFailed);
    var desc: c.WGPUSurfaceDescriptor = .{ .nextInChain = null, .label = .{ .data = null, .length = 0 } };

    if (std.mem.eql(u8, driver, "cocoa")) {
        const view = c.SDL_Metal_CreateView(window) orelse return Error.SurfaceCreateFailed;
        errdefer c.SDL_Metal_DestroyView(view);

        var src: c.WGPUSurfaceSourceMetalLayer = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_SurfaceSourceMetalLayer },
            .layer = c.SDL_Metal_GetLayer(view) orelse return Error.SurfaceCreateFailed,
        };

        desc.nextInChain = @ptrCast(&src.chain);
        const surface = c.wgpuInstanceCreateSurface(instance, &desc) orelse return Error.SurfaceCreateFailed;
        return .{ .surface = surface, .metal_view = view };
    } else if (std.mem.eql(u8, driver, "windows")) {
        var src: c.WGPUSurfaceSourceWindowsHWND = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_SurfaceSourceWindowsHWND },
            .hinstance = c.SDL_GetPointerProperty(props, c.SDL_PROP_WINDOW_WIN32_INSTANCE_POINTER, null),
            .hwnd = c.SDL_GetPointerProperty(props, c.SDL_PROP_WINDOW_WIN32_HWND_POINTER, null),
        };

        desc.nextInChain = @ptrCast(&src.chain);
        return .{ .surface = c.wgpuInstanceCreateSurface(instance, &desc) orelse return Error.SurfaceCreateFailed };
    } else if (std.mem.eql(u8, driver, "wayland")) {
        var src: c.WGPUSurfaceSourceWaylandSurface = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_SurfaceSourceWaylandSurface },
            .display = c.SDL_GetPointerProperty(props, c.SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, null),
            .surface = c.SDL_GetPointerProperty(props, c.SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, null),
        };

        desc.nextInChain = @ptrCast(&src.chain);
        return .{ .surface = c.wgpuInstanceCreateSurface(instance, &desc) orelse return Error.SurfaceCreateFailed };
    } else if (std.mem.eql(u8, driver, "x11")) {
        var src: c.WGPUSurfaceSourceXlibWindow = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_SurfaceSourceXlibWindow },
            .display = c.SDL_GetPointerProperty(props, c.SDL_PROP_WINDOW_X11_DISPLAY_POINTER, null),
            .window = @intCast(c.SDL_GetNumberProperty(props, c.SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0)),
        };

        desc.nextInChain = @ptrCast(&src.chain);
        return .{ .surface = c.wgpuInstanceCreateSurface(instance, &desc) orelse return Error.SurfaceCreateFailed };
    }

    return Error.SurfaceCreateFailed;
}

const AdapterResult = struct { adapter: c.WGPUAdapter = null, done: bool = false };
const DeviceResult = struct { device: c.WGPUDevice = null, done: bool = false };

fn requestAdapter(instance: c.WGPUInstance, compatible_surface: c.WGPUSurface) Error!c.WGPUAdapter {
    var result: AdapterResult = .{};

    const options: c.WGPURequestAdapterOptions = .{
        .nextInChain = null,
        .featureLevel = c.WGPUFeatureLevel_Core,
        .powerPreference = c.WGPUPowerPreference_HighPerformance,
        .forceFallbackAdapter = 0,
        .backendType = c.WGPUBackendType_Undefined, // WGPU picks adapter
        .compatibleSurface = compatible_surface,
    };

    _ = c.wgpuInstanceRequestAdapter(instance, &options, .{
        .nextInChain = null,
        .mode = c.WGPUCallbackMode_AllowProcessEvents,
        .callback = onAdapter,
        .userdata1 = &result,
        .userdata2 = null,
    });

    pump(instance, &result.done) catch return Error.AdapterRequestFailed;
    return result.adapter orelse Error.AdapterRequestFailed;
}

fn requestDevice(instance: c.WGPUInstance, adapter: c.WGPUAdapter) Error!c.WGPUDevice {
    var result: DeviceResult = .{};

    const features = [_]c.WGPUFeatureName{c.WGPUFeatureName_TimestampQuery};

    const desc: c.WGPUDeviceDescriptor = .{
        .nextInChain = null,
        .label = wgpuStr("arda-engine device"),
        .requiredFeatureCount = features.len,
        .requiredFeatures = &features,
        .requiredLimits = null,
        .defaultQueue = .{ .nextInChain = null, .label = wgpuStr("arda-engine queue") },
        .deviceLostCallbackInfo = .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowSpontaneous,
            .callback = onDeviceLost,
            .userdata1 = null,
            .userdata2 = null,
        },
        .uncapturedErrorCallbackInfo = .{
            .nextInChain = null,
            .callback = onUncapturedError,
            .userdata1 = null,
            .userdata2 = null,
        },
    };

    _ = c.wgpuAdapterRequestDevice(adapter, &desc, .{
        .nextInChain = null,
        .mode = c.WGPUCallbackMode_AllowProcessEvents,
        .callback = onDevice,
        .userdata1 = &result,
        .userdata2 = null,
    });

    pump(instance, &result.done) catch return Error.DeviceRequestFailed;
    return result.device orelse Error.DeviceRequestFailed;
}

fn pump(instance: c.WGPUInstance, done: *const bool) error{Timeout}!void {
    var spins: u32 = 0;
    while (!done.*) : (spins += 1) {
        if (spins > 1 << 16) return error.Timeout;
        c.wgpuInstanceProcessEvents(instance);
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Create a WGPU string
fn wgpuStr(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

fn isSrgbFormat(f: c.WGPUTextureFormat) bool {
    return f == c.WGPUTextureFormat_RGBA8UnormSrgb or
        f == c.WGPUTextureFormat_BGRA8UnormSrgb;
}

fn setupLogging() void {
    c.wgpuSetLogCallback(onWgpuLog, null);
    c.wgpuSetLogLevel(c.WGPULogLevel_Warn);
}

// ── Callbacks (C ABI) ───────────────────────────────────────────────────────
//
// Callbacks run on whatever thread wgpu calls them from,
// so should never touch engine state.

fn onAdapter(
    status: c.WGPURequestAdapterStatus,
    adapter: c.WGPUAdapter,
    message: c.WGPUStringView,
    userdata1: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    const result: *AdapterResult = @ptrCast(@alignCast(userdata1.?));

    if (status == c.WGPURequestAdapterStatus_Success) {
        result.adapter = adapter;
    } else if (message.data != null and message.length > 0) {
        std.log.err("requestAdapter failed: {s}", .{message.data[0..message.length]});
    }

    result.done = true;
}

fn onDevice(
    status: c.WGPURequestDeviceStatus,
    device: c.WGPUDevice,
    message: c.WGPUStringView,
    userdata1: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    const result: *DeviceResult = @ptrCast(@alignCast(userdata1.?));

    if (status == c.WGPURequestDeviceStatus_Success) {
        result.device = device;
    } else if (message.data != null and message.length > 0) {
        std.log.err("requestDevice failed: {s}", .{message.data[0..message.length]});
    }

    result.done = true;
}

fn onDeviceLost(
    _: [*c]const c.WGPUDevice,
    reason: c.WGPUDeviceLostReason,
    message: c.WGPUStringView,
    _: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    // Normal shutdown
    if (reason == c.WGPUDeviceLostReason_Destroyed) return;

    if (message.data != null and message.length > 0) {
        std.log.err("WGPU device lost (reason={d}): {s}", .{ reason, message.data[0..message.length] });
    } else {
        std.log.err("WGPU device lost (reason={d})", .{reason});
    }
}

fn onUncapturedError(
    _: [*c]const c.WGPUDevice,
    error_type: c.WGPUErrorType,
    message: c.WGPUStringView,
    _: ?*anyopaque,
    _: ?*anyopaque,
) callconv(.c) void {
    if (message.data != null and message.length > 0) {
        std.log.err("WGPU error type={d}: {s}", .{ error_type, message.data[0..message.length] });
    } else {
        std.log.err("WGPU error type={d}", .{error_type});
    }
}

fn onWgpuLog(
    level: c.WGPULogLevel,
    message: c.WGPUStringView,
    _: ?*anyopaque,
) callconv(.c) void {
    const text = if (message.data != null and message.length > 0)
        message.data[0..message.length]
    else
        "(empty)";

    std.log.info("[wgpu {d}] {s}", .{ level, text });
}

// ── Tests ───────────────────────────────────────────────────────────────────

const testing = std.testing;

test "Gpu.initHeadless brings up a device and queue" {
    // Skip gracefully on machines/CI with no usable GPU rather than failing.
    var gpu = Gpu.initHeadless() catch |e| switch (e) {
        Error.AdapterRequestFailed, Error.DeviceRequestFailed => return error.SkipZigTest,
        else => return e,
    };
    defer gpu.deinit();

    try testing.expect(gpu.device != null);
    try testing.expect(gpu.queue != null);
    try testing.expect(gpu.surface == null); // headless: no swapchain
}
