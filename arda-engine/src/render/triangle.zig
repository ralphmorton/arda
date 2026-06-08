const std = @import("std");
const c = @import("c");
const gpu_mod = @import("gpu.zig");

const Gpu = gpu_mod.Gpu;
const Error = gpu_mod.Error;

fn wgpuStr(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

const triangle_wgsl =
    \\@vertex
    \\fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    \\    var positions = array<vec2<f32>, 3>(
    \\        vec2<f32>(0.0, 0.5),
    \\        vec2<f32>(-0.5, -0.5),
    \\        vec2<f32>(0.5, -0.5)
    \\    );
    \\    return vec4<f32>(positions[vid], 0.0, 1.0);
    \\}
    \\
    \\@fragment
    \\fn fs_main() -> @location(0) vec4<f32> {
    \\    return vec4<f32>(0.5, 0.8, 0.3, 1.0);
    \\}
;

pub const Triangle = struct {
    const Self = @This();

    pipeline: c.WGPURenderPipeline,

    pub fn init(gpu: *Gpu, format: c.WGPUTextureFormat) Error!Self {
        var wgsl: c.WGPUShaderSourceWGSL = .{
            .chain = .{ .next = null, .sType = c.WGPUSType_ShaderSourceWGSL },
            .code = wgpuStr(triangle_wgsl),
        };

        const shader_desc: c.WGPUShaderModuleDescriptor = .{
            .nextInChain = @ptrCast(&wgsl.chain),
            .label = wgpuStr("triangle shader"),
        };

        const shader = c.wgpuDeviceCreateShaderModule(gpu.device, &shader_desc) orelse {
            return Error.ShaderModuleCreateFailed;
        };
        defer c.wgpuShaderModuleRelease(shader);

        var color_target: c.WGPUColorTargetState = .{
            .nextInChain = null,
            .format = format,
            .blend = null,
            .writeMask = c.WGPUColorWriteMask_All,
        };

        var fragment: c.WGPUFragmentState = .{
            .nextInChain = null,
            .module = shader,
            .entryPoint = wgpuStr("fs_main"),
            .constantCount = 0,
            .constants = null,
            .targetCount = 1,
            .targets = @ptrCast(&color_target),
        };

        const pipeline_desc: c.WGPURenderPipelineDescriptor = .{
            .nextInChain = null,
            .label = wgpuStr("triangle pipeline"),
            .layout = null,
            .vertex = .{
                .nextInChain = null,
                .module = shader,
                .entryPoint = wgpuStr("vs_main"),
                .constantCount = 0,
                .constants = null,
                .bufferCount = 0,
                .buffers = null,
            },
            .primitive = .{
                .nextInChain = null,
                .topology = c.WGPUPrimitiveTopology_TriangleList,
                .stripIndexFormat = c.WGPUIndexFormat_Undefined,
                .frontFace = c.WGPUFrontFace_CCW,
                .cullMode = c.WGPUCullMode_None,
                .unclippedDepth = 0,
            },
            .depthStencil = null,
            .multisample = .{
                .nextInChain = null,
                .count = 1,
                .mask = 0xFFFFFFFF,
                .alphaToCoverageEnabled = 0,
            },
            .fragment = &fragment,
        };

        const pipeline = c.wgpuDeviceCreateRenderPipeline(gpu.device, &pipeline_desc) orelse {
            return Error.PipelineCreateFailed;
        };

        return .{ .pipeline = pipeline };
    }

    pub fn deinit(self: *Self) void {
        c.wgpuRenderPipelineRelease(self.pipeline);
        self.* = undefined;
    }

    pub fn render(self: *Self, gpu: *Gpu) Error!void {
        const surface = (gpu.surface orelse return).surface;

        var surface_tex: c.WGPUSurfaceTexture = undefined;
        c.wgpuSurfaceGetCurrentTexture(surface, &surface_tex);

        switch (surface_tex.status) {
            c.WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal,
            c.WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal,
            => {},
            c.WGPUSurfaceGetCurrentTextureStatus_Timeout,
            c.WGPUSurfaceGetCurrentTextureStatus_Occluded,
            => {
                if (surface_tex.texture != null) c.wgpuTextureRelease(surface_tex.texture);
                return;
            },
            c.WGPUSurfaceGetCurrentTextureStatus_Outdated,
            c.WGPUSurfaceGetCurrentTextureStatus_Lost,
            => {
                if (surface_tex.texture != null) c.wgpuTextureRelease(surface_tex.texture);
                resizeToWindow(gpu);
                return;
            },
            else => {
                std.log.err("surfaceGetCurrentTexture status={d}", .{surface_tex.status});
                return Error.SurfaceTextureFailed;
            },
        }
        defer c.wgpuTextureRelease(surface_tex.texture);

        const view_desc: c.WGPUTextureViewDescriptor = .{
            .nextInChain = null,
            .label = wgpuStr("frame view"),
            .format = gpu.surface_format,
            .dimension = c.WGPUTextureViewDimension_2D,
            .baseMipLevel = 0,
            .mipLevelCount = 1,
            .baseArrayLayer = 0,
            .arrayLayerCount = 1,
            .aspect = c.WGPUTextureAspect_All,
            .usage = c.WGPUTextureUsage_RenderAttachment,
        };

        const view = c.wgpuTextureCreateView(surface_tex.texture, &view_desc) orelse {
            return Error.SurfaceTextureFailed;
        };
        defer c.wgpuTextureViewRelease(view);

        const encoder = c.wgpuDeviceCreateCommandEncoder(gpu.device, &.{
            .nextInChain = null,
            .label = wgpuStr("frame encoder"),
        });
        defer c.wgpuCommandEncoderRelease(encoder);

        var color_attach: c.WGPURenderPassColorAttachment = .{
            .nextInChain = null,
            .view = view,
            .depthSlice = c.WGPU_DEPTH_SLICE_UNDEFINED,
            .resolveTarget = null,
            .loadOp = c.WGPULoadOp_Clear,
            .storeOp = c.WGPUStoreOp_Store,
            .clearValue = .{ .r = 0.05, .g = 0.05, .b = 0.08, .a = 1.0 },
        };

        const pass = c.wgpuCommandEncoderBeginRenderPass(encoder, &.{
            .nextInChain = null,
            .label = wgpuStr("frame pass"),
            .colorAttachmentCount = 1,
            .colorAttachments = @ptrCast(&color_attach),
            .depthStencilAttachment = null,
            .occlusionQuerySet = null,
            .timestampWrites = null,
        });

        c.wgpuRenderPassEncoderSetPipeline(pass, self.pipeline);
        c.wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
        c.wgpuRenderPassEncoderEnd(pass);
        c.wgpuRenderPassEncoderRelease(pass);

        const cmd = c.wgpuCommandEncoderFinish(encoder, &.{
            .nextInChain = null,
            .label = wgpuStr("frame cmd"),
        });
        defer c.wgpuCommandBufferRelease(cmd);

        const cmds = [_]c.WGPUCommandBuffer{cmd};
        c.wgpuQueueSubmit(gpu.queue, cmds.len, &cmds);
        _ = c.wgpuSurfacePresent(surface);
    }

    fn resizeToWindow(gpu: *Gpu) void {
        const window = gpu.sdl_window orelse return;
        var pw: c_int = 0;
        var ph: c_int = 0;
        _ = c.SDL_GetWindowSizeInPixels(window, &pw, &ph);
        gpu.reconfigure(@intCast(pw), @intCast(ph));
    }
};
