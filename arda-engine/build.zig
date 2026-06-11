const std = @import("std");

const PrefixKind = enum { sdl3, wgpu };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // On MacOS, with SDL3 and wgpu-native installed via homebrew,
    // neither are included system includes or libs. These options
    // allow specification of an include path and a lib path to
    // include during build.
    const include_path = b.option(
        []const u8,
        "include",
        "Extra includes",
    );

    const lib_path = b.option(
        []const u8,
        "lib",
        "Extra libs",
    );

    //
    // C headers, with specified include path (if any)
    //

    const trans_c = b.addTranslateC(.{
        .root_source_file = b.path("c.h"),
        .target = target,
        .optimize = optimize,
    });
    if (include_path) |p| trans_c.addSystemIncludePath(.{ .cwd_relative = p });

    //
    // The engine itself, with specified library path (if any)
    //

    const engine = b.addModule("arda-engine", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "c", .module = trans_c.createModule() },
        },
    });
    if (lib_path) |p| engine.addLibraryPath(.{ .cwd_relative = p });
    if (include_path) |p| engine.addSystemIncludePath(.{ .cwd_relative = p });

    engine.addCSourceFile(.{ .file = b.path("src/c/impl.c") });
    engine.linkSystemLibrary("SDL3", .{});
    engine.linkSystemLibrary("wgpu_native", .{});

    //
    // The tests module
    //

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "c", .module = trans_c.createModule() },
        },
    });
    if (lib_path) |p| tests_mod.addLibraryPath(.{ .cwd_relative = p });
    if (include_path) |p| tests_mod.addSystemIncludePath(.{ .cwd_relative = p });

    tests_mod.addCSourceFile(.{ .file = b.path("src/c/impl.c") });
    tests_mod.linkSystemLibrary("SDL3", .{});
    tests_mod.linkSystemLibrary("wgpu_native", .{});

    // Tests

    const tests = b.addTest(.{
        .root_module = tests_mod,
    });

    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run engine unit tests");
    test_step.dependOn(&run_tests.step);
}
