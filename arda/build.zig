const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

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

    const engine = b.dependency(
        "arda_engine",
        .{
            .target = target,
            .optimize = optimize,
            .include = include_path,
            .lib = lib_path,
        },
    );

    const exe = b.addExecutable(.{
        .name = "arda",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "arda-engine", .module = engine.module("arda-engine") },
            },
        }),
    });

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    const tests = b.addTest(.{
        .root_module = exe.root_module,
    });

    const run_tests = b.addRunArtifact(tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_tests.step);
}
