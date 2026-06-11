const std = @import("std");
const engine = @import("arda-engine");
const ecs = engine.ecs;
const render = engine.render;
const math = @import("arda-engine").math;
const Engine = engine.Engine;
const Shutdown = engine.Shutdown;
const Time = engine.Time;

const AssetServer = engine.assets.AssetServer;
const Camera = render.Camera;
const DirectionalLight = render.DirectionalLight;
const MeshHandle = render.MeshHandle;
const Transform = render.Transform;
const Vec3 = math.Vec3;

pub fn main(init: std.process.Init) !void {
    var start = ecs.SystemGraph.init(init.gpa);
    defer start.deinit();

    var update = ecs.SystemGraph.init(init.gpa);
    defer update.deinit();

    var shutdown = ecs.SystemGraph.init(init.gpa);
    defer shutdown.deinit();

    start.addSystem("create_scene", createScene);
    update.addSystem("orbit_camera", orbitCamera);
    update.addSystem("close", closeAfterTimeout);

    var arda = try Engine.init(
        init.io,
        init.gpa,
        .{
            .title = "arda",
            .width = 1280,
            .height = 720,
            .render = .{
                .hud_log_interval = 120,
                .exposure = 1.0,
            },
            .phases = .{
                .start = start,
                .pre_update = ecs.SystemGraph.init(init.gpa),
                .fixed_update = ecs.SystemGraph.init(init.gpa),
                .update = update,
                .shutdown = shutdown,
            },
        },
    );

    defer arda.deinit();

    try arda.run();
}

const OrbitCamera = struct {
    radius: f32,
    height: f32,
    speed: f32,
};

fn createScene(commands: *ecs.Commands, assets: *ecs.Res(AssetServer)) void {
    const server = assets.get();

    // Camera, orbiting the origin.
    const cam = commands.spawn();
    commands.insert(cam, Camera, .{});
    commands.insert(cam, Transform, .{ .pos = .init(0, 3, 8) });
    commands.insert(cam, OrbitCamera, .{ .radius = 8.0, .height = 3.0, .speed = 0.4 });

    // Sun.
    const sun = commands.spawn();
    commands.insert(sun, DirectionalLight, .{
        .dir = .init(-0.4, -1.0, -0.25),
        .color = .init(1.0, 0.96, 0.9),
        .intensity = 4.0,
    });

    // Ground plane.
    const ground = commands.spawn();
    commands.insert(ground, Transform, .{ .scale = .init(30, 1, 30) });
    commands.insert(ground, MeshHandle, .{ .mesh = server.load(render.MeshAsset, "proc://plane.mesh") });

    // A cube to anchor the scene.
    const cube = commands.spawn();
    commands.insert(cube, Transform, .{ .pos = .init(0, 0.75, -6), .scale = .init(1.5, 1.5, 1.5) });
    commands.insert(cube, MeshHandle, .{ .mesh = server.load(render.MeshAsset, "proc://cube.mesh") });

    // The R1 oracle: a metallic (rows) x roughness (columns) sphere
    // grid. Read it against any reference glTF PBR viewer: metals
    // mirror the environment at low roughness, dielectrics keep
    // diffuse albedo.
    const grid = 5;
    for (0..grid) |row| {
        for (0..grid) |col| {
            const metallic = @as(f32, @floatFromInt(row)) / (grid - 1);
            const roughness = @as(f32, @floatFromInt(col)) / (grid - 1);

            const mat = server.insert(render.MaterialAsset, .{
                .base_color = .init(0.6, 0.1, 0.1, 1.0),
                .metallic = metallic,
                .roughness = roughness,
            });

            const sphere = commands.spawn();
            commands.insert(sphere, Transform, .{
                .pos = .init(
                    (@as(f32, @floatFromInt(col)) - (grid - 1) / 2.0) * 1.3,
                    0.6 + (@as(f32, @floatFromInt(row))) * 1.3,
                    0,
                ),
            });
            commands.insert(sphere, MeshHandle, .{
                .mesh = server.load(render.MeshAsset, "proc://sphere.mesh"),
                .material = mat,
            });
        }
    }

    // An emissive sphere to feed the bloom chain.
    const beacon_mat = server.insert(render.MaterialAsset, .{
        .base_color = .init(0.1, 0.1, 0.1, 1.0),
        .roughness = 0.4,
        .emissive = .init(8.0, 4.0, 1.5),
    });
    const beacon = commands.spawn();
    commands.insert(beacon, Transform, .{ .pos = .init(5, 1.0, -3) });
    commands.insert(beacon, MeshHandle, .{
        .mesh = server.load(render.MeshAsset, "proc://sphere.mesh"),
        .material = beacon_mat,
    });

    // R3 stress: a thousand colored point lights scattered over the
    // ground. Assignment, not shading, should dominate their cost.
    var rng = std.Random.DefaultPrng.init(7);
    const rand = rng.random();
    for (0..1000) |_| {
        const light = commands.spawn();
        commands.insert(light, Transform, .{ .pos = .init(
            (rand.float(f32) - 0.5) * 28.0,
            0.4 + rand.float(f32) * 1.5,
            (rand.float(f32) - 0.5) * 28.0,
        ) });
        commands.insert(light, render.PointLight, .{
            .color = .init(0.3 + rand.float(f32) * 0.7, 0.3 + rand.float(f32) * 0.7, 0.3 + rand.float(f32) * 0.7),
            .intensity = 3.0,
            .radius = 2.5,
        });
    }
}

fn orbitCamera(
    view: *ecs.View(&.{ ecs.Write(Transform), ecs.Read(OrbitCamera) }),
    time: *ecs.Res(Time),
) void {
    const t: f32 = @floatCast(time.get().virtual.elapsed);
    while (view.next()) |r| {
        const orbit = r.c1;
        const angle = t * orbit.speed;
        r.c0.pos = .init(@cos(angle) * orbit.radius, orbit.height, @sin(angle) * orbit.radius);
        const target = Vec3.init(0, 0.5, 0);
        r.c0.rot = math.Quat.lookRotation(target.sub(r.c0.pos), .init(0, 1, 0));
    }
}

fn closeAfterTimeout(
    time: *ecs.Res(Time),
    shutdown: *ecs.ResMut(Shutdown),
) void {
    if (time.get().real.elapsed < 100.0) return;
    std.debug.print("Exiting (10s elapsed)\n", .{});
    shutdown.get().request();
}
