const std = @import("std");
const ecs = @import("arda-engine").ecs;
const Engine = @import("arda-engine").Engine;
const Shutdown = @import("arda-engine").Shutdown;
const Time = @import("arda-engine").Time;

pub fn main(init: std.process.Init) !void {
    var start = ecs.SystemGraph.init(init.gpa);
    defer start.deinit();

    var update = ecs.SystemGraph.init(init.gpa);
    defer update.deinit();

    var shutdown = ecs.SystemGraph.init(init.gpa);
    defer shutdown.deinit();

    start.addSystem("create", createThing);
    update.addSystem("increment", incrementThing);
    update.addSystem("print", print);
    update.addSystem("close", closeAfter10secs);

    var arda = try Engine.init(
        init.io,
        init.gpa,
        .{
            .title = "arda",
            .width = 1280,
            .height = 720,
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

const Thing = struct { value: u32 };

fn createThing(commands: *ecs.Commands) void {
    const e = commands.spawn();
    commands.insert(e, Thing, Thing{ .value = 123 });
}

fn incrementThing(view: *ecs.View(&[_]type{ecs.Write(Thing)})) void {
    while (view.next()) |r| r.c0.value += 1;
}

fn print(
    view: *ecs.View(&[_]type{ecs.Read(Thing)}),
    time: *ecs.Res(Time),
) void {
    std.debug.print("{d}\n", .{time.get().real.delta});
    while (view.next()) |r| std.debug.print("{d}\n", .{r.c0.value});
    std.debug.print("=====\n", .{});
}

fn closeAfter10secs(
    time: *ecs.Res(Time),
    shutdown: *ecs.ResMut(Shutdown),
) void {
    if (time.get().real.elapsed < 10.0) return;
    std.debug.print("Exiting (10s elapsed)\n", .{});
    shutdown.get().request();
}
