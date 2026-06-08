const std = @import("std");
const sys = @import("system.zig");
const Access = @import("access.zig").Access;
const Ecs = @import("ecs.zig").Ecs;
const Phase = @import("phase.zig").Phase;
const Read = @import("query.zig").Read;
const View = @import("query.zig").View;
const SystemCtx = @import("schedule.zig").SystemCtx;
const SystemEntry = @import("schedule.zig").SystemEntry;
const SystemId = @import("schedule.zig").SystemId;
const Scheduler = @import("../tasks.zig").Scheduler;
const TypeId = @import("../util/type.zig").TypeId;

// `SystemGraph` describes systems and their dependencies.
// Users add `SystemGraph`s to run within specific engine
// phases. The engine flattens graphs into `SystemEntry`
// slices which are used for phase construction.
pub const SystemGraph = struct {
    const Self = @This();

    allocator: std.mem.Allocator,
    systems: std.ArrayList(SystemSpec),
    children: std.ArrayList(*Self),

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{
            .allocator = allocator,
            .systems = .empty,
            .children = .empty,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.children.items) |c| {
            c.deinit();
            self.allocator.destroy(c);
        }

        self.children.deinit(self.allocator);
        self.systems.deinit(self.allocator);
    }

    // Add a system to this node.
    pub fn addSystem(
        self: *Self,
        comptime name: []const u8,
        f: anytype,
    ) void {
        const spec = SystemSpec{
            .name = name,
            .access = sys.systemAccess(f),
            .register = sys.systemRegistration(f),
            .run = sys.System(f),
        };

        self.systems.append(self.allocator, spec) catch @panic("OOM");
    }

    // Add a child node and return it.
    pub fn addChild(self: *Self) *Self {
        const child = self.allocator.create(Self) catch @panic("OOM");
        child.* = .init(self.allocator);
        self.children.append(self.allocator, child) catch @panic("OOM");

        return child;
    }

    // Compile the graph into a phase.
    pub fn compile(
        self: *const Self,
        io: std.Io,
        allocator: std.mem.Allocator,
        scheduler: *Scheduler,
        ecs: *Ecs,
    ) !Phase {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();

        const arena_allocator = arena.allocator();
        const systems = try arena_allocator.alloc(SystemEntry, self.systemCount());
        const dependencies = try arena_allocator.alloc(SystemId, self.systemCount());
        for (dependencies, 0..) |*d, i| d.* = @intCast(i);

        _ = try self.appendSystems(ecs, systems, dependencies, 0, 0, 0);

        const phase = try Phase.init(
            io,
            allocator,
            scheduler,
            ecs,
            systems,
        );

        return phase;
    }

    fn systemCount(self: *const Self) usize {
        var total: usize = self.systems.items.len;
        for (self.children.items) |c| total += c.systemCount();
        return total;
    }

    fn appendSystems(
        self: *const Self,
        ecs: *Ecs,
        systems: []SystemEntry,
        dependencies: []SystemId,
        parent_lo: usize,
        parent_hi: usize,
        start: usize,
    ) !usize {
        var ix = start;
        const deps = dependencies[parent_lo..parent_hi];

        for (self.systems.items) |*spec| {
            spec.register(ecs);

            systems[ix] = entry(spec, ecs, deps);
            ix += 1;
        }

        // If this node has no systems, use the parent range
        // as the dependency set for child nodes.
        const nonempty = self.systems.items.len > 0;
        const child_lo = if (nonempty) start else parent_lo;
        const child_hi = if (nonempty) ix else parent_hi;

        for (self.children.items) |c| {
            ix = try c.appendSystems(ecs, systems, dependencies, child_lo, child_hi, ix);
        }

        return ix;
    }

    fn entry(
        spec: *const SystemSpec,
        ecs: *Ecs,
        deps: []const SystemId,
    ) SystemEntry {
        return .{
            .name = spec.name,
            .access = spec.access(&ecs.access_bits),
            .dependencies = deps,
            .run = spec.run,
        };
    }
};

pub const SystemSpec = struct {
    name: []const u8,
    access: *const fn (*const std.AutoHashMap(TypeId, u7)) Access,
    register: *const fn (*Ecs) void,
    run: *const fn (SystemCtx) void,
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;
const typeId = @import("../util/type.zig").typeId;

const A = struct { v: u32 };

fn testSystem(_: *View(&[_]type{Read(A)})) void {}
fn noopSystem() void {}

// File-scope counter so a system body (which only sees SystemCtx)
// can report execution back to the run-end-to-end test.
var probe_run_count: u32 = 0;
fn probeRunSystem() void {
    probe_run_count += 1;
}

test "SystemGraph add" {
    var node = SystemGraph.init(testing.allocator);
    defer node.deinit();

    node.addSystem("test1", testSystem);
    node.addSystem("test2", testSystem);

    var child = node.addChild();
    child.addSystem("test3", testSystem);
}

test "SystemGraph compile: empty graph yields just flush" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 1), phase.schedule.systems.len);
    try testing.expectEqualStrings("flush", phase.schedule.systems[0].name);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, phase.schedule.systems[0].dependencies);
}

test "SystemGraph compile: child depends on parent's direct systems" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("a", noopSystem);
    var child = graph.addChild();
    child.addSystem("b", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 3), phase.schedule.systems.len);
    try testing.expectEqualStrings("a", phase.schedule.systems[0].name);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, phase.schedule.systems[0].dependencies);
    try testing.expectEqualStrings("b", phase.schedule.systems[1].name);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{0}, phase.schedule.systems[1].dependencies);
}

test "SystemGraph compile: sibling subtrees are independent" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("a", noopSystem);
    var c1 = graph.addChild();
    c1.addSystem("b", noopSystem);
    var c2 = graph.addChild();
    c2.addSystem("c", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 4), phase.schedule.systems.len);
    // b and c both depend on a alone, never on each other.
    try testing.expectEqualSlices(SystemId, &[_]SystemId{0}, phase.schedule.systems[1].dependencies);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{0}, phase.schedule.systems[2].dependencies);
}

test "SystemGraph compile: multiple systems per node" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("a", noopSystem);
    graph.addSystem("b", noopSystem);
    var child = graph.addChild();
    child.addSystem("c", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 4), phase.schedule.systems.len);
    // c depends on every direct system of its parent.
    try testing.expectEqualSlices(SystemId, &[_]SystemId{ 0, 1 }, phase.schedule.systems[2].dependencies);
}

test "SystemGraph compile: empty intermediate node passes parent range" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("a", noopSystem);
    var empty = graph.addChild();
    var leaf = empty.addChild();
    leaf.addSystem("b", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    // The empty node contributes no entry; only `a` and `b` (+ flush).
    try testing.expectEqual(@as(usize, 3), phase.schedule.systems.len);
    try testing.expectEqualStrings("a", phase.schedule.systems[0].name);
    try testing.expectEqualStrings("b", phase.schedule.systems[1].name);
    // `b` reaches `a` transparently through the empty node.
    try testing.expectEqualSlices(SystemId, &[_]SystemId{0}, phase.schedule.systems[1].dependencies);
}

test "SystemGraph compile: chained empty nodes pass through" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("a", noopSystem);
    var e1 = graph.addChild();
    var e2 = e1.addChild();
    var leaf = e2.addChild();
    leaf.addSystem("b", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 3), phase.schedule.systems.len);
    try testing.expectEqualSlices(SystemId, &[_]SystemId{0}, phase.schedule.systems[1].dependencies);
}

test "SystemGraph compile: empty root with non-empty child" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    var child = graph.addChild();
    child.addSystem("a", noopSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expectEqual(@as(usize, 2), phase.schedule.systems.len);
    try testing.expectEqualStrings("a", phase.schedule.systems[0].name);
    // No ancestors with systems - `a` has empty deps.
    try testing.expectEqualSlices(SystemId, &[_]SystemId{}, phase.schedule.systems[0].dependencies);
}

test "SystemGraph compile: auto-registers components used by views" {
    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("uses_a", testSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    try testing.expect(!ecs.access_bits.contains(typeId(A)));

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    try testing.expect(ecs.access_bits.contains(typeId(A)));
}

test "SystemGraph run: compiled phase executes systems" {
    probe_run_count = 0;

    var graph = SystemGraph.init(testing.allocator);
    defer graph.deinit();
    graph.addSystem("probe", probeRunSystem);

    var ecs = try Ecs.init(testing.io, testing.allocator, 8);
    defer ecs.deinit();
    const s = try Scheduler.init(testing.allocator, testing.io);
    defer s.deinit();

    var phase = try graph.compile(testing.io, testing.allocator, s, &ecs);
    defer phase.deinit();

    phase.run();
    try testing.expectEqual(@as(u32, 1), probe_run_count);
    phase.run();
    try testing.expectEqual(@as(u32, 2), probe_run_count);
}
