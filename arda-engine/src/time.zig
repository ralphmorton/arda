const std = @import("std");

pub const Time = struct {
    pub const __system_param_sentinel = .{};

    pub const Real = struct {
        // Total real time elapsed since engine start, in seconds.
        // Monotonic, never reverses, never paused.
        elapsed: f64 = 0,
        // Real time elapsed during the current tick, in seconds.
        // Already clamped to max_frame_dt.
        delta: f64 = 0,
    };

    pub const Virtual = struct {
        // Total virtual (game) time elapsed, in seconds. Advances by
        // real.delta * time_scale when not paused; halts when paused.
        elapsed: f64 = 0,
        // Virtual time elapsed during the current tick, in seconds.
        // 0 when paused.
        delta: f64 = 0,
    };

    pub const Fixed = struct {
        // Total fixed time elapsed, in seconds. Advances by exactly
        // `delta` per fixed iteration; lags virtual.elapsed by up to
        // one full step.
        elapsed: f64 = 0,
        // Constant per-step duration, in seconds. Set from
        // EngineParams.fixed_dt at engine init; never changes after.
        delta: f64 = 1.0 / 60.0,
        // Carry from previous tick — virtual.delta added in, fixed.delta
        // peeled off per iteration. After the fixed loop drains this
        // is < fixed.delta and feeds `alpha`.
        accumulator: f64 = 0,
        // Interpolation factor in [0, 1) for renderers that want to
        // smooth visual transforms between fixed steps. Recomputed
        // after the fixed loop drains. Renderers read it from
        // render_extract / render_submit.
        alpha: f64 = 0,
    };

    real: Real = .{},
    virtual: Virtual = .{},
    fixed: Fixed = .{},

    // User-controllable knobs. Read by the engine on every tick.
    // Mutate via Time.setPaused / Time.setTimeScale from any system
    // holding ResMut(Time); the access mask serialises mutators.
    paused: bool = false,
    time_scale: f64 = 1.0,
    // Wall-clock delta cap, in seconds. The first thing tick() does
    // is min(raw_dt, max_frame_dt). This is what defeats the
    // spiral-of-death after a hitch (debugger pause, long asset
    // load): a 2-second stall produces a max_frame_dt slowdown,
    // not 120 fixed steps.
    max_frame_dt: f64 = 4.0 / 60.0,

    pub fn setPaused(self: *Time, paused: bool) void {
        self.paused = paused;
    }

    pub fn setTimeScale(self: *Time, s: f64) void {
        self.time_scale = s;
    }
};
