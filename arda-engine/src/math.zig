const std = @import("std");

pub const Vec2 = extern struct {
    const Self = @This();

    x: f32,
    y: f32,

    pub fn init(x: f32, y: f32) Self {
        return .{ .x = x, .y = y };
    }

    pub fn dot(a: Self, b: Self) f32 {
        return (a.x * b.x) + (a.y * b.y);
    }

    pub fn len(self: Self) f32 {
        return @sqrt(self.dot(self));
    }

    pub fn normalize(self: Self) Self {
        const l = self.len();
        return .init(self.x / l, self.y / l);
    }
};

pub const Vec3 = extern struct {
    const Self = @This();

    x: f32,
    y: f32,
    z: f32,

    pub fn init(x: f32, y: f32, z: f32) Self {
        return .{ .x = x, .y = y, .z = z };
    }

    pub fn splat(v: f32) Self {
        return .init(v, v, v);
    }

    pub fn dot(a: Self, b: Self) f32 {
        return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
    }

    pub fn add(a: Self, b: Self) Self {
        return .init(a.x + b.x, a.y + b.y, a.z + b.z);
    }

    pub fn sub(a: Self, b: Self) Self {
        return .init(a.x - b.x, a.y - b.y, a.z - b.z);
    }

    pub fn scale(a: Self, s: f32) Self {
        return .init(a.x * s, a.y * s, a.z * s);
    }

    pub fn neg(a: Self) Self {
        return .init(-a.x, -a.y, -a.z);
    }

    pub fn lerp(a: Self, b: Self, t: f32) Self {
        return a.add(b.sub(a).scale(t));
    }

    pub fn min(a: Self, b: Self) Self {
        return .init(@min(a.x, b.x), @min(a.y, b.y), @min(a.z, b.z));
    }

    pub fn max(a: Self, b: Self) Self {
        return .init(@max(a.x, b.x), @max(a.y, b.y), @max(a.z, b.z));
    }

    pub fn cross(a: Self, b: Self) Self {
        return .init(
            (a.y * b.z) - (a.z * b.y),
            (a.z * b.x) - (a.x * b.z),
            (a.x * b.y) - (a.y * b.x),
        );
    }

    pub fn len(self: Self) f32 {
        return @sqrt(self.dot(self));
    }

    pub fn normalize(self: Self) Self {
        const l = self.len();
        return .init(self.x / l, self.y / l, self.z / l);
    }
};

pub const Vec4 = extern struct {
    const Self = @This();

    x: f32,
    y: f32,
    z: f32,
    w: f32,

    pub fn init(x: f32, y: f32, z: f32, w: f32) Self {
        return .{ .x = x, .y = y, .z = z, .w = w };
    }

    pub fn dot(a: Self, b: Self) f32 {
        return (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
    }

    pub fn len(self: Self) f32 {
        return @sqrt(self.dot(self));
    }

    pub fn normalize(self: Self) Self {
        const l = self.len();
        return .init(self.x / l, self.y / l, self.z / l, self.w / l);
    }
};

pub const Quat = extern struct {
    const Self = @This();

    x: f32,
    y: f32,
    z: f32,
    w: f32,

    pub fn init(x: f32, y: f32, z: f32, w: f32) Self {
        return .{ .x = x, .y = y, .z = z, .w = w };
    }

    pub fn identity() Self {
        return .init(0, 0, 0, 1);
    }

    // Unit quaternion for a rotation of `angle` radians about `axis`.
    pub fn fromAxisAngle(axis: Vec3, angle: f32) Self {
        const half = angle * 0.5;
        const s = @sin(half);
        const a = axis.normalize();
        return .init(a.x * s, a.y * s, a.z * s, @cos(half));
    }

    pub fn dot(a: Self, b: Self) f32 {
        return (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
    }

    // Hamilton product: the rotation `a` applied after `b`.
    pub fn mul(a: Self, b: Self) Self {
        return .init(
            (a.w * b.x) + (a.x * b.w) + (a.y * b.z) - (a.z * b.y),
            (a.w * b.y) - (a.x * b.z) + (a.y * b.w) + (a.z * b.x),
            (a.w * b.z) + (a.x * b.y) - (a.y * b.x) + (a.z * b.w),
            (a.w * b.w) - (a.x * b.x) - (a.y * b.y) - (a.z * b.z),
        );
    }

    pub fn normalize(q: Self) Self {
        const l = @sqrt(q.dot(q));
        return .init(q.x / l, q.y / l, q.z / l, q.w / l);
    }

    // Normalized lerp, shortest-path.
    pub fn nlerp(a: Self, b: Self, t: f32) Self {
        const bs = if (a.dot(b) < 0.0) Self.init(-b.x, -b.y, -b.z, -b.w) else b;
        return Self.init(
            a.x + (bs.x - a.x) * t,
            a.y + (bs.y - a.y) * t,
            a.z + (bs.z - a.z) * t,
            a.w + (bs.w - a.w) * t,
        ).normalize();
    }

    // Rotation that orients -Z along `forward` with +Y near `up`
    // (the camera convention: forward is where the camera looks).
    pub fn lookRotation(forward: Vec3, up: Vec3) Self {
        const z = forward.neg().normalize();
        const x = up.cross(z).normalize();
        const y = z.cross(x);
        return fromBasis(x, y, z);
    }

    // Quaternion from an orthonormal basis given as the columns of
    // a rotation matrix (Shepperd's method). With columns x, y, z
    // the matrix entry m[row][col] reads: m00=x.x m01=y.x m02=z.x,
    // m10=x.y m11=y.y m12=z.y, m20=x.z m21=y.z m22=z.z.
    pub fn fromBasis(x: Vec3, y: Vec3, z: Vec3) Self {
        const trace = x.x + y.y + z.z;

        if (trace > 0) {
            const s = 2.0 * @sqrt(trace + 1.0);
            return .init((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, s / 4.0);
        } else if (x.x > y.y and x.x > z.z) {
            const s = 2.0 * @sqrt(1.0 + x.x - y.y - z.z);
            return .init(s / 4.0, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s);
        } else if (y.y > z.z) {
            const s = 2.0 * @sqrt(1.0 + y.y - x.x - z.z);
            return .init((y.x + x.y) / s, s / 4.0, (z.y + y.z) / s, (z.x - x.z) / s);
        } else {
            const s = 2.0 * @sqrt(1.0 + z.z - x.x - y.y);
            return .init((z.x + x.z) / s, (z.y + y.z) / s, s / 4.0, (x.y - y.x) / s);
        }
    }

    // Rotation matrix for this quaternion. Column-major,
    // assumes unit quaternion.
    pub fn toMat4(q: Self) Mat4 {
        const x = q.x;
        const y = q.y;
        const z = q.z;
        const w = q.w;
        const xx = x * x;
        const yy = y * y;
        const zz = z * z;
        const xy = x * y;
        const xz = x * z;
        const yz = y * z;
        const wx = w * x;
        const wy = w * y;
        const wz = w * z;
        return .{ .c = .{
            .init(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0),
            .init(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0),
            .init(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0),
            .init(0, 0, 0, 1),
        } };
    }
};

// Column-major: `c[k]` is column k. Right-handed, column-vector
// convention (clip = M * v). This matches WGSL's matrix memory
// layout, so matrices upload to uniform/storage buffers without
// a transpose.
pub const Mat4 = extern struct {
    const Self = @This();

    c: [4]Vec4,

    pub fn zero() Self {
        return .{ .c = .{
            .init(0, 0, 0, 0),
            .init(0, 0, 0, 0),
            .init(0, 0, 0, 0),
            .init(0, 0, 0, 0),
        } };
    }

    pub fn identity() Self {
        return .{ .c = .{
            .init(1, 0, 0, 0),
            .init(0, 1, 0, 0),
            .init(0, 0, 1, 0),
            .init(0, 0, 0, 1),
        } };
    }

    pub fn mulVec4(m: Self, v: Vec4) Vec4 {
        return .init(
            (m.c[0].x * v.x) + (m.c[1].x * v.y) + (m.c[2].x * v.z) + (m.c[3].x * v.w),
            (m.c[0].y * v.x) + (m.c[1].y * v.y) + (m.c[2].y * v.z) + (m.c[3].y * v.w),
            (m.c[0].z * v.x) + (m.c[1].z * v.y) + (m.c[2].z * v.z) + (m.c[3].z * v.w),
            (m.c[0].w * v.x) + (m.c[1].w * v.y) + (m.c[2].w * v.z) + (m.c[3].w * v.w),
        );
    }

    pub fn mul(a: Self, b: Self) Self {
        return .{ .c = .{
            a.mulVec4(b.c[0]),
            a.mulVec4(b.c[1]),
            a.mulVec4(b.c[2]),
            a.mulVec4(b.c[3]),
        } };
    }

    pub fn transpose(m: Self) Self {
        return .{ .c = .{
            .init(m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x),
            .init(m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y),
            .init(m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z),
            .init(m.c[0].w, m.c[1].w, m.c[2].w, m.c[3].w),
        } };
    }

    // Model matrix T * R * S from a Transform's parts.
    pub fn fromTRS(t: Vec3, r: Quat, s: Vec3) Self {
        const rm = r.toMat4();
        return .{ .c = .{
            .init(rm.c[0].x * s.x, rm.c[0].y * s.x, rm.c[0].z * s.x, 0),
            .init(rm.c[1].x * s.y, rm.c[1].y * s.y, rm.c[1].z * s.y, 0),
            .init(rm.c[2].x * s.z, rm.c[2].y * s.z, rm.c[2].z * s.z, 0),
            .init(t.x, t.y, t.z, 1),
        } };
    }

    // World-space view matrix looking from `eye` toward `target`.
    // RH: the camera looks down -Z in view space.
    pub fn lookAtRH(eye: Vec3, target: Vec3, up: Vec3) Self {
        const f = target.sub(eye).normalize();
        const s = f.cross(up).normalize();
        const u = s.cross(f);
        return .{ .c = .{
            .init(s.x, u.x, -f.x, 0),
            .init(s.y, u.y, -f.y, 0),
            .init(s.z, u.z, -f.z, 0),
            .init(-s.dot(eye), -u.dot(eye), f.dot(eye), 1),
        } };
    }

    // RH, WebGPU clip depth [0,1], reverse-Z (near -> 1, far -> 0), infinite
    // far plane. See renderer-implementation-r0.html, decision 3.4.
    pub fn perspectiveReverseZ(fov_y: f32, aspect: f32, near: f32) Self {
        const f = 1.0 / @tan(fov_y * 0.5);
        var m = Self.zero();
        m.c[0].x = f / aspect;
        m.c[1].y = f;
        m.c[2].w = -1.0;
        m.c[3].z = near;
        return m;
    }

    // RH orthographic projection, WebGPU clip depth [0,1], reverse-Z
    // (near plane -> 1, far plane -> 0) to match the perspective
    // convention. Used for directional-light cascades.
    pub fn orthoReverseZ(l: f32, r: f32, b: f32, t: f32, near: f32, far: f32) Self {
        var m = Self.zero();
        m.c[0].x = 2.0 / (r - l);
        m.c[1].y = 2.0 / (t - b);
        m.c[2].z = 1.0 / (far - near);
        m.c[3].x = -(r + l) / (r - l);
        m.c[3].y = -(t + b) / (t - b);
        m.c[3].z = far / (far - near);
        m.c[3].w = 1.0;
        return m;
    }

    // Transform a point (w=1) and divide through by w. Used for
    // unprojecting NDC corners via an inverse view-projection.
    pub fn mulPoint(m: Self, p: Vec3) Vec3 {
        const v = m.mulVec4(.init(p.x, p.y, p.z, 1.0));
        return .init(v.x / v.w, v.y / v.w, v.z / v.w);
    }

    // Transform a direction (w=0), no perspective divide.
    pub fn mulDir(m: Self, d: Vec3) Vec3 {
        const v = m.mulVec4(.init(d.x, d.y, d.z, 0.0));
        return .init(v.x, v.y, v.z);
    }

    // Inverse-transpose of the upper-left 3x3, returned as a Mat4 (the GPU
    // `normal_mat`). The columns are the adjugate cross-products over det,
    // which equals inverse-transpose and is correct under non-uniform scale.
    pub fn normalMatrix(m: Self) Self {
        const a = Vec3.init(m.c[0].x, m.c[0].y, m.c[0].z);
        const b = Vec3.init(m.c[1].x, m.c[1].y, m.c[1].z);
        const cc = Vec3.init(m.c[2].x, m.c[2].y, m.c[2].z);
        const bc = b.cross(cc);
        const ca = cc.cross(a);
        const ab = a.cross(b);
        const idet = 1.0 / a.dot(bc);
        return .{ .c = .{
            .init(bc.x * idet, bc.y * idet, bc.z * idet, 0),
            .init(ca.x * idet, ca.y * idet, ca.z * idet, 0),
            .init(ab.x * idet, ab.y * idet, ab.z * idet, 0),
            .init(0, 0, 0, 1),
        } };
    }

    // General 4x4 inverse (cofactor method). Precondition: non-singular; a
    // zero determinant yields inf/nan per the engine's hot-path policy.
    pub fn inverse(m: Self) Self {
        const a = [16]f32{
            m.c[0].x, m.c[0].y, m.c[0].z, m.c[0].w,
            m.c[1].x, m.c[1].y, m.c[1].z, m.c[1].w,
            m.c[2].x, m.c[2].y, m.c[2].z, m.c[2].w,
            m.c[3].x, m.c[3].y, m.c[3].z, m.c[3].w,
        };
        var inv: [16]f32 = undefined;
        inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
        inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
        inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
        inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
        inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
        inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
        inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
        inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
        inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
        inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
        inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
        inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
        inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
        inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
        inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
        inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
        const idet = 1.0 / (a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12]);
        var out: Self = undefined;
        inline for (0..4) |col| {
            out.c[col] = .init(
                inv[col * 4 + 0] * idet,
                inv[col * 4 + 1] * idet,
                inv[col * 4 + 2] * idet,
                inv[col * 4 + 3] * idet,
            );
        }
        return out;
    }
};

// ---- Tests ----------------------------------------------------------------

const testing = std.testing;

fn expectVec4(exp: Vec4, act: Vec4, eps: f32) !void {
    try testing.expectApproxEqAbs(exp.x, act.x, eps);
    try testing.expectApproxEqAbs(exp.y, act.y, eps);
    try testing.expectApproxEqAbs(exp.z, act.z, eps);
    try testing.expectApproxEqAbs(exp.w, act.w, eps);
}

fn expectIdentity(m: Mat4, eps: f32) !void {
    try expectVec4(Vec4.init(1, 0, 0, 0), m.c[0], eps);
    try expectVec4(Vec4.init(0, 1, 0, 0), m.c[1], eps);
    try expectVec4(Vec4.init(0, 0, 1, 0), m.c[2], eps);
    try expectVec4(Vec4.init(0, 0, 0, 1), m.c[3], eps);
}

test "Mat4.mulVec4: identity is a no-op" {
    const v = Vec4.init(1, 2, 3, 1);
    try expectVec4(v, Mat4.identity().mulVec4(v), 1e-6);
}

test "Mat4.mul: identity is neutral on both sides" {
    const m = Mat4.fromTRS(Vec3.init(1, 2, 3), Quat.fromAxisAngle(Vec3.init(0, 1, 0), 0.5), Vec3.init(2, 1, 1));
    try expectVec4(m.c[3], m.mul(Mat4.identity()).c[3], 1e-6);
    try expectVec4(m.c[0], Mat4.identity().mul(m).c[0], 1e-6);
}

test "Mat4.inverse: M * inverse(M) == I" {
    const m = Mat4.fromTRS(
        Vec3.init(1, 2, 3),
        Quat.fromAxisAngle(Vec3.init(0, 1, 0), 0.7),
        Vec3.init(1.5, 2.0, 0.5),
    );
    try expectIdentity(m.mul(m.inverse()), 1e-5);
}

test "Mat4.perspectiveReverseZ: near -> 1, far -> 0" {
    const p = Mat4.perspectiveReverseZ(1.2, 16.0 / 9.0, 0.1);
    const near_clip = p.mulVec4(Vec4.init(0, 0, -0.1, 1));
    try testing.expectApproxEqAbs(@as(f32, 1.0), near_clip.z / near_clip.w, 1e-5);
    const far_clip = p.mulVec4(Vec4.init(0, 0, -10000.0, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.0), far_clip.z / far_clip.w, 1e-3);
}

test "Mat4.lookAtRH: eye maps to the view-space origin" {
    const eye = Vec3.init(2, 3, 5);
    const view = Mat4.lookAtRH(eye, Vec3.init(0, 0, 0), Vec3.init(0, 1, 0));
    try expectVec4(Vec4.init(0, 0, 0, 1), view.mulVec4(Vec4.init(eye.x, eye.y, eye.z, 1)), 1e-5);
}

test "Quat.lookRotation: forward -Z is identity" {
    const q = Quat.lookRotation(Vec3.init(0, 0, -1), Vec3.init(0, 1, 0));
    try testing.expectApproxEqAbs(@as(f32, 1.0), @abs(q.w), 1e-5);
}

test "Quat.lookRotation: camera local -Z maps onto the forward dir" {
    const fwd = Vec3.init(1, -0.5, 2).normalize();
    const q = Quat.lookRotation(fwd, Vec3.init(0, 1, 0));
    const m = q.toMat4();
    // Local -Z transformed into world space must equal `fwd`.
    const out = m.mulVec4(Vec4.init(0, 0, -1, 0));
    try testing.expectApproxEqAbs(fwd.x, out.x, 1e-5);
    try testing.expectApproxEqAbs(fwd.y, out.y, 1e-5);
    try testing.expectApproxEqAbs(fwd.z, out.z, 1e-5);
    // And the rotation matches lookAtRH's inverse rotation.
    const view = Mat4.lookAtRH(Vec3.init(0, 0, 0), fwd, Vec3.init(0, 1, 0));
    const world = view.inverse();
    try testing.expectApproxEqAbs(world.c[0].x, m.c[0].x, 1e-4);
    try testing.expectApproxEqAbs(world.c[2].y, m.c[2].y, 1e-4);
}

test "Quat.fromAxisAngle: 90deg about Z maps +X to +Y" {
    const q = Quat.fromAxisAngle(Vec3.init(0, 0, 1), std.math.pi / 2.0);
    const r = q.toMat4().mulVec4(Vec4.init(1, 0, 0, 0));
    try expectVec4(Vec4.init(0, 1, 0, 0), r, 1e-6);
}

test "Mat4.fromTRS: translation and scale" {
    const m = Mat4.fromTRS(Vec3.init(5, 6, 7), Quat.identity(), Vec3.init(2, 3, 4));
    try expectVec4(Vec4.init(5, 6, 7, 1), m.mulVec4(Vec4.init(0, 0, 0, 1)), 1e-6);
    try expectVec4(Vec4.init(2, 3, 4, 0), m.mulVec4(Vec4.init(1, 1, 1, 0)), 1e-6);
}

test "Mat4.orthoReverseZ: near -> 1, far -> 0, centre -> origin" {
    const p = Mat4.orthoReverseZ(-10, 10, -5, 5, 1.0, 100.0);
    // RH view space: the camera looks down -Z, so the near plane is z=-1.
    const near_clip = p.mulVec4(Vec4.init(0, 0, -1.0, 1));
    try testing.expectApproxEqAbs(@as(f32, 1.0), near_clip.z, 1e-6);
    const far_clip = p.mulVec4(Vec4.init(0, 0, -100.0, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.0), far_clip.z, 1e-6);
    const corner = p.mulVec4(Vec4.init(10, 5, -1.0, 1));
    try testing.expectApproxEqAbs(@as(f32, 1.0), corner.x, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), corner.y, 1e-6);
}

test "Mat4.mulPoint: unprojects NDC corners through an inverse view-proj" {
    const view = Mat4.lookAtRH(Vec3.init(0, 0, 5), Vec3.init(0, 0, 0), Vec3.init(0, 1, 0));
    const proj = Mat4.perspectiveReverseZ(std.math.pi / 2.0, 1.0, 0.5);
    const inv_vp = proj.mul(view).inverse();
    // NDC z=1 is the near plane under reverse-Z; the centre of the near
    // plane sits `near` in front of the eye along -Z (i.e. world z=4.5).
    const p = inv_vp.mulPoint(Vec3.init(0, 0, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.0), p.x, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), p.y, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 4.5), p.z, 1e-4);
}

test "Vec3 helpers: add/scale/lerp/min/max" {
    const a = Vec3.init(1, 2, 3);
    const b = Vec3.init(5, 4, 3);
    const s = a.add(b.scale(2.0));
    try testing.expectApproxEqAbs(@as(f32, 11), s.x, 1e-6);
    const l = a.lerp(b, 0.5);
    try testing.expectApproxEqAbs(@as(f32, 3), l.x, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3), l.y, 1e-6);
    const mn = a.min(b);
    const mx = a.max(b);
    try testing.expectApproxEqAbs(@as(f32, 1), mn.x, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5), mx.x, 1e-6);
}

test "Mat4.normalMatrix: inverts non-uniform scale on normals" {
    const m = Mat4.fromTRS(Vec3.init(0, 0, 0), Quat.identity(), Vec3.init(2, 1, 1));
    const n = m.normalMatrix().mulVec4(Vec4.init(1, 0, 0, 0));
    try testing.expectApproxEqAbs(@as(f32, 0.5), n.x, 1e-6);
}
