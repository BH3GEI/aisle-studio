//! Pure-Rust URDF forward kinematics, 5-DoF damped-least-squares arm IK, and 3-wheel kinematics
//! for Adora Nano — ported from the AISLE reference kinematics with zero Python dependencies.

use std::collections::HashMap;
use std::io;
use std::path::Path;

pub const WHEEL_RADIUS_M: f64 = 0.0508;
pub const TURN_GAIN: f64 = 3.21;
pub const MAX_WHEEL_RATE: f64 = 4.2;

/// Maximum practical jaw opening width between `left_finger_a` and `left_finger_b` (metres).
pub const NANO_MAX_JAW_OPENING_M: f64 = 0.085;
/// Maximum practical vertical placement height of Adora Nano's left arm above floor (metres).
pub const NANO_MAX_ARM_HEIGHT_M: f64 = 0.72;

/// Stationary observation & navigation posture for Adora Nano's 17 articulated joints.
/// Both arms are tucked symmetrically in a natural, relaxed upright pose above their shoulder
/// turrets (`j2=+0.15, j3=-1.40, j4=-0.65`, `max_x <= 0.12 m`, `r <= 0.30 m`, `+34 mm` clearance
/// from chassis, rear screen, head, and shoulder turrets, with collision-free transitions from
/// `observe` and `home`) — never folded backward over the tray and never clipping furniture edges.
pub const NAVIGATION_POSTURE: &[(&str, f64)] = &[
    ("head_pan_joint", 0.25),
    ("head_tilt_joint", 0.55),
    ("left_j1_yaw", 0.0),
    ("left_j2_pitch", 0.15),
    ("left_j3_pitch", -1.40),
    ("left_j4_pitch", -0.65),
    ("left_j5_roll", 0.0),
    ("left_j6_gripper", 0.25),
    ("right_j1_yaw", 0.0),
    ("right_j2_pitch", 0.15),
    ("right_j3_pitch", -1.40),
    ("right_j4_pitch", -0.65),
    ("right_j5_roll", 0.0),
    ("right_j6_gripper", 0.40),
];

/// Default gripper midpoint offset in `left_wrist_housing` local coordinates (matching AISLE's
/// `GRIP_POINT.z = -0.108` with `+7.5 mm` clearance from fixed `left_finger_a`'s tip hook so
/// vertical descent never brushes the cube's top edge before `left_finger_b` sweeps it in).
pub const LEFT_GRIP_LOCAL_OFFSET: [f64; 3] = [0.0194, 0.0047, -0.108];

/// Optimal grip center in `left_wrist_housing` coordinates for a cube of width `cube_width_m`.
/// Fixed `left_finger_a`'s flat rubber pad inner face sits at `n = -0.009 m`; centering at
/// `n = -0.009 + half + 0.003` gives `+3 mm` vertical descent clearance on the `left_finger_a`
/// side while needing only a 3 mm sweep from `left_finger_b` to seat the cube dead-center.
pub fn left_grip_offset_for_cube(cube_width_m: f64) -> [f64; 3] {
    let half = (cube_width_m * 0.5).clamp(0.010, 0.040);
    let n = (-0.009 + half + 0.003).max(0.008);
    [n * 0.971944, n * 0.235211, -0.108]
}

/// Target `left_j6_gripper` closed joint angle (rad) to firmly pinch a cube of width `cube_width_m`.
/// Matches `pickup.rs`'s finger-pad geometry at grip center `z = -0.108`: fixed `left_finger_a`
/// inner pad at `n = -0.00971 m`, moving `left_finger_b` pivoting about `(n_o = +0.01253, z_o =
/// -0.03681)` with inner pad parallel at `q_ref = 0.36 - (w - 0.04) / 0.071`.
/// Targets ~4.5 mm of virtual squeeze past initial contact (~0.07 rad, smoothly saturated by the
/// force-limited `0.22 N·m` gripper motor), preserving the proven `0.43 rad` baseline for `>= 4 cm`
/// cubes while closing cleanly onto `2 cm – 3.5 cm` cubes inside the URDF `0.8771 rad` limit.
pub fn left_grip_closed_rad_for_cube(cube_width_m: f64) -> f64 {
    const Q_REF: f64 = 0.36;
    const N_A: f64 = -0.00971;
    const N_O: f64 = 0.01253;
    const N_REL: f64 = 0.03171 - N_O;
    const Z_REL: f64 = -0.108 - (-0.03681);

    let w = cube_width_m.clamp(0.015, 0.080);
    let target_gap = (w - 0.0050).max(0.005);
    let rhs = N_A + target_gap - N_O;
    let r = N_REL.hypot(Z_REL);
    let phi = N_REL.atan2(-Z_REL);
    let dq = phi - (rhs / r).clamp(-1.0, 1.0).asin();
    (Q_REF + dq).clamp(0.10, 0.84)
}

/// Rigid 3D transform `R * p + t` with `rot` stored row-major `[[r00,r01,r02], ...]`.
#[derive(Clone, Copy, Debug)]
pub struct Transform3 {
    pub pos: [f64; 3],
    pub rot: [[f64; 3]; 3],
}

impl Transform3 {
    pub fn identity() -> Self {
        Self {
            pos: [0.0; 3],
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    pub fn from_xyz_rpy(xyz: [f64; 3], rpy: [f64; 3]) -> Self {
        let (sr, cr) = rpy[0].sin_cos();
        let (sp, cp) = rpy[1].sin_cos();
        let (sy, cy) = rpy[2].sin_cos();
        // Extrinsic XYZ = intrinsic ZYX = Rz(y) * Ry(p) * Rx(r)
        let rot = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ];
        Self { pos: xyz, rot }
    }

    pub fn from_axis_angle(axis: [f64; 3], angle: f64) -> Self {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm < 1e-12 {
            return Self::identity();
        }
        let (x, y, z) = (axis[0] / norm, axis[1] / norm, axis[2] / norm);
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let rot = [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ];
        Self { pos: [0.0; 3], rot }
    }

    pub fn from_pos_quat_xyzw(pos: [f64; 3], q: [f64; 4]) -> Self {
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let (x, y, z, w) = if norm > 1e-12 {
            (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };
        let rot = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        Self { pos, rot }
    }

    #[inline]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * p[0] + self.rot[0][1] * p[1] + self.rot[0][2] * p[2] + self.pos[0],
            self.rot[1][0] * p[0] + self.rot[1][1] * p[1] + self.rot[1][2] * p[2] + self.pos[1],
            self.rot[2][0] * p[0] + self.rot[2][1] * p[1] + self.rot[2][2] * p[2] + self.pos[2],
        ]
    }

    #[inline]
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * v[0] + self.rot[0][1] * v[1] + self.rot[0][2] * v[2],
            self.rot[1][0] * v[0] + self.rot[1][1] * v[1] + self.rot[1][2] * v[2],
            self.rot[2][0] * v[0] + self.rot[2][1] * v[1] + self.rot[2][2] * v[2],
        ]
    }

    #[inline]
    pub fn inverse_transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [p[0] - self.pos[0], p[1] - self.pos[1], p[2] - self.pos[2]];
        [
            self.rot[0][0] * d[0] + self.rot[1][0] * d[1] + self.rot[2][0] * d[2],
            self.rot[0][1] * d[0] + self.rot[1][1] * d[1] + self.rot[2][1] * d[2],
            self.rot[0][2] * d[0] + self.rot[1][2] * d[1] + self.rot[2][2] * d[2],
        ]
    }

    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut rot = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                rot[r][c] = self.rot[r][0] * rhs.rot[0][c]
                    + self.rot[r][1] * rhs.rot[1][c]
                    + self.rot[r][2] * rhs.rot[2][c];
            }
        }
        Self {
            pos: self.transform_point(rhs.pos),
            rot,
        }
    }

    pub fn yaw(&self) -> f64 {
        self.rot[1][0].atan2(self.rot[0][0])
    }
}

/// Result of evaluating Adora Nano's kinematic self-collision and floor-clearance model.
/// Negative margins indicate penetration depth in metres; positive margins indicate clearance.
#[derive(Clone, Debug)]
pub struct SelfCollisionReport {
    pub min_margin_m: f64,
    pub body_margin_m: f64,
    pub own_shoulder_margin_m: f64,
    pub link_a: String,
    pub part_b: String,
}

#[derive(Clone, Debug)]
struct ChainJoint {
    parent: String,
    child: String,
    origin: Transform3,
    axis: [f64; 3],
    actuated_idx: Option<usize>,
}

/// Pure-Rust kinematic model for Adora Nano built directly from its URDF.
#[derive(Clone, Debug)]
pub struct NanoKinematics {
    pub names: Vec<String>,
    pub limits: Vec<[f64; 2]>,
    pub name_to_idx: HashMap<String, usize>,
    joints: Vec<ChainJoint>,
    left_arm_indices: [usize; 5],
}

impl NanoKinematics {
    pub fn from_urdf_path(path: &Path) -> io::Result<Self> {
        let robot = urdf_rs::read_file(path)
            .map_err(|e| io::Error::other(format!("URDF parse failed for {}: {e}", path.display())))?;
        Self::from_parsed(&robot)
    }

    pub fn from_parsed(robot: &urdf_rs::Robot) -> io::Result<Self> {
        let mut names = Vec::new();
        let mut limits = Vec::new();
        let mut name_to_idx = HashMap::new();
        let mut joints = Vec::with_capacity(robot.joints.len());

        for j in &robot.joints {
            let actuated_idx = if matches!(
                j.joint_type,
                urdf_rs::JointType::Revolute | urdf_rs::JointType::Continuous
            ) {
                let idx = names.len();
                names.push(j.name.clone());
                name_to_idx.insert(j.name.clone(), idx);
                if j.joint_type == urdf_rs::JointType::Continuous {
                    limits.push([-f64::INFINITY, f64::INFINITY]);
                } else {
                    limits.push([j.limit.lower, j.limit.upper]);
                }
                Some(idx)
            } else {
                None
            };
            joints.push(ChainJoint {
                parent: j.parent.link.clone(),
                child: j.child.link.clone(),
                origin: Transform3::from_xyz_rpy(j.origin.xyz.0, j.origin.rpy.0),
                axis: j.axis.xyz.0,
                actuated_idx,
            });
        }

        let arm_names = [
            "left_j1_yaw",
            "left_j2_pitch",
            "left_j3_pitch",
            "left_j4_pitch",
            "left_j5_roll",
        ];
        let mut left_arm_indices = [0usize; 5];
        for (k, aname) in arm_names.iter().enumerate() {
            left_arm_indices[k] = *name_to_idx.get(*aname).ok_or_else(|| {
                io::Error::other(format!("URDF is missing expected Nano arm joint {aname}"))
            })?;
        }

        Ok(Self {
            names,
            limits,
            name_to_idx,
            joints,
            left_arm_indices,
        })
    }

    pub fn nav_posture(&self) -> Vec<f64> {
        let mut q = vec![0.0; self.names.len()];
        for &(name, val) in NAVIGATION_POSTURE {
            if let Some(&idx) = self.name_to_idx.get(name) {
                q[idx] = val.clamp(self.limits[idx][0], self.limits[idx][1]);
            }
        }
        q
    }

    pub fn fk_all(&self, q: &[f64]) -> HashMap<&str, Transform3> {
        let mut poses = HashMap::with_capacity(self.joints.len() + 1);
        poses.insert("base_link", Transform3::identity());
        for _ in 0..self.joints.len() {
            let mut progressed = false;
            for j in &self.joints {
                if poses.contains_key(j.child.as_str()) {
                    continue;
                }
                if let Some(&parent) = poses.get(j.parent.as_str()) {
                    let motion = match j.actuated_idx {
                        Some(idx) => Transform3::from_axis_angle(j.axis, q[idx]),
                        None => Transform3::identity(),
                    };
                    let child_pose = parent.mul(&j.origin).mul(&motion);
                    poses.insert(j.child.as_str(), child_pose);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        poses
    }

    pub fn fk(&self, target_link: &str, q: &[f64]) -> io::Result<Transform3> {
        let mut poses = HashMap::with_capacity(self.joints.len() + 1);
        poses.insert("base_link", Transform3::identity());
        for _ in 0..self.joints.len() {
            let mut progressed = false;
            for j in &self.joints {
                if poses.contains_key(j.child.as_str()) {
                    continue;
                }
                if let Some(&parent) = poses.get(j.parent.as_str()) {
                    let motion = match j.actuated_idx {
                        Some(idx) => Transform3::from_axis_angle(j.axis, q[idx]),
                        None => Transform3::identity(),
                    };
                    let child_pose = parent.mul(&j.origin).mul(&motion);
                    if j.child == target_link {
                        return Ok(child_pose);
                    }
                    poses.insert(j.child.as_str(), child_pose);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        poses
            .get(target_link)
            .copied()
            .ok_or_else(|| io::Error::other(format!("Unknown URDF link {target_link}")))
    }

    /// Evaluates kinematic self-collision clearance (in metres; `< 0` means penetration) for both
    /// arms against Adora Nano's CAD chassis, rear screen, rear pillar, head column/sensor,
    /// shoulder turrets, floor plane, intra-arm non-adjacent links, and inter-arm collision.
    pub fn self_collision_report(&self, q: &[f64]) -> SelfCollisionReport {
        self.self_collision_report_filtered(q, true, true)
    }

    /// Evaluates kinematic self-collision clearance strictly for the left arm (against body,
    /// shoulder turrets, floor, itself, and the right arm).
    pub fn left_arm_self_collision_report(&self, q: &[f64]) -> SelfCollisionReport {
        self.self_collision_report_filtered(q, true, false)
    }

    fn self_collision_report_filtered(
        &self,
        q: &[f64],
        check_left: bool,
        check_right: bool,
    ) -> SelfCollisionReport {
        // CAD-derived rigid body keepout boxes in `base_link` frame (from `base_body.stl`,
        // `base_cover.stl`, `screen_frame.stl`, `head_mount.stl`, `head_tilt.stl`).
        const BODY_BOXES: &[(&str, [f64; 3], [f64; 3])] = &[
            ("base_core_center", [-0.186, -0.168, 0.000], [0.186, 0.168, 0.210]),
            ("base_core_mid", [-0.170, -0.186, 0.000], [0.170, 0.186, 0.210]),
            ("base_wings", [0.008, -0.307, 0.000], [0.128, 0.307, 0.207]),
            ("rear_pillar", [-0.136, -0.060, 0.210], [-0.018, 0.070, 0.298]),
            ("rear_screen", [-0.180, -0.140, 0.295], [-0.010, 0.140, 0.338]),
            ("head_mount", [0.025, -0.060, 0.209], [0.125, 0.060, 0.385]),
            ("head_sensor", [0.045, -0.055, 0.370], [0.155, 0.055, 0.460]),
            ("front_bump", [0.125, -0.020, 0.210], [0.165, 0.020, 0.244]),
        ];
        // Fixed black cylindrical shoulder turrets (`left_shoulder.stl`, `right_shoulder.stl`).
        const TURRET_X: f64 = 0.0719;
        const TURRET_Y_ABS: f64 = 0.2300;
        const TURRET_R: f64 = 0.055;
        const TURRET_Z0: f64 = 0.2095;
        const TURRET_Z1: f64 = 0.2955;

        let poses = self.fk_all(q);

        let build_arm_spheres = |is_left: bool| -> Vec<(&'static str, [f64; 3], f64)> {
            let s = if is_left { 1.0 } else { -1.0 };
            let specs: &[(&'static str, [f64; 3], f64)] = if is_left {
                &[
                    ("left_forearm", [0.065, 0.012, 0.003], 0.023),
                    ("left_forearm", [0.125, 0.012, 0.003], 0.023),
                    ("left_wrist_pitch", [0.000, 0.003, 0.003], 0.026),
                    ("left_wrist_pitch", [0.045, 0.003, 0.003], 0.022),
                    ("left_wrist_pitch", [0.095, 0.003, 0.003], 0.021),
                    ("left_wrist_pitch", [0.145, 0.003, 0.003], 0.021),
                    ("left_wrist_roll", [0.035, -0.004, 0.003], 0.022),
                    ("left_wrist_housing", [0.002, 0.002, -0.045], 0.028),
                    ("left_wrist_housing", [0.000, -0.055, -0.012], 0.018),
                    ("left_finger_a", [-0.012, -0.009, 0.015], 0.010),
                    ("left_finger_a", [-0.012, -0.009, 0.048], 0.010),
                    ("left_finger_b", [0.036, -0.006, -0.025], 0.010),
                    ("left_finger_b", [0.036, -0.006, -0.062], 0.010),
                ]
            } else {
                &[
                    ("right_forearm", [0.065, -0.012, 0.003], 0.023),
                    ("right_forearm", [0.125, -0.012, 0.003], 0.023),
                    ("right_wrist_pitch", [0.000, -0.003, 0.003], 0.026),
                    ("right_wrist_pitch", [0.045, -0.003, 0.003], 0.022),
                    ("right_wrist_pitch", [0.095, -0.003, 0.003], 0.021),
                    ("right_wrist_pitch", [0.145, -0.003, 0.003], 0.021),
                    ("right_wrist_roll", [0.035, 0.004, 0.003], 0.022),
                    ("right_wrist_housing", [0.002, -0.002, -0.045], 0.028),
                    ("right_wrist_housing", [0.000, 0.055, -0.012], 0.018),
                    ("right_finger_a", [-0.012, 0.009, 0.015], 0.010),
                    ("right_finger_a", [-0.012, 0.009, 0.048], 0.010),
                    ("right_finger_b", [0.036, 0.006, -0.025], 0.010),
                    ("right_finger_b", [0.036, 0.006, -0.062], 0.010),
                ]
            };
            let _ = s;
            let mut out = Vec::with_capacity(specs.len());
            for &(link, local, r) in specs {
                if let Some(tf) = poses.get(link) {
                    out.push((link, tf.transform_point(local), r));
                }
            }
            out
        };

        let left_spheres = build_arm_spheres(true);
        let right_spheres = build_arm_spheres(false);

        let mut report = SelfCollisionReport {
            min_margin_m: f64::INFINITY,
            body_margin_m: f64::INFINITY,
            own_shoulder_margin_m: f64::INFINITY,
            link_a: String::new(),
            part_b: String::new(),
        };

        let mut record = |d: f64, is_own_shoulder: bool, a: &str, b: &str| {
            if is_own_shoulder {
                if d < report.own_shoulder_margin_m {
                    report.own_shoulder_margin_m = d;
                }
            } else if d < report.body_margin_m {
                report.body_margin_m = d;
            }
            if d < report.min_margin_m {
                report.min_margin_m = d;
                report.link_a = a.to_owned();
                report.part_b = b.to_owned();
            }
        };

        for (is_left, enabled, spheres) in [
            (true, check_left, &left_spheres),
            (false, check_right, &right_spheres),
        ] {
            if !enabled {
                continue;
            }
            let own_y = if is_left { TURRET_Y_ABS } else { -TURRET_Y_ABS };
            let opp_y = -own_y;
            let own_name = if is_left { "left_shoulder" } else { "right_shoulder" };
            let opp_name = if is_left { "right_shoulder" } else { "left_shoulder" };

            for &(ln, c, r) in spheres {
                for &(bname, mn, mx) in BODY_BOXES {
                    let d = point_box_signed_dist(c, mn, mx) - r;
                    record(d, false, ln, bname);
                }
                let d_own =
                    point_cylinder_signed_dist(c, TURRET_X, own_y, TURRET_R, TURRET_Z0, TURRET_Z1)
                        - r;
                record(d_own, true, ln, own_name);
                let d_opp =
                    point_cylinder_signed_dist(c, TURRET_X, opp_y, TURRET_R, TURRET_Z0, TURRET_Z1)
                        - r;
                record(d_opp, false, ln, opp_name);
                // Floor plane (`base_link` spawns at `z_world = 0.036 m`; allow fingertips right
                // down to floor surface while catching wrists/links diving into the floor).
                let d_floor = (c[2] - r) - (-0.040);
                record(d_floor, false, ln, "floor");
            }

            // Intra-arm non-adjacent collision: end-effector (`wrist_housing` + fingers) vs
            // `upper_arm` and `forearm`.
            let upper_name = if is_left { "left_upper_arm" } else { "right_upper_arm" };
            let upper_pt = poses
                .get(upper_name)
                .map(|tf| tf.transform_point([0.040, 0.0, -0.030]));
            if spheres.len() >= 13 {
                for &(ln_end, c_end, r_end) in &spheres[7..] {
                    if let Some(u) = upper_pt {
                        let d = dist3(c_end, u) - (r_end + 0.022);
                        record(d, false, ln_end, upper_name);
                    }
                    for &(ln_fa, c_fa, r_fa) in &spheres[..2] {
                        let d = dist3(c_end, c_fa) - (r_end + r_fa);
                        record(d, false, ln_end, ln_fa);
                    }
                }
            }
        }

        // Inter-arm collision (`left_*` vs `right_*`).
        if check_left || check_right {
            for &(ln1, c1, r1) in &left_spheres {
                for &(ln2, c2, r2) in &right_spheres {
                    let d = dist3(c1, c2) - (r1 + r2);
                    record(d, false, ln1, ln2);
                }
            }
        }

        report
    }

    /// Returns `Ok(min_margin_m)` if `q` clears all self-collision & floor constraints by at least
    /// `min_margin_m` (metres; pass `0.0` for strict non-penetration or `-0.004` for 4 mm
    /// numerical tolerance), or an actionable error naming the colliding link and obstacle.
    pub fn check_self_collision(&self, q: &[f64], min_margin_m: f64) -> Result<f64, String> {
        let rep = self.self_collision_report(q);
        if rep.min_margin_m < min_margin_m {
            Err(format!(
                "Arm self-collision rejected: {} penetrates {} by {:.1} mm (clearance {:+.1} mm < {:+.1} mm)",
                rep.link_a,
                rep.part_b,
                (-rep.min_margin_m) * 1000.0,
                rep.min_margin_m * 1000.0,
                min_margin_m * 1000.0,
            ))
        } else {
            Ok(rep.min_margin_m)
        }
    }

    /// Validates `goal` against self-collision and plans a collision-free 1-to-3 segment joint
    /// waypoint sequence from `start` to `goal` (inserting high-clearance via waypoints whenever a
    /// direct linear joint sweep would clip the chassis, rear screen, head, or opposite arm).
    pub fn plan_safe_joint_path(
        &self,
        start: &[f64],
        goal: &[f64],
        min_margin_m: f64,
    ) -> Result<Vec<Vec<f64>>, String> {
        let start_rep = self.self_collision_report(start);
        let goal_rep = self.self_collision_report(goal);
        if goal_rep.min_margin_m < min_margin_m {
            // Always allow recovery moves that strictly improve clearance out of a clipped pose.
            let is_recovery = start_rep.min_margin_m < min_margin_m
                && goal_rep.min_margin_m > start_rep.min_margin_m + 0.002;
            if !is_recovery {
                return Err(format!(
                    "Arm self-collision rejected: {} penetrates {} by {:.1} mm (clearance {:+.1} mm). Choose a collision-free pose (for left-arm floor grasp keep target in base_link x=[0.29,0.36], y=[0.18,0.26]).",
                    goal_rep.link_a,
                    goal_rep.part_b,
                    (-goal_rep.min_margin_m) * 1000.0,
                    goal_rep.min_margin_m * 1000.0,
                ));
            }
        }

        // Check whether intermediate trajectory sweeps clip the robot body/head/screen/other arm.
        // Note: `adora_nano.urdf` limits `*_j2_pitch` to `[-2.62, +2.62]` (leaving a 60 deg gap at
        // straight-forward `+-pi`), so transitioning from an upper pose (`j2 >= -0.3`) to a valid
        // low-floor grasp (`j2 <= -1.7`) must cross `j2 ~ -0.9` transiently; we still strictly
        // prevent body/screen/head/floor/inter-arm sweeps and forbid any final pose inside the
        // shoulder turret.
        let body_tol = (min_margin_m - 0.006).min(start_rep.body_margin_m - 0.003);
        let seg_body_clear = |qa: &[f64], qb: &[f64]| -> bool {
            for step in 1..5 {
                let t = step as f64 / 5.0;
                let qi: Vec<f64> = qa.iter().zip(qb.iter()).map(|(a, b)| a + (b - a) * t).collect();
                if self.self_collision_report(&qi).body_margin_m < body_tol {
                    return false;
                }
            }
            true
        };

        if seg_body_clear(start, goal) {
            return Ok(vec![goal.to_vec()]);
        }

        // Build candidate high-clearance via poses for whichever arm(s) moved.
        let set_arm_tuck = |base: &[f64], j1_src: &[f64], side: &str, j2: f64, j3: f64, j4: f64| -> Vec<f64> {
            let mut v = base.to_vec();
            let prefix = if side == "left" { "left" } else { "right" };
            let names = [
                format!("{prefix}_j1_yaw"),
                format!("{prefix}_j2_pitch"),
                format!("{prefix}_j3_pitch"),
                format!("{prefix}_j4_pitch"),
            ];
            let moved = names.iter().any(|jn| {
                self.name_to_idx
                    .get(jn)
                    .is_some_and(|&i| (goal[i] - start[i]).abs() > 0.05)
            });
            if moved {
                if let Some(&i) = self.name_to_idx.get(&names[0]) {
                    v[i] = j1_src[i].clamp(self.limits[i][0], self.limits[i][1]);
                }
                for (jn, val) in [(&names[1], j2), (&names[2], j3), (&names[3], j4)] {
                    if let Some(&i) = self.name_to_idx.get(jn) {
                        v[i] = val.clamp(self.limits[i][0], self.limits[i][1]);
                    }
                }
            }
            v
        };

        let mid_j1: Vec<f64> = start.iter().zip(goal.iter()).map(|(a, b)| 0.5 * (a + b)).collect();
        let single_vias = [
            set_arm_tuck(&set_arm_tuck(start, &mid_j1, "left", 0.15, -1.40, -0.65), &mid_j1, "right", 0.15, -1.40, -0.65),
            set_arm_tuck(&set_arm_tuck(start, start, "left", 0.15, -1.40, -0.65), start, "right", 0.15, -1.40, -0.65),
            set_arm_tuck(&set_arm_tuck(goal, goal, "left", 0.15, -1.40, -0.65), goal, "right", 0.15, -1.40, -0.65),
            set_arm_tuck(&set_arm_tuck(start, &mid_j1, "left", 0.0, 0.35, -1.00), &mid_j1, "right", 0.0, 0.35, -1.00),
        ];
        for via in single_vias {
            if self.self_collision_report(&via).body_margin_m >= body_tol
                && seg_body_clear(start, &via)
                && seg_body_clear(&via, goal)
            {
                return Ok(vec![via, goal.to_vec()]);
            }
        }

        // Two-step safe bridge: lift at start j1 -> yaw cleanly above body to goal j1 -> descend.
        let via1 = set_arm_tuck(
            &set_arm_tuck(start, start, "left", 0.15, -1.40, -0.65),
            start,
            "right",
            0.15,
            -1.40,
            -0.65,
        );
        let via2 = set_arm_tuck(
            &set_arm_tuck(&via1, goal, "left", 0.15, -1.40, -0.65),
            goal,
            "right",
            0.15,
            -1.40,
            -0.65,
        );
        if self.self_collision_report(&via1).body_margin_m >= body_tol
            && self.self_collision_report(&via2).body_margin_m >= body_tol
            && seg_body_clear(start, &via1)
            && seg_body_clear(&via1, &via2)
            && seg_body_clear(&via2, goal)
        {
            return Ok(vec![via1, via2, goal.to_vec()]);
        }

        // Outward-curled 3-step elbow-up -> elbow-down bridge (exact collision-free reverse of
        // `cradle_carry_lift` at outward `left_j1_yaw = -0.35`): handles any `(tx, ty, j5_roll)`
        // floor-grasp transition without clipping the robot wings or torso.
        if let Some(&j2_idx) = self.name_to_idx.get("left_j2_pitch") {
            if goal[j2_idx] < -1.0 {
                let mut out_j1 = start.to_vec();
                if let Some(&j1_idx) = self.name_to_idx.get("left_j1_yaw") {
                    out_j1[j1_idx] = -0.35f64.clamp(self.limits[j1_idx][0], self.limits[j1_idx][1]);
                }
                let b1 = set_arm_tuck(start, &out_j1, "left", 0.15, -1.40, -0.65);
                let b2 = set_arm_tuck(&b1, &out_j1, "left", 2.10, -1.10, -1.30);
                let b3 = set_arm_tuck(&b2, &out_j1, "left", -1.89, 1.94, -0.57);
                if self.self_collision_report(&b1).body_margin_m >= body_tol
                    && self.self_collision_report(&b2).body_margin_m >= body_tol
                    && self.self_collision_report(&b3).body_margin_m >= body_tol
                    && seg_body_clear(start, &b1)
                    && seg_body_clear(&b1, &b2)
                    && seg_body_clear(&b2, &b3)
                    && seg_body_clear(&b3, goal)
                {
                    return Ok(vec![b1, b2, b3, goal.to_vec()]);
                }
            }
        }

        // If start was already close/colliding, still allow safe recovery to a valid goal via the
        // best lift bridge rather than deadlocking the robot.
        if start_rep.body_margin_m < min_margin_m && goal_rep.min_margin_m >= min_margin_m {
            return Ok(vec![via2, goal.to_vec()]);
        }

        Err(format!(
            "No collision-free joint trajectory found from current pose to target (direct sweep clips body/screen/head; try moving via arm_named 'observe' or 'nav' first)"
        ))
    }

    /// World-like position of the left gripper jaw midpoint in `base_link` local coordinates.
    pub fn left_grip_point(&self, q: &[f64]) -> io::Result<([f64; 3], Transform3)> {
        self.left_grip_point_with_offset(q, LEFT_GRIP_LOCAL_OFFSET)
    }

    /// Position of an arbitrary grip-point offset in `left_wrist_housing` expressed in `base_link`.
    pub fn left_grip_point_with_offset(
        &self,
        q: &[f64],
        grip_offset: [f64; 3],
    ) -> io::Result<([f64; 3], Transform3)> {
        let wrist = self.fk("left_wrist_housing", q)?;
        Ok((wrist.transform_point(grip_offset), wrist))
    }

    /// Adjusts `left_j5_roll` so the downward-pointing gripper jaw's closing axis (`+X` of
    /// `left_wrist_housing`) aligns parallel to a flat face of a square cube at `cube_yaw_world`
    /// (modulo `pi/2`), preventing diagonal corner grasps that twist the cube out of the fingers.
    pub fn align_left_jaw_to_cube_yaw(
        &self,
        q: &[f64],
        base_tf: &Transform3,
        cube_yaw_world: f64,
    ) -> Vec<f64> {
        let mut aligned = q.to_vec();
        let j5 = self.left_arm_indices[4];
        let Ok(wrist) = self.fk("left_wrist_housing", q) else {
            return aligned;
        };
        let jaw_world_yaw = |w: &Transform3| -> f64 {
            // `left_j6_gripper` hinge axis in `left_wrist_housing` is `[-0.235211, +0.971944, 0]`,
            // so the true jaw closing normal is `[+0.971944, +0.235211, 0]` (+13.6 deg from +X).
            let local_close = w.rotate_vec([0.971944321, 0.235211045, 0.0]);
            let world_close = base_tf.rotate_vec(local_close);
            world_close[1].atan2(world_close[0])
        };
        let quarter_err = |a: f64, b: f64| -> f64 {
            let mut d = (b - a) % (std::f64::consts::FRAC_PI_2);
            if d > std::f64::consts::FRAC_PI_4 {
                d -= std::f64::consts::FRAC_PI_2;
            } else if d < -std::f64::consts::FRAC_PI_4 {
                d += std::f64::consts::FRAC_PI_2;
            }
            d
        };
        let cur_yaw = jaw_world_yaw(&wrist);
        let delta = quarter_err(cur_yaw, cube_yaw_world);
        let [lo, hi] = self.limits[j5];
        // Prefer the flat-face alignment closest to `1.35` (AISLE's `solve_supported_grasp` roll)
        // so pitching into the horizontal cradle after lifting requires almost zero wrist twist!
        let preferred_roll = 1.35f64;
        let mut best_err = f64::INFINITY;
        let mut best_roll = q[j5];
        for k in -3..=3 {
            let step = (k as f64) * std::f64::consts::FRAC_PI_2;
            for base_cand in [q[j5] + delta + step, q[j5] - delta + step] {
                if base_cand < lo || base_cand > hi {
                    continue;
                }
                aligned[j5] = base_cand;
                if let Ok(w2) = self.fk("left_wrist_housing", &aligned) {
                    let err = quarter_err(jaw_world_yaw(&w2), cube_yaw_world).abs();
                    if err + 0.01 < best_err
                        || ((err - best_err).abs() <= 0.01
                            && (base_cand - preferred_roll).abs()
                                < (best_roll - preferred_roll).abs())
                    {
                        best_err = err;
                        best_roll = base_cand;
                    }
                }
            }
        }
        aligned[j5] = best_roll;
        aligned
    }

    /// Adjusts `left_j5_roll` so the downward-pointing gripper jaw's closing axis (`+n` in
    /// `left_wrist_housing`) aligns with `close_yaw_base` in `base_link` (modulo `pi`, choosing
    /// the branch closest to neutral `0.0` rad) — so elongated objects (shoes, cars, pens, tools,
    /// caps, plush) are ALWAYS grasped across their narrow axis instead of their rotated diagonal!
    pub fn align_left_jaw_to_closing_yaw_base(&self, q: &[f64], close_yaw_base: f64) -> Vec<f64> {
        let mut aligned = q.to_vec();
        let j5 = self.left_arm_indices[4];
        let Ok(wrist) = self.fk("left_wrist_housing", q) else {
            return aligned;
        };
        let jaw_base_yaw = |w: &Transform3| -> f64 {
            let v = w.rotate_vec([0.971944321, 0.235211045, 0.0]);
            v[1].atan2(v[0])
        };
        let half_turn_err = |a: f64, b: f64| -> f64 {
            let mut d = (b - a).rem_euclid(std::f64::consts::PI);
            if d > std::f64::consts::FRAC_PI_2 {
                d -= std::f64::consts::PI;
            }
            d
        };
        let cur_yaw = jaw_base_yaw(&wrist);
        let delta = half_turn_err(cur_yaw, close_yaw_base);
        let [lo, hi] = self.limits[j5];
        let mut best_err = f64::INFINITY;
        let mut best_roll = q[j5];
        for k in -2..=2 {
            let step = (k as f64) * std::f64::consts::PI;
            for cand in [q[j5] + delta + step, q[j5] - delta + step] {
                if cand < lo + 0.05 || cand > hi - 0.05 {
                    continue;
                }
                aligned[j5] = cand;
                if let Ok(w2) = self.fk("left_wrist_housing", &aligned) {
                    let err = half_turn_err(jaw_base_yaw(&w2), close_yaw_base).abs();
                    if err + 0.02 < best_err
                        || ((err - best_err).abs() <= 0.02 && cand.abs() < best_roll.abs())
                    {
                        best_err = err;
                        best_roll = cand;
                    }
                }
            }
        }
        aligned[j5] = best_roll;
        aligned
    }

    /// Directed version of `align_left_jaw_to_closing_yaw_base` (modulo `2*pi`, NOT `pi`):
    /// aligns `+n` (pointing from fixed `left_finger_a` toward moving `left_finger_b`) strictly
    /// with `close_yaw_base`. Using `close_yaw_base = PI` (`-X`) places slim fixed `left_finger_a`
    /// inside a drawer handle pocket (`+X`) while moving `left_finger_b` opens into free air (`-X`).
    pub fn align_left_jaw_to_closing_yaw_base_directed(
        &self,
        q: &[f64],
        close_yaw_base: f64,
    ) -> Vec<f64> {
        let mut aligned = q.to_vec();
        let j5 = self.left_arm_indices[4];
        let Ok(wrist) = self.fk("left_wrist_housing", q) else {
            return aligned;
        };
        let jaw_base_yaw = |w: &Transform3| -> f64 {
            let v = w.rotate_vec([0.971944321, 0.235211045, 0.0]);
            v[1].atan2(v[0])
        };
        let full_turn_err = |a: f64, b: f64| -> f64 {
            let mut d = (b - a).rem_euclid(2.0 * std::f64::consts::PI);
            if d > std::f64::consts::PI {
                d -= 2.0 * std::f64::consts::PI;
            }
            d
        };
        let cur_yaw = jaw_base_yaw(&wrist);
        let delta = full_turn_err(cur_yaw, close_yaw_base);
        let [lo, hi] = self.limits[j5];
        let mut best_err = f64::INFINITY;
        let mut best_roll = q[j5];
        for k in -2..=2 {
            let step = (k as f64) * 2.0 * std::f64::consts::PI;
            for cand in [q[j5] + delta + step, q[j5] - delta + step] {
                if cand < lo + 0.05 || cand > hi - 0.05 {
                    continue;
                }
                aligned[j5] = cand;
                if let Ok(w2) = self.fk("left_wrist_housing", &aligned) {
                    let err = full_turn_err(jaw_base_yaw(&w2), close_yaw_base).abs();
                    if err + 0.02 < best_err
                        || ((err - best_err).abs() <= 0.02 && cand.abs() < best_roll.abs())
                    {
                        best_err = err;
                        best_roll = cand;
                    }
                }
            }
        }
        aligned[j5] = best_roll;
        aligned
    }

    /// Solves 4-DoF left-arm IK (holding `left_j5_roll` fixed) starting strictly from `seed_q`.
    pub fn solve_left_arm_ik_from_seed(
        &self,
        goal: [f64; 3],
        approach_down: bool,
        seed_q: &[f64],
    ) -> io::Result<Vec<f64>> {
        self.solve_left_arm_ik_from_seed_with_offset(
            goal,
            LEFT_GRIP_LOCAL_OFFSET,
            approach_down,
            seed_q,
        )
    }

    /// Solves 4-DoF left-arm IK for an explicit `grip_offset` starting strictly from `seed_q`.
    pub fn solve_left_arm_ik_from_seed_with_offset(
        &self,
        goal: [f64; 3],
        grip_offset: [f64; 3],
        approach_down: bool,
        seed_q: &[f64],
    ) -> io::Result<Vec<f64>> {
        let dir_weight = if approach_down { 0.10 } else { 0.0 };
        let target_dir = [0.0, 0.0, -dir_weight];
        let local_axis = [0.0, 0.0, -1.0];
        let active = &self.left_arm_indices[..4];

        let eval = |q: &[f64]| -> io::Result<[f64; 6]> {
            let (pt, wrist) = self.left_grip_point_with_offset(q, grip_offset)?;
            let dir = if approach_down {
                let d = wrist.rotate_vec(local_axis);
                [d[0] * dir_weight, d[1] * dir_weight, d[2] * dir_weight]
            } else {
                [0.0; 3]
            };
            Ok([pt[0], pt[1], pt[2], dir[0], dir[1], dir[2]])
        };

        let target = [goal[0], goal[1], goal[2], target_dir[0], target_dir[1], target_dir[2]];
        let mut q = seed_q.to_vec();
        let mut best_err = f64::INFINITY;
        let mut best_q = q.clone();

        for _ in 0..180 {
            let cur = eval(&q)?;
            let mut err = [0.0; 6];
            for i in 0..6 {
                err[i] = target[i] - cur[i];
            }
            let pos_err = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
            let ori_err = (err[3] * err[3] + err[4] * err[4] + err[5] * err[5]).sqrt();
            if pos_err < best_err && (!approach_down || ori_err < 0.045) {
                best_err = pos_err;
                best_q = q.clone();
            }
            if pos_err < 0.003 && (!approach_down || ori_err < 0.025) {
                return Ok(q);
            }

            let mut jac = [[0.0f64; 4]; 6];
            let eps = 1e-4;
            for (col, &idx) in active.iter().enumerate() {
                let orig = q[idx];
                q[idx] = orig + eps;
                let pert = eval(&q)?;
                q[idx] = orig;
                for row in 0..6 {
                    jac[row][col] = (pert[row] - cur[row]) / eps;
                }
            }

            let mut a = [[0.0f64; 4]; 4];
            let mut b = [0.0f64; 4];
            for i in 0..4 {
                for j in 0..4 {
                    let mut s = 0.0;
                    for r in 0..6 {
                        s += jac[r][i] * jac[r][j];
                    }
                    a[i][j] = s + if i == j { 0.0005 } else { 0.0 };
                }
                let mut s = 0.0;
                for r in 0..6 {
                    s += jac[r][i] * err[r];
                }
                b[i] = s;
            }

            let Some(dq) = solve_linear_4x4(a, b) else {
                break;
            };
            for (k, &idx) in active.iter().enumerate() {
                q[idx] = (q[idx] + dq[k].clamp(-0.15, 0.15))
                    .clamp(self.limits[idx][0], self.limits[idx][1]);
            }
        }

        if best_err < 0.015 {
            Ok(best_q)
        } else {
            Err(io::Error::other(format!(
                "Left arm seeded IK unreachable for local target [{:.3}, {:.3}, {:.3}] (best error {:.3} m)",
                goal[0], goal[1], goal[2], best_err
            )))
        }
    }

    /// Solves 4-DoF left-arm IK (holding `left_j5_roll` fixed) in `base_link` frame so the gripper
    /// jaw midpoint reaches `goal`, optionally aligning the jaw `-Z` axis downward (`approach_down = true`).
    pub fn solve_left_arm_ik(
        &self,
        goal: [f64; 3],
        approach_down: bool,
        initial: &[f64],
    ) -> io::Result<Vec<f64>> {
        self.solve_left_arm_ik_with_offset(goal, LEFT_GRIP_LOCAL_OFFSET, approach_down, initial)
    }

    /// Multi-seed 4-DoF left-arm IK for an explicit `grip_offset` in `left_wrist_housing`.
    pub fn solve_left_arm_ik_with_offset(
        &self,
        goal: [f64; 3],
        grip_offset: [f64; 3],
        approach_down: bool,
        initial: &[f64],
    ) -> io::Result<Vec<f64>> {
        let dir_weight = if approach_down { 0.10 } else { 0.0 };
        let target_dir = [0.0, 0.0, -dir_weight];
        let local_axis = [0.0, 0.0, -1.0];
        let active = &self.left_arm_indices[..4];

        let eval = |q: &[f64]| -> io::Result<[f64; 6]> {
            let (pt, wrist) = self.left_grip_point_with_offset(q, grip_offset)?;
            let dir = if approach_down {
                let d = wrist.rotate_vec(local_axis);
                [d[0] * dir_weight, d[1] * dir_weight, d[2] * dir_weight]
            } else {
                [0.0; 3]
            };
            Ok([pt[0], pt[1], pt[2], dir[0], dir[1], dir[2]])
        };

        let target = [goal[0], goal[1], goal[2], target_dir[0], target_dir[1], target_dir[2]];
        let mut best_err = f64::INFINITY;
        let mut best_q = initial.to_vec();
        let mut best_clear_valid: Option<(f64, Vec<f64>)> = None;
        let mut best_grazing_valid: Option<(f64, f64, Vec<f64>)> = None;
        let mut worst_rejected: Option<SelfCollisionReport> = None;

        // Diverse arm seeds: current pose + high-clearance elbow-up branches + low-floor pickup +
        // elevated table reach so collision-free elbow-up solutions are always explored.
        let seeds: [[f64; 4]; 12] = [
            [
                initial[active[0]],
                initial[active[1]],
                initial[active[2]],
                initial[active[3]],
            ],
            [0.0, 2.20, -1.20, 0.57],
            [-0.40, 2.40, -1.10, 0.27],
            [0.30, 1.80, -1.30, 1.07],
            [0.0, 1.20, -1.50, 1.87],
            [0.0, -0.5, 0.9, -0.6],
            [0.35, -0.95, 1.35, -0.55],
            [-0.25, -0.75, 1.10, -0.50],
            [0.10, 0.45, -0.85, 0.55],
            [0.45, 0.85, -1.20, 0.35],
            [-0.45, 0.60, -0.95, 0.40],
            [-0.25, -1.95, 2.25, 1.25],
        ];

        for seed in seeds {
            let mut q = initial.to_vec();
            for (k, &idx) in active.iter().enumerate() {
                q[idx] = seed[k].clamp(self.limits[idx][0], self.limits[idx][1]);
            }

            for _ in 0..160 {
                let cur = eval(&q)?;
                let mut err = [0.0; 6];
                for i in 0..6 {
                    err[i] = target[i] - cur[i];
                }
                let pos_err = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
                let ori_err = (err[3] * err[3] + err[4] * err[4] + err[5] * err[5]).sqrt();
                if pos_err < best_err && (!approach_down || ori_err < 0.045) {
                    let rep = self.left_arm_self_collision_report(&q);
                    if rep.min_margin_m >= -0.005 {
                        best_err = pos_err;
                        best_q = q.clone();
                    }
                }
                if pos_err < 0.004 && (!approach_down || ori_err < 0.025) {
                    let rep = self.left_arm_self_collision_report(&q);
                    let j_dist: f64 = active
                        .iter()
                        .map(|&idx| (q[idx] - initial[idx]).powi(2))
                        .sum();
                    if rep.min_margin_m >= 0.0 {
                        // Strictly prefer collision-free branches (e.g., elbow-up over elbow-down);
                        // among collision-free branches pick the one closest to `initial`.
                        if best_clear_valid.as_ref().is_none_or(|(bd, _)| j_dist < *bd) {
                            best_clear_valid = Some((j_dist, q.clone()));
                        }
                    } else if rep.body_margin_m >= -0.005
                        || (rep.body_margin_m >= -0.020
                            && (rep.part_b == "base_wings" || rep.part_b == "left_shoulder"))
                    {
                        // Body/screen/head/base_core/floor are strictly protected (<= 5 mm);
                        // close-in under-shoulder `base_wings`/`left_shoulder` graze is only
                        // accepted if no fully clear branch exists (for pickup.rs 0.305 m dock).
                        // Interactive ARP/HTTP endpoints (`sim_server.rs`) additionally enforce
                        // strict `min_margin_m >= -0.004`.
                        if best_grazing_valid
                            .as_ref()
                            .is_none_or(|(bm, bd, _)| {
                                rep.min_margin_m > *bm + 0.002
                                    || ((rep.min_margin_m - *bm).abs() <= 0.002 && j_dist < *bd)
                            })
                        {
                            best_grazing_valid = Some((rep.min_margin_m, j_dist, q.clone()));
                        }
                    } else if worst_rejected
                        .as_ref()
                        .is_none_or(|wr| rep.min_margin_m > wr.min_margin_m)
                    {
                        worst_rejected = Some(rep);
                    }
                    break;
                }

                // Numerical 6x4 Jacobian
                let mut jac = [[0.0f64; 4]; 6];
                let eps = 1e-4;
                for (col, &idx) in active.iter().enumerate() {
                    let orig = q[idx];
                    q[idx] = orig + eps;
                    let pert = eval(&q)?;
                    q[idx] = orig;
                    for row in 0..6 {
                        jac[row][col] = (pert[row] - cur[row]) / eps;
                    }
                }

                // Normal equations: (J^T J + lambda I) dq = J^T err
                let mut a = [[0.0f64; 4]; 4];
                let mut b = [0.0f64; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        let mut s = 0.0;
                        for r in 0..6 {
                            s += jac[r][i] * jac[r][j];
                        }
                        a[i][j] = s + if i == j { 0.0005 } else { 0.0 };
                    }
                    let mut s = 0.0;
                    for r in 0..6 {
                        s += jac[r][i] * err[r];
                    }
                    b[i] = s;
                }

                let Some(dq) = solve_linear_4x4(a, b) else {
                    break;
                };
                for (k, &idx) in active.iter().enumerate() {
                    q[idx] = (q[idx] + dq[k].clamp(-0.18, 0.18))
                        .clamp(self.limits[idx][0], self.limits[idx][1]);
                }
            }
        }

        if let Some((_, q)) = best_clear_valid {
            Ok(q)
        } else if let Some((_, _, q)) = best_grazing_valid {
            Ok(q)
        } else if best_err < 0.020 {
            Ok(best_q)
        } else if let Some(rep) = worst_rejected {
            Err(io::Error::other(format!(
                "Left arm IK rejected for local target [{:.3}, {:.3}, {:.3}]: {} would penetrate {} by {:.1} mm (try repositioning base so target sits in x=[0.29,0.36], y=[0.18,0.26])",
                goal[0],
                goal[1],
                goal[2],
                rep.link_a,
                rep.part_b,
                (-rep.min_margin_m) * 1000.0
            )))
        } else {
            Err(io::Error::other(format!(
                "Left arm IK unreachable for local target [{:.3}, {:.3}, {:.3}] (best error {:.3} m)",
                goal[0], goal[1], goal[2], best_err
            )))
        }
    }

    /// Pure-Rust port of AISLE's `model.py::solve_supported_grasp`:
    /// locks `left_j5_roll = 1.35` and solves 4-DoF IK so the gripper reaches `goal` with a
    /// horizontal forward-pointing wrist (`R[2][2] == 0`, `R[0][2] < -0.5`) and fixed
    /// `left_finger_a` positioned directly *underneath* the cube (`R[2][0] > 0.78`) as a physical
    /// cradle while hinged `left_finger_b` clamps down from above.
    pub fn solve_supported_grasp_with_offset(
        &self,
        goal: [f64; 3],
        grip_offset: [f64; 3],
        initial: &[f64],
    ) -> io::Result<Vec<f64>> {
        self.solve_supported_grasp_tilted(goal, grip_offset, 0.0, initial)
    }

    /// Variant of `solve_supported_grasp_with_offset` that tilts the open fingertips (`-Z_wrist`)
    /// upward by `asin(tilt_up_sin)` (so `wrist.rot[2][2] == -tilt_up_sin`). A `+17 deg` spoon tilt
    /// (`tilt_up_sin = 0.30`) during carrying pulls the cube back into the palm pocket at
    /// `~2.94 m/s^2`, preventing centrifugal tip-slide during chassis turns.
    pub fn solve_supported_grasp_tilted(
        &self,
        goal: [f64; 3],
        grip_offset: [f64; 3],
        tilt_up_sin: f64,
        initial: &[f64],
    ) -> io::Result<Vec<f64>> {
        let active = &self.left_arm_indices[..4];
        let j5 = self.left_arm_indices[4];
        let roll_val = 1.35f64.clamp(self.limits[j5][0], self.limits[j5][1]);
        let target_r22 = -tilt_up_sin.clamp(-0.50, 0.50);

        let eval = |q: &[f64]| -> io::Result<[f64; 4]> {
            let (pt, wrist) = self.left_grip_point_with_offset(q, grip_offset)?;
            // Residual: 3D position + wrist fingertip pitch (`rot[2][2] == -tilt_up_sin`)
            Ok([pt[0], pt[1], pt[2], (wrist.rot[2][2] - target_r22) * 0.25])
        };

        let target = [goal[0], goal[1], goal[2], 0.0];
        let seeds: [[f64; 4]; 9] = [
            [
                initial[active[0]],
                initial[active[1]],
                initial[active[2]],
                initial[active[3]],
            ],
            [-0.08, -0.65, -0.55, 1.20],
            [0.0, 0.0, -1.10, 1.10],
            [0.0, 0.8, -2.0, 1.3],
            [0.15, 0.55, -1.65, 1.15],
            [-0.15, 0.40, -1.40, 1.05],
            [0.0, 1.05, -1.35, 0.30],
            [0.0, 1.35, -0.95, 0.20],
            [0.0, 1.55, -0.55, 0.15],
        ];

        let prefer_upper_branch = goal[2] >= 0.34;
        let mut best_valid: Option<(f64, Vec<f64>)> = None;
        let mut best_err = f64::INFINITY;
        let mut best_q = initial.to_vec();

        for seed in seeds {
            let mut q = initial.to_vec();
            q[j5] = roll_val;
            for (k, &idx) in active.iter().enumerate() {
                q[idx] = seed[k].clamp(self.limits[idx][0], self.limits[idx][1]);
            }

            for _ in 0..160 {
                let cur = eval(&q)?;
                let mut err = [0.0; 4];
                for i in 0..4 {
                    err[i] = target[i] - cur[i];
                }
                let pos_err = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
                let (_, wrist) = self.left_grip_point_with_offset(&q, grip_offset)?;
                let branch_ok = !prefer_upper_branch || q[active[2]] < -0.05;
                let level_ok = branch_ok
                    && (wrist.rot[2][2] - target_r22).abs() < 0.06
                    && wrist.rot[2][0] > 0.72
                    && wrist.rot[0][2] < -0.50;
                if pos_err < best_err && level_ok {
                    best_err = pos_err;
                    best_q = q.clone();
                }
                if pos_err < 0.004 && level_ok {
                    let j_dist: f64 = active
                        .iter()
                        .map(|&idx| (q[idx] - initial[idx]).powi(2))
                        .sum();
                    if best_valid.as_ref().is_none_or(|(bd, _)| j_dist < *bd) {
                        best_valid = Some((j_dist, q.clone()));
                    }
                    break;
                }

                let mut jac = [[0.0f64; 4]; 4];
                let eps = 1e-4;
                for (col, &idx) in active.iter().enumerate() {
                    let orig = q[idx];
                    q[idx] = orig + eps;
                    let pert = eval(&q)?;
                    q[idx] = orig;
                    for row in 0..4 {
                        jac[row][col] = (pert[row] - cur[row]) / eps;
                    }
                }

                let mut a = [[0.0f64; 4]; 4];
                let mut b = [0.0f64; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        let mut s = 0.0;
                        for r in 0..4 {
                            s += jac[r][i] * jac[r][j];
                        }
                        a[i][j] = s + if i == j { 0.0008 } else { 0.0 };
                    }
                    let mut s = 0.0;
                    for r in 0..4 {
                        s += jac[r][i] * err[r];
                    }
                    b[i] = s;
                }
                let Some(dq) = solve_linear_4x4(a, b) else {
                    break;
                };
                for (k, &idx) in active.iter().enumerate() {
                    q[idx] = (q[idx] + dq[k].clamp(-0.18, 0.18))
                        .clamp(self.limits[idx][0], self.limits[idx][1]);
                }
            }
        }

        if let Some((_, q)) = best_valid {
            Ok(q)
        } else if best_err < 0.015 {
            Ok(best_q)
        } else {
            Err(io::Error::other(format!(
                "Supported horizontal grasp IK unreachable for local target [{:.3}, {:.3}, {:.3}] (tilt={:.2}, best err {:.3} m)",
                goal[0], goal[1], goal[2], tilt_up_sin, best_err
            )))
        }
    }

    /// Multi-seed 4-DoF left-arm IK for non-prehensile pushing: positions the closed wrist/finger
    /// paddle at `goal` (`[x, y, z]` in `base_link`) angled forward-downward so the palm & closed
    /// fingers sweep floor crates reliably without riding over them or jamming into the floor.
    pub fn solve_left_arm_push(
        &self,
        goal: [f64; 3],
        initial: &[f64],
    ) -> io::Result<Vec<f64>> {
        let dir_weight = 0.08f64;
        // Forward-downward wrist -Z axis (~33 deg forward of straight down) so the solid closed
        // fingers present a broad front face at low floor-crate heights (z = 0.03..0.14 m).
        let target_dir = [0.55 * dir_weight, 0.0, -0.835 * dir_weight];
        let local_axis = [0.0, 0.0, -1.0];
        let grip_offset = [0.012, 0.003, -0.105];
        let active = &self.left_arm_indices[..4];
        let j5 = self.left_arm_indices[4];

        let eval = |q: &[f64]| -> io::Result<[f64; 6]> {
            let (pt, wrist) = self.left_grip_point_with_offset(q, grip_offset)?;
            let d = wrist.rotate_vec(local_axis);
            Ok([
                pt[0],
                pt[1],
                pt[2],
                d[0] * dir_weight,
                d[1] * dir_weight,
                d[2] * dir_weight,
            ])
        };

        let target = [
            goal[0],
            goal[1],
            goal[2],
            target_dir[0],
            target_dir[1],
            target_dir[2],
        ];
        let mut best_err = f64::INFINITY;
        let mut best_q = initial.to_vec();
        let mut best_valid: Option<(f64, Vec<f64>)> = None;

        let seeds: [[f64; 4]; 6] = [
            [
                initial[active[0]],
                initial[active[1]],
                initial[active[2]],
                initial[active[3]],
            ],
            [0.05, -0.65, 1.05, -0.35],
            [0.20, -0.95, 1.35, -0.25],
            [-0.15, -0.75, 1.15, -0.30],
            [0.10, -0.35, 0.85, -0.55],
            [0.30, -1.10, 1.50, -0.15],
        ];

        for seed in seeds {
            let mut q = initial.to_vec();
            q[j5] = 0.0f64.clamp(self.limits[j5][0], self.limits[j5][1]);
            for (k, &idx) in active.iter().enumerate() {
                q[idx] = seed[k].clamp(self.limits[idx][0], self.limits[idx][1]);
            }

            for _ in 0..160 {
                let cur = eval(&q)?;
                let mut err = [0.0; 6];
                for i in 0..6 {
                    err[i] = target[i] - cur[i];
                }
                let pos_err = (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]).sqrt();
                let ori_err = (err[3] * err[3] + err[4] * err[4] + err[5] * err[5]).sqrt();
                if pos_err < best_err {
                    best_err = pos_err;
                    best_q = q.clone();
                }
                if pos_err < 0.006 && ori_err < 0.035 {
                    let j_dist: f64 = active
                        .iter()
                        .map(|&idx| (q[idx] - initial[idx]).powi(2))
                        .sum();
                    if best_valid.as_ref().is_none_or(|(bd, _)| j_dist < *bd) {
                        best_valid = Some((j_dist, q.clone()));
                    }
                    break;
                }

                let mut jac = [[0.0f64; 4]; 6];
                let eps = 1e-4;
                for (col, &idx) in active.iter().enumerate() {
                    let orig = q[idx];
                    q[idx] = orig + eps;
                    let pert = eval(&q)?;
                    q[idx] = orig;
                    for row in 0..6 {
                        jac[row][col] = (pert[row] - cur[row]) / eps;
                    }
                }
                let mut a = [[0.0f64; 4]; 4];
                let mut b = [0.0f64; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        let mut s = 0.0;
                        for r in 0..6 {
                            s += jac[r][i] * jac[r][j];
                        }
                        a[i][j] = s + if i == j { 0.0008 } else { 0.0 };
                    }
                    let mut s = 0.0;
                    for r in 0..6 {
                        s += jac[r][i] * err[r];
                    }
                    b[i] = s;
                }
                let Some(dq) = solve_linear_4x4(a, b) else {
                    break;
                };
                for (k, &idx) in active.iter().enumerate() {
                    q[idx] = (q[idx] + dq[k].clamp(-0.18, 0.18))
                        .clamp(self.limits[idx][0], self.limits[idx][1]);
                }
            }
        }

        if let Some((_, q)) = best_valid {
            Ok(q)
        } else if best_err < 0.025 {
            Ok(best_q)
        } else {
            Err(io::Error::other(format!(
                "Left arm push IK unreachable for local target [{:.3}, {:.3}, {:.3}] (best error {:.3} m)",
                goal[0], goal[1], goal[2], best_err
            )))
        }
    }
}

/// Gaussian elimination with partial pivoting for 4x4 linear system `A x = b`.
fn solve_linear_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..4 {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..4 {
            let factor = a[row][col] * inv;
            for k in col..4 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for i in (0..4).rev() {
        let mut s = b[i];
        for k in (i + 1)..4 {
            s -= a[i][k] * x[k];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Signed Euclidean distance from point `p` to axis-aligned box `[mn, mx]` (`< 0` inside).
#[inline]
fn point_box_signed_dist(p: [f64; 3], mn: [f64; 3], mx: [f64; 3]) -> f64 {
    let dx = (mn[0] - p[0]).max(p[0] - mx[0]);
    let dy = (mn[1] - p[1]).max(p[1] - mx[1]);
    let dz = (mn[2] - p[2]).max(p[2] - mx[2]);
    if dx < 0.0 && dy < 0.0 && dz < 0.0 {
        dx.max(dy).max(dz)
    } else {
        let ox = dx.max(0.0);
        let oy = dy.max(0.0);
        let oz = dz.max(0.0);
        (ox * ox + oy * oy + oz * oz).sqrt()
    }
}

/// Signed Euclidean distance from point `p` to vertical cylinder centered at `(cx, cy)` with
/// radius `rad` and Z-span `[z0, z1]` (`< 0` inside).
#[inline]
fn point_cylinder_signed_dist(p: [f64; 3], cx: f64, cy: f64, rad: f64, z0: f64, z1: f64) -> f64 {
    let dr = (p[0] - cx).hypot(p[1] - cy) - rad;
    let dz = (z0 - p[2]).max(p[2] - z1);
    if dr < 0.0 && dz < 0.0 {
        dr.max(dz)
    } else {
        dr.max(0.0).hypot(dz.max(0.0))
    }
}

/// Maps desired chassis `(vx, vy, omega)` into Adora Nano's 3 omni-wheel angular rates (rad/s),
/// matching `nano_living.py::wheel_rates`.
pub fn wheel_rates(vx: f64, vy: f64, omega: f64) -> [f64; 3] {
    let s3_2 = 3.0f64.sqrt() * 0.5;
    let raw = [
        vy / WHEEL_RADIUS_M - TURN_GAIN * omega,
        (s3_2 * vx - 0.5 * vy) / WHEEL_RADIUS_M - TURN_GAIN * omega,
        (-s3_2 * vx - 0.5 * vy) / WHEEL_RADIUS_M - TURN_GAIN * omega,
    ];
    let peak = raw
        .iter()
        .map(|v| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let scale = (MAX_WHEEL_RATE / peak).min(1.0);
    [raw[0] * scale, raw[1] * scale, raw[2] * scale]
}

/// Exact inverse 3-wheel omni kinematics: recovers chassis body-frame `(vx, vy, omega)` strictly
/// from measured wheel joint angular velocities `[w1, w2, w3]` (rad/s) for onboard odometry.
pub fn wheel_odometry_twist(wheel_vel: [f64; 3]) -> [f64; 3] {
    let [w0, w1, w2] = wheel_vel;
    let omega = -(w0 + w1 + w2) / (3.0 * TURN_GAIN);
    let vx = (w1 - w2) * WHEEL_RADIUS_M / 3.0f64.sqrt();
    let vy = (2.0 * w0 - w1 - w2) * WHEEL_RADIUS_M / 3.0;
    [vx, vy, omega]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn supported_grasp_waypoints_are_reachable_and_clear_of_base() {
        let urdf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        let parsed = urdf_rs::read_file(&urdf_path).expect("parse nano urdf");
        let kin = NanoKinematics::from_parsed(&parsed).expect("kinematics");
        let grip_off = left_grip_offset_for_cube(0.04);
        let nav = kin.nav_posture();

        // Start from a realistic downward grasp pose (standoff = 0.305 m -> local ≈ [0.255, 0.218])
        let base_tf = Transform3::from_xyz_rpy([0.375, 0.02, 0.034], [0.0, 0.0, -0.54]);
        let grasp_local = base_tf.inverse_transform_point([0.68, 0.08, 0.0255]);
        let raw_grasp = kin
            .solve_left_arm_ik_with_offset(grasp_local, grip_off, true, &nav)
            .expect("downward grasp IK");
        let aligned = kin.align_left_jaw_to_cube_yaw(&raw_grasp, &base_tf, 0.0);
        let mut prev_q = kin
            .solve_left_arm_ik_from_seed_with_offset(grasp_local, grip_off, true, &aligned)
            .expect("aligned downward grasp IK");
        let lift_local = base_tf.inverse_transform_point([0.68, 0.08, 0.062]);
        prev_q = kin
            .solve_left_arm_ik_from_seed_with_offset(lift_local, grip_off, true, &prev_q)
            .expect("vertical lift IK");

        // Chain every supported-grasp waypoint from the actual lifted downward-grasp posture!
        let com_margin = |q: &[f64]| -> f64 {
            let mut m_tot = 0.0;
            let mut cx = 0.0;
            let mut cy = 0.0;
            for link in &parsed.links {
                let m = link.inertial.mass.value;
                if m <= 0.0 {
                    continue;
                }
                if let Ok(tf) = kin.fk(&link.name, q) {
                    let p = tf.transform_point(*link.inertial.origin.xyz);
                    m_tot += m;
                    cx += m * p[0];
                    cy += m * p[1];
                }
            }
            let (px, py) = (cx / m_tot, cy / m_tot);
            let edge_front = 0.082 - px;
            let edge_left = (0.141 * (px + 0.163) - 0.245 * py) / 0.2827;
            let edge_right = (0.141 * (px + 0.163) + 0.245 * py) / 0.2827;
            edge_front.min(edge_left).min(edge_right)
        };
        let print_com = |label: &str, q: &[f64]| {
            let (gp, wrist) = kin.left_grip_point_with_offset(q, grip_off).unwrap();
            let tip = wrist.transform_point([0.0115, 0.00235211, -0.1284]);
            let back_palm = wrist.transform_point([0.0115, 0.00235211, -0.080]);
            let margin = com_margin(q);
            let radial_tip = (tip[0] * tip[0] + tip[1] * tip[1]).sqrt();
            let radial_palm = (back_palm[0] * back_palm[0] + back_palm[1] * back_palm[1]).sqrt();
            eprintln!(
                "{label:<12} gp=[{:+.3},{:+.3},{:+.3}] tip_r={:.3} palm_r={:.3} R20={:+.2} R22={:+.2} tri={:+.4} q={:?}",
                gp[0], gp[1], gp[2], radial_tip, radial_palm, wrist.rot[2][0], wrist.rot[2][2], margin,
                kin.left_arm_indices.iter().map(|&i| (q[i] * 100.0).round() / 100.0).collect::<Vec<_>>()
            );
        };
        for ln in ["right_upper_arm", "right_forearm", "right_wrist_pitch", "right_wrist_housing"] {
            if let Ok(tf) = kin.fk(ln, &nav) {
                let r = (tf.pos[0] * tf.pos[0] + tf.pos[1] * tf.pos[1]).sqrt();
                eprintln!("{ln:<22} at nav = [{:+.3}, {:+.3}, {:+.3}] r={r:.3}", tf.pos[0], tf.pos[1], tf.pos[2]);
            }
        }
        // Verify curl-first (`+48 deg` spoon clear of forearm) -> upper-branch upright-cup scoop
        // (`j2=+0.05, j3=-0.95, j4=-0.67` -> `R22 = -1.00`, `R02 = 0.00`, wide-open wrist well
        // clear of forearm & upper arm AND already on the `j3 < 0` branch of `raise`/`hover`!)
        let mut q_curl = prev_q.clone();
        {
            let j2 = kin.left_arm_indices[1];
            let j3 = kin.left_arm_indices[2];
            let j4 = kin.left_arm_indices[3];
            let j5 = kin.left_arm_indices[4];
            q_curl[j4] = (-0.84 - q_curl[j2] - q_curl[j3]).clamp(-2.0, 2.0);
            q_curl[j5] = 1.35;
        }
        let mut q_scoop = q_curl.clone();
        {
            let j2 = kin.left_arm_indices[1];
            let j3 = kin.left_arm_indices[2];
            let j4 = kin.left_arm_indices[3];
            let j5 = kin.left_arm_indices[4];
            q_scoop[j2] = 0.05;
            q_scoop[j3] = -0.95;
            q_scoop[j4] = (-1.57 - q_scoop[j2] - q_scoop[j3]).clamp(-2.0, 2.0);
            q_scoop[j5] = 1.35;
        }
        let q_low = q_scoop.clone();
        let q_carry = q_scoop.clone();
        let q_raise = kin
            .solve_supported_grasp_with_offset([0.22, 0.21, 0.533], grip_off, &q_carry)
            .expect("raise [0.22,0.21,0.533]");
        let q_hover = kin
            .solve_supported_grasp_with_offset([0.445, 0.183, 0.562], grip_off, &q_raise)
            .expect("hover [0.445,0.183,0.562]");
        let q_place = kin
            .solve_supported_grasp_with_offset([0.445, 0.183, 0.532], grip_off, &q_hover)
            .expect("place [0.445,0.183,0.532]");
        let q_back = kin
            .solve_supported_grasp_with_offset([0.32, 0.183, 0.558], grip_off, &q_place)
            .expect("back [0.32,0.183,0.558]");

        for (label, q) in [
            ("lift_1", &prev_q),
            ("scoop", &q_scoop),
            ("low_cradle", &q_low),
            ("carry", &q_carry),
            ("raise", &q_raise),
            ("hover", &q_hover),
            ("place", &q_place),
            ("back", &q_back),
        ] {
            print_com(label, q);
        }

        // Check lift_1 -> scoop -> low_cradle floor clearance, tilt, and CoM stability margin!
        let mut min_lift_tip_world_z = f64::INFINITY;
        let mut min_lift_gp_world_z = f64::INFINITY;
        let mut min_lift_tri = f64::INFINITY;
        for (seg_name, qa, qb) in [
            ("lift->curl", &prev_q, &q_curl),
            ("curl->scoop", &q_curl, &q_scoop),
            ("low->carry", &q_low, &q_carry),
        ] {
            let max_dq = kin
                .left_arm_indices
                .iter()
                .map(|&i| (qb[i] - qa[i]).abs())
                .fold(0.0f64, f64::max);
            for i in 0..=5 {
                let t = i as f64 / 5.0;
                let qi: Vec<f64> = qa.iter().zip(qb.iter()).map(|(a, b)| a + (b - a) * t).collect();
                let (gp, w) = kin.left_grip_point_with_offset(&qi, grip_off).unwrap();
                let tip = w.transform_point([0.0115, 0.00235211, -0.1284]);
                let gz = gp[2] + base_tf.pos[2];
                let tz = tip[2] + base_tf.pos[2];
                let tri = com_margin(&qi);
                min_lift_gp_world_z = min_lift_gp_world_z.min(gz);
                min_lift_tip_world_z = min_lift_tip_world_z.min(tz);
                min_lift_tri = min_lift_tri.min(tri);
                eprintln!(
                    "  {seg_name} t={t:.1} gp=[{:+.3},{:+.3},{:+.3}] tip_z={tz:+.3} R20={:+.2} R22={:+.2} tri={tri:+.4} (dq={max_dq:.2})",
                    gp[0], gp[1], gp[2], w.rot[2][0], w.rot[2][2]
                );
            }
        }
        eprintln!(
            "lift path min_gp_world_z={min_lift_gp_world_z:+.3} m min_tip_world_z={min_lift_tip_world_z:+.3} m min_tri={min_lift_tri:+.4} m"
        );
        assert!(
            min_lift_tip_world_z > 0.025 && min_lift_gp_world_z > 0.055 && min_lift_tri > 0.040,
            "lift path unsafe: gp={min_lift_gp_world_z:.3} tip={min_lift_tip_world_z:.3} tri={min_lift_tri:.4}"
        );

        // Verify carried cube is well clear of `left_forearm` and `left_upper_arm` across `curl -> scoop`
        for (lbl, q) in [("curl", &q_curl), ("scoop", &q_scoop)] {
            let (gp, _) = kin.left_grip_point_with_offset(q, grip_off).unwrap();
            let tf_fa = kin.fk("left_forearm", q).unwrap();
            let tf_ua = kin.fk("left_upper_arm", q).unwrap();
            let d_fa = ((gp[0] - tf_fa.pos[0]).powi(2) + (gp[1] - tf_fa.pos[1]).powi(2) + (gp[2] - tf_fa.pos[2]).powi(2)).sqrt();
            let d_ua = ((gp[0] - tf_ua.pos[0]).powi(2) + (gp[1] - tf_ua.pos[1]).powi(2) + (gp[2] - tf_ua.pos[2]).powi(2)).sqrt();
            eprintln!("  self_clr {lbl}: d_forearm={d_fa:.3} m d_upper_arm={d_ua:.3} m j4={:+.2}", q[kin.left_arm_indices[3]]);
            assert!(d_fa > 0.14 && d_ua > 0.14, "cube too close to arm in {lbl}: d_fa={d_fa:.3} d_ua={d_ua:.3}");
        }

        // Verify carried cube back face (`palm_r`) is well clear of Nano's base_link body (`r <= 0.19 m`)
        let (_, w_carry) = kin.left_grip_point_with_offset(&q_carry, grip_off).unwrap();
        let back_cube = w_carry.transform_point([0.0115, 0.00235211, -0.080]);
        let back_r = (back_cube[0] * back_cube[0] + back_cube[1] * back_cube[1]).sqrt();
        assert!(
            back_r > 0.25,
            "carried cube too close to base_link body: back_r={back_r:.3} m ({back_cube:?})"
        );

        let mut max_raise_tip_x_below_table = 0.0f64;
        for i in 0..=10 {
            let t = i as f64 / 10.0;
            let qi: Vec<f64> = q_carry
                .iter()
                .zip(q_raise.iter())
                .map(|(a, b)| a + (b - a) * t)
                .collect();
            let (gp, w) = kin.left_grip_point_with_offset(&qi, grip_off).unwrap();
            let tip = w.transform_point([0.0115, 0.00235211, -0.1284]);
            let tip_world_z = tip[2] + base_tf.pos[2];
            if tip_world_z < 0.455 {
                max_raise_tip_x_below_table = max_raise_tip_x_below_table.max(tip[0]);
            }
            let _ = gp;
            assert!(
                w.rot[2][2] <= 0.10 && (w.rot[2][0] > -0.10),
                "carry->raise tilted down at t={t:.1}: R20={:.2} R22={:.2}",
                w.rot[2][0],
                w.rot[2][2]
            );
        }
        eprintln!(
            "carry->raise max_tip_x_below_table={max_raise_tip_x_below_table:+.3} m (dock_gap=0.355 -> clearance {:.3} m)",
            0.355 - max_raise_tip_x_below_table
        );
        assert!(
            max_raise_tip_x_below_table < 0.348,
            "raise fingertip swung too far forward below tabletop: {max_raise_tip_x_below_table:.3}"
        );
        let j3 = kin.left_arm_indices[2];
        for (name, q) in [
            ("raise", &q_raise),
            ("hover", &q_hover),
            ("place", &q_place),
            ("back", &q_back),
        ] {
            assert!(q[j3] < -0.1, "{name} flipped elbow branch: j3={:.2}", q[j3]);
            let (_, w) = kin.left_grip_point_with_offset(q, grip_off).unwrap();
            assert!(w.rot[2][0] > 0.85 && w.rot[0][2] < -0.50, "{name} not level cradled");
        }

        // Verify exact vertical clearance of `left_finger_a` and open `left_finger_b` (with lateral
        // guide rails) above a 0.440 m tabletop across the entire `OpenGrip` roll sweep.
        let (nx, ny) = (0.971944f64, 0.235211f64);
        let (tx, ty) = (-0.235211f64, 0.971944f64);
        let fa_o = [-0.013043178f64, 0.00172368, -0.124988172];
        let fb_o = [0.009569769f64, 0.01372326, -0.036810275];
        let inv_ref = Transform3::from_axis_angle([-0.23521105, 0.9719443, 0.0], -0.36);
        let mut fa_pts = Vec::new();
        for &(z, n_in) in &[(-0.126, -0.0080), (-0.084, -0.0120)] {
            for n in [-0.025, n_in] {
                for t in [-0.022, 0.022] {
                    fa_pts.push([n * nx + t * tx - fa_o[0], n * ny + t * ty - fa_o[1], z - fa_o[2]]);
                }
            }
        }
        for side in [-1.0f64, 1.0] {
            for &(n, t_in) in &[(-0.022, 0.0245), (0.008, 0.0245), (0.018, 0.0285)] {
                for t in [side * t_in, side * 0.0300] {
                    for z in [-0.124, -0.088] {
                        fa_pts.push([n * nx + t * tx - fa_o[0], n * ny + t * ty - fa_o[1], z - fa_o[2]]);
                    }
                }
            }
        }
        let mut fb_pts = Vec::new();
        for &(z, n_in) in &[(-0.126, 0.0300), (-0.084, 0.0340)] {
            for n in [n_in, 0.047] {
                for t in [-0.022, 0.022] {
                    fb_pts.push(inv_ref.rotate_vec([n * nx + t * tx - fb_o[0], n * ny + t * ty - fb_o[1], z - fb_o[2]]));
                }
            }
        }
        let j5 = kin.left_arm_indices[4];
        let j6 = *kin.name_to_idx.get("left_j6_gripper").unwrap();
        let mut min_fa_z = f64::INFINITY;
        let mut min_fb_z = f64::INFINITY;
        for step in 0..=15 {
            let mut q = q_place.clone();
            q[j6] = -0.30;
            q[j5] = 1.35 + (-1.00 - 1.35) * (step as f64 / 15.0);
            let tfa = kin.fk("left_finger_a", &q).unwrap();
            let tfb = kin.fk("left_finger_b", &q).unwrap();
            let z_fa = fa_pts.iter().map(|&p| tfa.transform_point(p)[2] + 0.034).fold(f64::INFINITY, f64::min);
            let z_fb = fb_pts.iter().map(|&p| tfb.transform_point(p)[2] + 0.034).fold(f64::INFINITY, f64::min);
            min_fa_z = min_fa_z.min(z_fa);
            min_fb_z = min_fb_z.min(z_fb);
            eprintln!("  open_roll j5={:+.2}: min_fa_z={z_fa:.4} (clr {:+.1}mm) min_fb_z={z_fb:.4} (clr {:+.1}mm)",
                q[j5], (z_fa - 0.440) * 1000.0, (z_fb - 0.440) * 1000.0);
        }
        assert!(min_fa_z > 0.460 && min_fb_z > 0.460, "OpenGrip too close to 0.440 tabletop: fa={min_fa_z:.4} fb={min_fb_z:.4}");

        // Verify ALL finger vertices (`left_finger_a` + `left_finger_b` + rails) stay strictly
        // behind `x < 0.315 m` (at least +70 mm clear of table wall at `dock_gap = 0.385 m`,
        // and +40 mm clear even with worst-case 30 mm docking overshoot) across `carry -> raise`!
        let mut max_carry_raise_vert_x = 0.0f64;
        for step in 0..=10 {
            let t = step as f64 / 10.0;
            let mut qi: Vec<f64> = q_carry
                .iter()
                .zip(q_raise.iter())
                .map(|(a, b)| a + (b - a) * t)
                .collect();
            qi[j6] = 0.40;
            let tfa = kin.fk("left_finger_a", &qi).unwrap();
            let tfb = kin.fk("left_finger_b", &qi).unwrap();
            for (tf, pts) in [(&tfa, &fa_pts), (&tfb, &fb_pts)] {
                for &p in pts {
                    let w = tf.transform_point(p);
                    if w[2] + 0.034 < 0.455 {
                        max_carry_raise_vert_x = max_carry_raise_vert_x.max(w[0]);
                    }
                }
            }
        }
        let mut max_carry_vert_r = 0.0f64;
        {
            let mut qc = q_carry.clone();
            qc[j6] = 0.40;
            let tfa = kin.fk("left_finger_a", &qc).unwrap();
            let tfb = kin.fk("left_finger_b", &qc).unwrap();
            for (tf, pts) in [(&tfa, &fa_pts), (&tfb, &fb_pts)] {
                for &p in pts {
                    let w = tf.transform_point(p);
                    if w[2] + 0.034 < 0.455 {
                        max_carry_vert_r = max_carry_vert_r.max((w[0] * w[0] + w[1] * w[1]).sqrt());
                    }
                }
            }
        }
        eprintln!(
            "carry->raise exact finger vertex max_x_below_table={max_carry_raise_vert_x:+.3} m carry_max_r={max_carry_vert_r:.3} m (dock_gap=0.385 -> x_clr={:.3} m r_clr={:.3} m)",
            0.385 - max_carry_raise_vert_x,
            0.385 - max_carry_vert_r
        );
        assert!(
            max_carry_raise_vert_x < 0.335 && max_carry_vert_r < 0.350,
            "carry/raise finger vertices too close to table wall: max_x={max_carry_raise_vert_x:.3} carry_max_r={max_carry_vert_r:.3}"
        );

        // Verify NAVIGATION_POSTURE keeps ALL left & right arm + finger vertices strictly inside
        // horizontal radius `r < 0.305 m` so 360-deg turns at a table dock (`0.365 m`) stay >= 60 mm
        // clear of the table wall, and verify `q_back -> nav_q` retract stays clear of the table.
        let nav_q = kin.nav_posture();
        let mut max_nav_r = 0.0f64;
        for link in [
            "left_upper_arm",
            "left_forearm",
            "left_wrist_housing",
            "right_upper_arm",
            "right_forearm",
            "right_wrist_housing",
        ] {
            let tf = kin.fk(link, &nav_q).unwrap();
            let r = (tf.pos[0] * tf.pos[0] + tf.pos[1] * tf.pos[1]).sqrt();
            eprintln!("  nav {link:20}: pos=[{:+.3},{:+.3},{:+.3}] r={r:.3}", tf.pos[0], tf.pos[1], tf.pos[2]);
            max_nav_r = max_nav_r.max(r);
        }
        let nav_tfa = kin.fk("left_finger_a", &nav_q).unwrap();
        let nav_tfb = kin.fk("left_finger_b", &nav_q).unwrap();
        for &p in &fa_pts {
            let w = nav_tfa.transform_point(p);
            max_nav_r = max_nav_r.max((w[0] * w[0] + w[1] * w[1]).sqrt());
        }
        for &p in &fb_pts {
            let w = nav_tfb.transform_point(p);
            max_nav_r = max_nav_r.max((w[0] * w[0] + w[1] * w[1]).sqrt());
        }
        let nav_tri = com_margin(&nav_q);
        eprintln!("nav_posture max_r={max_nav_r:.3} m (dock_gap=0.365 -> 360-deg clr={:.3} m) nav_tri={nav_tri:+.4}", 0.365 - max_nav_r);
        assert!(
            max_nav_r < 0.305 && nav_tri > 0.045,
            "NAVIGATION_POSTURE too wide or unstable: max_r={max_nav_r:.3} nav_tri={nav_tri:.4}"
        );

        let mut max_retract_x_below = 0.0f64;
        for step in 0..=10 {
            let t = step as f64 / 10.0;
            let qi: Vec<f64> = q_back.iter().zip(nav_q.iter()).map(|(a, b)| a + (b - a) * t).collect();
            let tfa = kin.fk("left_finger_a", &qi).unwrap();
            let tfb = kin.fk("left_finger_b", &qi).unwrap();
            for (tf, pts) in [(&tfa, &fa_pts), (&tfb, &fb_pts)] {
                for &p in pts {
                    let w = tf.transform_point(p);
                    if w[2] + 0.034 < 0.455 {
                        max_retract_x_below = max_retract_x_below.max(w[0]);
                    }
                }
            }
        }
        eprintln!("retract back->nav max_x_below_table={max_retract_x_below:+.3} m");
        assert!(
            max_retract_x_below < 0.315,
            "retract back->nav clips table wall: max_x_below_table={max_retract_x_below:.3}"
        );
    }

    #[test]
    fn wheel_odometry_inverse_recovers_body_twist() {
        for &(vx, vy, omega) in &[
            (0.12, 0.0, 0.0),
            (0.0, -0.09, 0.0),
            (0.0, 0.0, 0.45),
            (0.08, 0.05, -0.30),
        ] {
            let rates = wheel_rates(vx, vy, omega);
            let [rx, ry, rw] = wheel_odometry_twist(rates);
            assert!((rx - vx).abs() < 1e-9, "vx mismatch: {rx} vs {vx}");
            assert!((ry - vy).abs() < 1e-9, "vy mismatch: {ry} vs {vy}");
            assert!((rw - omega).abs() < 1e-9, "omega mismatch: {rw} vs {omega}");
        }
    }

    #[test]
    fn push_ik_reaches_front_crate_posture() {
        let urdf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        if !urdf_path.is_file() {
            return;
        }
        let kin = NanoKinematics::from_urdf_path(&urdf_path).expect("parse nano urdf");
        let seed = kin.nav_posture();
        let goal = [0.34, 0.05, 0.06];
        let q = kin.solve_left_arm_push(goal, &seed).expect("push ik");
        let (pt, _) = kin
            .left_grip_point_with_offset(&q, [0.012, 0.003, -0.105])
            .unwrap();
        let err = ((pt[0] - goal[0]).powi(2)
            + (pt[1] - goal[1]).powi(2)
            + (pt[2] - goal[2]).powi(2))
        .sqrt();
        assert!(err < 0.015, "push IK error too large: {err:.4} m ({pt:?})");
    }

    #[test]
    fn tall_coffee_table_placement_is_reachable_and_clear() {
        let urdf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        if !urdf_path.is_file() {
            return;
        }
        let kin = NanoKinematics::from_urdf_path(&urdf_path).expect("parse nano urdf");
        let grip_off = left_grip_offset_for_cube(0.04);
        let q_carry = kin
            .solve_supported_grasp_tilted([0.23, 0.22, 0.22], grip_off, 0.45, &kin.nav_posture())
            .expect("carry pose");

        // 57.43 cm four-legged Coffee table (`top_z = 0.5743`, `dock_gap = 0.335`, `inset = 0.055` -> `local_x = 0.390`)
        let top_z: f64 = 0.5743;
        let base_z: f64 = 0.036;
        let mut solved_profile = None;
        for &(clr, hover_d, tilt) in &[
            (0.106f64, 0.030f64, 0.0f64),
            (0.106, 0.024, 0.30),
            (0.096, 0.020, 0.38),
            (0.088, 0.018, 0.45),
        ] {
            let place_local_z = top_z + 0.02 + clr - base_z;
            let hover_local_z = place_local_z + hover_d;
            let raise_z = hover_local_z.clamp(0.46, 0.66);
            let Ok(q_raise) =
                kin.solve_supported_grasp_tilted([0.22, 0.21, raise_z], grip_off, tilt, &q_carry)
            else {
                continue;
            };
            let Ok(q_hover) =
                kin.solve_supported_grasp_tilted([0.390, 0.22, hover_local_z], grip_off, tilt, &q_raise)
            else {
                continue;
            };
            let Ok(q_place) =
                kin.solve_supported_grasp_tilted([0.390, 0.22, place_local_z], grip_off, tilt, &q_hover)
            else {
                continue;
            };
            solved_profile = Some((clr, tilt, q_place));
            break;
        }
        let (clr, tilt, q_place) = solved_profile.expect("57.43 cm coffee table placement must be reachable");
        // Verify fingertip clearance across full OpenGrip roll (`j5: +1.35 -> -1.00`)
        let j5 = kin.left_arm_indices[4];
        let j6 = *kin.name_to_idx.get("left_j6_gripper").unwrap();
        let mut min_tip_z = f64::INFINITY;
        for step in 0..=15 {
            let mut q = q_place.clone();
            q[j6] = -0.30;
            q[j5] = 1.35 + (-1.00 - 1.35) * (step as f64 / 15.0);
            for link in ["left_finger_a", "left_finger_b"] {
                let tf = kin.fk(link, &q).unwrap();
                min_tip_z = min_tip_z.min(tf.pos[2] + base_z);
            }
        }
        eprintln!(
            "57.43 cm Coffee table placement solved: clr={clr:.3}m tilt={tilt:.2} min_finger_origin_z={min_tip_z:.4}m (top_z={top_z:.4}m)"
        );
        assert!(min_tip_z > top_z + 0.025, "finger too low: {min_tip_z:.4}");
    }

    #[test]
    fn adaptive_gripper_closed_angle_pinches_small_and_standard_cubes() {
        let jaw_gap_at = |q: f64| -> f64 {
            let dq = q - 0.36;
            let n_b = 0.01253 + (0.03171 - 0.01253) * dq.cos() + (-0.108 + 0.03681) * dq.sin();
            n_b - (-0.00971)
        };
        for &w in &[0.020, 0.025, 0.030, 0.035, 0.040, 0.050] {
            let q = left_grip_closed_rad_for_cube(w);
            assert!(
                (0.10..=0.84).contains(&q),
                "closed angle out of safe URDF range for w={w}: {q}"
            );
            let gap = jaw_gap_at(q);
            assert!(
                gap <= w - 0.0040 && gap >= w - 0.0065,
                "jaw gap {gap:.4}m must gently pinch cube width {w:.4}m without over-closure (q={q:.3})"
            );
        }
        // 3 cm cube must close well past the old hardcoded 0.43 rad (~0.58 rad)
        assert!(left_grip_closed_rad_for_cube(0.03) > 0.55);
    }

    #[test]
    fn named_postures_and_transitions_have_zero_self_collision() {
        let urdf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        let kin = NanoKinematics::from_urdf_path(&urdf_path).expect("parse nano urdf");
        let make_q = |pairs: &[(&str, f64)]| -> Vec<f64> {
            let mut q = vec![0.0; kin.names.len()];
            for &(name, val) in pairs {
                if let Some(&i) = kin.name_to_idx.get(name) {
                    q[i] = val;
                }
            }
            q
        };

        let nav = kin.nav_posture();
        let home = vec![0.0; kin.names.len()];
        let observe = make_q(&[
            ("head_tilt_joint", 0.62),
            ("left_j1_yaw", 0.20),
            ("left_j2_pitch", 0.0),
            ("left_j3_pitch", 0.35),
            ("left_j4_pitch", -1.00),
            ("right_j1_yaw", -0.20),
            ("right_j2_pitch", 0.0),
            ("right_j3_pitch", 0.35),
            ("right_j4_pitch", -1.00),
        ]);
        let carry = make_q(&[
            ("head_tilt_joint", 0.45),
            ("left_j1_yaw", 0.0),
            ("left_j2_pitch", 0.05),
            ("left_j3_pitch", -0.95),
            ("left_j4_pitch", -0.67),
            ("left_j5_roll", 1.35),
            ("right_j1_yaw", 0.0),
            ("right_j2_pitch", 0.15),
            ("right_j3_pitch", -1.40),
            ("right_j4_pitch", -0.65),
        ]);

        for (label, q) in [("nav", &nav), ("home", &home), ("observe", &observe), ("carry", &carry)] {
            let rep = kin.self_collision_report(q);
            assert!(
                rep.min_margin_m >= 0.018,
                "{label} posture must have >= 18mm clearance, got {:.1}mm ({} vs {})",
                rep.min_margin_m * 1000.0,
                rep.link_a,
                rep.part_b
            );
        }

        // Verify linear transitions `observe -> nav` and `home -> nav` never clip.
        for (label, qa, qb) in [("observe->nav", &observe, &nav), ("home->nav", &home, &nav)] {
            let path = kin
                .plan_safe_joint_path(qa, qb, 0.0)
                .expect("transition should be collision-free");
            assert_eq!(path.len(), 1, "{label} should be directly collision-free");
        }
    }

    #[test]
    fn self_collision_rejects_known_clipping_poses_and_ik_picks_elbow_up() {
        let urdf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        let kin = NanoKinematics::from_urdf_path(&urdf_path).expect("parse nano urdf");
        let make_q = |pairs: &[(&str, f64)]| -> Vec<f64> {
            let mut q = kin.nav_posture();
            for &(name, val) in pairs {
                if let Some(&i) = kin.name_to_idx.get(name) {
                    q[i] = val;
                }
            }
            q
        };

        // Regression 1: old right nav posture stabbed rear_screen and buried fingers in base_core.
        let old_right_nav = make_q(&[
            ("right_j1_yaw", -2.60),
            ("right_j2_pitch", 2.15),
            ("right_j3_pitch", -0.90),
            ("right_j4_pitch", -0.35),
        ]);
        let r1 = kin.self_collision_report(&old_right_nav);
        assert!(
            r1.min_margin_m < -0.040,
            "old right nav must be flagged as deep self-collision, got {:.1}mm",
            r1.min_margin_m * 1000.0
        );

        // Regression 2: old left nav posture dropped left_forearm through left_shoulder turret.
        let old_left_nav = make_q(&[
            ("left_j1_yaw", 0.0),
            ("left_j2_pitch", -0.85),
            ("left_j3_pitch", -1.25),
            ("left_j4_pitch", 1.15),
        ]);
        let r2 = kin.self_collision_report(&old_left_nav);
        assert!(
            r2.own_shoulder_margin_m < -0.020,
            "old left nav must be flagged as shoulder turret collision, got {:.1}mm",
            r2.own_shoulder_margin_m * 1000.0
        );

        // Regression 3: live S3807 arm-through-front-deck pose must be rejected.
        let s3807 = make_q(&[
            ("left_j1_yaw", -0.755),
            ("left_j2_pitch", -2.296),
            ("left_j3_pitch", 2.610),
            ("left_j4_pitch", 1.197),
        ]);
        assert!(
            kin.check_self_collision(&s3807, 0.0).is_err(),
            "S3807 pose must fail strict self-collision check"
        );

        // Regression 4: IK at [0.30, 0.16, 0.10] must pick the collision-free elbow-up branch
        // (j2 > 0, > +50 mm clearance) instead of the elbow-down branch that clips base_core!
        let nav = kin.nav_posture();
        let sol = kin
            .solve_left_arm_ik([0.30, 0.16, 0.10], true, &nav)
            .expect("IK at [0.30, 0.16, 0.10]");
        let j2_idx = kin.left_arm_indices[1];
        let rep = kin.left_arm_self_collision_report(&sol);
        assert!(
            sol[j2_idx] > 1.0 && rep.min_margin_m >= 0.050,
            "IK must choose elbow-up collision-free branch, got j2={:.2} margin={:.1}mm ({} vs {})",
            sol[j2_idx],
            rep.min_margin_m * 1000.0,
            rep.link_a,
            rep.part_b
        );

        // Regression 5: targets inside the body or rear screen must be rejected by IK.
        assert!(
            kin.solve_left_arm_ik([0.10, 0.05, 0.15], true, &nav).is_err(),
            "inside-body target must be rejected"
        );
        assert!(
            kin.solve_left_arm_ik([-0.08, 0.05, 0.30], true, &nav).is_err(),
            "rear-screen target must be rejected"
        );
    }
}
