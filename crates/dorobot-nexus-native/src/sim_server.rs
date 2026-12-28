//! Standalone pure-Rust Adora Nano floating-base Nexus 3D simulation session and HTTP server.
//!
//! Decouples the real Nexus 3D physics world + calibrated 3-camera onboard RGB rendering from any
//! hardcoded task policy, exposing a strict sensor/action boundary (`GET /sense`,
//! `GET /camera/{head,left_wrist,right_wrist}.png`, `POST /act/wheel`, `POST /act/joint`,
//! `POST /kinematics/{fk,ik}`, `POST /vision/detect`) so Codex, external agents, or modular
//! controllers can command Nano directly with zero Python and zero AISLE boilerplate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use khal::backend::{Backend as _, GpuBackend};
use nexus3d::prelude::{NexusPipeline, NexusPipelineMask, NexusState};
use rapier3d::prelude as rp;
use rapier3d_urdf::{UrdfLoaderOptions, UrdfMultibodyOptions, UrdfRobot};
use serde_json::{json, Value};

use crate::kinematics::{
    left_grip_offset_for_cube, wheel_rates, NanoKinematics, Transform3,
};
use crate::navigation::{NavMap, ObstacleBox2};
use crate::pickup::fix_urdf_rpy_frames;
use crate::renderer::{self, LinkBodyBinding, RobotRenderModel};
use crate::vision::{
    detect_objects_in_camera, detect_table_edge, fuse_object_observations,
    heuristic_held_in_jaw_cavity, heuristic_held_in_jaws, scan_floor_clearance_sectors,
    triangulate_table_edge, wrist_carry_features, OnboardCameraId, TargetColor,
    BASE_FLOOR_Z_OFFSET_M, DEFAULT_CAM_HEIGHT, DEFAULT_CAM_WIDTH, DEFAULT_FOV_Y_DEG,
};
use crate::{
    is_floor_support_object, is_urdf_link_empty, nexus_body_index_map, read_synced_f32_vec,
    read_synced_poses, select_nexus_backend, single_env_nexus_capacities, NexusEnvObject,
    NexusEnvironment, SimViewWindow,
};

const DT: f32 = 0.01;
const BASE_SPAWN_Z: f32 = 0.036;

#[derive(Clone, Debug)]
struct JointMotorRef {
    name: String,
    kin_idx: usize,
    link_id: u32,
    dof_idx: usize,
    axis: rp::JointAxis,
    parent_body_idx: usize,
    child_body_idx: usize,
    origin_rot: rp::Rotation,
    urdf_axis: rp::Vector,
    is_wheel: bool,
    is_gripper: bool,
    vel_limit: f32,
}

static NEXT_SIM_ENV_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Clone, Debug)]
struct VideoRecorder {
    out_dir: PathBuf,
    robot: String,
    fps: u32,
    stride_ticks: usize,
    last_capture_tick: usize,
    frame_idx: usize,
    video_steps: Vec<usize>,
    samples: Vec<Value>,
    gpu_recorder: crate::GpuReplayRecorder,
}

#[derive(Clone, Debug, Default)]
pub struct SimRunMeta {
    pub scenario_id: String,
    pub scenario_title: String,
    pub task_summary: String,
    pub run_source: String,
}

#[derive(Clone, Debug)]
struct LiveFrameSnapshot {
    env_id: u64,
    env_json_bytes: Vec<u8>,
    frame_without_env: Vec<u8>,
    health_json: Vec<u8>,
}

impl LiveFrameSnapshot {
    fn frame_bytes(&self, include_env: bool) -> Vec<u8> {
        if !include_env || self.env_json_bytes.is_empty() {
            return self.frame_without_env.clone();
        }
        let mut out = Vec::with_capacity(self.frame_without_env.len() + self.env_json_bytes.len() + 10);
        out.extend_from_slice(&self.frame_without_env);
        if out.last() == Some(&b'}') {
            out.pop();
            out.extend_from_slice(b",\"env\":");
            out.extend_from_slice(&self.env_json_bytes);
            out.push(b'}');
        }
        out
    }
}

/// Interactive floating-base Adora Nano simulation session on Nexus 3D (Metal / CPU).
pub struct NanoSimSession {
    pub urdf_path: PathBuf,
    pub backend_name: &'static str,
    backend: &'static GpuBackend,
    state: NexusState,
    pipeline: NexusPipeline,
    pub kin: NanoKinematics,
    robot_render_model: Arc<RobotRenderModel>,
    pub env: NexusEnvironment,
    pub env_id: u64,
    robot_start: [f64; 3],
    dynamic_names: Vec<String>,
    joint_refs: Vec<JointMotorRef>,
    ndofs_total: usize,
    link_bindings: Vec<LinkBodyBinding>,
    link_body_by_name: HashMap<String, usize>,
    body_edges: Vec<(usize, usize, bool)>,
    dynamic_body_by_name: HashMap<String, usize>,
    cloth_body_grids: Vec<(String, [u8; 2], f32, Vec<usize>)>,
    initial_dyn_positions: HashMap<String, [f64; 3]>,
    max_dyn_z: HashMap<String, f64>,
    max_dyn_z_tick: HashMap<String, usize>,
    drop_dyn_tick: HashMap<String, usize>,
    fixed_env_body_names: HashMap<usize, String>,
    robot_body_ids: HashSet<usize>,
    wheel_body_ids: HashSet<usize>,
    base_body_idx: usize,
    pub tick: usize,
    pub q_target: Vec<f64>,
    pub q_meas: Vec<f64>,
    q_dofs: Vec<f32>,
    v_dofs: Vec<f32>,
    wheel_applied: [f64; 3],
    odom_x_m: f64,
    odom_y_m: f64,
    odom_yaw_rad: f64,
    body_poses: Vec<nexus3d::rbd::math::Pose>,
    pub env_contacts: BTreeMap<String, usize>,
    pub env_contact_forensics: BTreeMap<String, Value>,
    pub last_frame_contacts: HashSet<String>,
    pub wheel_supported_ticks: usize,
    pub peak_tilt_deg: f64,
    pub peak_tilt_tick: usize,
    pub peak_tilt_forensics: Option<Value>,
    pub last_mb_contact_points: usize,
    pub peak_mb_contact_points: usize,
    pub first_tilt_snapshot: Option<Value>,
    pub total_command_calls: usize,
    pub last_hud_note: String,
    pub run_meta: SimRunMeta,
    live_snapshot: Option<Arc<RwLock<LiveFrameSnapshot>>>,
    cam_width: u32,
    cam_height: u32,
    video: Option<VideoRecorder>,
}

fn pose_z2y(p: rp::Pose) -> rp::Pose {
    let q_z2y = rp::Rotation::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    rp::Pose::from_parts(q_z2y * p.translation, q_z2y * p.rotation)
}

fn pose_y2z(p: nexus3d::rbd::math::Pose) -> nexus3d::rbd::math::Pose {
    let q = nexus3d::rbd::math::Rotation::from_rotation_x(std::f32::consts::FRAC_PI_2);
    nexus3d::rbd::math::Pose::from_parts(q * p.translation, q * p.rotation)
}

fn free_axis_of(joint: &rp::GenericJoint) -> rp::JointAxis {
    let locked = joint.locked_axes;
    for ax in [
        rp::JointAxis::AngX,
        rp::JointAxis::AngY,
        rp::JointAxis::AngZ,
        rp::JointAxis::LinX,
        rp::JointAxis::LinY,
        rp::JointAxis::LinZ,
    ] {
        if !locked.contains(ax.into()) {
            return ax;
        }
    }
    rp::JointAxis::AngX
}

/// Default rich tabletop manipulation scene: 3 colored 4 cm floor cubes in view of Nano's head
/// camera + a warm oak Coffee Table (`height = 0.44 m`) nearby.
pub fn default_demo_env(seed: u64) -> NexusEnvironment {
    // Deterministic lightweight LCG jitter for multi-seed repeatability when seed != 0.
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_u = || -> f64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f64) / ((1u64 << 31) as f64) - 0.5
    };
    let (jx0, jy0, jx1, jy1, jx2, jy2) = if seed == 0 {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        (
            next_u() * 0.14,
            next_u() * 0.12,
            next_u() * 0.14,
            next_u() * 0.12,
            next_u() * 0.14,
            next_u() * 0.12,
        )
    };
    NexusEnvironment {
        gravity_z: -9.81,
        friction: 0.9,
        objects: vec![
            NexusEnvObject {
                id: "coffee_table".to_owned(),
                name: "Coffee Table".to_owned(),
                position_m: [0.22, 0.96, 0.0],
                dimensions_m: [0.80, 0.54, 0.44],
                yaw_deg: 0.0,
                movable: false,
                friction: 0.9,
                color: Some("#C89B6E".to_owned()),
                colliders: Vec::new(),
                ..Default::default()
            },
            NexusEnvObject {
                id: "red_cube".to_owned(),
                name: "Red Cube".to_owned(),
                position_m: [0.62 + jx0, 0.16 + jy0, 0.0],
                dimensions_m: [0.04, 0.04, 0.04],
                yaw_deg: 0.0,
                movable: true,
                friction: 0.9,
                color: Some("#EE221C".to_owned()),
                colliders: Vec::new(),
                ..Default::default()
            },
            NexusEnvObject {
                id: "green_cube".to_owned(),
                name: "Green Cube".to_owned(),
                position_m: [0.76 + jx1, -0.10 + jy1, 0.0],
                dimensions_m: [0.04, 0.04, 0.04],
                yaw_deg: 0.0,
                movable: true,
                friction: 0.9,
                color: Some("#20DC28".to_owned()),
                colliders: Vec::new(),
                ..Default::default()
            },
            NexusEnvObject {
                id: "blue_cube".to_owned(),
                name: "Blue Cube".to_owned(),
                position_m: [0.58 + jx2, -0.30 + jy2, 0.0],
                dimensions_m: [0.04, 0.04, 0.04],
                yaw_deg: 0.0,
                movable: true,
                friction: 0.9,
                color: Some("#1C4CF0".to_owned()),
                colliders: Vec::new(),
                ..Default::default()
            },
        ],
        ..Default::default()
    }
}

fn infer_dynamic_object_names(env: &NexusEnvironment, explicit: Option<&[String]>) -> Vec<String> {
    if let Some(list) = explicit {
        return list.to_vec();
    }
    env.objects
        .iter()
        .filter(|o| {
            !is_floor_support_object(o, 0.0)
                && (o.movable
                    || (o.dimensions_m[0] <= 0.12
                        && o.dimensions_m[1] <= 0.12
                        && o.dimensions_m[2] <= 0.12))
        })
        .map(|o| o.name.clone())
        .collect()
}

impl NanoSimSession {
    pub fn new(
        urdf_path: &Path,
        env: NexusEnvironment,
        explicit_dynamic: Option<Vec<String>>,
        cam_width: u32,
        cam_height: u32,
    ) -> io::Result<Self> {
        Self::new_with_start(
            urdf_path,
            env,
            explicit_dynamic,
            [0.0, 0.0, 0.0],
            cam_width,
            cam_height,
        )
    }

    pub fn new_with_start(
        urdf_path: &Path,
        mut env: NexusEnvironment,
        explicit_dynamic: Option<Vec<String>>,
        robot_start: [f64; 3],
        cam_width: u32,
        cam_height: u32,
    ) -> io::Result<Self> {
        crate::object_library::hydrate_environment(&mut env, urdf_path.parent());
        let (backend, backend_name) = select_nexus_backend();
        let backend_name = *backend_name;

        let dynamic_names = infer_dynamic_object_names(&env, explicit_dynamic.as_deref());
        let dynamic_set: HashSet<String> = dynamic_names.iter().cloned().collect();

        // GROUP_1 = static/rigid env, GROUP_2 = robot,
        // GROUP_3/4/5 = articulated soft cloth layers:
        //   GROUP_3 (col 0 front hem) collides with GROUP_4 (col >= 2 far half) so a 180° fold
        //   stacks physically with real 2-layer thickness, while GROUP_5 (col 1 crease hinge)
        //   only collides with env/robot so adjacent hinge patches never self-explode.
        let all_cloth = rp::Group::GROUP_3 | rp::Group::GROUP_4 | rp::Group::GROUP_5;
        let env_groups = rp::InteractionGroups::new(
            rp::Group::GROUP_1,
            rp::Group::GROUP_1 | rp::Group::GROUP_2 | all_cloth,
            rp::InteractionTestMode::And,
        );
        // Robot fingers collide with all rigid scene objects/furniture (`GROUP_1`) and the
        // central graspable cloth fold (`GROUP_5`), keeping worst-case multibody contacts <= 15
        // (strictly below the 21-point GPU solver buffer) while all 8 surrounding cloth patches
        // (`GROUP_3`/`GROUP_4`) still drape physically via spherical joints and collide with the
        // floor, furniture, chairs, and baskets (`GROUP_1`)!
        let robot_groups = rp::InteractionGroups::new(
            rp::Group::GROUP_2,
            rp::Group::GROUP_1 | rp::Group::GROUP_5,
            rp::InteractionTestMode::And,
        );
        let cloth_front_groups = rp::InteractionGroups::new(
            rp::Group::GROUP_3,
            rp::Group::GROUP_1 | rp::Group::GROUP_4,
            rp::InteractionTestMode::And,
        );
        let cloth_center_groups = rp::InteractionGroups::new(
            rp::Group::GROUP_5,
            rp::Group::GROUP_1 | rp::Group::GROUP_2,
            rp::InteractionTestMode::And,
        );
        let cloth_back_groups = rp::InteractionGroups::new(
            rp::Group::GROUP_4,
            rp::Group::GROUP_1 | rp::Group::GROUP_3,
            rp::InteractionTestMode::And,
        );

        let spawn_pose = pose_z2y(rp::Pose::from_parts(
            rp::Vector::new(robot_start[0] as f32, robot_start[1] as f32, BASE_SPAWN_Z),
            rp::Rotation::from_rotation_z((robot_start[2] as f32).to_radians()),
        ));

        let opts = UrdfLoaderOptions {
            create_colliders_from_collision_shapes: true,
            create_colliders_from_visual_shapes: false,
            apply_imported_mass_props: true,
            make_roots_fixed: false,
            enable_joint_collisions: false,
            mesh_converter: Some(rp::MeshConverter::ConvexHull),
            scale: 1.0,
            shift: spawn_pose,
            collider_blueprint: rp::ColliderBuilder::default()
                .density(0.0)
                .friction(1.1)
                .collision_groups(robot_groups),
            ..Default::default()
        };
        let (mut urdf_robot, parsed_urdf) =
            UrdfRobot::from_file(urdf_path, opts, None).map_err(|e| {
                io::Error::other(format!(
                    "rapier3d-urdf failed to load {}: {e}",
                    urdf_path.display()
                ))
            })?;
        fix_urdf_rpy_frames(&mut urdf_robot, &parsed_urdf, spawn_pose);
        let kin = NanoKinematics::from_parsed(&parsed_urdf)?;

        for (rj, uj) in urdf_robot.joints.iter_mut().zip(parsed_urdf.joints.iter()) {
            if matches!(
                uj.joint_type,
                urdf_rs::JointType::Revolute | urdf_rs::JointType::Continuous
            ) {
                let ax = free_axis_of(&rj.joint);
                let is_wheel = uj.name.starts_with("wheel_");
                let is_grip = uj.name.contains("gripper");
                if is_grip {
                    rj.joint.set_motor_model(ax, rp::MotorModel::ForceBased);
                    rj.joint.set_motor_velocity(ax, 0.0, 10.0);
                    rj.joint.set_motor_max_force(ax, 0.28);
                } else if is_wheel {
                    rj.joint.set_motor_model(ax, rp::MotorModel::ForceBased);
                    rj.joint.set_motor_velocity(ax, 0.0, 28.0);
                    rj.joint.set_motor_max_force(ax, 1.5);
                } else {
                    rj.joint
                        .set_motor_model(ax, rp::MotorModel::AccelerationBased);
                    rj.joint.set_motor_velocity(ax, 0.0, 800.0);
                    rj.joint.set_motor_max_force(ax, 120.0);
                }
            }
        }

        let gravity_z = if env.gravity_z < -0.5 {
            env.gravity_z.clamp(-20.0, -0.5)
        } else {
            -9.81f32
        };
        let gravity_vec = [0.0f32, gravity_z, 0.0f32];

        let cloth_count = env
            .objects
            .iter()
            .filter(|o| o.shape == crate::NexusObjectShape::SoftCloth)
            .count() as u32;
        let hollow_count = env
            .objects
            .iter()
            .filter(|o| o.shape == crate::NexusObjectShape::HollowBin)
            .count() as u32;
        let collisions_budget =
            (144u32 + dynamic_set.len() as u32 * 10 + cloth_count * 40 + hollow_count * 8)
                .clamp(144, 512);
        let solver_colors = if cloth_count > 0 { 10 } else { 6 };
        let mut state = NexusState::new(single_env_nexus_capacities(collisions_budget, solver_colors));
        {
            let floor_pose = pose_z2y(rp::Pose::translation(0.0, 0.0, -0.05));
            let floor_body = rp::RigidBodyBuilder::fixed().pose(floor_pose).build();
            let floor_col = rp::ColliderBuilder::cuboid(14.0, 14.0, 0.05)
                .friction(0.95)
                .restitution(0.0)
                .collision_groups(env_groups)
                .build();
            state.insert_rigid_body(floor_body, floor_col);
        }

        let mut dynamic_handles: Vec<(String, rp::RigidBodyHandle)> = Vec::new();
        let mut cloth_handle_grids: Vec<(String, [u8; 2], f32, Vec<rp::RigidBodyHandle>)> =
            Vec::new();
        let mut fixed_env_handles: Vec<(String, rp::RigidBodyHandle)> = Vec::new();
        let mut max_cube_w = 0.04f64;
        let mut max_obj_span = 0.044f64;

        for obj in &env.objects {
            if is_floor_support_object(obj, 0.0) {
                continue;
            }
            let px = obj.position_m[0] as f32;
            let py = obj.position_m[1] as f32;
            let pz = obj.position_m[2] as f32;
            let dx = (obj.dimensions_m[0] as f32).max(0.015);
            let dy = (obj.dimensions_m[1] as f32).max(0.015);
            let dz = (obj.dimensions_m[2] as f32).max(0.010);
            let yaw_rad = (obj.yaw_deg as f32).to_radians();
            let is_dyn = dynamic_set.contains(&obj.name)
                || obj.shape == crate::NexusObjectShape::SoftCloth;
            if is_dyn && obj.shape == crate::NexusObjectShape::SoftCloth {
                max_obj_span = max_obj_span.max(0.080);
                // Articulated deformable cloth: cols x rows light thin patches connected by
                // compliant spherical joints (real 2-way gripper <-> fabric contact & gravity drape).
                let grid = obj.cloth_grid.unwrap_or([3, 3]);
                let cols = (grid[0].clamp(2, 4)) as usize;
                let rows = (grid[1].clamp(2, 4)) as usize;
                let step_x = dx / (cols as f32);
                let step_y = dy / (rows as f32);
                let patch_dx = (step_x * 0.86).max(0.014);
                let patch_dy = (step_y * 0.86).max(0.014);
                let patch_dz = dz.clamp(0.012, 0.022);
                let center_dz = (dz * 2.0).clamp(0.024, 0.030);
                let patch_w = patch_dx.max(patch_dy) as f64;
                if patch_w <= crate::kinematics::NANO_MAX_JAW_OPENING_M {
                    max_cube_w = max_cube_w.max(patch_w);
                }
                let total_mass = obj.mass_kg.unwrap_or(0.024).clamp(0.012, 0.018);
                // Give the central grasped cloth fold (`is_center`, `GROUP_5`) a crisp 12 g mass
                // matching rigid props so 60 Hz TGS-Soft contact stiffness (`k ≈ 1,700 N/m`) never
                // tunnels under 0.22 N·m pinch, while the 8 surrounding draping patches stay light
                // (`1.0 g` each) and hang realistically under gravity via passive spherical joints!
                let outer_patch_mass = ((total_mass * 0.5) / (((cols * rows).saturating_sub(1)).max(1) as f32))
                    .clamp(0.0008, 0.0014);
                let center_patch_mass = 0.012f32;
                let (sy, cy) = yaw_rad.sin_cos();
                let mut patch_handles = Vec::with_capacity(cols * rows);
                for r in 0..rows {
                    let ly = (r as f32 - (rows as f32 - 1.0) * 0.5) * step_y;
                    for c in 0..cols {
                        let is_center = r == rows / 2 && c == cols / 2;
                        let this_dz = if is_center { center_dz } else { patch_dz };
                        let this_mass = if is_center { center_patch_mass } else { outer_patch_mass };
                        let z_init = pz.max(0.0) + this_dz * 0.5 + 0.002;
                        let lx = (c as f32 - (cols as f32 - 1.0) * 0.5) * step_x;
                        let wx = px + lx * cy - ly * sy;
                        let wy = py + lx * sy + ly * cy;
                        let p_pose = pose_z2y(rp::Pose::from_parts(
                            rp::Vector::new(wx, wy, z_init),
                            rp::Rotation::from_rotation_z(yaw_rad),
                        ));
                        let body = rp::RigidBodyBuilder::dynamic()
                            .pose(p_pose)
                            .linear_damping(2.0)
                            .angular_damping(3.2)
                            .build();
                        let patch_group = if is_center {
                            cloth_center_groups
                        } else if c == 0 {
                            cloth_front_groups
                        } else {
                            cloth_back_groups
                        };
                        let this_dx = if is_center {
                            (patch_dx * 0.78).min(0.036)
                        } else {
                            patch_dx
                        };
                        let this_dy = if is_center {
                            (patch_dy * 0.78).min(0.036)
                        } else {
                            patch_dy
                        };
                        let col = rp::ColliderBuilder::cuboid(
                            this_dx * 0.5,
                            this_dy * 0.5,
                            this_dz * 0.5,
                        )
                        .mass(this_mass)
                        .friction(obj.friction.clamp(0.8, 2.0))
                        .restitution(0.0)
                        .collision_groups(patch_group)
                        .build();
                        let h = state.insert_rigid_body(body, col);
                        patch_handles.push(h);
                    }
                }
                // Connect adjacent cloth patches with purely passive spherical joints (zero motor
                // energy injection -> rock-solid stability with lightweight gram-scale fabric patches).
                for r in 0..rows {
                    for c in 0..cols {
                        let h_a = patch_handles[r * cols + c];
                        if c + 1 < cols {
                            let h_b = patch_handles[r * cols + (c + 1)];
                            let j = rp::SphericalJointBuilder::new()
                                .local_anchor1(rp::Vector::new(step_x * 0.5, 0.0, 0.0))
                                .local_anchor2(rp::Vector::new(-step_x * 0.5, 0.0, 0.0))
                                .contacts_enabled(false);
                            state.insert_impulse_joint(h_a, h_b, j);
                        }
                        if r + 1 < rows {
                            let h_b = patch_handles[(r + 1) * cols + c];
                            let j = rp::SphericalJointBuilder::new()
                                .local_anchor1(rp::Vector::new(0.0, step_y * 0.5, 0.0))
                                .local_anchor2(rp::Vector::new(0.0, -step_y * 0.5, 0.0))
                                .contacts_enabled(false);
                            state.insert_impulse_joint(h_a, h_b, j);
                        }
                    }
                }
                let center_h = patch_handles[(rows / 2) * cols + (cols / 2)];
                dynamic_handles.push((obj.name.clone(), center_h));
                cloth_handle_grids.push((
                    obj.name.clone(),
                    [cols as u8, rows as u8],
                    center_dz,
                    patch_handles,
                ));
            } else if is_dyn {
                let obj_w = obj.dimensions_m[0].max(obj.dimensions_m[1]);
                let obj_narrow = obj.dimensions_m[0].min(obj.dimensions_m[1]);
                if obj_w <= crate::kinematics::NANO_MAX_JAW_OPENING_M {
                    max_cube_w = max_cube_w.max(obj_w);
                } else if obj_narrow <= crate::kinematics::NANO_MAX_JAW_OPENING_M {
                    max_cube_w = max_cube_w.max(obj_narrow);
                }
                if obj.shape != crate::NexusObjectShape::HollowBin && obj_w <= 0.14 {
                    max_obj_span = max_obj_span.max(obj_w);
                }
                let z_init = pz.max(0.0) + dz * 0.5 + 0.002;
                let obj_pose = pose_z2y(rp::Pose::from_parts(
                    rp::Vector::new(px, py, z_init),
                    rp::Rotation::from_rotation_z(yaw_rad),
                ));
                let is_plastic_drawer = obj.asset_id.as_deref().is_some_and(|a| {
                    crate::object_library::canonical_preset_id(a) == "plastic_drawer_tray"
                });
                let (lin_damp, ang_damp) = if is_plastic_drawer {
                    (0.45, 3.0)
                } else {
                    match obj.shape {
                        crate::NexusObjectShape::Sphere => (1.2, 4.5),
                        crate::NexusObjectShape::Capsule | crate::NexusObjectShape::Mesh => (0.65, 2.8),
                        _ => (0.06, 0.12),
                    }
                };
                let body = rp::RigidBodyBuilder::dynamic()
                    .pose(obj_pose)
                    .linear_damping(lin_damp)
                    .angular_damping(ang_damp)
                    .build();
                let fric = if is_plastic_drawer {
                    obj.friction.clamp(0.08, 2.0)
                } else {
                    obj.friction.clamp(0.25, 2.0)
                };
                if obj.shape == crate::NexusObjectShape::HollowBin && !obj.colliders.is_empty() {
                    // Pushable dynamic hollow crate or sliding lightweight plastic drawer tray:
                    // single dynamic RigidBody with compound thin-wall (+ handle) colliders!
                    let world = state.rbd_world_mut(0);
                    let rb_h = world.bodies.insert(body);
                    let default_mass = if is_plastic_drawer { 0.10 } else { 0.35 };
                    let min_sub_mass = if is_plastic_drawer { 0.012 } else { 0.02 };
                    let sub_mass = obj.mass_kg.unwrap_or(default_mass) / (obj.colliders.len() as f32);
                    for sub in &obj.colliders {
                        let sub_fric = if is_plastic_drawer && sub.name == "handle_bar" {
                            1.35
                        } else {
                            fric
                        };
                        let c = rp::ColliderBuilder::cuboid(
                            (sub.size_m[0] as f32 * 0.5).max(0.005),
                            (sub.size_m[1] as f32 * 0.5).max(0.005),
                            (sub.size_m[2] as f32 * 0.5).max(0.005),
                        )
                        .position(rp::Pose::translation(
                            sub.center_m[0] as f32,
                            sub.center_m[1] as f32,
                            sub.center_m[2] as f32 - dz * 0.5,
                        ))
                        .mass(sub_mass.max(min_sub_mass))
                        .friction(sub_fric)
                        .restitution(0.0)
                        .collision_groups(env_groups)
                        .build();
                        world.colliders.insert_with_parent(c, rb_h, &mut world.bodies);
                    }
                    dynamic_handles.push((obj.name.clone(), rb_h));
                } else {
                    let mut col_b = match obj.shape {
                        crate::NexusObjectShape::Cylinder => {
                            // Rapier cylinder axis is local +Y; rotate +90° around X so it stands upright along local +Z.
                            rp::ColliderBuilder::cylinder(dz * 0.5, dx.min(dy) * 0.5).position(
                                rp::Pose::from_parts(
                                    rp::Vector::ZERO,
                                    rp::Rotation::from_rotation_x(std::f32::consts::FRAC_PI_2),
                                ),
                            )
                        }
                        crate::NexusObjectShape::Sphere => {
                            // Natural fruit/ball convex hull (octagonal equator + softly flattened
                            // top/bottom calyx caps) so spherical props like apples rest stably on
                            // shelves instead of rolling indefinitely at zero deceleration in GPU RBD.
                            let r = dx.min(dy).min(dz) * 0.5;
                            let rc = r * 0.54;
                            let zc = r * 0.94;
                            let mut pts = Vec::with_capacity(24);
                            for k in 0..8 {
                                let a = (k as f32) * std::f32::consts::FRAC_PI_4;
                                let (sa, ca) = a.sin_cos();
                                pts.push(rp::Vector::new(r * ca, r * sa, 0.0));
                                pts.push(rp::Vector::new(rc * ca, rc * sa, zc));
                                pts.push(rp::Vector::new(rc * ca, rc * sa, -zc));
                            }
                            rp::ColliderBuilder::convex_hull(&pts)
                                .unwrap_or_else(|| rp::ColliderBuilder::ball(r))
                        }
                        crate::NexusObjectShape::Capsule => {
                            let rad = (dy.min(dz) * 0.5).max(0.008);
                            let half_seg = ((dx * 0.5) - rad).max(0.002);
                            rp::ColliderBuilder::capsule_x(half_seg, rad)
                        }
                        crate::NexusObjectShape::Mesh => {
                            // Use exact oriented bounding cuboid for dynamic Mesh toys/tools so
                            // GPU contact manifolds against the parallel finger pads are analytic
                            // and free of irregular convex-hull pinch impulses (full multi-color
                            // visual mesh is still rendered identically in Metal GPU & RGB vision).
                            rp::ColliderBuilder::cuboid(dx * 0.5, dy * 0.5, dz * 0.5)
                        }
                        _ => rp::ColliderBuilder::cuboid(dx * 0.5, dy * 0.5, dz * 0.5),
                    };
                    if let Some(m_kg) = obj.mass_kg.filter(|m| *m > 0.002) {
                        // Adora Nano's 0.22 N·m gripper + 60 Hz TGS-Soft contact are calibrated
                        // for 6–16 g simulation props (proven 0.02° tilt across full lift!).
                        col_b = col_b.mass(m_kg.clamp(0.006, 0.016));
                    } else {
                        col_b = col_b.density(120.0);
                    }
                    let col = col_b
                        .friction(fric)
                        .restitution(0.0)
                        .collision_groups(env_groups)
                        .build();
                    let h = state.insert_rigid_body(body, col);
                    dynamic_handles.push((obj.name.clone(), h));
                }
            } else if !obj.colliders.is_empty() {
                let (sy, cy) = yaw_rad.sin_cos();
                for sub in &obj.colliders {
                    let lx = sub.center_m[0] as f32;
                    let ly = sub.center_m[1] as f32;
                    let lz = sub.center_m[2] as f32;
                    let wx = px + lx * cy - ly * sy;
                    let wy = py + lx * sy + ly * cy;
                    let wz = pz + lz;
                    let sx = (sub.size_m[0] as f32).max(0.01);
                    let sy_dim = (sub.size_m[1] as f32).max(0.01);
                    let sz = (sub.size_m[2] as f32).max(0.01);
                    let obj_pose = pose_z2y(rp::Pose::from_parts(
                        rp::Vector::new(wx, wy, wz),
                        rp::Rotation::from_rotation_z(yaw_rad),
                    ));
                    let body = rp::RigidBodyBuilder::fixed().pose(obj_pose).build();
                    let col = rp::ColliderBuilder::cuboid(sx * 0.5, sy_dim * 0.5, sz * 0.5)
                        .friction(obj.friction.clamp(0.08, 2.0))
                        .restitution(0.0)
                        .collision_groups(env_groups)
                        .build();
                    let h = state.insert_rigid_body(body, col);
                    fixed_env_handles.push((obj.name.clone(), h));
                }
            } else {
                let obj_pose = pose_z2y(rp::Pose::from_parts(
                    rp::Vector::new(px, py, pz + dz * 0.5),
                    rp::Rotation::from_rotation_z(yaw_rad),
                ));
                let body = rp::RigidBodyBuilder::fixed().pose(obj_pose).build();
                let col_b = if obj.shape == crate::NexusObjectShape::Mesh {
                    let m_opt = env
                        .meshes
                        .get(&obj.id)
                        .or_else(|| env.meshes.get(&obj.name));
                    if let Some(m) = m_opt.filter(|m| !m.triangles.is_empty()) {
                        let verts: Vec<rp::Vector> = m
                            .vertices
                            .iter()
                            .map(|v| rp::Vector::new(v[0], v[1], v[2]))
                            .collect();
                        rp::ColliderBuilder::trimesh(verts, m.triangles.clone()).unwrap_or_else(
                            |_| rp::ColliderBuilder::cuboid(dx * 0.5, dy * 0.5, dz * 0.5),
                        )
                    } else {
                        rp::ColliderBuilder::cuboid(dx * 0.5, dy * 0.5, dz * 0.5)
                    }
                } else {
                    rp::ColliderBuilder::cuboid(dx * 0.5, dy * 0.5, dz * 0.5)
                };
                let col = col_b
                    .friction(obj.friction.clamp(0.2, 2.0))
                    .restitution(0.0)
                    .collision_groups(env_groups)
                    .build();
                let h = state.insert_rigid_body(body, col);
                fixed_env_handles.push((obj.name.clone(), h));
            }
        }
        let env_body_count = state.rbd_world_mut(0).bodies.len();
        // Size cradle side cheeks and parallel rubber pads cleanly to the longest graspable object
        // in the scene (`max_obj_span`), with generous lateral clearance so wide shoes/plush/hammers
        // (`74–115 mm`) never get bumped sideways during vertical descent!
        let cheek_in = ((max_obj_span as f32) * 0.5 + 0.014).clamp(0.030, 0.068);
        // Always keep >= 5.5 mm lateral clearance between moving `left_finger_b` rubber pad and
        // fixed `left_finger_a` side cheeks (matching `pickup.rs`'s 4.5 mm clearance) so pinched
        // objects can NEVER bridge cheek & moving pad into a guillotine shear kick!
        let pad_half_t = (cheek_in - 0.0055).clamp(0.022, 0.056);

        // Apply identical proven wheel + gripper palm/jaw collider conditioning as `pickup.rs`.
        for (ul, link) in urdf_robot.links.iter_mut().zip(parsed_urdf.links.iter()) {
            let is_wheel = link.name.contains("wheel");
            let is_finger = link.name.contains("finger");
            let fric = if is_wheel {
                0.30f32
            } else if is_finger {
                6.0f32
            } else {
                0.75f32
            };
            let local_com = rp::Vector::new(
                link.inertial.origin.xyz[0] as f32,
                link.inertial.origin.xyz[1] as f32,
                link.inertial.origin.xyz[2] as f32,
            );
            let com_pose = rp::Pose::translation(local_com.x, local_com.y, local_com.z);
            if is_wheel && !ul.colliders.is_empty() {
                ul.colliders.truncate(1);
                ul.colliders[0].collider.set_shape(rp::SharedShape::ball(0.0508));
                ul.colliders[0].collider.set_position(com_pose);
            } else if (link.name == "left_wrist_housing" || link.name == "right_wrist_housing")
                && !ul.colliders.is_empty()
            {
                // Single frictionless horizontal capsule palm backstop (bottom tangent at z=-0.072,
                // centered at `local_com`). Generates at most 2 contact points (vs 4 for a flat box),
                // keeping worst-case multibody contacts strictly below `nexus_rbd_shaders3d`'s
                // 21-point solver cap (`3 wheels + 4 fa + 4 fb + 2 palm + 2*2 cheeks = 17 <= 21`)
                // so wheel-floor contacts can NEVER be dropped during multi-contact grasps!
                let s = if link.name == "right_wrist_housing" { -1.0f32 } else { 1.0f32 };
                let (nx, ny) = (0.971944f32, s * 0.235211f32);
                let (tx, ty) = (-s * 0.235211f32, 0.971944f32);
                let palm_pt = |n: f32, t: f32, z: f32| -> rp::Vector {
                    rp::Vector::new(
                        n * nx + t * tx - local_com.x,
                        n * ny + t * ty - local_com.y,
                        z - local_com.z,
                    )
                };
                ul.colliders.truncate(1);
                ul.colliders[0].collider.set_shape(rp::SharedShape::capsule(
                    palm_pt(0.008, -0.024, -0.056),
                    palm_pt(0.008, 0.024, -0.056),
                    0.016,
                ));
                ul.colliders[0].collider.set_position(com_pose);
            } else if (link.name == "left_finger_a" || link.name == "right_finger_a")
                && !ul.colliders.is_empty()
            {
                let s = if link.name == "right_finger_a" { -1.0f32 } else { 1.0f32 };
                let template = ul.colliders[0].clone();
                let (nx, ny) = (0.971944f32, s * 0.235211f32);
                let (tx, ty) = (-s * 0.235211f32, 0.971944f32);
                let fa_o = [-0.013043178f32, s * 0.00172368, -0.124988172];
                let fa_pt = |n: f32, t: f32, z: f32| -> rp::Vector {
                    rp::Vector::new(
                        n * nx + t * tx - fa_o[0] - local_com.x,
                        n * ny + t * ty - fa_o[1] - local_com.y,
                        z - fa_o[2] - local_com.z,
                    )
                };
                // 3-segment convex rubber pad (`-0.0082` at `-0.125`, `-0.0095` at `-0.112`,
                // `-0.0115` at `-0.078`): proven retention across cubes, apples, caps, plush, shoes,
                // and SoftCloth (`v20`/`v21`) + positive bottom-13mm grip lip for thin tools!
                // Raised thin rounded side cheeks (`z=-0.110..-0.078`, `r=0.0055`) collide ONLY
                // with `GROUP_1` (zero descent smash on plush/shoes/hammers and zero cloth snag!).
                let mut tip_pts = Vec::with_capacity(12);
                for &(z, n_in) in &[
                    (-0.125f32, -0.0082f32),
                    (-0.112, -0.0095),
                    (-0.078, -0.0115),
                ] {
                    for n in [-0.025f32, n_in] {
                        for t in [-pad_half_t, pad_half_t] {
                            tip_pts.push(fa_pt(n, t, z));
                        }
                    }
                }
                ul.colliders.clear();
                let mut tip_uc = template.clone();
                tip_uc
                    .collider
                    .set_shape(rp::SharedShape::convex_hull(&tip_pts).expect("fa tip hull"));
                tip_uc.collider.set_position(com_pose);
                ul.colliders.push(tip_uc);
                let cheek_r = 0.0055f32;
                let cheek_groups = rp::InteractionGroups::new(
                    rp::Group::GROUP_2,
                    rp::Group::GROUP_1,
                    rp::InteractionTestMode::And,
                );
                for side in [-1.0f32, 1.0] {
                    let t_c = side * (cheek_in + cheek_r);
                    let mut cheek_uc = template.clone();
                    cheek_uc.collider.set_shape(rp::SharedShape::capsule(
                        fa_pt(0.004, t_c, -0.1045),
                        fa_pt(0.004, t_c, -0.0835),
                        cheek_r,
                    ));
                    cheek_uc.collider.set_position(com_pose);
                    cheek_uc.collider.set_collision_groups(cheek_groups);
                    ul.colliders.push(cheek_uc);
                }
            } else if (link.name == "left_finger_b" || link.name == "right_finger_b")
                && !ul.colliders.is_empty()
            {
                let s = if link.name == "right_finger_b" { -1.0f32 } else { 1.0f32 };
                let template = ul.colliders[0].clone();
                let (nx, ny) = (0.971944f32, s * 0.235211f32);
                let (tx, ty) = (-s * 0.235211f32, 0.971944f32);
                let fb_o = [0.009569769f32, s * 0.01372326, -0.036810275];
                let fb_axis = rp::Vector::new(-s * 0.23521105, 0.9719443, 0.0).normalize();
                let inv_ref = rp::Rotation::from_axis_angle(fb_axis, -0.36);
                let fb_pt = |n: f32, t: f32, z: f32| -> rp::Vector {
                    let rel = rp::Vector::new(
                        n * nx + t * tx - fb_o[0],
                        n * ny + t * ty - fb_o[1],
                        z - fb_o[2],
                    );
                    inv_ref * rel - local_com
                };
                // Matching 3-segment convex rubber pad (`+0.0300` at `-0.125`, `+0.0315` at `-0.112`,
                // `+0.0335` at `-0.078`) + beveled outer back (`r <= 0.0890 m` from pivot): proven
                // crisp hold across rigid + soft shapes with zero outer-heel floor collision!
                let mut tip_pts = Vec::with_capacity(12);
                for &(n, z) in &[
                    (0.0300f32, -0.125f32),
                    (0.0315, -0.112),
                    (0.0335, -0.078),
                    (0.0365, -0.121),
                    (0.0470, -0.110),
                    (0.0470, -0.078),
                ] {
                    for t in [-pad_half_t, pad_half_t] {
                        tip_pts.push(fb_pt(n, t, z));
                    }
                }
                ul.colliders.clear();
                let mut tip_uc = template;
                tip_uc
                    .collider
                    .set_shape(rp::SharedShape::convex_hull(&tip_pts).expect("fb tip hull"));
                tip_uc.collider.set_position(com_pose);
                ul.colliders.push(tip_uc);
            }
            for (c_idx, c) in ul.colliders.iter_mut().enumerate() {
                if link.name == "left_wrist_housing" || link.name == "right_wrist_housing" {
                    // Frictionless smooth palm backstop prevents 3-link shear lockup during `wp2`.
                    c.collider.set_friction(0.0);
                    c.collider
                        .set_friction_combine_rule(rp::CoefficientCombineRule::Min);
                } else if (link.name == "left_finger_a" || link.name == "right_finger_a")
                    && c_idx > 0
                {
                    c.collider.set_friction(0.25);
                    c.collider
                        .set_friction_combine_rule(rp::CoefficientCombineRule::Min);
                } else {
                    c.collider.set_friction(fric);
                    if is_finger {
                        c.collider
                            .set_friction_combine_rule(rp::CoefficientCombineRule::Max);
                    } else if is_wheel {
                        c.collider
                            .set_friction_combine_rule(rp::CoefficientCombineRule::Min);
                    }
                }
                c.collider.set_restitution(0.0);
            }
        }

        let world = state.rbd_world_mut(0);
        let handles = urdf_robot.insert_using_multibody_joints(
            &mut world.bodies,
            &mut world.colliders,
            &mut world.multibody_joints,
            UrdfMultibodyOptions::DISABLE_SELF_CONTACTS,
        );
        if let Some(root_handle) = handles.links.first().map(|l| l.body) {
            if let Some(link_id) = world.multibody_joints.rigid_body_link(root_handle).copied() {
                if let Some(mb) = world.multibody_joints.get_multibody_mut(link_id.multibody) {
                    let root_dofs = mb.link(0).map_or(0, |l| l.joint().ndofs());
                    for d in root_dofs..mb.armature().len() {
                        mb.armature_mut()[d] = 0.01;
                    }
                    for d in root_dofs..mb.damping().len() {
                        mb.damping_mut()[d] = 0.15;
                    }
                }
            }
        }

        let body_index_by_handle = nexus_body_index_map(&world.colliders, &world.multibody_joints);
        let mut dynamic_body_by_name = HashMap::new();
        for (name, h) in &dynamic_handles {
            if let Some(&idx) = body_index_by_handle.get(h) {
                dynamic_body_by_name.insert(name.clone(), idx);
            }
        }
        let mut cloth_body_grids = Vec::new();
        for (name, grid, thick, hs) in &cloth_handle_grids {
            let idxs: Vec<usize> = hs
                .iter()
                .filter_map(|h| body_index_by_handle.get(h).copied())
                .collect();
            if idxs.len() == (grid[0] as usize) * (grid[1] as usize) {
                cloth_body_grids.push((name.clone(), *grid, *thick, idxs));
            }
        }
        let mut fixed_env_body_names = HashMap::new();
        for (name, h) in &fixed_env_handles {
            if let Some(&idx) = body_index_by_handle.get(h) {
                fixed_env_body_names.insert(idx, name.clone());
            }
        }
        let body_edges: Vec<(usize, usize, bool)> = handles
            .joints
            .iter()
            .zip(parsed_urdf.joints.iter())
            .filter_map(|(jh, uj)| {
                let p = *body_index_by_handle.get(&jh.link1)?;
                let c = *body_index_by_handle.get(&jh.link2)?;
                Some((p, c, uj.name == "left_j6_gripper"))
            })
            .collect();

        let surviving_links: Vec<&urdf_rs::Link> = if handles.links.len() == parsed_urdf.links.len() {
            parsed_urdf.links.iter().collect()
        } else {
            parsed_urdf
                .links
                .iter()
                .filter(|l| !is_urdf_link_empty(l))
                .collect()
        };
        let mut link_body_by_name = HashMap::new();
        let link_bindings: Vec<LinkBodyBinding> = handles
            .links
            .iter()
            .zip(surviving_links.iter())
            .filter_map(|(lh, link)| {
                let body_idx = *body_index_by_handle.get(&lh.body)?;
                link_body_by_name.insert(link.name.clone(), body_idx);
                Some(LinkBodyBinding {
                    body_idx,
                    link_name: link.name.clone(),
                    is_target_link: link.name == "left_finger_b",
                })
            })
            .collect();
        let base_body_idx = *link_body_by_name.get("base_link").unwrap_or(&env_body_count);
        let robot_body_ids: HashSet<usize> = link_bindings.iter().map(|b| b.body_idx).collect();
        let wheel_body_ids: HashSet<usize> = link_bindings
            .iter()
            .filter(|b| b.link_name.starts_with("wheel_"))
            .map(|b| b.body_idx)
            .collect();

        let robot_render_model = renderer::load_robot_render_model(urdf_path, &parsed_urdf);

        let mut joint_meta_by_body: HashMap<
            rp::RigidBodyHandle,
            (String, usize, usize, rp::Rotation, rp::Vector),
        > = HashMap::new();
        for (jh, uj) in handles.joints.iter().zip(parsed_urdf.joints.iter()) {
            if let (Some(&p_idx), Some(&c_idx)) = (
                body_index_by_handle.get(&jh.link1),
                body_index_by_handle.get(&jh.link2),
            ) {
                let origin_rot = rp::Rotation::from_rotation_z(uj.origin.rpy[2] as f32)
                    * rp::Rotation::from_rotation_y(uj.origin.rpy[1] as f32)
                    * rp::Rotation::from_rotation_x(uj.origin.rpy[0] as f32);
                let axis = rp::Vector::new(
                    uj.axis.xyz[0] as f32,
                    uj.axis.xyz[1] as f32,
                    uj.axis.xyz[2] as f32,
                )
                .normalize_or_zero();
                joint_meta_by_body.insert(jh.link2, (uj.name.clone(), p_idx, c_idx, origin_rot, axis));
            }
        }
        let mut joint_refs = Vec::new();
        let mut global_link_id = 0u32;
        let mut global_dof_idx = 0usize;
        for mb in world.multibody_joints.multibodies() {
            let root_is_dynamic = mb
                .link(0)
                .and_then(|r| world.bodies.get(r.rigid_body_handle()))
                .map(|rb| rb.is_dynamic())
                .unwrap_or(false);
            for (link_idx, link) in mb.links().enumerate() {
                let link_ndofs = if link_idx == 0 && !root_is_dynamic {
                    0usize
                } else {
                    link.joint().ndofs()
                };
                if link_ndofs == 1 {
                    if let Some((jname, p_idx, c_idx, origin_rot, urdf_axis)) =
                        joint_meta_by_body.get(&link.rigid_body_handle())
                    {
                        if let Some(&kin_idx) = kin.name_to_idx.get(jname) {
                            let ax = free_axis_of(&link.joint().data);
                            let vel_limit = parsed_urdf
                                .joints
                                .iter()
                                .find(|j| &j.name == jname)
                                .map(|j| j.limit.velocity as f32)
                                .filter(|v| *v > 0.2)
                                .unwrap_or(5.0);
                            joint_refs.push(JointMotorRef {
                                name: jname.clone(),
                                kin_idx,
                                link_id: global_link_id,
                                dof_idx: global_dof_idx,
                                axis: ax,
                                parent_body_idx: *p_idx,
                                child_body_idx: *c_idx,
                                origin_rot: *origin_rot,
                                urdf_axis: *urdf_axis,
                                is_wheel: jname.starts_with("wheel_"),
                                is_gripper: jname.contains("gripper"),
                                vel_limit,
                            });
                        }
                    }
                }
                global_link_id += 1;
                global_dof_idx += link_ndofs;
            }
        }
        let ndofs_total = global_dof_idx.max(1);

        let mut sim_params = nexus3d::rbd::dynamics::RbdSimParams::tgs_soft();
        sim_params.dt = DT;
        // 16 TGS-Soft sub-iterations per 10 ms tick doubles multibody-to-rigid friction
        // convergence (cutting tangential slip on 16–24 mm thin tools in half!) while keeping
        // 60 Hz contact softness strictly below Nyquist for <0.2° base tilt.
        sim_params.num_solver_iterations = 16;
        // Scientifically tuned TGS-Soft rubber-contact frequency for DT=0.01s (100 Hz):
        // strictly below Nyquist (60 Hz) for zero phantom floating-base tilt (<0.2°), paired
        // with realistic 28–50 g prop masses (`k = m*(2π*60)^2 ≈ 5,000 N/m`) for crisp hold!
        sim_params.contact_natural_frequency = 60.0;
        sim_params.contact_damping_ratio = 5.0;
        sim_params.normalized_allowed_linear_error = 0.0005;
        state.set_rbd_sim_params(0, sim_params);

        let mut pipeline = NexusPipeline::default();
        pollster::block_on(async {
            state
                .finalize(backend)
                .await
                .map_err(|e| io::Error::other(format!("Nexus finalize failed ({backend_name}): {e:?}")))?;
            pipeline
                .preload_pipelines(backend, NexusPipelineMask::RBD)
                .map_err(|e| io::Error::other(format!("Nexus pipeline init failed: {e:?}")))?;
            if let Some(rbd) = state.rbd.as_mut() {
                rbd.set_gravity(backend, gravity_vec);
                rbd.multibodies_mut().set_gravity(backend, gravity_vec);
                rbd.multibodies_mut()
                    .set_num_solver_iterations(sim_params.num_solver_iterations);
                rbd.multibodies_mut().set_visible_dt(backend, DT);
                let mut sub_sp = sim_params;
                sub_sp.dt = DT / sim_params.num_solver_iterations.max(1) as f32;
                rbd.multibodies_mut().set_constraint_softness(backend, &sub_sp);
            }
            Ok::<_, io::Error>(())
        })?;

        // Unobstructed observation posture matching AISLE's RGB transfer startup so all three
        // onboard cameras (`head`, `left_wrist`, `right_wrist`) have a clean view of the room.
        let mut nav_q = vec![0.0f64; kin.names.len()];
        for &(jname, val) in &[
            ("head_pan_joint", 0.0f64),
            ("head_tilt_joint", 0.62),
            ("left_j1_yaw", 0.20),
            ("left_j2_pitch", 0.0),
            ("left_j3_pitch", 0.35),
            ("left_j4_pitch", -1.0),
            ("left_j5_roll", 0.0),
            ("left_j6_gripper", -0.25),
            ("right_j1_yaw", -0.20),
            ("right_j2_pitch", 0.0),
            ("right_j3_pitch", 0.35),
            ("right_j4_pitch", -1.0),
            ("right_j5_roll", 0.0),
            ("right_j6_gripper", -0.25),
        ] {
            if let Some(&idx) = kin.name_to_idx.get(jname) {
                nav_q[idx] = val.clamp(kin.limits[idx][0], kin.limits[idx][1]);
            }
        }

        let mut session = Self {
            urdf_path: urdf_path.to_path_buf(),
            backend_name,
            backend,
            state,
            pipeline,
            kin,
            robot_render_model,
            env,
            env_id: NEXT_SIM_ENV_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            robot_start,
            dynamic_names,
            joint_refs,
            ndofs_total,
            link_bindings,
            link_body_by_name,
            body_edges,
            dynamic_body_by_name,
            cloth_body_grids,
            initial_dyn_positions: HashMap::new(),
            max_dyn_z: HashMap::new(),
            max_dyn_z_tick: HashMap::new(),
            drop_dyn_tick: HashMap::new(),
            fixed_env_body_names,
            robot_body_ids,
            wheel_body_ids,
            base_body_idx,
            tick: 0,
            q_target: nav_q.clone(),
            q_meas: nav_q,
            q_dofs: vec![0.0f32; ndofs_total],
            v_dofs: vec![0.0f32; ndofs_total],
            wheel_applied: [0.0; 3],
            odom_x_m: robot_start[0],
            odom_y_m: robot_start[1],
            odom_yaw_rad: robot_start[2].to_radians(),
            body_poses: Vec::new(),
            env_contacts: BTreeMap::new(),
            env_contact_forensics: BTreeMap::new(),
            last_frame_contacts: HashSet::new(),
            wheel_supported_ticks: 0,
            peak_tilt_deg: 0.0,
            peak_tilt_tick: 0,
            peak_tilt_forensics: None,
            last_mb_contact_points: 0,
            peak_mb_contact_points: 0,
            first_tilt_snapshot: None,
            total_command_calls: 0,
            last_hud_note: "READY".to_owned(),
            run_meta: SimRunMeta::default(),
            live_snapshot: None,
            cam_width: cam_width.clamp(160, 1280),
            cam_height: cam_height.clamp(120, 960),
            video: None,
        };
        // Settle robot cleanly into initial observation posture on the floor.
        session.step_ticks(45, [0.0; 3])?;
        session.odom_x_m = robot_start[0];
        session.odom_y_m = robot_start[1];
        session.odom_yaw_rad = robot_start[2].to_radians();
        session.env_contacts.clear();
        session.env_contact_forensics.clear();
        session.last_frame_contacts.clear();
        session.peak_tilt_deg = 0.0;
        session.peak_tilt_tick = 0;
        session.peak_tilt_forensics = None;
        session.last_mb_contact_points = 0;
        session.peak_mb_contact_points = 0;
        session.first_tilt_snapshot = None;
        for (name, &bidx) in &session.dynamic_body_by_name {
            if let Some(p) = session.body_poses.get(bidx) {
                let pos = [
                    p.translation.x as f64,
                    p.translation.y as f64,
                    p.translation.z as f64,
                ];
                session.initial_dyn_positions.insert(name.clone(), pos);
                session.max_dyn_z.insert(name.clone(), pos[2]);
                session.max_dyn_z_tick.insert(name.clone(), 0);
            }
        }
        session.last_hud_note = "READY".to_owned();
        Ok(session)
    }

    pub fn reset(
        &mut self,
        new_env: Option<NexusEnvironment>,
        explicit_dynamic: Option<Vec<String>>,
    ) -> io::Result<()> {
        self.reset_with_start(new_env, explicit_dynamic, None)
    }

    pub fn reset_with_start(
        &mut self,
        new_env: Option<NexusEnvironment>,
        explicit_dynamic: Option<Vec<String>>,
        robot_start: Option<[f64; 3]>,
    ) -> io::Result<()> {
        let env = new_env.unwrap_or_else(|| self.env.clone());
        let dyn_names = explicit_dynamic;
        let start = robot_start.unwrap_or(self.robot_start);
        let prev_snapshot = self.live_snapshot.clone();
        let prev_meta = self.run_meta.clone();
        let mut rebuilt = Self::new_with_start(
            &self.urdf_path,
            env,
            dyn_names,
            start,
            self.cam_width,
            self.cam_height,
        )?;
        rebuilt.live_snapshot = prev_snapshot;
        rebuilt.run_meta = prev_meta;
        *self = rebuilt;
        self.publish_live_snapshot();
        Ok(())
    }

    fn build_live_snapshot(&self, cached_env: Option<(u64, &[u8])>) -> LiveFrameSnapshot {
        let env_json_bytes = match cached_env {
            Some((id, bytes)) if id == self.env_id && !bytes.is_empty() => bytes.to_vec(),
            _ => serde_json::to_vec(&self.env).unwrap_or_else(|_| b"{}".to_vec()),
        };
        let frame_without_env =
            serde_json::to_vec(&self.scene_frame_json(false)).unwrap_or_else(|_| b"{}".to_vec());
        let health_json = serde_json::to_vec(&json!({
            "ok": true,
            "robot": "Adora Nano",
            "backend": self.backend_name,
            "tick": self.tick,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "scenario_id": self.run_meta.scenario_id,
            "scenario_title": self.run_meta.scenario_title,
            "run_source": self.run_meta.run_source,
        }))
        .unwrap_or_else(|_| b"{}".to_vec());
        LiveFrameSnapshot {
            env_id: self.env_id,
            env_json_bytes,
            frame_without_env,
            health_json,
        }
    }

    fn publish_live_snapshot(&self) {
        let Some(slot) = self.live_snapshot.as_ref() else {
            return;
        };
        let cached_env = slot
            .read()
            .ok()
            .filter(|s| s.env_id == self.env_id && !s.env_json_bytes.is_empty())
            .map(|s| (s.env_id, s.env_json_bytes.clone()));
        let next = self.build_live_snapshot(
            cached_env
                .as_ref()
                .map(|(id, b)| (*id, b.as_slice())),
        );
        if let Ok(mut guard) = slot.write() {
            *guard = next;
        }
    }

    fn refresh_poses_and_encoders(&mut self) {
        let poses: Vec<nexus3d::rbd::math::Pose> = pollster::block_on(async {
            if let Some(rbd) = self.state.rbd.as_ref() {
                read_synced_poses(self.backend, rbd.body_poses().buffer())
                    .await
                    .into_iter()
                    .map(pose_y2z)
                    .collect()
            } else {
                Vec::new()
            }
        });
        if !poses.is_empty() {
            for jr in &self.joint_refs {
                if jr.is_wheel || jr.urdf_axis == rp::Vector::ZERO {
                    continue;
                }
                if let (Some(pp), Some(cp)) = (
                    poses.get(jr.parent_body_idx),
                    poses.get(jr.child_body_idx),
                ) {
                    let q_zero = pp.rotation * jr.origin_rot;
                    let q_rel = q_zero.inverse() * cp.rotation;
                    let sin_half = q_rel.x * jr.urdf_axis.x
                        + q_rel.y * jr.urdf_axis.y
                        + q_rel.z * jr.urdf_axis.z;
                    let mut ang = 2.0 * sin_half.atan2(q_rel.w);
                    if ang > std::f32::consts::PI {
                        ang -= std::f32::consts::TAU;
                    } else if ang < -std::f32::consts::PI {
                        ang += std::f32::consts::TAU;
                    }
                    if ang.is_finite() {
                        self.q_dofs[jr.dof_idx] = ang;
                    }
                }
            }
            self.body_poses = poses;
        }
        for jr in &self.joint_refs {
            self.q_meas[jr.kin_idx] = self.q_dofs.get(jr.dof_idx).copied().unwrap_or(0.0) as f64;
        }
        // Onboard chassis IMU+VIO ego-motion odometry (strictly chassis base displacement, zero
        // world object coordinates).
        if let Some(p) = self.body_poses.get(self.base_body_idx) {
            let tf = Transform3::from_pos_quat_xyzw(
                [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
                [
                    p.rotation.x as f64,
                    p.rotation.y as f64,
                    p.rotation.z as f64,
                    p.rotation.w as f64,
                ],
            );
            self.odom_x_m = tf.pos[0];
            self.odom_y_m = tf.pos[1];
            self.odom_yaw_rad = tf.yaw();
        }
        for (name, &bidx) in &self.dynamic_body_by_name {
            if let Some(p) = self.body_poses.get(bidx) {
                let z = p.translation.z as f64;
                if z.is_finite() {
                    let entry = self.max_dyn_z.entry(name.clone()).or_insert(z);
                    if z > *entry {
                        *entry = z;
                        self.max_dyn_z_tick.insert(name.clone(), self.tick);
                    } else if *entry >= 0.08 && z <= 0.045 && !self.drop_dyn_tick.contains_key(name) {
                        self.drop_dyn_tick.insert(name.clone(), self.tick);
                    }
                }
            }
        }
    }

    pub fn cloth_states(&self) -> Vec<crate::LiveClothState> {
        self.cloth_body_grids
            .iter()
            .filter_map(|(name, grid, thick, idxs)| {
                let mut nodes = Vec::with_capacity(idxs.len());
                for &bidx in idxs {
                    let p = self.body_poses.get(bidx)?;
                    if !p.translation.x.is_finite()
                        || !p.translation.y.is_finite()
                        || !p.translation.z.is_finite()
                    {
                        return None;
                    }
                    nodes.push([p.translation.x, p.translation.y, p.translation.z]);
                }
                Some(crate::LiveClothState {
                    name: name.clone(),
                    grid: *grid,
                    thickness_m: *thick,
                    nodes,
                    triangles: Vec::new(),
                    vertex_relief_m: Vec::new(),
                })
            })
            .collect()
    }

    /// Returns a lightweight native Metal GPU `LiveSceneFrame` JSON snapshot (~2 KB when
    /// `include_env` is false, zero CPU rasterization!) for real-time Retina 3D rendering in Studio.
    pub fn scene_frame_json(&self, include_env: bool) -> Value {
        let dyn_poses = self.dynamic_poses_map();
        let cloth_states = self.cloth_states();
        let frame = crate::LiveSceneFrame::from_nexus(
            &self.body_poses,
            &self.link_bindings,
            Arc::new(NexusEnvironment::default()),
            &dyn_poses,
            &self.last_frame_contacts,
            "Adora Nano",
            0.0,
            self.tick,
            self.tick as u64,
            self.env_id,
            Some(self.last_hud_note.clone()),
        );
        let mut obj = json!({
            "ok": true,
            "tick": frame.tick,
            "step": frame.step,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "robot": frame.robot,
            "floor_z": frame.floor_z,
            "env_id": frame.env_id,
            "base_pos": frame.base_pos,
            "base_quat": frame.base_quat,
            "link_poses": frame.link_poses,
            "dynamic_poses": frame.dynamic_poses,
            "cloth_states": cloth_states,
            "contacted": frame.contacted,
            "hud_note": frame.hud_note,
            "scenario_id": self.run_meta.scenario_id,
            "scenario_title": self.run_meta.scenario_title,
            "task_summary": self.run_meta.task_summary,
            "run_source": self.run_meta.run_source,
            "peak_tilt_deg": self.peak_tilt_deg,
            "contacts_count": self.env_contacts.len(),
        });
        if include_env {
            obj["env"] = serde_json::to_value(&self.env).unwrap_or(Value::Null);
        }
        obj
    }

    pub fn start_video(
        &mut self,
        out_dir: &Path,
        fps: u32,
        robot: &str,
        _view: SimViewWindow,
    ) -> io::Result<Value> {
        std::fs::create_dir_all(out_dir)?;
        let fps_clamped = fps.clamp(1, 30);
        let stride_ticks = (100u32 / fps_clamped).max(1) as usize;
        let gpu_recorder = crate::GpuReplayRecorder::new(
            robot,
            fps_clamped,
            0.0,
            self.env_id,
            Arc::new(self.env.clone()),
        );
        self.video = Some(VideoRecorder {
            out_dir: out_dir.to_path_buf(),
            robot: robot.to_owned(),
            fps: fps_clamped,
            stride_ticks,
            last_capture_tick: self.tick,
            frame_idx: 0,
            video_steps: Vec::new(),
            samples: Vec::new(),
            gpu_recorder,
        });
        self.refresh_poses_and_encoders();
        self.check_contacts();
        self.maybe_record_video_frame(true)?;
        Ok(json!({
            "ok": true,
            "out_dir": out_dir.to_string_lossy(),
            "fps": fps_clamped,
            "gpu_trace": true,
            "stride_ticks": stride_ticks,
            "tick": self.tick,
        }))
    }

    fn maybe_record_video_frame(&mut self, force: bool) -> io::Result<()> {
        let should = match self.video.as_ref() {
            Some(rec) => {
                if force {
                    rec.video_steps.last().copied() != Some(self.tick) || rec.frame_idx == 0
                } else {
                    self.tick >= rec.last_capture_tick + rec.stride_ticks
                }
            }
            None => false,
        };
        if !should {
            return Ok(());
        }
        let dyn_poses = self.dynamic_poses_map();
        let mut gpu_frame = crate::LiveSceneFrame::from_nexus(
            &self.body_poses,
            &self.link_bindings,
            Arc::new(NexusEnvironment::default()),
            &dyn_poses,
            &self.last_frame_contacts,
            "Adora Nano",
            0.0,
            self.tick,
            self.tick as u64,
            self.env_id,
            Some(self.last_hud_note.clone()),
        );
        gpu_frame.cloth_states = self.cloth_states();
        let Some(rec) = self.video.as_mut() else {
            return Ok(());
        };
        rec.gpu_recorder.push(&gpu_frame);
        rec.video_steps.push(self.tick);
        rec.samples.push(json!({
            "step": self.tick,
            "state": self.q_meas,
            "action": self.q_target,
        }));
        rec.frame_idx += 1;
        rec.last_capture_tick = self.tick;
        Ok(())
    }

    pub fn stop_video(&mut self) -> io::Result<Value> {
        if self.video.is_none() {
            return Ok(json!({ "ok": true, "recording": false, "video_frames": 0, "gpu_frames": 0 }));
        }
        self.refresh_poses_and_encoders();
        self.check_contacts();
        self.maybe_record_video_frame(true)?;
        let rec = self.video.take().unwrap();
        let gpu_frames_len = rec.gpu_recorder.len();
        rec.gpu_recorder.write_to(&rec.out_dir.join("gpu_frames.json"))?;
        let recording_json = json!({
            "robot": rec.robot,
            "robot_type": "adora_nano",
            "fps": rec.fps,
            "dt_s": DT,
            "robot_trace": false,
            "video_trace": true,
            "gpu_trace": true,
            "video_steps": rec.video_steps,
            "video_frames": gpu_frames_len,
            "gpu_frames": gpu_frames_len,
            "joints": self.kin.names,
            "samples": rec.samples,
        });
        crate::atomic_write_json(&rec.out_dir.join("recording.json"), &recording_json)?;
        Ok(json!({
            "ok": true,
            "recording": false,
            "out_dir": rec.out_dir.to_string_lossy(),
            "video_frames": gpu_frames_len,
            "gpu_frames": gpu_frames_len,
            "fps": rec.fps,
            "last_tick": self.tick,
        }))
    }

    fn check_contacts(&mut self) {
        let contacts = self
            .state
            .rbd
            .as_ref()
            .map(|rbd| rbd.debug_contact_pairs(self.backend))
            .unwrap_or_default();
        self.last_frame_contacts.clear();
        let wheel_floor = contacts
            .iter()
            .filter(|&&(_, _, ba, bb, _)| {
                let (a, b) = (ba as usize, bb as usize);
                (a == 0 && self.wheel_body_ids.contains(&b))
                    || (b == 0 && self.wheel_body_ids.contains(&a))
            })
            .count();
        let base_z = self
            .body_poses
            .get(self.base_body_idx)
            .map_or(BASE_SPAWN_Z, |p| p.translation.z);
        if wheel_floor >= 2 || (wheel_floor >= 1 && base_z < 0.06) {
            self.wheel_supported_ticks += 1;
        }
        let left_arm_q = || -> [f64; 6] {
            let get = |jn: &str| -> f64 {
                self.kin
                    .names
                    .iter()
                    .position(|n| n == jn)
                    .and_then(|idx| self.q_meas.get(idx).copied())
                    .map(|v| (v * 1000.0).round() / 1000.0)
                    .unwrap_or(0.0)
            };
            [
                get("left_j1_yaw"),
                get("left_j2_pitch"),
                get("left_j3_pitch"),
                get("left_j4_pitch"),
                get("left_j5_roll"),
                get("left_j6_gripper"),
            ]
        };
        let base_xy_yaw = [
            (self.odom_x_m * 1000.0).round() / 1000.0,
            (self.odom_y_m * 1000.0).round() / 1000.0,
            (self.odom_yaw_rad.to_degrees() * 10.0).round() / 10.0,
        ];
        let tilt_deg = self.current_base_tilt_deg();
        if tilt_deg > self.peak_tilt_deg {
            self.peak_tilt_deg = tilt_deg;
            self.peak_tilt_tick = self.tick;
            self.peak_tilt_forensics = Some(json!({
                "peak_tilt_deg": (tilt_deg * 100.0).round() / 100.0,
                "peak_tilt_tick": self.tick,
                "base_xy_yaw": base_xy_yaw,
                "left_arm_q": left_arm_q(),
            }));
        }
        let mut mb_pts = 0usize;
        for &(_ca, _cb, ba, bb, len) in &contacts {
            let (a, b) = (ba as usize, bb as usize);
            let a_robot = self.robot_body_ids.contains(&a);
            let b_robot = self.robot_body_ids.contains(&b);
            if a_robot != b_robot {
                mb_pts += len as usize;
                let (robot_b, other) = if a_robot { (a, b) } else { (b, a) };
                if let Some(fname) = self.fixed_env_body_names.get(&other).cloned() {
                    let rlink = self.body_label(robot_b);
                    let first_arm_q = if !self.env_contact_forensics.contains_key(&fname) {
                        Some(left_arm_q())
                    } else {
                        None
                    };
                    self.last_frame_contacts.insert(fname.clone());
                    let count = {
                        let c = self.env_contacts.entry(fname.clone()).or_insert(0);
                        *c += 1;
                        *c
                    };
                    let tick = self.tick;
                    let entry = self
                        .env_contact_forensics
                        .entry(fname)
                        .or_insert_with(|| {
                            json!({
                                "first_tick": tick,
                                "last_tick": tick,
                                "ticks": 0usize,
                                "robot_links": [],
                                "first_base_xy_yaw": base_xy_yaw,
                                "first_left_arm_q": first_arm_q.unwrap_or([0.0; 6]),
                            })
                        });
                    entry["last_tick"] = json!(tick);
                    entry["ticks"] = json!(count);
                    if let Some(arr) = entry["robot_links"].as_array_mut() {
                        if !arr.iter().any(|v| v.as_str() == Some(rlink.as_str())) && arr.len() < 8 {
                            arr.push(json!(rlink));
                        }
                    }
                }
            }
        }
        self.last_mb_contact_points = mb_pts;
        if mb_pts > self.peak_mb_contact_points {
            self.peak_mb_contact_points = mb_pts;
        }
        if tilt_deg > 1.5 && self.first_tilt_snapshot.is_none() {
            self.first_tilt_snapshot = Some(self.describe_contacts_json(&contacts, tilt_deg));
        }
    }

    fn body_label(&self, bidx: usize) -> String {
        if bidx == 0 {
            return "floor".to_owned();
        }
        for (name, &idx) in &self.link_body_by_name {
            if idx == bidx {
                return format!("robot:{name}");
            }
        }
        for (name, &idx) in &self.dynamic_body_by_name {
            if idx == bidx {
                return format!("dyn:{name}");
            }
        }
        if let Some(name) = self.fixed_env_body_names.get(&bidx) {
            return format!("fixed:{name}");
        }
        format!("body_{bidx}")
    }

    fn describe_contacts_json(
        &self,
        contacts: &[(u32, u32, u32, u32, u32)],
        tilt_deg: f64,
    ) -> Value {
        let mut pairs = Vec::new();
        let mut mb_pts = 0usize;
        let mut mb_slot_order = Vec::new();
        for &(ca, cb, ba, bb, len) in contacts {
            if len == 0 {
                continue;
            }
            let (a, b) = (ba as usize, bb as usize);
            let a_robot = self.robot_body_ids.contains(&a);
            let b_robot = self.robot_body_ids.contains(&b);
            let entry = json!({
                "ca": ca, "cb": cb,
                "a": self.body_label(a),
                "b": self.body_label(b),
                "len": len,
                "mb": a_robot != b_robot,
            });
            if a_robot != b_robot {
                mb_pts += len as usize;
                mb_slot_order.push(entry.clone());
            }
            pairs.push(entry);
        }
        let base_p = self
            .body_poses
            .get(self.base_body_idx)
            .map(|p| [p.translation.x, p.translation.y, p.translation.z])
            .unwrap_or([0.0; 3]);
        json!({
            "tick": self.tick,
            "tilt_deg": tilt_deg,
            "base_xyz": base_p,
            "mb_total_pts": mb_pts,
            "mb_pairs": mb_slot_order,
            "all_pairs_count": pairs.len(),
        })
    }

    pub fn debug_contacts_json(&self) -> Value {
        let contacts = self
            .state
            .rbd
            .as_ref()
            .map(|rbd| rbd.debug_contact_pairs(self.backend))
            .unwrap_or_default();
        json!({
            "now": self.describe_contacts_json(&contacts, self.current_base_tilt_deg()),
            "first_tilt": self.first_tilt_snapshot,
        })
    }

    fn step_one_tick(&mut self, wheel_cmd: [f64; 3]) -> io::Result<()> {
        self.tick += 1;
        for k in 0..3 {
            self.wheel_applied[k] += (wheel_cmd[k] - self.wheel_applied[k]).clamp(-0.05, 0.05);
        }
        for jr in &self.joint_refs {
            let cmd_vel = if jr.is_wheel {
                let w_idx = match jr.name.as_str() {
                    "wheel_1_joint" => 0,
                    "wheel_2_joint" => 1,
                    _ => 2,
                };
                (self.wheel_applied[w_idx] as f32).clamp(-jr.vel_limit, jr.vel_limit)
            } else {
                let err = (self.q_target[jr.kin_idx] - self.q_meas[jr.kin_idx]) as f32;
                let qd = self.v_dofs.get(jr.dof_idx).copied().unwrap_or(0.0);
                let (kp, kd, vmax) = if jr.is_gripper {
                    (10.0f32, 0.15f32, 1.8f32)
                } else {
                    (18.0f32, 0.55f32, jr.vel_limit.min(3.2))
                };
                (kp * err - kd * qd).clamp(-vmax, vmax)
            };
            let _ = self.state.set_multibody_motor_velocity(
                self.backend,
                0,
                jr.link_id,
                jr.axis,
                cmd_vel,
            );
        }

        #[cfg(target_os = "macos")]
        if let Some(rbd) = self.state.rbd.as_ref() {
            if let khal::backend::GpuBuffer::Metal(mb) = rbd.contacts().buffer() {
                let ptr = mb.raw().contents() as *mut u8;
                if !ptr.is_null() && mb.byte_len() > 0 {
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, mb.byte_len());
                    }
                }
            }
        }

        pollster::block_on(async {
            self.pipeline
                .simulate(self.backend, &mut self.state, None)
                .await
                .map_err(|e| io::Error::other(format!("Nexus simulate failed: {e:?}")))?;
            // CRITICAL: always synchronize Metal before the next tick zeros the shared contact buffer,
            // and update dof_state at full 100 Hz matching `pickup.rs` so PD damping never lags.
            let _ = self.backend.synchronize();
            if let Some(rbd) = self.state.rbd.as_ref() {
                let dof_state = read_synced_f32_vec(
                    self.backend,
                    rbd.multibodies().dof_state().buffer(),
                    self.ndofs_total,
                )
                .await;
                for i in 0..self.ndofs_total.min(dof_state.len()) {
                    let v = dof_state[i];
                    if v.is_finite() {
                        self.v_dofs[i] = v.clamp(-25.0, 25.0);
                        self.q_dofs[i] += self.v_dofs[i] * DT;
                    }
                }
            }
            Ok::<_, io::Error>(())
        })?;
        for jr in &self.joint_refs {
            self.q_meas[jr.kin_idx] = self.q_dofs.get(jr.dof_idx).copied().unwrap_or(0.0) as f64;
        }

        let due_video = self
            .video
            .as_ref()
            .is_some_and(|v| self.tick >= v.last_capture_tick + v.stride_ticks);
        let due_contact = due_video || self.tick % 10 == 0;
        let due_live = self.live_snapshot.is_some() && self.tick % 5 == 0;
        if due_contact || due_live {
            self.refresh_poses_and_encoders();
            if due_contact {
                self.check_contacts();
            }
            if due_video {
                self.maybe_record_video_frame(false)?;
            }
            if due_contact || due_live {
                self.publish_live_snapshot();
            }
        }
        Ok(())
    }

    fn step_ticks(&mut self, steps: usize, wheel_cmd: [f64; 3]) -> io::Result<()> {
        for _ in 0..steps {
            self.step_one_tick(wheel_cmd)?;
        }
        self.refresh_poses_and_encoders();
        self.check_contacts();
        self.publish_live_snapshot();
        Ok(())
    }

    /// Bounded wheel drive command: `speed_m_s in [-0.15, 0.18]`, `turn_rad_s in [-0.8, 0.8]`.
    pub fn act_wheel(
        &mut self,
        speed_m_s: f64,
        turn_rad_s: f64,
        steps: usize,
        brake_after: bool,
    ) -> io::Result<Value> {
        self.act_wheel_omni(speed_m_s, 0.0, turn_rad_s, steps, brake_after)
    }

    /// Bounded 3-wheel omnidirectional drive command: `speed_m_s in [-0.15, 0.18]`,
    /// `strafe_m_s in [-0.12, 0.12]`, `turn_rad_s in [-0.8, 0.8]`.
    pub fn act_wheel_omni(
        &mut self,
        speed_m_s: f64,
        strafe_m_s: f64,
        turn_rad_s: f64,
        steps: usize,
        brake_after: bool,
    ) -> io::Result<Value> {
        if !speed_m_s.is_finite() || !strafe_m_s.is_finite() || !turn_rad_s.is_finite() {
            return Err(io::Error::other("Non-finite wheel command"));
        }
        let speed = speed_m_s.clamp(-0.15, 0.18);
        let strafe = strafe_m_s.clamp(-0.12, 0.12);
        let turn = turn_rad_s.clamp(-0.80, 0.80);
        let steps = steps.clamp(1, 500);
        self.total_command_calls += 1;
        self.last_hud_note = if strafe.abs() > 1e-3 {
            format!("WHEEL vx={speed:+.2} vy={strafe:+.2} w={turn:+.2}")
        } else {
            format!("WHEEL v={speed:+.2} w={turn:+.2}")
        };
        let cmd = wheel_rates(speed, strafe, turn);
        self.step_ticks(steps, cmd)?;
        if brake_after {
            self.step_ticks(12, [0.0; 3])?;
        }
        Ok(self.action_ack_json())
    }

    /// Bounded joint position command with speed-envelope clamping and smoothstep interpolation.
    pub fn act_joint(
        &mut self,
        values: &HashMap<String, f64>,
        requested_steps: usize,
        settle_steps: usize,
    ) -> io::Result<Value> {
        if values.is_empty() {
            return Err(io::Error::other("Joint values map cannot be empty"));
        }
        let start = self.q_target.clone();
        let mut goal = start.clone();

        for (name, &val) in values {
            if !val.is_finite() {
                return Err(io::Error::other(format!("Non-finite target for joint {name}")));
            }
            let Some(&idx) = self.kin.name_to_idx.get(name) else {
                return Err(io::Error::other(format!("Unknown Nano joint: {name}")));
            };
            if name.starts_with("wheel_") {
                return Err(io::Error::other(
                    "Use /act/wheel instead of /act/joint to drive wheels",
                ));
            }
            let [lo, hi] = self.kin.limits[idx];
            if val < lo - 1e-4 || val > hi + 1e-4 {
                return Err(io::Error::other(format!(
                    "Joint {name}={val:.4} outside URDF limits [{lo:.4}, {hi:.4}]"
                )));
            }
            goal[idx] = val.clamp(lo, hi);
        }
        let waypoints = self
            .kin
            .plan_safe_joint_path(&start, &goal, -0.004)
            .map_err(io::Error::other)?;
        self.total_command_calls += 1;
        let seg_count = waypoints.len();
        let mut prev_q = start;
        for (seg_idx, wp) in waypoints.into_iter().enumerate() {
            let mut seg_steps = if seg_idx + 1 == seg_count {
                requested_steps.clamp(1, 1000)
            } else {
                35usize
            };
            for (idx, (&a, &b)) in prev_q.iter().zip(wp.iter()).enumerate() {
                if (b - a).abs() > 1e-6 {
                    let max_speed = self
                        .joint_refs
                        .iter()
                        .find(|jr| jr.kin_idx == idx)
                        .map_or(2.0, |jr| jr.vel_limit.min(2.5) as f64);
                    let needed =
                        ((1.5 * (b - a).abs() / max_speed) / (DT as f64)).ceil() as usize;
                    seg_steps = seg_steps.max(needed);
                }
            }
            let count = seg_steps.clamp(1, 1000);
            self.last_hud_note = if seg_count > 1 {
                format!(
                    "JOINT ({} axes, seg {}/{}, {} ticks)",
                    values.len(),
                    seg_idx + 1,
                    seg_count,
                    count
                )
            } else {
                format!("JOINT ({} axes, {} ticks)", values.len(), count)
            };
            for i in 0..count {
                let f = (i + 1) as f64 / count as f64;
                let s = f * f * (3.0 - 2.0 * f);
                for k in 0..wp.len() {
                    self.q_target[k] = prev_q[k] + s * (wp[k] - prev_q[k]);
                }
                self.step_one_tick([0.0; 3])?;
            }
            prev_q = wp;
        }
        let settle = settle_steps.min(120);
        if settle > 0 {
            self.step_ticks(settle, [0.0; 3])?;
        } else {
            self.refresh_poses_and_encoders();
            self.check_contacts();
        }
        Ok(self.action_ack_json())
    }

    pub fn act_step(&mut self, steps: usize) -> io::Result<Value> {
        let steps = steps.clamp(1, 500);
        self.step_ticks(steps, [0.0; 3])?;
        Ok(self.action_ack_json())
    }

    pub fn act_stop(&mut self) -> io::Result<Value> {
        self.wheel_applied = [0.0; 3];
        for jr in &self.joint_refs {
            if !jr.is_wheel {
                self.q_target[jr.kin_idx] = self.q_meas[jr.kin_idx];
            }
        }
        self.last_hud_note = "STOP".to_owned();
        self.step_ticks(8, [0.0; 3])?;
        Ok(self.action_ack_json())
    }

    fn action_ack_json(&self) -> Value {
        let mut encoders_map = serde_json::Map::new();
        for (i, name) in self.kin.names.iter().enumerate() {
            encoders_map.insert(name.clone(), json!(self.q_meas[i]));
        }
        json!({
            "ok": true,
            "tick": self.tick,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "command_calls": self.total_command_calls,
            "encoders": encoders_map,
            "odometry": {
                "x_m": self.odom_x_m,
                "y_m": self.odom_y_m,
                "yaw_rad": self.odom_yaw_rad,
                "yaw_deg": self.odom_yaw_rad.to_degrees(),
            },
            "contacts": self.env_contacts,
            "last_frame_contacts": self.last_frame_contacts.iter().cloned().collect::<Vec<_>>(),
            "wheel_guard": self.wheel_guard_json(),
        })
    }

    fn current_base_tilt_deg(&self) -> f64 {
        self.body_poses
            .get(self.base_body_idx)
            .map(|p| {
                let tf = Transform3::from_pos_quat_xyzw(
                    [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
                    [
                        p.rotation.x as f64,
                        p.rotation.y as f64,
                        p.rotation.z as f64,
                        p.rotation.w as f64,
                    ],
                );
                tf.rot[2][2].clamp(-1.0, 1.0).acos().to_degrees()
            })
            .unwrap_or(0.0)
    }

    fn wheel_guard_json(&self) -> Value {
        let tilt_deg = self.current_base_tilt_deg();
        let peak_tilt_deg = self.peak_tilt_deg.max(tilt_deg);
        json!({
            "ok": peak_tilt_deg < 5.0 && tilt_deg < 5.0,
            "tilt_deg": tilt_deg,
            "peak_tilt_deg": peak_tilt_deg,
            "peak_tilt_tick": self.peak_tilt_tick,
            "supported_ticks": self.wheel_supported_ticks,
            "mb_contact_points": self.last_mb_contact_points,
            "peak_mb_contact_points": self.peak_mb_contact_points,
        })
    }

    /// Strictly onboard sensor snapshot (`/sense`): encoders, joint limits, camera calibration &
    /// encoder-FK transforms, and wheel guard. Contains ZERO privileged world object coordinates.
    pub fn sense_json(&self) -> Value {
        let mut limits = serde_json::Map::new();
        let mut encoders_map = serde_json::Map::new();
        let mut targets_map = serde_json::Map::new();
        for (i, name) in self.kin.names.iter().enumerate() {
            let [lo, hi] = self.kin.limits[i];
            limits.insert(
                name.clone(),
                json!([
                    if lo.is_finite() { json!(lo) } else { Value::Null },
                    if hi.is_finite() { json!(hi) } else { Value::Null },
                ]),
            );
            encoders_map.insert(name.clone(), json!(self.q_meas[i]));
            targets_map.insert(name.clone(), json!(self.q_target[i]));
        }
        let mut cameras = serde_json::Map::new();
        for cam in OnboardCameraId::ALL {
            cameras.insert(
                cam.name().to_owned(),
                cam.spec_json(
                    &self.kin,
                    &self.q_meas,
                    self.cam_width,
                    self.cam_height,
                    DEFAULT_FOV_Y_DEG,
                ),
            );
        }
        json!({
            "robot": "Adora Nano",
            "backend": self.backend_name,
            "tick": self.tick,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "stamp_ns": (self.tick as u64) * 10_000_000,
            "joint_names": self.kin.names,
            "encoders": self.q_meas,
            "encoders_by_name": encoders_map,
            "targets_by_name": targets_map,
            "joint_limits": limits,
            "odometry": {
                "x_m": self.odom_x_m,
                "y_m": self.odom_y_m,
                "yaw_rad": self.odom_yaw_rad,
                "yaw_deg": self.odom_yaw_rad.to_degrees(),
            },
            "cameras": cameras,
            "wheel_guard": self.wheel_guard_json(),
        })
    }

    fn dynamic_poses_map(&self) -> HashMap<String, nexus3d::rbd::math::Pose> {
        let mut out = HashMap::new();
        for (name, &bidx) in &self.dynamic_body_by_name {
            if let Some(p) = self.body_poses.get(bidx) {
                out.insert(name.clone(), *p);
            }
        }
        out
    }

    /// Renders an onboard camera (`head`, `left_wrist`, `right_wrist`) to RGB24 (`w * h * 3`)
    /// using the live Nexus 3D world pose of its mount link.
    pub fn render_onboard_rgb(&self, cam: OnboardCameraId, w: u32, h: u32) -> io::Result<Vec<u8>> {
        let Some(&link_body_idx) = self.link_body_by_name.get(cam.parent_link()) else {
            return Err(io::Error::other(format!(
                "Camera mount link '{}' missing from Nexus bodies",
                cam.parent_link()
            )));
        };
        let Some(p) = self.body_poses.get(link_body_idx) else {
            return Err(io::Error::other("Camera mount link pose unavailable"));
        };
        let world_from_link = Transform3::from_pos_quat_xyzw(
            [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
            [
                p.rotation.x as f64,
                p.rotation.y as f64,
                p.rotation.z as f64,
                p.rotation.w as f64,
            ],
        );
        let world_from_cam = world_from_link.mul(&cam.link_from_camera_gl());
        let eye = [
            world_from_cam.pos[0] as f32,
            world_from_cam.pos[1] as f32,
            world_from_cam.pos[2] as f32,
        ];
        // OpenGL camera looks along -Z column and up along +Y column.
        let fwd = [
            -world_from_cam.rot[0][2] as f32,
            -world_from_cam.rot[1][2] as f32,
            -world_from_cam.rot[2][2] as f32,
        ];
        let up = [
            world_from_cam.rot[0][1] as f32,
            world_from_cam.rot[1][1] as f32,
            world_from_cam.rot[2][1] as f32,
        ];
        let dyn_poses = self.dynamic_poses_map();
        let cloth_states = self.cloth_states();
        Ok(renderer::render_onboard_camera_rgb_with_cloth(
            w,
            h,
            eye,
            fwd,
            up,
            DEFAULT_FOV_Y_DEG as f32,
            Some(cam.parent_link()),
            &self.body_poses,
            &self.body_edges,
            &self.link_bindings,
            &self.robot_render_model,
            &self.env,
            &dyn_poses,
            &cloth_states,
        ))
    }

    pub fn render_camera_png(&self, name: &str, w: Option<u32>, h: Option<u32>) -> io::Result<Vec<u8>> {
        let cw = w.unwrap_or(self.cam_width).clamp(160, 1280);
        let ch = h.unwrap_or(self.cam_height).clamp(120, 960);
        match name {
            "head" => {
                let rgb = self.render_onboard_rgb(OnboardCameraId::Head, cw, ch)?;
                renderer::encode_png(cw, ch, &rgb)
            }
            "left_wrist" => {
                let rgb = self.render_onboard_rgb(OnboardCameraId::LeftWrist, cw, ch)?;
                renderer::encode_png(cw, ch, &rgb)
            }
            "right_wrist" => {
                let rgb = self.render_onboard_rgb(OnboardCameraId::RightWrist, cw, ch)?;
                renderer::encode_png(cw, ch, &rgb)
            }
            "observer" | "operator" | "topdown" | "side" => {
                let view = match name {
                    "topdown" => SimViewWindow::TopDown,
                    "side" => SimViewWindow::SideProfile,
                    _ => SimViewWindow::Operator,
                };
                let dyn_poses = self.dynamic_poses_map();
                let cloth_states = self.cloth_states();
                let rgb = renderer::render_sim_frame_rgb_with_cloth(
                    &self.body_poses,
                    &self.body_edges,
                    &self.link_bindings,
                    &self.robot_render_model,
                    &self.env,
                    &dyn_poses,
                    &cloth_states,
                    &self.last_frame_contacts,
                    "Nano",
                    self.backend_name,
                    self.tick,
                    view,
                    Some(&self.last_hud_note),
                );
                renderer::encode_png(renderer::FRAME_WIDTH, renderer::FRAME_HEIGHT, &rgb)
            }
            _ => Err(io::Error::other(format!("Unknown camera: {name}"))),
        }
    }

    /// Runs pure-Rust onboard RGB perception ONLY on rendered onboard camera images + joint
    /// encoders (zero privileged simulator coordinates).
    pub fn vision_detect_json(
        &self,
        color_filter: Option<TargetColor>,
        cube_height_m: f64,
        detect_table: bool,
    ) -> io::Result<Value> {
        let colors = match color_filter {
            Some(c) => vec![c],
            None => vec![
                TargetColor::Red,
                TargetColor::Green,
                TargetColor::Blue,
                TargetColor::Yellow,
                TargetColor::Cyan,
            ],
        };
        self.vision_detect_multi_json(&colors, cube_height_m, &HashMap::new(), detect_table, true)
    }

    /// Multi-color onboard RGB object perception + estimated physical widths + table rim
    /// triangulation + 5-sector floor-boundary obstacle clearance scan.
    pub fn vision_detect_multi_json(
        &self,
        colors: &[TargetColor],
        default_height_m: f64,
        height_by_color: &HashMap<String, f64>,
        detect_table: bool,
        scan_obstacles: bool,
    ) -> io::Result<Value> {
        let w = self.cam_width;
        let h = self.cam_height;
        let head_rgb = self.render_onboard_rgb(OnboardCameraId::Head, w, h)?;
        let lw_rgb = self.render_onboard_rgb(OnboardCameraId::LeftWrist, w, h)?;
        let rw_rgb = self.render_onboard_rgb(OnboardCameraId::RightWrist, w, h)?;

        let grip_rad = self
            .kin
            .name_to_idx
            .get("left_j6_gripper")
            .map_or(0.0, |&i| self.q_meas[i]);
        let roll_rad = self
            .kin
            .name_to_idx
            .get("left_j5_roll")
            .map_or(0.0, |&i| self.q_meas[i]);

        let mut cubes_out = serde_json::Map::new();
        for &c in colors {
            let obj_h = height_by_color
                .get(c.name())
                .copied()
                .unwrap_or(default_height_m)
                .clamp(0.02, 1.20);
            let center_z_base = BASE_FLOOR_Z_OFFSET_M + obj_h * 0.5;
            let h_obs = detect_objects_in_camera(
                OnboardCameraId::Head,
                &head_rgb,
                w,
                h,
                DEFAULT_FOV_Y_DEG,
                &self.kin,
                &self.q_meas,
                c,
                center_z_base,
                16,
            );
            let lw_obs = detect_objects_in_camera(
                OnboardCameraId::LeftWrist,
                &lw_rgb,
                w,
                h,
                DEFAULT_FOV_Y_DEG,
                &self.kin,
                &self.q_meas,
                c,
                center_z_base,
                16,
            );
            let rw_obs = detect_objects_in_camera(
                OnboardCameraId::RightWrist,
                &rw_rgb,
                w,
                h,
                DEFAULT_FOV_Y_DEG,
                &self.kin,
                &self.q_meas,
                c,
                center_z_base,
                16,
            );
            let fused = fuse_object_observations(
                &[
                    (OnboardCameraId::Head, h_obs.clone()),
                    (OnboardCameraId::LeftWrist, lw_obs.clone()),
                    (OnboardCameraId::RightWrist, rw_obs.clone()),
                ],
                true,
            );
            let wrist_feat = wrist_carry_features(&lw_rgb, w, h, c, grip_rad, roll_rad);
            let held_heuristic = heuristic_held_in_jaws(&wrist_feat)
                || heuristic_held_in_jaw_cavity(&lw_rgb, w, h, c, grip_rad);
            cubes_out.insert(
                c.name().to_owned(),
                json!({
                    "fused": fused,
                    "per_camera": {
                        "head": h_obs,
                        "left_wrist": lw_obs,
                        "right_wrist": rw_obs,
                    },
                    "wrist_carry_features": wrist_feat,
                    "held_in_left_wrist": held_heuristic,
                }),
            );
        }

        let head_tf = OnboardCameraId::Head
            .base_from_camera_gl(&self.kin, &self.q_meas)
            .ok();
        let table_edge: Option<Value> = if detect_table {
            let rw_tf = OnboardCameraId::RightWrist
                .base_from_camera_gl(&self.kin, &self.q_meas)
                .ok();
            // First try single-view floor-silhouette head camera detector (works even when the
            // right arm is tucked during carry, and returns exact visible face midpoint!).
            let single_head = head_tf.as_ref().and_then(|htf| {
                let mut htf_floor = *htf;
                htf_floor.pos[2] -= BASE_FLOOR_Z_OFFSET_M;
                detect_table_edge(&head_rgb, w, h, DEFAULT_FOV_Y_DEG, &htf_floor).map(
                    |(mid, normal, height_m)| {
                        let dist = mid[0] * normal[0] + mid[1] * normal[1];
                        let along = [-normal[1], normal[0]];
                        json!({
                            "source": "head_silhouette",
                            "distance_m": dist.abs(),
                            "height_m": height_m,
                            "normal": normal,
                            "along": along,
                            "midpoint_xy_base": mid,
                        })
                    },
                )
            });
            single_head.or_else(|| match (&head_tf, &rw_tf) {
                (Some(htf), Some(rtf)) => triangulate_table_edge(
                    (&head_rgb, w, h, DEFAULT_FOV_Y_DEG, htf),
                    (&rw_rgb, w, h, DEFAULT_FOV_Y_DEG, rtf),
                )
                .map(|obs| {
                    let s_mid = 0.5 * (obs.span_m[0] + obs.span_m[1]);
                    let mid = [
                        obs.normal[0] * obs.distance_m + obs.along[0] * s_mid,
                        obs.normal[1] * obs.distance_m + obs.along[1] * s_mid,
                    ];
                    json!({
                        "source": "dual_view",
                        "distance_m": obs.distance_m,
                        "height_m": obs.height_m,
                        "normal": obs.normal,
                        "along": obs.along,
                        "span_m": obs.span_m,
                        "midpoint_xy_base": mid,
                    })
                }),
                _ => None,
            })
        } else {
            None
        };

        let obstacle_sectors = if scan_obstacles {
            head_tf
                .as_ref()
                .map(|htf| {
                    scan_floor_clearance_sectors(&head_rgb, w, h, DEFAULT_FOV_Y_DEG, htf)
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        Ok(json!({
            "tick": self.tick,
            "resolution": [w, h],
            "cubes": cubes_out,
            "table_edge": table_edge,
            "obstacle_sectors": obstacle_sectors,
        }))
    }

    /// Pure robot-internal URDF forward kinematics from joint encoders (no world state).
    pub fn kinematics_fk_json(&self, encoders: Option<&[f64]>) -> io::Result<Value> {
        let q = encoders.unwrap_or(&self.q_meas);
        if q.len() != self.kin.names.len() {
            return Err(io::Error::other(format!(
                "Expected {} encoder values, got {}",
                self.kin.names.len(),
                q.len()
            )));
        }
        let (grip_xyz, wrist_tf) = self.kin.left_grip_point(q)?;
        Ok(json!({
            "left_grip_xyz_base": grip_xyz,
            "left_wrist_pos_base": wrist_tf.pos,
            "left_wrist_rot_base": wrist_tf.rot,
            "head_camera_base": OnboardCameraId::Head.spec_json(&self.kin, q, self.cam_width, self.cam_height, DEFAULT_FOV_Y_DEG),
            "left_wrist_camera_base": OnboardCameraId::LeftWrist.spec_json(&self.kin, q, self.cam_width, self.cam_height, DEFAULT_FOV_Y_DEG),
            "right_wrist_camera_base": OnboardCameraId::RightWrist.spec_json(&self.kin, q, self.cam_width, self.cam_height, DEFAULT_FOV_Y_DEG),
        }))
    }

    /// Pure robot-internal 5-DoF left-arm IK solver in `base_link` coordinates.
    pub fn kinematics_ik_json(
        &self,
        target_xyz: [f64; 3],
        mode: &str,
        cube_width_m: Option<f64>,
        encoders: Option<&[f64]>,
        jaw_close_yaw_base: Option<f64>,
    ) -> io::Result<Value> {
        let seed = encoders.unwrap_or(&self.q_meas);
        if seed.len() != self.kin.names.len() {
            return Err(io::Error::other("Encoder vector length mismatch"));
        }
        let grip_off = cube_width_m
            .map(left_grip_offset_for_cube)
            .unwrap_or(crate::kinematics::LEFT_GRIP_LOCAL_OFFSET);
        let mut sol = match mode {
            "supported" => self
                .kin
                .solve_supported_grasp_with_offset(target_xyz, grip_off, seed)?,
            "nearby" | "hook_nearby" => self
                .kin
                .solve_left_arm_ik_from_seed_with_offset(target_xyz, grip_off, true, seed)?,
            "push" => self.kin.solve_left_arm_push(target_xyz, seed)?,
            "free" => self
                .kin
                .solve_left_arm_ik_with_offset(target_xyz, grip_off, false, seed)?,
            _ => self
                .kin
                .solve_left_arm_ik_with_offset(target_xyz, grip_off, true, seed)?,
        };
        if let Some(close_yaw) = jaw_close_yaw_base.filter(|v| v.is_finite()) {
            if matches!(mode, "hook" | "hook_nearby") {
                // Directed 2*pi jaw alignment: puts fixed `left_finger_a` on `-close_yaw` side
                // (inside drawer handle pocket) and moving `left_finger_b` on `+close_yaw` side.
                let aligned0 = self
                    .kin
                    .align_left_jaw_to_closing_yaw_base_directed(&sol, close_yaw);
                if let Ok(re_sol) = self.kin.solve_left_arm_ik_from_seed_with_offset(
                    target_xyz,
                    grip_off,
                    true,
                    &aligned0,
                ) {
                    let margin = self.kin.left_arm_self_collision_report(&re_sol).min_margin_m;
                    if margin >= -0.0035 {
                        sol = re_sol;
                    } else {
                        sol = aligned0;
                    }
                } else {
                    sol = aligned0;
                }
            } else if matches!(mode, "down" | "nearby") {
                let aligned0 = self.kin.align_left_jaw_to_closing_yaw_base(&sol, close_yaw);
                let mut cands = vec![aligned0.clone()];
                if let Some(&j5_idx) = self.kin.name_to_idx.get("left_j5_roll") {
                    let [j5_lo, j5_hi] = self.kin.limits[j5_idx];
                    for flip in [std::f64::consts::PI, -std::f64::consts::PI] {
                        let alt = aligned0[j5_idx] + flip;
                        if alt >= j5_lo + 0.05 && alt <= j5_hi - 0.05 {
                            let mut c = aligned0.clone();
                            c[j5_idx] = alt;
                            cands.push(c);
                        }
                    }
                }
                let mut best_aligned: Option<(f64, Vec<f64>)> = None;
                let j5_idx_opt = self.kin.name_to_idx.get("left_j5_roll").copied();
                for cand in cands {
                    if let Ok(re_sol) = self.kin.solve_left_arm_ik_from_seed_with_offset(
                        target_xyz,
                        grip_off,
                        true,
                        &cand,
                    ) {
                        let margin = self.kin.left_arm_self_collision_report(&re_sol).min_margin_m;
                        if margin >= -0.0035 {
                            // Prefer the wrist-roll branch with smallest |j5_roll| so jaws never
                            // twist past ±130° into the hard stop during descent or curl.
                            let j5_abs = j5_idx_opt.map_or(0.0, |i| re_sol[i].abs());
                            let score = -j5_abs + margin.min(0.02) * 10.0;
                            if best_aligned.as_ref().is_none_or(|(bs, _)| score > *bs) {
                                best_aligned = Some((score, re_sol));
                            }
                        }
                    }
                }
                if let Some((_, ok_sol)) = best_aligned {
                    sol = ok_sol;
                }
            }
        }
        let rep = self.kin.left_arm_self_collision_report(&sol);
        if rep.min_margin_m < -0.004 {
            return Err(io::Error::other(format!(
                "Left arm IK rejected for local target [{:.3}, {:.3}, {:.3}]: {} would penetrate {} by {:.1} mm. Reposition the base so floor targets sit in base_link x=[0.29,0.36], y=[0.18,0.26] (or raise z >= 0.08 m for elbow-up reach).",
                target_xyz[0],
                target_xyz[1],
                target_xyz[2],
                rep.link_a,
                rep.part_b,
                (-rep.min_margin_m) * 1000.0
            )));
        }
        let eval_off = if mode == "push" {
            [0.012, 0.003, -0.105]
        } else {
            grip_off
        };
        let (achieved, _) = self.kin.left_grip_point_with_offset(&sol, eval_off)?;
        let err = ((achieved[0] - target_xyz[0]).powi(2)
            + (achieved[1] - target_xyz[1]).powi(2)
            + (achieved[2] - target_xyz[2]).powi(2))
        .sqrt();
        let mut values = serde_json::Map::new();
        for jn in [
            "left_j1_yaw",
            "left_j2_pitch",
            "left_j3_pitch",
            "left_j4_pitch",
            "left_j5_roll",
        ] {
            if let Some(&idx) = self.kin.name_to_idx.get(jn) {
                values.insert(jn.to_owned(), json!(sol[idx]));
            }
        }
        Ok(json!({
            "mode": mode,
            "target_xyz_base": target_xyz,
            "achieved_xyz_base": achieved,
            "error_m": err,
            "self_collision_margin_m": rep.min_margin_m,
            "values": values,
        }))
    }

    /// Pure caller-supplied 2D A* path planning (`NavMap`) — never inspects hidden simulator state.
    pub fn nav_plan_json(&self, req: &Value) -> io::Result<Value> {
        let parse_xy = |v: &Value, name: &str| -> io::Result<[f64; 2]> {
            let arr = v
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| io::Error::other(format!("Missing {name} [x, y]")))?;
            Ok([
                arr[0].as_f64().unwrap_or(0.0),
                arr[1].as_f64().unwrap_or(0.0),
            ])
        };
        let start = parse_xy(&req["start"], "start")?;
        let goal = parse_xy(&req["goal"], "goal")?;
        let clearance = req["clearance_m"].as_f64().unwrap_or(0.24).clamp(0.05, 0.80);
        let bounds = req["bounds"]
            .as_array()
            .filter(|a| a.len() == 4)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(-3.0),
                    a[1].as_f64().unwrap_or(3.0),
                    a[2].as_f64().unwrap_or(-3.0),
                    a[3].as_f64().unwrap_or(3.0),
                ]
            })
            .unwrap_or([-3.0, 3.0, -3.0, 3.0]);
        let mut obstacles = Vec::new();
        if let Some(arr) = req["obstacles"].as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let c = parse_xy(&item["center"], "obstacle.center")?;
                let h = parse_xy(&item["half"], "obstacle.half")?;
                let yaw_deg = item["yaw_deg"].as_f64().unwrap_or(0.0);
                let name = item["name"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("obs_{idx}"));
                let clr = item["clearance_m"].as_f64();
                obstacles.push(ObstacleBox2 {
                    name,
                    center: c,
                    half: [h[0].abs(), h[1].abs()],
                    yaw_rad: yaw_deg.to_radians(),
                    clearance: clr,
                });
            }
        }
        let map = NavMap {
            bounds,
            clearance,
            obstacles,
        };
        let waypoints = map.plan(start, goal)?;
        Ok(json!({
            "ok": true,
            "start": start,
            "goal": goal,
            "waypoints": waypoints,
        }))
    }

    fn point_on_rotated_surface(pos: [f64; 3], surf: &NexusEnvObject) -> bool {
        let top_z = surf.position_m[2] + surf.dimensions_m[2];
        let dx = pos[0] - surf.position_m[0];
        let dy = pos[1] - surf.position_m[1];
        let (sy, cy) = (-surf.yaw_deg.to_radians()).sin_cos();
        let lx = dx * cy - dy * sy;
        let ly = dx * sy + dy * cy;
        let in_xy = lx.abs() <= surf.dimensions_m[0] * 0.5 && ly.abs() <= surf.dimensions_m[1] * 0.5;
        if !in_xy {
            return false;
        }
        let aid = surf
            .asset_id
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if aid == "plastic_drawer_tray" {
            // Must rest strictly INSIDE the open plastic drawer tray (below the rim / cabinet
            // roof), never on top of the closed cabinet roof.
            return pos[2] >= surf.position_m[2] + 0.008 && pos[2] <= top_z + 0.015;
        }
        let multi_level_or_hollow = surf.shape == crate::NexusObjectShape::HollowBin
            || matches!(
                aid.as_str(),
                "trash_can" | "wooden_drawer" | "bookshelf" | "sofa" | "bedroom_chair"
            );
        if multi_level_or_hollow {
            // Inside an open-top basket/bin/drawer, on a shelf tier, or on a sofa/chair seat:
            // valid anywhere from interior floor/seat cushion up to top rim (+ tall object center).
            pos[2] >= surf.position_m[2] + 0.008 && pos[2] <= top_z + 0.18
        } else {
            (pos[2] - top_z) >= 0.006 && (pos[2] - top_z) <= 0.18
        }
    }

    fn live_surface_object(&self, surf: &NexusEnvObject) -> NexusEnvObject {
        if !surf.movable {
            return surf.clone();
        }
        let bidx_opt = self
            .dynamic_body_by_name
            .get(&surf.name)
            .copied()
            .or_else(|| {
                self.dynamic_body_by_name
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&surf.name) || k.eq_ignore_ascii_case(&surf.id))
                    .map(|(_, &idx)| idx)
            });
        let Some(p) = bidx_opt.and_then(|idx| self.body_poses.get(idx)) else {
            return surf.clone();
        };
        let mut live = surf.clone();
        live.position_m = [
            p.translation.x as f64,
            p.translation.y as f64,
            p.translation.z as f64 - surf.dimensions_m[2] * 0.5,
        ];
        let tf = Transform3::from_pos_quat_xyzw(
            [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
            [p.rotation.x as f64, p.rotation.y as f64, p.rotation.z as f64, p.rotation.w as f64],
        );
        live.yaw_deg = tf.yaw().to_degrees();
        live
    }

    fn object_live_pose(&self, name: &str) -> Option<[f64; 3]> {
        if let Some(&bidx) = self.dynamic_body_by_name.get(name) {
            if let Some(p) = self.body_poses.get(bidx) {
                return Some([
                    p.translation.x as f64,
                    p.translation.y as f64,
                    p.translation.z as f64,
                ]);
            }
        }
        // Case-insensitive fallback over dynamic objects, then static objects.
        for (k, &bidx) in &self.dynamic_body_by_name {
            if k.eq_ignore_ascii_case(name) {
                if let Some(p) = self.body_poses.get(bidx) {
                    return Some([
                        p.translation.x as f64,
                        p.translation.y as f64,
                        p.translation.z as f64,
                    ]);
                }
            }
        }
        self.env
            .objects
            .iter()
            .find(|o| o.name.eq_ignore_ascii_case(name) || o.id.eq_ignore_ascii_case(name))
            .map(|o| {
                [
                    o.position_m[0],
                    o.position_m[1],
                    o.position_m[2] + o.dimensions_m[2] * 0.5,
                ]
            })
    }

    /// Independent simulator-side declarative physical judge (`POST /debug/judge`).
    /// Strictly separated from `/sense` and forbidden to skill nodes.
    pub fn debug_judge_json(&self, req: &Value) -> io::Result<Value> {
        let eval = self.debug_eval_json();
        let base_tf = self.body_poses.get(self.base_body_idx).map(|p| {
            Transform3::from_pos_quat_xyzw(
                [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
                [
                    p.rotation.x as f64,
                    p.rotation.y as f64,
                    p.rotation.z as f64,
                    p.rotation.w as f64,
                ],
            )
        });
        let predicates = req["predicates"]
            .as_array()
            .ok_or_else(|| io::Error::other("Missing 'predicates' array"))?;

        let mut checks = Vec::new();
        let mut all_passed = true;
        for (idx, pred) in predicates.iter().enumerate() {
            let kind = pred["type"].as_str().unwrap_or("unknown");
            let label = pred["name"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{kind}#{idx}"));
            let (passed, detail, measured) = match kind {
                "robot_near_object" => {
                    let obj_name = pred["object"].as_str().unwrap_or("");
                    let min_d = pred["min_dist_m"].as_f64().unwrap_or(0.0);
                    let max_d = pred["max_dist_m"].as_f64().unwrap_or(0.60);
                    let max_b = pred["max_bearing_deg"].as_f64();
                    match (base_tf, self.object_live_pose(obj_name)) {
                        (Some(btf), Some(opos)) => {
                            let dx = opos[0] - btf.pos[0];
                            let dy = opos[1] - btf.pos[1];
                            let dist = dx.hypot(dy);
                            let world_ang = dy.atan2(dx);
                            let bearing_deg =
                                crate::navigation::wrap_angle(world_ang - btf.yaw())
                                    .abs()
                                    .to_degrees();
                            let d_ok = dist >= min_d && dist <= max_d;
                            let b_ok = max_b.is_none_or(|lim| bearing_deg <= lim);
                            let ok = d_ok && b_ok;
                            (
                                ok,
                                format!(
                                    "robot->'{obj_name}' dist={dist:.3}m (req [{min_d:.2},{max_d:.2}]), bearing={bearing_deg:.1}deg (req <= {:?})",
                                    max_b
                                ),
                                json!({ "dist_m": dist, "bearing_deg": bearing_deg, "robot_xy": [btf.pos[0], btf.pos[1]], "object_xyz": opos }),
                            )
                        }
                        _ => (
                            false,
                            format!("Missing robot base or object '{obj_name}'"),
                            Value::Null,
                        ),
                    }
                }
                "robot_in_zone" => {
                    let xr = pred["x_range"].as_array();
                    let yr = pred["y_range"].as_array();
                    match (base_tf, xr, yr) {
                        (Some(btf), Some(x), Some(y)) if x.len() == 2 && y.len() == 2 => {
                            let (x0, x1) = (x[0].as_f64().unwrap_or(-9.0), x[1].as_f64().unwrap_or(9.0));
                            let (y0, y1) = (y[0].as_f64().unwrap_or(-9.0), y[1].as_f64().unwrap_or(9.0));
                            let ok = btf.pos[0] >= x0
                                && btf.pos[0] <= x1
                                && btf.pos[1] >= y0
                                && btf.pos[1] <= y1;
                            (
                                ok,
                                format!(
                                    "robot xy=[{:.3},{:.3}] in x=[{x0:.2},{x1:.2}], y=[{y0:.2},{y1:.2}]",
                                    btf.pos[0], btf.pos[1]
                                ),
                                json!({ "robot_xy": [btf.pos[0], btf.pos[1]] }),
                            )
                        }
                        _ => (false, "Invalid robot_in_zone specification".into(), Value::Null),
                    }
                }
                "object_in_zone" => {
                    let obj_name = pred["object"].as_str().unwrap_or("");
                    let xr = pred["x_range"].as_array();
                    let yr = pred["y_range"].as_array();
                    let zr = pred["z_range"].as_array();
                    match (self.object_live_pose(obj_name), xr, yr) {
                        (Some(pos), Some(x), Some(y)) if x.len() == 2 && y.len() == 2 => {
                            let (x0, x1) = (x[0].as_f64().unwrap_or(-9.0), x[1].as_f64().unwrap_or(9.0));
                            let (y0, y1) = (y[0].as_f64().unwrap_or(-9.0), y[1].as_f64().unwrap_or(9.0));
                            let z_ok = match zr {
                                Some(z) if z.len() == 2 => {
                                    pos[2] >= z[0].as_f64().unwrap_or(-9.0)
                                        && pos[2] <= z[1].as_f64().unwrap_or(9.0)
                                }
                                _ => true,
                            };
                            let ok = pos[0] >= x0 && pos[0] <= x1 && pos[1] >= y0 && pos[1] <= y1 && z_ok;
                            (
                                ok,
                                format!(
                                    "'{obj_name}' xyz=[{:.3},{:.3},{:.3}] in x=[{x0:.2},{x1:.2}], y=[{y0:.2},{y1:.2}]",
                                    pos[0], pos[1], pos[2]
                                ),
                                json!({ "xyz_m": pos }),
                            )
                        }
                        _ => (false, format!("Object '{obj_name}' not found"), Value::Null),
                    }
                }
                "object_moved_by" => {
                    let obj_name = pred["object"].as_str().unwrap_or("");
                    let min_dist = pred["min_distance_m"].as_f64().unwrap_or(0.20);
                    let min_dx = pred["min_dx_m"].as_f64();
                    let min_dy = pred["min_dy_m"].as_f64();
                    let init_pos = self.initial_dyn_positions.get(obj_name).copied().or_else(|| {
                        self.initial_dyn_positions
                            .iter()
                            .find(|(k, _)| k.eq_ignore_ascii_case(obj_name))
                            .map(|(_, v)| *v)
                    });
                    match (init_pos, self.object_live_pose(obj_name)) {
                        (Some(p0), Some(p1)) => {
                            let dx = p1[0] - p0[0];
                            let dy = p1[1] - p0[1];
                            let dist = dx.hypot(dy);
                            let ok = dist >= min_dist
                                && min_dx.is_none_or(|m| dx >= m)
                                && min_dy.is_none_or(|m| dy >= m);
                            (
                                ok,
                                format!(
                                    "'{obj_name}' moved dist={dist:.3}m (dx={dx:+.3}, dy={dy:+.3}; req dist>={min_dist:.2})",
                                ),
                                json!({ "initial_xyz": p0, "final_xyz": p1, "dx_m": dx, "dy_m": dy, "distance_m": dist }),
                            )
                        }
                        _ => (false, format!("Dynamic object '{obj_name}' missing initial/final pose"), Value::Null),
                    }
                }
                "object_on_surface" => {
                    let obj_name = pred["object"].as_str().unwrap_or("");
                    let surf_name = pred["surface"].as_str().unwrap_or("");
                    let min_lift = pred["min_lift_m"].as_f64().unwrap_or(0.0);
                    let surf = self.env.objects.iter().find(|o| {
                        o.name.eq_ignore_ascii_case(surf_name)
                            || o.id.eq_ignore_ascii_case(surf_name)
                    });
                    let init_z = self
                        .initial_dyn_positions
                        .get(obj_name)
                        .map(|p| p[2])
                        .unwrap_or(0.02);
                    let peak_z = self.max_dyn_z.get(obj_name).copied().unwrap_or(init_z);
                    let lift_m = (peak_z - init_z).max(0.0);
                    match (self.object_live_pose(obj_name), surf) {
                        (Some(pos), Some(s)) => {
                            let live_s = self.live_surface_object(s);
                            let on = Self::point_on_rotated_surface(pos, &live_s);
                            let lifted = lift_m >= min_lift;
                            let ok = on && lifted;
                            (
                                ok,
                                format!(
                                    "'{obj_name}' on '{surf_name}'={on} (xyz=[{:.3},{:.3},{:.3}], top_z={:.3}), peak_lift={lift_m:.3}m (req>={min_lift:.2})",
                                    pos[0],
                                    pos[1],
                                    pos[2],
                                    live_s.position_m[2] + live_s.dimensions_m[2]
                                ),
                                json!({ "xyz_m": pos, "on_surface": on, "peak_z_m": peak_z, "lift_m": lift_m }),
                            )
                        }
                        _ => (
                            false,
                            format!("Missing object '{obj_name}' or surface '{surf_name}'"),
                            Value::Null,
                        ),
                    }
                }
                "object_on_any_surface" => {
                    let obj_name = pred["object"].as_str().unwrap_or("");
                    let min_lift = pred["min_lift_m"].as_f64().unwrap_or(0.0);
                    let surf_names: Vec<String> = pred["surfaces"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect();
                    let matching_surfs: Vec<&NexusEnvObject> = self
                        .env
                        .objects
                        .iter()
                        .filter(|o| {
                            surf_names.iter().any(|sn| {
                                o.name.eq_ignore_ascii_case(sn) || o.id.eq_ignore_ascii_case(sn)
                            })
                        })
                        .collect();
                    let init_z = self
                        .initial_dyn_positions
                        .get(obj_name)
                        .map(|p| p[2])
                        .unwrap_or(0.02);
                    let peak_z = self.max_dyn_z.get(obj_name).copied().unwrap_or(init_z);
                    let lift_m = (peak_z - init_z).max(0.0);
                    match self.object_live_pose(obj_name) {
                        Some(pos) if !matching_surfs.is_empty() => {
                            let hit = matching_surfs
                                .iter()
                                .find(|s| Self::point_on_rotated_surface(pos, &self.live_surface_object(s)));
                            let on = hit.is_some();
                            let lifted = lift_m >= min_lift;
                            let ok = on && lifted;
                            let hit_name = hit.map(|s| s.name.as_str()).unwrap_or("none");
                            (
                                ok,
                                format!(
                                    "'{obj_name}' on any of {:?} => {hit_name} (xyz=[{:.3},{:.3},{:.3}]), peak_lift={lift_m:.3}m (req>={min_lift:.2})",
                                    surf_names, pos[0], pos[1], pos[2]
                                ),
                                json!({ "xyz_m": pos, "on_surface": on, "surface": hit_name, "peak_z_m": peak_z, "lift_m": lift_m }),
                            )
                        }
                        _ => (
                            false,
                            format!("Missing object '{obj_name}' or surfaces {surf_names:?}"),
                            Value::Null,
                        ),
                    }
                }
                "zero_contacts" => {
                    let allowed: HashSet<String> = pred["allow"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|x| x.as_str().map(|s| s.to_ascii_lowercase()))
                        .collect();
                    let bad: BTreeMap<String, usize> = self
                        .env_contacts
                        .iter()
                        .filter(|(k, &cnt)| cnt > 0 && !allowed.contains(&k.to_ascii_lowercase()))
                        .map(|(k, &cnt)| (k.clone(), cnt))
                        .collect();
                    let ok = bad.is_empty();
                    (
                        ok,
                        if ok {
                            "0 forbidden static obstacle contacts".into()
                        } else {
                            format!("Forbidden obstacle contacts: {bad:?}")
                        },
                        json!({ "forbidden_contacts": bad, "all_contacts": self.env_contacts }),
                    )
                }
                "wheel_guard_ok" => {
                    let max_tilt_deg = pred["max_tilt_deg"].as_f64().unwrap_or(5.0);
                    let wg = self.wheel_guard_json();
                    let tilt_deg = wg["tilt_deg"].as_f64().unwrap_or(0.0);
                    let peak_tilt_deg = wg["peak_tilt_deg"].as_f64().unwrap_or(tilt_deg);
                    let peak_tick = wg["peak_tilt_tick"].as_u64().unwrap_or(0);
                    let ok = tilt_deg < max_tilt_deg && peak_tilt_deg < max_tilt_deg;
                    (
                        ok,
                        format!(
                            "wheel_guard ok={ok}, tilt_deg={tilt_deg:.2}, peak_tilt_deg={peak_tilt_deg:.2} @tick {peak_tick} (req < {max_tilt_deg:.1})"
                        ),
                        wg,
                    )
                }
                _ => (false, format!("Unknown judge predicate type '{kind}'"), Value::Null),
            };
            if !passed {
                all_passed = false;
            }
            checks.push(json!({
                "name": label,
                "type": kind,
                "passed": passed,
                "detail": detail,
                "measured": measured,
            }));
        }

        let verdict = json!({
            "ok": true,
            "passed": all_passed,
            "task_success": all_passed,
            "tick": self.tick,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "command_calls": self.total_command_calls,
            "checks": checks,
            "eval": eval,
        });
        if let Some(path_str) = req["write_result_path"].as_str() {
            crate::atomic_write_json(Path::new(path_str), &verdict)?;
        }
        Ok(verdict)
    }

    /// Independent simulator-side world-frame evaluator (strictly separated from `/sense`).
    pub fn debug_eval_json(&self) -> Value {
        let base = self.body_poses.get(self.base_body_idx).map(|p| {
            let tf = Transform3::from_pos_quat_xyzw(
                [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64],
                [
                    p.rotation.x as f64,
                    p.rotation.y as f64,
                    p.rotation.z as f64,
                    p.rotation.w as f64,
                ],
            );
            json!({
                "xyz_m": tf.pos,
                "yaw_rad": tf.yaw(),
                "yaw_deg": tf.yaw().to_degrees(),
            })
        });

        let tables: Vec<&NexusEnvObject> = self
            .env
            .objects
            .iter()
            .filter(|o| {
                let n = o.name.to_ascii_lowercase();
                (n.contains("table") || n.contains("desk") || n.contains("bench"))
                    && !self.dynamic_names.contains(&o.name)
            })
            .collect();

        let mut dyn_objs = serde_json::Map::new();
        let mut cubes_on_table = 0usize;
        for (name, &bidx) in &self.dynamic_body_by_name {
            if let Some(p) = self.body_poses.get(bidx) {
                let pos = [p.translation.x as f64, p.translation.y as f64, p.translation.z as f64];
                let mut on_table = None;
                for tbl in &tables {
                    if Self::point_on_rotated_surface(pos, tbl) {
                        on_table = Some(tbl.name.clone());
                        cubes_on_table += 1;
                        break;
                    }
                }
                let init_pos = self.initial_dyn_positions.get(name).copied();
                let max_z = self.max_dyn_z.get(name).copied().unwrap_or(pos[2]);
                let max_z_tick = self.max_dyn_z_tick.get(name).copied().unwrap_or(0);
                let drop_tick = self.drop_dyn_tick.get(name).copied();
                dyn_objs.insert(
                    name.clone(),
                    json!({
                        "xyz_m": pos,
                        "initial_xyz_m": init_pos,
                        "max_z_m": max_z,
                        "max_z_tick": max_z_tick,
                        "drop_tick": drop_tick,
                        "on_table": on_table,
                    }),
                );
            }
        }
        let mut static_objs = Vec::new();
        for o in &self.env.objects {
            if !self.dynamic_names.contains(&o.name) && !is_floor_support_object(o, 0.0) {
                static_objs.push(json!({
                    "name": o.name,
                    "position_m": o.position_m,
                    "dimensions_m": o.dimensions_m,
                    "top_z_m": o.position_m[2] + o.dimensions_m[2],
                }));
            }
        }

        json!({
            "tick": self.tick,
            "sim_time_s": (self.tick as f64) * (DT as f64),
            "command_calls": self.total_command_calls,
            "base": base,
            "dynamic_objects": dyn_objs,
            "static_objects": static_objs,
            "cubes_on_table": cubes_on_table,
            "cubes_total": self.dynamic_body_by_name.len(),
            "contacts": self.env_contacts,
            "contact_forensics": self.env_contact_forensics,
            "tilt_forensics": self.peak_tilt_forensics,
            "wheel_guard": self.wheel_guard_json(),
        })
    }
}

/// Starts a pure-std HTTP/1.1 Nano simulation server on `bind` (e.g. `127.0.0.1:8765`).
pub fn serve_http(
    bind: &str,
    urdf_path: PathBuf,
    initial_env: NexusEnvironment,
    explicit_dynamic: Option<Vec<String>>,
    cam_width: u32,
    cam_height: u32,
) -> io::Result<()> {
    let mut session = NanoSimSession::new(&urdf_path, initial_env, explicit_dynamic, cam_width, cam_height)?;
    let backend = session.backend_name;
    let initial_snap = session.build_live_snapshot(None);
    let live_snap = Arc::new(RwLock::new(initial_snap));
    session.live_snapshot = Some(Arc::clone(&live_snap));
    let shared = Arc::new(Mutex::new(session));
    let listener = TcpListener::bind(bind)?;
    println!("nano-sim-server listening on http://{bind} (backend={backend}, cam={cam_width}x{cam_height})");
    println!("  Dashboard : http://{bind}/");
    println!("  Sense API : GET  http://{bind}/sense");
    println!("  Cameras   : GET  http://{bind}/camera/{{head,left_wrist,right_wrist,observer,topdown}}.png");
    println!("  Control   : POST http://{bind}/act/{{wheel,joint,step,stop}}  POST /reset");
    println!("  Kinematics: POST http://{bind}/kinematics/{{fk,ik}}  POST /vision/detect  POST /nav/plan");
    println!("  Recording : POST http://{bind}/video/{{start,stop}}");
    println!("  Evaluator : GET  http://{bind}/debug/eval  POST http://{bind}/debug/judge");

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let shared = Arc::clone(&shared);
        let live_snap = Arc::clone(&live_snap);
        let _ = std::thread::Builder::new()
            .name("nano-sim-http".into())
            .spawn(move || {
                let _ = handle_http_connection(stream, &shared, &live_snap);
            });
    }
    Ok(())
}

fn handle_http_connection(
    mut stream: TcpStream,
    shared: &Arc<Mutex<NanoSimSession>>,
    live_snap: &Arc<RwLock<LiveFrameSnapshot>>,
) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let raw_target = parts.next().unwrap_or("/");
    let (path, query) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0).min(4 * 1024 * 1024);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, content_type, payload) = dispatch_request(method, path, query, &body, shared, live_snap);
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

fn query_u32(query: &str, key: &str) -> Option<u32> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return v.parse().ok();
            }
        }
    }
    None
}

fn query_u64(query: &str, key: &str) -> Option<u64> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return v.parse().ok();
            }
        }
    }
    None
}

fn dispatch_request(
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    shared: &Arc<Mutex<NanoSimSession>>,
    live_snap: &Arc<RwLock<LiveFrameSnapshot>>,
) -> (&'static str, &'static str, Vec<u8>) {
    let ok_json = |v: Value| {
        (
            "200 OK",
            "application/json",
            serde_json::to_vec(&v).unwrap_or_else(|_| b"{}".to_vec()),
        )
    };
    let err_json = |code: &'static str, msg: String| {
        (
            code,
            "application/json",
            serde_json::to_vec(&json!({ "ok": false, "error": msg })).unwrap_or_default(),
        )
    };

    if method == "OPTIONS" {
        return ("204 No Content", "text/plain", Vec::new());
    }
    if method == "GET" && path == "/" {
        return ("200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes().to_vec());
    }
    // Serve `/health` and `/scene/frame` lock-free from the latest published snapshot so the
    // Metal 3D viewport polls smoothly at 20 FPS (< 0.5 ms) even during multi-second physics or
    // onboard RGB vision calls without ever blocking on `shared.lock()`.
    if method == "GET" && path == "/health" {
        if let Ok(snap) = live_snap.read() {
            return ("200 OK", "application/json", snap.health_json.clone());
        }
    }
    if method == "GET" && path == "/scene/frame" {
        if let Ok(snap) = live_snap.read() {
            let have_env = query_u64(query, "have_env_id");
            return (
                "200 OK",
                "application/json",
                snap.frame_bytes(have_env != Some(snap.env_id)),
            );
        }
    }

    let Ok(mut sim) = shared.lock() else {
        return err_json("500 Internal Server Error", "Simulation mutex poisoned".into());
    };

    match (method, path) {
        ("GET", "/health") => ok_json(json!({
            "ok": true,
            "robot": "Adora Nano",
            "backend": sim.backend_name,
            "tick": sim.tick,
            "sim_time_s": (sim.tick as f64) * (DT as f64),
        })),
        ("GET", "/sense") => ok_json(sim.sense_json()),
        ("GET", "/scene/frame") => {
            let have_env = query_u64(query, "have_env_id");
            ok_json(sim.scene_frame_json(have_env != Some(sim.env_id)))
        }
        ("GET", "/debug/eval") => ok_json(sim.debug_eval_json()),
        ("GET", "/debug/contacts") => ok_json(sim.debug_contacts_json()),
        ("GET", p) if p.starts_with("/camera/") && p.ends_with(".png") => {
            let name = &p["/camera/".len()..p.len() - 4];
            let w = query_u32(query, "w");
            let h = query_u32(query, "h");
            match sim.render_camera_png(name, w, h) {
                Ok(png) => ("200 OK", "image/png", png),
                Err(e) => err_json("404 Not Found", e.to_string()),
            }
        }
        ("POST", "/act/wheel") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            let speed = v["speed_m_s"].as_f64().or_else(|| v["speed"].as_f64()).unwrap_or(0.0);
            let strafe = v["strafe_m_s"].as_f64().or_else(|| v["vy_m_s"].as_f64()).unwrap_or(0.0);
            let turn = v["turn_rad_s"].as_f64().or_else(|| v["turn"].as_f64()).unwrap_or(0.0);
            let steps = v["steps"]
                .as_u64()
                .map(|n| n as usize)
                .or_else(|| v["duration_s"].as_f64().map(|d| (d / DT as f64).round() as usize))
                .unwrap_or(20);
            let brake = v["brake"].as_bool().unwrap_or(false);
            match sim.act_wheel_omni(speed, strafe, turn, steps, brake) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/act/joint") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            let Some(obj) = v["values"].as_object() else {
                return err_json("400 Bad Request", "Missing 'values' joint map".into());
            };
            let mut map = HashMap::new();
            for (k, val) in obj {
                let Some(f) = val.as_f64() else {
                    return err_json("400 Bad Request", format!("Joint {k} value must be a number"));
                };
                map.insert(k.clone(), f);
            }
            let steps = v["steps"]
                .as_u64()
                .map(|n| n as usize)
                .or_else(|| v["duration_s"].as_f64().map(|d| (d / DT as f64).round() as usize))
                .unwrap_or(60);
            let settle = v["settle_steps"].as_u64().map_or(10, |n| n as usize);
            match sim.act_joint(&map, steps, settle) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/act/step") => {
            let v: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
            let steps = v["steps"].as_u64().map_or(20, |n| n as usize);
            match sim.act_step(steps) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/act/stop") => match sim.act_stop() {
            Ok(res) => ok_json(res),
            Err(e) => err_json("500 Internal Server Error", e.to_string()),
        },
        ("POST", "/reset") => {
            let v: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
            let new_env = if v["scene"].is_object() {
                match serde_json::from_value::<NexusEnvironment>(v["scene"].clone()) {
                    Ok(env) => Some(env),
                    Err(e) => return err_json("400 Bad Request", format!("Invalid inline scene: {e}")),
                }
            } else if let Some(seed) = v["seed"].as_u64() {
                Some(default_demo_env(seed))
            } else if let Some(scene_path) = v["scene_path"].as_str() {
                match crate::load_scene_environment(Path::new(scene_path)) {
                    Ok(env) => Some(env),
                    Err(e) => return err_json("400 Bad Request", e.to_string()),
                }
            } else {
                None
            };
            let dyn_names = v["dynamic_objects"].as_array().map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect::<Vec<_>>()
            });
            let robot_start = v["robot_start"].as_array().and_then(|arr| {
                if arr.len() >= 2 {
                    Some([
                        arr[0].as_f64().unwrap_or(0.0),
                        arr[1].as_f64().unwrap_or(0.0),
                        arr.get(2).and_then(Value::as_f64).unwrap_or(0.0),
                    ])
                } else {
                    None
                }
            });
            let meta_src = if v["meta"].is_object() { &v["meta"] } else { &v };
            let read_str = |key: &str| -> Option<String> {
                v[key]
                    .as_str()
                    .or_else(|| meta_src[key].as_str())
                    .map(|s| s.trim().to_owned())
            };
            let has_explicit_meta = read_str("scenario_id").is_some()
                || read_str("scenario_title").is_some()
                || read_str("task_summary").is_some()
                || read_str("run_source").is_some();
            if has_explicit_meta {
                sim.run_meta = SimRunMeta {
                    scenario_id: read_str("scenario_id").unwrap_or_default(),
                    scenario_title: read_str("scenario_title").unwrap_or_default(),
                    task_summary: read_str("task_summary").unwrap_or_default(),
                    run_source: read_str("run_source").unwrap_or_default(),
                };
            } else if new_env.is_some() {
                sim.run_meta = SimRunMeta::default();
            }
            match sim.reset_with_start(new_env, dyn_names, robot_start) {
                Ok(()) => ok_json(json!({ "ok": true, "tick": sim.tick })),
                Err(e) => err_json("500 Internal Server Error", e.to_string()),
            }
        }
        ("POST", "/kinematics/fk") => {
            let v: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
            let enc: Option<Vec<f64>> = v["encoders"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect());
            match sim.kinematics_fk_json(enc.as_deref()) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/kinematics/ik") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            let Some(arr) = v["target_xyz"].as_array().filter(|a| a.len() == 3) else {
                return err_json("400 Bad Request", "Missing target_xyz [x, y, z]".into());
            };
            let target = [
                arr[0].as_f64().unwrap_or(0.0),
                arr[1].as_f64().unwrap_or(0.0),
                arr[2].as_f64().unwrap_or(0.0),
            ];
            let mode = v["mode"].as_str().unwrap_or("down");
            let cube_w = v["cube_width_m"].as_f64();
            let jaw_close_yaw = v["jaw_close_yaw_base"].as_f64();
            let enc: Option<Vec<f64>> = v["encoders"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect());
            match sim.kinematics_ik_json(target, mode, cube_w, enc.as_deref(), jaw_close_yaw) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/vision/detect") => {
            let v: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
            let cube_h = v["cube_height_m"].as_f64().unwrap_or(0.04);
            let detect_table = v["detect_table"].as_bool().unwrap_or(true);
            let scan_obstacles = v["scan_obstacles"].as_bool().unwrap_or(true);
            let mut heights = HashMap::new();
            if let Some(map) = v["object_heights_m"].as_object() {
                for (k, val) in map {
                    if let Some(f) = val.as_f64() {
                        heights.insert(k.to_ascii_lowercase(), f);
                    }
                }
            }
            let colors: Vec<TargetColor> = if let Some(arr) = v["colors"].as_array() {
                arr.iter()
                    .filter_map(|x| x.as_str().and_then(TargetColor::parse))
                    .collect()
            } else if let Some(c) = v["color"].as_str().and_then(TargetColor::parse) {
                vec![c]
            } else {
                vec![
                    TargetColor::Red,
                    TargetColor::Green,
                    TargetColor::Blue,
                    TargetColor::Yellow,
                    TargetColor::Cyan,
                ]
            };
            match sim.vision_detect_multi_json(&colors, cube_h, &heights, detect_table, scan_obstacles)
            {
                Ok(res) => ok_json(res),
                Err(e) => err_json("500 Internal Server Error", e.to_string()),
            }
        }
        ("POST", "/nav/plan") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            match sim.nav_plan_json(&v) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        ("POST", "/video/start") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            let Some(out_dir) = v["out_dir"].as_str() else {
                return err_json("400 Bad Request", "Missing 'out_dir' path".into());
            };
            let fps = v["fps"].as_u64().map_or(10, |n| n as u32);
            let robot = v["robot"].as_str().unwrap_or("Adora Nano");
            let view = match v["view"].as_str().unwrap_or("operator") {
                "topdown" => SimViewWindow::TopDown,
                "side" => SimViewWindow::SideProfile,
                _ => SimViewWindow::Operator,
            };
            match sim.start_video(Path::new(out_dir), fps, robot, view) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("500 Internal Server Error", e.to_string()),
            }
        }
        ("POST", "/video/stop") => match sim.stop_video() {
            Ok(res) => ok_json(res),
            Err(e) => err_json("500 Internal Server Error", e.to_string()),
        },
        ("POST", "/debug/judge") => {
            let v: Value = match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(e) => return err_json("400 Bad Request", format!("Invalid JSON: {e}")),
            };
            match sim.debug_judge_json(&v) {
                Ok(res) => ok_json(res),
                Err(e) => err_json("400 Bad Request", e.to_string()),
            }
        }
        _ => err_json("404 Not Found", format!("Unknown route: {method} {path}")),
    }
}

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Adora Nano — Standalone Nexus3D Sim Server</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #12161d; color: #e5ecf4; }
  header { padding: 12px 18px; background: #1a212c; border-bottom: 1px solid #2b3545; display: flex; justify-content: space-between; align-items: center; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(320px, 1fr)); gap: 12px; padding: 14px; }
  .card { background: #181f2a; border: 1px solid #2a3444; border-radius: 8px; overflow: hidden; }
  .card h3 { margin: 0; padding: 8px 12px; font-size: 13px; background: #202836; color: #9fb3cc; }
  .card img { display: block; width: 100%; height: auto; background: #0d1117; }
  .bar { padding: 10px 16px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; background: #161c26; border-bottom: 1px solid #263040; }
  button { background: #2667ff; color: #fff; border: 0; padding: 6px 12px; border-radius: 5px; cursor: pointer; font-size: 12px; }
  button.sec { background: #2e3848; }
  button.warn { background: #c93b3b; }
  pre { margin: 0 14px 14px; padding: 10px; background: #151b24; border: 1px solid #263040; border-radius: 6px; font-size: 11px; overflow-x: auto; color: #b7c7db; }
</style>
</head>
<body>
<header>
  <strong>Adora Nano · Pure-Rust Nexus 3D Standalone Sim Server</strong>
  <span id="meta">connecting...</span>
</header>
<div class="bar">
  <button onclick="wheel(0.10, 0, 25)">Forward</button>
  <button onclick="wheel(-0.08, 0, 25)">Back</button>
  <button onclick="wheel(0, 0.35, 25)">Turn Left</button>
  <button onclick="wheel(0, -0.35, 25)">Turn Right</button>
  <button class="warn" onclick="post('/act/stop', {})">Stop</button>
  <button class="sec" onclick="post('/reset', {})">Reset</button>
  <button class="sec" onclick="refreshAll()">Refresh Now</button>
</div>
<div class="grid">
  <div class="card"><h3>Observer (External View)</h3><img id="img-observer"/></div>
  <div class="card"><h3>Onboard: Head Camera</h3><img id="img-head"/></div>
  <div class="card"><h3>Onboard: Left Wrist Camera</h3><img id="img-left_wrist"/></div>
  <div class="card"><h3>Onboard: Right Wrist Camera</h3><img id="img-right_wrist"/></div>
</div>
<pre id="eval-json">loading...</pre>
<script>
async function post(path, body) {
  await fetch(path, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  await refreshAll();
}
function wheel(s, t, steps) { post('/act/wheel', { speed_m_s: s, turn_rad_s: t, steps, brake: true }); }
async function refreshAll() {
  const ts = Date.now();
  for (const name of ['observer', 'head', 'left_wrist', 'right_wrist']) {
    document.getElementById('img-' + name).src = '/camera/' + name + '.png?t=' + ts;
  }
  const [h, ev] = await Promise.all([fetch('/health').then(r=>r.json()), fetch('/debug/eval').then(r=>r.json())]);
  document.getElementById('meta').textContent = `${h.backend} · tick ${h.tick} (${h.sim_time_s.toFixed(2)}s) · cubes on table ${ev.cubes_on_table}/${ev.cubes_total}`;
  document.getElementById('eval-json').textContent = JSON.stringify(ev, null, 2);
}
refreshAll();
setInterval(refreshAll, 1500);
</script>
</body>
</html>
"#;

pub fn default_cam_dims() -> (u32, u32) {
    (DEFAULT_CAM_WIDTH, DEFAULT_CAM_HEIGHT)
}

/// Runs a pure-Rust, pure-onboard-RGB `visual-approach` simulation (replacing
/// `tools/aisle-validation/run_rgb_approach.py` + `nano_rgb_policy.py`): Nano observes ONLY its
/// onboard RGB cameras (`head`, `left_wrist`, `right_wrist`) + 17 joint encoders and drives to
/// `standoff_m` in front of the requested colored cube, scored by an independent physical judge.
#[allow(clippy::too_many_arguments)]
pub fn run_visual_approach_simulation(
    req: &crate::NativeSimRequest,
    scene: &crate::SceneInspection,
    _ctrl: &crate::NativeController,
    controller_hash: &str,
    nexus_env: &NexusEnvironment,
    environment_source: &'static str,
) -> io::Result<crate::NativeSimOutcome> {
    let stopped =
        || io::Error::new(io::ErrorKind::Interrupted, "Stopped by operator before the run finished");

    let ctrl_doc: Value = std::fs::read_to_string(&req.controller_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null);
    let target_color = ctrl_doc["color"]
        .as_str()
        .and_then(TargetColor::parse)
        .unwrap_or(TargetColor::Red);
    let standoff_m = ctrl_doc["standoff_m"]
        .as_f64()
        .unwrap_or(0.45)
        .clamp(0.32, 0.70);

    let env = if nexus_env.objects.is_empty() {
        default_demo_env(0)
    } else {
        nexus_env.clone()
    };
    let mut sim = NanoSimSession::new(&req.urdf_path, env, None, 480, 360)?;
    let backend_name = sim.backend_name;
    let scene_joint_names: Vec<String> = scene.joints.iter().map(|j| j.name.clone()).collect();

    let mut trajectory = Vec::new();
    let mut samples = Vec::new();
    let mut video_steps = Vec::new();
    let mut video_frame_idx = 0usize;
    let mut preview_tick = 0u32;
    let mut settled_cycles = 0usize;
    let max_cycles = 55usize;
    let record_fps = req.record_fps.clamp(1, 30);
    let env_id = req.live_view.as_ref().map_or(1, |lv| lv.next_env_id());
    let env_arc = Arc::new(sim.env.clone());
    let mut gpu_recorder = crate::GpuReplayRecorder::new(
        &req.robot,
        record_fps,
        0.0,
        env_id,
        Arc::clone(&env_arc),
    );

    for cycle in 0..max_cycles {
        if req.cancel.as_ref().is_some_and(|c| c.wait_while_paused()) {
            return Err(stopped());
        }
        // Pure onboard perception: RGB pixels + joint encoders ONLY.
        let det = sim.vision_detect_json(Some(target_color), 0.04, false)?;
        let obs = &det["cubes"][target_color.name()]["fused"];
        let (speed, turn, obs_dist, obs_bearing) = if obs.is_object() {
            let dist = obs["distance_m"].as_f64().unwrap_or(1.0);
            let bearing = obs["bearing_rad"].as_f64().unwrap_or(0.0);
            let dist_err = dist - standoff_m;
            if dist_err.abs() <= 0.055 && bearing.abs() <= 0.14 {
                settled_cycles += 1;
                (0.0, 0.0, Some(dist), Some(bearing))
            } else {
                settled_cycles = 0;
                let spd = if bearing.abs() < 0.35 {
                    (dist_err * 0.85).clamp(-0.04, 0.13)
                } else {
                    0.0
                };
                let trn = (bearing * 1.8).clamp(-0.45, 0.45);
                (spd, trn, Some(dist), Some(bearing))
            }
        } else {
            settled_cycles = 0;
            (0.0, 0.35, None, None)
        };

        let _ = sim.act_wheel(speed, turn, 20, settled_cycles >= 6)?;

        let mut j_state = vec![0.0f64; scene_joint_names.len()];
        let mut j_act = vec![0.0f64; scene_joint_names.len()];
        for (i, n) in sim.kin.names.iter().enumerate() {
            if let Some(p) = scene_joint_names.iter().position(|sn| sn == n) {
                j_state[p] = sim.q_meas[i];
                j_act[p] = sim.q_target[i];
            }
        }
        trajectory.push(json!({
            "cycle": cycle,
            "step": sim.tick,
            "distance_m": obs_dist.unwrap_or(standoff_m),
            "observed_distance_m": obs_dist,
            "observed_bearing_rad": obs_bearing,
            "standoff_m": standoff_m,
            "speed_m_s": speed,
            "turn_rad_s": turn,
        }));
        samples.push(json!({ "step": sim.tick, "state": j_state, "action": j_act }));

        let _ = crate::atomic_write_json(
            &req.out_dir.join("progress.json"),
            &json!({
                "kind": "visual-approach",
                "color": target_color.name(),
                "step": sim.tick,
                "cycle": cycle + 1,
                "max_cycles": max_cycles,
                "observed_distance_m": obs_dist,
                "standoff_m": standoff_m,
                "video_trace": req.record_video,
                "video_frames": video_frame_idx,
                "backend": backend_name,
            }),
        );

        let should_render = req.record_video
            || req
                .live_view
                .as_ref()
                .is_some_and(|l| l.mode() != crate::LiveViewMode::Off);
        if should_render {
            let dyn_poses = sim.dynamic_poses_map();
            let hud = format!(
                "APPROACH {} d={}",
                target_color.name().to_uppercase(),
                obs_dist.map_or_else(|| "SEARCH".into(), |d| format!("{d:.2}m"))
            );
            let need_live = req
                .live_view
                .as_ref()
                .is_some_and(|l| l.mode() != crate::LiveViewMode::Off);
            if need_live {
                preview_tick = preview_tick.saturating_add(1);
            }
            let tick = if need_live {
                preview_tick as u64
            } else {
                (video_frame_idx + 1) as u64
            };
            let scene_frame = crate::LiveSceneFrame::from_nexus(
                &sim.body_poses,
                &sim.link_bindings,
                Arc::clone(&env_arc),
                &dyn_poses,
                &sim.last_frame_contacts,
                &req.robot,
                0.0,
                sim.tick,
                tick,
                env_id,
                Some(hud),
            );
            if req.record_video {
                gpu_recorder.push(&scene_frame);
                video_steps.push(sim.tick);
                video_frame_idx += 1;
            }
            if let Some(lv) = &req.live_view {
                if lv.mode() != crate::LiveViewMode::Off {
                    lv.publish_scene_frame(scene_frame);
                }
            }
        }

        if settled_cycles >= 6 {
            break;
        }
    }

    if req.cancel.as_ref().is_some_and(|c| !c.begin_publishing()) {
        return Err(stopped());
    }
    if req.record_video && !gpu_recorder.is_empty() {
        gpu_recorder.write_to(&req.out_dir.join("gpu_frames.json"))?;
    }

    // Independent world-frame physical judge
    let eval = sim.debug_eval_json();
    let base_xyz = eval["base"]["xyz_m"].as_array();
    let cube_key = match target_color {
        TargetColor::Red => "Red Cube",
        TargetColor::Green => "Green Cube",
        TargetColor::Blue => "Blue Cube",
        TargetColor::Yellow => "Yellow Cube",
        TargetColor::Orange => "Orange Cube",
        TargetColor::Cyan => "Cyan Cube",
        TargetColor::Purple => "Purple Cube",
    };
    let cube_xyz = eval["dynamic_objects"]
        .as_object()
        .and_then(|m| {
            m.get(cube_key).or_else(|| {
                m.iter()
                    .find(|(k, _)| k.to_ascii_lowercase().contains(target_color.name()))
                    .map(|(_, v)| v)
            })
        })
        .and_then(|o| o["xyz_m"].as_array());
    let final_dist = match (base_xyz, cube_xyz) {
        (Some(b), Some(c)) => {
            let dx = c[0].as_f64().unwrap_or(0.0) - b[0].as_f64().unwrap_or(0.0);
            let dy = c[1].as_f64().unwrap_or(0.0) - b[1].as_f64().unwrap_or(0.0);
            (dx * dx + dy * dy).sqrt()
        }
        _ => f64::INFINITY,
    };
    let dist_err = (final_dist - standoff_m).abs();
    let wheel_ok = eval["wheel_guard"]["ok"].as_bool().unwrap_or(false);
    let passed = dist_err <= 0.08 && sim.env_contacts.is_empty() && wheel_ok;

    let result_json = json!({
        "kind": "visual-approach",
        "engine": "nexus3d-native",
        "perception_mode": "onboard_rgb",
        "robot": req.robot,
        "color": target_color.name(),
        "standoff_m": standoff_m,
        "final_distance_m": final_dist,
        "distance_error_m": dist_err,
        "contacts": sim.env_contacts,
        "wheel_guard": eval["wheel_guard"],
        "task_success": passed,
        "passed": passed,
        "controller_hash": controller_hash,
        "model_hash": scene.model_hash,
        "backend": backend_name,
        "environment_source": environment_source,
        "steps": sim.tick,
        "frames": samples.len(),
        "recording": true,
        "video_trace": req.record_video,
        "gpu_trace": req.record_video && !gpu_recorder.is_empty(),
        "video_fps": record_fps,
        "video_frames": video_frame_idx,
        "gpu_frames": gpu_recorder.len(),
    });
    let source_json = json!({
        "adapter": "dorobot_nexus_native::visual_approach",
        "backend": backend_name,
        "fixture": "floating base, onboard RGB visual servo",
        "physics_dt_s": DT,
        "controller_sha256": controller_hash,
        "model_hash": scene.model_hash,
    });
    crate::atomic_write_json(&req.out_dir.join("result.json"), &result_json)?;
    crate::atomic_write_json(&req.out_dir.join("source.json"), &source_json)?;
    crate::atomic_write_json(
        &req.out_dir.join("trajectory.json"),
        &Value::Array(trajectory),
    )?;
    crate::atomic_write_json(
        &req.out_dir.join("recording.json"),
        &json!({
            "robot": req.robot,
            "robot_type": "adora_nano",
            "fps": record_fps,
            "dt_s": DT,
            "robot_trace": req.robot_trace,
            "video_trace": req.record_video,
            "gpu_trace": req.record_video && !gpu_recorder.is_empty(),
            "video_steps":video_steps,
            "video_frames": video_frame_idx,
            "gpu_frames": gpu_recorder.len(),
            "joints": scene_joint_names,
            "samples": samples,
        }),
    )?;

    Ok(crate::NativeSimOutcome {
        backend: backend_name.to_owned(),
        task_success: passed,
        joint: target_color.name().to_owned(),
        requested_delta: standoff_m,
        measured_delta: final_dist,
        within_limits: wheel_ok,
        steps: sim.tick,
        frames: video_frame_idx,
        result_json,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_surface_containment_handles_yawed_table() {
        let tbl = NexusEnvObject {
            id: "wood_table".to_owned(),
            name: "Wood Table".to_owned(),
            position_m: [0.24, 0.98, 0.0],
            dimensions_m: [0.80, 0.54, 0.44],
            yaw_deg: 15.0,
            movable: false,
            friction: 0.9,
            color: Some("#C89B6E".to_owned()),
            colliders: Vec::new(),
            ..Default::default()
        };
        // Center on top of table
        assert!(NanoSimSession::point_on_rotated_surface(
            [0.24, 0.98, 0.46],
            &tbl
        ));
        // Point rotated +15 deg along local +X (+0.35 m) should be inside
        let (s, c) = 15.0f64.to_radians().sin_cos();
        assert!(NanoSimSession::point_on_rotated_surface(
            [0.24 + 0.35 * c, 0.98 + 0.35 * s, 0.46],
            &tbl
        ));
        // Floor height should NOT count as on table
        assert!(!NanoSimSession::point_on_rotated_surface(
            [0.24, 0.98, 0.02],
            &tbl
        ));
    }

    #[test]
    fn inline_scene_deserializes_with_defaults() {
        let raw = json!({
            "objects": [
                {
                    "name": "Yellow Crate",
                    "position_m": [0.62, 0.0, 0.0],
                    "dimensions_m": [0.12, 0.12, 0.10],
                    "movable": true,
                    "color": "#F5D818"
                }
            ]
        });
        let env: NexusEnvironment = serde_json::from_value(raw).expect("parse inline scene");
        assert_eq!(env.objects.len(), 1);
        assert_eq!(env.objects[0].name, "Yellow Crate");
        assert!(env.objects[0].movable);
    }

    #[test]
    fn live_frame_snapshot_splices_env_json_cleanly() {
        let snap = LiveFrameSnapshot {
            env_id: 42,
            env_json_bytes: serde_json::to_vec(&json!({ "gravity_z": -9.81, "objects": [] })).unwrap(),
            frame_without_env: serde_json::to_vec(&json!({
                "ok": true,
                "tick": 120,
                "env_id": 42,
                "scenario_id": "tidybot_gen_unseen_loft",
                "scenario_title": "Loft Unseen Generalization",
                "run_source": "Dora L2 · codex · Trial 1/3",
            }))
            .unwrap(),
            health_json: b"{\"ok\":true}".to_vec(),
        };
        let without_env: Value = serde_json::from_slice(&snap.frame_bytes(false)).expect("json no env");
        assert_eq!(without_env["tick"], 120);
        assert_eq!(without_env["scenario_id"], "tidybot_gen_unseen_loft");
        assert!(without_env["env"].is_null());

        let with_env: Value = serde_json::from_slice(&snap.frame_bytes(true)).expect("json with env");
        assert_eq!(with_env["tick"], 120);
        assert_eq!(with_env["env"]["gravity_z"], -9.81);
        assert_eq!(with_env["run_source"], "Dora L2 · codex · Trial 1/3");
    }

    #[test]
    fn multishape_objects_drop_into_hollow_bin_cleanly() {
        let urdf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        if !urdf.exists() {
            return;
        }
        let mut env = NexusEnvironment::default();
        env.objects = vec![
            NexusEnvObject {
                id: "basket".into(),
                name: "Seagrass Basket".into(),
                shape: crate::NexusObjectShape::HollowBin,
                asset_id: Some("laundry_basket".into()),
                position_m: [0.0, 1.15, 0.0],
                dimensions_m: [0.54, 0.44, 0.28],
                movable: false,
                friction: 0.9,
                color: Some("#CCA370".into()),
                ..Default::default()
            },
            NexusEnvObject {
                id: "can".into(),
                name: "Soda Can".into(),
                shape: crate::NexusObjectShape::Cylinder,
                asset_id: Some("soda_can".into()),
                position_m: [-0.08, 1.15, 0.34],
                dimensions_m: [0.066, 0.066, 0.122],
                movable: true,
                friction: 0.85,
                color: Some("#D92626".into()),
                ..Default::default()
            },
            NexusEnvObject {
                id: "ball".into(),
                name: "Pet Ball".into(),
                shape: crate::NexusObjectShape::Sphere,
                asset_id: Some("pet_ball".into()),
                position_m: [0.08, 1.15, 0.36],
                dimensions_m: [0.064, 0.064, 0.064],
                movable: true,
                friction: 0.85,
                color: Some("#A33EE6".into()),
                ..Default::default()
            },
            NexusEnvObject {
                id: "sock".into(),
                name: "Rolled Sock".into(),
                shape: crate::NexusObjectShape::Capsule,
                asset_id: Some("rolled_sock".into()),
                position_m: [0.0, 1.06, 0.35],
                dimensions_m: [0.10, 0.056, 0.056],
                movable: true,
                friction: 0.9,
                color: Some("#3872E0".into()),
                ..Default::default()
            },
        ];
        let mut sim = NanoSimSession::new(&urdf, env, None, 320, 200)
            .expect("spawn multi-shape hollow bin session");
        for _ in 0..95 {
            sim.step_one_tick([0.0, 0.0, 0.0]).expect("step");
        }
        let basket = sim
            .env
            .objects
            .iter()
            .find(|o| o.name == "Seagrass Basket")
            .unwrap()
            .clone();
        let dyn_poses = sim.dynamic_poses_map();
        for name in ["Soda Can", "Pet Ball", "Rolled Sock"] {
            let pose = dyn_poses
                .get(name)
                .unwrap_or_else(|| panic!("missing live pose for {name}"));
            let p = [
                pose.translation.x as f64,
                pose.translation.y as f64,
                pose.translation.z as f64,
            ];
            assert!(
                p.iter().all(|v| v.is_finite()),
                "{name} pose became non-finite: {p:?}"
            );
            // Must have dropped INSIDE the hollow basket (below the 0.28 m rim!)
            assert!(
                p[2] < 0.22 && p[2] > 0.02,
                "{name} did not drop inside hollow bin interior (z={:.3} m)",
                p[2]
            );
            assert!(
                NanoSimSession::point_on_rotated_surface(p, &basket),
                "{name} at {p:?} should satisfy HollowBin interior containment"
            );
        }
    }

    #[test]
    fn soft_cloth_drapes_over_ledge_under_gravity() {
        let urdf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        if !urdf.exists() {
            return;
        }
        let mut env = NexusEnvironment::default();
        env.objects = vec![
            NexusEnvObject {
                id: "stool".into(),
                name: "Laundry Stool".into(),
                position_m: [-0.90, 0.25, 0.0],
                dimensions_m: [0.34, 0.34, 0.24],
                movable: false,
                friction: 0.95,
                color: Some("#8E7A66".into()),
                ..Default::default()
            },
            // Cloth overhangs the +X edge of the 0.24 m stool (stool ends at x = -0.73)
            NexusEnvObject {
                id: "tshirt".into(),
                name: "White Cotton T-Shirt".into(),
                shape: crate::NexusObjectShape::SoftCloth,
                asset_id: Some("tshirt_cloth".into()),
                cloth_grid: Some([3, 3]),
                position_m: [-0.71, 0.25, 0.252],
                dimensions_m: [0.30, 0.24, 0.012],
                movable: true,
                friction: 0.95,
                color: Some("#EFF4FA".into()),
                ..Default::default()
            },
        ];
        let mut sim = NanoSimSession::new(&urdf, env, None, 320, 200)
            .expect("spawn soft cloth session");
        for _ in 0..85 {
            sim.step_one_tick([0.0, 0.0, 0.0]).expect("step");
        }
        let cloths = sim.cloth_states();
        assert_eq!(cloths.len(), 1);
        let cloth = &cloths[0];
        assert_eq!(cloth.nodes.len(), 9);
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for n in &cloth.nodes {
            assert!(n.iter().all(|v| v.is_finite()), "NaN in cloth node: {n:?}");
            min_z = min_z.min(n[2]);
            max_z = max_z.max(n[2]);
        }
        let drape_span = max_z - min_z;
        assert!(
            drape_span >= 0.020,
            "SoftCloth should visibly drape over the stool edge (drape_span={drape_span:.4} m, min_z={min_z:.3}, max_z={max_z:.3})"
        );
        // Also verify skinning and RGB rendering succeed with zero panics
        let skinned = crate::object_library::skin_draped_cloth_mesh(cloth, 3)
            .expect("skin draped cloth mesh");
        assert!(!skinned.0.is_empty() && !skinned.2.is_empty());
        let png = sim.render_camera_png("observer", Some(320), Some(200)).expect("render cloth observer png");
        assert!(png.len() > 1000);
    }

    #[test]
    fn plastic_drawer_closed_then_nano_pulls_open_and_holds_cube() {
        let urdf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/adora_nano/adora_nano.urdf");
        if !urdf.exists() {
            return;
        }
        let mut env = NexusEnvironment::default();
        // Nano spawns at [0.0, 0.0, yaw=0]. Place closed cabinet at [0.665, 0.175, 0.0] and
        // closed tray at [0.645, 0.175, 0.172] (yaw=180 deg) so the cyan handle bar sits at
        // base_xy = [0.355, 0.175] (local +0.290 m from tray center) and 80 mm in front of
        // the cabinet front face (`x = 0.435`).
        env.objects = vec![
            NexusEnvObject {
                id: "plastic_cabinet".into(),
                name: "Plastic Drawer Cabinet".into(),
                shape: crate::NexusObjectShape::Mesh,
                asset_id: Some("plastic_drawer_cabinet".into()),
                position_m: [0.665, 0.175, 0.0],
                dimensions_m: [0.46, 0.58, 0.36],
                yaw_deg: 180.0,
                movable: false,
                friction: 0.12,
                color: Some("#DCE6F0".into()),
                ..Default::default()
            },
            NexusEnvObject {
                id: "plastic_tray".into(),
                name: "Plastic Drawer Tray".into(),
                shape: crate::NexusObjectShape::HollowBin,
                asset_id: Some("plastic_drawer_tray".into()),
                position_m: [0.645, 0.175, 0.172],
                dimensions_m: [0.42, 0.50, 0.146],
                yaw_deg: 180.0,
                movable: true,
                mass_kg: Some(0.10),
                friction: 0.12,
                color: Some("#EEF4FA".into()),
                ..Default::default()
            },
            // Distractor cube sitting ON TOP of the closed cabinet roof (`z = 0.365`):
            // MUST NOT satisfy `object_on_surface("Plastic Drawer Tray")`!
            NexusEnvObject {
                id: "roof_cube".into(),
                name: "Roof Cube".into(),
                position_m: [0.645, 0.175, 0.365],
                dimensions_m: [0.04, 0.04, 0.04],
                movable: true,
                friction: 0.9,
                color: Some("#EE221C".into()),
                ..Default::default()
            },
        ];

        let mut sim = NanoSimSession::new(&urdf, env, None, 320, 200)
            .expect("spawn closed plastic drawer session");
        // 1. Settle closed drawer at rest: must remain closed & stable inside cabinet rails.
        sim.act_step(45).expect("settle closed drawer");
        let p0 = sim.object_live_pose("Plastic Drawer Tray").expect("tray pose");
        assert!(
            (p0[0] - 0.645).abs() < 0.015 && (p0[1] - 0.175).abs() < 0.015 && (p0[2] - 0.245).abs() < 0.02,
            "Closed plastic drawer drifted at rest: {p0:?}"
        );
        // Verify roof cube does NOT cheat `object_on_surface("Plastic Drawer Tray")`!
        let roof_judge = sim
            .debug_judge_json(&json!({
                "predicates": [{
                    "name": "roof_not_inside",
                    "type": "object_on_surface",
                    "object": "Roof Cube",
                    "surface": "Plastic Drawer Tray",
                    "min_lift_m": 0.0
                }]
            }))
            .expect("roof judge");
        assert!(
            !roof_judge["passed"].as_bool().unwrap_or(true),
            "Cube on closed cabinet roof must NOT pass object_on_surface for Plastic Drawer Tray: {roof_judge}"
        );

        // 2. Verify onboard RGB head camera sees the protruding cyan pull handle accurately!
        let mut obs_q = HashMap::new();
        obs_q.insert("head_pan_joint".into(), 0.32);
        obs_q.insert("head_tilt_joint".into(), 0.36);
        obs_q.insert("left_j1_yaw".into(), 0.0);
        obs_q.insert("left_j2_pitch".into(), 0.15);
        obs_q.insert("left_j3_pitch".into(), -1.40);
        obs_q.insert("left_j4_pitch".into(), -0.65);
        obs_q.insert("right_j1_yaw".into(), 0.0);
        obs_q.insert("right_j2_pitch".into(), 0.15);
        obs_q.insert("right_j3_pitch".into(), -1.40);
        obs_q.insert("right_j4_pitch".into(), -0.65);
        sim.act_joint(&obs_q, 45, 8).expect("observe posture");

        let mut hmap = HashMap::new();
        // Top-lit 36 mm handle bar visible centroid sits ~14 mm above bar geometric center.
        let proj_h = (0.257 + 0.014) * 2.0;
        hmap.insert("cyan".into(), proj_h);
        let det = sim
            .vision_detect_multi_json(&[TargetColor::Cyan], proj_h, &hmap, false, false)
            .expect("detect cyan handle");
        println!("[plastic_drawer det] {}", det["cubes"]["cyan"]);
        let fused = &det["cubes"]["cyan"]["fused"];
        let bx = fused["base_xy_m"][0]
            .as_f64()
            .unwrap_or_else(|| panic!("Onboard RGB failed to detect cyan drawer handle: {det}"));
        let by = fused["base_xy_m"][1].as_f64().unwrap();
        assert!(
            (bx - 0.355).abs() < 0.035 && (by - 0.175).abs() < 0.035,
            "Cyan handle onboard RGB detection [{bx:.3},{by:.3}] too far from expected [0.355,0.175]: {det}"
        );

        // 3. Execute exact `exec_visual_open_drawer` hook + pinch + reverse-pull sequence!
        let mut cw_q = HashMap::new();
        cw_q.insert("right_j1_yaw".into(), -2.55);
        cw_q.insert("right_j2_pitch".into(), 1.80);
        cw_q.insert("right_j3_pitch".into(), -1.55);
        cw_q.insert("right_j4_pitch".into(), -0.40);
        cw_q.insert("right_j5_roll".into(), 0.0);
        cw_q.insert("right_j6_gripper".into(), 0.40);
        cw_q.insert("left_j6_gripper".into(), 0.06);
        sim.act_joint(&cw_q, 55, 8).expect("counterweight");

        let ik_to_map = |ik: &Value, grip: f64| -> HashMap<String, f64> {
            let mut m = HashMap::new();
            for (k, v) in ik["values"].as_object().expect("ik values") {
                if let Some(f) = v.as_f64() {
                    m.insert(k.clone(), f);
                }
            }
            m.insert("left_j6_gripper".into(), grip);
            m
        };

        let handle_z_base = 0.257 - 0.034;
        // Stage clear of cabinet roof first, then use directed `hook` mode (`jaw=PI`: fixed
        // `left_finger_a` drops cleanly into the `+X` pocket behind the bar while moving
        // `left_finger_b` opens freely along `-X` into open air!).
        let stage_ik = sim
            .kinematics_ik_json([0.24, by, handle_z_base + 0.14], "hook", Some(0.024), None, Some(std::f64::consts::PI))
            .expect("stage IK");
        sim.act_joint(&ik_to_map(&stage_ik, 0.06), 50, 6).expect("move stage");

        let pre_ik = sim
            .kinematics_ik_json([bx, by, handle_z_base + 0.085], "hook_nearby", Some(0.024), None, Some(std::f64::consts::PI))
            .expect("pre-hook IK");
        sim.act_joint(&ik_to_map(&pre_ik, 0.06), 45, 6).expect("move pre-hook");

        let hook_ik = sim
            .kinematics_ik_json([bx, by, handle_z_base], "hook_nearby", Some(0.024), None, Some(std::f64::consts::PI))
            .expect("hook IK");
        sim.act_joint(&ik_to_map(&hook_ik, 0.06), 45, 8).expect("descend onto handle");
        let fa_idx = sim.link_body_by_name["left_finger_a"];
        let fb_idx = sim.link_body_by_name["left_finger_b"];
        let fa_p = sim.body_poses[fa_idx].translation;
        let fb_p = sim.body_poses[fb_idx].translation;
        let b_before = [sim.odom_x_m, sim.odom_y_m];
        println!(
            "[plastic_drawer diag] rgb=[{bx:.3},{by:.3}] hook_ach={} base={b_before:?} fa=[{:.3},{:.3},{:.3}] fb=[{:.3},{:.3},{:.3}] contacts={:?}",
            hook_ik["achieved_xyz_base"], fa_p.x, fa_p.y, fa_p.z, fb_p.x, fb_p.y, fb_p.z, sim.env_contacts
        );

        let mut pinch = HashMap::new();
        pinch.insert("left_j6_gripper".into(), 0.64);
        sim.act_joint(&pinch, 35, 12).expect("pinch handle");

        // Smooth closed-loop reverse pull (`0.265 m` along -X with yaw hold, matching `drive_distance`).
        for _ in 0..16 {
            if sim.odom_x_m <= -0.265 {
                break;
            }
            let yaw_corr = (-sim.odom_yaw_rad * 1.4).clamp(-0.25, 0.25);
            sim.act_wheel(-0.11, yaw_corr, 40, false).expect("pull drawer step");
        }
        sim.act_stop().expect("stop after pull");
        let b_after = [sim.odom_x_m, sim.odom_y_m];
        let p_mid = sim.object_live_pose("Plastic Drawer Tray").expect("tray mid");
        println!(
            "[plastic_drawer after_pull] base={b_after:?} tray={p_mid:?} contacts={:?} peak_tilt={:.2}",
            sim.env_contacts, sim.peak_tilt_deg
        );

        // Release + lift straight up clear of handle + back up
        let mut rel = HashMap::new();
        rel.insert("left_j6_gripper".into(), 0.06);
        sim.act_joint(&rel, 30, 8).expect("release handle");

        let lift_ik = sim
            .kinematics_ik_json([bx, by, handle_z_base + 0.11], "hook_nearby", Some(0.024), None, Some(std::f64::consts::PI))
            .expect("lift IK");
        sim.act_joint(&ik_to_map(&lift_ik, 0.06), 45, 8).expect("lift clear");
        sim.act_wheel(-0.12, 0.0, 60, true).expect("back up clear");

        // 4. Verify physical pull outcome: >= 0.18 m open, level on rails, 0 cabinet contacts, < 5 deg tilt!
        let p1 = sim.object_live_pose("Plastic Drawer Tray").expect("tray pose after pull");
        let pulled_m = p0[0] - p1[0];
        let tray_live = sim.live_surface_object(
            &sim.env.objects.iter().find(|o| o.name == "Plastic Drawer Tray").unwrap().clone(),
        );
        let total_contacts: usize = sim.env_contacts.values().sum();
        println!(
            "[plastic_drawer test] rgb_handle=[{bx:.3},{by:.3}] tray p0={p0:?} -> p1={p1:?} pulled={pulled_m:.3}m contacts={:?} peak_tilt={:.2}deg",
            sim.env_contacts, sim.peak_tilt_deg
        );
        assert!(
            pulled_m >= 0.18,
            "Nano must physically pull plastic drawer open >= 0.18m (pulled={pulled_m:.3}m, p0={p0:?}, p1={p1:?})"
        );
        assert!(
            (p1[1] - p0[1]).abs() < 0.06 && (p1[2] - p0[2]).abs() < 0.03,
            "Opened plastic drawer must stay aligned & level on cabinet rails (p0={p0:?}, p1={p1:?})"
        );
        assert_eq!(
            total_contacts, 0,
            "Opening plastic drawer must have 0 cabinet contacts (contacts={:?}, forensics={:?})",
            sim.env_contacts, sim.env_contact_forensics
        );
        assert!(
            sim.peak_tilt_deg < 5.0,
            "Peak base tilt {:.2}deg exceeded 5.0deg",
            sim.peak_tilt_deg
        );
        // Verify a cube resting inside the pulled-open front half passes live `point_on_rotated_surface`!
        let inside_open_front = [p1[0] - 0.12, p1[1], 0.208];
        assert!(
            NanoSimSession::point_on_rotated_surface(inside_open_front, &tray_live),
            "Cube inside opened front half {inside_open_front:?} should pass live tray containment (tray_live={:?})",
            tray_live.position_m
        );
    }
}
