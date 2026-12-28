//! Automated Gate RSI Engine for Pure-Rust Dora 1.1.0 Atomic Skills.
//!
//! Implements the closed-loop RSI primitives:
//!   1. `RsiTrajectory` / `RsiTrajectoryStep`: canonical recorded trajectory schema shared across
//!      Phase 1 Agent Exploration (`ExplorationProxy`) and interactive ARP `robot-exec/2` sessions.
//!   2. `ExplorationProxy`: anti-cheat local HTTP proxy in front of `nano_sim_server` that blocks
//!      `/debug/*` and `/reset`, exposes atomic perception/navigation/manipulation endpoints, saves
//!      camera snapshots for multimodal agents (Codex / Antigravity), and records every step.
//!   3. `compile_trajectory_to_rust_skill` & `analyze_atomic_composition`: zero-no-op compiler from
//!      a recorded trajectory into a 5-node atomic Dora 1.1.0 pure-Rust `skill_node.rs` +
//!      `AtomicServiceComposition` DAG manifest (`arena_node`, `perception_node`, `nav_node`,
//!      `manip_node`, `skill_node`).
//!   4. `GateConfig`, `GateReport`, `build_perturbed_trial_reset`: multi-trial same-simulation
//!      acceptance Gate evaluator with deterministic obstacle-safe perturbations and early-stop math.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use dorobot_agent_bridge::arp_v2::{
    build_adora_nano_manifest, scan_frozen_skills_as_arp_capabilities,
    write_arp_capabilities_registry, ArpV2ControlPlane, ARP_DEFAULT_ROBOT_ID, ARP_RESOURCE_ORDER,
};

use crate::http::{http_bytes, http_json};

const BASE_Z_M: f64 = 0.036;
const GRIP_OPEN_RAD: f64 = -0.295;
const GRIP_CLOSED_RAD: f64 = 0.44;
const GRIP_CARRY_RAD: f64 = 0.42;
const GRIP_PUSH_RAD: f64 = 0.65;

pub const ATOMIC_GRAPH_NODES: [&str; 5] = [
    "arena_node",
    "perception_node",
    "nav_node",
    "manip_node",
    "skill_node",
];

// ============================================================================
// 1. Canonical Trajectory & Atomic Service Composition Types
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RsiTrajectoryStep {
    pub seq: usize,
    /// Atomic Dora service owning this step: `"perception_node"`, `"nav_node"`, or `"manip_node"`.
    pub service: String,
    /// Canonical atomic op name (e.g. `perceive`, `nav_plan`, `drive_to_xy`, `grasp_floor_object`).
    pub op: String,
    pub args: Value,
    #[serde(default)]
    pub pre_odom: Option<[f64; 3]>,
    #[serde(default)]
    pub post_odom: Option<[f64; 3]>,
    #[serde(default = "default_true")]
    pub ok: bool,
    #[serde(default)]
    pub observation_summary: Option<Value>,
    #[serde(default)]
    pub wall_ms: u64,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RsiTrajectory {
    #[serde(default = "default_traj_schema")]
    pub schema: String,
    pub scenario_id: String,
    pub outer_agent: String,
    #[serde(default)]
    pub steps: Vec<RsiTrajectoryStep>,
    #[serde(default)]
    pub explore_verdict: Option<Value>,
}

fn default_traj_schema() -> String {
    "dorobot.rsi.trajectory/1".to_owned()
}

impl RsiTrajectory {
    pub fn new(scenario_id: impl Into<String>, outer_agent: impl Into<String>) -> Self {
        Self {
            schema: default_traj_schema(),
            scenario_id: scenario_id.into(),
            outer_agent: outer_agent.into(),
            steps: Vec::new(),
            explore_verdict: None,
        }
    }

    pub fn format_compact_ir(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!(
            "Trajectory (agent={}, steps={}):",
            self.outer_agent,
            self.steps.len()
        ));
        for st in &self.steps {
            let odom = match (st.pre_odom, st.post_odom) {
                (Some(a), Some(b)) => format!(
                    " odom=[{:.2},{:.2},{:.0}deg]->[{:.2},{:.2},{:.0}deg]",
                    a[0],
                    a[1],
                    a[2].to_degrees(),
                    b[0],
                    b[1],
                    b[2].to_degrees()
                ),
                (Some(a), None) => format!(
                    " odom=[{:.2},{:.2},{:.0}deg]",
                    a[0],
                    a[1],
                    a[2].to_degrees()
                ),
                _ => String::new(),
            };
            let obs = st
                .observation_summary
                .as_ref()
                .map(|v| format!(" obs={v}"))
                .unwrap_or_default();
            let status = if st.ok { "ok" } else { "err" };
            lines.push(format!(
                "  #{:02} [{}::{}] ({status}) args={}{}{}",
                st.seq, st.service, st.op, st.args, odom, obs
            ));
        }
        lines.join("\n")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtomicServiceComposition {
    pub schema: String,
    pub dora_version: String,
    pub graph_nodes: Vec<String>,
    pub services_used: Vec<String>,
    pub operations_used: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crystallized_skills_used: Vec<String>,
    pub perception_grounded: bool,
    pub source_trajectory_steps: usize,
    pub distill_mode: String,
}

/// Maps an atomic op or ARP motion kind to its owning Dora 1.1.0 service node.
pub fn service_for_op(op: &str) -> &'static str {
    match op {
        "sense" | "perceive" | "detect" | "observe" | "snapshot" => "perception_node",
        "nav_plan"
        | "move_to"
        | "drive_to_xy"
        | "follow_waypoints"
        | "drive_distance"
        | "strafe_distance"
        | "turn_by"
        | "turn_to_yaw"
        | "drive_wheel"
        | "stop" => "nav_node",
        _ => "manip_node",
    }
}

/// Statically analyzes pure-Rust `skill_node.rs` to produce an `AtomicServiceComposition`
/// documenting which atomic Dora 1.1.0 service nodes and primitives the skill composes.
pub fn analyze_atomic_composition(
    skill_code: &str,
    source_trajectory_steps: usize,
    distill_mode: &str,
) -> AtomicServiceComposition {
    let checks: &[(&str, &str, &str)] = &[
        ("skill.sense(", "perception_node", "sense"),
        ("skill.perceive(", "perception_node", "perceive"),
        ("skill.nav_plan(", "nav_node", "nav_plan"),
        ("skill.drive_to_xy(", "nav_node", "drive_to_xy"),
        ("skill.follow_waypoints(", "nav_node", "follow_waypoints"),
        ("skill.drive_distance(", "nav_node", "drive_distance"),
        ("skill.strafe_distance(", "nav_node", "strafe_distance"),
        ("skill.turn_by(", "nav_node", "turn_by"),
        ("skill.turn_to_yaw(", "nav_node", "turn_to_yaw"),
        ("skill.stop(", "nav_node", "stop"),
        ("skill.nav_posture(", "manip_node", "nav_posture"),
        ("skill.observe_posture(", "manip_node", "observe_posture"),
        ("skill.carry_posture(", "manip_node", "carry_posture"),
        ("skill.home_posture(", "manip_node", "home_posture"),
        ("skill.head_look(", "manip_node", "head_look"),
        ("skill.move_arm_ik(", "manip_node", "move_arm_ik"),
        ("skill.arm_relative(", "manip_node", "arm_relative"),
        ("skill.set_joints(", "manip_node", "set_joints"),
        ("skill.open_gripper(", "manip_node", "open_gripper"),
        ("skill.close_gripper(", "manip_node", "close_gripper"),
        ("skill.grasp_floor_object(", "manip_node", "grasp_floor_object"),
        ("skill.cradle_carry_lift(", "manip_node", "cradle_carry_lift"),
        (
            "skill.cradle_place_on_surface(",
            "manip_node",
            "cradle_place_on_surface",
        ),
        ("skill.toss_object(", "manip_node", "toss_object"),
        ("skill.push_sweep(", "manip_node", "push_sweep"),
        ("skill.step(", "manip_node", "step"),
    ];

    let crystallized_checks: &[(&str, &str, &[&str], &[&str], bool)] = &[
        (
            "safe_nav_corridor(",
            "tidybot.nav.safe_corridor",
            &["perception_node", "nav_node"],
            &["sense", "nav_plan", "drive_distance", "turn_to_yaw", "follow_waypoints"],
            false,
        ),
        (
            "visual_servo_grasp(",
            "tidybot.manip.visual_servo_grasp",
            &["perception_node", "nav_node", "manip_node"],
            &["perceive", "head_look", "drive_distance", "strafe_distance", "grasp_floor_object"],
            true,
        ),
        (
            "visual_dock_and_place(",
            "tidybot.manip.visual_dock_and_place",
            &["perception_node", "nav_node", "manip_node"],
            &["perceive", "head_look", "drive_distance", "strafe_distance", "turn_to_yaw", "cradle_place_on_surface"],
            true,
        ),
        (
            "visual_dock_and_toss(",
            "tidybot.manip.visual_dock_and_toss",
            &["perception_node", "nav_node", "manip_node"],
            &["perceive", "head_look", "drive_distance", "strafe_distance", "turn_to_yaw", "toss_object"],
            true,
        ),
        (
            "visual_align_and_push(",
            "tidybot.manip.visual_align_and_push",
            &["perception_node", "nav_node", "manip_node"],
            &["perceive", "head_look", "drive_distance", "strafe_distance", "push_sweep"],
            true,
        ),
        (
            "tidybot_execute_plan(",
            "tidybot.policy.personalized_sort_plan",
            &["perception_node", "nav_node", "manip_node"],
            &["sense", "perceive", "nav_plan", "drive_distance", "strafe_distance", "turn_to_yaw", "grasp_floor_object", "cradle_place_on_surface", "toss_object", "push_sweep"],
            true,
        ),
    ];

    let mut services = BTreeSet::new();
    let mut ops = BTreeSet::new();
    let mut crystallized = BTreeSet::new();
    let mut perception_grounded = false;
    for &(needle, svc, op) in checks {
        if skill_code.contains(needle) {
            services.insert(svc.to_owned());
            ops.insert(op.to_owned());
            if op == "perceive" {
                perception_grounded = true;
            }
        }
    }
    for &(needle, cid, svcs, implied_ops, grounded) in crystallized_checks {
        if skill_code.contains(needle) {
            crystallized.insert(cid.to_owned());
            for &s in svcs {
                services.insert(s.to_owned());
            }
            for &o in implied_ops {
                ops.insert(o.to_owned());
            }
            if grounded {
                perception_grounded = true;
            }
        }
    }
    // `tidybot_execute_plan` internally composes the lower-level crystallized skills selected by
    // each rule's `ManipPrimitive` — record those transitive dependencies accurately.
    if skill_code.contains("tidybot_execute_plan(") {
        crystallized.insert("tidybot.nav.safe_corridor".to_owned());
        if skill_code.contains("ManipPrimitive::Place") || skill_code.contains("ManipPrimitive::Toss") {
            crystallized.insert("tidybot.manip.visual_servo_grasp".to_owned());
        }
        if skill_code.contains("ManipPrimitive::Place") {
            crystallized.insert("tidybot.manip.visual_dock_and_place".to_owned());
        }
        if skill_code.contains("ManipPrimitive::Toss") {
            crystallized.insert("tidybot.manip.visual_dock_and_toss".to_owned());
        }
        if skill_code.contains("ManipPrimitive::Push") {
            crystallized.insert("tidybot.manip.visual_align_and_push".to_owned());
        }
    }

    AtomicServiceComposition {
        schema: "dorobot.dora.atomic_composition/1".to_owned(),
        dora_version: "1.1.0".to_owned(),
        graph_nodes: ATOMIC_GRAPH_NODES.iter().map(|s| (*s).to_owned()).collect(),
        services_used: services.into_iter().collect(),
        operations_used: ops.into_iter().collect(),
        crystallized_skills_used: crystallized.into_iter().collect(),
        perception_grounded,
        source_trajectory_steps,
        distill_mode: distill_mode.to_owned(),
    }
}

// ============================================================================
// 2. Deterministic Zero-No-Op Trajectory -> Pure-Rust Dora Skill Compiler
// ============================================================================

/// Compiles a recorded `RsiTrajectory` into an executable, anti-cheat-clean Pure-Rust
/// Dora 1.1.0 `skill_node.rs` composing `perception_node`, `nav_node`, and `manip_node`
/// over `crate::sdk::NanoSkill` (zero `println!` no-ops for real robot actions).
pub fn compile_trajectory_to_rust_skill(scenario: &Value, traj: &RsiTrajectory) -> String {
    let title = scenario["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&traj.scenario_id);

    let mut static_obs_lines = Vec::new();
    if let Some(objects) = scenario["scene"]["objects"].as_array() {
        for o in objects {
            if o["movable"].as_bool().unwrap_or(false) {
                continue;
            }
            let name = o["name"].as_str().unwrap_or("obstacle").replace('"', "'");
            let px = o["position_m"][0].as_f64().unwrap_or(0.0);
            let py = o["position_m"][1].as_f64().unwrap_or(0.0);
            let dx = o["dimensions_m"][0].as_f64().unwrap_or(0.2);
            let dy = o["dimensions_m"][1].as_f64().unwrap_or(0.2);
            let yaw = o["yaw_deg"].as_f64().unwrap_or(0.0);
            static_obs_lines.push(format!(
                "    Obstacle {{ name: \"{name}\", center: [{px:.4}, {py:.4}], half: [{:.4}, {:.4}], yaw_deg: {yaw:.2} }},",
                dx * 0.5,
                dy * 0.5
            ));
        }
    }

    let uses_nav_plan = traj.steps.iter().any(|s| s.op == "nav_plan" || s.op == "move_to");
    let mut out = String::new();
    out.push_str(&format!(
        "//! RSI Distilled Pure-Rust Dora 1.1.0 Atomic Skill: {title}\n\
         //! Source trajectory: {} ({} steps, outer_agent={})\n\
         //! Composes atomic Dora 1.1.0 services: perception_node + nav_node + manip_node.\n\n",
        traj.scenario_id,
        traj.steps.len(),
        traj.outer_agent
    ));
    if uses_nav_plan && !static_obs_lines.is_empty() {
        out.push_str("use crate::sdk::{NanoSkill, Obstacle};\n\n");
        out.push_str("const OBSTACLES: &[Obstacle<'static>] = &[\n");
        for l in &static_obs_lines {
            out.push_str(l);
            out.push('\n');
        }
        out.push_str("];\n\n");
    } else {
        out.push_str("use crate::sdk::NanoSkill;\n\n");
    }

    out.push_str("pub fn run(skill: &NanoSkill) -> Result<(), String> {\n");
    out.push_str("    let _ = skill.sense()?;\n");

    for st in &traj.steps {
        if !st.ok {
            continue;
        }
        let a = &st.args;
        match st.op.as_str() {
            "sense" => {
                out.push_str("    let _ = skill.sense()?;\n");
            }
            "perceive" | "detect" | "observe" => {
                let colors: Vec<String> = a["colors"]
                    .as_array()
                    .or_else(|| a["detect_colors"].as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(|s| format!("\"{}\"", s.replace('"', ""))))
                    .collect();
                let colors_lit = if colors.is_empty() {
                    "\"red\", \"blue\"".to_owned()
                } else {
                    colors.join(", ")
                };
                let cube_h = a["cube_height_m"].as_f64().unwrap_or(0.04);
                let det_table = a["detect_table"].as_bool().unwrap_or(false);
                let scan_obs = a["scan_obstacles"].as_bool().unwrap_or(false);
                let mut h_pairs = Vec::new();
                if let Some(obj) = a["object_heights_m"].as_object() {
                    for (k, v) in obj {
                        if let Some(h) = v.as_f64() {
                            h_pairs.push(format!("(\"{}\", {:.4})", k.replace('"', ""), h));
                        }
                    }
                }
                let h_lit = h_pairs.join(", ");
                out.push_str(&format!(
                    "    let _ = skill.perceive(&[{colors_lit}], {cube_h:.4}, &[{h_lit}], {det_table}, {scan_obs})?;\n"
                ));
            }
            "nav_posture" => out.push_str("    skill.nav_posture()?;\n"),
            "observe_posture" => out.push_str("    skill.observe_posture()?;\n"),
            "carry_posture" => out.push_str("    skill.carry_posture()?;\n"),
            "home_posture" => out.push_str("    skill.home_posture()?;\n"),
            "arm_named" => {
                let pose = a["pose"]
                    .as_str()
                    .or_else(|| a["name"].as_str())
                    .unwrap_or("nav");
                match pose.trim().to_ascii_lowercase().as_str() {
                    "observe" => out.push_str("    skill.observe_posture()?;\n"),
                    "carry" => out.push_str("    skill.carry_posture()?;\n"),
                    "home" => out.push_str("    skill.home_posture()?;\n"),
                    _ => out.push_str("    skill.nav_posture()?;\n"),
                }
            }
            "head_look" => {
                let pan = a["pan_rad"].as_f64().unwrap_or(0.0);
                let tilt = a["tilt_rad"].as_f64().unwrap_or(0.55);
                out.push_str(&format!("    skill.head_look({pan:.4}, {tilt:.4})?;\n"));
            }
            "drive_distance" => {
                let d = a["distance_m"].as_f64().unwrap_or(0.0);
                let spd = a["speed_m_s"].as_f64().unwrap_or(0.12);
                out.push_str(&format!("    skill.drive_distance({d:.4}, {spd:.4})?;\n"));
            }
            "strafe_distance" => {
                let d = a["distance_m"].as_f64().unwrap_or(0.0);
                let spd = a["speed_m_s"].as_f64().unwrap_or(0.08);
                out.push_str(&format!("    skill.strafe_distance({d:.4}, {spd:.4})?;\n"));
            }
            "turn_by" => {
                let ang = a["angle_deg"].as_f64().unwrap_or(0.0);
                let rate = a["turn_rate"].as_f64().unwrap_or(0.45);
                out.push_str(&format!("    skill.turn_by({ang:.3}, {rate:.3})?;\n"));
            }
            "turn_to_yaw" => {
                let yaw = a["target_yaw_deg"]
                    .as_f64()
                    .or_else(|| a["yaw_deg"].as_f64())
                    .or_else(|| a["yaw_rad"].as_f64().map(|r| r.to_degrees()))
                    .unwrap_or(0.0);
                let rate = a["turn_rate"].as_f64().unwrap_or(0.45);
                out.push_str(&format!("    skill.turn_to_yaw({yaw:.3}, {rate:.3})?;\n"));
            }
            "move_to" | "drive_to_xy" => {
                let x = a["x_m"]
                    .as_f64()
                    .or_else(|| a["target_xy"][0].as_f64())
                    .unwrap_or(0.0);
                let y = a["y_m"]
                    .as_f64()
                    .or_else(|| a["target_xy"][1].as_f64())
                    .unwrap_or(0.0);
                let spd = a["speed_m_s"].as_f64().unwrap_or(0.15);
                let tol = a["tol_m"].as_f64().unwrap_or(0.05);
                let clearance = a["clearance_m"].as_f64().unwrap_or(0.24);
                if st.op == "move_to" && !static_obs_lines.is_empty() {
                    out.push_str(&format!(
                        "    {{\n        let s = skill.sense()?;\n        let wps = skill.nav_plan([s.odometry.x_m, s.odometry.y_m], [{x:.4}, {y:.4}], OBSTACLES, {clearance:.3}, None).unwrap_or_else(|_| vec![[{x:.4}, {y:.4}]]);\n        if !wps.is_empty() {{\n            skill.follow_waypoints(&wps, {spd:.3}, {tol:.3})?;\n        }}\n    }}\n"
                    ));
                } else {
                    out.push_str(&format!(
                        "    skill.drive_to_xy([{x:.4}, {y:.4}], {spd:.3}, {tol:.3})?;\n"
                    ));
                }
                if let Some(yaw_deg) = a["yaw_deg"]
                    .as_f64()
                    .or_else(|| a["yaw_rad"].as_f64().map(|r| r.to_degrees()))
                {
                    out.push_str(&format!("    skill.turn_to_yaw({yaw_deg:.2}, 0.55)?;\n"));
                }
            }
            "follow_waypoints" => {
                let spd = a["speed_m_s"].as_f64().unwrap_or(0.14);
                let tol = a["tol_m"].as_f64().unwrap_or(0.06);
                let pts: Vec<String> = a["waypoints"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|p| Some(format!("[{:.4}, {:.4}]", p[0].as_f64()?, p[1].as_f64()?)))
                    .collect();
                if !pts.is_empty() {
                    out.push_str(&format!(
                        "    skill.follow_waypoints(&[{}], {spd:.3}, {tol:.3})?;\n",
                        pts.join(", ")
                    ));
                }
            }
            "nav_plan" => {
                let goal_x = a["goal"][0].as_f64().unwrap_or(0.0);
                let goal_y = a["goal"][1].as_f64().unwrap_or(0.0);
                let clearance = a["clearance_m"].as_f64().unwrap_or(0.25);
                if !static_obs_lines.is_empty() {
                    out.push_str(&format!(
                        "    {{\n        let s = skill.sense()?;\n        let _ = skill.nav_plan([s.odometry.x_m, s.odometry.y_m], [{goal_x:.4}, {goal_y:.4}], OBSTACLES, {clearance:.3}, None)?;\n    }}\n"
                    ));
                }
            }
            "move_arm_ik" | "arm_pose" => {
                let arr = a["target_xyz"].as_array().or_else(|| a["xyz_m"].as_array());
                if let Some(xyz) = arr.filter(|v| v.len() >= 3) {
                    let x = xyz[0].as_f64().unwrap_or(0.31);
                    let y = xyz[1].as_f64().unwrap_or(0.17);
                    let z = xyz[2].as_f64().unwrap_or(0.10);
                    let mode = a["mode"].as_str().unwrap_or("down").replace('"', "");
                    let cw = a["cube_width_m"].as_f64().unwrap_or(0.04);
                    let steps = a["steps"].as_u64().unwrap_or(65).clamp(10, 250);
                    out.push_str(&format!(
                        "    skill.move_arm_ik([{x:.4}, {y:.4}, {z:.4}], \"{mode}\", {cw:.4}, {steps})?;\n"
                    ));
                }
            }
            "arm_relative" => {
                let arr = a["delta_xyz"]
                    .as_array()
                    .or_else(|| a["delta_xyz_m"].as_array());
                if let Some(dxyz) = arr.filter(|v| v.len() >= 3) {
                    let dx = dxyz[0].as_f64().unwrap_or(0.0);
                    let dy = dxyz[1].as_f64().unwrap_or(0.0);
                    let dz = dxyz[2].as_f64().unwrap_or(0.0);
                    let mode = a["mode"].as_str().unwrap_or("nearby").replace('"', "");
                    let steps = a["steps"].as_u64().unwrap_or(60).clamp(10, 250);
                    out.push_str(&format!(
                        "    skill.arm_relative([{dx:.4}, {dy:.4}, {dz:.4}], \"{mode}\", {steps})?;\n"
                    ));
                }
            }
            "set_joints" | "arm_joints" => {
                let map = a["values"]
                    .as_object()
                    .or_else(|| a["joints"].as_object())
                    .or_else(|| a["targets"].as_object());
                if let Some(m) = map {
                    let mut pairs = Vec::new();
                    for (k, v) in m {
                        if let Some(val) = v.as_f64() {
                            pairs.push(format!("(\"{}\", {:.5})", k.replace('"', ""), val));
                        }
                    }
                    if !pairs.is_empty() {
                        let steps = a["steps"].as_u64().unwrap_or(55).clamp(5, 250);
                        out.push_str(&format!(
                            "    skill.set_joints(&[{}], {steps})?;\n",
                            pairs.join(", ")
                        ));
                    }
                }
            }
            "open_gripper" => {
                let val = a["val"].as_f64().unwrap_or(GRIP_OPEN_RAD);
                out.push_str(&format!("    skill.open_gripper({val:.4})?;\n"));
            }
            "close_gripper" => {
                let val = a["val"].as_f64().unwrap_or(GRIP_CLOSED_RAD);
                out.push_str(&format!("    skill.close_gripper({val:.4})?;\n"));
            }
            "gripper" => {
                let arm = a["arm"].as_str().unwrap_or("left");
                let target_rad = if let Some(w_m) = a["width_m"].as_f64() {
                    if w_m <= 0.036 {
                        0.72
                    } else if w_m <= 0.045 {
                        0.55
                    } else {
                        0.42
                    }
                } else {
                    let opening = a["opening"]
                        .as_f64()
                        .or_else(|| a["position"].as_f64())
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    0.65 - opening * (0.65 - GRIP_OPEN_RAD)
                };
                if arm.eq_ignore_ascii_case("right") {
                    out.push_str(&format!(
                        "    skill.set_joints(&[(\"right_j6_gripper\", {target_rad:.4})], 45)?;\n"
                    ));
                } else if target_rad < 0.0 {
                    out.push_str(&format!("    skill.open_gripper({target_rad:.4})?;\n"));
                } else {
                    out.push_str(&format!("    skill.close_gripper({target_rad:.4})?;\n"));
                }
            }
            "grasp_floor_object" => {
                let x = a["target_xy"][0].as_f64().unwrap_or(0.31);
                let y = a["target_xy"][1].as_f64().unwrap_or(0.17);
                let w = a["object_width_m"].as_f64().unwrap_or(0.04);
                let h = a["object_height_m"].as_f64().unwrap_or(0.04);
                out.push_str(&format!(
                    "    let _ = skill.grasp_floor_object([{x:.4}, {y:.4}], {w:.4}, {h:.4})?;\n"
                ));
            }
            "cradle_carry_lift" => {
                let w = a["cube_width_m"].as_f64().unwrap_or(0.04);
                out.push_str(&format!("    skill.cradle_carry_lift({w:.4})?;\n"));
            }
            "cradle_place_on_surface" => {
                let sz = a["surface_z_m"].as_f64().unwrap_or(0.44);
                let rx = a["reach_x_m"].as_f64().unwrap_or(0.44);
                let ry = a["reach_y_m"].as_f64().unwrap_or(0.16);
                let cw = a["cube_width_m"].as_f64().unwrap_or(0.04);
                out.push_str(&format!(
                    "    skill.cradle_place_on_surface({sz:.4}, {rx:.4}, {ry:.4}, {cw:.4})?;\n"
                ));
            }
            "toss_object" => {
                let sz = a["surface_z_m"].as_f64().unwrap_or(0.24);
                let rx = a["reach_x_m"].as_f64().unwrap_or(0.46);
                let ry = a["reach_y_m"].as_f64().unwrap_or(0.16);
                let cw = a["cube_width_m"].as_f64().unwrap_or(0.04);
                out.push_str(&format!(
                    "    skill.toss_object({sz:.4}, {rx:.4}, {ry:.4}, {cw:.4})?;\n"
                ));
            }
            "push_sweep" => {
                let x = a["approach_xyz"][0].as_f64().unwrap_or(0.33);
                let y = a["approach_xyz"][1].as_f64().unwrap_or(0.03);
                let z = a["approach_xyz"][2].as_f64().unwrap_or(0.055);
                let dist = a["push_distance_m"].as_f64().unwrap_or(0.40);
                let spd = a["push_speed_m_s"].as_f64().unwrap_or(0.09);
                let ret = a["retreat_m"].as_f64().unwrap_or(0.14);
                out.push_str(&format!(
                    "    skill.push_sweep([{x:.4}, {y:.4}, {z:.4}], {dist:.4}, {spd:.4}, {ret:.4})?;\n"
                ));
            }
            "step" => {
                let steps = a["steps"].as_u64().unwrap_or(20).clamp(1, 500);
                out.push_str(&format!("    skill.step({steps})?;\n"));
            }
            "stop" => out.push_str("    skill.stop()?;\n"),
            _ => {}
        }
    }

    out.push_str("    skill.stop()?;\n");
    out.push_str("    Ok(())\n");
    out.push_str("}\n");
    out
}

// ============================================================================
// 3. Multi-Trial Same-Sim Gate Config, Safe Perturbations & Report
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateConfig {
    pub trials: usize,
    pub gate_ratio: f64,
    pub perturb_xy_m: f64,
    pub perturb_yaw_deg: f64,
    pub early_stop_on_impossible: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            trials: 5,
            gate_ratio: 0.80,
            perturb_xy_m: 0.02,
            perturb_yaw_deg: 3.0,
            early_stop_on_impossible: true,
        }
    }
}

impl GateConfig {
    pub fn normalized(&self) -> Self {
        Self {
            trials: self.trials.clamp(1, 50),
            gate_ratio: self.gate_ratio.clamp(0.01, 1.0),
            perturb_xy_m: self.perturb_xy_m.clamp(0.0, 0.25),
            perturb_yaw_deg: self.perturb_yaw_deg.clamp(0.0, 45.0),
            early_stop_on_impossible: self.early_stop_on_impossible,
        }
    }

    pub fn min_required_passes(&self) -> usize {
        let n = self.trials.max(1);
        let r = self.gate_ratio.clamp(0.01, 1.0);
        ((n as f64) * r - 1e-9).ceil().max(1.0).min(n as f64) as usize
    }

    pub fn is_gate_impossible(&self, failed_so_far: usize) -> bool {
        if !self.early_stop_on_impossible {
            return false;
        }
        let max_allowed_failures = self.trials.saturating_sub(self.min_required_passes());
        failed_so_far > max_allowed_failures
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateTrialResult {
    pub trial: usize,
    pub seed: u64,
    pub perturbation: Value,
    pub passed: bool,
    pub ticks: u64,
    pub sim_time_s: f64,
    pub wall_time_s: f64,
    pub contacts_count: usize,
    pub peak_tilt_deg: f64,
    pub dora_rc: i32,
    pub timed_out: bool,
    pub failed_checks: Vec<String>,
    pub checks: Value,
    #[serde(default)]
    pub forensics: Value,
    #[serde(default)]
    pub keyframes: Vec<String>,
    #[serde(default)]
    pub log_tail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateReport {
    pub schema: String,
    pub scenario_id: String,
    pub trials_requested: usize,
    pub trials_executed: usize,
    pub passed_count: usize,
    pub pass_rate: f64,
    pub gate_ratio: f64,
    pub min_required_passes: usize,
    pub gate_passed: bool,
    pub early_stopped: bool,
    pub perturb_xy_m: f64,
    pub perturb_yaw_deg: f64,
    pub trials: Vec<GateTrialResult>,
}

impl GateReport {
    pub fn from_trials(
        scenario_id: &str,
        cfg: &GateConfig,
        trials: Vec<GateTrialResult>,
        early_stopped: bool,
    ) -> Self {
        let cfg = cfg.normalized();
        let trials_executed = trials.len();
        let passed_count = trials.iter().filter(|t| t.passed).count();
        let min_req = cfg.min_required_passes();
        let pass_rate = if cfg.trials == 0 {
            0.0
        } else {
            passed_count as f64 / cfg.trials as f64
        };
        let gate_passed = passed_count >= min_req && pass_rate + 1e-9 >= cfg.gate_ratio;
        Self {
            schema: "dorobot.rsi.gate_report/1".to_owned(),
            scenario_id: scenario_id.to_owned(),
            trials_requested: cfg.trials,
            trials_executed,
            passed_count,
            pass_rate,
            gate_ratio: cfg.gate_ratio,
            min_required_passes: min_req,
            gate_passed,
            early_stopped,
            perturb_xy_m: cfg.perturb_xy_m,
            perturb_yaw_deg: cfg.perturb_yaw_deg,
            trials,
        }
    }

    pub fn summarize_failure_feedback(&self) -> String {
        let status_hdr = if self.gate_passed {
            "GATE PASSED"
        } else {
            "GATE FAILED"
        };
        let mut out = format!(
            "{status_hdr}: passed {}/{} trials ({:.1}%, required >= {}/{} = {:.0}%){}.\n",
            self.passed_count,
            self.trials_requested,
            self.pass_rate * 100.0,
            self.min_required_passes,
            self.trials_requested,
            self.gate_ratio * 100.0,
            if self.early_stopped {
                " [early-stopped after gate became unreachable]"
            } else {
                ""
            }
        );
        for tr in &self.trials {
            if tr.passed {
                out.push_str(&format!(
                    "  - Trial {}: PASS (ticks={}, sim={:.2}s, perturb={})\n",
                    tr.trial, tr.ticks, tr.sim_time_s, tr.perturbation
                ));
            } else {
                out.push_str(&format!(
                    "  - Trial {}: FAIL (dora_rc={}, timeout={}, contacts={}, peak_tilt={:.2}deg, perturb={})\n",
                    tr.trial,
                    tr.dora_rc,
                    tr.timed_out,
                    tr.contacts_count,
                    tr.peak_tilt_deg,
                    tr.perturbation
                ));
                for fc in &tr.failed_checks {
                    out.push_str(&format!("      * {fc}\n"));
                }
                if let Some(cf) = tr.forensics.get("contact_forensics").and_then(|v| v.as_object()) {
                    if !cf.is_empty() {
                        out.push_str("      Contact Forensics (exact link, tick, base pose, left arm j1..j6):\n");
                        for (obs, info) in cf {
                            let links = info["robot_links"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_str())
                                        .collect::<Vec<_>>()
                                        .join(",")
                                })
                                .unwrap_or_default();
                            out.push_str(&format!(
                                "        - {obs}: ticks={} (first={}..last={}) links=[{links}] base_xy_yaw={} left_q1_q6={}\n",
                                info["ticks"],
                                info["first_tick"],
                                info["last_tick"],
                                info["first_base_xy_yaw"],
                                info["first_left_arm_q"]
                            ));
                        }
                    }
                }
                if let Some(tf) = tr.forensics.get("tilt_forensics").filter(|v| v.is_object()) {
                    if tf["peak_tilt_deg"].as_f64().unwrap_or(0.0) >= 1.5 {
                        out.push_str(&format!(
                            "      Tilt Forensics: peak={:.2}deg @tick {} base_xy_yaw={} left_q1_q6={}\n",
                            tf["peak_tilt_deg"].as_f64().unwrap_or(0.0),
                            tf["peak_tilt_tick"],
                            tf["base_xy_yaw"],
                            tf["left_arm_q"]
                        ));
                    }
                }
                if let Some(objs) = tr.forensics.get("dynamic_objects").and_then(|v| v.as_object()) {
                    if !objs.is_empty() {
                        out.push_str("      Object Trajectories (init -> max_z@tick -> drop_tick -> end):\n");
                        for (name, o) in objs {
                            let drop = o.get("drop_tick").and_then(|v| v.as_u64()).map_or("-".to_owned(), |t| t.to_string());
                            out.push_str(&format!(
                                "        - {name}: max_z={:.3}m (@tick {}), drop_tick={drop}, end_xyz={}\n",
                                o["max_z_m"].as_f64().unwrap_or(0.0),
                                o["max_z_tick"],
                                o["xyz_m"]
                            ));
                        }
                    }
                }
                if !tr.keyframes.is_empty() {
                    out.push_str(&format!("      Keyframe PNGs: {}\n", tr.keyframes.join(", ")));
                }
                if !tr.log_tail.trim().is_empty() {
                    out.push_str("      Execution phase log:\n");
                    for line in tr.log_tail.lines().take(16) {
                        out.push_str(&format!("        {line}\n"));
                    }
                }
            }
        }
        out
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0]`.
    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    }
}

fn point_clear_of_static_obstacles(x: f64, y: f64, margin: f64, static_objs: &[&Value]) -> bool {
    for o in static_objs {
        let ox = o["position_m"][0].as_f64().unwrap_or(0.0);
        let oy = o["position_m"][1].as_f64().unwrap_or(0.0);
        let hx = o["dimensions_m"][0].as_f64().unwrap_or(0.1) * 0.5 + margin;
        let hy = o["dimensions_m"][1].as_f64().unwrap_or(0.1) * 0.5 + margin;
        let yaw = o["yaw_deg"].as_f64().unwrap_or(0.0).to_radians();
        let dx = x - ox;
        let dy = y - oy;
        let lx = dx * yaw.cos() + dy * yaw.sin();
        let ly = -dx * yaw.sin() + dy * yaw.cos();
        if lx.abs() < hx && ly.abs() < hy {
            return false;
        }
    }
    true
}

/// Builds a deterministic `/reset` payload for Gate trial `trial_idx` (`1..=N`).
/// Trial 1 is ALWAYS unperturbed nominal; trials `2..=N` apply obstacle-safe seeded jitter
/// to `robot_start` and `movable` objects so the Gate validates genuine closed-loop robustness.
pub fn build_perturbed_trial_reset(
    scenario: &Value,
    trial_idx: usize,
    cfg: &GateConfig,
) -> (u64, Value, Value) {
    let sid = scenario["id"].as_str().unwrap_or("scenario");
    let stitle = scenario["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(sid);
    let task_summary: String = scenario["instruction"]
        .as_str()
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(140)
        .collect();
    let seed = fnv1a_64(sid.as_bytes())
        .wrapping_add((trial_idx as u64).wrapping_mul(0x9e3779b97f4a7c15));
    let mut scene = scenario["scene"].clone();
    let mut robot_start = [
        scenario["robot_start"][0].as_f64().unwrap_or(0.0),
        scenario["robot_start"][1].as_f64().unwrap_or(0.0),
        scenario["robot_start"][2].as_f64().unwrap_or(0.0),
    ];

    if trial_idx <= 1 || (cfg.perturb_xy_m <= 1e-6 && cfg.perturb_yaw_deg <= 1e-6) {
        let payload = json!({
            "scene": scene,
            "robot_start": robot_start,
            "dynamic_objects": scenario.get("dynamic_objects").cloned().unwrap_or_else(|| json!([])),
            "scenario_id": sid,
            "scenario_title": stitle,
            "task_summary": task_summary,
            "run_source": format!("Dora Gate · Trial {trial_idx}/{}", cfg.trials),
        });
        let summary = json!({
            "nominal": true,
            "robot_delta": [0.0, 0.0, 0.0],
            "objects_perturbed": 0
        });
        return (seed, payload, summary);
    }

    let mut rng = SplitMix64(seed);
    let orig_objects = scenario["scene"]["objects"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let static_refs: Vec<&Value> = orig_objects
        .iter()
        .filter(|o| !o["movable"].as_bool().unwrap_or(false))
        .collect();

    let mut r_dx = 0.0;
    let mut r_dy = 0.0;
    // Both Nexus and MuJoCo interpret `robot_start[2]` as degrees.
    let r_dyaw_deg = rng.next_signed() * cfg.perturb_yaw_deg;
    for _ in 0..8 {
        let cdx = rng.next_signed() * cfg.perturb_xy_m;
        let cdy = rng.next_signed() * cfg.perturb_xy_m;
        if point_clear_of_static_obstacles(
            robot_start[0] + cdx,
            robot_start[1] + cdy,
            0.25,
            &static_refs,
        ) {
            r_dx = cdx;
            r_dy = cdy;
            break;
        }
    }
    robot_start[0] += r_dx;
    robot_start[1] += r_dy;
    robot_start[2] += r_dyaw_deg;

    let mut objs_perturbed = 0usize;
    let mut placed_cloth: Vec<(f64, f64, f64)> = Vec::new();
    if let Some(objs) = scene["objects"].as_array_mut() {
        for obj in objs.iter_mut() {
            if !obj["movable"].as_bool().unwrap_or(false) {
                continue;
            }
            let ox = obj["position_m"][0].as_f64().unwrap_or(0.0);
            let oy = obj["position_m"][1].as_f64().unwrap_or(0.0);
            let oz = obj["position_m"][2].as_f64().unwrap_or(0.0);
            let half = obj["dimensions_m"][0]
                .as_f64()
                .unwrap_or(0.04)
                .max(obj["dimensions_m"][1].as_f64().unwrap_or(0.04))
                * 0.5;
            if oz >= 0.15 && obj["shape"].as_str() == Some("soft_cloth") {
                // Elevated garment: derive safe surface bounds from the supporting static
                // furniture beneath (ox, oy, oz) and reject overlaps with sibling garments.
                let support_bounds = static_refs.iter().find_map(|st| {
                    let sx = st["position_m"][0].as_f64()?;
                    let sy = st["position_m"][1].as_f64()?;
                    let sz = st["position_m"][2].as_f64().unwrap_or(0.0);
                    let hx = st["dimensions_m"][0].as_f64()? * 0.5;
                    let hy = st["dimensions_m"][1].as_f64()? * 0.5;
                    let hz = st["dimensions_m"][2].as_f64().unwrap_or(0.0);
                    let top_z = sz + hz;
                    if (oz - top_z).abs() <= 0.12
                        && (ox - sx).abs() <= hx + 0.05
                        && (oy - sy).abs() <= hy + 0.05
                    {
                        let mx = (half * 0.65).min((hx - 0.02).max(0.0));
                        let my = (half * 0.65).min((hy - 0.02).max(0.0));
                        Some((sx - hx + mx, sx + hx - mx, sy - hy + my, sy + hy - my))
                    } else {
                        None
                    }
                });
                let (x_min, x_max, y_min, y_max) = support_bounds
                    .unwrap_or((ox - 0.015, ox + 0.015, oy - 0.025, oy + 0.025));
                let mut chosen = (ox, oy);
                for _ in 0..8 {
                    let dx = (rng.next_signed() * cfg.perturb_xy_m).clamp(-0.015, 0.015);
                    let dy = (rng.next_signed() * cfg.perturb_xy_m).clamp(-0.025, 0.025);
                    let nx = (ox + dx).clamp(x_min.min(ox), x_max.max(ox));
                    let ny = (oy + dy).clamp(y_min.min(oy), y_max.max(oy));
                    let overlaps_sibling = placed_cloth.iter().any(|&(px, py, ph)| {
                        (nx - px).hypot(ny - py) < half + ph + 0.015
                    });
                    if !overlaps_sibling {
                        chosen = (nx, ny);
                        break;
                    }
                }
                let dyaw = if cfg.perturb_yaw_deg > 0.0 {
                    rng.next_signed() * cfg.perturb_yaw_deg
                } else {
                    0.0
                };
                let orig_yaw = obj["yaw_deg"].as_f64().unwrap_or(0.0);
                obj["position_m"] = json!([chosen.0, chosen.1, oz]);
                obj["yaw_deg"] = json!((orig_yaw + dyaw).clamp(-22.0, 22.0));
                placed_cloth.push((chosen.0, chosen.1, half));
                objs_perturbed += 1;
                continue;
            }
            let aid_lc = obj["asset_id"].as_str().unwrap_or("").to_ascii_lowercase();
            if aid_lc == "plastic_drawer_tray" {
                // Keep a closed sliding plastic drawer tray aligned inside its cabinet rails:
                // perturb only slightly forward (`0..+14 mm`) along its local `+X` opening rail.
                let yaw_rad = obj["yaw_deg"].as_f64().unwrap_or(0.0).to_radians();
                let slide = rng.next_signed().abs() * cfg.perturb_xy_m.min(0.014);
                let nx = ox + yaw_rad.cos() * slide;
                let ny = oy + yaw_rad.sin() * slide;
                obj["position_m"] = json!([nx, ny, oz]);
                objs_perturbed += 1;
                continue;
            }
            for _ in 0..8 {
                let dx = rng.next_signed() * cfg.perturb_xy_m;
                let dy = rng.next_signed() * cfg.perturb_xy_m;
                if point_clear_of_static_obstacles(ox + dx, oy + dy, half + 0.04, &static_refs) {
                    obj["position_m"] = json!([ox + dx, oy + dy, oz]);
                    objs_perturbed += 1;
                    break;
                }
            }
        }
    }

    let payload = json!({
        "scene": scene,
        "robot_start": robot_start,
        "dynamic_objects": scenario.get("dynamic_objects").cloned().unwrap_or_else(|| json!([])),
        "scenario_id": sid,
        "scenario_title": stitle,
        "task_summary": task_summary,
        "run_source": format!("Dora Gate · Trial {trial_idx}/{}", cfg.trials),
    });
    let summary = json!({
        "nominal": false,
        "robot_delta": [
            (r_dx * 1000.0).round() / 1000.0,
            (r_dy * 1000.0).round() / 1000.0,
            (r_dyaw_deg * 10.0).round() / 10.0
        ],
        "objects_perturbed": objs_perturbed
    });
    (seed, payload, summary)
}

// ============================================================================
// 4. Phase 1 Anti-Cheat Recording Exploration Proxy
// ============================================================================

/// Unified ARP `robot-exec/2` session & safety latch state enforced by `ExplorationProxy`
/// so Phase 1 Auto-RSI exploration and AISLE Studio Chat Agents share one control protocol.
/// Local HTTP exploration proxy launched during Phase 1 / L2 RSI so outer agents (Codex /
/// Antigravity / Octos) drive Adora Nano through the unified ARP `robot-exec/2` protocol
/// (`dorobot_agent_bridge::arp_v2`) + honest capability self-description (`/arp/v2/capabilities`)
/// while every action is recorded and all `/debug/*` + `/reset` routes are blocked.
pub struct ExplorationProxy {
    port: u16,
    stop: Arc<AtomicBool>,
    trajectory: Arc<Mutex<RsiTrajectory>>,
    handle: Option<JoinHandle<()>>,
}

impl ExplorationProxy {
    pub fn start(
        arena_url: String,
        scenario_id: String,
        outer_agent: String,
        camera_dir: PathBuf,
    ) -> std::io::Result<Self> {
        Self::start_with_budget_and_skills(
            arena_url,
            scenario_id,
            outer_agent,
            camera_dir,
            600,
            Vec::new(),
        )
    }

    pub fn start_with_budget(
        arena_url: String,
        scenario_id: String,
        outer_agent: String,
        camera_dir: PathBuf,
        wall_timeout_s: u64,
    ) -> std::io::Result<Self> {
        Self::start_with_budget_and_skills(
            arena_url,
            scenario_id,
            outer_agent,
            camera_dir,
            wall_timeout_s,
            Vec::new(),
        )
    }

    pub fn start_with_budget_and_skills(
        arena_url: String,
        scenario_id: String,
        outer_agent: String,
        camera_dir: PathBuf,
        wall_timeout_s: u64,
        skills_dirs: Vec<PathBuf>,
    ) -> std::io::Result<Self> {
        let _ = fs::create_dir_all(&camera_dir);
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let trajectory = Arc::new(Mutex::new(RsiTrajectory::new(scenario_id, outer_agent)));
        let arp_state = Arc::new(Mutex::new(ArpV2ControlPlane::new(ARP_DEFAULT_ROBOT_ID)));
        let proxy_started = Instant::now();
        let stop_bg = Arc::clone(&stop);
        let traj_bg = Arc::clone(&trajectory);
        let arp_bg = Arc::clone(&arp_state);

        let handle = std::thread::Builder::new()
            .name("rsi-explore-proxy".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = handle_proxy_client(
                                stream,
                                &arena_url,
                                &camera_dir,
                                &skills_dirs,
                                &traj_bg,
                                &arp_bg,
                                proxy_started,
                                wall_timeout_s,
                            );
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(15));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            port,
            stop,
            trajectory,
            handle: Some(handle),
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn snapshot_trajectory(&self) -> RsiTrajectory {
        self.trajectory
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| RsiTrajectory::new("", ""))
    }

    pub fn stop_and_take_trajectory(mut self) -> RsiTrajectory {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.snapshot_trajectory()
    }
}

impl Drop for ExplorationProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn write_http_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_http_json(stream: &mut TcpStream, status: u16, val: &Value) {
    let bytes = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(stream, status, "application/json", &bytes);
}

fn read_odom(arena_url: &str) -> Option<[f64; 3]> {
    let s = http_json(arena_url, "GET", "/sense", None).ok()?;
    let od = &s["odometry"];
    Some([
        od["x_m"].as_f64().unwrap_or(0.0),
        od["y_m"].as_f64().unwrap_or(0.0),
        od["yaw_rad"].as_f64().unwrap_or(0.0),
    ])
}

fn wrap_angle(a: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let tau = 2.0 * pi;
    let mut r = (a + pi) % tau;
    if r < 0.0 {
        r += tau;
    }
    r - pi
}

fn proxy_turn_to_yaw(arena_url: &str, target_yaw_rad: f64, turn_rate: f64) -> Value {
    let tol = 3.0_f64.to_radians();
    let mut last = json!({ "ok": true });
    for _ in 0..45 {
        let Some((_, _, yaw)) = read_odom(arena_url).map(|o| (o[0], o[1], o[2])) else {
            return json!({ "ok": false, "error": "sense failed" });
        };
        let err = wrap_angle(target_yaw_rad - yaw);
        if err.abs() <= tol {
            break;
        }
        let mut rate = (err * 1.9).clamp(-turn_rate.abs(), turn_rate.abs());
        if rate.abs() < 0.14 {
            rate = 0.14 * err.signum();
        }
        let steps = (err.abs() / rate.abs().max(0.12) / 0.01).clamp(5.0, 22.0) as usize;
        last = match http_json(
            arena_url,
            "POST",
            "/act/wheel",
            Some(&json!({
                "speed_m_s": 0.0,
                "strafe_m_s": 0.0,
                "turn_rad_s": rate,
                "steps": steps,
                "brake": true,
            })),
        ) {
            Ok(v) => v,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        if !last["wheel_guard"]["ok"].as_bool().unwrap_or(true) {
            break;
        }
    }
    let _ = http_json(arena_url, "POST", "/act/stop", Some(&json!({})));
    last
}

fn proxy_drive_distance(arena_url: &str, distance_m: f64, speed_m_s: f64) -> Value {
    let Some(start) = read_odom(arena_url) else {
        return json!({ "ok": false, "error": "sense failed" });
    };
    let sign = if distance_m >= 0.0 { 1.0 } else { -1.0 };
    let target = distance_m.abs();
    let mut last = json!({ "ok": true });
    for _ in 0..60 {
        let Some(cur) = read_odom(arena_url) else {
            return json!({ "ok": false, "error": "sense failed" });
        };
        let dx = cur[0] - start[0];
        let dy = cur[1] - start[1];
        let proj = (dx * start[2].cos() + dy * start[2].sin()) * sign;
        let rem = target - proj;
        if rem <= 0.008 {
            break;
        }
        let spd = speed_m_s.abs().min((rem * 2.2).max(0.055)) * sign;
        let steps = (rem / spd.abs().max(0.05) / 0.01).clamp(5.0, 24.0) as usize;
        let yaw_err = wrap_angle(start[2] - cur[2]);
        last = match http_json(
            arena_url,
            "POST",
            "/act/wheel",
            Some(&json!({
                "speed_m_s": spd,
                "strafe_m_s": 0.0,
                "turn_rad_s": (yaw_err * 1.4).clamp(-0.35, 0.35),
                "steps": steps,
                "brake": rem < 0.05,
            })),
        ) {
            Ok(v) => v,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        if !last["wheel_guard"]["ok"].as_bool().unwrap_or(true) {
            break;
        }
    }
    let _ = http_json(arena_url, "POST", "/act/stop", Some(&json!({})));
    last
}

fn proxy_strafe_distance(arena_url: &str, distance_m: f64, speed_m_s: f64) -> Value {
    let Some(start) = read_odom(arena_url) else {
        return json!({ "ok": false, "error": "sense failed" });
    };
    let sign = if distance_m >= 0.0 { 1.0 } else { -1.0 };
    let target = distance_m.abs();
    let mut last = json!({ "ok": true });
    for _ in 0..50 {
        let Some(cur) = read_odom(arena_url) else {
            return json!({ "ok": false, "error": "sense failed" });
        };
        let dx = cur[0] - start[0];
        let dy = cur[1] - start[1];
        let proj = (-dx * start[2].sin() + dy * start[2].cos()) * sign;
        let rem = target - proj;
        if rem <= 0.008 {
            break;
        }
        let spd = speed_m_s.abs().min((rem * 2.0).max(0.05)) * sign;
        let steps = (rem / spd.abs().max(0.05) / 0.01).clamp(5.0, 22.0) as usize;
        let yaw_err = wrap_angle(start[2] - cur[2]);
        last = match http_json(
            arena_url,
            "POST",
            "/act/wheel",
            Some(&json!({
                "speed_m_s": 0.0,
                "strafe_m_s": spd,
                "turn_rad_s": (yaw_err * 1.5).clamp(-0.35, 0.35),
                "steps": steps,
                "brake": rem < 0.05,
            })),
        ) {
            Ok(v) => v,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        if !last["wheel_guard"]["ok"].as_bool().unwrap_or(true) {
            break;
        }
    }
    let _ = http_json(arena_url, "POST", "/act/stop", Some(&json!({})));
    last
}

fn proxy_drive_to_xy(arena_url: &str, tx: f64, ty: f64, speed: f64, tol: f64) -> Value {
    let mut last = json!({ "ok": true });
    for _ in 0..80 {
        let Some(cur) = read_odom(arena_url) else {
            return json!({ "ok": false, "error": "sense failed" });
        };
        let dx = tx - cur[0];
        let dy = ty - cur[1];
        let dist = dx.hypot(dy);
        if dist <= tol {
            break;
        }
        let heading = dy.atan2(dx);
        let err = wrap_angle(heading - cur[2]);
        if err.abs() > 0.30 {
            last = proxy_turn_to_yaw(arena_url, heading, 0.55);
            continue;
        }
        let spd = speed.abs().min((dist * 1.8).max(0.06));
        let steps = (dist / spd.max(0.06) / 0.01).clamp(6.0, 28.0) as usize;
        last = match http_json(
            arena_url,
            "POST",
            "/act/wheel",
            Some(&json!({
                "speed_m_s": spd,
                "strafe_m_s": 0.0,
                "turn_rad_s": (err * 1.6).clamp(-0.45, 0.45),
                "steps": steps,
                "brake": dist < 0.08,
            })),
        ) {
            Ok(v) => v,
            Err(e) => return json!({ "ok": false, "error": e.to_string() }),
        };
        if !last["wheel_guard"]["ok"].as_bool().unwrap_or(true) {
            break;
        }
    }
    let _ = http_json(arena_url, "POST", "/act/stop", Some(&json!({})));
    last
}

fn proxy_move_arm_ik(
    arena_url: &str,
    xyz: [f64; 3],
    mode: &str,
    cube_width_m: f64,
    steps: usize,
    gripper: Option<f64>,
) -> Value {
    let ik = match http_json(
        arena_url,
        "POST",
        "/kinematics/ik",
        Some(&json!({
            "target_xyz": xyz,
            "mode": mode,
            "cube_width_m": cube_width_m,
        })),
    ) {
        Ok(v) => v,
        Err(e) => return json!({ "ok": false, "error": e.to_string() }),
    };
    let mut vals = ik["values"].as_object().cloned().unwrap_or_default();
    if vals.is_empty() {
        return json!({ "ok": false, "error": format!("IK returned empty values: {ik}") });
    }
    if let Some(g) = gripper {
        vals.insert("left_j6_gripper".to_owned(), json!(g));
    }
    match http_json(
        arena_url,
        "POST",
        "/act/joint",
        Some(&json!({ "values": vals, "steps": steps, "settle_steps": 12 })),
    ) {
        Ok(mut res) => {
            if let Some(m) = res.as_object_mut() {
                m.insert("ik_error_m".to_owned(), ik["error_m"].clone());
                m.insert(
                    "self_collision_margin_m".to_owned(),
                    ik["self_collision_margin_m"].clone(),
                );
            }
            res
        }
        Err(e) => json!({ "ok": false, "error": e.to_string() }),
    }
}

fn execute_atomic_proxy_op(arena_url: &str, op: &str, args: &Value) -> Value {
    match op {
        "nav_posture" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": {
                    "head_pan_joint": 0.0, "head_tilt_joint": 0.55,
                    "left_j1_yaw": 0.0, "left_j2_pitch": 0.15, "left_j3_pitch": -1.40, "left_j4_pitch": -0.65, "left_j5_roll": 0.0, "left_j6_gripper": -0.25,
                    "right_j1_yaw": 0.0, "right_j2_pitch": 0.15, "right_j3_pitch": -1.40, "right_j4_pitch": -0.65, "right_j5_roll": 0.0, "right_j6_gripper": 0.40
                },
                "steps": args["steps"].as_u64().unwrap_or(55),
                "settle_steps": 12
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "observe_posture" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": {
                    "head_pan_joint": 0.0, "head_tilt_joint": 0.62,
                    "left_j1_yaw": 0.20, "left_j2_pitch": 0.0, "left_j3_pitch": 0.35, "left_j4_pitch": -1.00, "left_j5_roll": 0.0, "left_j6_gripper": -0.25,
                    "right_j1_yaw": -0.20, "right_j2_pitch": 0.0, "right_j3_pitch": 0.35, "right_j4_pitch": -1.00, "right_j5_roll": 0.0, "right_j6_gripper": -0.25
                },
                "steps": args["steps"].as_u64().unwrap_or(55),
                "settle_steps": 12
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "carry_posture" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": {
                    "head_pan_joint": 0.0, "head_tilt_joint": 0.45,
                    "left_j1_yaw": 0.0, "left_j2_pitch": 0.05, "left_j3_pitch": -0.95, "left_j4_pitch": -0.67, "left_j5_roll": 1.35,
                    "right_j1_yaw": 0.0, "right_j2_pitch": 0.15, "right_j3_pitch": -1.40, "right_j4_pitch": -0.65, "right_j5_roll": 0.0, "right_j6_gripper": 0.40
                },
                "steps": args["steps"].as_u64().unwrap_or(55),
                "settle_steps": 12
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "home_posture" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": {
                    "head_pan_joint": 0.0, "head_tilt_joint": 0.0,
                    "left_j1_yaw": 0.0, "left_j2_pitch": 0.0, "left_j3_pitch": 0.0, "left_j4_pitch": 0.0, "left_j5_roll": 0.0,
                    "right_j1_yaw": 0.0, "right_j2_pitch": 0.0, "right_j3_pitch": 0.0, "right_j4_pitch": 0.0, "right_j5_roll": 0.0
                },
                "steps": args["steps"].as_u64().unwrap_or(55),
                "settle_steps": 12
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "head_look" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": {
                    "head_pan_joint": args["pan_rad"].as_f64().unwrap_or(0.0),
                    "head_tilt_joint": args["tilt_rad"].as_f64().unwrap_or(0.55)
                },
                "steps": args["steps"].as_u64().unwrap_or(28),
                "settle_steps": 6
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "drive_distance" => proxy_drive_distance(
            arena_url,
            args["distance_m"].as_f64().unwrap_or(0.0),
            args["speed_m_s"].as_f64().unwrap_or(0.12),
        ),
        "strafe_distance" => proxy_strafe_distance(
            arena_url,
            args["distance_m"].as_f64().unwrap_or(0.0),
            args["speed_m_s"].as_f64().unwrap_or(0.08),
        ),
        "turn_to_yaw" => proxy_turn_to_yaw(
            arena_url,
            args["target_yaw_deg"]
                .as_f64()
                .or_else(|| args["yaw_deg"].as_f64())
                .unwrap_or(0.0)
                .to_radians(),
            args["turn_rate"].as_f64().unwrap_or(0.45),
        ),
        "turn_by" => {
            let cur_yaw = read_odom(arena_url).map(|o| o[2]).unwrap_or(0.0);
            let delta = args["angle_deg"].as_f64().unwrap_or(0.0).to_radians();
            proxy_turn_to_yaw(
                arena_url,
                wrap_angle(cur_yaw + delta),
                args["turn_rate"].as_f64().unwrap_or(0.45),
            )
        }
        "drive_to_xy" | "move_to" => {
            let tx = args["target_xy"][0]
                .as_f64()
                .or_else(|| args["x_m"].as_f64())
                .unwrap_or(0.0);
            let ty = args["target_xy"][1]
                .as_f64()
                .or_else(|| args["y_m"].as_f64())
                .unwrap_or(0.0);
            let spd = args["speed_m_s"].as_f64().unwrap_or(0.14);
            let tol = args["tol_m"].as_f64().unwrap_or(0.06);
            proxy_drive_to_xy(arena_url, tx, ty, spd, tol)
        }
        "follow_waypoints" => {
            let spd = args["speed_m_s"].as_f64().unwrap_or(0.14);
            let tol = args["tol_m"].as_f64().unwrap_or(0.06);
            let mut last = json!({ "ok": true });
            if let Some(wps) = args["waypoints"].as_array() {
                for wp in wps {
                    let tx = wp[0].as_f64().unwrap_or(0.0);
                    let ty = wp[1].as_f64().unwrap_or(0.0);
                    last = proxy_drive_to_xy(arena_url, tx, ty, spd, tol);
                    if !last["ok"].as_bool().unwrap_or(false) {
                        return last;
                    }
                }
            }
            last
        }
        "move_arm_ik" | "arm_pose" => {
            let xyz = args["target_xyz"]
                .as_array()
                .or_else(|| args["xyz_m"].as_array())
                .filter(|a| a.len() >= 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.31),
                        a[1].as_f64().unwrap_or(0.17),
                        a[2].as_f64().unwrap_or(0.10),
                    ]
                })
                .unwrap_or([0.31, 0.17, 0.10]);
            proxy_move_arm_ik(
                arena_url,
                xyz,
                args["mode"].as_str().unwrap_or("down"),
                args["cube_width_m"].as_f64().unwrap_or(0.04),
                args["steps"].as_u64().unwrap_or(65) as usize,
                args["gripper"].as_f64(),
            )
        }
        "arm_relative" => {
            let fk = http_json(arena_url, "POST", "/kinematics/fk", Some(&json!({})))
                .unwrap_or_else(|_| json!({}));
            let cur = fk["left_grip_xyz_base"]
                .as_array()
                .filter(|a| a.len() >= 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.30),
                        a[1].as_f64().unwrap_or(0.16),
                        a[2].as_f64().unwrap_or(0.30),
                    ]
                })
                .unwrap_or([0.30, 0.16, 0.30]);
            let d = args["delta_xyz"]
                .as_array()
                .or_else(|| args["delta_xyz_m"].as_array());
            let target = if let Some(da) = d.filter(|a| a.len() >= 3) {
                [
                    cur[0] + da[0].as_f64().unwrap_or(0.0),
                    cur[1] + da[1].as_f64().unwrap_or(0.0),
                    cur[2] + da[2].as_f64().unwrap_or(0.0),
                ]
            } else {
                cur
            };
            proxy_move_arm_ik(
                arena_url,
                target,
                args["mode"].as_str().unwrap_or("nearby"),
                args["cube_width_m"].as_f64().unwrap_or(0.04),
                args["steps"].as_u64().unwrap_or(60) as usize,
                args["gripper"].as_f64(),
            )
        }
        "set_joints" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": args["values"],
                "steps": args["steps"].as_u64().unwrap_or(55),
                "settle_steps": 10
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "open_gripper" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": { "left_j6_gripper": args["val"].as_f64().unwrap_or(GRIP_OPEN_RAD) },
                "steps": 35,
                "settle_steps": 8
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "close_gripper" => http_json(
            arena_url,
            "POST",
            "/act/joint",
            Some(&json!({
                "values": { "left_j6_gripper": args["val"].as_f64().unwrap_or(GRIP_CLOSED_RAD) },
                "steps": 40,
                "settle_steps": 16
            })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "grasp_floor_object" => {
            // Exact physics parity with `nano_dora_node::grasp_floor_object`:
            // counterweight right arm -> elbow-up pre-hover -> seeded smooth descent -> snap grip -> outward-arc cradle carry lift.
            let tx = args["target_xy"][0].as_f64().unwrap_or(0.31);
            let ty = args["target_xy"][1].as_f64().unwrap_or(0.17);
            let w = args["object_width_m"].as_f64().unwrap_or(0.04);
            let h = args["object_height_m"].as_f64().unwrap_or(0.04);
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({
                    "values": {
                        "right_j1_yaw": 0.0,
                        "right_j2_pitch": 0.15,
                        "right_j3_pitch": -1.40,
                        "right_j4_pitch": -0.65,
                        "right_j5_roll": 0.0,
                        "right_j6_gripper": 0.40,
                        "left_j6_gripper": GRIP_OPEN_RAD,
                    },
                    "steps": 45,
                    "settle_steps": 8
                })),
            );
            let descent_w = (w + 0.008).min(0.065);
            let z_grasp = -BASE_Z_M + h * 0.5;
            let grasp_ik = match http_json(
                arena_url,
                "POST",
                "/kinematics/ik",
                Some(&json!({ "target_xyz": [tx, ty, z_grasp], "mode": "down", "cube_width_m": descent_w })),
            ) {
                Ok(v) => v,
                Err(e) => return json!({ "ok": false, "stage": "grasp_ik", "error": e.to_string() }),
            };
            let Some(grasp_vals) = grasp_ik["values"].as_object().cloned() else {
                return json!({ "ok": false, "stage": "grasp_ik", "detail": grasp_ik });
            };
            let _ = proxy_move_arm_ik(arena_url, [tx, ty, 0.10], "down", descent_w, 55, Some(GRIP_OPEN_RAD));
            let sense = http_json(arena_url, "GET", "/sense", None).unwrap_or_else(|_| json!({}));
            let names: Vec<String> = sense["joint_names"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
                .unwrap_or_default();
            let base_enc: Vec<f64> = sense["encoders"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
                .unwrap_or_default();
            let make_seed = |vals: &serde_json::Map<String, Value>| -> Vec<f64> {
                let mut s = base_enc.clone();
                for (idx, jn) in names.iter().enumerate() {
                    if let Some(v) = vals.get(jn).and_then(|x| x.as_f64()) {
                        if idx < s.len() {
                            s[idx] = v;
                        }
                    }
                }
                s
            };
            let mut descent_wps: Vec<serde_json::Map<String, Value>> = vec![grasp_vals.clone()];
            if !names.is_empty() && base_enc.len() == names.len() {
                let mut prev = grasp_vals;
                for dz in [0.022, 0.044, 0.066, 0.090] {
                    if let Ok(wp_ik) = http_json(
                        arena_url,
                        "POST",
                        "/kinematics/ik",
                        Some(&json!({
                            "target_xyz": [tx, ty, z_grasp + dz],
                            "mode": "nearby",
                            "cube_width_m": descent_w,
                            "encoders": make_seed(&prev),
                        })),
                    ) {
                        if let Some(vals) = wp_ik["values"].as_object().cloned() {
                            prev = vals.clone();
                            descent_wps.push(vals);
                        }
                    }
                }
            }
            descent_wps.reverse();
            let n = descent_wps.len();
            for (i, mut wp) in descent_wps.into_iter().enumerate() {
                wp.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN_RAD));
                let steps = if i == 0 { 55 } else { 16 };
                let settle = if i == 0 { 6 } else if i + 1 == n { 12 } else { 2 };
                let ack = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({ "values": Value::Object(wp), "steps": steps, "settle_steps": settle })),
                )
                .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }));
                if !ack["ok"].as_bool().unwrap_or(false) {
                    return json!({ "ok": false, "stage": "descend", "detail": ack });
                }
            }
            let pinch = if w <= 0.036 { 0.72 } else { GRIP_CLOSED_RAD };
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({ "values": { "left_j6_gripper": pinch }, "steps": 5, "settle_steps": 80 })),
            );
            let mut lift_res =
                execute_atomic_proxy_op(arena_url, "cradle_carry_lift", &json!({ "cube_width_m": w }));
            if let Some(m) = lift_res.as_object_mut() {
                m.insert("grasp_ik_error_m".to_owned(), grasp_ik["error_m"].clone());
            }
            lift_res
        }
        "cradle_carry_lift" => {
            // Exact physics parity with `nano_dora_node::cradle_carry_lift`.
            let cw = args["cube_width_m"].as_f64().unwrap_or(0.04);
            let fk = http_json(arena_url, "POST", "/kinematics/fk", Some(&json!({})))
                .unwrap_or_else(|_| json!({}));
            let gp = &fk["left_grip_xyz_base"];
            let gx = gp[0].as_f64().unwrap_or(0.31);
            let gy = gp[1].as_f64().unwrap_or(0.17);
            let gz = gp[2].as_f64().unwrap_or(0.0);
            let _ = proxy_move_arm_ik(
                arena_url,
                [gx, gy, (gz + 0.045).max(0.035)],
                "nearby",
                cw,
                40,
                Some(GRIP_CLOSED_RAD),
            );
            let sense = http_json(arena_url, "GET", "/sense", None).unwrap_or_else(|_| json!({}));
            let enc = &sense["encoders_by_name"];
            let j2 = enc["left_j2_pitch"].as_f64().unwrap_or(-0.5);
            let j3 = enc["left_j3_pitch"].as_f64().unwrap_or(0.9);
            if j2 < -0.5 {
                let _ = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({
                        "values": {
                            "left_j1_yaw": -0.11,
                            "left_j6_gripper": GRIP_CLOSED_RAD,
                        },
                        "steps": 40,
                        "settle_steps": 6
                    })),
                );
                for (j4v, j5v, gv) in [
                    (0.80, 0.40, GRIP_CLOSED_RAD),
                    (0.30, 0.80, GRIP_CLOSED_RAD),
                    (-0.10, 1.15, GRIP_CLOSED_RAD),
                    (-0.57, 1.35, GRIP_CLOSED_RAD),
                ] {
                    let _ = http_json(
                        arena_url,
                        "POST",
                        "/act/joint",
                        Some(&json!({
                            "values": {
                                "left_j1_yaw": -0.11,
                                "left_j4_pitch": j4v,
                                "left_j5_roll": j5v,
                                "left_j6_gripper": gv,
                            },
                            "steps": 55,
                            "settle_steps": 4
                        })),
                    );
                }
                let _ = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({
                        "values": {
                            "left_j1_yaw": -0.11,
                            "left_j2_pitch": -1.89,
                            "left_j3_pitch": 1.94,
                            "left_j4_pitch": -0.57,
                            "left_j5_roll": 1.35,
                            "left_j6_gripper": GRIP_CLOSED_RAD,
                        },
                        "steps": 50,
                        "settle_steps": 8
                    })),
                );
                let _ = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({
                        "values": {
                            "left_j1_yaw": -0.11,
                            "left_j2_pitch": 2.34,
                            "left_j3_pitch": -1.08,
                            "left_j4_pitch": -1.58,
                            "left_j5_roll": 1.35,
                            "left_j6_gripper": GRIP_CLOSED_RAD,
                        },
                        "steps": 220,
                        "settle_steps": 12
                    })),
                );
                let _ = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({
                        "values": {
                            "left_j1_yaw": 0.25,
                            "left_j2_pitch": 1.15,
                            "left_j3_pitch": -1.00,
                            "left_j4_pitch": -1.12,
                            "left_j5_roll": 1.35,
                            "left_j6_gripper": GRIP_CLOSED_RAD,
                        },
                        "steps": 100,
                        "settle_steps": 8
                    })),
                );
            } else {
                let j4_curl = (-0.84 - j2 - j3).clamp(-2.0, 2.0);
                let _ = http_json(
                    arena_url,
                    "POST",
                    "/act/joint",
                    Some(&json!({
                        "values": {
                            "left_j4_pitch": j4_curl,
                            "left_j5_roll": 1.35,
                            "left_j6_gripper": GRIP_CLOSED_RAD,
                        },
                        "steps": 220,
                        "settle_steps": 10
                    })),
                );
            }
            http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({
                    "values": {
                        "left_j1_yaw": 0.20,
                        "left_j2_pitch": 0.65,
                        "left_j3_pitch": -0.95,
                        "left_j4_pitch": -1.27,
                        "left_j5_roll": 1.35,
                        "left_j6_gripper": GRIP_CARRY_RAD,
                        "right_j1_yaw": 0.0,
                        "right_j2_pitch": 0.15,
                        "right_j3_pitch": -1.40,
                        "right_j4_pitch": -0.65,
                    },
                    "steps": 100,
                    "settle_steps": 14
                })),
            )
            .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }))
        }
        "cradle_place_on_surface" => {
            // Exact physics parity with `nano_dora_node::cradle_place_on_surface`.
            let surface_z = args["surface_z_m"].as_f64().unwrap_or(0.44);
            let rx = args["reach_x_m"].as_f64().unwrap_or(0.445);
            let ry = args["reach_y_m"].as_f64().unwrap_or(0.16);
            let cw = args["cube_width_m"].as_f64().unwrap_or(0.04);
            let place_z = ((surface_z + cw * 0.5 + 0.106) - BASE_Z_M).clamp(0.29, 0.58);
            let hover_z = (place_z + 0.030).clamp(0.33, 0.61);
            let raise_z = hover_z.clamp(0.54, 0.62);
            let r1 = proxy_move_arm_ik(arena_url, [0.22, 0.21, raise_z], "supported", cw, 55, Some(GRIP_CARRY_RAD));
            if !r1["ok"].as_bool().unwrap_or(false) {
                return json!({ "ok": false, "stage": "raise", "detail": r1 });
            }
            let r2 = proxy_move_arm_ik(arena_url, [rx, ry, hover_z], "supported", cw, 55, Some(GRIP_CARRY_RAD));
            if !r2["ok"].as_bool().unwrap_or(false) {
                return json!({ "ok": false, "stage": "hover", "detail": r2 });
            }
            let r3 = proxy_move_arm_ik(arena_url, [rx, ry, place_z], "supported", cw, 40, Some(GRIP_CARRY_RAD));
            if !r3["ok"].as_bool().unwrap_or(false) {
                return json!({ "ok": false, "stage": "place", "detail": r3 });
            }
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({ "values": { "left_j6_gripper": GRIP_OPEN_RAD }, "steps": 35, "settle_steps": 8 })),
            );
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({
                    "values": { "left_j5_roll": -1.00, "left_j6_gripper": GRIP_OPEN_RAD },
                    "steps": 60,
                    "settle_steps": 20
                })),
            );
            let _ = proxy_move_arm_ik(
                arena_url,
                [(rx - 0.14).max(0.20), ry, (place_z + 0.06).min(0.60)],
                "free",
                cw,
                45,
                Some(GRIP_OPEN_RAD),
            );
            execute_atomic_proxy_op(arena_url, "nav_posture", &json!({ "steps": 60 }))
        }
        "toss_object" => {
            // Exact physics parity with `nano_dora_node::toss_object`.
            let surface_z = args["surface_z_m"].as_f64().unwrap_or(0.24);
            let rx = args["reach_x_m"].as_f64().unwrap_or(0.46);
            let ry = args["reach_y_m"].as_f64().unwrap_or(0.16);
            let cw = args["cube_width_m"].as_f64().unwrap_or(0.04);
            let release_z = ((surface_z + cw * 0.5 + 0.165) - BASE_Z_M).clamp(0.39, 0.58);
            let prep_z = (release_z + 0.04).clamp(0.54, 0.62);
            let r1 = proxy_move_arm_ik(arena_url, [0.22, 0.21, prep_z], "supported", cw, 48, Some(GRIP_CARRY_RAD));
            if !r1["ok"].as_bool().unwrap_or(false) {
                return json!({ "ok": false, "stage": "toss_raise", "detail": r1 });
            }
            let r2 = proxy_move_arm_ik(arena_url, [rx, ry, release_z], "supported", cw, 45, Some(GRIP_CARRY_RAD));
            if !r2["ok"].as_bool().unwrap_or(false) {
                return json!({ "ok": false, "stage": "toss_aim", "detail": r2 });
            }
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({ "values": { "left_j6_gripper": GRIP_OPEN_RAD }, "steps": 35, "settle_steps": 10 })),
            );
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({
                    "values": { "left_j5_roll": -0.95, "left_j6_gripper": GRIP_OPEN_RAD },
                    "steps": 55,
                    "settle_steps": 30
                })),
            );
            let _ = proxy_move_arm_ik(
                arena_url,
                [(rx - 0.14).max(0.20), ry, (release_z + 0.05).min(0.60)],
                "free",
                cw,
                40,
                Some(GRIP_OPEN_RAD),
            );
            execute_atomic_proxy_op(arena_url, "nav_posture", &json!({ "steps": 55 }))
        }
        "push_sweep" => {
            // Exact physics parity with `nano_dora_node::push_sweep` (tuck right arm + elbow-up pre-hover + push/down fallback + clean recovery).
            let a = &args["approach_xyz"];
            let xyz = [
                a[0].as_f64().unwrap_or(0.42),
                a[1].as_f64().unwrap_or(0.18),
                a[2].as_f64().unwrap_or(0.05),
            ];
            let _ = http_json(
                arena_url,
                "POST",
                "/act/joint",
                Some(&json!({
                    "values": {
                        "right_j1_yaw": 0.0,
                        "right_j2_pitch": 0.15,
                        "right_j3_pitch": -1.40,
                        "right_j4_pitch": -0.65,
                        "right_j5_roll": 0.0,
                        "right_j6_gripper": 0.40,
                        "left_j6_gripper": GRIP_PUSH_RAD,
                    },
                    "steps": 40,
                    "settle_steps": 8
                })),
            );
            let hover = [0.35, xyz[1].clamp(0.14, 0.22), 0.10];
            let _ = proxy_move_arm_ik(arena_url, hover, "down", 0.04, 45, Some(GRIP_PUSH_RAD));
            let mut r = proxy_move_arm_ik(arena_url, xyz, "push", 0.04, 60, Some(GRIP_PUSH_RAD));
            if !r["ok"].as_bool().unwrap_or(false) {
                r = proxy_move_arm_ik(arena_url, xyz, "down", 0.04, 60, Some(GRIP_PUSH_RAD));
            }
            if !r["ok"].as_bool().unwrap_or(false) {
                return r;
            }
            let res = proxy_drive_distance(
                arena_url,
                args["push_distance_m"].as_f64().unwrap_or(0.40),
                args["push_speed_m_s"].as_f64().unwrap_or(0.09),
            );
            let ret = args["retreat_m"].as_f64().unwrap_or(0.14);
            if ret > 0.01 {
                let _ = proxy_drive_distance(arena_url, -ret.abs(), 0.08);
            }
            let _ = proxy_move_arm_ik(arena_url, hover, "down", 0.04, 55, Some(GRIP_OPEN_RAD));
            let _ = execute_atomic_proxy_op(arena_url, "observe_posture", &json!({ "steps": 55 }));
            res
        }
        "step" => http_json(
            arena_url,
            "POST",
            "/act/step",
            Some(&json!({ "steps": args["steps"].as_u64().unwrap_or(20) })),
        )
        .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        "stop" => http_json(arena_url, "POST", "/act/stop", Some(&json!({})))
            .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() })),
        other => json!({ "ok": false, "error": format!("Unknown atomic exploration op: {other}") }),
    }
}

fn map_arp_motion_to_atomic_op(resource: &str, motion: &Value) -> Result<(&'static str, Value), String> {
    let kind = motion
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| "motion.kind required".to_owned())?;
    match (resource, kind) {
        ("base", "move_to") => {
            let x = motion["x_m"]
                .as_f64()
                .or_else(|| motion["target_xy"][0].as_f64())
                .ok_or_else(|| "move_to requires x_m or target_xy".to_owned())?;
            let y = motion["y_m"]
                .as_f64()
                .or_else(|| motion["target_xy"][1].as_f64())
                .ok_or_else(|| "move_to requires y_m or target_xy".to_owned())?;
            Ok((
                "drive_to_xy",
                json!({
                    "target_xy": [x, y],
                    "speed_m_s": motion["speed_m_s"].as_f64().unwrap_or(0.16),
                    "tol_m": motion["tol_m"].as_f64().unwrap_or(0.05),
                }),
            ))
        }
        ("base", "follow_waypoints") => Ok(("follow_waypoints", motion.clone())),
        ("base", "drive_distance") => Ok(("drive_distance", motion.clone())),
        ("base", "strafe_distance") => Ok(("strafe_distance", motion.clone())),
        ("base", "turn_to_yaw") => Ok(("turn_to_yaw", motion.clone())),
        ("base", "turn_by") => Ok(("turn_by", motion.clone())),
        ("arm", "arm_named") => {
            let pose = motion["pose"]
                .as_str()
                .or_else(|| motion["name"].as_str())
                .unwrap_or("nav");
            let op = match pose.trim().to_ascii_lowercase().as_str() {
                "observe" => "observe_posture",
                "carry" => "carry_posture",
                "home" => "home_posture",
                _ => "nav_posture",
            };
            Ok((op, json!({ "steps": motion["steps"].as_u64().unwrap_or(65) })))
        }
        ("arm", "arm_pose") => {
            let xyz = motion["xyz_m"]
                .as_array()
                .or_else(|| motion["target_xyz"].as_array())
                .cloned()
                .ok_or_else(|| "arm_pose requires xyz_m".to_owned())?;
            Ok((
                "move_arm_ik",
                json!({
                    "target_xyz": xyz,
                    "mode": motion["mode"].as_str().unwrap_or("down"),
                    "cube_width_m": motion["cube_width_m"].as_f64().unwrap_or(0.04),
                    "steps": motion["steps"].as_u64().unwrap_or(75),
                }),
            ))
        }
        ("arm", "arm_relative") => Ok(("arm_relative", motion.clone())),
        ("arm", "arm_joints") => Ok((
            "set_joints",
            json!({
                "values": motion.get("joints").or_else(|| motion.get("values")).cloned().unwrap_or_else(|| json!({})),
                "steps": motion["steps"].as_u64().unwrap_or(60),
            }),
        )),
        ("arm", "head_look") => Ok(("head_look", motion.clone())),
        ("arm", "grasp_floor_object") => Ok(("grasp_floor_object", motion.clone())),
        ("arm", "cradle_place_on_surface") => Ok(("cradle_place_on_surface", motion.clone())),
        ("arm", "toss_object") => Ok(("toss_object", motion.clone())),
        ("arm", "push_sweep") => Ok(("push_sweep", motion.clone())),
        ("gripper", "gripper") => {
            let opening = motion["opening"].as_f64().unwrap_or(1.0);
            if let Some(w_m) = motion["width_m"].as_f64() {
                let val = if w_m <= 0.036 { 0.72 } else if w_m <= 0.045 { 0.55 } else { GRIP_CLOSED_RAD };
                Ok(("close_gripper", json!({ "val": val })))
            } else if opening >= 0.5 {
                Ok(("open_gripper", json!({ "val": GRIP_OPEN_RAD })))
            } else {
                Ok(("close_gripper", json!({ "val": GRIP_CLOSED_RAD })))
            }
        }
        (r, k) => Err(format!("Motion kind '{k}' is not valid on ARP resource '{r}'")),
    }
}

fn handle_proxy_client(
    stream: TcpStream,
    arena_url: &str,
    camera_dir: &Path,
    skills_dirs: &[PathBuf],
    trajectory: &Arc<Mutex<RsiTrajectory>>,
    arp_state: &Arc<Mutex<ArpV2ControlPlane>>,
    proxy_started: Instant,
    wall_timeout_s: u64,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_json(&mut writer, 400, &json!({ "ok": false, "error": "Bad HTTP request" }));
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len: usize = 0;
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h)?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body_bytes = vec![0u8; content_len.min(4 * 1024 * 1024)];
    if !body_bytes.is_empty() {
        reader.read_exact(&mut body_bytes)?;
    }
    let body_json: Value = if body_bytes.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body_bytes).unwrap_or_else(|_| json!({}))
    };

    // Strict anti-cheat boundary: block ALL privileged simulator endpoints during exploration!
    if path.starts_with("/debug") || path == "/reset" || path.starts_with("/video") {
        write_http_json(
            &mut writer,
            403,
            &json!({
                "ok": false,
                "error": format!("Anti-cheat proxy blocked privileged route '{path}'. Use only onboard /arp/v2/*, /camera/*, /nav/plan, and /kinematics/*.")
            }),
        );
        return Ok(());
    }

    let budget_json = |steps: usize| -> Value {
        let elapsed_s = proxy_started.elapsed().as_secs_f64();
        let remaining_s = (wall_timeout_s as f64 - elapsed_s).max(0.0);
        json!({
            "elapsed_s": (elapsed_s * 10.0).round() / 10.0,
            "remaining_s": (remaining_s * 10.0).round() / 10.0,
            "wall_timeout_s": wall_timeout_s,
            "steps_recorded": steps,
        })
    };
    let steps_now = trajectory.lock().map(|t| t.steps.len()).unwrap_or(0);

    let t0 = Instant::now();
    let pre_odom = read_odom(arena_url);

    // Camera snapshots (also saved to camera_dir so multimodal agents can inspect PNGs)
    if method == "GET" && path.starts_with("/camera/") && path.ends_with(".png") {
        match http_bytes(arena_url, path) {
            Ok(bytes) => {
                if let Some(fname) = path.rsplit('/').next() {
                    let _ = fs::write(camera_dir.join(fname), &bytes);
                }
                write_http_response(&mut writer, 200, "image/png", &bytes);
            }
            Err(e) => {
                write_http_json(&mut writer, 502, &json!({ "ok": false, "error": e.to_string() }));
            }
        }
        return Ok(());
    }

    let (record_op, record_args, response, obs_summary): (Option<&str>, Value, Value, Option<Value>) =
        match (method, path) {
            ("GET", "/health") => (
                None,
                json!({}),
                json!({
                    "ok": true,
                    "proxy": "rsi-arp-v2-exploration-proxy",
                    "protocol": "robot-exec/2",
                    "anti_cheat": true,
                    "budget": budget_json(steps_now),
                }),
                None,
            ),
            ("GET", "/arp/v2/capabilities") => {
                let dir_refs: Vec<&Path> = skills_dirs.iter().map(PathBuf::as_path).collect();
                let skills = scan_frozen_skills_as_arp_capabilities(&dir_refs);
                let manifest = build_adora_nano_manifest(ARP_DEFAULT_ROBOT_ID, skills);
                let (epoch_now, latched_vec) = {
                    let st = arp_state.lock().unwrap();
                    (
                        st.control_epoch,
                        st.latched_resources.keys().cloned().collect::<Vec<String>>(),
                    )
                };
                let resp = json!({
                    "ok": true,
                    "manifest": manifest,
                    "control_epoch": epoch_now,
                    "latched_resources": latched_vec,
                    "budget": budget_json(steps_now),
                });
                (None, json!({}), resp, None)
            }
            ("POST", "/arp/v2/capabilities/refresh") => {
                let dir_refs: Vec<&Path> = skills_dirs.iter().map(PathBuf::as_path).collect();
                let reg_root = skills_dirs
                    .first()
                    .and_then(|p| p.parent())
                    .unwrap_or(camera_dir);
                match write_arp_capabilities_registry(reg_root, &dir_refs) {
                    Ok((path, manifest)) => {
                        let resp = json!({
                            "ok": true,
                            "registry_path": path.display().to_string(),
                            "registered_skill_count": manifest.registered_skills.len(),
                            "manifest": manifest,
                        });
                        (None, json!({}), resp, None)
                    }
                    Err(e) => (
                        None,
                        json!({}),
                        json!({ "ok": false, "error": e.to_string() }),
                        None,
                    ),
                }
            }
            ("POST", "/arp/v2/open_session") => {
                let mut st = arp_state.lock().unwrap();
                let keepalive = body_json["keepalive_idle_s"].as_f64().unwrap_or(60.0);
                let sess = st.open_session("arp-rsi", keepalive);
                let resp = json!({
                    "ok": true,
                    "schema": "robot-exec/2",
                    "session_id": sess.session_id,
                    "control_epoch": sess.control_epoch,
                    "resource_order": ARP_RESOURCE_ORDER,
                    "latched_resources": st.latched_resources.keys().cloned().collect::<Vec<_>>(),
                });
                (None, json!({}), resp, None)
            }
            ("POST", "/arp/v2/claim") => {
                let sid = body_json["session_id"].as_str().unwrap_or("");
                let resources: Vec<String> = body_json["resources"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                let mut st = arp_state.lock().unwrap();
                match st.claim(sid, &resources) {
                    Ok(ordered) => {
                        let resp = json!({
                            "ok": true,
                            "session_id": sid,
                            "control_epoch": st.control_epoch,
                            "claimed_resources": ordered,
                        });
                        (None, json!({}), resp, None)
                    }
                    Err((code, err)) => {
                        write_http_json(
                            &mut writer,
                            code,
                            &json!({ "ok": false, "error": err, "control_epoch": st.control_epoch }),
                        );
                        return Ok(());
                    }
                }
            }
            ("POST", "/arp/v2/observe") => {
                let det = http_json(arena_url, "POST", "/vision/detect", Some(&body_json));
                let sense = http_json(arena_url, "GET", "/sense", None);
                for cam in ["head", "left_wrist", "observer"] {
                    if let Ok(png) = http_bytes(arena_url, &format!("/camera/{cam}.png")) {
                        let _ = fs::write(camera_dir.join(format!("{cam}.png")), png);
                    }
                }
                match (det, sense) {
                    (Ok(mut d), Ok(s)) => {
                        let (epoch_now, latched_vec) = {
                            let st = arp_state.lock().unwrap();
                            (
                                st.control_epoch,
                                st.latched_resources.keys().cloned().collect::<Vec<String>>(),
                            )
                        };
                        if let Some(m) = d.as_object_mut() {
                            m.insert("ok".into(), json!(true));
                            m.insert("protocol".into(), json!("robot-exec/2"));
                            m.insert("odometry".into(), s["odometry"].clone());
                            m.insert("wheel_guard".into(), s["wheel_guard"].clone());
                            m.insert("contacts".into(), s["contacts"].clone());
                            m.insert("encoders_by_name".into(), s["encoders_by_name"].clone());
                            m.insert(
                                "arp_state".into(),
                                json!({
                                    "control_epoch": epoch_now,
                                    "latched_resources": latched_vec,
                                }),
                            );
                            m.insert("budget".into(), budget_json(steps_now + 1));
                            m.insert(
                                "saved_cameras".into(),
                                json!({
                                    "head": camera_dir.join("head.png").to_string_lossy(),
                                    "left_wrist": camera_dir.join("left_wrist.png").to_string_lossy(),
                                    "observer": camera_dir.join("observer.png").to_string_lossy(),
                                }),
                            );
                        }
                        let summary = json!({ "cubes": d["cubes"], "table_edge": d["table_edge"] });
                        (Some("perceive"), body_json.clone(), d, Some(summary))
                    }
                    (Err(e), _) | (_, Err(e)) => (
                        Some("perceive"),
                        body_json.clone(),
                        json!({ "ok": false, "error": e.to_string() }),
                        None,
                    ),
                }
            }
            ("POST", "/arp/v2/submit_motion") => {
                let sid = body_json["session_id"].as_str().unwrap_or("");
                let resource = body_json["resource"].as_str().unwrap_or("").trim().to_ascii_lowercase();
                let motion = &body_json["motion"];
                let task_id = {
                    let mut st = arp_state.lock().unwrap();
                    match st.authorize_motion(sid, &resource, body_json["expected_epoch"].as_u64()) {
                        Ok(tid) => tid,
                        Err((code, err)) => {
                            write_http_json(
                                &mut writer,
                                code,
                                &json!({ "ok": false, "error": err, "control_epoch": st.control_epoch }),
                            );
                            return Ok(());
                        }
                    }
                };
                match map_arp_motion_to_atomic_op(&resource, motion) {
                    Ok((op_name, op_args)) => {
                        let res = execute_atomic_proxy_op(arena_url, op_name, &op_args);
                        let resp = json!({
                            "ok": res["ok"].as_bool().unwrap_or(true) && res.get("error").is_none(),
                            "task_id": task_id,
                            "resource": resource,
                            "op": op_name,
                            "result": res,
                            "budget": budget_json(steps_now + 1),
                        });
                        (Some(op_name), op_args, resp, None)
                    }
                    Err(err) => {
                        write_http_json(&mut writer, 400, &json!({ "ok": false, "error": err }));
                        return Ok(());
                    }
                }
            }
            ("POST", "/arp/v2/stop") => {
                let epoch_after = {
                    let mut st = arp_state.lock().unwrap();
                    st.stop("arp_proxy_stop")
                };
                let _ = http_json(arena_url, "POST", "/act/stop", Some(&json!({})));
                let resp = json!({
                    "ok": true,
                    "control_epoch_after": epoch_after,
                    "latched_resources": ARP_RESOURCE_ORDER,
                });
                (Some("stop"), json!({}), resp, None)
            }
            ("POST", "/arp/v2/rearm") => {
                let expected = body_json["expected_epoch"].as_u64();
                let mut st = arp_state.lock().unwrap();
                match st.rearm(expected) {
                    Ok(ep) => {
                        let resp = json!({
                            "ok": true,
                            "control_epoch": ep,
                            "latched_resources": [],
                        });
                        (None, json!({}), resp, None)
                    }
                    Err((code, err)) => {
                        write_http_json(
                            &mut writer,
                            code,
                            &json!({ "ok": false, "error": err, "control_epoch": st.control_epoch }),
                        );
                        return Ok(());
                    }
                }
            }
            ("GET", "/sense") => {
                let res = http_json(arena_url, "GET", "/sense", None)
                    .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }));
                (Some("sense"), json!({}), res, None)
            }
            ("POST", "/perceive") | ("POST", "/vision/detect") => {
                let det = http_json(arena_url, "POST", "/vision/detect", Some(&body_json));
                let sense = http_json(arena_url, "GET", "/sense", None);
                // Refresh head + left_wrist snapshots on disk for visual inspection
                for cam in ["head", "left_wrist", "observer"] {
                    if let Ok(png) = http_bytes(arena_url, &format!("/camera/{cam}.png")) {
                        let _ = fs::write(camera_dir.join(format!("{cam}.png")), png);
                    }
                }
                match (det, sense) {
                    (Ok(mut d), Ok(s)) => {
                        if let Some(m) = d.as_object_mut() {
                            m.insert("ok".into(), json!(true));
                            m.insert("odometry".into(), s["odometry"].clone());
                            m.insert("wheel_guard".into(), s["wheel_guard"].clone());
                            m.insert(
                                "saved_cameras".into(),
                                json!({
                                    "head": camera_dir.join("head.png").to_string_lossy(),
                                    "left_wrist": camera_dir.join("left_wrist.png").to_string_lossy(),
                                    "observer": camera_dir.join("observer.png").to_string_lossy(),
                                }),
                            );
                        }
                        let summary = json!({
                            "cubes": d["cubes"],
                            "table_edge": d["table_edge"],
                        });
                        (Some("perceive"), body_json.clone(), d, Some(summary))
                    }
                    (Err(e), _) | (_, Err(e)) => (
                        Some("perceive"),
                        body_json.clone(),
                        json!({ "ok": false, "error": e.to_string() }),
                        None,
                    ),
                }
            }
            ("POST", "/nav/plan") => {
                let res = http_json(arena_url, "POST", "/nav/plan", Some(&body_json))
                    .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }));
                (Some("nav_plan"), body_json.clone(), res, None)
            }
            ("POST", "/kinematics/ik") => {
                let res = http_json(arena_url, "POST", "/kinematics/ik", Some(&body_json))
                    .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }));
                (None, json!({}), res, None)
            }
            ("POST", "/kinematics/fk") => {
                let res = http_json(arena_url, "POST", "/kinematics/fk", Some(&body_json))
                    .unwrap_or_else(|e| json!({ "ok": false, "error": e.to_string() }));
                (None, json!({}), res, None)
            }
            ("POST", p) if p.starts_with("/atomic/") || p == "/act/joint" || p == "/act/stop" => {
                write_http_json(
                    &mut writer,
                    403,
                    &json!({
                        "ok": false,
                        "error": format!(
                            "Legacy unauthenticated route '{p}' is closed on ExplorationProxy. Use the ARP robot-exec/2 control plane (/arp/v2/open_session -> /arp/v2/claim -> /arp/v2/submit_motion -> /arp/v2/stop)."
                        ),
                    }),
                );
                return Ok(());
            }
            _ => {
                write_http_json(
                    &mut writer,
                    404,
                    &json!({ "ok": false, "error": format!("Unknown proxy route {method} {path}") }),
                );
                return Ok(());
            }
        };

    let post_odom = read_odom(arena_url);
    let ok = response["ok"].as_bool().unwrap_or(true) && response.get("error").is_none();

    if let Some(op) = record_op {
        // Avoid cluttering the trajectory with repeated bare `/sense` polls; keep perception & motion!
        if op != "sense" {
            if let Ok(mut tr) = trajectory.lock() {
                let seq = tr.steps.len() + 1;
                tr.steps.push(RsiTrajectoryStep {
                    seq,
                    service: service_for_op(op).to_owned(),
                    op: op.to_owned(),
                    args: record_args,
                    pre_odom,
                    post_odom,
                    ok,
                    observation_summary: obs_summary,
                    wall_ms: t0.elapsed().as_millis() as u64,
                });
            }
        }
    }

    let http_status = if ok { 200 } else { 400 };
    write_http_json(&mut writer, http_status, &response);
    Ok(())
}

// ============================================================================
// 5. Unified AISLE Studio Evidence Publisher (Dora Gate -> `<aisle_root>/*-run`)
// ============================================================================

fn sanitize_trial_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(36));
    let mut prev_sep = false;
    for ch in raw.chars() {
        if out.len() >= 36 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch == ' ') && !prev_sep && !out.is_empty() {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "skill".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn copy_dir_files(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)?.flatten() {
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_files(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

/// Publish a completed Dora 1.1.0 Gate verification run (whether passed or failed) into
/// AISLE Studio's main `<user_data>/aisle` Evidence directory as a `{ts}-Nano-dora-{sid}-run`
/// trial so it immediately appears in `5 证据` with native Metal 3D replay (`gpu_frames.json`),
/// Gate metrics, 5-node atomic services, and failed-first physical judge checks.
///
/// Invariants:
/// - Writes `rsi_trajectory.json` (NEVER `trajectory.json`, which main Evidence expects as an array).
/// - Atomically renames `result.json.tmp` -> `result.json` LAST so `Workbench::refresh_history`
///   never observes a partially-written trial directory.
#[allow(clippy::too_many_arguments)]
pub fn publish_gate_evidence_trial(
    evidence_root: &Path,
    scenario: &Value,
    best_run_dir: &Path,
    verdict: &Value,
    gate_report: &GateReport,
    composition: &AtomicServiceComposition,
    trajectory: Option<&RsiTrajectory>,
    outer_agent: &str,
    runtime_label: &str,
    wall_s: f64,
    frames_hint: usize,
    fps_hint: f64,
) -> std::io::Result<PathBuf> {
    fs::create_dir_all(evidence_root)?;
    let sid = scenario["id"].as_str().unwrap_or("skill");
    let title = scenario["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(sid);
    let slug = sanitize_trial_slug(sid);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut trial_dir = evidence_root.join(format!("{stamp}-Nano-dora-{slug}-run"));
    let mut bump = 1u64;
    while trial_dir.exists() {
        trial_dir = evidence_root.join(format!("{}-Nano-dora-{slug}-run", stamp + bump as u128));
        bump += 1;
    }
    fs::create_dir_all(&trial_dir)?;

    for fname in ["gpu_frames.json", "recording.json", "dataflow.yml", "dora.log", "frame.png"] {
        let src = best_run_dir.join(fname);
        if src.is_file() {
            let _ = fs::copy(&src, trial_dir.join(fname));
        }
    }
    let kf_src = best_run_dir.join("keyframes");
    if kf_src.is_dir() {
        let _ = copy_dir_files(&kf_src, &trial_dir.join("keyframes"));
    }

    fs::write(
        trial_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(gate_report).map_err(std::io::Error::other)?,
    )?;
    fs::write(
        trial_dir.join("atomic_composition.json"),
        serde_json::to_vec_pretty(composition).map_err(std::io::Error::other)?,
    )?;
    if let Some(tr) = trajectory {
        // Deliberately named `rsi_trajectory.json` (NOT `trajectory.json`) so main Evidence's
        // numeric curve loader never mistakes this structured object for a step-array trace.
        fs::write(
            trial_dir.join("rsi_trajectory.json"),
            serde_json::to_vec_pretty(tr).map_err(std::io::Error::other)?,
        )?;
    }

    let controller_stub = json!({
        "robot": "Nano",
        "kind": "dora-gate",
        "scenario_id": sid,
        "title": title,
        "outer_agent": outer_agent,
        "runtime": runtime_label,
        "atomic_services": composition.services_used,
    });
    fs::write(
        trial_dir.join("controller.json"),
        serde_json::to_vec_pretty(&controller_stub).map_err(std::io::Error::other)?,
    )?;

    let has_gpu = trial_dir.join("gpu_frames.json").is_file();
    let has_recording = trial_dir.join("recording.json").is_file();
    let (gpu_frames_n, gpu_fps) = if has_gpu {
        fs::read_to_string(trial_dir.join("gpu_frames.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .map(|v| {
                let n = v["frames"]
                    .as_array()
                    .map_or(frames_hint, Vec::len);
                let fps = v["fps"]
                    .as_u64()
                    .unwrap_or_else(|| fps_hint.round().clamp(1.0, 60.0) as u64);
                (n, fps)
            })
            .unwrap_or((frames_hint, fps_hint.round().clamp(1.0, 60.0) as u64))
    } else {
        (frames_hint, fps_hint.round().clamp(1.0, 60.0) as u64)
    };

    let ticks = verdict["tick"].as_u64().unwrap_or(0);
    let sim_time_s = verdict["sim_time_s"]
        .as_f64()
        .unwrap_or_else(|| ticks as f64 * 0.01);
    let peak_tilt_deg = verdict["eval"]["wheel_guard"]["peak_tilt_deg"]
        .as_f64()
        .or_else(|| verdict["eval"]["wheel_guard"]["tilt_deg"].as_f64())
        .unwrap_or(0.0);
    let contacts_count = verdict["eval"]["contacts"]
        .as_object()
        .map_or(0, |m| m.len());

    let result_doc = json!({
        "kind": "dora-gate",
        "robot": "Nano",
        "scenario_id": sid,
        "scenario_title": title,
        "title": title,
        "outer_agent": outer_agent,
        "runtime": runtime_label,
        "task_success": gate_report.gate_passed,
        "passed": gate_report.gate_passed,
        "outcome": if gate_report.gate_passed { "Gate Passed" } else { "Gate Failed" },
        "steps": ticks,
        "physics_ticks": ticks,
        "sim_time_s": sim_time_s,
        "wall_time_s": (wall_s * 100.0).round() / 100.0,
        "video_trace": has_gpu,
        "gpu_trace": has_gpu,
        "gpu_frames": gpu_frames_n,
        "video_frames": gpu_frames_n,
        "video_fps": gpu_fps,
        "recording": has_recording,
        "peak_tilt_deg": peak_tilt_deg,
        "contacts_count": contacts_count,
        "gate": {
            "trials_requested": gate_report.trials_requested,
            "trials_executed": gate_report.trials_executed,
            "passed_count": gate_report.passed_count,
            "pass_rate": gate_report.pass_rate,
            "gate_ratio": gate_report.gate_ratio,
            "min_required_passes": gate_report.min_required_passes,
            "gate_passed": gate_report.gate_passed,
            "early_stopped": gate_report.early_stopped,
            "perturb_xy_m": gate_report.perturb_xy_m,
            "perturb_yaw_deg": gate_report.perturb_yaw_deg,
        },
        "atomic_services": composition.services_used,
        "atomic_graph_nodes": ATOMIC_GRAPH_NODES,
        "perception_grounded": composition.perception_grounded,
        "checks": verdict["checks"],
        "eval": verdict["eval"],
    });

    // Write `result.json` LAST via atomic rename so concurrent pollers never see a partial file.
    let tmp = trial_dir.join("result.json.tmp");
    fs::write(
        &tmp,
        serde_json::to_vec_pretty(&result_doc).map_err(std::io::Error::other)?,
    )?;
    fs::rename(&tmp, trial_dir.join("result.json"))?;
    Ok(trial_dir)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::audit_rust_skill_source;
    use crate::http::http_request;

    #[test]
    fn gate_threshold_and_early_stop_math_is_exact() {
        let cfg = GateConfig {
            trials: 5,
            gate_ratio: 0.80,
            perturb_xy_m: 0.02,
            perturb_yaw_deg: 3.0,
            early_stop_on_impossible: true,
        };
        assert_eq!(cfg.min_required_passes(), 4);
        assert!(!cfg.is_gate_impossible(0));
        assert!(!cfg.is_gate_impossible(1)); // still can get 4/5
        assert!(cfg.is_gate_impossible(2)); // max possible 3/5 < 4

        let cfg3 = GateConfig {
            trials: 3,
            gate_ratio: 0.80,
            ..cfg
        };
        assert_eq!(cfg3.min_required_passes(), 3);
        assert!(cfg3.is_gate_impossible(1));
    }

    #[test]
    fn perturbed_trial_reset_is_nominal_on_trial_1_and_safe_on_later_trials() {
        let scenario = json!({
            "id": "01_slalom_inspect",
            "robot_start": [0.0, 0.0, 0.0],
            "dynamic_objects": ["Red Cube"],
            "scene": {
                "objects": [
                    { "name": "Barrier", "position_m": [0.78, 0.20, 0.0], "dimensions_m": [0.14, 0.86, 0.52], "yaw_deg": 0.0, "movable": false },
                    { "name": "Red Cube", "position_m": [0.50, 0.10, 0.02], "dimensions_m": [0.04, 0.04, 0.04], "yaw_deg": 0.0, "movable": true }
                ]
            }
        });
        let cfg = GateConfig::default();
        let (_, r1, s1) = build_perturbed_trial_reset(&scenario, 1, &cfg);
        assert_eq!(s1["nominal"], true);
        assert_eq!(r1["robot_start"], json!([0.0, 0.0, 0.0]));

        let (seed2a, r2a, s2a) = build_perturbed_trial_reset(&scenario, 2, &cfg);
        let (seed2b, r2b, _) = build_perturbed_trial_reset(&scenario, 2, &cfg);
        assert_eq!(seed2a, seed2b);
        assert_eq!(r2a, r2b);
        assert_eq!(s2a["nominal"], false);
        assert_eq!(s2a["objects_perturbed"], 1);
        let rx = r2a["robot_start"][0].as_f64().unwrap();
        assert!(rx.abs() <= cfg.perturb_xy_m + 1e-9);
    }

    #[test]
    fn trajectory_compiler_emits_zero_noop_anti_cheat_clean_atomic_skill() {
        let scenario = json!({
            "id": "test_rsi_pick",
            "title": "Test RSI Pick",
            "scene": {
                "objects": [
                    { "name": "Wood Table", "position_m": [0.9, 0.0, 0.0], "dimensions_m": [0.8, 0.6, 0.45], "yaw_deg": 0.0, "movable": false }
                ]
            }
        });
        let mut traj = RsiTrajectory::new("test_rsi_pick", "codex");
        traj.steps = vec![
            RsiTrajectoryStep {
                seq: 1,
                service: "manip_node".into(),
                op: "observe_posture".into(),
                args: json!({}),
                pre_odom: Some([0.0, 0.0, 0.0]),
                post_odom: Some([0.0, 0.0, 0.0]),
                ok: true,
                observation_summary: None,
                wall_ms: 100,
            },
            RsiTrajectoryStep {
                seq: 2,
                service: "perception_node".into(),
                op: "perceive".into(),
                args: json!({ "colors": ["red"], "cube_height_m": 0.04, "detect_table": true }),
                pre_odom: Some([0.0, 0.0, 0.0]),
                post_odom: Some([0.0, 0.0, 0.0]),
                ok: true,
                observation_summary: Some(json!({ "cubes": { "red": {} } })),
                wall_ms: 80,
            },
            RsiTrajectoryStep {
                seq: 3,
                service: "nav_node".into(),
                op: "move_to".into(),
                args: json!({ "x_m": 0.35, "y_m": 0.12, "yaw_deg": 10.0 }),
                pre_odom: Some([0.0, 0.0, 0.0]),
                post_odom: Some([0.35, 0.12, 0.17]),
                ok: true,
                observation_summary: None,
                wall_ms: 400,
            },
            RsiTrajectoryStep {
                seq: 4,
                service: "manip_node".into(),
                op: "arm_pose".into(),
                args: json!({ "xyz_m": [0.31, 0.17, 0.05], "mode": "down" }),
                pre_odom: None,
                post_odom: None,
                ok: true,
                observation_summary: None,
                wall_ms: 200,
            },
            RsiTrajectoryStep {
                seq: 5,
                service: "manip_node".into(),
                op: "gripper".into(),
                args: json!({ "opening": 0.0 }),
                pre_odom: None,
                post_odom: None,
                ok: true,
                observation_summary: None,
                wall_ms: 150,
            },
        ];

        let code = compile_trajectory_to_rust_skill(&scenario, &traj);
        assert!(audit_rust_skill_source(&code).is_empty(), "audit failed:\n{code}");
        assert!(code.contains("skill.observe_posture()?"));
        assert!(code.contains("skill.perceive(&[\"red\"]"));
        assert!(code.contains("skill.nav_plan("));
        assert!(code.contains("skill.move_arm_ik([0.3100, 0.1700, 0.0500]"));
        assert!(code.contains("skill.close_gripper("));
        assert!(!code.contains("println!(\"[skill] step"));

        let comp = analyze_atomic_composition(&code, traj.steps.len(), "deterministic");
        assert!(comp.perception_grounded);
        assert!(comp.services_used.contains(&"perception_node".to_owned()));
        assert!(comp.services_used.contains(&"nav_node".to_owned()));
        assert!(comp.services_used.contains(&"manip_node".to_owned()));
    }

    #[test]
    fn exploration_proxy_blocks_debug_and_reset_routes() {
        let tmp = std::env::temp_dir().join("rsi_proxy_test_cams");
        let proxy = ExplorationProxy::start(
            "http://127.0.0.1:9".to_owned(),
            "test_sc".to_owned(),
            "codex".to_owned(),
            tmp,
        )
        .unwrap();
        let url = proxy.base_url();
        let (st_health, _) = http_request(&url, "GET", "/health", None, 5).unwrap();
        assert_eq!(st_health, 200);
        let (st_debug, _) = http_request(&url, "GET", "/debug/eval", None, 5).unwrap();
        assert_eq!(st_debug, 403);
        let (st_judge, _) = http_request(&url, "POST", "/debug/judge", Some(b"{}"), 5).unwrap();
        assert_eq!(st_judge, 403);
        let (st_reset, _) = http_request(&url, "POST", "/reset", Some(b"{}"), 5).unwrap();
        assert_eq!(st_reset, 403);
        let traj = proxy.stop_and_take_trajectory();
        assert_eq!(traj.scenario_id, "test_sc");
        assert!(traj.steps.is_empty());
    }

    #[test]
    fn exploration_proxy_enforces_arp_v2_sessions_lock_order_and_stop_latch() {
        let tmp = std::env::temp_dir().join("rsi_proxy_arp_v2_test");
        let proxy = ExplorationProxy::start(
            "http://127.0.0.1:9".to_owned(),
            "arp_sc".to_owned(),
            "codex".to_owned(),
            tmp,
        )
        .unwrap();
        let url = proxy.base_url();

        // 1. Open ARP robot-exec/2 session
        let (st, raw) = http_request(&url, "POST", "/arp/v2/open_session", Some(b"{}"), 5).unwrap();
        assert_eq!(st, 200);
        let sess: Value = serde_json::from_slice(&raw).unwrap();
        let sid = sess["session_id"].as_str().unwrap().to_owned();
        assert_eq!(sess["control_epoch"], json!(1));

        // 2. Out-of-order claim (arm before base) is strictly rejected
        let bad_claim = json!({ "session_id": sid, "resources": ["arm", "base"] }).to_string();
        let (st_bad, _) =
            http_request(&url, "POST", "/arp/v2/claim", Some(bad_claim.as_bytes()), 5).unwrap();
        assert_eq!(st_bad, 400);

        // 3. Unclaimed submit_motion is rejected (403)
        let unclaimed = json!({
            "session_id": sid,
            "resource": "base",
            "motion": { "kind": "move_to", "x_m": 0.2, "y_m": 0.0 }
        })
        .to_string();
        let (st_unc, _) = http_request(
            &url,
            "POST",
            "/arp/v2/submit_motion",
            Some(unclaimed.as_bytes()),
            5,
        )
        .unwrap();
        assert_eq!(st_unc, 403);

        // 4. Valid canonical claim succeeds
        let ok_claim =
            json!({ "session_id": sid, "resources": ["base", "arm", "gripper"] }).to_string();
        let (st_ok, _) =
            http_request(&url, "POST", "/arp/v2/claim", Some(ok_claim.as_bytes()), 5).unwrap();
        assert_eq!(st_ok, 200);

        // 5. Stop latches all resources and increments epoch; wrong rearm epoch is rejected; exact epoch clears latch
        let (st_stop, raw_stop) =
            http_request(&url, "POST", "/arp/v2/stop", Some(b"{}"), 5).unwrap();
        assert_eq!(st_stop, 200);
        let stop_v: Value = serde_json::from_slice(&raw_stop).unwrap();
        assert_eq!(stop_v["control_epoch_after"], json!(2));

        let (st_latched, _) = http_request(
            &url,
            "POST",
            "/arp/v2/submit_motion",
            Some(unclaimed.as_bytes()),
            5,
        )
        .unwrap();
        assert_eq!(st_latched, 409);

        let (st_bad_rearm, _) = http_request(
            &url,
            "POST",
            "/arp/v2/rearm",
            Some(br#"{"expected_epoch":1}"#),
            5,
        )
        .unwrap();
        assert_eq!(st_bad_rearm, 409);

        let (st_good_rearm, _) = http_request(
            &url,
            "POST",
            "/arp/v2/rearm",
            Some(br#"{"expected_epoch":2}"#),
            5,
        )
        .unwrap();
        assert_eq!(st_good_rearm, 200);

        let _ = proxy.stop_and_take_trajectory();
    }

    #[test]
    fn publish_gate_evidence_trial_writes_atomic_result_and_never_clobbers_trajectory() {
        let base = std::env::temp_dir().join(format!(
            "dora_publish_evidence_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ev_root = base.join("aisle");
        let run_dir = base.join("best_run");
        fs::create_dir_all(run_dir.join("keyframes")).unwrap();
        fs::write(
            run_dir.join("gpu_frames.json"),
            r#"{"fps": 10, "frames": [{"tick": 1}, {"tick": 2}]}"#,
        )
        .unwrap();
        fs::write(run_dir.join("recording.json"), r#"{"steps": []}"#).unwrap();
        fs::write(run_dir.join("dora.log"), "ok\n").unwrap();
        fs::write(run_dir.join("keyframes/start.png"), b"PNG").unwrap();

        let scenario = json!({
            "id": "03_pick_red_cube",
            "title": "Pick Red Cube to Table",
        });
        let verdict = json!({
            "passed": true,
            "tick": 420,
            "sim_time_s": 4.2,
            "checks": [
                {"name": "red_cube_placed", "passed": true, "detail": "on table"},
                {"name": "zero_obstacle_contacts", "passed": true, "detail": "0 contacts"}
            ],
            "eval": {
                "contacts": {},
                "wheel_guard": {"peak_tilt_deg": 0.45}
            }
        });
        let cfg = GateConfig {
            trials: 5,
            gate_ratio: 0.80,
            perturb_xy_m: 0.02,
            perturb_yaw_deg: 3.0,
            early_stop_on_impossible: true,
        };
        let trials = (1..=5)
            .map(|i| GateTrialResult {
                trial: i,
                seed: i as u64,
                perturbation: json!({"nominal": i == 1}),
                passed: i <= 4,
                ticks: 420,
                sim_time_s: 4.2,
                wall_time_s: 1.5,
                contacts_count: 0,
                peak_tilt_deg: 0.45,
                dora_rc: 0,
                timed_out: false,
                failed_checks: Vec::new(),
                checks: verdict["checks"].clone(),
                forensics: json!({}),
                keyframes: Vec::new(),
                log_tail: String::new(),
            })
            .collect();
        let report = GateReport::from_trials("03_pick_red_cube", &cfg, trials, false);
        let comp = analyze_atomic_composition(
            "skill.perceive(&[\"red\"]); skill.nav_plan(); skill.move_arm_ik();",
            5,
            "agent",
        );
        let traj = RsiTrajectory::new("03_pick_red_cube", "codex");

        let published = publish_gate_evidence_trial(
            &ev_root,
            &scenario,
            &run_dir,
            &verdict,
            &report,
            &comp,
            Some(&traj),
            "codex",
            "rustc-native+dora1.1.0-atomic",
            6.25,
            2,
            10.0,
        )
        .expect("publish passed trial");

        let dir_name = published.file_name().unwrap().to_str().unwrap();
        assert!(dir_name.ends_with("-Nano-dora-03-pick-red-cube-run"));
        assert!(published.join("result.json").is_file());
        assert!(!published.join("result.json.tmp").exists());
        assert!(published.join("gpu_frames.json").is_file());
        assert!(published.join("gate_report.json").is_file());
        assert!(published.join("rsi_trajectory.json").is_file());
        assert!(
            !published.join("trajectory.json").exists(),
            "must NOT write object-shaped trajectory.json into main Evidence"
        );
        assert!(published.join("keyframes/start.png").is_file());

        let result: Value =
            serde_json::from_slice(&fs::read(published.join("result.json")).unwrap()).unwrap();
        assert_eq!(result["kind"], "dora-gate");
        assert_eq!(result["robot"], "Nano");
        assert_eq!(result["task_success"], true);
        assert_eq!(result["passed"], true);
        assert_eq!(result["gpu_frames"], 2);
        assert_eq!(result["video_fps"], 10);
        assert_eq!(result["gate"]["passed_count"], 4);
        assert_eq!(result["gate"]["trials_requested"], 5);
        assert_eq!(result["peak_tilt_deg"], 0.45);

        // Failed Gate run must ALSO publish cleanly with task_success == false.
        let failed_report = GateReport::from_trials("03_pick_red_cube", &cfg, Vec::new(), true);
        let published_fail = publish_gate_evidence_trial(
            &ev_root,
            &scenario,
            &run_dir,
            &verdict,
            &failed_report,
            &comp,
            None,
            "codex",
            "rustc-native+dora1.1.0-atomic",
            2.1,
            2,
            10.0,
        )
        .expect("publish failed trial");
        let fail_res: Value =
            serde_json::from_slice(&fs::read(published_fail.join("result.json")).unwrap())
                .unwrap();
        assert_eq!(fail_res["task_success"], false);
        assert_eq!(fail_res["outcome"], "Gate Failed");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn crystallized_skills_and_toss_are_tracked_in_atomic_composition() {
        let code = r#"
            use crate::sdk::NanoSkill;
            use crate::skills::{tidybot_execute_plan, visual_dock_and_toss};
            pub fn run(skill: &NanoSkill) -> Result<(), String> {
                let _ = skill.toss_object(0.24, 0.46, 0.16, 0.04);
                tidybot_execute_plan(skill, &[], &[])
            }
        "#;
        let comp = analyze_atomic_composition(code, 0, "direct-agent");
        assert!(comp.perception_grounded);
        assert!(comp.operations_used.iter().any(|o| o == "toss_object"));
        assert!(comp
            .crystallized_skills_used
            .iter()
            .any(|s| s == "tidybot.policy.personalized_sort_plan"));
        assert_eq!(comp.services_used.len(), 3);
    }

    #[test]
    fn exploration_proxy_exposes_budget_and_blocks_legacy_atomic_bypass() {
        let cam_dir = std::env::temp_dir().join(format!(
            "rsi_proxy_unhobble_test_{}",
            std::process::id()
        ));
        let proxy = ExplorationProxy::start_with_budget(
            "http://127.0.0.1:1".into(),
            "test_scene".into(),
            "codex".into(),
            cam_dir.clone(),
            420,
        )
        .expect("start ExplorationProxy");
        let base = proxy.base_url();

        // 1. /health must expose wall_timeout_s & remaining_s budget telemetry.
        let health = http_json(&base, "GET", "/health", None).expect("GET /health");
        assert_eq!(health["ok"], true);
        assert_eq!(health["budget"]["wall_timeout_s"], 420);
        assert!(health["budget"]["remaining_s"].as_f64().unwrap_or(0.0) > 0.0);
        assert_eq!(health["budget"]["steps_recorded"], 0);

        // 2. Legacy unauthenticated /atomic/* and /act/joint routes MUST return 403.
        let err_atomic = http_json(&base, "POST", "/atomic/nav_posture", Some(&json!({})))
            .expect_err("legacy /atomic/* must be blocked")
            .to_string();
        assert!(
            err_atomic.contains("403") && err_atomic.contains("robot-exec/2"),
            "unexpected /atomic error: {err_atomic}"
        );
        let err_joint = http_json(&base, "POST", "/act/joint", Some(&json!({})))
            .expect_err("legacy /act/joint must be blocked")
            .to_string();
        assert!(
            err_joint.contains("403") && err_joint.contains("robot-exec/2"),
            "unexpected /act/joint error: {err_joint}"
        );

        let _ = proxy.stop_and_take_trajectory();
        let _ = fs::remove_dir_all(&cam_dir);
    }

    #[test]
    fn exploration_proxy_exposes_arp_v2_capabilities_and_hot_registers_skills() {
        let tmp = std::env::temp_dir().join(format!(
            "rsi_proxy_arp_caps_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let cam_dir = tmp.join("cams");
        let skills_dir = tmp.join("skills");
        let sk_dir = skills_dir.join("01_slalom_inspect");
        fs::create_dir_all(&sk_dir).unwrap();
        fs::write(
            sk_dir.join("skill.json"),
            r#"{"title":"Slalom","architecture":"l2-composable-dora-1.1.0","passed":true}"#,
        )
        .unwrap();
        fs::write(sk_dir.join("dataflow_l2.yml"), "nodes: []\n").unwrap();
        fs::write(sk_dir.join("SKILL.md"), "# Slalom\n").unwrap();
        fs::write(
            sk_dir.join("gate_report.json"),
            r#"{"gate_passed":true,"pass_rate":1.0,"trials_requested":3}"#,
        )
        .unwrap();

        let proxy = ExplorationProxy::start_with_budget_and_skills(
            "http://127.0.0.1:1".into(),
            "test_scene".into(),
            "codex".into(),
            cam_dir,
            300,
            vec![skills_dir],
        )
        .expect("start ExplorationProxy");
        let base = proxy.base_url();

        let caps = http_json(&base, "GET", "/arp/v2/capabilities", None).expect("GET capabilities");
        assert_eq!(caps["ok"], true);
        assert_eq!(caps["manifest"]["schema"], "dorobot.arp.capabilities/2");
        assert!(caps["manifest"]["sensors"].as_array().unwrap().len() >= 3);
        let reg = caps["manifest"]["registered_skills"].as_array().unwrap();
        assert_eq!(reg.len(), 1);
        assert_eq!(reg[0]["capability_id"], "skill:01_slalom_inspect");

        let refreshed = http_json(&base, "POST", "/arp/v2/capabilities/refresh", Some(&json!({})))
            .expect("POST refresh");
        assert_eq!(refreshed["ok"], true);
        assert_eq!(refreshed["registered_skill_count"], 1);
        assert!(tmp.join("arp_capabilities.json").is_file());

        let _ = proxy.stop_and_take_trajectory();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn perturbed_trial_reset_uses_degrees_for_yaw_and_separates_elevated_cloth() {
        let scenario = json!({
            "id": "cloth_perturb_test",
            "title": "Cloth Perturb",
            "instruction": "Fold two shirts",
            "robot_start": [-0.30, 0.0, 10.0],
            "scene": {
                "objects": [
                    {
                        "id": "bed",
                        "name": "Bed",
                        "movable": false,
                        "position_m": [1.20, 0.50, 0.0],
                        "dimensions_m": [0.80, 1.40, 0.45]
                    },
                    {
                        "id": "shirt_a",
                        "name": "Shirt A",
                        "movable": true,
                        "shape": "soft_cloth",
                        "position_m": [1.20, 0.35, 0.46],
                        "dimensions_m": [0.24, 0.32, 0.01],
                        "yaw_deg": 0.0
                    },
                    {
                        "id": "shirt_b",
                        "name": "Shirt B",
                        "movable": true,
                        "shape": "soft_cloth",
                        "position_m": [1.20, 0.70, 0.46],
                        "dimensions_m": [0.24, 0.32, 0.01],
                        "yaw_deg": 0.0
                    }
                ]
            }
        });
        let cfg = GateConfig {
            trials: 5,
            gate_ratio: 0.8,
            perturb_xy_m: 0.03,
            perturb_yaw_deg: 5.0,
            early_stop_on_impossible: true,
        };
        let (_seed, payload, summary) = build_perturbed_trial_reset(&scenario, 2, &cfg);
        let rs_yaw = payload["robot_start"][2].as_f64().unwrap();
        let reported_dyaw = summary["robot_delta"][2].as_f64().unwrap();
        // `robot_start[2]` must match the logged degree delta (not shrunk by 57.3x to radians).
        assert!(
            ((rs_yaw - 10.0) - reported_dyaw).abs() <= 0.11,
            "rs_yaw={rs_yaw}, reported_dyaw={reported_dyaw}"
        );
        // Elevated cloth on the bed at x=1.20 must stay on the bed, not teleport to x=0.435.
        let objs = payload["scene"]["objects"].as_array().unwrap();
        let ax = objs[1]["position_m"][0].as_f64().unwrap();
        let ay = objs[1]["position_m"][1].as_f64().unwrap();
        let bx = objs[2]["position_m"][0].as_f64().unwrap();
        let by = objs[2]["position_m"][1].as_f64().unwrap();
        assert!((ax - 1.20).abs() <= 0.02, "shirt_a teleported to ax={ax}");
        assert!((bx - 1.20).abs() <= 0.02, "shirt_b teleported to bx={bx}");
        assert!(
            (ax - bx).hypot(ay - by) >= 0.335,
            "adjacent shirts overlapped: ({ax},{ay}) vs ({bx},{by})"
        );

        // Zero yaw perturbation must produce zero garment yaw delta.
        let zero_yaw_cfg = GateConfig {
            perturb_yaw_deg: 0.0,
            ..cfg
        };
        let (_, payload0, _) = build_perturbed_trial_reset(&scenario, 3, &zero_yaw_cfg);
        assert_eq!(payload0["scene"]["objects"][1]["yaw_deg"], json!(0.0));
    }
}
