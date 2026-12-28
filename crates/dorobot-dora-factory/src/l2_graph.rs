//! L2 Composable Dora 1.1.0 Skill Graph: Declarative `plan.json` (`dorobot.l2.plan/1`),
//! anti-cheat plan audit, scenario -> L2 plan exporter, `dora-node.yml` Hub-compatible
//! manifests, and multi-node `dataflow_l2.yml` generator combining all 3 `dorobot-org` reuses:
//!   1. `pose_tree_node` (`dorobot-org/dora-pose-tree` SE(3) + `DPT1`)
//!   2. `vlm_node` (`dorobot-org/dorobot` `dorobot.nodes.dora_vlm_node` Qwen2-VL-2B)
//!   3. `real_nano_adapter` + `feetech_base_driver` + `nano_robot_gate` + `nano_left_arm`
//!      (`dorobot-studio` Feetech STS3215 + `dorobot` `arm_node` / `robot_gate`)

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::bimanual_fold::{L2BimanualFoldPolicy, L2BimanualFoldRule, MAT_TOP_Z_DEFAULT};
use crate::real_nano::render_real_nano_arm_nodes_yaml;
use crate::vlm_bridge::{render_dorobot_vlm_node_yaml, DEFAULT_VLM_MANIFEST_REL};

pub const L2_PLAN_SCHEMA: &str = "dorobot.l2.plan/1";

pub const L2_SKILL_NODE_IDS: [&str; 7] = [
    "skill_safe_nav",
    "skill_visual_grasp",
    "skill_dock_place",
    "skill_dock_toss",
    "skill_align_push",
    "skill_bimanual_fold",
    "skill_orchestrator",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum L2PerceptionMode {
    /// 0-Python pure-Rust onboard RGB + `dora-pose-tree` (default offline deterministic Gate).
    #[default]
    Rust,
    /// Pure-Rust RGB8 contract dry-run matching `dorobot.nodes.dora_vlm_node` (`REQUIRED_VLM_FIELDS`).
    VlmDryRun,
    /// Live external `dorobot-org/dorobot` `dorobot.nodes.dora_vlm_node` (Qwen2-VL-2B).
    VlmDorobot,
}

impl L2PerceptionMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rust" | "pure-rust" | "offline" => Ok(Self::Rust),
            "vlm-dryrun" | "vlm-dry-run" | "vlm-mock" => Ok(Self::VlmDryRun),
            "vlm" | "vlm-dorobot" | "dorobot-vlm" | "qwen2-vl" => Ok(Self::VlmDorobot),
            other => Err(format!(
                "Unknown --perception-mode '{other}' (expected rust|vlm-dryrun|vlm)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::VlmDryRun => "vlm-dryrun",
            Self::VlmDorobot => "vlm",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum L2ExecutionTarget {
    /// Local Metal Nexus physics arena (`nano_sim_server`).
    #[default]
    Sim,
    /// Pure-Rust simulated-bus Feetech STS3215 + `NanoRobotGate` dry-run (0 physical motor commands).
    RealNanoMock,
    /// Physical Adora Nano hardware (`dorobot-studio` Feetech USB + `dorobot` `arm_node` + `robot_gate`).
    RealNano,
}

impl L2ExecutionTarget {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sim" | "nexus" | "sim-nexus" => Ok(Self::Sim),
            "real-nano-mock" | "real-mock" | "hw-dryrun" | "dryrun" => Ok(Self::RealNanoMock),
            "real-nano" | "real" | "hardware" => Ok(Self::RealNano),
            other => Err(format!(
                "Unknown --target '{other}' (expected sim|real-nano-mock|real-nano)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sim => "sim",
            Self::RealNanoMock => "real-nano-mock",
            Self::RealNano => "real-nano",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum L2ManipPrimitive {
    Place,
    Toss,
    Push,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2Obstacle {
    pub name: String,
    pub center: [f64; 2],
    pub half: [f64; 2],
    #[serde(default)]
    pub yaw_deg: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2ReceptacleSpec {
    pub name: String,
    pub center_xy: [f64; 2],
    pub size_xy: [f64; 2],
    pub height_m: f64,
    pub approach_yaw_deg: f64,
    pub front_half_depth_m: f64,
    #[serde(default = "default_dock_standoff")]
    pub dock_standoff_m: f64,
    #[serde(default = "default_reach_x")]
    pub reach_x_m: f64,
}

fn default_dock_standoff() -> f64 {
    0.365
}

fn default_reach_x() -> f64 {
    0.455
}

impl L2ReceptacleSpec {
    pub fn forward(&self) -> [f64; 2] {
        let (s, c) = self.approach_yaw_deg.to_radians().sin_cos();
        [c, s]
    }

    pub fn left(&self) -> [f64; 2] {
        let (s, c) = self.approach_yaw_deg.to_radians().sin_cos();
        [-s, c]
    }

    pub fn rim_point(&self, slot_offset_m: f64) -> [f64; 2] {
        let f = self.forward();
        let l = self.left();
        [
            self.center_xy[0] - f[0] * self.front_half_depth_m + l[0] * slot_offset_m,
            self.center_xy[1] - f[1] * self.front_half_depth_m + l[1] * slot_offset_m,
        ]
    }

    pub fn expected_gap(&self, p: [f64; 2]) -> f64 {
        let f = self.forward();
        let rim = self.rim_point(0.0);
        (rim[0] - p[0]) * f[0] + (rim[1] - p[1]) * f[1]
    }

    pub fn base_dock_xy(&self, standoff_m: f64, slot_offset_m: f64) -> [f64; 2] {
        let f = self.forward();
        let l = self.left();
        let rim = self.rim_point(slot_offset_m);
        [
            rim[0] - f[0] * standoff_m - l[0] * 0.160,
            rim[1] - f[1] * standoff_m - l[1] * 0.160,
        ]
    }
}

/// Optional online-evolvable grasp & lift policy overrides on an `L2SortRule`.
/// Allows outer RSI agents to repair physical drops/tilts online without modifying Rust code.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct L2GraspPolicy {
    /// Target grasp Z height above floor (m), safely clamped to `[0.015, 0.045]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_grasp_m: Option<f64>,
    /// Target gripper pinch angle (rad), safely clamped to `[0.24, 0.855]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinch_rad: Option<f64>,
    /// Compliant over-squeeze cap above settled `q6` encoder (rad); `Some(0.0)` disables cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compliant_delta_rad: Option<f64>,
    /// Override eye-in-hand nadir PCA short-axis alignment (`Some(false)` skips PCA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_nadir_pca: Option<bool>,
    /// Initial vertical lift delta after pinch (m), clamped to `[0.03, 0.12]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift_dz_m: Option<f64>,
    /// Curl transition steps per stage, clamped to `[35, 160]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curl_steps: Option<usize>,
}

/// Optional online-evolvable docking & release policy overrides on an `L2SortRule`.
/// Allows outer RSI agents to eliminate furniture contact or tip-hook failures online.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct L2ReleasePolicy {
    /// Override elbow-down extend posture `[j1, j2, j3, j4, j5]` (rad).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extend_joints: Option<[f64; 5]>,
    /// Override pre-open vertical release wrist `[j3, j4, j5]` (rad, executed while pinched).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_joints: Option<[f64; 3]>,
    /// Optional post-open downward tip-off wrist `[j3, j4]` (rad) to clear hooked items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_off_joints: Option<[f64; 2]>,
    /// Override navigation corridor clearance margin (m), clamped to `[0.26, 0.42]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nav_clearance_m: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2SortRule {
    pub color: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm_label: Option<String>,
    pub primitive: L2ManipPrimitive,
    pub search_hint_xy: [f64; 2],
    #[serde(default = "default_obj_dim")]
    pub obj_width_m: f64,
    #[serde(default = "default_obj_dim")]
    pub obj_height_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receptacle: Option<L2ReceptacleSpec>,
    #[serde(default)]
    pub slot_offset_m: f64,
    /// `(push_yaw_deg, push_distance_m, target_min_along_m)` for `Push`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push_params: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grasp_policy: Option<L2GraspPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_policy: Option<L2ReleasePolicy>,
}

fn default_obj_dim() -> f64 {
    0.04
}

fn default_handle_color() -> String {
    "cyan".to_owned()
}

fn default_handle_z_m() -> f64 {
    0.257
}

fn default_pull_distance_m() -> f64 {
    0.24
}

fn default_drawer_depth_m() -> f64 {
    0.42
}

/// Declarative closed-drawer opening rule executed via onboard RGB handle detection
/// (`tidybot.manip.visual_open_drawer`) before pick-and-place rules targeting that drawer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2OpenDrawerRule {
    pub drawer_name: String,
    #[serde(default = "default_handle_color")]
    pub handle_color: String,
    pub handle_hint_xy: [f64; 2],
    #[serde(default = "default_handle_z_m")]
    pub handle_z_m: f64,
    pub approach_yaw_deg: f64,
    #[serde(default = "default_pull_distance_m")]
    pub pull_distance_m: f64,
    #[serde(default = "default_drawer_depth_m")]
    pub tray_depth_m: f64,
}

/// Optional explicit step invocation when composing L2 skill nodes outside standard TidyBot rules.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "skill", rename_all = "kebab-case")]
pub enum L2SkillStep {
    SafeNav {
        goal_xy: [f64; 2],
        #[serde(default = "default_clearance")]
        clearance_m: f64,
        #[serde(default = "default_nav_speed")]
        speed_m_s: f64,
    },
    FaceHeading {
        target_yaw_deg: f64,
        #[serde(default = "default_turn_rate")]
        max_rate: f64,
    },
    VisualGrasp {
        color: String,
        search_hint_xy: [f64; 2],
        #[serde(default = "default_obj_dim")]
        obj_width_m: f64,
        #[serde(default = "default_obj_dim")]
        obj_height_m: f64,
    },
    DockPlace {
        color: String,
        receptacle: L2ReceptacleSpec,
        #[serde(default)]
        slot_offset_m: f64,
        #[serde(default = "default_obj_dim")]
        cube_width_m: f64,
    },
    DockToss {
        color: String,
        receptacle: L2ReceptacleSpec,
        #[serde(default)]
        slot_offset_m: f64,
        #[serde(default = "default_obj_dim")]
        cube_width_m: f64,
    },
    AlignPush {
        color: String,
        crate_hint_xy: [f64; 2],
        push_yaw_deg: f64,
        crate_height_m: f64,
        push_dist_m: f64,
        target_min_along_m: f64,
    },
    OpenDrawer {
        drawer_name: String,
        #[serde(default = "default_handle_color")]
        handle_color: String,
        handle_hint_xy: [f64; 2],
        #[serde(default = "default_handle_z_m")]
        handle_z_m: f64,
        approach_yaw_deg: f64,
        #[serde(default = "default_pull_distance_m")]
        pull_distance_m: f64,
    },
}

fn default_clearance() -> f64 {
    0.31
}
fn default_nav_speed() -> f64 {
    0.24
}
fn default_turn_rate() -> f64 {
    0.60
}

/// Canonical declarative L2 Plan (`plan.json`) authored directly by Codex or exported from a scenario.
/// Executed with ZERO Rust compilation by `skill_orchestrator` over real Dora 1.1.0 L2 skill nodes!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2Plan {
    #[serde(default = "default_plan_schema")]
    pub schema: String,
    pub scenario_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub instruction: String,
    #[serde(default)]
    pub perception_mode: L2PerceptionMode,
    #[serde(default)]
    pub execution_target: L2ExecutionTarget,
    #[serde(default)]
    pub obstacles: Vec<L2Obstacle>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_drawer_rules: Vec<L2OpenDrawerRule>,
    #[serde(default)]
    pub rules: Vec<L2SortRule>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<L2SkillStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bimanual_fold_rules: Vec<L2BimanualFoldRule>,
}

fn default_plan_schema() -> String {
    L2_PLAN_SCHEMA.to_owned()
}

impl L2Plan {
    /// Returns the list of L2 crystallized skill IDs composed by this plan.
    pub fn crystallized_skills_used(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut push_unique = |s: &str| {
            if !out.iter().any(|x| x == s) {
                out.push(s.to_owned());
            }
        };
        if !self.open_drawer_rules.is_empty() {
            push_unique("tidybot.manip.visual_open_drawer");
            push_unique("tidybot.nav.safe_corridor");
        }
        if !self.rules.is_empty() {
            push_unique("tidybot.policy.personalized_sort_plan");
            push_unique("tidybot.nav.safe_corridor");
        }
        for r in &self.rules {
            match r.primitive {
                L2ManipPrimitive::Place => {
                    push_unique("tidybot.manip.visual_servo_grasp");
                    push_unique("tidybot.manip.visual_dock_and_place");
                }
                L2ManipPrimitive::Toss => {
                    push_unique("tidybot.manip.visual_servo_grasp");
                    push_unique("tidybot.manip.visual_dock_and_toss");
                }
                L2ManipPrimitive::Push => {
                    push_unique("tidybot.manip.visual_align_and_push");
                }
            }
        }
        for st in &self.steps {
            match st {
                L2SkillStep::SafeNav { .. } | L2SkillStep::FaceHeading { .. } => {
                    push_unique("tidybot.nav.safe_corridor");
                }
                L2SkillStep::VisualGrasp { .. } => {
                    push_unique("tidybot.manip.visual_servo_grasp");
                }
                L2SkillStep::DockPlace { .. } => {
                    push_unique("tidybot.manip.visual_dock_and_place");
                }
                L2SkillStep::DockToss { .. } => {
                    push_unique("tidybot.manip.visual_dock_and_toss");
                }
                L2SkillStep::AlignPush { .. } => {
                    push_unique("tidybot.manip.visual_align_and_push");
                }
                L2SkillStep::OpenDrawer { .. } => {
                    push_unique("tidybot.manip.visual_open_drawer");
                    push_unique("tidybot.nav.safe_corridor");
                }
            }
        }
        if !self.bimanual_fold_rules.is_empty() {
            push_unique("tidybot.manip.bimanual_rgb_tshirt_fold");
            push_unique("tidybot.perception.onboard_rgb_garment");
        }
        out.sort();
        out
    }
}

/// Static anti-cheat & safety audit for declarative L2 `plan.json` before launching Dora.
pub fn audit_l2_plan(plan: &L2Plan) -> Vec<String> {
    let mut issues = Vec::new();
    if plan.schema != L2_PLAN_SCHEMA {
        issues.push(format!(
            "Unsupported L2 plan schema '{}' (expected '{L2_PLAN_SCHEMA}')",
            plan.schema
        ));
    }
    if plan.open_drawer_rules.is_empty()
        && plan.rules.is_empty()
        && plan.steps.is_empty()
        && plan.bimanual_fold_rules.is_empty()
    {
        issues.push(
            "L2 plan must contain at least one `open_drawer_rules`, `rules`, `steps`, or `bimanual_fold_rules` entry"
                .to_owned(),
        );
    }
    // Audit all executable fields (never false-positive on safety-reminder prose inside `instruction`).
    let exec_payload = json!({
        "scenario_id": &plan.scenario_id,
        "title": &plan.title,
        "obstacles": &plan.obstacles,
        "open_drawer_rules": &plan.open_drawer_rules,
        "rules": &plan.rules,
        "steps": &plan.steps,
        "bimanual_fold_rules": &plan.bimanual_fold_rules,
    });
    if let Ok(serialized) = serde_json::to_string(&exec_payload) {
        for forbidden in ["/debug/", "/vision/detect", "debug_eval", "debug_judge", "127.0.0.1", "localhost"] {
            if serialized.contains(forbidden) {
                issues.push(format!("Forbidden anti-cheat token '{forbidden}' in L2 plan"));
            }
        }
    }
    for (idx, br) in plan.bimanual_fold_rules.iter().enumerate() {
        if br.garment_name.trim().is_empty() || br.color_hex.trim().is_empty() {
            issues.push(format!("Bimanual fold rule #{idx} missing garment_name or color_hex"));
        } else if let Err(e) = crate::bimanual_fold::parse_hex_color(&br.color_hex) {
            issues.push(format!(
                "Bimanual fold rule #{idx} ('{}') invalid color_hex: {e}",
                br.garment_name
            ));
        }
        if !br.mat_top_z_m.is_finite() || !(0.05..=1.20).contains(&br.mat_top_z_m) {
            issues.push(format!(
                "Bimanual fold rule #{idx} ('{}') mat_top_z_m={:.3} outside safe workbench height [0.05, 1.20]",
                br.garment_name, br.mat_top_z_m
            ));
        }
        if !br.policy.side_cuff_target_y_off_m.is_finite()
            || br.policy.side_cuff_target_y_off_m.abs() > 0.12
            || !br.policy.side_hem_target_y_off_m.is_finite()
            || br.policy.side_hem_target_y_off_m.abs() > 0.12
        {
            issues.push(format!(
                "Bimanual fold rule #{idx} ('{}') side fold target offset out of safe bounds [-0.12, 0.12]",
                br.garment_name
            ));
        }
        if !br.search_hint_xy[0].is_finite()
            || !br.search_hint_xy[1].is_finite()
            || br.search_hint_xy[0].abs() > 2.5
            || br.search_hint_xy[1].abs() > 2.5
        {
            issues.push(format!("Bimanual fold rule #{idx} ('{}') search_hint_xy out of bounds", br.garment_name));
        }
        if !br.clean_slot_y_m.is_finite() || !(-1.30..=-0.20).contains(&br.clean_slot_y_m) {
            issues.push(format!("Bimanual fold rule #{idx} ('{}') clean_slot_y_m={:.3} outside clean zone [-1.30, -0.20]", br.garment_name, br.clean_slot_y_m));
        }
    }
    for o in &plan.obstacles {
        if !o.center[0].is_finite()
            || !o.center[1].is_finite()
            || !o.half[0].is_finite()
            || !o.half[1].is_finite()
            || o.half[0] <= 0.0
            || o.half[1] <= 0.0
        {
            issues.push(format!("Invalid obstacle geometry for '{}'", o.name));
        }
    }
    for (idx, dr) in plan.open_drawer_rules.iter().enumerate() {
        if dr.drawer_name.trim().is_empty() || dr.handle_color.trim().is_empty() {
            issues.push(format!("OpenDrawer rule #{idx} missing drawer_name or handle_color"));
        }
        if !dr.handle_hint_xy[0].is_finite()
            || !dr.handle_hint_xy[1].is_finite()
            || dr.handle_hint_xy[0].abs() > 3.0
            || dr.handle_hint_xy[1].abs() > 3.0
        {
            issues.push(format!("OpenDrawer rule #{idx} ('{}') handle_hint_xy out of bounds", dr.drawer_name));
        }
        if !dr.handle_z_m.is_finite() || !(0.10..=0.55).contains(&dr.handle_z_m) {
            issues.push(format!(
                "OpenDrawer rule #{idx} ('{}') handle_z_m={:.3} outside safe range [0.10, 0.55]",
                dr.drawer_name, dr.handle_z_m
            ));
        }
        if !dr.pull_distance_m.is_finite() || !(0.10..=0.35).contains(&dr.pull_distance_m) {
            issues.push(format!(
                "OpenDrawer rule #{idx} ('{}') pull_distance_m={:.3} outside safe range [0.10, 0.35]",
                dr.drawer_name, dr.pull_distance_m
            ));
        }
    }
    for (idx, r) in plan.rules.iter().enumerate() {
        if !r.search_hint_xy[0].is_finite()
            || !r.search_hint_xy[1].is_finite()
            || r.search_hint_xy[0].abs() > 3.0
            || r.search_hint_xy[1].abs() > 3.0
        {
            issues.push(format!("Rule #{idx} ('{}') search_hint_xy out of arena bounds", r.color));
        }
        match r.primitive {
            L2ManipPrimitive::Place | L2ManipPrimitive::Toss => {
                if !r.obj_width_m.is_finite() || r.obj_width_m < 0.012 || r.obj_width_m > 0.058 {
                    issues.push(format!(
                        "Rule #{idx} ('{}') invalid grasp obj_width_m={:.3} (must be narrow grasp axis min(dx,dy) in 0.012..=0.058m, or 0.026..=0.036m for soft_cloth central fold collider — NEVER the long length dx)",
                        r.color, r.obj_width_m
                    ));
                }
                match &r.receptacle {
                    None => issues.push(format!("Rule #{idx} ('{}') missing receptacle", r.color)),
                    Some(rec) => {
                        if rec.dock_standoff_m < 0.34 {
                            issues.push(format!(
                                "Rule #{idx} ('{}') unsafe dock_standoff_m={:.3} < 0.34m",
                                r.color, rec.dock_standoff_m
                            ));
                        }
                        if rec.height_m <= 0.05 || rec.height_m > 0.54 {
                            issues.push(format!(
                                "Rule #{idx} ('{}') invalid/unreachable receptacle height_m={:.3} (must be in 0.05..=0.54m; for bookshelf/sofa/chair/drawer use the reachable middle shelf, seat cushion, or open tray height, NOT roof/backrest)",
                                r.color, rec.height_m
                            ));
                        }
                    }
                }
            }
            L2ManipPrimitive::Push => {
                if r.push_params.is_none() {
                    issues.push(format!("Push rule #{idx} ('{}') missing push_params", r.color));
                }
            }
        }
    }
    issues
}

/// Maps an object hex color (`#EE221C` etc.) or name to Nano's canonical onboard RGB color tag.
pub fn canonical_color_from_object(obj: &Value) -> String {
    let hex = obj["color"].as_str().unwrap_or("").trim().trim_start_matches('#');
    if hex.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&hex[0..2], 16),
            u8::from_str_radix(&hex[2..4], 16),
            u8::from_str_radix(&hex[4..6], 16),
        ) {
            if r > 170 && g < 90 && b < 90 {
                return "red".to_owned();
            }
            if g > 150 && r < 95 && b < 95 {
                return "green".to_owned();
            }
            if b > 170 && r < 95 && g < 120 {
                return "blue".to_owned();
            }
            if r > 190 && g > 160 && b < 90 {
                return "yellow".to_owned();
            }
            if g > 150 && b > 170 && r < 90 {
                return "cyan".to_owned();
            }
            if r > 150 && b > 150 && g < 90 {
                return "purple".to_owned();
            }
        }
    }
    let name = obj["name"].as_str().unwrap_or("").to_ascii_lowercase();
    for c in ["red", "green", "blue", "yellow", "cyan", "purple"] {
        if name.contains(c) {
            return c.to_owned();
        }
    }
    "red".to_owned()
}

/// Chooses the room-interior-facing cardinal approach heading for a static receptacle.
fn infer_approach_yaw_and_depth(pos: [f64; 2], dims: [f64; 3]) -> (f64, f64) {
    if pos[1].abs() >= pos[0].abs() {
        if pos[1] >= 0.0 {
            (90.0, dims[1] * 0.5) // north wall receptacle: approach facing +Y
        } else {
            (-90.0, dims[1] * 0.5) // south wall receptacle: approach facing -Y
        }
    } else if pos[0] >= 0.0 {
        (0.0, dims[0] * 0.5) // east wall receptacle: approach facing +X
    } else {
        (180.0, dims[0] * 0.5) // west wall receptacle: approach facing -X
    }
}

/// Deterministically compiles a TidyBot / AISLE scenario JSON into a declarative L2 `plan.json`
/// (`dorobot.l2.plan/1`) ready for zero-compile execution on the L2 Dora 1.1.0 graph!
pub fn compile_scenario_to_l2_plan(
    scenario: &Value,
    perception_mode: L2PerceptionMode,
    execution_target: L2ExecutionTarget,
) -> Result<L2Plan, String> {
    let sid = scenario["id"].as_str().unwrap_or("scenario").to_owned();
    let title = scenario["title"].as_str().unwrap_or(&sid).to_owned();
    let instruction = scenario["instruction"].as_str().unwrap_or("").to_owned();
    let objects = scenario["scene"]["objects"]
        .as_array()
        .ok_or_else(|| format!("Scenario '{sid}' missing scene.objects"))?;

    let mut obstacles = Vec::new();
    let mut by_name: BTreeMap<String, &Value> = BTreeMap::new();
    for o in objects {
        let name = o["name"].as_str().unwrap_or("").to_owned();
        by_name.insert(name.clone(), o);
        if !o["movable"].as_bool().unwrap_or(false) {
            let px = o["position_m"][0].as_f64().unwrap_or(0.0);
            let py = o["position_m"][1].as_f64().unwrap_or(0.0);
            let dx = o["dimensions_m"][0].as_f64().unwrap_or(0.2);
            let dy = o["dimensions_m"][1].as_f64().unwrap_or(0.2);
            let yaw = o["yaw_deg"].as_f64().unwrap_or(0.0);
            obstacles.push(L2Obstacle {
                name,
                center: [px, py],
                half: [dx * 0.5, dy * 0.5],
                yaw_deg: yaw,
            });
        }
    }

    let predicates = scenario["judge_predicates"]
        .as_array()
        .or_else(|| scenario["judge"]["predicates"].as_array());
    let mut open_drawer_rules: Vec<L2OpenDrawerRule> = Vec::new();
    let mut rules: Vec<L2SortRule> = Vec::new();
    let mut rec_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut untouched_objects: Vec<String> = Vec::new();

    if let Some(preds) = predicates {
        // First pass: count how many items share each receptacle, collect untouched objects,
        // and detect any closed sliding plastic drawer that must be opened first.
        for p in preds {
            let ptype = p["type"].as_str().unwrap_or("");
            if ptype == "object_on_surface" {
                if let Some(surf) = p["surface"].as_str() {
                    *rec_counts.entry(surf.to_owned()).or_insert(0) += 1;
                }
            } else if ptype == "object_untouched" {
                if let Some(obj) = p["object"].as_str() {
                    untouched_objects.push(obj.to_owned());
                }
            } else if ptype == "object_moved_by" {
                if let Some(obj_name) = p["object"].as_str() {
                    if let Some(o) = by_name.get(obj_name) {
                        let aid = o["asset_id"].as_str().unwrap_or("").to_ascii_lowercase();
                        if aid == "plastic_drawer_tray"
                            || (o["movable"].as_bool().unwrap_or(false)
                                && obj_name.to_ascii_lowercase().contains("drawer"))
                        {
                            let px = o["position_m"][0].as_f64().unwrap_or(0.0);
                            let py = o["position_m"][1].as_f64().unwrap_or(0.0);
                            let pz = o["position_m"][2].as_f64().unwrap_or(0.172);
                            let dx = o["dimensions_m"][0].as_f64().unwrap_or(0.42);
                            let dz = o["dimensions_m"][2].as_f64().unwrap_or(0.146);
                            let yaw_deg = o["yaw_deg"].as_f64().unwrap_or(180.0);
                            let (sy, cy) = yaw_deg.to_radians().sin_cos();
                            let min_dist = p["min_distance_m"].as_f64().unwrap_or(0.18);
                            let pull_dist = (min_dist + 0.06).clamp(0.18, 0.27);
                            let approach_yaw = ((yaw_deg + 180.0) + 180.0).rem_euclid(360.0) - 180.0;
                            open_drawer_rules.push(L2OpenDrawerRule {
                                drawer_name: obj_name.to_owned(),
                                handle_color: "cyan".to_owned(),
                                handle_hint_xy: [
                                    px + cy * (dx * 0.5 + 0.080),
                                    py + sy * (dx * 0.5 + 0.080),
                                ],
                                handle_z_m: pz + dz * 0.58,
                                approach_yaw_deg: approach_yaw,
                                pull_distance_m: pull_dist,
                                tray_depth_m: dx,
                            });
                        }
                    }
                }
            }
        }
        // Protect untouched movable objects (e.g. Pet Toy) as static transit obstacles.
        for uname in &untouched_objects {
            if let Some(o) = by_name.get(uname) {
                obstacles.push(L2Obstacle {
                    name: uname.clone(),
                    center: [
                        o["position_m"][0].as_f64().unwrap_or(0.0),
                        o["position_m"][1].as_f64().unwrap_or(0.0),
                    ],
                    half: [0.07, 0.07],
                    yaw_deg: 0.0,
                });
            }
        }

        let mut rec_seen: BTreeMap<String, usize> = BTreeMap::new();
        let instr_lc = instruction.to_ascii_lowercase();
        for p in preds {
            let ptype = p["type"].as_str().unwrap_or("");
            if ptype == "object_on_surface" {
                let Some(obj_name) = p["object"].as_str() else { continue };
                let Some(surf_name) = p["surface"].as_str() else { continue };
                let (Some(obj), Some(surf)) = (by_name.get(obj_name), by_name.get(surf_name)) else {
                    continue;
                };
                let color = canonical_color_from_object(obj);
                let hint = [
                    obj["position_m"][0].as_f64().unwrap_or(0.0),
                    obj["position_m"][1].as_f64().unwrap_or(0.0),
                ];
                let dx = obj["dimensions_m"][0].as_f64().unwrap_or(0.04);
                let dy = obj["dimensions_m"][1].as_f64().unwrap_or(dx);
                let dz = obj["dimensions_m"][2].as_f64().unwrap_or(0.04);
                let obj_shape = obj["shape"].as_str().unwrap_or("box").to_ascii_lowercase();
                let (obj_w, obj_h) = if obj_shape == "soft_cloth" {
                    // Match `sim_server.rs` central grasped cloth fold collider verbatim:
                    // `patch_d = max(d/grid * 0.86, 0.014)`, `this_d = min(patch_d * 0.78, 0.036)`,
                    // `center_dz = clamp(dz*2, 0.024, 0.030)`. Use `min(center_dx, center_dy, center_dz)`
                    // (`~0.024m`) so encoder-adaptive `q6_settled+0.16` / `q6_mid+0.14` never over-squeezes
                    // on the floor yet still follows through cleanly if hanging cloth rolls onto its 24mm
                    // thickness axis during CUP-G carry & docking!
                    let cols = obj["cloth_grid"][0].as_f64().unwrap_or(3.0).clamp(2.0, 4.0);
                    let rows = obj["cloth_grid"][1].as_f64().unwrap_or(3.0).clamp(2.0, 4.0);
                    let patch_dx = (dx / cols * 0.86).max(0.014);
                    let patch_dy = (dy / rows * 0.86).max(0.014);
                    let center_dx = (patch_dx * 0.78).min(0.036);
                    let center_dy = (patch_dy * 0.78).min(0.036);
                    let center_dz = (dz * 2.0).clamp(0.024, 0.030);
                    (center_dx.min(center_dy).min(center_dz).clamp(0.016, 0.036), center_dz)
                } else {
                    // Always grasp across the narrowest horizontal axis for Adora Nano's parallel jaw.
                    (dx.min(dy).clamp(0.018, 0.056), dz.clamp(0.018, 0.095))
                };
                let s_pos = [
                    surf["position_m"][0].as_f64().unwrap_or(0.0),
                    surf["position_m"][1].as_f64().unwrap_or(0.0),
                ];
                let s_pos_z = surf["position_m"][2].as_f64().unwrap_or(0.0);
                let s_dims = [
                    surf["dimensions_m"][0].as_f64().unwrap_or(0.5),
                    surf["dimensions_m"][1].as_f64().unwrap_or(0.5),
                    surf["dimensions_m"][2].as_f64().unwrap_or(0.35),
                ];
                let surf_aid = surf["asset_id"].as_str().unwrap_or("").to_ascii_lowercase();
                let is_plastic_drawer = surf_aid == "plastic_drawer_tray";
                let (approach_yaw_deg, front_half_depth_m) = if is_plastic_drawer {
                    let yaw_deg = surf["yaw_deg"].as_f64().unwrap_or(180.0);
                    let app = ((yaw_deg + 180.0) + 180.0).rem_euclid(360.0) - 180.0;
                    (app, s_dims[0] * 0.5)
                } else {
                    infer_approach_yaw_and_depth(s_pos, s_dims)
                };

                // For compound multi-height furniture, place onto the seat cushion / open shelf /
                // pulled-open drawer tray rather than the top of the backrest.
                let surface_z = match surf_aid.as_str() {
                    "sofa" => s_dims[2] * 0.52,
                    "bedroom_chair" => s_dims[2] * 0.50,
                    "bookshelf" => s_dims[2] * 0.52,
                    "wooden_drawer" => s_dims[2] * 0.85,
                    "plastic_drawer_tray" => s_pos_z + s_dims[2],
                    _ => s_dims[2],
                };
                let rec_center_xy = if is_plastic_drawer {
                    if let Some(dr) = open_drawer_rules.iter().find(|d| d.drawer_name == surf_name) {
                        let (sy, cy) = surf["yaw_deg"].as_f64().unwrap_or(180.0).to_radians().sin_cos();
                        [
                            s_pos[0] + cy * dr.pull_distance_m,
                            s_pos[1] + sy * dr.pull_distance_m,
                        ]
                    } else {
                        s_pos
                    }
                } else {
                    s_pos
                };

                // Infer Toss vs Place from instruction/receptacle semantics.
                let surf_lc = surf_name.to_ascii_lowercase();
                let obj_lc = obj_name.to_ascii_lowercase();
                let surf_is_hollow = surf["shape"].as_str().unwrap_or("").eq_ignore_ascii_case("hollow_bin");
                let mentions_toss_for_item = instr_lc.contains("**toss**")
                    && (instr_lc.contains(&format!("toss** `{obj_lc}`"))
                        || instr_lc.contains(&format!("toss `{obj_lc}`"))
                        || surf_lc.contains("bin")
                        || surf_lc.contains("trash")
                        || surf_lc.contains("storage box")
                        || surf_lc.contains("toy box"));
                let primitive = if (mentions_toss_for_item || is_plastic_drawer || surf_is_hollow)
                    && surface_z <= 0.36
                {
                    L2ManipPrimitive::Toss
                } else {
                    L2ManipPrimitive::Place
                };

                let total_on_rec = *rec_counts.get(surf_name).unwrap_or(&1);
                let idx_on_rec = *rec_seen.entry(surf_name.to_owned()).or_insert(0);
                *rec_seen.get_mut(surf_name).unwrap() += 1;
                let slot_offset_m = if total_on_rec <= 1 {
                    0.0
                } else {
                    let span = if s_dims[0].max(s_dims[1]) >= 0.60 { 0.12 } else { 0.10 };
                    let frac = (idx_on_rec as f64) / ((total_on_rec - 1) as f64);
                    span * (1.0 - 2.0 * frac)
                };

                rules.push(L2SortRule {
                    color,
                    vlm_label: Some(obj_name.to_owned()),
                    primitive,
                    search_hint_xy: hint,
                    obj_width_m: obj_w,
                    obj_height_m: obj_h,
                    receptacle: Some(L2ReceptacleSpec {
                        name: surf_name.to_owned(),
                        center_xy: rec_center_xy,
                        size_xy: [s_dims[0], s_dims[1]],
                        height_m: surface_z,
                        approach_yaw_deg,
                        front_half_depth_m,
                        dock_standoff_m: if is_plastic_drawer {
                            0.388
                        } else if surface_z >= 0.415 {
                            0.382
                        } else {
                            0.365
                        },
                        reach_x_m: if primitive == L2ManipPrimitive::Toss {
                            0.460
                        } else {
                            0.455
                        },
                    }),
                    slot_offset_m,
                    push_params: None,
                    grasp_policy: None,
                    release_policy: None,
                });
            } else if ptype == "object_in_region" || ptype == "object_in_zone" {
                let pname_lc = p["name"].as_str().unwrap_or("").to_ascii_lowercase();
                if pname_lc.contains("untouched") || pname_lc.contains("stay") {
                    continue;
                }
                let Some(obj_name) = p["object"].as_str() else { continue };
                let Some(obj) = by_name.get(obj_name) else { continue };
                let color = canonical_color_from_object(obj);
                let hint = [
                    obj["position_m"][0].as_f64().unwrap_or(0.0),
                    obj["position_m"][1].as_f64().unwrap_or(0.0),
                ];
                let min_x = p["x_min"]
                    .as_f64()
                    .or_else(|| p["min_x"].as_f64())
                    .or_else(|| p["x_range"][0].as_f64());
                let max_x = p["x_max"]
                    .as_f64()
                    .or_else(|| p["max_x"].as_f64())
                    .or_else(|| p["x_range"][1].as_f64());
                let min_y = p["y_min"]
                    .as_f64()
                    .or_else(|| p["min_y"].as_f64())
                    .or_else(|| p["y_range"][0].as_f64());
                let max_y = p["y_max"]
                    .as_f64()
                    .or_else(|| p["max_y"].as_f64())
                    .or_else(|| p["y_range"][1].as_f64());
                // Skip stay-put / distractor zones where the object already starts inside the box.
                let already_in_x = min_x.is_none_or(|lo| hint[0] >= lo)
                    && max_x.is_none_or(|hi| hint[0] <= hi);
                let already_in_y = min_y.is_none_or(|lo| hint[1] >= lo)
                    && max_y.is_none_or(|hi| hint[1] <= hi);
                if (min_x.is_some() || max_x.is_some())
                    && (min_y.is_some() || max_y.is_some())
                    && already_in_x
                    && already_in_y
                {
                    continue;
                }
                let obj_w = obj["dimensions_m"][0].as_f64().unwrap_or(0.11);
                let obj_h = obj["dimensions_m"][2].as_f64().unwrap_or(0.10);
                let (push_yaw, target_along, push_dist) = if let Some(lo) = min_x.filter(|&lo| hint[0] < lo) {
                    (0.0, lo + 0.08, ((lo + 0.16) - hint[0]).clamp(0.30, 0.85))
                } else if let Some(hi) = max_x.filter(|&hi| hint[0] > hi) {
                    (180.0, -(hi - 0.08), (hint[0] - (hi - 0.16)).clamp(0.30, 0.85))
                } else if let Some(lo) = min_y.filter(|&lo| hint[1] < lo) {
                    (90.0, lo + 0.08, ((lo + 0.16) - hint[1]).clamp(0.30, 0.85))
                } else if let Some(hi) = max_y.filter(|&hi| hint[1] > hi) {
                    (-90.0, -(hi - 0.08), (hint[1] - (hi - 0.16)).clamp(0.30, 0.85))
                } else {
                    (0.0, hint[0] + 0.45, 0.55)
                };
                rules.push(L2SortRule {
                    color,
                    vlm_label: Some(obj_name.to_owned()),
                    primitive: L2ManipPrimitive::Push,
                    search_hint_xy: hint,
                    obj_width_m: obj_w,
                    obj_height_m: obj_h,
                    receptacle: None,
                    slot_offset_m: 0.0,
                    push_params: Some([push_yaw, push_dist, target_along]),
                    grasp_policy: None,
                    release_policy: None,
                });
            }
        }
    }

    let mut bimanual_fold_rules = Vec::new();
    let check_list = scenario["judge_predicates"]
        .as_array()
        .or_else(|| scenario["judge_checks"].as_array());
    if let Some(checks) = check_list {
        let mut cloth_objs: Vec<String> = Vec::new();
        for p in checks {
            if p["type"].as_str() == Some("cloth_folded") {
                if let Some(name) = p["object"].as_str() {
                    if !cloth_objs.iter().any(|x| x == name) {
                        cloth_objs.push(name.to_owned());
                    }
                }
            }
        }
        if !cloth_objs.is_empty() {
            // Find workbench top_z (default 0.260 m) and clean zone Y range
            let mat_top_z = by_name
                .values()
                .find(|o| o["id"].as_str() == Some("folding_workbench"))
                .and_then(|o| {
                    let base_z = o["position_m"][2].as_f64().unwrap_or(0.0);
                    o["dimensions_m"][2].as_f64().map(|h| base_z + h)
                })
                .unwrap_or(MAT_TOP_Z_DEFAULT);
            let n_garments = cloth_objs.len();
            // Assign farthest clean-zone slot first (-1.04 -> -0.68 -> -0.34) so later carries never clip earlier folded squares!
            for (gi, gname) in cloth_objs.iter().enumerate() {
                let Some(obj) = by_name.get(gname.as_str()) else { continue };
                let color_hex = obj["color"].as_str().unwrap_or("#38BDF8").to_owned();
                let hint = [
                    obj["position_m"][0].as_f64().unwrap_or(0.415),
                    obj["position_m"][1].as_f64().unwrap_or(0.50),
                ];
                let clean_slot_y = if n_garments == 1 {
                    -0.78
                } else {
                    let lo = -1.04_f64;
                    let hi = -0.36_f64;
                    let frac = gi as f64 / (n_garments - 1) as f64;
                    lo + (hi - lo) * frac
                };
                bimanual_fold_rules.push(L2BimanualFoldRule {
                    garment_name: gname.clone(),
                    color_hex,
                    search_hint_xy: hint,
                    clean_slot_y_m: clean_slot_y,
                    mat_top_z_m: mat_top_z,
                    policy: L2BimanualFoldPolicy::default(),
                });
            }
        }
    }

    if open_drawer_rules.is_empty() && rules.is_empty() && bimanual_fold_rules.is_empty() {
        return Err(format!(
            "Scenario '{sid}' has no object_on_surface/object_in_region/cloth_folded predicates for deterministic L2 plan (author a custom steps plan instead)"
        ));
    }

    Ok(L2Plan {
        schema: L2_PLAN_SCHEMA.to_owned(),
        scenario_id: sid,
        title,
        instruction,
        perception_mode,
        execution_target,
        obstacles,
        open_drawer_rules,
        rules,
        steps: Vec::new(),
        bimanual_fold_rules,
    })
}

/// Configuration for rendering a complete multi-node L2 Dora 1.1.0 `dataflow_l2.yml`.
#[derive(Clone, Debug)]
pub struct L2DataflowConfig {
    pub dora_node_bin: PathBuf,
    pub plan_path: PathBuf,
    pub arena_url: String,
    pub perception_mode: L2PerceptionMode,
    pub execution_target: L2ExecutionTarget,
    /// Optional path to a local `dorobot-org/dorobot` checkout for live VLM / real Nano arm nodes.
    pub dorobot_repo: Option<PathBuf>,
    pub python_bin: String,
    pub vlm_manifest: String,
    pub vlm_log_dir: PathBuf,
    pub default_instruction: String,
    /// Serial port for physical Adora Nano Feetech base (`--target real-nano` only).
    pub base_port: Option<String>,
    /// Serial port for physical Adora Nano left/right arm (`--target real-nano` only).
    pub left_arm_port: Option<String>,
    pub right_arm_port: Option<String>,
    /// Optional 0-based rule index for fast single-rule preflight (`L2_ONLY_RULE_INDEX`).
    pub only_rule_index: Option<usize>,
}

/// Writes the full composable L2 Dora 1.1.0 Arrow IPC dataflow (`dataflow_l2.yml`):
///   - Tier 4: `skill_orchestrator` (zero-compile declarative `plan.json` runner)
///   - Tier 3: 5 independent L2 skill nodes (`skill_safe_nav`, `skill_visual_grasp`,
///             `skill_dock_place`, `skill_dock_toss`, `skill_align_push`)
///   - Tier 2: `perception_node` (+ optional `vlm_node` from `dorobot`), `nav_node`, `manip_node`
///   - Tier 1: `pose_tree_node` (`dorobot-org/dora-pose-tree`), `arena_node` OR
///             `real_nano_adapter` + `feetech_base_driver` (+ optional `nano_robot_gate` + `nano_left_arm`)
pub fn write_l2_dataflow_yaml(out_path: &Path, cfg: &L2DataflowConfig) -> io::Result<()> {
    let bin = cfg.dora_node_bin.display();
    let plan = cfg.plan_path.display();
    let perc_mode = cfg.perception_mode.as_str();
    let esc_instr = cfg.default_instruction.replace('"', "'");

    let mut yaml = String::from("# AISLE Studio L2 Composable Dora 1.1.0 Skill Dataflow\n# Reuses: dorobot-org/dora-pose-tree + dorobot/dora_vlm_node + dorobot-studio/Feetech & dorobot/robot_gate\nnodes:\n");

    // ---- Tier 1A: Execution Target (Metal Nexus Sim vs Real Nano Hardware Stack) ----
    match cfg.execution_target {
        L2ExecutionTarget::Sim => {
            yaml.push_str(&format!(
                r#"  - id: arena_node
    path: {bin}
    args: --role arena
    env:
      ARENA_URL: "{arena}"
      DORA_ATOMIC_GRAPH: "1"
    inputs:
      nav_arena_req: nav_node/nav_arena_req
      manip_arena_req: manip_node/manip_arena_req
    outputs:
      - nav_arena_res
      - manip_arena_res

"#,
                arena = cfg.arena_url
            ));
        }
        L2ExecutionTarget::RealNanoMock | L2ExecutionTarget::RealNano => {
            let mock_flag = if cfg.execution_target == L2ExecutionTarget::RealNanoMock {
                "1"
            } else {
                "0"
            };
            let base_port = cfg.base_port.as_deref().unwrap_or("");
            let use_dorobot_arms = cfg.execution_target == L2ExecutionTarget::RealNano
                && cfg.dorobot_repo.is_some()
                && cfg.left_arm_port.is_some();

            yaml.push_str(&format!(
                r#"  - id: feetech_base_driver
    path: {bin}
    args: --role feetech-base
    env:
      FEETECH_MOCK: "{mock_flag}"
      FEETECH_PORT: "{base_port}"
    inputs:
      base_cmd: arena_node/base_cmd
    outputs:
      - base_status

  - id: arena_node
    path: {bin}
    args: --role real-nano-adapter
    env:
      REAL_NANO_MOCK: "{mock_flag}"
      ARENA_URL: "{arena}"
      DORA_ATOMIC_GRAPH: "1"
    inputs:
      nav_arena_req: nav_node/nav_arena_req
      manip_arena_req: manip_node/manip_arena_req
      base_status: feetech_base_driver/base_status
    outputs:
      - nav_arena_res
      - manip_arena_res
      - base_cmd
      - left_arm_action_raw
      - right_arm_action

"#,
                arena = cfg.arena_url
            ));

            if use_dorobot_arms {
                if let (Some(repo), Some(lport)) = (&cfg.dorobot_repo, &cfg.left_arm_port) {
                    yaml.push_str(&render_real_nano_arm_nodes_yaml(
                        &cfg.python_bin,
                        repo,
                        lport,
                        cfg.right_arm_port.as_deref(),
                    ));
                    yaml.push('\n');
                }
            }
        }
    }

    // ---- Tier 1B: REUSE #1 `pose_tree_node` (`dorobot-org/dora-pose-tree`) ----
    yaml.push_str(&format!(
        r#"  - id: pose_tree_node
    path: {bin}
    args: --role pose-tree
    env:
      DORA_REQ_PORTS: "req_perception,req_grasp,req_place,req_toss,req_push,req_bimanual_fold,req_orchestrator"
    inputs:
      req_perception: perception_node/pose_req
      req_grasp: skill_visual_grasp/pose_req
      req_place: skill_dock_place/pose_req
      req_toss: skill_dock_toss/pose_req
      req_push: skill_align_push/pose_req
      req_bimanual_fold: skill_bimanual_fold/pose_req
      req_orchestrator: skill_orchestrator/pose_req
    outputs:
      - res_perception
      - res_grasp
      - res_place
      - res_toss
      - res_push
      - res_bimanual_fold
      - res_orchestrator
      - dpt1_tf

"#
    ));

    // ---- Tier 2A: `perception_node` (+ optional REUSE #2 `dorobot` `vlm_node`) ----
    let vlm_inputs = if cfg.perception_mode == L2PerceptionMode::VlmDorobot {
        "      vlm_scene_understanding: vlm_node/scene_understanding\n      vlm_node_status: vlm_node/node_status\n      vlm_error_event: vlm_node/error_event\n"
    } else {
        ""
    };
    let vlm_outputs = if cfg.perception_mode == L2PerceptionMode::VlmDorobot {
        "      - vlm_image\n      - vlm_instruction\n      - vlm_control_cmd\n"
    } else {
        ""
    };
    yaml.push_str(&format!(
        r#"  - id: perception_node
    path: {bin}
    args: --role perception
    env:
      ARENA_URL: "{arena}"
      PERCEPTION_MODE: "{perc_mode}"
      VLM_INSTRUCTION: "{esc_instr}"
      DORA_USE_POSE_TREE: "1"
      DORA_REQ_PORTS: "req_orchestrator,req_safe_nav,req_grasp,req_place,req_toss,req_push,req_bimanual_fold"
    inputs:
      req_orchestrator: skill_orchestrator/perceive_req
      req_safe_nav: skill_safe_nav/perceive_req
      req_grasp: skill_visual_grasp/perceive_req
      req_place: skill_dock_place/perceive_req
      req_toss: skill_dock_toss/perceive_req
      req_push: skill_align_push/perceive_req
      req_bimanual_fold: skill_bimanual_fold/perceive_req
      pose_res: pose_tree_node/res_perception
{vlm_inputs}    outputs:
      - res_orchestrator
      - res_safe_nav
      - res_grasp
      - res_place
      - res_toss
      - res_push
      - res_bimanual_fold
      - pose_req
{vlm_outputs}
"#,
        arena = cfg.arena_url
    ));

    if cfg.perception_mode == L2PerceptionMode::VlmDorobot {
        let repo = cfg
            .dorobot_repo
            .as_deref()
            .unwrap_or_else(|| Path::new("../dorobot"));
        let manifest = if cfg.vlm_manifest.is_empty() {
            DEFAULT_VLM_MANIFEST_REL
        } else {
            &cfg.vlm_manifest
        };
        yaml.push_str(&render_dorobot_vlm_node_yaml(
            &cfg.python_bin,
            repo,
            manifest,
            &cfg.vlm_log_dir,
            &cfg.default_instruction,
        ));
        yaml.push('\n');
    }

    // ---- Tier 2B: `nav_node` & `manip_node` (multi-client Arrow IPC) ----
    yaml.push_str(&format!(
        r#"  - id: nav_node
    path: {bin}
    args: --role nav
    env:
      DORA_REQ_PORTS: "req_orchestrator,req_safe_nav,req_grasp,req_place,req_toss,req_push,req_bimanual_fold"
    inputs:
      req_orchestrator: skill_orchestrator/nav_req
      req_safe_nav: skill_safe_nav/nav_req
      req_grasp: skill_visual_grasp/nav_req
      req_place: skill_dock_place/nav_req
      req_toss: skill_dock_toss/nav_req
      req_push: skill_align_push/nav_req
      req_bimanual_fold: skill_bimanual_fold/nav_req
      nav_arena_res: arena_node/nav_arena_res
    outputs:
      - nav_arena_req
      - res_orchestrator
      - res_safe_nav
      - res_grasp
      - res_place
      - res_toss
      - res_push
      - res_bimanual_fold

  - id: manip_node
    path: {bin}
    args: --role manip
    env:
      DORA_REQ_PORTS: "req_orchestrator,req_grasp,req_place,req_toss,req_push,req_bimanual_fold"
    inputs:
      req_orchestrator: skill_orchestrator/manip_req
      req_grasp: skill_visual_grasp/manip_req
      req_place: skill_dock_place/manip_req
      req_toss: skill_dock_toss/manip_req
      req_push: skill_align_push/manip_req
      req_bimanual_fold: skill_bimanual_fold/manip_req
      manip_arena_res: arena_node/manip_arena_res
    outputs:
      - manip_arena_req
      - res_orchestrator
      - res_grasp
      - res_place
      - res_toss
      - res_push
      - res_bimanual_fold

"#
    ));

    // ---- Tier 3: 5 Independent Gate-Verified L2 Composable Skill Nodes ----
    yaml.push_str(&format!(
        r#"  - id: skill_safe_nav
    path: {bin}
    args: --role skill-safe-nav
    inputs:
      skill_req: skill_orchestrator/safe_nav_req
      perceive_res: perception_node/res_safe_nav
      nav_res: nav_node/res_safe_nav
    outputs:
      - skill_res
      - perceive_req
      - nav_req

  - id: skill_visual_grasp
    path: {bin}
    args: --role skill-visual-grasp
    inputs:
      skill_req: skill_orchestrator/grasp_req
      perceive_res: perception_node/res_grasp
      nav_res: nav_node/res_grasp
      manip_res: manip_node/res_grasp
      pose_res: pose_tree_node/res_grasp
    outputs:
      - skill_res
      - perceive_req
      - nav_req
      - manip_req
      - pose_req

  - id: skill_dock_place
    path: {bin}
    args: --role skill-dock-place
    inputs:
      skill_req: skill_orchestrator/place_req
      perceive_res: perception_node/res_place
      nav_res: nav_node/res_place
      manip_res: manip_node/res_place
      pose_res: pose_tree_node/res_place
    outputs:
      - skill_res
      - perceive_req
      - nav_req
      - manip_req
      - pose_req

  - id: skill_dock_toss
    path: {bin}
    args: --role skill-dock-toss
    inputs:
      skill_req: skill_orchestrator/toss_req
      perceive_res: perception_node/res_toss
      nav_res: nav_node/res_toss
      manip_res: manip_node/res_toss
      pose_res: pose_tree_node/res_toss
    outputs:
      - skill_res
      - perceive_req
      - nav_req
      - manip_req
      - pose_req

  - id: skill_align_push
    path: {bin}
    args: --role skill-align-push
    inputs:
      skill_req: skill_orchestrator/push_req
      perceive_res: perception_node/res_push
      nav_res: nav_node/res_push
      manip_res: manip_node/res_push
      pose_res: pose_tree_node/res_push
    outputs:
      - skill_res
      - perceive_req
      - nav_req
      - manip_req
      - pose_req

  - id: skill_bimanual_fold
    path: {bin}
    args: --role skill-bimanual-fold
    inputs:
      skill_req: skill_orchestrator/bimanual_fold_req
      perceive_res: perception_node/res_bimanual_fold
      nav_res: nav_node/res_bimanual_fold
      manip_res: manip_node/res_bimanual_fold
      pose_res: pose_tree_node/res_bimanual_fold
    outputs:
      - skill_res
      - perceive_req
      - nav_req
      - manip_req
      - pose_req

"#
    ));

    // ---- Tier 4: Zero-Compile Declarative L2 `skill_orchestrator` ----
    let only_rule_env = cfg
        .only_rule_index
        .map(|idx| format!("\n      L2_ONLY_RULE_INDEX: \"{idx}\""))
        .unwrap_or_default();
    yaml.push_str(&format!(
        r#"  - id: skill_orchestrator
    path: {bin}
    args: --role skill-orchestrator
    env:
      L2_PLAN_PATH: "{plan}"{only_rule_env}
    inputs:
      perceive_res: perception_node/res_orchestrator
      nav_res: nav_node/res_orchestrator
      manip_res: manip_node/res_orchestrator
      pose_res: pose_tree_node/res_orchestrator
      safe_nav_res: skill_safe_nav/skill_res
      grasp_res: skill_visual_grasp/skill_res
      place_res: skill_dock_place/skill_res
      toss_res: skill_dock_toss/skill_res
      push_res: skill_align_push/skill_res
      bimanual_fold_res: skill_bimanual_fold/skill_res
    outputs:
      - perceive_req
      - nav_req
      - manip_req
      - pose_req
      - safe_nav_req
      - grasp_req
      - place_req
      - toss_req
      - push_req
      - bimanual_fold_req
"#
    ));

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, yaml)
}

/// Writes `dora hub`-compatible `dora-node.yml` manifests + `catalog.json` under
/// `<factory_dir>/l2_nodes/` for all 9 L2 reusable nodes (6 crystallized skills + 3 `dorobot-org` reuses).
pub fn write_l2_node_manifests(factory_dir: &Path) -> io::Result<PathBuf> {
    let root = factory_dir.join("l2_nodes");
    fs::create_dir_all(&root)?;

    struct Spec<'a> {
        id: &'a str,
        skill_id: &'a str,
        role: &'a str,
        category: &'a str,
        source_repo: &'a str,
        language: &'a str,
        description: &'a str,
        inputs: &'a [&'a str],
        outputs: &'a [&'a str],
    }

    let specs = [
        Spec {
            id: "pose_tree_node",
            skill_id: "dorobot.tf.dora_pose_tree",
            role: "pose-tree",
            category: "transform",
            source_repo: "https://github.com/dorobot-org/dora-pose-tree",
            language: "rust",
            description: "Time-indexed SE(3) kinematic transform tree for Adora Nano backed by dorobot-org/dora-pose-tree + DPT1 binary wire codec.",
            inputs: &["req_perception", "req_grasp", "req_place", "req_toss", "req_push", "req_bimanual_fold", "req_orchestrator"],
            outputs: &["res_perception", "res_grasp", "res_place", "res_toss", "res_push", "res_bimanual_fold", "res_orchestrator", "dpt1_tf"],
        },
        Spec {
            id: "vlm_perception_bridge",
            skill_id: "dorobot.perception.dora_vlm_bridge",
            role: "perception",
            category: "perception",
            source_repo: "https://github.com/dorobot-org/dorobot",
            language: "rust+python-optional",
            description: "Onboard RGB + dorobot/dora_vlm_node (Qwen2-VL-2B) RGB8/scene_understanding perception node fused with dora-pose-tree.",
            inputs: &["req_orchestrator", "req_safe_nav", "req_grasp", "req_place", "req_toss", "req_push", "req_bimanual_fold", "pose_res", "vlm_scene_understanding"],
            outputs: &["res_orchestrator", "res_safe_nav", "res_grasp", "res_place", "res_toss", "res_push", "res_bimanual_fold", "pose_req", "vlm_image", "vlm_instruction", "vlm_control_cmd"],
        },
        Spec {
            id: "real_nano_feetech_base",
            skill_id: "dorobot.hardware.adora_nano_real",
            role: "feetech-base",
            category: "hardware",
            source_repo: "https://github.com/dorobot-org/dorobot-studio + https://github.com/dorobot-org/dorobot",
            language: "rust",
            description: "Adora Nano Feetech STS3215 120-deg omni-base driver (IDs 13,14,15, 250ms BaseGuard) + dorobot arm_node/robot_gate execution target.",
            inputs: &["base_cmd"],
            outputs: &["base_status"],
        },
        Spec {
            id: "skill_safe_nav",
            skill_id: "tidybot.nav.safe_corridor",
            role: "skill-safe-nav",
            category: "skill-navigation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Gate-verified (39/45, 87%) collision-free A* corridor navigation & lead-compensated yaw alignment node.",
            inputs: &["skill_req", "perceive_res", "nav_res"],
            outputs: &["skill_res", "perceive_req", "nav_req"],
        },
        Spec {
            id: "skill_visual_grasp",
            skill_id: "tidybot.manip.visual_servo_grasp",
            role: "skill-visual-grasp",
            category: "skill-manipulation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Gate-verified (39/45, 87%) onboard-RGB visual-servo floor grasp with deep_3 counterweight & wrist RGB carry confirmation.",
            inputs: &["skill_req", "perceive_res", "nav_res", "manip_res", "pose_res"],
            outputs: &["skill_res", "perceive_req", "nav_req", "manip_req", "pose_req"],
        },
        Spec {
            id: "skill_dock_place",
            skill_id: "tidybot.manip.visual_dock_and_place",
            role: "skill-dock-place",
            category: "skill-manipulation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Gate-verified (39/45, 87%) color-agnostic receptacle rim visual docking & zero-contact cradle placement node.",
            inputs: &["skill_req", "perceive_res", "nav_res", "manip_res", "pose_res"],
            outputs: &["skill_res", "perceive_req", "nav_req", "manip_req", "pose_req"],
        },
        Spec {
            id: "skill_dock_toss",
            skill_id: "tidybot.manip.visual_dock_and_toss",
            role: "skill-dock-toss",
            category: "skill-manipulation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Gate-verified (26/30, 87%) visual rim docking & real-physics ballistic wrist-flick toss node for bins & storage boxes.",
            inputs: &["skill_req", "perceive_res", "nav_res", "manip_res", "pose_res"],
            outputs: &["skill_res", "perceive_req", "nav_req", "manip_req", "pose_req"],
        },
        Spec {
            id: "skill_align_push",
            skill_id: "tidybot.manip.visual_align_and_push",
            role: "skill-align-push",
            category: "skill-manipulation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Gate-verified (4/5, 80%) visual-aligned non-graspable heavy crate push-sweep node.",
            inputs: &["skill_req", "perceive_res", "nav_res", "manip_res", "pose_res"],
            outputs: &["skill_res", "perceive_req", "nav_req", "manip_req", "pose_req"],
        },
        Spec {
            id: "skill_bimanual_fold",
            skill_id: "tidybot.manip.bimanual_tshirt_fold",
            role: "skill-bimanual-fold",
            category: "skill-manipulation",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Onboard-RGB closed-loop bimanual thin-shell garment flattening, third-folding, square-folding, and clean-zone delivery node.",
            inputs: &["skill_req", "perceive_res", "nav_res", "manip_res", "pose_res"],
            outputs: &["skill_res", "perceive_req", "nav_req", "manip_req", "pose_req"],
        },
        Spec {
            id: "skill_orchestrator",
            skill_id: "tidybot.policy.personalized_sort_plan",
            role: "skill-orchestrator",
            category: "skill-orchestration",
            source_repo: "https://github.com/dorobot-org/aisle-studio",
            language: "rust",
            description: "Zero-compile declarative L2 plan orchestrator (`dorobot.l2.plan/1`) dispatching tasks across all L2 Dora 1.1.0 skill nodes.",
            inputs: &["perceive_res", "nav_res", "manip_res", "pose_res", "safe_nav_res", "grasp_res", "place_res", "toss_res", "push_res", "bimanual_fold_res"],
            outputs: &["perceive_req", "nav_req", "manip_req", "pose_req", "safe_nav_req", "grasp_req", "place_req", "toss_req", "push_req", "bimanual_fold_req"],
        },
    ];

    let mut catalog_entries = Vec::new();
    for sp in &specs {
        let dir = root.join(sp.id);
        fs::create_dir_all(&dir)?;
        let inputs_yaml = sp
            .inputs
            .iter()
            .map(|p| format!("  - name: {p}\n    type: arrow/json"))
            .collect::<Vec<_>>()
            .join("\n");
        let outputs_yaml = sp
            .outputs
            .iter()
            .map(|p| format!("  - name: {p}\n    type: arrow/json"))
            .collect::<Vec<_>>()
            .join("\n");
        let manifest_yml = format!(
            "schema_version: 1\nname: {id}\nversion: 0.2.0\nskill_id: {sid}\ncategory: {cat}\nlanguage: {lang}\ndora_version: \"1.1.0\"\nsource_repo: \"{repo}\"\nentrypoint: nano_dora_node\nargs: \"--role {role}\"\ndescription: \"{desc}\"\ninputs:\n{inputs_yaml}\noutputs:\n{outputs_yaml}\n",
            id = sp.id,
            sid = sp.skill_id,
            cat = sp.category,
            lang = sp.language,
            repo = sp.source_repo,
            role = sp.role,
            desc = sp.description,
        );
        fs::write(dir.join("dora-node.yml"), manifest_yml)?;
        catalog_entries.push(json!({
            "id": sp.id,
            "skill_id": sp.skill_id,
            "role": sp.role,
            "category": sp.category,
            "source_repo": sp.source_repo,
            "language": sp.language,
            "dora_version": "1.1.0",
            "manifest": format!("l2_nodes/{}/dora-node.yml", sp.id),
            "description": sp.description,
            "inputs": sp.inputs,
            "outputs": sp.outputs,
        }));
    }

    let catalog_path = root.join("catalog.json");
    let catalog = json!({
        "schema": "dorobot.l2.node_catalog/1",
        "dora_version": "1.1.0",
        "architecture": "L2 Composable Multi-Node Skill Graph",
        "reused_repos": [
            {
                "repo": "dorobot-org/dora-pose-tree",
                "component": "pose_tree_node (SE(3) TF tree + DPT1 binary wire codec)",
                "language": "rust"
            },
            {
                "repo": "dorobot-org/dorobot",
                "component": "dora_vlm_node (Qwen2-VL-2B RGB8 contract) + arm_node + robot_gate",
                "language": "python+rust-bridge"
            },
            {
                "repo": "dorobot-org/dorobot-studio",
                "component": "Feetech STS3215 omni-base driver (IDs 13,14,15) + 250ms BaseGuard",
                "language": "rust"
            }
        ],
        "nodes": catalog_entries,
    });
    fs::write(
        &catalog_path,
        serde_json::to_vec_pretty(&catalog).map_err(|e| io::Error::other(e.to_string()))?,
    )?;
    Ok(catalog_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_tidybot_scenario_audits_plan_and_generates_l2_dataflow() {
        let scenario = json!({
            "id": "tidybot_test_l2",
            "title": "Test TidyBot L2",
            "instruction": "Pick and **toss** `Red Toy` into `Plastic Storage Box`, and **place** `Blue Shirt` on `Wooden Drawer`.",
            "scene": {
                "objects": [
                    { "name": "Plastic Storage Box", "position_m": [0.56, 1.24, 0.0], "dimensions_m": [0.46, 0.42, 0.22], "yaw_deg": 0.0, "movable": false, "color": "#C8D2DC" },
                    { "name": "Wooden Drawer", "position_m": [1.34, 0.05, 0.0], "dimensions_m": [0.46, 0.62, 0.36], "yaw_deg": 0.0, "movable": false, "color": "#C49666" },
                    { "name": "Red Toy", "position_m": [0.38, 0.42, 0.0], "dimensions_m": [0.04, 0.04, 0.04], "yaw_deg": 0.0, "movable": true, "color": "#EE221C" },
                    { "name": "Blue Shirt", "position_m": [0.58, -0.08, 0.0], "dimensions_m": [0.04, 0.04, 0.04], "yaw_deg": 0.0, "movable": true, "color": "#1C56EE" }
                ]
            },
            "judge_predicates": [
                { "name": "red_in_box", "type": "object_on_surface", "object": "Red Toy", "surface": "Plastic Storage Box" },
                { "name": "blue_on_drawer", "type": "object_on_surface", "object": "Blue Shirt", "surface": "Wooden Drawer" }
            ]
        });

        let plan = compile_scenario_to_l2_plan(
            &scenario,
            L2PerceptionMode::VlmDorobot,
            L2ExecutionTarget::RealNanoMock,
        )
        .unwrap();
        assert!(audit_l2_plan(&plan).is_empty());
        assert_eq!(plan.rules.len(), 2);
        assert_eq!(plan.rules[0].primitive, L2ManipPrimitive::Toss);
        assert_eq!(plan.rules[1].primitive, L2ManipPrimitive::Place);
        assert!(plan.crystallized_skills_used().contains(&"tidybot.manip.visual_dock_and_toss".to_owned()));

        let tmp = std::env::temp_dir().join("test_l2_dataflow_gen");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let df_path = tmp.join("dataflow_l2.yml");
        write_l2_dataflow_yaml(
            &df_path,
            &L2DataflowConfig {
                dora_node_bin: PathBuf::from("/usr/local/bin/nano_dora_node"),
                plan_path: tmp.join("plan.json"),
                arena_url: "http://127.0.0.1:8766".to_owned(),
                perception_mode: L2PerceptionMode::VlmDorobot,
                execution_target: L2ExecutionTarget::RealNanoMock,
                dorobot_repo: Some(PathBuf::from("/tmp/dorobot")),
                python_bin: "python3".to_owned(),
                vlm_manifest: DEFAULT_VLM_MANIFEST_REL.to_owned(),
                vlm_log_dir: tmp.join("vlm_logs"),
                default_instruction: "sort room".to_owned(),
                base_port: None,
                left_arm_port: None,
                right_arm_port: None,
                only_rule_index: None,
            },
        )
        .unwrap();
        let yml = fs::read_to_string(&df_path).unwrap();
        assert!(yml.contains("id: pose_tree_node"));
        assert!(yml.contains("id: vlm_node"));
        assert!(yml.contains("id: feetech_base_driver"));
        assert!(yml.contains("id: skill_orchestrator"));
        assert!(yml.contains("id: skill_dock_toss"));

        let catalog = write_l2_node_manifests(&tmp).unwrap();
        assert!(catalog.is_file());
        assert!(tmp.join("l2_nodes/pose_tree_node/dora-node.yml").is_file());

        // Also verify full 15-node VLM + Real-Nano (Feetech + left/right arms + robot_gate) YAML
        let df_full = tmp.join("dataflow_l2_full_hw_vlm.yml");
        write_l2_dataflow_yaml(
            &df_full,
            &L2DataflowConfig {
                dora_node_bin: PathBuf::from("/usr/local/bin/nano_dora_node"),
                plan_path: tmp.join("plan.json"),
                arena_url: "http://127.0.0.1:8766".to_owned(),
                perception_mode: L2PerceptionMode::VlmDorobot,
                execution_target: L2ExecutionTarget::RealNano,
                dorobot_repo: Some(PathBuf::from("/tmp/dorobot")),
                python_bin: "python3".to_owned(),
                vlm_manifest: DEFAULT_VLM_MANIFEST_REL.to_owned(),
                vlm_log_dir: tmp.join("vlm_logs"),
                default_instruction: "sort room".to_owned(),
                base_port: Some("/dev/cu.usbmodem14101".to_owned()),
                left_arm_port: Some("/dev/cu.usbmodem14102".to_owned()),
                right_arm_port: Some("/dev/cu.usbmodem14103".to_owned()),
                only_rule_index: None,
            },
        )
        .unwrap();
        let full_yml = fs::read_to_string(&df_full).unwrap();
        assert!(full_yml.contains("id: vlm_node"));
        assert!(full_yml.contains("id: nano_robot_gate"));
        assert!(full_yml.contains("id: nano_left_arm"));
        assert!(full_yml.contains("id: nano_right_arm"));
        assert!(full_yml.contains("id: feetech_base_driver"));
        assert!(full_yml.contains("id: pose_tree_node"));

        let bundled_dora = Path::new("/Applications/AISLE Studio.app/Contents/Resources/runtime/bin/dora");
        if bundled_dora.is_file() {
            let out = std::process::Command::new(bundled_dora)
                .args(["validate", df_full.to_str().unwrap()])
                .output()
                .expect("dora validate spawn");
            assert!(
                out.status.success(),
                "dora validate failed on 15-node VLM+RealNano YAML:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compile_l2_soft_cloth_uses_exact_center_collider_and_skips_untouched_zones() {
        let scenario = json!({
            "id": "unit_cloth_and_untouched",
            "title": "SoftCloth center collider + untouched zone skip",
            "instruction": "Sort cloth and leave blue untouched.",
            "scene": {
                "objects": [
                    { "name": "Laundry Basket", "position_m": [-0.5, 1.0, 0.0], "dimensions_m": [0.44, 0.36, 0.28], "movable": false },
                    { "name": "Cream Pants", "shape": "soft_cloth", "cloth_grid": [3, 3], "color": "#F5D818", "position_m": [0.40, 0.10, 0.0], "dimensions_m": [0.15, 0.12, 0.012], "movable": true },
                    { "name": "Yellow Crate", "color": "#F5D818", "position_m": [0.38, -0.78, 0.0], "dimensions_m": [0.11, 0.11, 0.10], "movable": true },
                    { "name": "Blue Block", "color": "#1C56EE", "position_m": [-0.45, 0.26, 0.0], "dimensions_m": [0.042, 0.042, 0.042], "movable": true }
                ]
            },
            "judge_predicates": [
                { "name": "cream_pants_in_basket", "type": "object_on_surface", "object": "Cream Pants", "surface": "Laundry Basket" },
                { "name": "yellow_crate_in_zone", "type": "object_in_zone", "object": "Yellow Crate", "x_range": [0.72, 1.58], "y_range": [-1.25, -0.48] },
                { "name": "blue_toy_untouched", "type": "object_in_zone", "object": "Blue Block", "x_range": [-0.53, -0.37], "y_range": [0.18, 0.34] }
            ]
        });

        let plan = compile_scenario_to_l2_plan(
            &scenario,
            L2PerceptionMode::Rust,
            L2ExecutionTarget::Sim,
        )
        .unwrap();
        assert_eq!(plan.rules.len(), 2, "must skip blue_toy_untouched stay-put zone");
        // Cream Pants center collider: min(33.5mm, 26.8mm, 24.0mm) = 0.024 m, height = 0.024 m
        assert!((plan.rules[0].obj_width_m - 0.024).abs() < 1e-4, "got {}", plan.rules[0].obj_width_m);
        assert!((plan.rules[0].obj_height_m - 0.024).abs() < 1e-4);
        assert_eq!(plan.rules[1].primitive, L2ManipPrimitive::Push);
        let pp = plan.rules[1].push_params.unwrap();
        assert_eq!(pp[0], 0.0);
        assert!((pp[2] - 0.80).abs() < 1e-4, "expected x_range[0]+0.08=0.80, got {}", pp[2]);
    }

    #[test]
    fn compile_bimanual_tshirt_fold_scenario_produces_valid_dora_l2_graph() {
        let sc_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/dora_skill_factory/scenarios/tidybot_10_bimanual_tshirt_fold.json");
        let scenario: Value = serde_json::from_str(&fs::read_to_string(&sc_path).unwrap()).unwrap();
        let plan = compile_scenario_to_l2_plan(
            &scenario,
            L2PerceptionMode::Rust,
            L2ExecutionTarget::Sim,
        )
        .unwrap();
        assert!(audit_l2_plan(&plan).is_empty(), "audit issues: {:?}", audit_l2_plan(&plan));
        assert_eq!(plan.bimanual_fold_rules.len(), 3);
        assert_eq!(plan.bimanual_fold_rules[0].garment_name, "Sky Kids T-Shirt");
        assert!((plan.bimanual_fold_rules[0].clean_slot_y_m - (-1.04)).abs() < 1e-4);
        assert!(plan
            .crystallized_skills_used()
            .contains(&"tidybot.manip.bimanual_rgb_tshirt_fold".to_owned()));

        let tmp = std::env::temp_dir().join("test_l2_bimanual_fold_df");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let df_path = tmp.join("dataflow_l2.yml");
        write_l2_dataflow_yaml(
            &df_path,
            &L2DataflowConfig {
                dora_node_bin: PathBuf::from("/usr/local/bin/nano_dora_node"),
                plan_path: tmp.join("plan.json"),
                arena_url: "http://127.0.0.1:8767".to_owned(),
                perception_mode: L2PerceptionMode::Rust,
                execution_target: L2ExecutionTarget::Sim,
                dorobot_repo: None,
                python_bin: "python3".to_owned(),
                vlm_manifest: DEFAULT_VLM_MANIFEST_REL.to_owned(),
                vlm_log_dir: tmp.join("vlm_logs"),
                default_instruction: "fold tshirts".to_owned(),
                base_port: None,
                left_arm_port: None,
                right_arm_port: None,
                only_rule_index: None,
            },
        )
        .unwrap();
        let yml = fs::read_to_string(&df_path).unwrap();
        assert!(yml.contains("id: skill_bimanual_fold"));
        let bundled_dora = Path::new("/Applications/AISLE Studio.app/Contents/Resources/runtime/bin/dora");
        if bundled_dora.is_file() {
            let out = std::process::Command::new(bundled_dora)
                .args(["validate", df_path.to_str().unwrap()])
                .output()
                .expect("dora validate spawn");
            assert!(
                out.status.success(),
                "dora validate failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
