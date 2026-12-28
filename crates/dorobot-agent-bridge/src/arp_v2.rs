//! Canonical ARP v2 (`robot-exec/2`) OEM / Brain Boundary Contract, Capability Self-Description,
//! Unified Session/Claim/Epoch/Stop Control Plane, and Dynamic Dora Inner-Loop Hot-Registration.
//!
//! Single source of truth shared across:
//! - `dorobot-studio-core` (`ArpExecStore` MCP/Control Plane)
//! - `dorobot-dora-factory` (`ExplorationProxy` anti-cheat RSI boundary + `freeze_l2_skill_package`)
//!
//! Aligned with `dorobot-org/arp-sdk` (`v2.rs` / `robot-exec/2`) and physical-world invariants:
//! - Honest real-sensor declarations (actual parent TF frame, extrinsics, intrinsics, modality — no fake virtual cameras)
//! - Explicit OEM safety envelopes & deterministic onboard inner-loop contracts (100% offline-deployable)
//! - Canonical lock ordering (`base < arm < gripper`), fail-closed `stop` latch (`control_epoch++`),
//!   explicit `rearm(expected_epoch)`, and hot-registered frozen Dora/MuJoCo skills (`skill:<id>`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const ARP_PROTOCOL_SCHEMA: &str = "robot-exec/2";
pub const ARP_CAPABILITIES_SCHEMA: &str = "dorobot.arp.capabilities/2";
pub const ARP_DEFAULT_ROBOT_ID: &str = "adora-nano-sim";
pub const ARP_RESOURCE_ORDER: [&str; 3] = ["base", "arm", "gripper"];

// ============================================================================
// 1. Canonical Lock-Order & Control-Plane State Machine (`robot-exec/2`)
// ============================================================================

/// Validates and returns claimed resources in canonical `base < arm < gripper` order.
pub fn validate_arp_lock_order(resources: &[String]) -> Result<Vec<String>, String> {
    if resources.is_empty() {
        return Err("ARP claim requires at least one resource (base, arm, gripper)".to_owned());
    }
    let mut prev_rank: Option<usize> = None;
    let mut out = Vec::with_capacity(resources.len());
    for raw in resources {
        let norm = raw.trim().to_ascii_lowercase();
        let rank = ARP_RESOURCE_ORDER
            .iter()
            .position(|&r| r == norm)
            .ok_or_else(|| {
                format!(
                    "Unknown ARP resource '{raw}'; allowed in canonical order: {:?}",
                    ARP_RESOURCE_ORDER
                )
            })?;
        if let Some(prev) = prev_rank {
            if rank <= prev {
                return Err(format!(
                    "Resources must be strictly ordered base < arm < gripper (got {:?})",
                    resources
                ));
            }
        }
        prev_rank = Some(rank);
        out.push(norm);
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpControlSession {
    pub session_id: String,
    pub robot_id: String,
    pub control_epoch: u64,
    pub claimed_resources: BTreeSet<String>,
    pub heartbeat_sequence: u64,
    pub keepalive_idle_s: f64,
    pub active: bool,
}

/// Shared fail-closed ARP v2 control plane (sessions, claims, epochs, stop latches).
#[derive(Clone, Debug)]
pub struct ArpV2ControlPlane {
    pub robot_id: String,
    pub control_epoch: u64,
    next_session: u64,
    next_task: u64,
    pub sessions: BTreeMap<String, ArpControlSession>,
    pub latched_resources: BTreeMap<String, String>,
    pub hardware_estop_active: bool,
}

impl Default for ArpV2ControlPlane {
    fn default() -> Self {
        Self::new(ARP_DEFAULT_ROBOT_ID)
    }
}

impl ArpV2ControlPlane {
    pub fn new(robot_id: impl Into<String>) -> Self {
        Self {
            robot_id: robot_id.into(),
            control_epoch: 1,
            next_session: 1,
            next_task: 1,
            sessions: BTreeMap::new(),
            latched_resources: BTreeMap::new(),
            hardware_estop_active: false,
        }
    }

    pub fn open_session(&mut self, prefix: &str, keepalive_idle_s: f64) -> ArpControlSession {
        let sid = format!("{prefix}-{:04}", self.next_session);
        self.next_session += 1;
        let sess = ArpControlSession {
            session_id: sid.clone(),
            robot_id: self.robot_id.clone(),
            control_epoch: self.control_epoch,
            claimed_resources: BTreeSet::new(),
            heartbeat_sequence: 0,
            keepalive_idle_s: keepalive_idle_s.clamp(5.0, 3600.0),
            active: true,
        };
        self.sessions.insert(sid, sess.clone());
        sess
    }

    pub fn claim(&mut self, session_id: &str, resources: &[String]) -> Result<Vec<String>, (u16, String)> {
        if !self.sessions.get(session_id).is_some_and(|s| s.active) {
            return Err((400, format!("Unknown or inactive session_id '{session_id}'")));
        }
        let ordered = validate_arp_lock_order(resources).map_err(|e| (400, e))?;
        if let Some(latched) = ordered.iter().find(|r| self.latched_resources.contains_key(*r)) {
            return Err((
                409,
                format!(
                    "Resource '{latched}' is stop-latched; call rearm with expected_epoch={}",
                    self.control_epoch
                ),
            ));
        }
        // Exclusive resource ownership check across active sessions
        for (other_id, other) in &self.sessions {
            if other_id != session_id && other.active {
                if let Some(conflict) = ordered.iter().find(|r| other.claimed_resources.contains(*r)) {
                    return Err((
                        409,
                        format!("Resource '{conflict}' is already claimed by session '{other_id}'"),
                    ));
                }
            }
        }
        if let Some(sess) = self.sessions.get_mut(session_id) {
            for r in &ordered {
                sess.claimed_resources.insert(r.clone());
            }
            sess.control_epoch = self.control_epoch;
        }
        Ok(ordered)
    }

    pub fn authorize_motion(
        &mut self,
        session_id: &str,
        resource: &str,
        expected_epoch: Option<u64>,
    ) -> Result<String, (u16, String)> {
        let norm = resource.trim().to_ascii_lowercase();
        if self.hardware_estop_active {
            return Err((409, "Hardware e-stop active; physical reset required".to_owned()));
        }
        if self.latched_resources.contains_key(&norm) {
            return Err((
                409,
                format!(
                    "Resource '{norm}' is stop-latched; call rearm with expected_epoch={}",
                    self.control_epoch
                ),
            ));
        }
        if let Some(ep) = expected_epoch {
            if ep != self.control_epoch {
                return Err((
                    409,
                    format!("Stale control_epoch {ep} != {}", self.control_epoch),
                ));
            }
        }
        let claimed_ok = self
            .sessions
            .get(session_id)
            .is_some_and(|s| s.active && s.claimed_resources.contains(&norm));
        if !claimed_ok {
            return Err((
                403,
                format!("Session '{session_id}' has not claimed resource '{norm}'"),
            ));
        }
        let tid = format!("arp-task-{:04}", self.next_task);
        self.next_task += 1;
        Ok(tid)
    }

    /// Fail-closed software stop: increments `control_epoch`, latches all resources, revokes claims.
    pub fn stop(&mut self, reason: &str) -> u64 {
        self.control_epoch += 1;
        for &r in &ARP_RESOURCE_ORDER {
            self.latched_resources.insert(r.to_owned(), reason.to_owned());
        }
        for s in self.sessions.values_mut() {
            s.claimed_resources.clear();
        }
        self.control_epoch
    }

    /// Rearms software stop latches only when `expected_epoch` matches and no hardware e-stop is active.
    pub fn rearm(&mut self, expected_epoch: Option<u64>) -> Result<u64, (u16, String)> {
        if self.hardware_estop_active {
            return Err((
                409,
                "Cannot software-rearm while hardware e-stop is latched".to_owned(),
            ));
        }
        if expected_epoch != Some(self.control_epoch) {
            return Err((
                409,
                format!(
                    "rearm requires expected_epoch={} (got {:?})",
                    self.control_epoch, expected_epoch
                ),
            ));
        }
        self.latched_resources.clear();
        self.control_epoch += 1;
        Ok(self.control_epoch)
    }
}

// ============================================================================
// 2. Honest Real-Hardware Capability Self-Description (`arp-sdk v2.rs` aligned)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpSensorSpec {
    pub sensor_id: String,
    pub modality: String,
    pub parent_frame: String,
    pub extrinsic_xyz_m: [f64; 3],
    pub extrinsic_rpy_rad: [f64; 3],
    pub resolution_px: [u32; 2],
    pub hfov_deg: f64,
    pub provides_depth: bool,
    pub movable_joints: Vec<String>,
    pub endpoint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpNativeCapability {
    pub id: String,
    pub domain: String,
    pub provider: String, // "oem-body" | "dora-inner-loop" | "brain-required"
    pub deterministic_hz: Option<f64>,
    pub offline_capable: bool,
    pub description: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpSafetyEnvelope {
    pub max_linear_m_s: f64,
    pub max_angular_rad_s: f64,
    pub wheel_guard_max_tilt_deg: f64,
    pub max_forbidden_static_contacts: usize,
    pub floor_grasp_workspace_base_link_m: Value,
    pub software_stop_is_not_hardware_estop: bool,
    pub offline_onboard_deployable: bool,
    pub deterministic_inner_loop_hz: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpDynamicSkillCapability {
    pub capability_id: String, // e.g. "skill:01_slalom_inspect"
    pub scenario_id: String,
    pub title: String,
    pub runtime_engine: String, // "dora-l2" | "mujoco" | "dora-l1"
    pub skill_dir: String,
    pub entrypoint_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_md_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_path: Option<String>,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_pass_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_trials: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluator_verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluator_score: Option<u64>,
    pub offline_ready: bool,
    pub registered_at_unix_s: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArpRobotManifest {
    pub schema: String,
    pub protocol: String,
    pub robot_id: String,
    pub display_name: String,
    pub definition_version: String,
    pub resource_order: Vec<String>,
    pub sensors: Vec<ArpSensorSpec>,
    pub native_capabilities: Vec<ArpNativeCapability>,
    pub brain_responsibilities: Vec<String>,
    pub safety_envelope: ArpSafetyEnvelope,
    pub registered_skills: Vec<ArpDynamicSkillCapability>,
}

/// Builds the canonical honest Adora Nano OEM manifest with real TF frames, camera intrinsics,
/// safety envelopes, native deterministic capabilities, and dynamically hot-registered skills.
pub fn build_adora_nano_manifest(
    robot_id: &str,
    registered_skills: Vec<ArpDynamicSkillCapability>,
) -> ArpRobotManifest {
    ArpRobotManifest {
        schema: ARP_CAPABILITIES_SCHEMA.to_owned(),
        protocol: ARP_PROTOCOL_SCHEMA.to_owned(),
        robot_id: robot_id.to_owned(),
        display_name: "Adora Nano Dual-Arm Mobile Manipulator".to_owned(),
        definition_version: "adora-nano-v2.1-arp-sdk".to_owned(),
        resource_order: ARP_RESOURCE_ORDER.iter().map(|s| (*s).to_owned()).collect(),
        sensors: vec![
            ArpSensorSpec {
                sensor_id: "head".to_owned(),
                modality: "rgb".to_owned(),
                parent_frame: "head_tilt_link".to_owned(),
                extrinsic_xyz_m: [0.065, 0.0, 0.045],
                extrinsic_rpy_rad: [0.0, 0.0, 0.0],
                resolution_px: [640, 480],
                hfov_deg: 69.0,
                provides_depth: false,
                movable_joints: vec!["head_pan_joint".into(), "head_tilt_joint".into()],
                endpoint: "/camera/head.png".to_owned(),
            },
            ArpSensorSpec {
                sensor_id: "left_wrist".to_owned(),
                modality: "rgb".to_owned(),
                parent_frame: "left_wrist_roll_link".to_owned(),
                extrinsic_xyz_m: [0.025, 0.0, -0.042],
                extrinsic_rpy_rad: [0.0, 0.25, 0.0],
                resolution_px: [640, 480],
                hfov_deg: 72.0,
                provides_depth: false,
                movable_joints: vec![
                    "left_j1_yaw".into(),
                    "left_j2_pitch".into(),
                    "left_j3_pitch".into(),
                    "left_j4_pitch".into(),
                    "left_j5_roll".into(),
                ],
                endpoint: "/camera/left_wrist.png".to_owned(),
            },
            ArpSensorSpec {
                sensor_id: "right_wrist".to_owned(),
                modality: "rgb".to_owned(),
                parent_frame: "right_wrist_roll_link".to_owned(),
                extrinsic_xyz_m: [0.025, 0.0, -0.042],
                extrinsic_rpy_rad: [0.0, 0.25, 0.0],
                resolution_px: [640, 480],
                hfov_deg: 72.0,
                provides_depth: false,
                movable_joints: vec![
                    "right_j1_yaw".into(),
                    "right_j2_pitch".into(),
                    "right_j3_pitch".into(),
                    "right_j4_pitch".into(),
                    "right_j5_roll".into(),
                ],
                endpoint: "/camera/right_wrist.png".to_owned(),
            },
            ArpSensorSpec {
                sensor_id: "observer".to_owned(),
                modality: "rgb_external_debug".to_owned(),
                parent_frame: "world".to_owned(),
                extrinsic_xyz_m: [0.0, -2.2, 1.85],
                extrinsic_rpy_rad: [0.0, 0.62, 1.5708],
                resolution_px: [640, 480],
                hfov_deg: 58.0,
                provides_depth: false,
                movable_joints: Vec::new(),
                endpoint: "/camera/observer.png".to_owned(),
            },
        ],
        native_capabilities: vec![
            ArpNativeCapability {
                id: "oem.telemetry.odometry_and_encoders".into(),
                domain: "sensing".into(),
                provider: "oem-body".into(),
                deterministic_hz: Some(100.0),
                offline_capable: true,
                description: "Real-time base SE(2) odometry, 17-DOF joint encoders, wheel_guard tilt, and contact link forensics.".into(),
            },
            ArpNativeCapability {
                id: "oem.safety.self_collision_and_wheel_guard".into(),
                domain: "safety".into(),
                provider: "oem-body".into(),
                deterministic_hz: Some(100.0),
                offline_capable: true,
                description: "Rejects self-colliding IK/joint commands, enforces fail-closed stop latch and <5 deg tilt guard.".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.pose_tree_se3".into(),
                domain: "transforms".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(100.0),
                offline_capable: true,
                description: "dorobot-org/dora-pose-tree SE(3) frame graph (world -> base_link -> head/wrist cameras).".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.skill_safe_nav".into(),
                domain: "navigation".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(50.0),
                offline_capable: true,
                description: "A* obstacle-cleared corridor navigation and heading alignment.".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.skill_visual_grasp".into(),
                domain: "manipulation".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(50.0),
                offline_capable: true,
                description: "Pure-RGB visual servoing, eye-in-hand nadir PCA jaw alignment, and compliant cradle lift.".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.skill_dock_place".into(),
                domain: "manipulation".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(50.0),
                offline_capable: true,
                description: "Visual rim docking and zero-flip gentle surface placement.".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.skill_dock_toss".into(),
                domain: "manipulation".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(50.0),
                offline_capable: true,
                description: "Visual rim docking and controlled drop into hollow bins/baskets.".into(),
            },
            ArpNativeCapability {
                id: "dora.l2.skill_align_push".into(),
                domain: "manipulation".into(),
                provider: "dora-inner-loop".into(),
                deterministic_hz: Some(50.0),
                offline_capable: true,
                description: "Visual alignment and controlled planar push for heavy non-graspable crates.".into(),
            },
        ],
        brain_responsibilities: vec![
            "semantic_scene_understanding_from_rgb".into(),
            "multi_object_task_sequencing_and_rule_composition".into(),
            "failure_diagnosis_and_online_reprogramming_of_dora_l2_plans".into(),
            "independent_read_only_gate_evaluation".into(),
        ],
        safety_envelope: ArpSafetyEnvelope {
            max_linear_m_s: 0.40,
            max_angular_rad_s: 1.20,
            wheel_guard_max_tilt_deg: 5.0,
            max_forbidden_static_contacts: 0,
            floor_grasp_workspace_base_link_m: json!({
                "frame": "base_link (+X forward, +Y left, +Z up; base_link at z_world=0.036m)",
                "x": [0.328, 0.354],
                "y": [0.188, 0.228],
                "z": [-0.015, 0.025]
            }),
            software_stop_is_not_hardware_estop: true,
            offline_onboard_deployable: true,
            deterministic_inner_loop_hz: 100.0,
        },
        registered_skills,
    }
}

// ============================================================================
// 3. Hot-Registration of Frozen Dora / MuJoCo Skills into ARP Capabilities
// ============================================================================

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_json_file(path: &Path) -> Option<Value> {
    let raw = fs::read(path).ok()?;
    serde_json::from_slice(&raw).ok()
}

/// Scans one or more `skills/` directories (user-first, then built-in) and builds the live list
/// of hot-registered frozen Dora L2 / MuJoCo / L1 capabilities.
pub fn scan_frozen_skills_as_arp_capabilities(
    skills_dirs: &[&Path],
) -> Vec<ArpDynamicSkillCapability> {
    let mut by_sid: BTreeMap<String, ArpDynamicSkillCapability> = BTreeMap::new();
    for dir in skills_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let sk_dir = entry.path();
            if !sk_dir.is_dir() {
                continue;
            }
            let Some(sid) = sk_dir.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if by_sid.contains_key(sid) {
                continue;
            }
            if let Some(cap) = load_single_skill_as_arp_capability(sid, &sk_dir) {
                by_sid.insert(sid.to_owned(), cap);
            }
        }
    }
    by_sid.into_values().collect()
}

pub fn load_single_skill_as_arp_capability(
    sid: &str,
    sk_dir: &Path,
) -> Option<ArpDynamicSkillCapability> {
    let skill_json = read_json_file(&sk_dir.join("skill.json"))?;
    let gate_json = read_json_file(&sk_dir.join("gate_report.json"));
    let eval_json = read_json_file(&sk_dir.join("evaluator_report.json"));
    let verdict_json = read_json_file(&sk_dir.join("verdict.json"));

    let arch_raw = skill_json["architecture"]
        .as_str()
        .or_else(|| skill_json["runtime_engine"].as_str())
        .unwrap_or("");
    let l2_df = sk_dir.join("dataflow_l2.yml");
    let l1_df = sk_dir.join("dataflow.yml");
    let runner_script = skill_json["runner_manifest"]["script"]
        .as_str()
        .map(PathBuf::from);

    let (runtime_engine, entrypoint_path) = if l2_df.is_file() || arch_raw.to_ascii_lowercase().contains("l2") {
        ("dora-l2".to_owned(), l2_df.display().to_string())
    } else if arch_raw.to_ascii_lowercase().contains("mujoco") {
        let ep = runner_script
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| sk_dir.join("skill.json").display().to_string());
        ("mujoco".to_owned(), ep)
    } else if l1_df.is_file() {
        ("dora-l1".to_owned(), l1_df.display().to_string())
    } else {
        return None;
    };

    let passed = skill_json["passed"]
        .as_bool()
        .or_else(|| gate_json.as_ref().and_then(|g| g["gate_passed"].as_bool()))
        .or_else(|| verdict_json.as_ref().and_then(|v| v["passed"].as_bool()))
        .unwrap_or(false);
    let gate_pass_rate = gate_json
        .as_ref()
        .and_then(|g| g["pass_rate"].as_f64())
        .or_else(|| skill_json["gate"]["pass_rate"].as_f64());
    let gate_trials = gate_json
        .as_ref()
        .and_then(|g| g["trials_requested"].as_u64())
        .or_else(|| skill_json["gate"]["trials"].as_u64())
        .map(|n| n as usize);
    let evaluator_verdict = eval_json
        .as_ref()
        .and_then(|e| e["verdict"].as_str().map(str::to_owned));
    let evaluator_score = eval_json.as_ref().and_then(|e| e["score"].as_u64());
    let skill_md = sk_dir.join("SKILL.md");
    let plan_path = sk_dir.join("plan.json");

    let title = skill_json["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(sid)
        .to_owned();
    let offline_ready = passed
        && (runtime_engine == "dora-l2" || runtime_engine == "mujoco" || runtime_engine == "dora-l1")
        && evaluator_verdict.as_deref() != Some("REJECT");

    Some(ArpDynamicSkillCapability {
        capability_id: format!("skill:{sid}"),
        scenario_id: sid.to_owned(),
        title,
        runtime_engine,
        skill_dir: sk_dir.display().to_string(),
        entrypoint_path,
        skill_md_path: skill_md.is_file().then(|| skill_md.display().to_string()),
        plan_path: plan_path.is_file().then(|| plan_path.display().to_string()),
        passed,
        gate_pass_rate,
        gate_trials,
        evaluator_verdict,
        evaluator_score,
        offline_ready,
        registered_at_unix_s: now_unix_s(),
    })
}

/// Persists the hot-registered ARP capability manifest (`arp_capabilities.json`) atomically so
/// running ARP control planes (`ArpExecStore`, `ExplorationProxy`, external MCP clients) pick up
/// newly frozen Dora/MuJoCo inner-loop modules immediately with zero restart.
pub fn write_arp_capabilities_registry(
    factory_dir: &Path,
    skills_dirs: &[&Path],
) -> io::Result<(PathBuf, ArpRobotManifest)> {
    let skills = scan_frozen_skills_as_arp_capabilities(skills_dirs);
    let manifest = build_adora_nano_manifest(ARP_DEFAULT_ROBOT_ID, skills);
    let path = factory_dir.join("arp_capabilities.json");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(&manifest).map_err(io::Error::other)?;
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, &path)?;
    Ok((path, manifest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arp_v2_control_plane_enforces_lock_order_exclusivity_stop_latch_and_rearm() {
        let mut cp = ArpV2ControlPlane::new("adora-nano-sim");
        let s1 = cp.open_session("arp", 60.0);
        let s2 = cp.open_session("arp", 60.0);
        assert_eq!(cp.control_epoch, 1);

        // Wrong lock order rejected
        assert!(cp.claim(&s1.session_id, &["arm".into(), "base".into()]).is_err());
        // Valid lock order accepted
        let claimed = cp.claim(&s1.session_id, &["base".into(), "arm".into()]).unwrap();
        assert_eq!(claimed, vec!["base", "arm"]);
        // Cross-session exclusivity enforced
        assert!(cp.claim(&s2.session_id, &["arm".into()]).is_err());
        // Motion authorized on claimed resource, rejected on unclaimed
        assert!(cp.authorize_motion(&s1.session_id, "arm", Some(1)).is_ok());
        assert!(cp.authorize_motion(&s1.session_id, "gripper", Some(1)).is_err());

        // Fail-closed stop increments epoch, latches all resources, revokes claims
        let ep2 = cp.stop("user_stop");
        assert_eq!(ep2, 2);
        assert!(cp.authorize_motion(&s1.session_id, "arm", Some(2)).is_err());
        // Wrong epoch rearm rejected
        assert!(cp.rearm(Some(1)).is_err());
        // Correct epoch rearm succeeds and advances epoch
        let ep3 = cp.rearm(Some(2)).unwrap();
        assert_eq!(ep3, 3);
        assert!(cp.latched_resources.is_empty());
    }

    #[test]
    fn hot_registration_discovers_frozen_dora_l2_and_mujoco_skills() {
        let tmp = std::env::temp_dir().join(format!("arp_v2_hotreg_test_{}", now_unix_s()));
        let _ = fs::remove_dir_all(&tmp);
        let sk1 = tmp.join("skills/01_slalom_inspect");
        let sk2 = tmp.join("skills/tidybot_10_bimanual_tshirt_fold");
        fs::create_dir_all(&sk1).unwrap();
        fs::create_dir_all(&sk2).unwrap();

        fs::write(sk1.join("skill.json"), r#"{"title":"Slalom","architecture":"l2-composable-dora-1.1.0","passed":true}"#).unwrap();
        fs::write(sk1.join("dataflow_l2.yml"), "nodes: []\n").unwrap();
        fs::write(sk1.join("SKILL.md"), "# Slalom\n").unwrap();
        fs::write(sk1.join("gate_report.json"), r#"{"gate_passed":true,"pass_rate":1.0,"trials_requested":3}"#).unwrap();
        fs::write(sk1.join("evaluator_report.json"), r#"{"verdict":"APPROVE","score":96}"#).unwrap();

        fs::write(
            sk2.join("skill.json"),
            r#"{"title":"Bimanual T-Shirt Fold","architecture":"mujoco-3.11-bimanual","passed":true,"runner_manifest":{"engine":"mujoco","script":"tools/mujoco_sim_server/bimanual_tshirt_fold_runner.py"}}"#,
        )
        .unwrap();
        fs::write(sk2.join("gate_report.json"), r#"{"gate_passed":true,"pass_rate":1.0,"trials_requested":1}"#).unwrap();

        let skills_root = tmp.join("skills");
        let (reg_path, manifest) = write_arp_capabilities_registry(&tmp, &[skills_root.as_path()]).unwrap();
        assert!(reg_path.is_file());
        assert_eq!(manifest.registered_skills.len(), 2);
        assert!(manifest.sensors.iter().any(|s| s.sensor_id == "head" && !s.provides_depth));
        let s1 = manifest.registered_skills.iter().find(|s| s.scenario_id == "01_slalom_inspect").unwrap();
        assert_eq!(s1.capability_id, "skill:01_slalom_inspect");
        assert_eq!(s1.runtime_engine, "dora-l2");
        assert_eq!(s1.evaluator_score, Some(96));
        assert!(s1.offline_ready);

        let s2 = manifest.registered_skills.iter().find(|s| s.scenario_id == "tidybot_10_bimanual_tshirt_fold").unwrap();
        assert_eq!(s2.runtime_engine, "mujoco");
        assert!(s2.offline_ready);
        let _ = fs::remove_dir_all(&tmp);
    }
}
