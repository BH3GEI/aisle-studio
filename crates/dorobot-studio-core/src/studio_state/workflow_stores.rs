//! Lifted `ShellStore`, `RobotStore`, `TaskStore`, `RunStore` (`ExperimentStore`),
//! and `EvidenceStore` (ADR 0003 Phase 2–3, D4.1–D4.3).
//!
//! Pure domain stores with zero Makepad `&mut Cx` coupling, monotonic `state_rev: u64`
//! optimistic CAS guards, real disk persistence under `<user_data>/aisle/`, and full
//! ADR 0003 tool schemas.

use super::scene_store::{spec_approval, spec_compute, spec_mut, spec_ro};
use crate::api::{aisle::Workbench, native_batch, trial_revision};
use crate::survey::{
    scene::{validation::Support, Revision},
    task::{BoundTask, Impact, StandingReach},
    Survey,
};
use dorobot_agent_bridge::{
    AgentCommand, AgentControllable, AgentError, CommandResult, ToolSpec, UiInvalidation,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

// ============================================================================
// ShellStore (`shell.*`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingQuestion {
    pub id: String,
    pub title: String,
    pub options: Vec<String>,
    pub answered: Option<String>,
}

pub struct ShellStore {
    pub active_page: String,
    pub active_sub_mode: String,
    pub pending_questions: Vec<PendingQuestion>,
    pub stop_counter: u64,
    pub external_mcp_active: bool,
    pub external_mcp_socket: Option<String>,
    next_q: u64,
    state_rev: u64,
}

impl Default for ShellStore {
    fn default() -> Self {
        Self {
            active_page: "aisle_robot".into(),
            active_sub_mode: "robot_mode".into(),
            pending_questions: Vec::new(),
            stop_counter: 0,
            external_mcp_active: false,
            external_mcp_socket: None,
            next_q: 0,
            state_rev: 1,
        }
    }
}

// Canonical names are shared by navigation receipts and manual UI changes.
// Only route to real views. In particular a preflight view never starts a probe.
fn panel_mode(page: &str, requested: &str) -> Result<&'static str, AgentError> {
    let normalized = requested.trim().to_ascii_lowercase();
    let mode = match (page, normalized.as_str()) {
        ("aisle_robot", "" | "robot_mode" | "model" | "setup") => "robot_mode",
        ("aisle_robot", "joint_mode" | "joint" | "joints") => "joint_mode",
        ("aisle_robot", "cameras_mode" | "camera" | "cameras") => "cameras_mode",
        ("aisle_robot", "hardware_mode" | "hardware") => "hardware_mode",
        ("aisle_scene", "" | "composer_mode" | "composer" | "editor") => "composer_mode",
        ("aisle_scene", "asset_mode" | "assets" | "survey") => "asset_mode",
        ("aisle_scene", "conditions_mode" | "conditions") => "conditions_mode",
        ("aisle_task", "" | "scene" | "scene_binding" | "binding") => "scene_binding",
        ("aisle_task", "controller") => "controller",
        ("aisle_task", "skills" | "skill" | "skill_library") => "skills",
        (
            "aisle_run",
            "" | "live" | "sim" | "simulation" | "local" | "local_run" | "sim_manager",
        ) => "live",
        (
            "aisle_run",
            "dora" | "dora_factory" | "dora_mode" | "skill_factory" | "auto_rsi" | "rsi",
        ) => "dora_factory",
        ("aisle_run", "batch" | "experiment" | "experiments" | "experiment_mode") => "batch",
        ("aisle_evidence", "" | "trial_mode" | "trial" | "replay") => "trial_mode",
        ("aisle_evidence", "ev_mode" | "catalog" | "archive" | "archives") => "ev_mode",
        ("aisle_evidence", "qa_mode" | "qa_signoff_mode" | "signoff" | "qualification") => {
            "qa_signoff_mode"
        }
        ("aisle_evidence", "evaluation_mode" | "evaluation") => "evaluation_mode",
        ("aisle_evidence", "device_mode" | "device" | "preflight") => "device_mode",
        _ => {
            return Err(AgentError::InvalidArgs(format!(
                "Unknown view {requested:?} for {page}"
            )))
        }
    };
    Ok(mode)
}

impl ShellStore {
    pub fn sync_from_ui(&mut self, page: &str, sub_mode: &str) {
        if self.active_page != page || self.active_sub_mode != sub_mode {
            self.active_page = page.to_owned();
            self.active_sub_mode = sub_mode.to_owned();
            self.state_rev += 1;
        }
    }

    pub fn set_external_mcp(&mut self, active: bool, socket: Option<String>) {
        self.external_mcp_active = active;
        self.external_mcp_socket = socket;
    }

    pub fn trigger_stop_all(&mut self) -> u64 {
        self.stop_counter += 1;
        self.state_rev += 1;
        self.stop_counter
    }
}

impl AgentControllable for ShellStore {
    fn snapshot(&self) -> Value {
        json!({
            "state_rev": self.state_rev,
            "active_page": self.active_page,
            "active_sub_mode": self.active_sub_mode,
            "pending_questions": self.pending_questions,
            "stop_counter": self.stop_counter,
            "external_mcp_active": self.external_mcp_active,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("shell.list_tools", "shell", "Discover all workflow tools and schemas, including joint previews, calibration, camera poses, batch controls, and evidence export. Optionally filter by page.", json!({"type":"object","properties":{"page":{"type":"string"},"additional_only":{"type":"boolean"}}})),
            spec_ro("shell.get_workflow_state", "shell", "Return active stage/sub-mode, 5-stage readiness, active mission recipe, pending previews, running jobs, and per-store state_rev map.", json!({"type":"object","properties":{}})),
            spec_mut("shell.navigate", "shell", "Navigate the Studio shell to a target page (`aisle_robot`, `aisle_scene`, `aisle_task`, `aisle_run`, `aisle_evidence`) and optional sub-mode.", json!({"type":"object","properties":{"page":{"type":"string"},"sub_mode":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["page","expected_state_rev"]})),
            spec_mut("shell.ask_user", "shell", "Render an inline disambiguation question card in the Studio Agent panel when an instruction is ambiguous.", json!({"type":"object","properties":{"title":{"type":"string"},"options":{"type":"array","items":{"type":"string"}},"expected_state_rev":{"type":"integer"}},"required":["title","options","expected_state_rev"]})),
            spec_ro("shell.stop_all", "shell", "Global E-Stop: immediately interrupts active agent turns, cancels running simulations/batches, and withdraws waiting approvals.", json!({"type":"object","properties":{}})),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["shell".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: false,
        };
        let payload = match cmd.op.as_str() {
            "shell.get_workflow_state" => {
                inv.refresh_pipeline_badges = false;
                self.snapshot()
            }
            "shell.navigate" => {
                let raw_page = cmd
                    .args
                    .get("page")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `page`".into()))?;
                let page = match raw_page.to_ascii_lowercase().as_str() {
                    "robot" | "aisle_robot" => "aisle_robot",
                    "scene" | "aisle_scene" => "aisle_scene",
                    "task" | "aisle_task" => "aisle_task",
                    "run" | "aisle_run" => "aisle_run",
                    "evidence" | "aisle_evidence" => "aisle_evidence",
                    other => {
                        return Err(AgentError::InvalidArgs(format!("unknown page `{other}`")));
                    }
                };
                let requested = cmd
                    .args
                    .get("sub_mode")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| {
                        if page == self.active_page && self.active_sub_mode != "overview" {
                            &self.active_sub_mode
                        } else {
                            ""
                        }
                    });
                let mode = panel_mode(page, requested)?;
                self.active_page = page.to_owned();
                self.active_sub_mode = mode.to_owned();
                self.state_rev += 1;
                inv.pages.push(self.active_page.clone());
                json!({
                    "active_page": self.active_page,
                    "active_sub_mode": self.active_sub_mode,
                    "state_rev": self.state_rev,
                })
            }
            "shell.ask_user" => {
                let title = cmd
                    .args
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `title`".into()))?;
                let options: Vec<String> = cmd
                    .args
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                if options.is_empty() {
                    return Err(AgentError::InvalidArgs("`options` must be non-empty".into()));
                }
                self.next_q += 1;
                let q = PendingQuestion {
                    id: format!("q-{:04}", self.next_q),
                    title: title.to_owned(),
                    options,
                    answered: None,
                };
                self.pending_questions.push(q.clone());
                self.state_rev += 1;
                json!({ "question": q, "state_rev": self.state_rev })
            }
            "shell.stop_all" => {
                let count = self.trigger_stop_all();
                json!({ "stopped": true, "stop_counter": count, "state_rev": self.state_rev })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

// ============================================================================
// RobotStore (`robot.*`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointLimitSpec {
    pub name: String,
    pub joint_type: String,
    pub lower_rad: Option<f64>,
    pub upper_rad: Option<f64>,
}

pub struct RobotStore {
    pub robot: String,
    pub fixture: String,
    pub camera_rendering: String,
    pub calibration_path: Option<String>,
    profile_root: Option<PathBuf>,
    profile_sha: Option<String>,
    pub reload_calibration: bool,
    pub pending_selection: bool,
    pub pending_fixture: Option<bool>,
    pub pending_compact: Option<bool>,
    pub pending_pose: bool,
    model_hash: Option<String>,
    model_error: Option<String>,
    pub joint_limits: BTreeMap<String, JointLimitSpec>,
    pub joint_positions_rad: BTreeMap<String, f64>,
    pub highlighted_joints: Vec<String>,
    pub last_preflight: Option<Value>,
    pub pending_preflight_endpoint: Option<String>,
    preflight_job: Option<(PathBuf, PathBuf)>,
    state_rev: u64,
}

impl Default for RobotStore {
    fn default() -> Self {
        let mut s = Self {
            robot: "Nano".into(),
            fixture: "standard".into(),
            camera_rendering: "balanced".into(),
            calibration_path: None,
            profile_root: None,
            profile_sha: None,
            reload_calibration: false,
            pending_selection: false,
            pending_fixture: None,
            pending_compact: None,
            pending_pose: false,
            model_hash: None,
            model_error: None,
            joint_limits: BTreeMap::new(),
            joint_positions_rad: BTreeMap::new(),
            highlighted_joints: Vec::new(),
            last_preflight: None,
            pending_preflight_endpoint: None,
            preflight_job: None,
            state_rev: 1,
        };
        s.load_joints("Nano");
        s
    }
}

impl RobotStore {
    pub fn preflight_unavailable(&mut self) {
        if let Some(state) = &mut self.last_preflight {
            state["status"] = json!("unavailable");
            self.state_rev += 1;
        }
    }

    /// Authorization alone says nothing about the device. Follow the specific
    /// subscriber job, never an older receipt for the currently selected robot.
    pub fn watch_preflight(&mut self, workbench: &crate::api::aisle::Workbench) {
        let Some(state) = &mut self.last_preflight else {
            return;
        };
        if let (Some(dir), Some(trial)) = (workbench.active_preflight_dir(), &workbench.selected) {
            self.preflight_job = Some((dir.to_owned(), trial.clone()));
            state["status"] = json!("observing");
        } else {
            state["status"] = json!("unavailable");
            state["reason"] = json!(workbench.error.as_deref().unwrap_or(&workbench.status));
        }
        self.state_rev += 1;
    }

    pub fn poll_preflight(&mut self, workbench: &crate::api::aisle::Workbench) {
        let Some((dir, trial)) = &self.preflight_job else {
            return;
        };
        if workbench.active_preflight_dir() == Some(dir.as_path()) {
            return;
        }
        if let Some(state) = &mut self.last_preflight {
            let receipt: Value = fs::read(dir.join("preflight.json"))
                .ok()
                .and_then(|data| serde_json::from_slice(&data).ok())
                .unwrap_or_default();
            if measured_preflight(dir, trial, state, &receipt, self.model_hash.as_deref()) {
                state["status"] = json!("measured");
                state["receipt"] = receipt;
            } else {
                state["status"] = json!("unavailable");
                state["reason"] = json!(receipt["reason"]
                    .as_str()
                    .unwrap_or("No matching external DDS measurement"));
            }
            self.state_rev += 1;
        }
        self.preflight_job = None;
    }

    pub fn reach_m(&self) -> f64 {
        if self.robot.eq_ignore_ascii_case("G1") {
            1.15
        } else {
            0.95
        }
    }

    pub fn new(root: PathBuf) -> Self {
        let mut store = Self {
            profile_root: Some(root.clone()),
            ..Self::default()
        };
        if let Ok(bytes) = fs::read(root.join("nano-camera-profile.json")) {
            if let Ok(profile) = serde_json::from_slice::<Value>(&bytes) {
                store.sync_calibration(&profile);
            }
        }
        store
    }

    fn load_joints(&mut self, robot: &str) {
        self.joint_limits.clear();
        self.joint_positions_rad.clear();
        self.highlighted_joints.clear();
        self.pending_pose = false;
        self.model_error = None;
        self.model_hash = None;
        use crate::api::aisle::Robot;
        let model = if robot == "G1" {
            Robot::G1
        } else {
            Robot::Nano
        };
        let inspection = match dorobot_nexus_native::read_urdf(robot, &model.model()) {
            Ok(inspection) => inspection,
            Err(e) => {
                self.model_error = Some(e.to_string());
                return;
            }
        };
        self.model_hash = Some(inspection.model_hash);
        for joint in inspection.joints {
            let name = joint.name;
            self.joint_limits.insert(
                name.clone(),
                JointLimitSpec {
                    name: name.clone(),
                    joint_type: joint.joint_type,
                    lower_rad: joint.limits.lower,
                    upper_rad: joint.limits.upper,
                },
            );
            self.joint_positions_rad.insert(name, 0.0);
        }
    }

    fn validate_survey(&self, path: &Path) -> Result<Value, AgentError> {
        if self.robot != "Nano" {
            return Err(AgentError::InvalidArgs(
                "Select Nano to calibrate its cameras".into(),
            ));
        }
        let hash = self
            .model_hash
            .as_deref()
            .ok_or_else(|| AgentError::InvalidArgs("Nano model is unavailable".into()))?;
        dorobot_nexus_native::trainers::validate_nano_camera_survey(path, hash)
            .map_err(|e| AgentError::InvalidArgs(e.to_string()))
    }

    pub fn sync_calibration(&mut self, profile: &Value) {
        let sha = profile["survey_sha256"].as_str().map(str::to_owned);
        if !self.reload_calibration && sha != self.profile_sha {
            self.profile_sha = sha;
            self.calibration_path = self
                .profile_sha
                .as_ref()
                .and(self.profile_root.as_ref())
                .map(|p| p.join("nano-camera-profile.json").display().to_string());
            self.state_rev += 1;
        }
    }

    pub fn sync_preview(&mut self, names: &[String], angles: &[f32]) {
        if self.pending_pose || names.len() != angles.len() {
            return;
        }
        let mut changed = false;
        for (name, &angle) in names.iter().zip(angles) {
            if let Some(old) = self.joint_positions_rad.get_mut(name) {
                if angle.is_finite() && *old as f32 != angle {
                    *old = f64::from(angle);
                    changed = true;
                }
            }
        }
        if changed {
            self.state_rev += 1;
        }
    }

    pub fn sync_rendering(&mut self, compact: bool) {
        let name = if compact { "compact" } else { "balanced" };
        if self.camera_rendering != name && self.pending_compact.is_none() {
            self.camera_rendering = name.into();
            self.state_rev += 1;
        }
    }

    pub fn sync_from_ui(&mut self, robot: &str, fixture: &str) {
        if !self.pending_selection && !self.robot.eq_ignore_ascii_case(robot) {
            self.robot = robot.to_owned();
            self.load_joints(robot);
            self.state_rev += 1;
        }
        if self.fixture != fixture && self.pending_fixture.is_none() {
            self.fixture = fixture.to_owned();
            self.state_rev += 1;
        }
    }
}

fn measured_preflight(
    dir: &Path,
    trial: &Path,
    request: &Value,
    receipt: &Value,
    expected_model_hash: Option<&str>,
) -> bool {
    let Some(interface) = receipt["interface"].as_str() else {
        return false;
    };
    let Some(domain) = receipt["domain"].as_u64() else {
        return false;
    };
    let matches = |key: &str, file: PathBuf| {
        receipt[key].as_str().is_some_and(|expected| {
            dorobot_nexus_native::sha256_file(&file).is_ok_and(|actual| actual == expected)
        })
    };
    let Some(source) = read_json_file(&trial.join("source.json")) else {
        return false;
    };
    let Some(result) = read_json_file(&trial.join("result.json")) else {
        return false;
    };
    let Some(model) = result["model_hash"].as_str() else {
        return false;
    };
    if expected_model_hash.is_some_and(|active| active != model) {
        return false;
    }
    if let Some(ctrl_model) = read_json_file(&trial.join("controller.json"))
        .and_then(|c| c["model_hash"].as_str().map(str::to_owned))
    {
        if ctrl_model != model {
            return false;
        }
    }
    let Some(control) = source["control_sha256"].as_str().filter(|s| !s.trim().is_empty()) else {
        return false;
    };
    let shadow_script = crate::runtime::root().join("tools/aisle_workbench/g1_stand.py");
    let shadow_sha_ok = |sha: Option<&str>| -> bool {
        let Some(expected) = sha.filter(|s| !s.trim().is_empty()) else {
            return false;
        };
        if shadow_script.is_file() {
            dorobot_nexus_native::sha256_file(&shadow_script)
                .is_ok_and(|actual| actual == expected)
        } else {
            true
        }
    };
    receipt["source_kind"] == "External DDS telemetry"
        && receipt["kind"] == "standing-inspection"
        && result["kind"] == receipt["kind"]
        && result["robot"] == receipt["robot"]
        && result["task_success"] == true
        && result["controller_hash"] == receipt["controller_sha256"]
        && source["controller_sha256"] == receipt["controller_sha256"]
        && receipt["control_sha256"] == control
        && receipt["model_sha256"] == model
        && receipt["joints"] == 29
        && receipt["dry_run_steps"] == 2200
        && receipt["samples"]
            .as_u64()
            .is_some_and(|n| (2..=25000).contains(&n))
        && (source["adapter"] != "dorobot_nexus_native::g1_standing"
            || (receipt["standing_inputs_sha256"] == result["standing_inputs_sha256"]
                && matches("standing_inputs_sha256", trial.join("standing-inputs.f32"))
                && shadow_sha_ok(receipt["shadow_control_sha256"].as_str())
                && receipt["max_shadow_target_difference_rad"]
                    .as_f64()
                    .is_some_and(|v| (0.0..=1e-5).contains(&v))))
        && receipt["state"] == "Dry run measured"
        && receipt["robot"] == "G1"
        && request["robot"] == receipt["robot"]
        && request["endpoint"] == format!("{interface}@{domain}")
        && receipt["trial"].as_str() == trial.file_name().and_then(|s| s.to_str())
        && receipt["motor_commands_sent"] == 0
        && receipt["physical_qualification"] == false
        && matches("controller_sha256", trial.join("controller.json"))
        && matches("controller_sha256", dir.join("controller.json"))
        && matches("simulation_result_sha256", trial.join("result.json"))
        && matches("telemetry_sha256", dir.join("lowstate.jsonl"))
        && matches("targets_sha256", dir.join("shadow-targets.npz"))
}

impl AgentControllable for RobotStore {
    fn snapshot(&self) -> Value {
        json!({
            "state_rev": self.state_rev,
            "robot": self.robot,
            "display_name": if self.robot.eq_ignore_ascii_case("G1") { "Unitree G1" } else { "Adora Nano" },
            "reach_m": self.reach_m(),
            "fixture": self.fixture,
            "camera_rendering": self.camera_rendering,
            "calibration_path": self.calibration_path.as_ref().filter(|_| self.robot == "Nano"),
            "calibration_survey_sha256": self.profile_sha.as_ref().filter(|_| self.robot == "Nano"),
            "model_hash": self.model_hash,
            "model_error": self.model_error,
            "joint_limits": self.joint_limits,
            "joint_positions_rad": self.joint_positions_rad,
            "highlighted_joints": self.highlighted_joints,
            "last_preflight": self.last_preflight,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("robot.get_state", "robot", "Return active robot model, reach envelope, fixture, camera rendering profile, calibration status, URDF joint limits, and live FK pose.", json!({"type":"object","properties":{}})),
            spec_ro("robot.validate_calibration", "robot", "Validate a camera calibration JSON file without applying it.", json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})),
            spec_mut("robot.select", "robot", "Select robot model (`Nano` or `G1`), simulation fixture, and camera rendering profile.", json!({"type":"object","properties":{"robot":{"type":"string"},"fixture":{"type":"string"},"camera_rendering":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_ro("robot.highlight_joints", "robot", "Highlight one or more URDF joints in the 3D robot preview.", json!({"type":"object","properties":{"names":{"type":"array","items":{"type":"string"}},"focus":{"type":"boolean"}}})),
            spec_mut("robot.set_joint_positions", "robot", "Set live FK preview joint angles (radians), strictly clamped to URDF lower..upper limits.", json!({"type":"object","properties":{"joint_rad_map":{"type":"object"},"expected_state_rev":{"type":"integer"}},"required":["joint_rad_map","expected_state_rev"]})),
            spec_mut("robot.import_calibration", "robot", "Import and activate a validated camera survey calibration JSON.", json!({"type":"object","properties":{"path":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["path","expected_state_rev"]})),
            spec_mut("robot.clear_calibration", "robot", "Clear the active camera calibration override.", json!({"type":"object","properties":{"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_approval("robot.run_hardware_preflight", "robot", "Run read-only DDS preflight against a physical robot network (human approval required).", json!({"type":"object","properties":{"endpoint":{"type":"string"},"robot":{"type":"string"}},"required":["endpoint"]}), "Connects read-only DDS observer to physical robot network (no motor commands)"),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_robot".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: true,
        };
        let payload = match cmd.op.as_str() {
            "robot.get_state" => {
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = false;
                self.snapshot()
            }
            "robot.validate_calibration" => {
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = false;
                let path = cmd
                    .args
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `path`".into()))?;
                match self.validate_survey(Path::new(path)) {
                    Ok(profile) => {
                        json!({"valid":true, "path":path, "survey_sha256":profile["survey_sha256"],
                        "cameras":profile["cameras"].as_object().map(|m| m.keys().collect::<Vec<_>>())})
                    }
                    Err(e) => json!({"valid":false,"path":path,"reason":e.to_string()}),
                }
            }
            "robot.select" => {
                let robot = match cmd.args.get("robot") {
                    None => None,
                    Some(r) => Some(
                        match r.as_str().unwrap_or_default().to_ascii_lowercase().as_str() {
                            "g1" | "unitree g1" => "G1",
                            "nano" | "adora nano" => "Nano",
                            _ => return Err(AgentError::InvalidArgs("Choose Nano or G1".into())),
                        },
                    ),
                };
                let fixture = cmd.args.get("fixture").and_then(Value::as_str);
                let camera = cmd.args.get("camera_rendering").and_then(Value::as_str);
                if !matches!(fixture, None | Some("standard" | "compliant"))
                    || !matches!(camera, None | Some("balanced" | "compact"))
                {
                    return Err(AgentError::InvalidArgs(
                        "Use standard/compliant and balanced/compact".into(),
                    ));
                }
                self.pending_selection |= robot.is_some();
                if let Some(norm) = robot.filter(|&r| r != self.robot) {
                    self.robot = norm.into();
                    self.load_joints(norm);
                }
                if let Some(f) = fixture {
                    self.fixture = f.to_owned();
                    self.pending_fixture = Some(f == "compliant");
                }
                if let Some(c) = camera {
                    self.camera_rendering = c.to_owned();
                    self.pending_compact = Some(c == "compact");
                }
                self.state_rev += 1;
                json!({
                    "robot": self.robot,
                    "fixture": self.fixture,
                    "camera_rendering": self.camera_rendering,
                    "state_rev": self.state_rev,
                })
            }
            "robot.highlight_joints" => {
                let mut names: Vec<String> = Vec::new();
                for name in cmd
                    .args
                    .get("names")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                {
                    if !self.joint_limits.contains_key(name) {
                        return Err(AgentError::InvalidArgs(format!(
                            "unknown joint `{name}`"
                        )));
                    }
                    if !names.iter().any(|existing| existing == name) {
                        names.push(name.to_owned());
                    }
                }
                self.highlighted_joints = names.clone();
                json!({ "highlighted_joints": names, "state_rev": self.state_rev })
            }
            "robot.set_joint_positions" => {
                let map = cmd
                    .args
                    .get("joint_rad_map")
                    .and_then(Value::as_object)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `joint_rad_map` object".into()))?;
                let mut clamped_out = serde_json::Map::new();
                let mut pose = self.joint_positions_rad.clone();
                for (joint, val) in map {
                    let req = val
                        .as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| AgentError::InvalidArgs(format!("non-finite angle for `{joint}`")))?;
                    let Some(spec) = self.joint_limits.get(joint) else {
                        return Err(AgentError::InvalidArgs(format!("unknown joint `{joint}`")));
                    };
                    let clamped = req.clamp(
                        spec.lower_rad.unwrap_or(f64::NEG_INFINITY),
                        spec.upper_rad.unwrap_or(f64::INFINITY),
                    );
                    if !(clamped as f32).is_finite() {
                        return Err(AgentError::InvalidArgs(
                            "Angle exceeds preview precision".into(),
                        ));
                    }
                    pose.insert(joint.clone(), clamped);
                    clamped_out.insert(
                        joint.clone(),
                        json!({
                            "requested_rad": req,
                            "applied_rad": clamped,
                            "clamped": (clamped - req).abs() > 1e-9,
                        }),
                    );
                }
                self.joint_positions_rad = pose;
                self.pending_pose = true;
                self.state_rev += 1;
                json!({ "joints": clamped_out, "state_rev": self.state_rev })
            }
            "robot.import_calibration" | "robot.clear_calibration" => {
                if self.robot != "Nano" {
                    return Err(AgentError::InvalidArgs(
                        "Select Nano to change camera calibration".into(),
                    ));
                }
                let (path, profile) = if cmd.op == "robot.import_calibration" {
                    let path = cmd.args["path"]
                        .as_str()
                        .ok_or_else(|| AgentError::InvalidArgs("missing path".into()))?;
                    (
                        Some(path.to_owned()),
                        self.validate_survey(Path::new(path))?,
                    )
                } else {
                    (None, Value::Null)
                };
                let root = self
                    .profile_root
                    .as_deref()
                    .ok_or_else(|| AgentError::InvalidArgs("Missing robot workspace".into()))?;
                crate::api::aisle::save_selection(root, "nano-camera-profile.json", &profile)
                    .map_err(|e| AgentError::Protocol(e.to_string()))?;
                self.profile_sha = profile["survey_sha256"].as_str().map(str::to_owned);
                self.calibration_path = path;
                self.reload_calibration = true;
                self.state_rev += 1;
                json!({ "calibration_path": self.calibration_path, "survey_sha256":self.profile_sha, "state_rev": self.state_rev })
            }
            "robot.run_hardware_preflight" => {
                let endpoint = cmd.args["endpoint"].as_str().unwrap_or_default();
                let (interface, domain) = crate::api::aisle::parse_device_endpoint(endpoint)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                let robot = cmd.args["robot"].as_str().unwrap_or(&self.robot);
                if self.robot != "G1"
                    || !(robot.eq_ignore_ascii_case("G1")
                        || robot.eq_ignore_ascii_case("Unitree G1"))
                {
                    return Err(AgentError::InvalidArgs(
                        "Live DDS preflight is available only for the selected G1".into(),
                    ));
                }
                if self.preflight_job.is_some() {
                    return Err(AgentError::InvalidArgs(
                        "A device observation is already running".into(),
                    ));
                }
                let endpoint_str = format!("{interface}@{domain}");
                let result = json!({
                    "status": "authorized",
                    "read_only": true,
                    "endpoint": endpoint_str,
                    "robot": self.robot,
                    "physical_qualification": false,
                });
                self.last_preflight = Some(result.clone());
                self.pending_preflight_endpoint = Some(endpoint_str);
                self.state_rev += 1;
                inv.pages.push("aisle_evidence".into());
                result
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

// ============================================================================
// TaskStore (`task.*`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ControllerRevisionRecord {
    pub index: usize,
    pub instruction: String,
    pub provider: String,
    pub onboard_rgb: Option<bool>,
    pub bound_task_sha: Option<String>,
    pub summary: String,
}

pub struct TaskStore {
    survey: Survey,
    pub active_robot: String,
    pub bound_task: Option<BoundTask>,
    pub bound_task_sha: Option<String>,
    pub last_saved_task_id: Option<String>,
    pub selected_skill_sha: Option<String>,
    pub revisions: Vec<ControllerRevisionRecord>,
    pub selected_revision: Option<usize>,
    pub pending_prepare_request: Option<(String, String, bool, Option<bool>)>,
    pub pending_revision: Option<usize>,
    revision_paths: Vec<PathBuf>,
    active_provider: Option<String>,
    preparing: bool,
    busy: bool,
    last_error: Option<String>,
    state_rev: u64,
}

impl TaskStore {
    pub fn new(aisle_root: PathBuf) -> Self {
        let survey = Survey::new(aisle_root.join("survey"));
        let mut s = Self {
            survey,
            active_robot: "Nano".into(),
            bound_task: None,
            bound_task_sha: None,
            last_saved_task_id: None,
            selected_skill_sha: None,
            revisions: Vec::new(),
            selected_revision: None,
            pending_prepare_request: None,
            pending_revision: None,
            revision_paths: Vec::new(),
            active_provider: None,
            preparing: false,
            busy: false,
            last_error: None,
            state_rev: 1,
        };
        s.refresh_active_binding();
        s
    }

    pub fn refresh_active_binding(&mut self) {
        if let Ok(Some((sha, path))) = self.survey.active_task_for(&self.active_robot) {
            if let Ok(bytes) = fs::read(path) {
                if let Ok(task) = serde_json::from_slice::<BoundTask>(&bytes) {
                    self.bound_task = Some(task);
                    self.bound_task_sha = Some(sha);
                    return;
                }
            }
        }
        self.bound_task = None;
        self.bound_task_sha = None;
    }

    pub fn set_robot(&mut self, robot: &str) {
        let norm = if robot.eq_ignore_ascii_case("G1") { "G1" } else { "Nano" };
        if self.active_robot != norm {
            self.active_robot = norm.into();
            self.revisions.clear();
            self.revision_paths.clear();
            self.selected_revision = None;
            self.refresh_active_binding();
            self.state_rev += 1;
        }
    }

    pub fn sync_workbench(&mut self, w: &Workbench, bound: Option<&str>, provider: &str) {
        self.set_robot(w.robot.name());
        self.active_provider = Some(provider.to_owned());
        self.busy = w.busy();
        if self.bound_task_sha.as_deref() != bound {
            let old = self.bound_task_sha.clone();
            self.refresh_active_binding();
            if self.bound_task_sha != old {
                self.state_rev += 1;
            }
        }
        if self.preparing && self.pending_prepare_request.is_none() && !w.busy() {
            self.preparing = false;
            self.last_error = w.error.clone();
            self.state_rev += 1;
        }
        let selected = w.revision_index();
        if self.revision_paths != w.revisions || self.selected_revision != selected {
            self.revision_paths.clone_from(&w.revisions);
            self.revisions = w
                .revisions
                .iter()
                .enumerate()
                .map(|(index, path)| {
                    let plan = read_json_file(path).unwrap_or_default();
                    ControllerRevisionRecord {
                        index,
                        instruction: plan["task"]
                            .as_str()
                            .or_else(|| plan["title"].as_str())
                            .unwrap_or_default()
                            .into(),
                        provider: plan["provider"]
                            .as_str()
                            .or_else(|| plan["outer_agent"].as_str())
                            .unwrap_or("unknown")
                            .into(),
                        onboard_rgb: plan["perception_mode"].as_str().map(|s| s == "onboard_rgb"),
                        bound_task_sha: plan["bound_task_sha256"].as_str().map(str::to_owned),
                        summary: plan["kind"].as_str().unwrap_or("Unavailable").into(),
                    }
                })
                .collect();
            self.selected_revision = selected;
            self.state_rev += 1;
        }
    }

    pub(super) fn changing_controller(&self) -> bool {
        self.preparing || self.pending_revision.is_some()
    }

    pub fn prepared_controller_ready(&self) -> bool {
        !self.preparing
            && self.pending_revision.is_none()
            && self
                .selected_revision
                .and_then(|i| self.revisions.get(i))
                .is_some_and(|rev| {
                    rev.bound_task_sha == self.bound_task_sha && rev.summary != "Unavailable"
                })
    }

    fn compute_binding_candidates(&self) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
        let scenes = self.survey.scenes().unwrap_or_default();
        let saved_scenes: Vec<Value> = scenes
            .iter()
            .map(|s| {
                json!({
                    "id": s.id,
                    "revision": s.revision,
                    "name": s.name,
                    "instance_count": s.instances.len(),
                })
            })
            .collect();
        let mut pickups = Vec::new();
        let mut surfaces = Vec::new();
        if let Some(latest) = scenes.last() {
            if let Ok(assets) = self.survey.pinned_assets(latest) {
                for inst in &latest.instances {
                    if let Some(a) = assets.get(&inst.asset) {
                        if a.physics.graspable.value && a.physics.movable.value {
                            pickups.push(json!({
                                "scene_id": latest.id,
                                "scene_revision": latest.revision,
                                "instance_id": inst.id,
                                "name": inst.name,
                                "appearance": a.physics.appearance.value,
                            }));
                        }
                        if !a.physics.movable.value {
                            for surf in &a.geometry.surfaces {
                                surfaces.push(json!({
                                    "scene_id": latest.id,
                                    "scene_revision": latest.revision,
                                    "instance_id": inst.id,
                                    "instance_name": inst.name,
                                    "surface": surf.name,
                                    "appearance": a.physics.appearance.value,
                                }));
                            }
                        }
                    }
                }
            }
        }
        (saved_scenes, pickups, surfaces)
    }
}

impl AgentControllable for TaskStore {
    fn snapshot(&self) -> Value {
        let (saved_scenes, valid_pickups, valid_surfaces) = self.compute_binding_candidates();
        let binding_matches = match (
            self.selected_revision.and_then(|i| self.revisions.get(i)),
            &self.bound_task_sha,
        ) {
            (Some(rev), sha) => &rev.bound_task_sha == sha,
            (None, _) => false,
        };
        json!({
            "state_rev": self.state_rev,
            "robot": self.active_robot,
            "saved_scenes": saved_scenes,
            "valid_pickups": valid_pickups,
            "valid_surfaces": valid_surfaces,
            "bound_task_sha": self.bound_task_sha,
            "bound_task_name": self.survey.active_task_name_for(&self.active_robot),
            "bound_task": self.bound_task.as_ref().map(|t| json!({
                "schema": t.schema,
                "robot": t.robot,
                "name": self.survey.active_task_name_for(&t.robot),
                "instruction": t.instruction,
                "scene_id": t.scene.id,
                "scene_revision": t.scene.revision,
                "scene_name": t.scene.name,
            })),
            "selected_skill_sha": self.selected_skill_sha,
            "binding_matches_controller": binding_matches,
            "controller_ready": self.prepared_controller_ready(),
            "preparing": self.preparing,
            "last_prepare_error": self.last_error,
            "prepared_revisions": self.revisions,
            "selected_revision": self.selected_revision,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("task.get_state", "task", "Return saved scenes, saved tasks, scene objects & placement surfaces, active BoundTask, skill pin, and prepared controller revisions.", json!({"type":"object","properties":{}})),
            spec_ro("task.diff_revisions", "task", "Compare two prepared controller revisions by index.", json!({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]})),
            spec_mut("task.bind_scene", "task", "Bind a saved scene revision with a general natural-language task goal (or explicit pickup/standing goal) and activate the BoundTask on disk.", json!({"type":"object","properties":{"scene_ref":{"type":"object"},"task_id":{"type":"string"},"goal":{"type":"object"},"instruction":{"type":"string"},"target_objects":{"type":"array","items":{"type":"string"}},"target_surfaces":{"type":"array","items":{"type":"string"}},"criteria":{"type":"array","items":{"type":"string"}},"expected_state_rev":{"type":"integer"}},"required":["scene_ref","instruction","expected_state_rev"]})),
            spec_mut("task.save", "task", "Create or save a new revision of a SavedTask in the Task Library with unique name enforcement.", json!({"type":"object","properties":{"id":{"type":"string"},"revision":{"type":"integer"},"name":{"type":"string"},"instruction":{"type":"string"},"scene_ref":{"type":"object"},"target_objects":{"type":"array","items":{"type":"string"}},"target_surfaces":{"type":"array","items":{"type":"string"}},"criteria":{"type":"array","items":{"type":"string"}},"save_as":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["name","instruction","expected_state_rev"]})),
            spec_mut("task.delete", "task", "Delete a SavedTask from the Task Library by id or name.", json!({"type":"object","properties":{"id":{"type":"string"},"name":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_mut("task.clear_binding", "task", "Clear the active scene task binding.", json!({"type":"object","properties":{"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_mut("task.select_skill", "task", "Pin or unpin an installed Octos skill package SHA256 for Task execution.", json!({"type":"object","properties":{"package_sha256":{"type":["string","null"]},"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_compute("task.prepare_controller", "task", "Prepare or revise a task controller for the active robot and bound scene.", json!({"type":"object","properties":{"instruction":{"type":"string"},"provider":{"type":"string"},"onboard_rgb":{"type":"boolean","description":"Use onboard perception for Nano transfers. Visual approach always requires RGB. Omit to use controller defaults."},"revise":{"type":"boolean"}},"required":["instruction"]}), "Prepares a task controller for simulation"),
            spec_mut("task.select_revision", "task", "Select a specific prepared controller revision index.", json!({"type":"object","properties":{"index":{"type":"integer"},"expected_state_rev":{"type":"integer"}},"required":["index","expected_state_rev"]})),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_task".into(), "aisle_run".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: false,
        };
        let payload = match cmd.op.as_str() {
            "task.get_state" => {
                inv.refresh_pipeline_badges = false;
                self.snapshot()
            }
            "task.diff_revisions" => {
                inv.refresh_pipeline_badges = false;
                let a = cmd.args.get("a").and_then(Value::as_u64).unwrap_or(0) as usize;
                let b = cmd.args.get("b").and_then(Value::as_u64).unwrap_or(0) as usize;
                let ra = self
                    .revisions
                    .get(a)
                    .ok_or_else(|| AgentError::InvalidArgs(format!("missing revision {a}")))?;
                let rb = self
                    .revisions
                    .get(b)
                    .ok_or_else(|| AgentError::InvalidArgs(format!("missing revision {b}")))?;
                json!({
                    "a": ra,
                    "b": rb,
                    "instruction_changed": ra.instruction != rb.instruction,
                    "provider_changed": ra.provider != rb.provider,
                    "binding_changed": ra.bound_task_sha != rb.bound_task_sha,
                })
            }
            "task.bind_scene" => {
                let scene_ref = cmd
                    .args
                    .get("scene_ref")
                    .ok_or_else(|| AgentError::InvalidArgs("missing `scene_ref`".into()))?;
                let id = scene_ref
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("`scene_ref.id` required".into()))?;
                let revision = scene_ref
                    .get("revision")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| AgentError::InvalidArgs("`scene_ref.revision` required".into()))?;
                let pin = Revision {
                    id: id.to_owned(),
                    revision,
                };
                let instruction = cmd
                    .args
                    .get("instruction")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `instruction`".into()))?;
                let goal = cmd.args.get("goal").unwrap_or(&Value::Null);
                let task = if goal.get("standing").is_some() {
                    let mut reach = StandingReach::default();
                    if let Some(st) = goal.get("standing") {
                        if let Some(j) = st.get("joint").and_then(Value::as_str) {
                            reach.joint = j.to_owned();
                        }
                        if let Some(d) = st.get("delta_rad").and_then(Value::as_f64) {
                            reach.delta_rad = d;
                        }
                        if let Some(imp) = st.get("impact") {
                            reach.impact = Impact {
                                mass_kg: imp.get("mass_kg").and_then(Value::as_f64).unwrap_or(0.25),
                                speed_m_s: imp.get("speed_m_s").and_then(Value::as_f64).unwrap_or(1.20),
                                lateral_m: imp.get("lateral_m").and_then(Value::as_f64).unwrap_or(0.0),
                            };
                        }
                    }
                    self.survey
                        .bind_standing(&pin, instruction, reach)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?
                } else if let (Some(pickup), Some(placement_v)) = (
                    goal.get("pickup").and_then(Value::as_str),
                    goal.get("placement"),
                ) {
                    let placement = Support {
                        instance: placement_v
                            .get("instance")
                            .and_then(Value::as_str)
                            .ok_or_else(|| AgentError::InvalidArgs("missing `goal.placement.instance`".into()))?
                            .to_owned(),
                        surface: placement_v
                            .get("surface")
                            .and_then(Value::as_str)
                            .unwrap_or("tabletop")
                            .to_owned(),
                    };
                    self.survey
                        .bind_pickup(&pin, instruction, pickup, &placement)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?
                } else {
                    let str_list = |key: &str| -> Vec<String> {
                        cmd.args
                            .get(key)
                            .or_else(|| goal.get(key))
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    self.survey
                        .bind_general_task(
                            &pin,
                            &self.active_robot,
                            instruction,
                            str_list("target_objects"),
                            str_list("target_surfaces"),
                            str_list("criteria"),
                        )
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?
                };
                let source_task_id = cmd
                    .args
                    .get("task_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .or_else(|| {
                        let last = self.last_saved_task_id.as_deref()?;
                        let saved = self.survey.latest_saved_task(last).ok().flatten()?;
                        (saved.robot.eq_ignore_ascii_case(&task.robot)
                            && saved.instruction.trim() == task.instruction.trim())
                        .then_some(saved.id)
                    })
                    .or_else(|| {
                        self.survey
                            .saved_tasks()
                            .ok()?
                            .into_iter()
                            .filter(|t| {
                                (t.robot.eq_ignore_ascii_case(&task.robot)
                                    || t.robot.eq_ignore_ascii_case("Any"))
                                    && t.instruction.trim() == task.instruction.trim()
                            })
                            .max_by_key(|t| {
                                let scene_score: u8 = match &t.scene {
                                    Some(p) if p.id == pin.id && p.revision == pin.revision => 3,
                                    Some(p) if p.id == pin.id => 2,
                                    None => 1,
                                    Some(_) => 0,
                                };
                                let robot_score =
                                    u8::from(t.robot.eq_ignore_ascii_case(&task.robot));
                                (scene_score, robot_score, t.revision)
                            })
                            .map(|t| t.id)
                    });
                let sha = if let Some(task_id) = source_task_id.as_deref() {
                    self.survey.activate_task_from(&task, task_id)
                } else {
                    self.survey.activate_task(&task)
                }
                .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                let task_name = self.survey.active_task_name_for(&self.active_robot);
                self.bound_task = Some(task);
                self.bound_task_sha = Some(sha.clone());
                self.state_rev += 1;
                json!({
                    "bound_task_sha": sha,
                    "task_name": task_name,
                    "robot": self.active_robot,
                    "scene_id": id,
                    "scene_revision": revision,
                    "state_rev": self.state_rev,
                })
            }
            "task.save" => {
                let name = cmd
                    .args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `name`".into()))?;
                let instruction = cmd
                    .args
                    .get("instruction")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `instruction`".into()))?;
                let save_as = cmd
                    .args
                    .get("save_as")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let scene = cmd.args.get("scene_ref").and_then(|sr| {
                    Some(Revision {
                        id: sr.get("id")?.as_str()?.to_owned(),
                        revision: sr.get("revision")?.as_u64()?,
                    })
                });
                let str_list = |key: &str| -> Vec<String> {
                    cmd.args
                        .get(key)
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let draft = crate::survey::task::SavedTask {
                    id: cmd.args.get("id").and_then(Value::as_str).unwrap_or("").to_owned(),
                    revision: cmd.args.get("revision").and_then(Value::as_u64).unwrap_or(0),
                    parent: None,
                    name: name.to_owned(),
                    robot: self.active_robot.clone(),
                    scene,
                    instruction: instruction.to_owned(),
                    target_objects: str_list("target_objects"),
                    target_surfaces: str_list("target_surfaces"),
                    success_criteria: str_list("criteria"),
                    judge_predicates: cmd
                        .args
                        .get("judge_predicates")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                    robot_start: cmd.args.get("robot_start").and_then(|v| {
                        let a = v.as_array()?;
                        Some([
                            a.first()?.as_f64()?,
                            a.get(1)?.as_f64()?,
                            a.get(2).and_then(Value::as_f64).unwrap_or(0.0),
                        ])
                    }),
                    timeout_s: cmd.args.get("timeout_s").and_then(Value::as_u64),
                    record_video: cmd
                        .args
                        .get("record_video")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    video_fps: cmd
                        .args
                        .get("video_fps")
                        .and_then(Value::as_u64)
                        .map(|v| (v as u32).clamp(1, 60))
                        .unwrap_or(20),
                };
                let saved = self
                    .survey
                    .save_task_doc(&draft, save_as)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                // If the newly saved library task matches the currently active bound task,
                // link active-task.source to it so the studio header reflects the saved name
                // immediately without altering the bound task hash or invalidating the controller.
                if let Ok(Some(active_bound)) =
                    self.survey.active_bound_task_for(&self.active_robot)
                {
                    let scene_matches = saved.scene.as_ref().is_none_or(|p| {
                        p.id == active_bound.scene.id && p.revision == active_bound.scene.revision
                    });
                    if (saved.robot.eq_ignore_ascii_case(&active_bound.robot)
                        || saved.robot.eq_ignore_ascii_case("Any"))
                        && saved.instruction.trim() == active_bound.instruction.trim()
                        && scene_matches
                    {
                        let _ = self.survey.activate_task_from(&active_bound, &saved.id);
                    }
                }
                self.last_saved_task_id = Some(saved.id.clone());
                self.state_rev += 1;
                json!({
                    "id": saved.id,
                    "revision": saved.revision,
                    "name": saved.name,
                    "state_rev": self.state_rev,
                })
            }
            "task.delete" => {
                let query = cmd
                    .args
                    .get("id")
                    .or_else(|| cmd.args.get("name"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `id` or `name`".into()))?;
                let tasks = self
                    .survey
                    .saved_tasks()
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                let target = tasks
                    .iter()
                    .find(|t| t.id.eq_ignore_ascii_case(query) || t.name.eq_ignore_ascii_case(query))
                    .ok_or_else(|| AgentError::InvalidArgs(format!("Saved task '{query}' not found")))?;
                self.survey
                    .delete_task_doc(&target.id)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                if self.last_saved_task_id.as_deref() == Some(target.id.as_str()) {
                    self.last_saved_task_id = None;
                }
                if self
                    .survey
                    .active_task_source_for(&self.active_robot)
                    .ok()
                    .flatten()
                    .as_deref()
                    == Some(target.id.as_str())
                {
                    let _ = self.survey.clear_active_task_for(&self.active_robot);
                    self.bound_task = None;
                    self.bound_task_sha = None;
                }
                self.state_rev += 1;
                json!({
                    "deleted": target.id,
                    "name": target.name,
                    "state_rev": self.state_rev,
                })
            }
            "task.clear_binding" => {
                self.survey
                    .clear_active_task_for(&self.active_robot)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.bound_task = None;
                self.bound_task_sha = None;
                self.state_rev += 1;
                json!({ "cleared": true, "state_rev": self.state_rev })
            }
            "task.select_skill" => {
                let skill_id = cmd
                    .args
                    .get("skill_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty());
                let sha = cmd
                    .args
                    .get("package_sha256")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty());
                let studio = crate::runtime::root();
                let aisle_root = crate::runtime::user_data().join("aisle");
                let state_dir = aisle_root.join("spec-skills");
                if skill_id.is_none() && sha.is_none() {
                    let _ = crate::api::skill_registry::clear(
                        &studio,
                        &aisle_root,
                        &state_dir,
                        &self.active_robot,
                    );
                    self.selected_skill_sha = None;
                } else {
                    let lookup = skill_id.or(sha).unwrap_or("");
                    match crate::api::skill_registry::select(
                        &studio,
                        &aisle_root,
                        &state_dir,
                        &self.active_robot,
                        lookup,
                        sha,
                    ) {
                        Ok(cat) => {
                            self.selected_skill_sha =
                                cat.selected.as_ref().map(|e| e.package_sha256.clone());
                        }
                        Err(e) => return Err(AgentError::InvalidArgs(e.to_string())),
                    }
                }
                self.state_rev += 1;
                json!({ "selected_skill_sha": self.selected_skill_sha, "state_rev": self.state_rev })
            }
            "task.prepare_controller" => {
                let instruction = cmd
                    .args
                    .get("instruction")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `instruction`".into()))?;
                let provider = cmd
                    .args
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or("reference")
                    .to_owned();
                let provider = provider.trim().to_ascii_lowercase();
                if provider != "reference"
                    && !matches!(provider.as_str(), "octos" | "octos-deepseek")
                    && self.active_provider.as_deref() != Some(&provider)
                {
                    return Err(AgentError::InvalidArgs(format!(
                        "Provider {provider} is not active. Select it in agent setup first."
                    )));
                }
                if self.busy || self.preparing || self.pending_revision.is_some() {
                    return Err(AgentError::InvalidArgs("The workbench is busy".into()));
                }
                let revise = cmd.args["revise"].as_bool().unwrap_or(false);
                if revise && !self.prepared_controller_ready() {
                    return Err(AgentError::InvalidArgs(
                        "Select a prepared controller to revise".into(),
                    ));
                }
                let onboard_rgb = cmd
                    .args
                    .get("onboard_rgb")
                    .map(|v| {
                        v.as_bool().ok_or_else(|| {
                            AgentError::InvalidArgs("Expected onboard_rgb to be a boolean".into())
                        })
                    })
                    .transpose()?;
                if onboard_rgb == Some(true) && self.active_robot != "Nano" {
                    return Err(AgentError::InvalidArgs("Onboard RGB requires Nano".into()));
                }
                self.pending_prepare_request = Some((
                    instruction.to_owned(),
                    provider.clone(),
                    revise,
                    onboard_rgb,
                ));
                self.preparing = true;
                self.last_error = None;
                self.state_rev += 1;
                json!({ "status": "prepare_requested", "requested_provider": provider,
                    "requested_onboard_rgb": cmd.args["onboard_rgb"], "state_rev": self.state_rev })
            }
            "task.select_revision" => {
                let idx = cmd
                    .args
                    .get("index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `index`".into()))?
                    as usize;
                if idx >= self.revisions.len() {
                    return Err(AgentError::InvalidArgs(format!(
                        "revision index {idx} out of range (len={})",
                        self.revisions.len()
                    )));
                }
                if self.busy || self.preparing || self.pending_revision.is_some() {
                    return Err(AgentError::InvalidArgs("The workbench is busy".into()));
                }
                self.pending_revision = Some(idx);
                self.state_rev += 1;
                json!({ "requested_revision": idx, "state_rev": self.state_rev })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

// ============================================================================
// RunStore / ExperimentStore (`run.*`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchTrialRecord {
    pub id: String,
    pub run_id: String,
    pub parent_run_id: Option<String>,
    pub parent_batch_id: Option<String>,
    pub outcome: Value,
    pub reason: String,
    pub seed: u64,
    pub worker: String,
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchJobRecord {
    pub batch_id: String,
    pub status: String,
    pub name: String,
    pub worker: String,
    pub trials: Vec<BatchTrialRecord>,
}

pub struct RunStore {
    aisle_root: PathBuf,
    pub config: Value,
    pub sim_running: bool,
    pub sim_worker: String,
    pub batches: Vec<BatchJobRecord>,
    pub pending_sim_action: Option<String>,
    pub pending_sim_tx: Option<String>,
    pub pending_batch: Option<(PathBuf, Option<String>)>,
    show_config: bool,
    experiment_error: Option<String>,
    progress: Value,
    viewport_fps: Option<(std::time::Instant, f64)>,
    target_fps: Option<u32>,
    worker_probe: Option<Value>,
    prepared: Option<PathBuf>,
    prepared_sha: Option<String>,
    compliant: bool,
    busy: bool,
    state_rev: u64,
}

fn read_json_file(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

impl RunStore {
    pub fn new(aisle_root: PathBuf) -> Self {
        for entry in fs::read_dir(aisle_root.join("experiments"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let folder = entry.path();
            if folder.is_dir() && !folder.is_symlink() {
                if let Err(e) = native_batch::recover_interrupted(&folder) {
                    log::warn!("Leaving local batch {} untouched: {e}", folder.display());
                }
            }
        }
        let saved = read_json_file(&aisle_root.join("experiments/active-config.json"));
        let mut store = Self {
            aisle_root,
            config: json!({
                "name": "Experiment sweep",
                "worker": "local",
                "repeats": 4,
                "seed_mode": "sequential",
                "base_seed": 42,
                "seeds": [42, 43, 44, 45],
                "record_cameras": true,
                "record_robot_trace": true,
                "record_agent_history": true,
                "custom_features": [],
            }),
            sim_running: false,
            sim_worker: "local".into(),
            batches: Vec::new(),
            pending_sim_action: None,
            pending_sim_tx: None,
            pending_batch: None,
            show_config: false,
            experiment_error: None,
            progress: Value::Null,
            viewport_fps: None,
            target_fps: None,
            worker_probe: None,
            prepared: None,
            prepared_sha: None,
            compliant: false,
            busy: false,
            state_rev: 1,
        };
        let mut cfg = store.config.clone();
        if let Some(saved) = saved.filter(Value::is_object) {
            if saved["worker"].as_str().unwrap_or("local") == "local" {
                cfg = saved;
                store.show_config = true;
            }
        }
        if let Ok(config) = Self::normalize_config(cfg) {
            store.config = config;
        } else {
            store.show_config = false;
        }
        store
    }

    // Accept the original socket aliases and the experiment editor's saved
    // JSON. Both readers must see the same counts, seeds and logging switches.
    fn normalize_config(mut cfg: Value) -> Result<Value, AgentError> {
        let bad = |msg: &str| AgentError::InvalidArgs(msg.into());
        if !cfg.is_object() || !cfg["name"].as_str().is_some_and(|s| !s.trim().is_empty()) {
            return Err(bad("Name the experiment"));
        }
        if cfg["repeat_count"].is_null() {
            cfg["repeat_count"] = cfg["repeats"].clone();
        }
        cfg["repeats"] = cfg["repeat_count"].clone();
        if cfg["seed_mode"] == "sequential" {
            cfg["seed_mode"] = json!("sequence");
        }
        if cfg["worker"].is_null() {
            cfg["worker"] = json!("local");
        }
        if cfg["parameters"].is_null() {
            cfg["parameters"] = cfg["custom_features"].clone();
        }
        if !cfg["parameters"].is_array() {
            return Err(bad("Expected an array of experiment parameters"));
        }
        cfg["custom_features"] = cfg["parameters"].clone();
        if cfg["overrides"].is_null() {
            cfg["overrides"] = json!({});
        }
        let valid_overrides = cfg["overrides"].as_object().is_some_and(|fields| {
            fields.iter().all(|(i, values)| {
                i.parse::<u32>().is_ok_and(|n| n > 0)
                    && values.as_object().is_some_and(|channels| {
                        channels.iter().all(|(key, v)| {
                            matches!(key.as_str(), "agent_history" | "robot_trace")
                                && v.is_boolean()
                        })
                    })
            })
        });
        if !valid_overrides || !cfg["record_cameras"].is_boolean() {
            return Err(bad("Invalid recording overrides or camera switch"));
        }
        if cfg["recording"].is_null() {
            cfg["recording"] = json!({});
        }
        if !cfg["recording"].is_object() {
            return Err(bad("Invalid recording config"));
        }
        for (key, alias) in [
            ("agent_history", "record_agent_history"),
            ("robot_trace", "record_robot_trace"),
        ] {
            let v = cfg["recording"]
                .get(key)
                .or_else(|| cfg.get(alias))
                .and_then(Value::as_bool)
                .ok_or_else(|| bad("Recording switches must be boolean"))?;
            cfg["recording"][key] = json!(v);
            cfg[alias] = json!(v);
        }
        if cfg["seed_mode"] != "explicit" && cfg["base_seed"].as_u64().is_none() {
            return Err(bad("Enter an unsigned 32-bit base seed"));
        }
        let seeds = native_batch::seeds(&cfg).map_err(AgentError::InvalidArgs)?;
        if seeds.iter().any(|&s| s > u32::MAX as u64) {
            return Err(bad("Enter unsigned 32-bit seeds"));
        }
        if cfg["seed_mode"] != "explicit" {
            cfg.as_object_mut().unwrap().remove("seeds");
        }
        Ok(cfg)
    }

    pub fn take_config_for_editor(&mut self) -> Option<Value> {
        std::mem::take(&mut self.show_config).then(|| self.config.clone())
    }

    pub fn observe_editor(
        &mut self,
        input: Result<Value, String>,
        saved: bool,
    ) -> Result<(), AgentError> {
        if self.show_config {
            return Ok(());
        }
        let cfg = input
            .map_err(AgentError::InvalidArgs)
            .and_then(Self::normalize_config);
        let error = cfg.as_ref().err().map(ToString::to_string);
        if self.experiment_error != error {
            self.experiment_error = error;
            self.state_rev += 1;
        }
        if let Ok(config) = cfg {
            if saved && config["worker"] == "local" {
                self.persist_config(&config)?;
            }
            if self.config != config {
                self.config = config;
                self.state_rev += 1;
            }
        }
        Ok(())
    }

    pub fn observe_viewport(&mut self, fps: Option<f64>) {
        self.viewport_fps = fps.map(|v| (std::time::Instant::now(), v));
    }

    pub fn observe_worker(&mut self, probe: Option<Value>) {
        self.worker_probe = probe;
    }

    fn worker_status(&self) -> Vec<Value> {
        let aliases =
            crate::api::aisle::registered_worker_aliases().unwrap_or_else(|_| vec!["local".into()]);
        aliases.into_iter().map(|alias| {
            if alias=="local" {
                return json!({"alias":"local","remote":false,"compatible":true,"free_slots":null});
            }
            if let Some(measured)=self.worker_probe.as_ref().filter(|w| w["alias"]==alias) {
                return measured.clone();
            }
            json!({"alias":alias,"remote":true,"compatible":null,"free_slots":null})
        }).collect()
    }

    pub fn sync_workbench(&mut self, w: &Workbench, ready: bool) {
        if w.running_local_trial() {
            self.progress.clone_from(&w.progress);
            self.target_fps = (w.live_view.cadence_basis()
                == crate::api::aisle::LiveCadenceBasis::Fps)
                .then(|| w.live_view.target_fps());
        } else {
            self.progress = Value::Null;
            self.viewport_fps = None;
            self.target_fps = None;
        }
        let prepared = w.prepared.as_ref().filter(|_| ready);
        if self.prepared.as_ref() != prepared
            || self.prepared_sha.as_deref() != w.prepared_digest()
            || self.compliant != w.compliant
            || self.sim_running != w.running_local_trial()
            || self.busy != w.busy()
        {
            if self.prepared.as_ref() != prepared {
                self.worker_probe = None;
            }
            self.prepared = prepared.cloned();
            self.prepared_sha = w.prepared_digest().map(str::to_owned);
            self.compliant = w.compliant;
            self.sim_running = w.running_local_trial();
            self.busy = w.busy();
            self.state_rev += 1;
        }
    }

    pub(super) fn workbench_in_use(&self) -> bool {
        self.busy || self.pending_sim_action.as_deref() == Some("start")
    }

    pub(super) fn changing_setup(&mut self) {
        if self.prepared.take().is_some() {
            self.prepared_sha = None;
            self.state_rev += 1;
        }
    }

    pub fn stop_all_runs(&mut self) -> Value {
        let count = native_batch::stop_all(&self.aisle_root);
        let pending = count > 0 || self.busy || self.sim_running;
        self.pending_sim_action = Some("stop".into());
        self.pending_sim_tx = None;
        self.state_rev += 1;
        json!({"stopped": !pending, "status": if pending {"stop_requested"} else {"idle"},
               "batches_signalled": count, "state_rev": self.state_rev})
    }

    pub fn configured_batch_count(&self) -> u64 {
        self.config["repeats"].as_u64().unwrap_or(1)
    }

    fn batch_config(&self, args: &Value) -> Result<Value, AgentError> {
        if !args.is_object() {
            return Err(AgentError::InvalidArgs(
                "Batch arguments must be a JSON object".into(),
            ));
        }
        if let Some(message) = &self.experiment_error {
            return Err(AgentError::InvalidArgs(message.clone()));
        }
        if args["remote_fleet"] == true
            || args["worker"]
                .as_str()
                .or_else(|| self.config["worker"].as_str())
                .unwrap_or("local")
                != "local"
        {
            return Err(AgentError::InvalidArgs(
                "Only the local simulator is available for this command".into(),
            ));
        }
        let mut cfg = self.config.clone();
        let seeds = args.get("seeds");
        let count = args["trial_count"]
            .as_u64()
            .or_else(|| seeds.and_then(Value::as_array).map(|a| a.len() as u64))
            .unwrap_or_else(|| self.configured_batch_count());
        cfg["repeat_count"] = json!(count);
        cfg["repeats"] = json!(count);
        if let Some(seeds) = seeds {
            cfg["seed_mode"] = json!("explicit");
            cfg["seeds"] = seeds.clone();
        }
        cfg["controller_sha256"] = json!(self.prepared_sha);
        Self::normalize_config(cfg)
    }

    fn prepared(&self) -> Result<&Path, AgentError> {
        self.prepared
            .as_deref()
            .filter(|p| p.is_file())
            .ok_or_else(|| {
                AgentError::InvalidArgs(
                    "Prepare a controller for the current robot and scene in Task first".into(),
                )
            })
    }

    pub fn refresh_batches(&mut self) {
        let mut batches = Vec::new();
        for entry in fs::read_dir(self.aisle_root.join("experiments"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let folder = entry.path();
            if !folder.is_dir() || folder.is_symlink() {
                continue;
            }
            let Some(doc) = read_json_file(&folder.join("batch.json")) else {
                continue;
            };
            if doc["engine"] != "nexus3d-native" {
                continue;
            }
            let id = entry.file_name().to_string_lossy().into_owned();
            let trials = doc["repetitions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| {
                    let run_id = r["run_id"].as_str()?;
                    Some(BatchTrialRecord {
                        id: format!("{id}:{run_id}"),
                        run_id: run_id.into(),
                        parent_run_id: r["parent_run_id"].as_str().map(str::to_owned),
                        parent_batch_id: r["parent_batch_id"].as_str().map(str::to_owned),
                        seed: r["seed"].as_u64()?,
                        worker: "local".into(),
                        status: r["status"].as_str()?.into(),
                        outcome: r["outcome"].clone(),
                        reason: r["reason"].as_str().unwrap_or_default().into(),
                    })
                })
                .collect();
            batches.push(BatchJobRecord {
                batch_id: id,
                name: doc["configuration"]["name"]
                    .as_str()
                    .unwrap_or("Experiment")
                    .into(),
                status: doc["status"].as_str().unwrap_or("unknown").into(),
                worker: "local".into(),
                trials,
            });
        }
        batches.sort_by(|a, b| a.batch_id.cmp(&b.batch_id));
        if self.batches != batches {
            self.batches = batches;
            self.state_rev += 1;
        }
    }

    fn persist_config(&self, cfg: &Value) -> Result<(), AgentError> {
        let dir = self.aisle_root.join("experiments");
        let tmp = dir.join("active-config.json.tmp");
        fs::create_dir_all(&dir)
            .and_then(|_| fs::write(&tmp, serde_json::to_vec_pretty(cfg)?))
            .and_then(|_| fs::rename(tmp, dir.join("active-config.json")))
            .map_err(|e| AgentError::InvalidArgs(e.to_string()))
    }
}

impl AgentControllable for RunStore {
    fn snapshot(&self) -> Value {
        let batch_controller_error = self
            .prepared
            .as_deref()
            .and_then(|p| native_batch::validate_controller(p).err());
        let experiment_error = self
            .experiment_error
            .clone()
            .or_else(|| batch_controller_error.clone());
        json!({
            "state_rev": self.state_rev,
            "sim_running": self.sim_running,
            "sim_worker": self.sim_worker,
            "controller_ready": self.prepared.is_some(),
            "batch_ready": self.prepared.is_some() && experiment_error.is_none(),
            "batch_running": native_batch::is_active(&self.aisle_root),
            "workers": self.worker_status(),
            "preflight_checks": [
                {"check":"controller_ready","passed":self.prepared.is_some()},
                {"check":"local_simulator_idle","passed":!self.workbench_in_use()},
                {"check":"experiment_valid","passed":experiment_error.is_none()},
                {"check":"batch_controller_supported","passed":self.prepared.is_some() && batch_controller_error.is_none(),"reason":batch_controller_error},
            ],
            "progress": self.progress,
            "fps": self.viewport_fps.filter(|(t,_)| t.elapsed()<std::time::Duration::from_millis(1500)).map(|(_,v)|v),
            "target_fps": self.target_fps,
            "experiment_error": experiment_error,
            "experiment_config": self.config,
            "batches": self.batches,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("run.get_state", "run", "Return preflight status, live simulation status, worker availability, ExperimentConfig, and active batch rows.", json!({"type":"object","properties":{}})),
            spec_ro("run.preview_batch_layouts", "run", "Deterministically preview randomized scene placements for given experiment seeds.", json!({"type":"object","properties":{"seeds":{"type":"array","items":{"type":"integer"}}}})),
            spec_mut("run.configure_experiment", "run", "Patch ExperimentConfig (name, repeats, seeds, rules, start areas, custom features, recording switches).", json!({"type":"object","properties":{"config_patch":{"type":"object"},"expected_state_rev":{"type":"integer"}},"required":["config_patch","expected_state_rev"]})),
            spec_compute("run.start_simulation", "run", "Start a live closed-loop Nexus simulation run on the selected worker.", json!({"type":"object","properties":{"worker":{"type":"string"},"remote_fleet":{"type":"boolean"}}}), "Starts a Nexus simulation run"),
            spec_ro("run.stop", "run", "Stop active simulation and batch jobs cleanly.", json!({"type":"object","properties":{}})),
            spec_compute("run.start_batch", "run", "Launch a multi-seed batch experiment sweep (enforces max_auto_batch_trials=8 and remote fleet approval).", json!({"type":"object","properties":{"trial_count":{"type":"integer"},"seeds":{"type":"array","items":{"type":"integer"}},"worker":{"type":"string"},"remote_fleet":{"type":"boolean"}}}), "Launches a seeded Nexus batch experiment sweep"),
            spec_compute("run.cancel_trial", "run", "Cancel an active or queued batch trial by ID.", json!({"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}), "Cancels a running batch trial"),
            spec_compute("run.retry_trial", "run", "Retry a failed or cancelled batch trial. Returns the new trial id and its parent_id.", json!({"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}), "Retries a batch trial"),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_run".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: false,
        };
        let payload = match cmd.op.as_str() {
            "run.get_state" => {
                self.refresh_batches();
                inv.refresh_pipeline_badges = false;
                self.snapshot()
            }
            "run.preview_batch_layouts" => {
                inv.refresh_pipeline_badges = false;
                let cfg = self.batch_config(&cmd.args)?;
                let seeds = native_batch::seeds(&cfg).map_err(AgentError::InvalidArgs)?;
                let layouts =
                    native_batch::preview(&self.aisle_root, self.prepared()?, &cfg, &seeds)
                        .map_err(AgentError::InvalidArgs)?;
                json!({ "layouts": layouts, "state_rev": self.state_rev })
            }
            "run.configure_experiment" => {
                let patch = cmd
                    .args
                    .get("config_patch")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        AgentError::InvalidArgs("missing `config_patch` object".into())
                    })?;
                let mut cfg = self.config.clone();
                for (k, v) in patch {
                    match k.as_str() {
                        "recording" => {
                            for (channel, value) in v.as_object().ok_or_else(|| {
                                AgentError::InvalidArgs("Expected recording switches".into())
                            })? {
                                cfg["recording"][channel] = value.clone();
                            }
                        }
                        "record_agent_history" => cfg["recording"]["agent_history"] = v.clone(),
                        "record_robot_trace" => cfg["recording"]["robot_trace"] = v.clone(),
                        "custom_features" => cfg["parameters"] = v.clone(),
                        _ => cfg[k] = v.clone(),
                    }
                }
                if cfg["worker"] != "local" || cfg["remote_fleet"] == true {
                    return Err(AgentError::InvalidArgs(
                        "Configure remote workers in the Run panel".into(),
                    ));
                }
                if let Some(seeds) = patch.get("seeds") {
                    if !patch.contains_key("seed_mode") {
                        cfg["seed_mode"] = json!("explicit");
                    }
                    if !patch.contains_key("repeats") {
                        cfg["repeats"] = json!(seeds.as_array().map(Vec::len));
                    }
                }
                if let Some(count) = patch.get("repeat_count") {
                    cfg["repeats"] = count.clone();
                }
                cfg["repeat_count"] = cfg["repeats"].clone();
                let cfg = Self::normalize_config(cfg)?;
                self.persist_config(&cfg)?;
                self.config = cfg;
                self.experiment_error = None;
                self.show_config = true;
                self.state_rev += 1;
                json!({ "experiment_config": self.config, "state_rev": self.state_rev })
            }
            "run.start_simulation" => {
                self.prepared()?;
                if self.busy
                    || self.pending_sim_action.is_some()
                    || cmd.args["remote_fleet"] == true
                    || cmd.args["worker"].as_str().unwrap_or("local") != "local"
                {
                    return Err(AgentError::InvalidArgs(
                        "Select an idle local simulator".into(),
                    ));
                }
                self.sim_worker = "local".into();
                self.pending_sim_action = Some("start".into());
                self.pending_sim_tx = Some(cmd.tx_id.clone());
                self.state_rev += 1;
                json!({"status": "start_requested", "worker": self.sim_worker, "state_rev": self.state_rev})
            }
            "run.stop" => self.stop_all_runs(),
            "run.start_batch" => {
                let cfg = self.batch_config(&cmd.args)?;
                let folder =
                    native_batch::create(&self.aisle_root, self.prepared()?, &cfg, self.compliant)
                        .map_err(AgentError::InvalidArgs)?;
                native_batch::start_from_control(&self.aisle_root, &folder, &cmd.tx_id)
                    .map_err(AgentError::InvalidArgs)?;
                self.pending_batch = Some((folder.clone(), None));
                self.refresh_batches();
                let batch = self
                    .batches
                    .iter()
                    .find(|b| {
                        Some(b.batch_id.as_str()) == folder.file_name().and_then(|s| s.to_str())
                    })
                    .ok_or_else(|| AgentError::InvalidArgs("Cannot read scheduled batch".into()))?;
                json!({"batch": batch, "launched_trials": batch.trials.len(), "state_rev": self.state_rev})
            }
            "run.cancel_trial" | "run.retry_trial" => {
                self.refresh_batches();
                let id = cmd.args["id"]
                    .as_str()
                    .ok_or_else(|| AgentError::InvalidArgs("Missing trial id".into()))?;
                let (batch, trial) = self
                    .batches
                    .iter()
                    .find_map(|b| b.trials.iter().find(|t| t.id == id).map(|t| (b, t)))
                    .ok_or_else(|| AgentError::InvalidArgs(format!("Unknown trial {id}")))?;
                let path = self.aisle_root.join("experiments").join(&batch.batch_id);
                let run_id = native_batch::request_with_origin(
                    &self.aisle_root,
                    &path,
                    &trial.run_id,
                    cmd.op == "run.retry_trial",
                    Some(&cmd.tx_id),
                )
                .map_err(AgentError::InvalidArgs)?;
                let selected = format!("{}:{run_id}", batch.batch_id);
                self.pending_batch = Some((path, Some(run_id)));
                self.refresh_batches();
                let status = self
                    .batches
                    .iter()
                    .flat_map(|b| &b.trials)
                    .find(|t| t.id == selected)
                    .map(|t| &t.status);
                json!({ "id": selected, "parent_id": (selected!=id).then_some(id), "status": status, "state_rev": self.state_rev })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

// ============================================================================
// EvidenceStore (`evidence.*`)
// ============================================================================

mod recorded_trials;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialRecord {
    pub id: String,
    pub name: String,
    pub verdict: String,
    pub failure_tick: Option<u64>,
    pub peak_contact_n: Option<f64>,
    pub wheel_support_gap_ms: Option<f64>,
    pub scene_ref: Option<Revision>,
    pub notes: String,
    pub tags: Vec<String>,
    pub metadata: Value,
    pub parent_trial_id: Option<String>,
    pub diff_patch: Option<Value>,
}

pub struct EvidenceStore {
    aisle_root: PathBuf,
    pub trials: Vec<TrialRecord>,
    pub selected_trial_id: Option<String>,
    replay: recorded_trials::ReplayState,
    pub qualification_decisions: Vec<Value>,
    pub pending_open_scene: Option<Revision>,
    pending_ui_selection: Option<PathBuf>,
    pending_catalog_selection: Option<PathBuf>,
    recordings: BTreeMap<String, recorded_trials::Recording>,
    history: Vec<PathBuf>,
    last_selection: Option<PathBuf>,
    observing_run: bool,
    next_variant: u64,
    state_rev: u64,
}

impl EvidenceStore {
    pub fn new(aisle_root: PathBuf) -> Self {
        let mut s = Self {
            aisle_root,
            trials: Vec::new(),
            selected_trial_id: None,
            replay: Default::default(),
            qualification_decisions: Vec::new(),
            pending_open_scene: None,
            pending_ui_selection: None,
            pending_catalog_selection: None,
            recordings: BTreeMap::new(),
            history: Vec::new(),
            last_selection: None,
            observing_run: false,
            next_variant: 0,
            state_rev: 1,
        };
        s.scan_disk_trials();
        s
    }

    /// Register or seed a trial record (used by both disk scan and automated verification).
    pub fn upsert_trial(&mut self, rec: TrialRecord) {
        if let Some(existing) = self.trials.iter_mut().find(|t| t.id == rec.id) {
            *existing = rec;
        } else {
            if self.selected_trial_id.is_none() {
                self.selected_trial_id = Some(rec.id.clone());
            }
            self.trials.push(rec);
        }
    }

    pub fn scan_disk_trials(&mut self) {
        let trials_dir = self.aisle_root.join("trials");
        if let Ok(entries) = fs::read_dir(trials_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(bytes) = fs::read(&path) {
                        if let Ok(mut rec) = serde_json::from_slice::<TrialRecord>(&bytes) {
                            if !recorded_trials::safe_trial_id(&rec.id) {
                                continue;
                            }
                            // Older builds persisted a successful variant without a run.
                            // Only the matching archived result can restore a verdict.
                            if rec.parent_trial_id.is_some() {
                                rec.verdict = "pending".into();
                                rec.peak_contact_n = None;
                                rec.wheel_support_gap_ms = None;
                                rec.failure_tick = None;
                            }
                            self.upsert_trial(rec);
                        }
                    }
                }
            }
        }
    }

    fn persist_trial(&self, rec: &TrialRecord) -> Result<(), AgentError> {
        if !recorded_trials::safe_trial_id(&rec.id) {
            return Err(AgentError::InvalidArgs(format!(
                "invalid trial id `{}`",
                rec.id
            )));
        }
        let dir = self.aisle_root.join("trials");
        let tmp = dir.join(format!("{}.json.tmp", rec.id));
        fs::create_dir_all(&dir)
            .and_then(|_| fs::write(&tmp, serde_json::to_vec_pretty(rec)?))
            .and_then(|_| fs::rename(tmp, dir.join(format!("{}.json", rec.id))))
            .map_err(|e| AgentError::InvalidArgs(e.to_string()))
    }

    fn find_trial(&self, id: &str) -> Result<&TrialRecord, AgentError> {
        self.trials
            .iter()
            .find(|t| t.id == id)
            .ok_or_else(|| AgentError::InvalidArgs(format!("unknown trial `{id}`")))
    }
}

impl AgentControllable for EvidenceStore {
    fn snapshot(&self) -> Value {
        json!({
            "state_rev": self.state_rev,
            "trial_count": self.trials.len(),
            "trials": self.trials,
            "selected_trial_id": self.selected_trial_id,
            "replay": self.replay.snapshot(),
            "qualification_decisions": self.qualification_decisions,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("evidence.get_state", "evidence", "Return trial catalog, selected trial verdict, contacts, wheel-support gaps, replay cursor, and variants.", json!({"type":"object","properties":{}})),
            spec_ro("evidence.inspect_trial", "evidence", "Return structured failure packet, contact force window, wheel support metrics, and frame metadata for a trial.", json!({"type":"object","properties":{"trial_id":{"type":"string"},"trace_window":{"type":"array"},"frames":{"type":"integer"}},"required":["trial_id"]})),
            spec_ro("evidence.compare_trials", "evidence", "Compute per-metric deltas, contact-peak diff, and scene patch diff between a parent trial and derived variant.", json!({"type":"object","properties":{"parent_id":{"type":"string"},"variant_id":{"type":"string"}},"required":["parent_id","variant_id"]})),
            spec_ro("evidence.seek_replay", "evidence", "Seek the Evidence Replay scrubber to a specific tick, timestamp (seconds), or failure event.", json!({"type":"object","properties":{"tick":{"type":"integer"},"time_s":{"type":"number"},"event":{"type":"string"}}})),
            spec_ro("evidence.set_replay_camera", "evidence", "Switch the Evidence replay camera (e.g. `operator`, `topdown`, `side`, `head`; inspect `replay.available_cameras` first).", json!({"type":"object","properties":{"camera_id":{"type":"string"}},"required":["camera_id"]})),
            spec_mut("evidence.annotate_trial", "evidence", "Update name, notes, tags, or structured metadata on a recorded trial.", json!({"type":"object","properties":{"trial_id":{"type":"string"},"name":{"type":"string"},"notes":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}},"metadata":{"type":"object"},"expected_state_rev":{"type":"integer"}},"required":["trial_id","expected_state_rev"]})),
            spec_mut("evidence.propose_variant", "evidence", "Draft a derived comparison. Supply seed, pose_edits mapping instance ids to x/y/z in metres, parameters with a physics binding, or record_cameras.", json!({"type":"object","properties":{"base_trial_id":{"type":"string"},"diff_patch":{"type":"object"},"name":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["base_trial_id","diff_patch","expected_state_rev"]})),
            spec_mut("evidence.open_in_scene_editor", "evidence", "Load the scene revision recorded with a trial into the live Scene editor.", json!({"type":"object","properties":{"trial_id":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["trial_id","expected_state_rev"]})),
            spec_compute("evidence.run_variant", "evidence", "Execute a derived trial variant in Nexus simulation and record comparison metrics.", json!({"type":"object","properties":{"variant_id":{"type":"string"}},"required":["variant_id"]}), "Runs a derived trial variant simulation"),
            spec_compute("evidence.export_episode", "evidence", "Export a recorded trial into a LeRobot episode dataset bundle.", json!({"type":"object","properties":{"trial_id":{"type":"string"}},"required":["trial_id"]}), "Exports trial data to LeRobot episode archive"),
            spec_compute("evidence.distill_dora_skill", "evidence", "Create an unverified Dora skill draft from a passing Nano table transfer with a recorded scene. The draft needs independent verification before pinning.", json!({"type":"object","properties":{"trial_id":{"type":"string"},"task_name":{"type":"string"}}}), "Creates a draft from a recorded Nano transfer"),
            spec_approval("evidence.qualification_decision", "evidence", "Record an official release qualification sign-off decision (human approval required).", json!({"type":"object","properties":{"suite_id":{"type":"string"},"decision":{"type":"string"},"reviewer":{"type":"string"},"reason":{"type":"string"}},"required":["suite_id","decision"]}), "Signs off a skill qualification release gate"),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_evidence".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: false,
        };
        let payload = match cmd.op.as_str() {
            "evidence.get_state" => {
                self.refresh_batches();
                inv.refresh_pipeline_badges = false;
                self.snapshot()
            }
            "evidence.inspect_trial" => {
                self.refresh_batches();
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = true;
                let id = cmd
                    .args
                    .get("trial_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `trial_id`".into()))?;
                let t = self.find_trial(id)?.clone();
                self.select_recording(&t.id);
                self.pending_ui_selection = self.replay.dir.clone();
                self.pending_catalog_selection = self.replay.dir.clone();
                json!({
                    "trial": t,
                    "diagnosis_packet": {
                        "verdict": t.verdict,
                        "divergence_tick": t.failure_tick,
                        "peak_contact_n": t.peak_contact_n,
                        "wheel_support_gap_ms": t.wheel_support_gap_ms,
                        "camera": self.replay.camera,
                    },
                    "state_rev": self.state_rev,
                })
            }
            "evidence.compare_trials" => {
                self.refresh_batches();
                inv.refresh_pipeline_badges = false;
                let parent_id = cmd
                    .args
                    .get("parent_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `parent_id`".into()))?;
                let variant_id = cmd
                    .args
                    .get("variant_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `variant_id`".into()))?;
                let p = self.find_trial(parent_id)?;
                let v = self.find_trial(variant_id)?;
                self.compare(p, v)?
            }
            "evidence.seek_replay" | "evidence.set_replay_camera" => {
                self.refresh_batches();
                inv.refresh_pipeline_badges = false;
                let id = self.selected_trial_id.clone().ok_or_else(|| {
                    AgentError::InvalidArgs("Select a recorded trial first".into())
                })?;
                let failure = self.find_trial(&id)?.failure_tick;
                self.select_recording(&id);
                self.pending_ui_selection = self.replay.dir.clone();
                self.pending_catalog_selection = self.replay.dir.clone();
                if cmd.op == "evidence.seek_replay" {
                    self.replay.seek(&cmd.args, failure)?;
                } else {
                    self.replay.camera(&cmd.args)?;
                }
                inv.refresh_viewport = true;
                let mut snapshot = self.replay.snapshot();
                snapshot["state_rev"] = json!(self.state_rev);
                snapshot
            }
            "evidence.annotate_trial" => {
                let id = cmd
                    .args
                    .get("trial_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `trial_id`".into()))?;
                let updated = {
                    let mut updated = self.find_trial(id)?.clone();
                    let t = &mut updated;
                    if let Some(n) = cmd.args.get("name").and_then(Value::as_str) {
                        t.name = n.trim().to_owned();
                    }
                    if let Some(notes) = cmd.args.get("notes").and_then(Value::as_str) {
                        t.notes = notes.to_owned();
                    }
                    if let Some(tags) = cmd.args.get("tags").and_then(Value::as_array) {
                        t.tags = tags.iter().filter_map(Value::as_str).map(str::to_owned).collect();
                    }
                    if let Some(meta) = cmd.args.get("metadata") {
                        t.metadata = meta.clone();
                    }
                    t.clone()
                };
                self.persist_trial(&updated)?;
                self.upsert_trial(updated.clone());
                self.state_rev += 1;
                json!({ "trial": updated, "state_rev": self.state_rev })
            }
            "evidence.propose_variant" => {
                let base_id = cmd
                    .args
                    .get("base_trial_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `base_trial_id`".into()))?;
                let patch = cmd
                    .args
                    .get("diff_patch")
                    .cloned()
                    .ok_or_else(|| AgentError::InvalidArgs("missing `diff_patch`".into()))?;
                let base = self.find_trial(base_id)?.clone();
                let variant_id = loop {
                    self.next_variant += 1;
                    let id = format!("{}-var-{:02}", base.id, self.next_variant);
                    if self.find_trial(&id).is_err() {
                        break id;
                    }
                };
                let name = cmd
                    .args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{} (variant {})", base.name, self.next_variant));
                let variant = TrialRecord {
                    id: variant_id.clone(),
                    name,
                    verdict: "pending".into(),
                    failure_tick: None,
                    peak_contact_n: None,
                    wheel_support_gap_ms: None,
                    scene_ref: base.scene_ref.clone(),
                    notes: format!("Derived from {}", base.id),
                    tags: vec!["variant".into()],
                    metadata: json!({ "base_trial_id": base.id }),
                    parent_trial_id: Some(base.id.clone()),
                    diff_patch: Some(patch),
                };
                self.persist_trial(&variant)?;
                self.trials.push(variant.clone());
                self.state_rev += 1;
                json!({ "variant": variant, "state_rev": self.state_rev })
            }
            "evidence.open_in_scene_editor" => {
                let id = cmd
                    .args
                    .get("trial_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `trial_id`".into()))?;
                let t = self.find_trial(id)?.clone();
                self.pending_open_scene = t.scene_ref.clone();
                self.state_rev += 1;
                inv.pages.push("aisle_scene".into());
                inv.refresh_viewport = true;
                json!({
                    "trial_id": t.id,
                    "scene_ref": t.scene_ref,
                    "state_rev": self.state_rev,
                })
            }
            "evidence.run_variant" => {
                self.refresh_batches();
                let variant_id = cmd
                    .args
                    .get("variant_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `variant_id`".into()))?;
                self.run_variant(variant_id, &cmd.tx_id)?
            }
            "evidence.export_episode" => {
                self.refresh_batches();
                let id = cmd
                    .args
                    .get("trial_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `trial_id`".into()))?;
                let dataset = self.export_trial(id)?;
                self.state_rev += 1;
                json!({"exported": true, "trial_id": id, "path": dataset, "state_rev": self.state_rev})
            }
            "evidence.distill_dora_skill" => {
                let explicit_id = cmd
                    .args
                    .get("trial_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let trial_dir = if let Some(tid) = explicit_id {
                    let cand = self.trial_path(tid)?.to_owned();
                    if cand.join("result.json").is_file() {
                        cand
                    } else {
                        return Err(AgentError::InvalidArgs(format!(
                            "Trial directory '{}' with result.json not found under {}",
                            tid,
                            self.aisle_root.display()
                        )));
                    }
                } else {
                    // Pick the most recent passing *-run directory under aisle_root.
                    let mut runs: Vec<PathBuf> = fs::read_dir(&self.aisle_root)
                        .ok()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_dir()
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.ends_with("-run"))
                                && p.join("result.json").is_file()
                                && p.join("scene.json").is_file()
                        })
                        .collect();
                    runs.sort();
                    runs.into_iter()
                        .rev()
                        .find(|dir| {
                            fs::read(dir.join("result.json"))
                                .ok()
                                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                                .is_some_and(|v| {
                                    v["robot"] == "Nano" && v["kind"] == "table-transfer"
                                        && v["task_success"].as_bool() == Some(true)
                                        && v["environment_contacts"]
                                            .as_object()
                                            .is_none_or(|m| m.is_empty())
                                })
                        })
                        .ok_or_else(|| {
                            AgentError::InvalidArgs(
                                "No passing Nano table transfer without obstacle contacts was found to distill.".into(),
                            )
                        })?
                };
                let task_name = cmd
                    .args
                    .get("task_name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .or_else(|| {
                        Survey::new(self.aisle_root.join("survey")).active_task_name_for("Nano")
                    });
                let rep = crate::api::dora_factory::distill_trial_to_dora_skill(
                    &trial_dir,
                    &self.aisle_root,
                    task_name.as_deref(),
                )
                .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.state_rev += 1;
                inv.pages.push("aisle_run".into());
                inv.pages.push("aisle_task".into());
                json!({
                    "distilled": true,
                    "skill_id": rep.skill_id,
                    "title": rep.title,
                    "scenario_path": rep.scenario_path.to_string_lossy(),
                    "skill_dir": rep.skill_dir.to_string_lossy(),
                    "deduplicated": rep.deduplicated,
                    "verification_tier": rep.verification_tier,
                    "dora_version": "1.1.0",
                    "state_rev": self.state_rev,
                })
            }
            "evidence.qualification_decision" => {
                let suite_id = cmd
                    .args
                    .get("suite_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `suite_id`".into()))?;
                let decision = cmd
                    .args
                    .get("decision")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `decision`".into()))?;
                let reviewer = cmd
                    .args
                    .get("reviewer")
                    .and_then(Value::as_str)
                    .unwrap_or("operator");
                let reason = cmd
                    .args
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let record = json!({
                    "suite_id": suite_id,
                    "decision": decision,
                    "reviewer": reviewer,
                    "reason": reason,
                });
                let dir = self.aisle_root.join("qualifications");
                let _ = fs::create_dir_all(&dir);
                let _ = fs::write(
                    dir.join(format!("{suite_id}-decision.json")),
                    serde_json::to_vec_pretty(&record).unwrap_or_default(),
                );
                self.qualification_decisions.push(record.clone());
                self.state_rev += 1;
                json!({ "recorded": record, "state_rev": self.state_rev })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::*;
    use dorobot_nexus_native::sha256_file;

    #[test]
    fn measurement_must_match_the_requested_device_and_original_files() {
        let tmp = tempfile::tempdir().unwrap();
        let trial = tmp.path().join("g1-sim");
        let dir = tmp.path().join("preflight");
        fs::create_dir(&trial).unwrap();
        fs::create_dir(&dir).unwrap();
        for path in [trial.join("controller.json"), dir.join("controller.json")] {
            fs::write(path, b"controller").unwrap();
        }
        let controller = sha256_file(&trial.join("controller.json")).unwrap();
        fs::write(
            trial.join("source.json"),
            json!({"controller_sha256":controller,"control_sha256":"source"}).to_string(),
        )
        .unwrap();
        fs::write(
            trial.join("result.json"),
            json!({"controller_hash":controller,"model_hash":"model",
            "task_success":true,"robot":"G1","kind":"standing-inspection"})
            .to_string(),
        )
        .unwrap();
        fs::write(dir.join("lowstate.jsonl"), b"telemetry").unwrap();
        fs::write(dir.join("shadow-targets.npz"), b"target").unwrap();
        let record = json!({
            "state":"Dry run measured", "source_kind":"External DDS telemetry", "robot":"G1",
            "kind":"standing-inspection", "trial":"g1-sim", "controller_sha256":controller,
            "control_sha256":"source", "model_sha256":"model", "joints":29,"dry_run_steps":2200,"samples":2200,
            "interface":"test", "domain":7,"motor_commands_sent":0,"physical_qualification":false,
            "simulation_result_sha256":sha256_file(&trial.join("result.json")).unwrap(),
            "telemetry_sha256":sha256_file(&dir.join("lowstate.jsonl")).unwrap(),
            "targets_sha256":sha256_file(&dir.join("shadow-targets.npz")).unwrap()
        });
        let request = json!({"robot":"G1","endpoint":"test@7"});
        let valid = |v: &Value| measured_preflight(&dir, &trial, &request, v, Some("model"));
        assert!(valid(&record));
        for (key, wrong) in [
            ("interface", json!("other")),
            ("domain", json!(2)),
            ("trial", json!("earlier")),
            ("source_kind", json!("Nexus loopback replay")),
            ("state", json!("Dry run stopped")),
            ("motor_commands_sent", json!(1)),
            ("physical_qualification", json!(true)),
            ("samples", json!(0)),
            ("targets_sha256", json!("old")),
            ("model_sha256", json!("stale")),
        ] {
            let mut altered = record.clone();
            altered[key] = wrong;
            assert!(!valid(&altered), "{key}");
        }
        fs::write(dir.join("lowstate.jsonl"), b"changed").unwrap();
        assert!(!valid(&record));
    }
}
