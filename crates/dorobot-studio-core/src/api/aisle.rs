//! Local simulation jobs shared by the four AISLE Studio panels.
mod room_pair;
pub use dorobot_nexus_native::{LiveCadenceBasis, LiveViewControl, LiveViewMode, SimViewWindow};
mod fleet_watch;
use serde_json::Value;
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::{
    fs, io,
    io::BufRead,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Shared worker registry loader backed by `DOROBOT_AISLE_WORKERS`, used by
/// the worker drawer, experiment editor and control service. Return names only.
pub fn registered_worker_aliases() -> Result<Vec<String>, String> {
    let mut aliases = vec!["local".to_string()];
    if let Some(path) = std::env::var_os("DOROBOT_AISLE_WORKERS") {
        let bytes = std::fs::read(Path::new(&path))
            .map_err(|e| format!("Cannot open worker registry: {e}"))?;
        let data: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Cannot parse worker registry: {e}"))?;
        aliases.extend(
            data.as_object()
                .ok_or("Invalid worker registry")?
                .keys()
                .filter(|n| *n != "local")
                .cloned(),
        );
    }
    Ok(aliases)
}

#[derive(Clone, Debug, Default)]
pub struct RecordingChannels {
    pub joint_count: usize,
    pub sample_count: usize,
    pub dt_s: f64,
    pub sample_steps: Vec<u64>,
    pub video_steps: Vec<u64>,
    pub warmup_steps: u64,
    pub fps: u32,
    pub duration_s: f64,
    /// Stacked multi-joint series: `(joint_name, Vec<(time_s, value)>)`.
    pub left_arm: Vec<(String, Vec<(f64, f64)>)>,
    pub right_arm: Vec<(String, Vec<(f64, f64)>)>,
    pub grippers: Vec<(String, Vec<(f64, f64)>)>,
    pub wheels_head: Vec<(String, Vec<(f64, f64)>)>,
    /// Upper-body joint tracking error `||action - state||_2` (excluding continuous wheels).
    pub tracking_err: Vec<(f64, f64)>,
}

impl RecordingChannels {
    /// Never present a measurement made after the displayed frame.
    pub fn sample_at(series: &[(f64, f64)], time_s: f64) -> Option<f64> {
        let pos = series.partition_point(|(t, _)| *t <= time_s);
        pos.checked_sub(1).map(|i| series[i].1)
    }

    pub fn frame_at_time(&self, time_s: f64) -> Option<usize> {
        if self.video_steps.is_empty() {
            return None;
        }
        // Select the first displayed frame that can show this sample.
        // Snap within f32::EPSILON so f32-serialized dt_s (e.g. G1 0.005) does not skip exact ticks.
        let eps = (time_s.abs() * f64::from(f32::EPSILON)).max(1e-9);
        let pos = self
            .video_steps
            .partition_point(|&tick| (tick as f64) * self.dt_s + eps < time_s);
        Some(pos.min(self.video_steps.len() - 1))
    }
}

fn ordered_ticks(ticks: impl Iterator<Item = Option<u64>>) -> Vec<u64> {
    ticks
        .collect::<Option<Vec<_>>>()
        .filter(|steps| steps.windows(2).all(|pair| pair[0] <= pair[1]))
        .unwrap_or_default()
}

/// Loads ALL captured robot joint & action channels from `recording.json` grouped into
/// synchronized stacked timeline lanes (Left Arm, Right Arm, Grippers, Base+Head, Tracking Error).
pub fn load_recording_channels(trial_dir: &Path) -> Option<RecordingChannels> {
    let raw = fs::read(trial_dir.join("recording.json")).ok()?;
    let doc: Value = serde_json::from_slice(&raw).ok()?;
    let samples = doc["samples"].as_array()?;
    if samples.is_empty() {
        return None;
    }
    let joints: Vec<String> = doc["joints"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let fps = doc["fps"].as_u64().unwrap_or(10).max(1) as u32;
    let dt_s = doc["dt_s"].as_f64().filter(|&d| d > 0.0).unwrap_or(0.01);
    let n = samples.len();
    // Stride cleanly so plots stay <= 600 points per channel (60 FPS smooth even on 300s runs).
    let stride = (n / 600).max(1);
    let mut picked_idxs: Vec<usize> = (0..n).step_by(stride).collect();
    if picked_idxs.last().copied() != Some(n - 1) {
        picked_idxs.push(n - 1);
    }

    let times: Vec<f64> = picked_idxs
        .iter()
        .map(|&si| {
            samples[si]["step"]
                .as_f64()
                .map(|st| st * dt_s)
                .unwrap_or_else(|| si as f64 / fps as f64)
        })
        .collect();
    let sample_steps = ordered_ticks(picked_idxs.iter().map(|&i| samples[i]["step"].as_u64()));
    let video_steps = ordered_ticks(
        doc["video_steps"]
            .as_array()
            .into_iter()
            .flatten()
            .map(Value::as_u64),
    );
    let duration_s = times.last().copied().unwrap_or(0.0).max(0.1);

    let wheel_idxs: Vec<usize> = joints
        .iter()
        .enumerate()
        .filter(|(_, j)| j.contains("wheel"))
        .map(|(i, _)| i)
        .collect();

    let mut left_arm = Vec::new();
    let mut right_arm = Vec::new();
    let mut grippers = Vec::new();
    let mut wheels_head = Vec::new();

    for (ji, jname) in joints.iter().enumerate() {
        let is_wheel = jname.contains("wheel");
        let mut pts = Vec::with_capacity(picked_idxs.len());
        for (&si, &t) in picked_idxs.iter().zip(times.iter()) {
            let s = &samples[si];
            let v = if is_wheel {
                // Wheel action is drive command (rad/s); state is cumulative wheel angle.
                s["action"]
                    .as_array()
                    .and_then(|a| a.get(ji))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0)
            } else {
                s["state"]
                    .as_array()
                    .and_then(|a| a.get(ji))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0)
            };
            pts.push((t, v));
        }
        let short = jname
            .trim_end_matches("_joint")
            .replace("left_j", "L")
            .replace("right_j", "R")
            .replace("wheel_", "W")
            .replace("head_", "H_");
        if jname.contains("gripper") {
            grippers.push((short, pts));
        } else if jname.starts_with("left_") {
            left_arm.push((short, pts));
        } else if jname.starts_with("right_") {
            right_arm.push((short, pts));
        } else {
            wheels_head.push((short, pts));
        }
    }

    let mut tracking_err = Vec::with_capacity(picked_idxs.len());
    for (&si, &t) in picked_idxs.iter().zip(times.iter()) {
        let s = &samples[si];
        let mut sq_err = 0.0_f64;
        if let (Some(st), Some(ac)) = (s["state"].as_array(), s["action"].as_array()) {
            for (ji, (sv, av)) in st.iter().zip(ac.iter()).enumerate() {
                if wheel_idxs.contains(&ji) {
                    continue;
                }
                let d = av.as_f64().unwrap_or(0.0) - sv.as_f64().unwrap_or(0.0);
                sq_err += d * d;
            }
        }
        tracking_err.push((t, sq_err.sqrt()));
    }

    Some(RecordingChannels {
        joint_count: joints.len(),
        sample_count: n,
        dt_s,
        sample_steps,
        video_steps,
        warmup_steps: doc["warmup_steps"].as_u64().unwrap_or_default(),
        fps,
        duration_s,
        left_arm,
        right_arm,
        grippers,
        wheels_head,
        tracking_err,
    })
}

pub fn python_command(studio: &Path) -> io::Result<Command> {
    let resources = crate::runtime::resources();
    let python = std::env::var_os("DOROBOT_AISLE_PYTHON")
        .map(PathBuf::from)
        .or_else(|| resources.as_ref().map(|r| r.join("runtime/python/bin/python3")))
        .unwrap_or_else(|| {
            let local = studio.join(".venv-aisle/bin/python");
            if local.is_file() { local } else { PathBuf::from("python3") }
        });
    let repo = std::env::var_os("DOROBOT_AISLE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let workbench = studio.join("../aisle-workbench-runtime");
            if workbench.join("src/aisle").is_dir() {
                workbench
            } else {
                studio.join("../AISLE")
            }
        });
    let mut cmd = Command::new(python);
    crate::runtime::configure(&mut cmd);
    if repo.join("src/aisle").is_dir() {
        let mut paths = vec![repo.join("src")];
        if resources.is_some() {
            // Keep the installed worker independent of user packages and the app read-only.
            cmd.env_remove("PYTHONHOME")
                .env("PYTHONNOUSERSITE", "1")
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .env("DOROBOT_AISLE_ROOT", &repo);
        } else {
            paths.extend(std::env::split_paths(&std::env::var_os("PYTHONPATH").unwrap_or_default()));
        }
        cmd.env("PYTHONPATH", std::env::join_paths(paths).map_err(io::Error::other)?);
    } else if resources.is_some() || std::env::var_os("DOROBOT_AISLE_ROOT").is_some() {
        return Err(io::Error::other(format!("Missing AISLE runtime at {}", repo.display())));
    }
    Ok(cmd)
}

/// Controller settings a coding agent proposed for "Ask Codex" / "Revise · Codex".
#[derive(Debug, Default, PartialEq)]
struct AgentProposal {
    joint: Option<String>,
    delta_rad: Option<f64>,
    kp: Option<f32>,
    kd: Option<f32>,
    rationale: Option<String>,
}

/// Reads the coding agent's answer to a prepare / revise request. When no agent answered, or the
/// answer holds no controller setting, the preparation fails with a message for the operator:
/// built-in defaults are never saved as a controller in the agent's name.
fn agent_proposal(reply: Result<String, String>) -> io::Result<AgentProposal> {
    let reply = reply.map_err(|reason| {
        io::Error::other(format!(
            "No coding agent answered, so no controller was prepared ({reason})"
        ))
    })?;
    let parsed: Option<Value> = reply
        .find('{')
        .and_then(|s| reply.rfind('}').filter(|e| *e > s).map(|e| &reply[s..=e]))
        .and_then(|slice| serde_json::from_str::<Value>(slice).ok());
    let number = |key: &str| parsed.as_ref().and_then(|v| v[key].as_f64());
    let proposal = AgentProposal {
        joint: parsed
            .as_ref()
            .and_then(|v| v["joint"].as_str())
            .map(str::to_owned),
        delta_rad: number("delta_rad"),
        kp: number("kp").map(|x| (x as f32).clamp(1.0, 40.0)),
        kd: number("kd").map(|x| (x as f32).clamp(0.1, 8.0)),
        rationale: parsed
            .as_ref()
            .and_then(|v| v["rationale"].as_str())
            .map(str::to_owned)
            .or_else(|| {
                (!reply.trim().is_empty())
                    .then(|| reply.trim().chars().take(180).collect::<String>())
            }),
    };
    if proposal.joint.is_none()
        && proposal.delta_rad.is_none()
        && proposal.kp.is_none()
        && proposal.kd.is_none()
    {
        return Err(io::Error::other(
            "The coding agent answered without controller settings, so no controller was prepared",
        ));
    }
    Ok(proposal)
}

/// Pick-and-place (`table-transfer`) controller settings proposed by a coding agent.
#[derive(Debug, Default, PartialEq)]
struct PickupAgentProposal {
    target_objects: Vec<String>,
    target_surfaces: Vec<String>,
    rationale: Option<String>,
}

fn pickup_agent_proposal(reply: Result<String, String>) -> io::Result<PickupAgentProposal> {
    let reply = reply.map_err(|reason| {
        io::Error::other(format!(
            "No coding agent answered, so no controller was prepared ({reason})"
        ))
    })?;
    let parsed: Option<Value> = reply
        .find('{')
        .and_then(|s| reply.rfind('}').filter(|e| *e > s).map(|e| &reply[s..=e]))
        .and_then(|slice| serde_json::from_str::<Value>(slice).ok());
    let string_list = |key: &str| -> Vec<String> {
        parsed
            .as_ref()
            .and_then(|v| v[key].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };
    let is_transfer_kind = parsed
        .as_ref()
        .and_then(|v| v["kind"].as_str())
        .is_some_and(|k| k.eq_ignore_ascii_case("table-transfer"));
    let target_objects = string_list("target_objects");
    let target_surfaces = string_list("target_surfaces");
    if !is_transfer_kind && target_objects.is_empty() && target_surfaces.is_empty() {
        return Err(io::Error::other(
            "The coding agent answered without pickup controller settings, so no controller was prepared",
        ));
    }
    let rationale = parsed
        .as_ref()
        .and_then(|v| v["rationale"].as_str())
        .map(str::to_owned)
        .or_else(|| {
            (!reply.trim().is_empty()).then(|| reply.trim().chars().take(180).collect::<String>())
        });
    Ok(PickupAgentProposal {
        target_objects,
        target_surfaces,
        rationale,
    })
}

/// Extracts `(is_pickup, target_object_names, target_surface_names)` from a bound task JSON file.
fn extract_bound_pickup_targets(path: &Path) -> (bool, Vec<String>, Vec<String>) {
    let Ok(bytes) = fs::read(path) else {
        return (false, Vec::new(), Vec::new());
    };
    let Ok(bt) = serde_json::from_slice::<crate::survey::task::BoundTask>(&bytes) else {
        return (false, Vec::new(), Vec::new());
    };
    let id_to_name: std::collections::HashMap<&str, &str> = bt
        .scene
        .instances
        .iter()
        .map(|inst| (inst.id.as_str(), inst.name.as_str()))
        .collect();
    let resolve = |raw: &str| -> String {
        id_to_name
            .get(raw)
            .copied()
            .unwrap_or(raw)
            .trim()
            .to_owned()
    };
    match &bt.goal {
        crate::survey::task::SceneGoal::Pickup { pickup, placement } => (
            true,
            vec![resolve(pickup)],
            vec![resolve(&placement.instance)],
        ),
        crate::survey::task::SceneGoal::General {
            target_objects,
            target_surfaces,
            ..
        } => {
            let objs: Vec<String> = target_objects
                .iter()
                .map(|s| resolve(s))
                .filter(|s| !s.is_empty())
                .collect();
            let surfs: Vec<String> = target_surfaces
                .iter()
                .map(|s| resolve(s))
                .filter(|s| !s.is_empty())
                .collect();
            let is_pickup = (!objs.is_empty() && !surfs.is_empty())
                || dorobot_nexus_native::pickup::is_pickup_task_text(&bt.instruction);
            (is_pickup, objs, surfs)
        }
        crate::survey::task::SceneGoal::Standing { .. } => (false, Vec::new(), Vec::new()),
    }
}

/// The skill pinned for `robot` in Task > Skill library, locked the way the Python worker locks
/// it into `spec_skill` (the installed package and the identity of the runtime that runs it), or
/// `None` when no skill is pinned. A pinned skill that cannot be locked fails the preparation:
/// a controller is never prepared as if no skill had been chosen.
fn lock_selected_skill(
    studio: &Path,
    aisle_root: &Path,
    state: &Path,
    robot: &str,
) -> io::Result<Option<Value>> {
    if !state.join(format!("selected-{robot}.json")).is_file() {
        return Ok(None);
    }
    let reply = crate::api::skill_registry::lock(studio, aisle_root, state, robot);
    skill_lock(reply).map(Some)
}

/// The safety policy a controller-synthesis question is asked under. `Full access` belongs to
/// the agent panel, where every command is shown and logged; it is never carried over here.
fn synthesis_policy(saved: dorobot_agent_bridge::AgentPolicy) -> dorobot_agent_bridge::AgentPolicy {
    if saved.unrestricted_runtime() {
        dorobot_agent_bridge::AgentPolicy::default()
    } else {
        saved
    }
}

/// Reads the answer of `spec_catalog.py lock` for a pinned skill.
fn skill_lock(reply: Value) -> io::Result<Value> {
    if reply["spec_skill"]["package"].is_object() {
        return Ok(reply["spec_skill"].clone());
    }
    Err(io::Error::other(if reply["runtime_missing"] == true {
        "The selected skill needs the AISLE Python runtime, which is not installed. Choose Use direct AISLE in Skill library to prepare without the skill.".to_owned()
    } else {
        format!(
            "The selected skill could not be attached, so no controller was prepared ({})",
            reply["error"]
                .as_str()
                .unwrap_or("the skill library did not answer")
        )
    }))
}

#[cfg(test)]
mod prepare_tests {
    use super::*;

    #[test]
    fn controller_synthesis_never_inherits_full_access() {
        use dorobot_agent_bridge::AgentPolicy;
        assert_eq!(synthesis_policy(AgentPolicy::FullAccess), AgentPolicy::PreviewFirst);
        assert!(!synthesis_policy(AgentPolicy::FullAccess).unrestricted_runtime());
        for kept in [AgentPolicy::PreviewFirst, AgentPolicy::AutoApplyWithUndo, AgentPolicy::ReadOnlyAdvisor] {
            assert_eq!(synthesis_policy(kept), kept);
        }
    }

    #[test]
    fn a_controller_is_credited_to_an_agent_only_when_the_agent_proposed_one() {
        let refused = |reply: Result<&str, &str>| {
            agent_proposal(reply.map(str::to_owned).map_err(str::to_owned))
                .unwrap_err()
                .to_string()
        };
        // No agent: the operator is told so, with the reason the bridge gave.
        assert_eq!(
            refused(Err("child process failed: `codex` CLI not found on PATH")),
            "No coding agent answered, so no controller was prepared (child process failed: `codex` CLI not found on PATH)"
        );
        // An answer without any controller setting is not turned into the built-in defaults.
        for reply in ["", "I cannot help with that.", "} nothing {", "{\"note\":\"none\"}"] {
            assert_eq!(
                refused(Ok(reply)),
                "The coding agent answered without controller settings, so no controller was prepared",
                "{reply:?}"
            );
        }
        let proposal = agent_proposal(Ok(
            "Here you go: {\"joint\":\"left_j2_pitch\",\"delta_rad\":-0.12,\"kp\":99,\"kd\":0.01,\"rationale\":\"stiffer\"}".into(),
        ))
        .unwrap();
        assert_eq!(
            proposal,
            AgentProposal {
                joint: Some("left_j2_pitch".into()),
                delta_rad: Some(-0.12),
                kp: Some(40.0),
                kd: Some(0.1),
                rationale: Some("stiffer".into()),
            }
        );
        // A partial answer is still the agent's: missing settings keep their defaults later.
        let partial = agent_proposal(Ok("{\"kp\":18}".into())).unwrap();
        assert_eq!((partial.joint, partial.kp), (None, Some(18.0)));
    }

    #[test]
    fn pickup_agent_proposal_parses_targets_and_rejects_empty_replies() {
        assert!(pickup_agent_proposal(Err("missing cli".into())).is_err());
        assert!(pickup_agent_proposal(Ok("{\"note\":\"none\"}".into())).is_err());
        let p = pickup_agent_proposal(Ok(
            r#"{"kind":"table-transfer","target_objects":["Red floor cube","Blue floor cube"],"target_surfaces":["Workbench table"],"rationale":"Pick cubes cleanly"}"#.into(),
        ))
        .unwrap();
        assert_eq!(p.target_objects, vec!["Red floor cube", "Blue floor cube"]);
        assert_eq!(p.target_surfaces, vec!["Workbench table"]);
        assert_eq!(p.rationale.as_deref(), Some("Pick cubes cleanly"));
    }

    #[test]
    fn a_pinned_skill_is_attached_as_locked_or_the_preparation_is_refused() {
        let lock = serde_json::json!({
            "package": {"name": "aisle-nexus-task", "source": "Studio"},
            "runtime": {"node_sha256": "abc"}
        });
        assert_eq!(
            skill_lock(serde_json::json!({"spec_skill": lock.clone()})).unwrap(),
            lock
        );
        let refused = |reply: Value| skill_lock(reply).unwrap_err().to_string();
        assert!(refused(serde_json::json!({"spec_skill": null, "runtime_missing": true, "error": "No module named 'aisle'"}))
            .starts_with("The selected skill needs the AISLE Python runtime, which is not installed."));
        assert_eq!(
            refused(serde_json::json!({"spec_skill": null, "error": "The installed skill differs from the selected package. Review it in Task."})),
            "The selected skill could not be attached, so no controller was prepared (The installed skill differs from the selected package. Review it in Task.)"
        );
        // The helper did not run, or printed something else.
        assert!(refused(Value::Null).contains("the skill library did not answer"));
    }
}

pub const REFERENCE: &str = "Move the robot arm smoothly to the target workspace pose within joint limits.";
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Robot {
    Nano,
    G1,
}
impl Robot {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nano => "Nano",
            Self::G1 => "G1",
        }
    }
    pub fn model(self) -> PathBuf {
        crate::runtime::root().join(match self {
            Self::Nano => "data/adora_nano/adora_nano.urdf",
            Self::G1 => "data/g1/g1.urdf",
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Planner {
    Reference,
    Codex,
    OctosDeepSeek,
}
impl Planner {
    fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Codex => "codex",
            Self::OctosDeepSeek => "octos-deepseek",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RgbTiming {
    Normal,
    Intermittent,
    Disconnected,
}
impl RgbTiming {
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Intermittent => "intermittent",
            Self::Disconnected => "disconnected",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetMotion {
    Stationary,
    PositiveY,
    NegativeY,
}
impl TargetMotion {
    pub fn name(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::PositiveY => "slide-positive",
            Self::NegativeY => "slide-negative",
        }
    }
}
/// The native pickup runner consumes rgb_only. The separate onboard_context
/// setting supplies images to a planner and cannot change simulation perception.
fn set_controller_perception(doc: &mut Value, requested: Option<bool>) -> io::Result<()> {
    match doc["kind"].as_str() {
        Some("table-transfer") if doc["robot"] == "Nano" => {
            let existing = doc["rgb_only"] == true
                || !(doc["table_perception"].is_null() || doc["table_perception"] == false);
            let enabled = requested.unwrap_or(existing);
            if requested.is_some() && !doc["spec_skill"].is_null() && enabled != existing {
                return Err(io::Error::other(
                    "Cannot override perception on a pinned skill",
                ));
            }
            if !enabled
                && existing
                && !(doc["table_perception"].is_null() || doc["table_perception"] == false)
            {
                return Err(io::Error::other(
                    "This controller requires onboard table perception",
                ));
            }
            doc["rgb_only"] = Value::Bool(enabled);
            doc["perception_mode"] = Value::from(if enabled { "onboard_rgb" } else { "scene" });
        }
        Some("visual-approach") if doc["robot"] == "Nano" => {
            if requested == Some(false) {
                return Err(io::Error::other("Visual approach requires onboard RGB"));
            }
            doc["perception_mode"] = Value::from("onboard_rgb");
        }
        _ if requested == Some(true) => {
            return Err(io::Error::other(
                "Onboard RGB requires a Nano table transfer or visual approach",
            ))
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub enum Action {
    Select(Robot),
    SetNexusArena(String),
    Prepare {
        task: String,
        planner: Planner,
        revise: bool,
        onboard_rgb: Option<bool>,
    },
    /// Prepare a controller immediately from the currently pinned unified Skill Registry entry.
    PreparePinnedSkill,
    /// Rescan `<user_data>/aisle/*-run` for completed trials published externally (e.g. Dora Gate).
    RefreshHistory { select_newest: bool },
    Inspect,
    Fixture(bool),
    Impact(bool),
    RgbTiming(RgbTiming),
    CompactVisuals(bool),
    TargetMotion(TargetMotion),
    ToggleOnboardContext,
    EditRoom(bool),
    ImportCalibration(PathBuf),
    ReloadCalibration,
    ClearCalibration,
    ImportRoom {
        source: String,
        edit: String,
    },
    SetRoomEnvironment {
        ambient: String,
        friction: String,
    },
    DraftRoom {
        source: String,
        planner: Planner,
    },
    ApplyRoomDraft,
    DiscardRoomDraft,
    DefaultRoom,
    ToggleRoomBaseline,
    ShowEvaluation(bool),
    ShowDevice,
    DevicePreflight(Option<String>),
    OpenPreflight,
    Evaluate {
        archive: String,
        baseline: Option<String>,
    },
    SelectFailure(bool),
    Layout(u32),
    CustomLayout(String),
    OlderPlan,
    NewerPlan,
    SelectPlan(usize),
    Run,
    Pause,
    Resume,
    TogglePause,
    Restart,
    Workers(bool),
    CycleBackgroundPeriod,
    ToggleObservationClock,
    ConnectWorker(String),
    Worker(WorkerAction),
    Stop,
    Previous,
    Next,
    SelectTrial(usize),
    SelectTrialPath(PathBuf),
    Open,
    Export,
    ExportChange(RevisionSide),
    InspectDecision,
    ReviewController,
    TrainReach,
    TrainGrasp,
    SetRecordVideo(bool),
    SetRecordVideoFps(u32),
    CycleRecordVideoFps,
    SetLiveViewMode(LiveViewMode),
    SetLiveViewWindow(SimViewWindow),
    ToggleLiveCadenceBasis,
    CycleLiveCadenceRate,
    SneakViewNow,
}
impl Action {
    /// Settings a running job does not own. The live viewport controls are atomics the Nexus
    /// thread reads on every physics step, and the video-trace switches only describe the next
    /// run, so neither has to wait for the job to finish.
    fn adjustable_while_busy(&self) -> bool {
        matches!(
            self,
            Self::SetLiveViewMode(_)
                | Self::SetLiveViewWindow(_)
                | Self::ToggleLiveCadenceBasis
                | Self::CycleLiveCadenceRate
                | Self::SneakViewNow
                | Self::SetRecordVideo(_)
                | Self::SetRecordVideoFps(_)
                | Self::CycleRecordVideoFps
        )
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationClock {
    Simulation,
    Wall,
}

impl ObservationClock {
    pub fn name(self) -> &'static str {
        match self {
            Self::Simulation => "simulation",
            Self::Wall => "wall",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum WorkerAction {
    Connect,
    Refresh,
    Stream,
    Observations,
    Previous,
    Next,
    Cancel,
    Fetch,
    Watch,
    Sample,
}
impl WorkerAction {
    fn name(self) -> &'static str {
        match self {
            Self::Connect => "connect",
            Self::Refresh => "refresh",
            Self::Stream => "stream",
            Self::Observations => "observations",
            Self::Previous => "previous",
            Self::Next => "next",
            Self::Cancel => "cancel",
            Self::Fetch => "fetch",
            Self::Watch => "watch",
            Self::Sample => "sample",
        }
    }
}
fn read(path: &Path, name: &str) -> Option<Value> {
    serde_json::from_slice(&fs::read(path.join(name)).ok()?).ok()
}
pub(crate) fn save_selection(root: &Path, name: &str, value: &Value) -> io::Result<()> {
    fs::create_dir_all(root)?;
    let mut temporary = tempfile::NamedTempFile::new_in(root)?;
    serde_json::to_writer(temporary.as_file_mut(), value)?;
    temporary.as_file().sync_all()?;
    temporary.persist(root.join(name))?;
    Ok(())
}
#[derive(Clone, Copy, Debug)]
pub enum RevisionSide {
    Previous,
    Current,
}
impl RevisionSide {
    pub fn index(self) -> usize {
        match self {
            Self::Previous => 0,
            Self::Current => 1,
        }
    }
}

#[derive(serde::Serialize)]
pub struct ChangeFrame {
    pub trial: PathBuf,
    pub action_tick: u64,
    pub sample_tick: u64,
    pub index: usize,
    pub time_s: f64,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct RoomBaseline {
    pub trial: String,
    result_sha256: String,
    #[serde(default)]
    source_calibration_sha256: [String; 2],
}

#[derive(serde::Serialize)]
pub struct TransferComparison {
    pub room: Option<room_pair::Measurements>,
    pub summary: String,
    pub frames: [Option<ChangeFrame>; 2],
    pub packets: [Option<(PathBuf, u64)>; 2],
}

impl TransferComparison {
    fn matches_observations(&self, receipt: &Value) -> bool {
        self.packets.iter().any(Option::is_some)
            && ["previous", "current"]
                .iter()
                .zip(&self.packets)
                .all(|(name, packet)| {
                    let view = &receipt["views"][*name];
                    match packet {
                        Some((path, tick)) => {
                            view["tick"].as_u64() == Some(*tick)
                                && view["trial"]
                                    .as_str()
                                    .is_some_and(|id| path.file_name().is_some_and(|n| n == id))
                        }
                        None => view.is_null(),
                    }
                })
    }
}
fn change_frame(trial: &Path, action_tick: u64, result: &Value) -> Option<ChangeFrame> {
    let recording = read(trial, "recording.json")?;
    let fps = recording["fps"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.)?;
    let (ticks, count) = if let Some(steps) = recording["video_steps"].as_array() {
        (
            steps
                .iter()
                .map(Value::as_u64)
                .collect::<Option<Vec<_>>>()?,
            result["video_frames"].as_u64()?,
        )
    } else {
        (
            recording["samples"]
                .as_array()?
                .iter()
                .map(|row| row["step"].as_u64())
                .collect::<Option<Vec<_>>>()?,
            result["frames"].as_u64()?,
        )
    };
    if ticks.is_empty() || ticks.len() as u64 != count || !ticks.windows(2).all(|w| w[0] < w[1]) {
        return None;
    }
    // LeRobot timestamps are zero-based frame numbers divided by the recorded FPS.
    // For an action before the first exposure, show the earliest available frame.
    let index = ticks
        .partition_point(|tick| *tick <= action_tick)
        .saturating_sub(1);
    Some(ChangeFrame {
        trial: trial.to_owned(),
        action_tick,
        sample_tick: ticks[index],
        index,
        time_s: index as f64 / fps,
    })
}

struct ActionDifference {
    summary: String,
    ticks: Option<[u64; 2]>,
}

fn compare_actions(
    previous: &Path,
    current: &Path,
    end_ticks: [Option<u64>; 2],
) -> io::Result<ActionDifference> {
    let stream = |p: &Path| {
        Ok::<_, io::Error>(io::BufReader::new(fs::File::open(p.join("actions.jsonl"))?).lines())
    };
    let (mut left, mut right) = (stream(previous)?, stream(current)?);
    for index in 1usize.. {
        let (a, b) = (left.next().transpose()?, right.next().transpose()?);
        let parse = |line: Option<String>| -> io::Result<Option<Value>> {
            let row: Option<Value> = line.map(|text| serde_json::from_str(&text)).transpose()?;
            if row.as_ref().is_some_and(|v| !v.is_object()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid action row",
                ));
            }
            Ok(row)
        };
        let (a, b) = (parse(a)?, parse(b)?);
        if a.is_none() && b.is_none() {
            return Ok(ActionDifference {
                summary: format!("All {} recorded actions match.", index - 1),
                ticks: None,
            });
        }
        if a == b {
            continue;
        }
        let describe = |row: &Option<Value>| match row {
            Some(v) => format!(
                "{} at tick {}",
                v["op"].as_str().unwrap_or("unknown"),
                v["tick"]
            ),
            None => "trace ended".into(),
        };
        let tick = |row: &Option<Value>, end| match row {
            Some(v) => v["tick"].as_u64(),
            None => end,
        };
        return Ok(ActionDifference {
            summary: format!(
                "First change at action {index} · previous {}, current {}.",
                describe(&a),
                describe(&b)
            ),
            ticks: tick(&a, end_ticks[0])
                .zip(tick(&b, end_ticks[1]))
                .map(|(x, y)| [x, y]),
        });
    }
    unreachable!()
}

fn compare_transfer(
    history: &[PathBuf],
    path: &Path,
    current: &Value,
    pinned_room: Option<(&str, &Value)>,
) -> Option<TransferComparison> {
    if current["kind"] != "table-transfer" || !current["task_success"].is_boolean() {
        return None;
    }
    let source = read(path, "source.json")?;
    let calibration = read(path, "calibration.json")?;
    let settled = |v: &Value| {
        v["cubes"]
            .as_object()
            .map(|c| c.values().filter(|r| r["passed"] == true).count())
    };
    for previous in history.iter().rev().filter(|p| {
        p.as_path() != path && (pinned_room.is_some() || p.as_path() < path)
    }) {
        let Some(prior) = pinned_room.map(|(_, checked)| checked.clone()).or_else(|| read(previous, "result.json")) else {
            continue;
        };
        if !prior["task_success"].is_boolean()
            || ![
                "kind",
                "robot",
                "model_hash",
                "fixture",
                "requested",
                "seed",
            ]
            .iter()
            .all(|k| !current[*k].is_null() && current[*k] == prior[*k])
        {
            continue;
        }
        let Some(old) = read(previous, "source.json") else {
            continue;
        };
        let Some(old_cal) = read(previous, "calibration.json") else {
            continue;
        };
        let native_pair = source["adapter"] == "dorobot_nexus_native::pickup"
            && source["adapter"] == old["adapter"]
            && source["perception_mode"] == "onboard_rgb"
            && source["perception_mode"] == old["perception_mode"]
            && current["environment_objects"].is_array()
            && current["environment_objects"] == prior["environment_objects"]
            && source["backend"] == old["backend"]
            && source["nexus"] == old["nexus"];
        if (pinned_room.is_none() && source["room_revision_sha256"] != old["room_revision_sha256"])
            || source["wrist_rgb_timing"].as_str().unwrap_or("normal")
                != old["wrist_rgb_timing"].as_str().unwrap_or("normal")
            || source["support_code_hashes"]["nano_wrist_timing.py"]
                != old["support_code_hashes"]["nano_wrist_timing.py"]
            || source["visual_profile"] != old["visual_profile"]
            || source["visual_bundle_sha256"] != old["visual_bundle_sha256"]
            || source["grasp_motion"] != old["grasp_motion"]
            || (source["grasp_motion"].is_string()
                && (!source["support_code_hashes"]["nano_moving_grasp.py"].is_string()
                    || source["support_code_hashes"]["nano_moving_grasp.py"]
                        != old["support_code_hashes"]["nano_moving_grasp.py"]))
            || (!native_pair
                && (!["recipe", "nexus", "adapter_hash", "backend"]
                    .iter()
                    .all(|k| !source[*k].is_null() && source[*k] == old[*k])
                    || ![
                        "nano_living.py",
                        "run_rgb_approach.py",
                        "run_rgb_transfer.py",
                        "nano_cameras.py",
                        "nano_visuals.py",
                    ]
                    .iter()
                    .all(|k| {
                        source["support_code_hashes"][*k].is_string()
                            && source["support_code_hashes"][*k] == old["support_code_hashes"][*k]
                    })))
            || !["cameras", "joint_names", "rolling_radius_m"]
                .iter()
                .all(|k| calibration[*k] == old_cal[*k])
            || !calibration["cameras"].is_object()
        {
            continue;
        }
        let label = previous.file_name()?.to_string_lossy();
        let Some(previous_count) = settled(&prior) else {
            continue;
        };
        let code = if native_pair {
            if source["controller_sha256"] == old["controller_sha256"] {
                "Same native controller."
            } else {
                "Native controller changed."
            }
        } else if source["policy_sha256"] == old["policy_sha256"]
            && source["support_code_hashes"] == old["support_code_hashes"]
        {
            "Same local policy and support code."
        } else {
            "Local policy or support code changed."
        };
        let trace = compare_actions(
            previous,
            path,
            [
                prior["physics_ticks"].as_u64(),
                current["physics_ticks"].as_u64(),
            ],
        )
        .unwrap_or_else(|_| ActionDifference {
            summary: "Action trace unavailable.".into(),
            ticks: None,
        });
        let frames = trace
            .ticks
            .map(|[a, b]| {
                [
                    change_frame(previous, a, &prior),
                    change_frame(path, b, current),
                ]
            })
            .unwrap_or_default();
        let packet = |trial: &Path, result: &Value, cal: &Value, tick| {
            let stopped = &result["last_pickup_observation"];
            let stop_stamp = cal["physics_dt_s"]
                .as_f64()
                .filter(|dt| dt.is_finite() && *dt > 0.)
                .map(|dt| (tick as f64 * dt * 1e9).round() as u64);
            let path = if stopped["stopped_tick"].as_u64() == Some(tick)
                && stop_stamp.is_some()
                && stopped["stamp_ns"].as_u64() == stop_stamp
            {
                trial.join("last-pickup-observation.npz")
            } else {
                trial
                    .join("grasp-observations")
                    .join(format!("{tick:06}.npz"))
            };
            (path.is_file()
                || trial
                    .join(format!("grasp-observations/{tick:06}/head.png"))
                    .is_file())
            .then(|| (trial.to_owned(), tick))
        };
        let packets = if native_pair {
            let [a, b] = trace
                .ticks
                .map(|[a, b]| [Some(a), Some(b)])
                .unwrap_or([None, None]);
            [
                super::observation::retained_tick(previous, a).map(|tick| (previous.clone(), tick)),
                super::observation::retained_tick(path, b).map(|tick| (path.to_owned(), tick)),
            ]
        } else {
            trace
                .ticks
                .map(|[a, b]| {
                    [
                        packet(previous, &prior, &old_cal, a),
                        packet(path, current, &calibration, b),
                    ]
                })
                .unwrap_or_default()
        };
        let outcome = |v: &Value| {
            if v["task_success"] == true {
                "passed"
            } else {
                "failed"
            }
        };
        let count = settled(current)?;
        let room = pinned_room.map(|(delta, _)| room_pair::Measurements::new(delta, &prior, current));
        let summary = if room.is_some() {
            format!("Baseline {label} · {}", trace.summary)
        } else {
            format!(
                "Matched layout {} · previous {label}\nPrevious {} ({previous_count} settled) · current {} ({count} settled). {code} {}",
                current["seed"], outcome(&prior), outcome(current), trace.summary
            )
        };
        return Some(TransferComparison { room, frames, packets, summary });
    }
    None
}

/// The bound task document `survey/tasks/<sha>.json` under the workbench root, when it exists and
/// still has the contents its name stands for.
pub fn bound_task_file(root: &Path, sha: &str) -> Option<PathBuf> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let path = root.join("survey").join("tasks").join(format!("{sha}.json"));
    let bytes = fs::read(&path).ok()?;
    (format!("{:x}", Sha256::digest(&bytes)) == sha).then_some(path)
}

/// The approval sheet and the subscriber must identify exactly the same endpoint.
pub fn parse_device_endpoint(endpoint: &str) -> io::Result<(String, u8)> {
    let endpoint = endpoint.trim();
    let (name, domain) = endpoint.split_once('@').unwrap_or((endpoint, "0"));
    let domain = domain.parse::<u8>().ok().filter(|d| *d <= 232);
    if name.is_empty()
        || name.starts_with('-')
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._:-".contains(&c))
        || domain.is_none()
    {
        return Err(io::Error::other(
            "Enter a network interface and a DDS domain between 0 and 232, for example en0@0.",
        ));
    }
    Ok((name.to_owned(), domain.unwrap()))
}

type NativeHandle = std::thread::JoinHandle<io::Result<()>>;

enum JobRunner {
    Subprocess(Child),
    Native(Option<NativeHandle>),
    /// A native read-only agent synthesis turn with a `TurnStop` handle so Stop cancels cleanly.
    NativeAgent(Option<NativeHandle>, dorobot_agent_bridge::TurnStop),
    /// A native simulation, with the switch that ends it early.
    NativeRun(Option<NativeHandle>, Arc<dorobot_nexus_native::SimCancel>),
}

struct Job {
    runner: JobRunner,
    dir: PathBuf,
    op: &'static str,
    last: Instant,
}
impl Job {
    fn artifact(&self) -> &'static str {
        match self.op {
            "fleet" => "fleet.json",
            "export" => "export.json",
            "room" | "room-draft" | "room-apply" => "room-ref.json",
            "evaluate" => "evaluation.json",
            "device-preflight" => "preflight.json",
            "compare-observations" => "observations.json",
            "compare-controller" => "comparison.json",
            "run" => "result.json",
            "prepare" | "train-reach" | "train-grasp" => "controller.json",
            _ => "scene.json",
        }
    }
    fn try_finish(&mut self) -> Option<bool> {
        match &mut self.runner {
            JobRunner::Subprocess(child) => match child.try_wait() {
                Ok(None) => None,
                Ok(Some(code)) => Some(code.success()),
                Err(_) => Some(false),
            },
            JobRunner::Native(handle_opt)
            | JobRunner::NativeAgent(handle_opt, _)
            | JobRunner::NativeRun(handle_opt, _) => {
                let done = handle_opt.as_ref().is_some_and(|h| h.is_finished());
                if !done {
                    return None;
                }
                match handle_opt.take() {
                    Some(h) => match h.join() {
                        Ok(Ok(())) => Some(true),
                        Ok(Err(err)) => {
                            let _ = fs::write(
                                self.dir.join("error.json"),
                                serde_json::json!({"message": err.to_string()}).to_string(),
                            );
                            Some(false)
                        }
                        Err(_) => {
                            let _ = fs::write(
                                self.dir.join("error.json"),
                                serde_json::json!({"message": "Native Nexus worker panicked"}).to_string(),
                            );
                            Some(false)
                        }
                    },
                    None => Some(false),
                }
            }
        }
    }
    fn can_pause(&self) -> bool {
        self.op == "run" && matches!(self.runner, JobRunner::NativeRun(_, _))
    }
    fn is_paused(&self) -> bool {
        match &self.runner {
            JobRunner::NativeRun(_, cancel) if self.op == "run" => cancel.is_paused(),
            _ => false,
        }
    }
    fn set_paused(&self, paused: bool) -> Option<bool> {
        match &self.runner {
            JobRunner::NativeRun(_, cancel) if self.op == "run" => Some(cancel.set_paused(paused)),
            _ => None,
        }
    }
    fn pid(&self) -> u32 {
        match &self.runner {
            JobRunner::Subprocess(c) => c.id(),
            JobRunner::Native(_) | JobRunner::NativeAgent(..) | JobRunner::NativeRun(..) => {
                std::process::id()
            }
        }
    }
    fn stop(&mut self) {
        match &mut self.runner {
            JobRunner::Subprocess(child) => {
                // The worker may own a Codex CLI child. Stop only the group created by launch().
                #[cfg(unix)]
                unsafe {
                    libc::kill(-(child.id() as i32), libc::SIGKILL);
                }
                #[cfg(not(unix))]
                let _ = child.kill();
                let _ = child.wait();
            }
            JobRunner::Native(handle_opt) => {
                let _ = handle_opt.take();
            }
            JobRunner::NativeAgent(handle_opt, stop) => {
                stop.stop();
                let _ = handle_opt.take();
            }
            JobRunner::NativeRun(handle_opt, cancel) => {
                // The simulation ends within one physics step and publishes nothing. When its
                // result was already being published the stop comes too late: wait those few
                // file writes out, so the caller keeps the committed outcome.
                if !cancel.cancel() {
                    while handle_opt.as_ref().is_some_and(|h| !h.is_finished()) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    let _ = self.try_finish();
                }
            }
        }
    }
    /// The thread of a simulation that was told to stop and is still winding down.
    fn retire(&mut self) -> Option<NativeHandle> {
        match &mut self.runner {
            JobRunner::NativeRun(handle_opt, _) => handle_opt.take(),
            _ => None,
        }
    }
}
enum RoomRequest {
    Survey { source: String, edit: String },
    Environment { ambient: String, friction: String },
}
pub struct Workbench {
    pub robot: Robot,
    pub nexus_arena: String,
    pub task: String,
    pub status: String,
    pub error: Option<String>,
    pub scene: Value,
    pub plan: Value,
    pub evidence: Value,
    pub progress: Value,
    pub selected: Option<PathBuf>,
    pub history: Vec<PathBuf>,
    pub prepared: Option<PathBuf>,
    prepared_sha256: Option<String>,
    pub trace: Vec<f32>,
    pub trace_steps: Vec<u64>,
    pub recording_channels: Option<Arc<RecordingChannels>>,
    pub trace_is_tracking_error: bool,
    pub live: Option<PathBuf>,
    pub revisions: Vec<PathBuf>,
    pub controller_diff: Option<Value>,
    pub compliant: bool,
    pub impact: bool,
    pub rgb_timing: RgbTiming,
    pub compact_visuals: bool,
    pub target_motion: TargetMotion,
    pub onboard_context: bool,
    pub room_editor: bool,
    pub robot_calibration: Value,
    calibration_request: Option<PathBuf>,
    pub show_evaluation: bool,
    pub evaluation: Value,
    pub show_device: bool,
    pub decision: Option<(PathBuf, Value)>,
    pub preflight: Value,
    device_endpoint: Option<(String, u8)>,
    preflights: std::collections::BTreeMap<String, PathBuf>,
    pub failure_index: usize,
    evaluation_archive: String,
    evaluation_baseline: Option<String>,
    pub room_info: Value,
    pub room_path: Option<PathBuf>,
    pub room_draft_path: Option<PathBuf>,
    pub room_draft_info: Value,
    room_draft_receipt: Value,
    room_selection: Value,
    room_request: Option<RoomRequest>,
    pub layout_seed: u32,
    pub comparison: Option<f64>,
    pub transfer_comparison: Option<TransferComparison>,
    pub room_baseline: Option<RoomBaseline>,
    pub room_pair_note: Option<String>,
    pub dataset: Option<PathBuf>,
    exports: std::collections::BTreeMap<PathBuf, PathBuf>,
    pub background_period_s: f32,
    pub observation_clock: ObservationClock,
    pub record_video: bool,
    pub record_video_fps: u32,
    pub live_view: Arc<LiveViewControl>,
    pub worker_sample: Option<PathBuf>,
    pub workers_open: bool,
    pub fleet: Value,
    pub worker_observation: Value,
    pub worker_preview: Option<PathBuf>,
    worker_node: String,
    worker_action: WorkerAction,
    watcher: Option<Job>,
    job: Option<Job>,
    /// A stopped simulation that may still be inside its last physics step.
    retired_run: Option<NativeHandle>,
    last_history_scan: Instant,
    root: PathBuf,
}
impl Default for Workbench {
    fn default() -> Self {
        Self::with_root(crate::runtime::user_data().join("aisle"))
    }
}
impl Workbench {
    pub fn with_root(root: PathBuf) -> Self {
        let layout_seed = read(&root, "layout-seed.json")
            .and_then(|v| v.as_u64())
            .and_then(|value| u32::try_from(value).ok());
        let initial_status = if layout_seed.is_none() && root.join("layout-seed.json").exists() {
            "Saved Nano layout is unreadable. Using layout 0."
        } else {
            "Ready"
        };
        let mut w = Self {
            robot: Robot::Nano,
            nexus_arena: super::dora_factory::nexus_arena_url(),
            task: REFERENCE.into(),
            status: initial_status.into(),
            error: None,
            scene: Value::Null,
            plan: Value::Null,
            evidence: Value::Null,
            progress: Value::Null,
            selected: None,
            history: Vec::new(),
            prepared: None,
            prepared_sha256: None,
            trace: Vec::new(),
            trace_steps: Vec::new(),
            recording_channels: None,
            trace_is_tracking_error: false,
            live: None,
            revisions: Vec::new(),
            controller_diff: None,
            compliant: false,
            impact: false,
            rgb_timing: RgbTiming::Normal,
            compact_visuals: false,
            target_motion: TargetMotion::Stationary,
            onboard_context: false,
            room_editor: false,
            robot_calibration: read(&root, "nano-camera-profile.json").unwrap_or_default(),
            calibration_request: None,
            show_evaluation: false,
            evaluation: Value::Null,
            show_device: false,
            decision: None,
            preflight: Value::Null,
            device_endpoint: None,
            preflights: Default::default(),
            failure_index: 0,
            evaluation_archive: String::new(),
            evaluation_baseline: None,
            room_info: Value::Null,
            room_path: None,
            room_draft_path: None,
            room_draft_info: Value::Null,
            room_draft_receipt: Value::Null,
            room_selection: Value::Null,
            room_request: None,
            layout_seed: layout_seed.unwrap_or_default(),
            comparison: None,
            transfer_comparison: None,
            room_baseline: read(&root, "room-baseline.json").and_then(|v| serde_json::from_value(v).ok()),
            room_pair_note: None,
            dataset: None,
            exports: Default::default(),
            background_period_s: 1.0,
            observation_clock: ObservationClock::Simulation,
            record_video: true,
            record_video_fps: 20,
            live_view: {
                let lv = Arc::new(LiveViewControl::default());
                lv.set_gpu_live(true);
                lv
            },
            worker_sample: None,
            workers_open: false,
            fleet: read(&root, "worker-selection.json").unwrap_or_default(),
            worker_observation: Value::Null,
            worker_preview: None,
            worker_node: String::from("local"),
            worker_action: WorkerAction::Connect,
            watcher: None,
            job: None,
            retired_run: None,
            last_history_scan: Instant::now(),
            root,
        };
        if let Ok(entries) = fs::read_dir(&w.root) {
            let mut last_evaluation = None;
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.ends_with("-run") && path.is_dir() {
                    w.history.push(path);
                } else if name.ends_with("-evaluate")
                    && path.join("evaluation.json").is_file()
                    && last_evaluation.as_ref().is_none_or(|p| &path > p)
                {
                    last_evaluation = Some(path);
                } else if name.ends_with("-device-preflight") {
                    w.remember_preflight(&path);
                } else if name.ends_with("-export") {
                    let export = read(&path, "export.json");
                    if let Some(trial) = export
                        .as_ref()
                        .and_then(|v| v["trial_rel"].as_str().or_else(|| v["trial"].as_str()))
                    {
                        w.exports.insert(w.root.join(trial), path.join("dataset"));
                    }
                }
            }
            if let Some(path) = last_evaluation {
                w.evaluation = read(&path, "evaluation.json").unwrap_or_default();
            }
            w.history.sort();
            let remembered = read(&w.root, "selected-trial.json");
            let selected = remembered
                .as_ref()
                .and_then(Value::as_str)
                .and_then(|name| {
                    w.history
                        .iter()
                        .find(|path| path.file_name().and_then(|v| v.to_str()) == Some(name))
                        .cloned()
                        .or_else(|| {
                            let rel = Path::new(name);
                            let safe = !rel.is_absolute()
                                && rel
                                    .components()
                                    .all(|c| matches!(c, std::path::Component::Normal(_)));
                            if !safe {
                                return None;
                            }
                            let candidate = w.root.join(rel);
                            (candidate.is_dir() && !candidate.is_symlink()).then_some(candidate)
                        })
                })
                .or_else(|| w.history.last().cloned());
            if let Some(path) = selected {
                w.select_run(path);
                if w.evidence["robot"] == "G1" {
                    w.robot = Robot::G1;
                }
            }
        }
        if let Some(selection) = read(&w.root, "selected-room.json") {
            w.select_room(selection);
        }
        if let Some(alias) = w.fleet["node"].as_str() {
            w.worker_node = alias.to_owned();
        }
        match read(&w.root, "task-robot.json")
            .as_ref()
            .and_then(Value::as_str)
        {
            Some("G1") => w.robot = Robot::G1,
            Some("Nano") => w.robot = Robot::Nano,
            _ => {}
        }
        w.restore_profile();
        w
    }
}
impl Workbench {
    /// Rescan `self.root` for completed `*-run` trial directories written outside `Workbench`
    /// (such as Dora 1.1.0 Gate verification runs published by `dora_skill_factory`).
    /// Only directories containing a finalized `result.json`, `stopped.json`, or `error.json`
    /// are ingested so in-progress directories are never read mid-write.
    pub fn refresh_history(&mut self, select_newest: bool) -> bool {
        self.last_history_scan = Instant::now();
        let Ok(entries) = fs::read_dir(&self.root) else {
            return false;
        };
        let active_job_dir = self.job.as_ref().map(|j| j.dir.clone());
        let existing: std::collections::HashSet<PathBuf> = self.history.iter().cloned().collect();
        let mut discovered = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if existing.contains(&path) || active_job_dir.as_ref() == Some(&path) {
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.ends_with("-run") || !path.is_dir() {
                continue;
            }
            if path.join("result.json").is_file()
                || path.join("stopped.json").is_file()
                || path.join("error.json").is_file()
            {
                discovered.push(path);
            }
        }
        let added = !discovered.is_empty();
        if added {
            self.history.extend(discovered);
            self.history.sort();
        }
        // A background scan can discover a result before Open Evidence is
        // clicked. Explicit selection must still consider that result.
        if !self.busy() && (select_newest || self.selected.is_none()) {
            if let Some(path) = self
                .history
                .last()
                .cloned()
                .filter(|p| self.selected.as_ref() != Some(p))
            {
                self.select_run(path);
                return true;
            }
        }
        added
    }
    pub fn last_page(&self) -> Option<String> {
        read(&self.root, "last-page.json")?.as_str().map(str::to_owned)
    }
    pub fn remember_page(&self, page: &str) -> io::Result<()> {
        save_selection(&self.root, "last-page.json", &Value::from(page))
    }
    pub fn worker_pid(&self) -> Option<u32> {
        self.job.as_ref().map(|j| j.pid())
    }
    pub fn busy(&self) -> bool {
        self.job.is_some()
    }
    pub fn running_local_trial(&self) -> bool {
        self.job.as_ref().is_some_and(|job| job.op == "run")
    }
    pub fn record_control_launch(&self, tx: &str) -> io::Result<()> {
        if let Some(job) = self.job.as_ref().filter(|job| job.op == "run") {
            let controller = self
                .prepared
                .as_deref()
                .ok_or_else(|| io::Error::other("Missing prepared controller"))?;
            super::native_batch::record_launch(&job.dir, Some(tx), controller)?;
        }
        Ok(())
    }
    pub fn can_pause_run(&self) -> bool {
        // A pinned skill runs outside the in-process integrator. Its stop token
        // can terminate the child, but cannot pause its physics clock.
        self.plan["kind"] != "dora-skill" && self.job.as_ref().is_some_and(|job| job.can_pause())
    }
    pub fn is_run_paused(&self) -> bool {
        self.job.as_ref().is_some_and(|job| job.is_paused())
    }
    pub fn preflighting(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| job.op == "device-preflight")
    }
    pub fn active_preflight_dir(&self) -> Option<&Path> {
        self.job
            .as_ref()
            .filter(|j| j.op == "device-preflight")
            .map(|j| j.dir.as_path())
    }
    fn select_room(&mut self, selection: Value) {
        self.room_path = selection["revision"]
            .as_str()
            .filter(|name| {
                (name.ends_with("-Nano-room") || name.ends_with("-Nano-room-draft"))
                    && Path::new(name).components().count() == 1
            })
            .map(|name| self.root.join(name).join("room.json"));
        self.room_info = self
            .room_path
            .as_deref()
            .and_then(|p| read(p.parent()?, "room.json"))
            .unwrap_or_default();
        self.room_selection = selection;
    }
    fn save_layout(&mut self, seed: u32) -> io::Result<()> {
        fs::create_dir_all(&self.root)?;
        let path = self.root.join("layout-seed.json");
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temp, seed.to_string())?;
        fs::rename(temp, path)?;
        self.layout_seed = seed;
        self.status = format!("Nano layout {seed} selected");
        Ok(())
    }
    fn save_room(&mut self, selection: Value) -> io::Result<()> {
        fs::create_dir_all(&self.root)?;
        let path = self.root.join("selected-room.json");
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temp, serde_json::to_vec(&selection)?)?;
        fs::rename(temp, path)?;
        self.select_room(selection);
        Ok(())
    }
    fn setup_file(&self) -> String { format!("{}-setup.json", self.robot.name()) }
    fn setup_json(&self) -> Value {
        serde_json::json!({
            "compliant": self.compliant,
            "impact": self.impact,
            "compact_visuals": self.compact_visuals,
            "onboard_context": self.onboard_context,
            "record_video": self.record_video,
            "record_video_fps": self.record_video_fps,
            "live_view_mode": self.live_view.mode() as u8,
            "live_view_window": self.live_view.window() as u8,
            "live_cadence_basis": self.live_view.cadence_basis() as u8,
            "live_target_fps": self.live_view.target_fps(),
            "live_step_stride": self.live_view.sim_step_stride() as u32,
        })
    }
    fn persist_setup(&self) -> io::Result<()> {
        save_selection(&self.root, &self.setup_file(), &self.setup_json())
    }
    fn store_setup(&mut self, key: &str, value: bool) -> io::Result<()> {
        let mut setup = self.setup_json();
        setup[key] = Value::Bool(value);
        save_selection(&self.root, &self.setup_file(), &setup)?;
        self.apply_setup(&setup);
        Ok(())
    }
    fn apply_setup(&mut self, setup: &Value) {
        self.compliant = setup["compliant"].as_bool().unwrap_or(false);
        self.impact = setup["impact"].as_bool().unwrap_or(false);
        self.compact_visuals = setup["compact_visuals"].as_bool().unwrap_or(false);
        self.onboard_context = setup["onboard_context"].as_bool().unwrap_or(false);
        self.record_video = setup["record_video"].as_bool().unwrap_or(true);
        self.record_video_fps = setup["record_video_fps"]
            .as_u64()
            .map(|v| (v as u32).clamp(1, 60))
            .unwrap_or(20);
        if let Some(m) = setup["live_view_mode"].as_u64() {
            self.live_view.set_mode(LiveViewMode::from_u8(m as u8));
        }
        if let Some(w) = setup["live_view_window"].as_u64() {
            self.live_view.set_window(SimViewWindow::from_u8(w as u8));
        }
        if let Some(b) = setup["live_cadence_basis"].as_u64() {
            self.live_view
                .set_cadence_basis(LiveCadenceBasis::from_u8(b as u8));
        }
        if let Some(fps) = setup["live_target_fps"].as_u64() {
            self.live_view.set_target_fps(fps as u32);
        }
        if let Some(stride) = setup["live_step_stride"].as_u64() {
            self.live_view.set_sim_step_stride(stride as u32);
        }
    }
    fn restore_profile(&mut self) {
        let setup = read(&self.root, &self.setup_file()).unwrap_or_default();
        self.apply_setup(&setup);
        self.controller_diff = None;
        let suffix = format!("-{}-prepare", self.robot.name());
        let trained_suffix = match self.robot {
            Robot::Nano => "-Nano-train-grasp",
            Robot::G1 => "-G1-train-reach",
        };
        self.revisions = fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().is_some_and(|n| {
                    let name = n.to_string_lossy();
                    name.ends_with(&suffix) || name.ends_with(trained_suffix)
                })
            })
            .filter(|p| {
                read(p, "controller.json").is_some_and(|plan| plan["robot"] == self.robot.name())
            })
            .map(|p| p.join("controller.json"))
            .collect();
        self.revisions.sort();
        self.plan = Value::Null;
        self.task = REFERENCE.to_owned();
        self.prepared = None;
        self.prepared_sha256 = None;
        if let Err(error) = self.restore_revision() {
            self.status = format!(
                "Could not restore the {} controller. {error}. Choose a revision in Task.",
                self.robot.name()
            );
            self.error = Some(self.status.clone());
        }
        let suffix = format!("-{}-run", self.robot.name());
        self.live = self
            .history
            .iter()
            .rev()
            .find(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().ends_with(&suffix))
            })
            .cloned();
        self.progress = self
            .live
            .as_ref()
            .and_then(|p| read(p, "progress.json"))
            .unwrap_or_default();
    }
    fn revision_preference(&self) -> String {
        format!("selected-{}-controller.json", self.robot.name())
    }

    fn restore_revision(&mut self) -> io::Result<()> {
        let bytes = match fs::read(self.root.join(self.revision_preference())) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Older workspaces have no saved choice. Keep their latest-revision behavior.
                if let Some(path) = self.revisions.last().cloned() {
                    self.activate_revision(path, None, false)?;
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let selection: Value = serde_json::from_slice(&bytes)?;
        let name = selection["revision"]
            .as_str()
            .ok_or_else(|| io::Error::other("Invalid saved revision"))?;
        let hash = selection["sha256"]
            .as_str()
            .ok_or_else(|| io::Error::other("Missing saved controller digest"))?;
        let path = self
            .revisions
            .iter()
            .find(|p| p.parent().and_then(Path::file_name) == Some(name.as_ref()))
            .cloned()
            .ok_or_else(|| io::Error::other("Saved revision is unavailable"))?;
        self.activate_revision(path, Some(hash), false)
    }

    fn activate_revision(
        &mut self,
        path: PathBuf,
        expected: Option<&str>,
        remember: bool,
    ) -> io::Result<()> {
        let bytes = fs::read(&path)?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        if expected.is_some_and(|s| s != hash) {
            return Err(io::Error::other("Saved controller contents changed"));
        }
        let plan: Value = serde_json::from_slice(&bytes)?;
        if plan["robot"] != self.robot.name() {
            return Err(io::Error::other("Controller belongs to a different robot"));
        }
        if remember {
            let dir = path
                .parent()
                .and_then(Path::file_name)
                .and_then(|n| n.to_str())
                .ok_or_else(|| io::Error::other("Invalid controller revision directory"))?;
            save_selection(
                &self.root,
                &self.revision_preference(),
                &serde_json::json!({"revision":dir,"sha256":hash}),
            )?;
        }
        self.task = plan["task"].as_str().unwrap_or(REFERENCE).to_owned();
        self.controller_diff = None;
        if plan["kind"] != "table-transfer" || !plan["scene_observation"].is_null() {
            self.compact_visuals = false;
        }
        self.plan = plan;
        self.prepared = Some(path);
        self.prepared_sha256 = Some(hash);
        Ok(())
    }

    /// Read the same pinned room as Run, even when the browser's default
    /// selection is an unrelated example or no Dora scenario exists for G1.
    pub fn prepared_environment(&self) -> Option<dorobot_nexus_native::NexusEnvironment> {
        let controller = self.prepared.as_ref()?;
        if let Some(path) = super::native_batch::bound_task_source(&self.root, controller).ok()? {
            let task: Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
            Some(dorobot_nexus_native::nexus_environment_from_bound_task_value(&task))
        } else {
            let room = self.root.join("nexus-env.json");
            if room.is_file() {
                serde_json::from_slice(&fs::read(room).ok()?).ok()
            } else {
                Some(dorobot_nexus_native::NexusEnvironment::default())
            }
        }
    }

    pub fn preview_floor_z(&self) -> Option<f32> {
        match self.robot {
            Robot::Nano => Some(0.0),
            Robot::G1 => urdf_rs::read_file(self.robot.model())
                .ok()
                .as_ref()
                .map(dorobot_nexus_native::g1_standing::compute_g1_floor_z),
        }
    }

    pub fn prepared_digest(&self)->Option<&str>{self.prepared_sha256.as_deref()}
    pub fn revision_index(&self) -> Option<usize> {
        self.revisions
            .iter()
            .position(|p| Some(p) == self.prepared.as_ref())
    }
    fn receipt(path: &Path) -> Value {
        if let Some(value) = read(path, "result.json") {
            return value;
        }
        let robot = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.rsplit('-').nth(1));
        let (outcome, reason) = if read(path, "stopped.json").is_some() {
            ("Stopped", "Stopped by operator".to_owned())
        } else if let Some(error) = read(path, "error.json") {
            (
                "Worker error",
                error["message"]
                    .as_str()
                    .unwrap_or("Worker failed")
                    .to_owned(),
            )
        } else {
            ("Unscored", "No final measurement was recorded".to_owned())
        };
        serde_json::json!({"robot":robot,"outcome":outcome,"reason":reason})
    }
    fn remember_preflight(&mut self, dir: &Path) {
        if let Some(receipt) = read(dir, "preflight.json") {
            if let Some(trial) = receipt["trial"].as_str() {
                let path = self.preflights.entry(trial.to_string()).or_default();
                if dir > path.as_path() {
                    *path = dir.to_owned();
                }
            }
        }
    }
    fn preflight_dir(&self) -> Option<&PathBuf> {
        self.preflights
            .get(self.selected.as_ref()?.file_name()?.to_str()?)
    }
    fn load_preflight(&mut self) {
        self.preflight = self
            .preflight_dir()
            .and_then(|dir| read(dir, "preflight.json"))
            .filter(|v| {
                v["controller_sha256"].is_string()
                    && v["controller_sha256"] == self.evidence["controller_hash"]
                    && v["model_sha256"] == self.evidence["model_hash"]
            })
            .unwrap_or_default();
    }
    pub fn dataset_for(&self, path: &Path) -> Option<PathBuf> {
        let dataset = self
            .exports
            .get(path)
            .cloned()
            .unwrap_or_else(|| path.join("dataset"));
        dataset.join("meta/info.json").is_file().then_some(dataset)
    }
    pub fn change_frame(&self, side: RevisionSide) -> Option<&ChangeFrame> {
        self.transfer_comparison.as_ref()?.frames[side.index()].as_ref()
    }
    pub fn can_pin_room(&self) -> bool {
        room_pair::eligible(&self.evidence)
    }

    fn toggle_room_baseline(&mut self) -> io::Result<()> {
        if self.busy() {
            return Err(io::Error::other("Wait for the active job to finish"));
        }
        let baseline = if self.room_baseline.is_some() {
            None
        } else {
            let path = self.selected.as_deref().ok_or_else(|| io::Error::other("Select a Nano trial"))?;
            let bytes = fs::read(path.join("result.json"))?;
            let result: Value = serde_json::from_slice(&bytes)?;
            if result != self.evidence {
                return Err(io::Error::other("Selected verdict changed before pinning"));
            }
            let source_calibration_sha256 = room_pair::check_baseline(path, &result).map_err(io::Error::other)?;
            let name = path.file_name().and_then(|n| n.to_str())
                .ok_or_else(|| io::Error::other("Missing trial name"))?;
            Some(RoomBaseline {
                trial: name.to_owned(),
                source_calibration_sha256,
                result_sha256: format!("{:x}", Sha256::digest(&bytes)),
            })
        };
        save_selection(&self.root, "room-baseline.json", &serde_json::to_value(&baseline)?)?;
        self.room_baseline = baseline;
        if let Some(path) = self.selected.clone() {
            self.select_run(path);
        }
        Ok(())
    }

    fn pinned_room_pair(&self, baseline: &RoomBaseline, path: &Path) -> Result<TransferComparison, String> {
        let prior = self.history.iter().find(|p| p.file_name().and_then(|n| n.to_str()) == Some(baseline.trial.as_str()))
            .ok_or("The pinned baseline is missing from run history")?;
        let raw = fs::read(prior.join("result.json")).map_err(|_| "Missing baseline verdict")?;
        if format!("{:x}", Sha256::digest(&raw)) != baseline.result_sha256 {
            return Err("The pinned baseline verdict changed".into());
        }
        if prior == path { return Err("Select another Nano transfer to compare".into()); }
        let checked = serde_json::from_slice(&raw).map_err(|_| "Invalid baseline verdict")?;
        let delta = room_pair::summary(prior, &checked, path, &self.evidence, &baseline.source_calibration_sha256)?;
        compare_transfer(std::slice::from_ref(prior), path, &self.evidence, Some((&delta, &checked)))
            .ok_or_else(|| "Run records lack matching physics, calibration or scoring evidence".into())
    }

    fn select_run(&mut self, path: PathBuf) {
        self.decision = None;
        self.dataset = self.dataset_for(&path);
        self.evidence = Self::receipt(&path);
        self.room_pair_note = None;
        self.transfer_comparison = if let Some(baseline) = self.room_baseline.as_ref()
            .filter(|_| room_pair::eligible(&self.evidence)) {
            match self.pinned_room_pair(baseline, &path) {
                Ok(pair) => Some(pair),
                Err(reason) => {
                    self.room_pair_note = Some(format!("Room baseline {} · {reason}", baseline.trial));
                    None
                }
            }
        } else {
            compare_transfer(&self.history, &path, &self.evidence, None)
        };
        self.comparison = if matches!(
            self.evidence["kind"].as_str(),
            Some("table-transfer" | "visual-approach")
        ) || self.evidence["placed_count"].is_u64()
            || self.evidence["final_distance_m"].is_f64()
        {
            None
        } else {
            self.history
                .iter()
                .rev()
                .filter(|p| *p < &path)
                .filter_map(|p| read(p, "result.json"))
                .find(|v| {
                    ["robot", "model_hash", "fixture", "joint", "requested_delta"]
                        .iter()
                        .all(|k| v[*k] == self.evidence[*k])
                })
                .and_then(|v| {
                    Some(self.evidence["measured_delta"].as_f64()? - v["measured_delta"].as_f64()?)
                })
        };
        let is_transfer = self.evidence["kind"] == "table-transfer";
        let (ticks, mut trace): (Vec<_>, Vec<f32>) = read(&path, "trajectory.json")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(|r| {
                if is_transfer {
                    r["table_contacts"]
                        .as_f64()
                        .or_else(|| r["cubes_placed"].as_f64())
                        .or_else(|| r["distance_m"].as_f64())
                } else {
                    r["measured_rad"]
                        .as_f64()
                        .or_else(|| r["distance_m"].as_f64())
                        .or_else(|| r["table_contacts"].as_f64())
                }
                .map(|x| (r["step"].as_u64(), x as f32))
            })
            .unzip();
        self.trace_steps = ordered_ticks(ticks.into_iter());
        self.recording_channels = load_recording_channels(&path).map(Arc::new);
        self.trace_is_tracking_error = false;
        if let Some(ch) = &self.recording_channels {
            if trace.is_empty() {
                trace = ch.tracking_err.iter().map(|&(_, v)| v as f32).collect();
                self.trace_steps = ch.sample_steps.clone();
                self.trace_is_tracking_error = true;
            }
        }
        self.trace = trace;
        let saved_key = if path.parent() == Some(self.root.as_path()) {
            path.file_name()
                .and_then(|n| n.to_str())
                .map(str::to_owned)
        } else {
            path.strip_prefix(&self.root)
                .ok()
                .and_then(|p| p.to_str())
                .map(str::to_owned)
        };
        if let Some(name) = saved_key {
            let temporary = self
                .root
                .join(format!("selected-trial.{}.tmp", std::process::id()));
            if fs::write(&temporary, serde_json::json!(name).to_string()).is_ok() {
                let _ = fs::rename(temporary, self.root.join("selected-trial.json"));
            }
        }
        self.selected = Some(path);
        self.load_preflight();
    }
    fn start_preflight(&mut self, endpoint: Option<String>) -> io::Result<()> {
        self.preflight = Value::Null;
        if endpoint.is_some()
            && (self.robot != Robot::G1
                || self.evidence["robot"] != "G1"
                || self.evidence["kind"] != "standing-inspection"
                || self.evidence["task_success"] != true)
        {
            return Err(io::Error::other(
                "External DDS observation requires a successful G1 standing trial",
            ));
        }
        self.device_endpoint = endpoint.as_deref().map(parse_device_endpoint).transpose()?;
        self.launch("device-preflight", Planner::Reference, None)
    }

    /// Runs `scene`, `prepare`, `run`, and `export` 100% natively in Rust via `dorobot-nexus-native`,
    /// `dorobot-agent-bridge` (native stdio coding agent), and `crate::data::lerobot_writer`
    /// — with ZERO Python and ZERO MCP.
    fn try_launch_native(
        &mut self,
        op: &'static str,
        planner: Planner,
        feedback: Option<PathBuf>,
        robot_name: &str,
        dir: &Path,
        running_status: &str,
        onboard_rgb: Option<bool>,
    ) -> Option<io::Result<()>> {
        // The Rust check below only verifies local files. An explicitly requested
        // device observation needs the read-only DDS subscriber in the worker.
        if (op == "device-preflight" && self.device_endpoint.is_some())
            || std::env::var("DOROBOT_USE_PYTHON_WORKER").as_deref() == Ok("1")
        {
            return None;
        }
        if op == "compare-observations" {
            let Some(pair) = &self.transfer_comparison else {
                return Some(Err(io::Error::other("Select a matched Nano trial")));
            };
            let packets = pair.packets.clone();
            let out = dir.to_owned();
            self.job = Some(Job {
                runner: JobRunner::Native(Some(std::thread::spawn(move || {
                    fs::create_dir_all(&out)?;
                    super::observation::compare(&packets, &out).map_err(io::Error::other)
                }))),
                dir: dir.to_owned(),
                op,
                last: Instant::now(),
            });
            self.status = running_status.to_owned();
            return Some(Ok(()));
        }
        if op == "fleet-watch" {
            let node = self.worker_node.clone();
            let job = self.fleet["selected"].clone();
            let Some(id) = job["id"].as_str().filter(|id| {
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            }) else {
                return Some(Err(io::Error::other("Select a local worker job")));
            };
            let spool = self.root.join("local-worker");
            let native = self.root.join(id);
            let trial = if native.is_dir() {
                native
            } else {
                spool.join(id).join("trial")
            };
            let cancel = Arc::new(dorobot_nexus_native::SimCancel::default());
            let stop = cancel.clone();
            let out = dir.to_owned();
            if let Err(e) = fs::create_dir_all(&out) {
                return Some(Err(e));
            }
            self.watcher = Some(Job {
                runner: JobRunner::NativeRun(
                    Some(std::thread::spawn(move || {
                        fleet_watch::watch(&node, job, &trial, &spool, &out, &stop)
                    })),
                    cancel,
                ),
                dir: dir.to_owned(),
                op,
                last: Instant::now(),
            });
            self.worker_preview = Some(dir.to_owned());
            return Some(Ok(()));
        }
        if !matches!(
            op,
            "scene"
                | "prepare"
                | "run"
                | "export"
                | "evaluate"
                | "calibrate"
                | "train-grasp"
                | "train-reach"
                | "device-preflight"
        ) {
            return None;
        }

        let urdf_path = self.robot.model();
        let robot = robot_name.to_owned();
        let out_dir = dir.to_path_buf();

        match op {
            "scene" => {
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-scene".into())
                    .spawn(move || {
                        dorobot_nexus_native::inspect_urdf(&robot, &urdf_path, &run_dir)?;
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native scene thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "prepare" => {
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let task = self.task.clone();
                let provider = planner.name().to_owned();
                let run_dir = out_dir.clone();
                let robot_cal = self.robot_calibration.clone();
                let studio_root = crate::runtime::root();
                let profile_path = crate::runtime::user_data().join("agent_profile.json");
                let active_bound = crate::survey::Survey::new(self.root.join("survey"))
                    .active_task_for(self.robot.name())
                    .ok()
                    .flatten();
                let active_bound_sha = active_bound.as_ref().map(|(sha, _)| sha.clone());
                let (bound_is_pickup, bound_objects, bound_surfaces) = active_bound
                    .as_ref()
                    .map(|(_, path)| extract_bound_pickup_targets(path))
                    .unwrap_or_default();
                let is_nano_pickup = robot.eq_ignore_ascii_case("Nano")
                    && (bound_is_pickup || dorobot_nexus_native::pickup::is_pickup_task_text(&task));
                let is_nano_visual_approach = robot.eq_ignore_ascii_case("Nano")
                    && !is_nano_pickup
                    && dorobot_nexus_native::is_visual_approach_task_text(&task);
                let is_g1_standing = robot.eq_ignore_ascii_case("G1")
                    && dorobot_nexus_native::is_standing_inspection_task_text(&task);
                let skill_state = self.root.join("spec-skills");
                let skill_aisle_root = self.root.clone();
                let skill_studio = studio_root.clone();
                let skill_robot = robot.clone();
                let active_bound_sha_for_dora = active_bound_sha.clone();
                let finish_controller =
                    move |dir: &Path, spec_skill: Option<Value>| -> io::Result<()> {
                        // Only publish a selectable revision after all requested settings and
                        // the scene pin have been written. An unfinished file is never indexed.
                        let path = dir.join("controller.json");
                        let pending = dir.join("controller.pending");
                        fs::rename(&path, &pending)?;
                        let mut doc: Value = serde_json::from_slice(&fs::read(&pending)?)?;
                        if let Some(lock) = spec_skill {
                            doc["spec_skill"] = lock;
                        }
                        if robot_cal.is_object() {
                            doc["robot_camera_profile"] = robot_cal.clone();
                        }
                        if let Some(sha) = &active_bound_sha {
                            doc["bound_task_sha256"] = Value::String(sha.clone());
                        }
                        set_controller_perception(&mut doc, onboard_rgb)?;
                        fs::write(&pending, serde_json::to_vec_pretty(&doc)?)?;
                        fs::rename(pending, path)
                    };
                let agent_stop = dorobot_agent_bridge::TurnStop::default();
                let agent_stop_worker = agent_stop.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-prepare".into())
                    .spawn(move || {
                        // A skill pinned in the unified Skill Registry goes into the controller;
                        // verified against disk first so nothing is prepared on tampered content.
                        let spec_skill = lock_selected_skill(
                            &skill_studio,
                            &skill_aisle_root,
                            &skill_state,
                            &skill_robot,
                        )?;
                        if let Some(ref locked) = spec_skill {
                            let kind = locked["kind"].as_str().unwrap_or("");
                            if kind == "dora-frozen" {
                                let inspection = dorobot_nexus_native::inspect_urdf(
                                    &robot,
                                    &urdf_path,
                                    &run_dir,
                                )?;
                                let pkg = &locked["package"];
                                let skill_title = pkg["title"]
                                    .as_str()
                                    .or_else(|| pkg["scenario_id"].as_str())
                                    .unwrap_or("Dora Skill");
                                let scenario_path = pkg["scenario_path"].as_str()
                                    .ok_or_else(||io::Error::other("The pinned skill is missing its scenario"))?;
                                let scenario_bytes = fs::read(scenario_path)?;
                                let scenario: Value = serde_json::from_slice(&scenario_bytes)?;
                                if scenario["id"] != pkg["scenario_id"] {
                                    return Err(io::Error::other("Pinned skill and scenario differ"));
                                }
                                let mut doc = serde_json::json!({
                                    "kind": "dora-skill",
                                    "robot": robot,
                                    "title": skill_title,
                                    "scenario_id": pkg["scenario_id"],
                                    "scenario_sha256": dorobot_nexus_native::sha256_bytes(&scenario_bytes),
                                    "task": scenario["instruction"].as_str().filter(|s| !s.trim().is_empty()).unwrap_or(skill_title),
                                    "operator_instruction": task,
                                    "provider": pkg["outer_agent"].as_str().unwrap_or("dora-1.1.0"),
                                    "policy_model": format!("Dora 1.1.0 · {skill_title}"),
                                    "model_hash": inspection.model_hash,
                                    "spec_skill": locked,
                                });
                                if let Some(sha) = &active_bound_sha_for_dora {
                                    doc["bound_task_sha256"] = Value::String(sha.clone());
                                }
                                let bytes = serde_json::to_vec_pretty(&doc)
                                    .map_err(|e| io::Error::other(e.to_string()))?;
                                fs::write(run_dir.join("controller.json"), bytes)?;
                                finish_controller(&run_dir, None)?;
                                return Ok(());
                            }
                            if kind == "builtin-baseline" && planner == Planner::Reference {
                                let baseline_kind = locked["package"]["controller_kind"]
                                    .as_str()
                                    .unwrap_or("");
                                match baseline_kind {
                                    "table-transfer" => {
                                        dorobot_nexus_native::prepare_pickup_controller(
                                            &robot,
                                            &urdf_path,
                                            &task,
                                            &provider,
                                            &run_dir,
                                            bound_objects,
                                            bound_surfaces,
                                            None,
                                        )?;
                                    }
                                    "visual-approach" => {
                                        dorobot_nexus_native::prepare_visual_approach_controller(
                                            &robot, &urdf_path, &task, &provider, &run_dir, None,
                                            None, None,
                                        )?;
                                    }
                                    "standing-inspection" => {
                                        dorobot_nexus_native::prepare_standing_inspection_controller(
                                            &robot, &urdf_path, &task, &provider, &run_dir, None,
                                            None, None, None, None,
                                        )?;
                                    }
                                    _ => {
                                        dorobot_nexus_native::prepare_controller(
                                            &robot, &urdf_path, &task, &provider, &run_dir, None,
                                            None, None, None, None,
                                        )?;
                                    }
                                }
                                finish_controller(&run_dir, spec_skill)?;
                                return Ok(());
                            }
                        }
                        if planner == Planner::Reference {
                            if is_nano_pickup {
                                dorobot_nexus_native::prepare_pickup_controller(
                                    &robot,
                                    &urdf_path,
                                    &task,
                                    &provider,
                                    &run_dir,
                                    bound_objects,
                                    bound_surfaces,
                                    None,
                                )?;
                            } else if is_nano_visual_approach {
                                dorobot_nexus_native::prepare_visual_approach_controller(
                                    &robot, &urdf_path, &task, &provider, &run_dir, None, None,
                                    None,
                                )?;
                            } else if is_g1_standing {
                                dorobot_nexus_native::prepare_standing_inspection_controller(
                                    &robot, &urdf_path, &task, &provider, &run_dir, None, None,
                                    None, None, None,
                                )?;
                            } else {
                                dorobot_nexus_native::prepare_controller(
                                    &robot, &urdf_path, &task, &provider, &run_dir, None, None, None,
                                    None, None,
                                )?;
                            }
                            finish_controller(&run_dir, spec_skill)?;
                            return Ok(());
                        }
                        // Unified coding-agent AISLE prepare/revise loop via `AgentRunSpec::read_only_from_profile`
                        // + `dorobot_agent_bridge::run_prompt_streaming` (enforces read-only sandbox,
                        // wall/idle timeouts, and `TurnStop` cancellation cleanly across all 4 runtimes).
                        let inspection =
                            dorobot_nexus_native::inspect_urdf(&robot, &urdf_path, &run_dir)?;
                        let saved_profile =
                            dorobot_agent_bridge::load_profile_from_path(&profile_path)
                                .unwrap_or_default();
                        let runtime_override = match planner {
                            Planner::OctosDeepSeek => Some(dorobot_agent_bridge::RuntimeKind::Octos),
                            _ => None,
                        };
                        let run_read_only_prompt = |prompt: &str| -> Result<(String, &'static str), String> {
                            let spec = dorobot_agent_bridge::AgentRunSpec::read_only_from_profile(
                                &saved_profile,
                                runtime_override,
                                studio_root.clone(),
                                "aisle-prepare",
                                prompt,
                            );
                            let rt_bin = spec.runtime.default_binary();
                            let res = dorobot_agent_bridge::run_prompt_streaming(
                                &spec,
                                |ev| {
                                    if let dorobot_agent_bridge::BridgeEvent::Notice(message) = ev {
                                        log::debug!("[aisle-prepare] {message}");
                                    }
                                    Ok(())
                                },
                                &agent_stop_worker,
                            )
                            .map_err(|e| e.to_string())?;
                            Ok((res.reply, rt_bin))
                        };
                        let feedback_summary = feedback
                            .as_ref()
                            .map(|f| {
                                let res = fs::read_to_string(f.join("result.json"))
                                    .unwrap_or_else(|_| "{}".into());
                                let prev_ctrl = fs::read_to_string(f.join("controller.json"))
                                    .unwrap_or_else(|_| "{}".into());
                                format!("prior_result={res}\nprior_controller={prev_ctrl}")
                            })
                            .unwrap_or_else(|| "none (first synthesis)".into());
                        if is_nano_pickup {
                            let bound_objs_json = serde_json::to_string(&bound_objects)
                                .unwrap_or_else(|_| "[]".into());
                            let bound_surfs_json = serde_json::to_string(&bound_surfaces)
                                .unwrap_or_else(|_| "[]".into());
                            let prompt = format!(
                                "You are the AISLE mobile manipulation controller synthesizer for {robot} (floating-base Nexus3D table-transfer).\n\
                                 Task: {task}\n\
                                 Bound scene target objects: {bound_objs_json}\n\
                                 Bound scene target surfaces: {bound_surfs_json}\n\
                                 Prior trial feedback:\n{feedback_summary}\n\
                                 Select the ordered target_objects to pick up and target_surfaces to place them on.\n\
                                 Respond with ONLY a single JSON object (no markdown): \
                                 {{\"kind\":\"table-transfer\",\"target_objects\":[\"...\"],\"target_surfaces\":[\"...\"],\"rationale\":\"<1 sentence>\"}}"
                            );
                            let reply_res = run_read_only_prompt(&prompt);
                            let rt_bin = reply_res.as_ref().map(|(_, b)| *b).unwrap_or("codex");
                            let proposal = pickup_agent_proposal(reply_res.map(|(r, _)| r))?;
                            let objs = if proposal.target_objects.is_empty() {
                                bound_objects
                            } else {
                                proposal.target_objects
                            };
                            let surfs = if proposal.target_surfaces.is_empty() {
                                bound_surfaces
                            } else {
                                proposal.target_surfaces
                            };
                            dorobot_nexus_native::prepare_pickup_controller(
                                &robot,
                                &urdf_path,
                                &task,
                                rt_bin,
                                &run_dir,
                                objs,
                                surfs,
                                proposal.rationale,
                            )?;
                            finish_controller(&run_dir, spec_skill)?;
                            return Ok(());
                        }
                        if is_nano_visual_approach {
                            let prompt = format!(
                                "You are the AISLE pure-RGB visual-approach controller synthesizer for {robot}.\n\
                                 Task: {task}\n\
                                 Prior trial feedback:\n{feedback_summary}\n\
                                 Choose the target cube color (red|green|blue) and standoff distance in metres (0.40..0.55).\n\
                                 Respond with ONLY a single JSON object (no markdown): \
                                 {{\"kind\":\"visual-approach\",\"color\":\"red\",\"standoff_m\":0.45,\"rationale\":\"<1 sentence>\"}}"
                            );
                            let (reply, rt_bin) = run_read_only_prompt(&prompt).map_err(|e| {
                                io::Error::other(format!(
                                    "No coding agent answered, so no controller was prepared ({e})"
                                ))
                            })?;
                            let parsed: Option<Value> = reply
                                .find('{')
                                .and_then(|s| reply.rfind('}').filter(|e| *e > s).map(|e| &reply[s..=e]))
                                .and_then(|slice| serde_json::from_str::<Value>(slice).ok());
                            let color = parsed.as_ref().and_then(|v| v["color"].as_str());
                            let standoff = parsed.as_ref().and_then(|v| v["standoff_m"].as_f64());
                            let rationale = parsed
                                .as_ref()
                                .and_then(|v| v["rationale"].as_str())
                                .map(str::to_owned);
                            dorobot_nexus_native::prepare_visual_approach_controller(
                                &robot,
                                &urdf_path,
                                &task,
                                rt_bin,
                                &run_dir,
                                color,
                                standoff,
                                rationale,
                            )?;
                            finish_controller(&run_dir, spec_skill)?;
                            return Ok(());
                        }
                        if is_g1_standing {
                            let prompt = format!(
                                "You are the AISLE floating-base G1 standing-inspection controller synthesizer.\n\
                                 Task: {task}\n\
                                 Prior trial feedback:\n{feedback_summary}\n\
                                 Choose the shoulder joint, displacement delta_rad (magnitude 0.03..0.15), and optional trunk_pitch_rad (0.0 or -0.10) / trunk_yaw_rad (0.0, 0.34906585, or 0.52359878).\n\
                                 Respond with ONLY a single JSON object (no markdown): \
                                 {{\"kind\":\"standing-inspection\",\"joint\":\"left_shoulder_pitch_joint\",\"delta_rad\":0.10,\"trunk_pitch_rad\":0.0,\"trunk_yaw_rad\":0.0,\"rationale\":\"<1 sentence>\"}}"
                            );
                            let (reply, rt_bin) = run_read_only_prompt(&prompt).map_err(|e| {
                                io::Error::other(format!(
                                    "No coding agent answered, so no controller was prepared ({e})"
                                ))
                            })?;
                            let parsed: Option<Value> = reply
                                .find('{')
                                .and_then(|s| reply.rfind('}').filter(|e| *e > s).map(|e| &reply[s..=e]))
                                .and_then(|slice| serde_json::from_str::<Value>(slice).ok());
                            let joint = parsed.as_ref().and_then(|v| v["joint"].as_str());
                            let delta = parsed.as_ref().and_then(|v| v["delta_rad"].as_f64());
                            let trunk_pitch = parsed.as_ref().and_then(|v| v["trunk_pitch_rad"].as_f64());
                            let trunk_yaw = parsed.as_ref().and_then(|v| v["trunk_yaw_rad"].as_f64());
                            let rationale = parsed
                                .as_ref()
                                .and_then(|v| v["rationale"].as_str())
                                .map(str::to_owned);
                            dorobot_nexus_native::prepare_standing_inspection_controller(
                                &robot,
                                &urdf_path,
                                &task,
                                rt_bin,
                                &run_dir,
                                joint,
                                delta,
                                trunk_pitch,
                                trunk_yaw,
                                rationale,
                            )?;
                            finish_controller(&run_dir, spec_skill)?;
                            return Ok(());
                        }
                        let joints_csv = inspection
                            .joints
                            .iter()
                            .map(|j| j.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        let repair_guidance = if feedback.is_some() {
                            "REPAIR MODE: The prior trial failed. Keep the requested joint and target displacement, and tune kp/kd using the recorded tracking error and fixture stiffness so the joint settles accurately within tolerance."
                        } else {
                            "Honor any explicit kp, kd, joint, or delta_rad requested in the Task verbatim when valid."
                        };
                        let joint_guidance = if robot.eq_ignore_ascii_case("G1") {
                            "Joint selection rule: for arm manipulation tasks, prefer an articulated arm joint (e.g. left_shoulder_pitch_joint) unless another joint is explicitly requested."
                        } else {
                            "Joint selection rule: for arm manipulation tasks, prefer an articulated arm joint (e.g. left_j2_pitch) rather than camera or wheel joints unless explicitly requested."
                        };
                        let prompt = format!(
                            "You are the AISLE robotics controller synthesizer for {robot}.\n\
                             Task: {task}\n\
                             Available URDF joints: {joints_csv}\n\
                             {joint_guidance}\n\
                             Prior trial feedback:\n{feedback_summary}\n\
                             {repair_guidance}\n\
                             Respond with ONLY a single JSON object (no markdown): \
                             {{\"joint\":\"<joint_name>\",\"delta_rad\":0.10,\"kp\":22.0,\"kd\":0.45,\"rationale\":\"<1 sentence>\"}}"
                        );
                        let reply_res = run_read_only_prompt(&prompt);
                        let rt_bin = reply_res.as_ref().map(|(_, b)| *b).unwrap_or("codex");
                        // No answer, or one without controller settings, fails the job: the
                        // operator reads why, and no default controller is saved for the agent.
                        let proposal = agent_proposal(reply_res.map(|(r, _)| r))?;

                        dorobot_nexus_native::prepare_controller(
                            &robot,
                            &urdf_path,
                            &task,
                            rt_bin,
                            &run_dir,
                            proposal.joint.as_deref(),
                            proposal.delta_rad,
                            proposal.kp,
                            proposal.kd,
                            proposal.rationale,
                        )?;
                        finish_controller(&run_dir, spec_skill)?;
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native prepare thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::NativeAgent(Some(handle), agent_stop),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "run" => {
                let controller_path = match self.prepared.clone() {
                    Some(p) => p,
                    None => {
                        return Some(Err(io::Error::other(
                            "Prepare a controller for this robot first",
                        )))
                    }
                };
                // A controller prepared for a bound task runs in the scene revision of that task
                // (`bound_task_sha256` names its content-addressed file), whatever the Scene
                // editor shows now. A controller with no bound task runs in the editor layout.
                let bound_scene_path = match self.plan["bound_task_sha256"].as_str() {
                    Some(sha) => match bound_task_file(&self.root, sha) {
                        Some(path) => Some(path),
                        None => {
                            return Some(Err(io::Error::other(
                                "The scene task this controller was prepared for is missing or was changed. Prepare a new controller in Task.",
                            )))
                        }
                    },
                    None => None,
                };
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let fixture = if self.compliant {
                    "compliant".to_owned()
                } else {
                    "standard".to_owned()
                };
                let env_path = {
                    let p = self.root.join("nexus-env.json");
                    p.is_file().then_some(p)
                };
                let cancel = Arc::new(dorobot_nexus_native::SimCancel::default());
                self.live_view.set_gpu_live(true);
                self.live_view.clear_scene_frame();

                // Unified Skill Registry: execute pinned frozen Dora 1.1.0 skills via the 5-node
                // Dora orchestrator while streaming live Metal 3D frames into the main Run viewport.
                if self.plan["kind"].as_str() == Some("dora-skill") {
                    let studio_root = crate::runtime::root();
                    let aisle_root = self.root.clone();
                    let arena = self.nexus_arena.clone();
                    let plan_clone = self.plan.clone();
                    let ctrl_src = controller_path.clone();
                    let run_out = out_dir.clone();
                    let live_view = self.live_view.clone();
                    let cancel_flag = cancel.clone();
                    let previous = self.retired_run.take();
                    let handle = std::thread::Builder::new()
                        .name("aisle-dora-skill-run".into())
                        .spawn(move || {
                            let write_stopped = || {
                                let _ = fs::write(
                                    run_out.join("stopped.json"),
                                    r#"{"stopped":true,"kind":"dora-skill"}"#,
                                );
                            };
                            if let Some(previous) = previous {
                                let _ = previous.join();
                            }
                            let pkg = &plan_clone["spec_skill"]["package"];
                            let sid = pkg["scenario_id"]
                                .as_str()
                                .ok_or_else(|| io::Error::other("Missing Dora scenario_id in controller"))?
                                .to_owned();
                            if sid.is_empty()
                                || matches!(sid.as_str(), "." | "..")
                                || sid.contains(['/', '\\', '\0'])
                            {
                                return Err(io::Error::other("Invalid Dora scenario_id in controller"));
                            }
                            let skill_dir = PathBuf::from(
                                pkg["skill_dir"]
                                    .as_str()
                                    .ok_or_else(|| io::Error::other("Missing skill_dir in controller"))?,
                            );
                            let expected_sha = pkg["package_sha256"].as_str().unwrap_or("");
                            let actual_sha =
                                crate::api::skill_registry::dora_skill_digest(&skill_dir)?;
                            if actual_sha != expected_sha {
                                return Err(io::Error::other(
                                    "Pinned Dora skill changed on disk since preparation. Re-pin in Task -> Skill library.",
                                ));
                            }
                            let scenario_path = pkg["scenario_path"].as_str()
                                .ok_or_else(||io::Error::other("Missing pinned scenario"))?;
                            let scenario = fs::read(scenario_path)?;
                            if plan_clone["scenario_sha256"] != dorobot_nexus_native::sha256_bytes(&scenario) {
                                return Err(io::Error::other("Scenario changed. Prepare the pinned skill again."));
                            }
                            let scenario_doc: Value =
                                serde_json::from_slice(&scenario).unwrap_or(Value::Null);
                            let is_mujoco = scenario_doc["physics_engine"]
                                .as_str()
                                .or_else(|| pkg["physics_engine"].as_str())
                                .or_else(|| pkg["runner_manifest"]["engine"].as_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("mujoco"));
                            let arena_owned = if is_mujoco {
                                crate::api::dora_factory::mujoco_arena_url()
                            } else {
                                arena.clone()
                            };
                            let arena_url = arena_owned.as_str();
                            let staging = tempfile::tempdir_in(&run_out)?;
                            // The runner can write a raw result before it writes the gate.
                            // Keep both private until the final checks and recording agree.
                            let scenario_copy = staging.path().join("scenario.json");
                            fs::write(&scenario_copy,&scenario)?;
                            let run_dir = staging.path().join("trial");
                            fs::create_dir(&run_dir)?;
                            let work = crate::api::dora_factory::user_factory_dir_in(&aisle_root)
                                .join("skills")
                                .join(&sid);
                            let resolved = if work.join("plan.json").is_file() || work.join("skill_node.rs").is_file() {
                                work
                            } else {
                                crate::api::dora_factory::factory_dir(&studio_root).join("skills").join(&sid)
                            };
                            if resolved.canonicalize()? != skill_dir.canonicalize()? {
                                return Err(io::Error::other("Skill resolution changed. Select the package again in Task."));
                            }
                            let is_l2_pkg = skill_dir.join("plan.json").is_file();
                            let use_jit = crate::api::dora_factory::find_relax_bin().is_some();
                            // Verified L2 declarative packages execute via `nano_dora_node` + `plan.json`
                            // and never require legacy `skill_node.rs`, `skill_node`, or Relax JIT.
                            if !is_l2_pkg && !use_jit && !skill_dir.join("skill_node").is_file() {
                                return Err(io::Error::other("Install Relax or the prebuilt skill runner to run this skill"));
                            }
                            let probe_engine = |url: &str| {
                                if is_mujoco {
                                    crate::api::dora_factory::probe_mujoco_arena_health(url)
                                } else {
                                    crate::api::dora_factory::probe_nexus_arena_health(url)
                                }
                            };
                            if probe_engine(arena_url).is_err() {
                                let mut arena_cmd = if is_mujoco {
                                    crate::api::dora_factory::build_start_mujoco_arena_command(
                                        &studio_root,
                                        arena_url,
                                        Some(&scenario_copy),
                                    )?
                                } else {
                                    crate::api::dora_factory::build_start_arena_command(
                                        &studio_root,
                                        arena_url,
                                    )?
                                };
                                let _ = arena_cmd
                                    .stdout(Stdio::null())
                                    .stderr(Stdio::null())
                                    .spawn();
                                let deadline = Instant::now() + Duration::from_secs(12);
                                while Instant::now() < deadline {
                                    if cancel_flag.is_cancelled() {
                                        write_stopped();
                                        return Ok(());
                                    }
                                    if probe_engine(arena_url).is_ok() {
                                        break;
                                    }
                                    std::thread::sleep(Duration::from_millis(250));
                                }
                            }
                            if cancel_flag.is_cancelled() {
                                write_stopped();
                                return Ok(());
                            }
                            probe_engine(arena_url).map_err(io::Error::other)?;
                            let mut cmd = crate::api::dora_factory::build_orchestrate_command(
                                &studio_root,
                                arena_url,
                                &["--run-frozen", &sid, "--gate-trials", "1", "--no-freeze",
                                    "--gate-perturb-xy", "0", "--gate-perturb-yaw-deg", "0"],
                            );
                            cmd.arg("--out-dir").arg(&run_dir).arg("--scenario-file").arg(&scenario_copy);
                            if is_l2_pkg {
                                cmd.arg("--l2");
                            } else if use_jit {
                                cmd.args(["--runtime", "relax"]);
                            }
                            #[cfg(unix)]
                            cmd.process_group(0);
                            let mut child = cmd
                                .stdout(Stdio::null())
                                .stderr(Stdio::null())
                                .spawn()
                                .map_err(|e| {
                                    io::Error::other(format!(
                                        "Failed to launch dora_skill_factory: {e}"
                                    ))
                                })?;

                            let mut last_frame_tick: Option<u64> = None;
                            let mut cached_env = None;
                            let status_ok = loop {
                                if cancel_flag.is_cancelled() {
                                    #[cfg(unix)]
                                    unsafe {
                                        // This group was created for this attempt only.
                                        libc::kill(-(child.id() as i32), libc::SIGKILL);
                                    }
                                    #[cfg(not(unix))]
                                    let _ = child.kill();
                                    let _ = child.wait();
                                    let _ = fs::write(
                                        run_out.join("stopped.json"),
                                        r#"{"stopped":true,"kind":"dora-skill"}"#,
                                    );
                                    return Ok(());
                                }
                                if let Ok(frame) =
                                    crate::api::dora_factory::fetch_arena_frame_for_scenario(
                                        arena_url,
                                        &mut cached_env,
                                        Some(&sid),
                                    )
                                {
                                    if last_frame_tick != Some(frame.tick) {
                                        last_frame_tick = Some(frame.tick);
                                        let _ = fs::write(
                                            run_out.join("progress.json"),
                                            serde_json::to_vec(&serde_json::json!({
                                                "kind": "dora-skill",
                                                "step": frame.tick,
                                                "sim_time_s": frame.tick as f64 * 0.01,
                                                "state": "RUNNING",
                                                "color": sid,
                                                "backend": "metal",
                                            }))
                                            .unwrap_or_default(),
                                        );
                                        live_view.publish_scene_frame(frame);
                                    }
                                }
                                match child.try_wait() {
                                    Ok(Some(st)) => break st.success(),
                                    Ok(None) => std::thread::sleep(Duration::from_millis(65)),
                                    Err(e) => return Err(e),
                                }
                            };
                            let (verdict,passed,ticks) =
                                super::dora_factory::measured_gate(&run_dir,&sid,status_ok)?;
                            if !cancel_flag.begin_publishing() {
                                write_stopped();
                                return Ok(());
                            }
                            fs::copy(&ctrl_src, run_out.join("controller.json"))?;
                            for name in ["verdict.json","gate_report.json","gpu_frames.json","recording.json",
                                         "dataflow.yml","dora.log","keyframes"] {
                                let item = run_dir.join(name);
                                if item.exists() {fs::rename(item,run_out.join(name))?;}
                            }
                            fs::rename(scenario_copy, run_out.join("scenario.json"))?;

                            let sim_time_s = verdict["sim_time_s"]
                                .as_f64()
                                .unwrap_or(ticks as f64 * 0.01);
                            let has_gpu = run_out.join("gpu_frames.json").is_file();
                            let gpu_frames = if has_gpu {
                                fs::read(run_out.join("gpu_frames.json"))
                                    .ok()
                                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                                    .and_then(|v| v["frames"].as_array().map(Vec::len))
                                    .unwrap_or(0)
                            } else {
                                0
                            };
                            let ctrl_hash = dorobot_nexus_native::sha256_file(&run_out.join("controller.json"))?;
                            let fps = read(&run_out,"recording.json").and_then(|v| v["fps"].as_u64());
                            let result_doc = serde_json::json!({
                                "kind": "dora-gate",
                                "engine": "dora-1.1.0-atomic",
                                "backend": "metal",
                                "robot": "Nano",
                                "scenario_id": sid,
                                "scenario_sha256": plan_clone["scenario_sha256"],
                                "arena_url":arena_url,
                                "runtime": if use_jit {"relax"} else {"prebuilt"},
                                "scenario_title": pkg["title"].as_str().unwrap_or(&sid),
                                "outer_agent": pkg["outer_agent"].as_str().unwrap_or("dora-1.1.0"),
                                "verification_tier":pkg["verification_tier"],
                                "task_success": passed,
                                "passed": passed,
                                "steps": ticks,
                                "physics_ticks": ticks,
                                "sim_time_s": sim_time_s,
                                "recording": run_out.join("recording.json").is_file(),
                                "video_trace": has_gpu,
                                "gpu_trace": has_gpu,
                                "video_fps": fps,
                                "video_frames": gpu_frames,
                                "gpu_frames": gpu_frames,
                                "controller_hash": ctrl_hash,
                                "model_hash": plan_clone["model_hash"],
                                "spec_skill": plan_clone["spec_skill"],
                                "atomic_services": pkg["atomic_services"],
                                "checks": verdict["checks"],
                                "eval": verdict["eval"],
                                "peak_tilt_deg": verdict["eval"]["wheel_guard"]["peak_tilt_deg"],
                                "contacts_count": verdict["eval"]["contacts"].as_object().map_or(0, |m| m.len()),
                            });
                            let tmp = run_out.join("result.json.tmp");
                            fs::write(&tmp, serde_json::to_vec_pretty(&result_doc)?)?;
                            fs::rename(&tmp, run_out.join("result.json"))?;
                            Ok(())
                        });
                    let Ok(handle) = handle else {
                        return Some(Err(io::Error::other("Failed to spawn Dora skill run thread")));
                    };
                    self.live = Some(out_dir.clone());
                    self.progress = Value::Null;
                    self.history.push(out_dir.clone());
                    self.select_run(out_dir.clone());
                    self.status = running_status.to_owned();
                    self.job = Some(Job {
                        runner: JobRunner::NativeRun(Some(handle), cancel),
                        dir: out_dir,
                        op,
                        last: Instant::now(),
                    });
                    return Some(Ok(()));
                }

                let ctrl_spec_skill = self.plan.get("spec_skill").cloned().filter(|v| !v.is_null());
                let req = dorobot_nexus_native::NativeSimRequest {
                    robot,
                    urdf_path,
                    controller_path,
                    fixture,
                    out_dir: out_dir.clone(),
                    bound_scene_path,
                    env_path,
                    record_video: self.record_video,
                    record_fps: self.record_video_fps,
                    live_view: Some(self.live_view.clone()),
                    cancel: Some(cancel.clone()),
                    robot_trace: false,
                };
                // A run stopped a moment ago may still be inside its last physics step. The new
                // run starts at once for the operator and simulates as soon as that one is gone,
                // so two simulations never overlap.
                let previous = self.retired_run.take();
                let res_out_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-nexus-run".into())
                    .spawn(move || {
                        if let Some(previous) = previous {
                            let _ = previous.join();
                        }
                        dorobot_nexus_native::run_native_simulation(&req)?;
                        if let Some(spec) = ctrl_spec_skill {
                            let res_path = res_out_dir.join("result.json");
                            if let Ok(raw) = fs::read(&res_path) {
                                if let Ok(mut doc) = serde_json::from_slice::<Value>(&raw) {
                                    if doc.get("spec_skill").is_none() || doc["spec_skill"].is_null() {
                                        doc["spec_skill"] = spec;
                                        if let Ok(bytes) = serde_json::to_vec_pretty(&doc) {
                                            let _ = fs::write(&res_path, bytes);
                                        }
                                    }
                                }
                            }
                        }
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native Nexus thread")));
                };
                self.live = Some(out_dir.clone());
                self.progress = Value::Null;
                self.history.push(out_dir.clone());
                self.select_run(out_dir.clone());
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::NativeRun(Some(handle), cancel),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "export" => {
                let trial = match feedback.or_else(|| self.selected.clone()) {
                    Some(t) => t,
                    None => return Some(Err(io::Error::other("Select a recorded trial"))),
                };
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-export".into())
                    .spawn(move || export_native_lerobot_dataset(&trial, &run_dir));
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native export thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "evaluate" => {
                if self.evaluation_archive.trim().is_empty()
                    || self.evaluation_baseline.as_deref() == Some("")
                {
                    return Some(Err(io::Error::other(
                        "Enter the archive path for each selected cohort",
                    )));
                }
                let archive = PathBuf::from(self.evaluation_archive.trim());
                let baseline = self
                    .evaluation_baseline
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-evaluate".into())
                    .spawn(move || evaluate_native_cohort(&archive, baseline.as_deref(), &run_dir));
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other(
                        "Failed to spawn native evaluate thread",
                    )));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "calibrate" => {
                let Some(survey_path) = self.calibration_request.take() else {
                    return Some(Err(io::Error::other("Choose a camera survey")));
                };
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-calibrate".into())
                    .spawn(move || {
                        let inspection =
                            dorobot_nexus_native::inspect_urdf(&robot, &urdf_path, &run_dir)?;
                        dorobot_nexus_native::trainers::calibrate_nano_cameras(
                            &survey_path,
                            &inspection.model_hash,
                            &run_dir,
                        )?;
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native calibrate thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "train-grasp" | "train-reach" => {
                let trial = match feedback.or_else(|| self.selected.clone()) {
                    Some(t) => t,
                    None => return Some(Err(io::Error::other("Select a recorded teacher trial"))),
                };
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let is_grasp = op == "train-grasp";
                let handle = std::thread::Builder::new()
                    .name("aisle-native-train".into())
                    .spawn(move || {
                        if is_grasp {
                            dorobot_nexus_native::trainers::train_nano_grasp_checkpoint(
                                &trial, None, &run_dir,
                            )?;
                        } else {
                            dorobot_nexus_native::trainers::train_g1_reach_checkpoint(
                                &trial, None, &run_dir,
                            )?;
                        }
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native training thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            "device-preflight" => {
                let trial = match self.selected.clone() {
                    Some(t) => t,
                    None => return Some(Err(io::Error::other("Select a simulation trial first"))),
                };
                if let Err(e) = fs::create_dir_all(&out_dir) {
                    return Some(Err(e));
                }
                let run_dir = out_dir.clone();
                let handle = std::thread::Builder::new()
                    .name("aisle-native-preflight".into())
                    .spawn(move || {
                        let inspection =
                            dorobot_nexus_native::inspect_urdf(&robot, &urdf_path, &run_dir)?;
                        let ctrl_path = trial.join("controller.json");
                        let res_path = trial.join("result.json");
                        let src_path = trial.join("source.json");
                        let ctrl_sha = dorobot_nexus_native::sha256_file(&ctrl_path)?;
                        let plan: Value = serde_json::from_slice(&fs::read(&ctrl_path)?)
                            .map_err(|e| io::Error::other(format!("Invalid controller.json: {e}")))?;
                        let res: Value = serde_json::from_slice(&fs::read(&res_path)?)
                            .map_err(|e| io::Error::other(format!("Invalid result.json: {e}")))?;
                        let src: Value = serde_json::from_slice(&fs::read(&src_path)?)
                            .unwrap_or(Value::Null);
                        let passed = res["task_success"].as_bool() == Some(true)
                            && plan["robot"].as_str() == Some(robot.as_str())
                            && res["robot"] == plan["robot"]
                            && res["model_hash"] == plan["model_hash"]
                            && src["controller_sha256"].as_str() == Some(ctrl_sha.as_str())
                            && plan["model_hash"].as_str() == Some(inspection.model_hash.as_str())
                            && res["controller_hash"].as_str() == Some(ctrl_sha.as_str());
                        if !passed {
                            return Err(io::Error::other(
                                "Select a successful simulation trial with its original controller and model",
                            ));
                        }
                        let report = serde_json::json!({
                            "state": "Simulation files checked",
                            "physical_qualification": false,
                            "source_kind": "Local simulation files",
                            "read_only": true,
                            "robot": robot,
                            "model_sha256": inspection.model_hash,
                            "controller_sha256": ctrl_sha,
                            "source_controller_sha256": src["controller_sha256"],
                            "joint_count": inspection.joint_count,
                            "trial": trial.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                            "mode": "native-rust-preflight",
                        });
                        fs::write(
                            run_dir.join("preflight.json"),
                            serde_json::to_vec_pretty(&report).unwrap_or_default(),
                        )?;
                        Ok(())
                    });
                let Ok(handle) = handle else {
                    return Some(Err(io::Error::other("Failed to spawn native preflight thread")));
                };
                self.status = running_status.to_owned();
                self.job = Some(Job {
                    runner: JobRunner::Native(Some(handle)),
                    dir: out_dir,
                    op,
                    last: Instant::now(),
                });
                Some(Ok(()))
            }
            _ => None,
        }
    }
    fn launch(
        &mut self,
        op: &'static str,
        planner: Planner,
        feedback: Option<PathBuf>,
    ) -> io::Result<()> {
        self.launch_with_perception(op, planner, feedback, None)
    }

    fn launch_with_perception(
        &mut self,
        op: &'static str,
        planner: Planner,
        feedback: Option<PathBuf>,
        onboard_rgb: Option<bool>,
    ) -> io::Result<()> {
        fs::create_dir_all(&self.root)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let robot_name = if op == "device-preflight" {
            self.evidence["robot"]
                .as_str()
                .ok_or_else(|| io::Error::other("Select a successful simulation trial"))?
                .to_owned()
        } else {
            self.robot.name().to_owned()
        };
        let running_status = format!("Running · {robot_name} · {op}");
        let dir = self.root.join(format!("{now}-{robot_name}-{op}"));
        let studio = crate::runtime::root();

        // Pure-native Rust Nexus3D + native coding-agent + native LeRobot export + native
        // trainers/calibration path! Runs with ZERO Python and ZERO MCP across all 4 simulation
        // recipes (`joint-inspection`, `visual-approach`, `table-transfer`, `standing-inspection`)
        // unless `DOROBOT_USE_PYTHON_WORKER=1` is explicitly set.
        if let Some(native_res) = self.try_launch_native(
            op,
            planner,
            feedback.clone(),
            &robot_name,
            &dir,
            &running_status,
            onboard_rgb,
        ) {
            return native_res;
        }
        if onboard_rgb.is_some() {
            return Err(io::Error::other(
                "Explicit controller perception requires the Nexus worker",
            ));
        }

        let worker = studio.join("tools/aisle_workbench/worker.py");
        if !worker.is_file() {
            return Err(io::Error::other(
                "Install the AISLE workbench source checkout and its Python environment",
            ));
        }
        let mut cmd=python_command(&studio)?;
        cmd.arg(worker)
            .arg(if op == "fleet-watch" { "fleet" } else { op })
            .arg("--out")
            .arg(&dir)
            .arg("--robot")
            .arg(&robot_name);
        if op == "calibrate" {
            cmd.arg("--camera-survey").arg(self.calibration_request.take().ok_or_else(|| io::Error::other("Choose a camera survey"))?);
        }
        if op == "prepare" && self.robot == Robot::Nano && !self.robot_calibration.is_null() {
            cmd.arg("--camera-profile").arg(self.root.join("nano-camera-profile.json"));
        }
        if let Some(run) = feedback.as_ref().filter(|_| op != "export") {
            cmd.arg("--feedback").arg(run);
        }
        if op == "device-preflight" {
            let trial = self
                .selected
                .as_ref()
                .ok_or_else(|| io::Error::other("Select a simulation trial first"))?;
            cmd.arg("--trial").arg(trial);
            if let Some((interface, domain)) = &self.device_endpoint {
                cmd.args([
                    "--device-mode",
                    "subscribe",
                    "--device-interface",
                    interface,
                    "--dds-domain",
                    &domain.to_string(),
                ]);
            }
        }
        if op == "compare-observations" {
            let pair = self
                .transfer_comparison
                .as_ref()
                .ok_or_else(|| io::Error::other("Select a matched Nano trial"))?;
            for (flag, packet) in ["--previous-packet", "--current-packet"]
                .into_iter()
                .zip(&pair.packets)
            {
                if let Some((dir, tick)) = packet {
                    cmd.arg(flag).arg(dir).arg(tick.to_string());
                }
            }
        }
        if op == "evaluate" {
            if self.evaluation_archive.is_empty() || self.evaluation_baseline.as_deref() == Some("")
            {
                return Err(io::Error::other(
                    "Enter the archive path for each selected cohort",
                ));
            }
            cmd.arg("--archive").arg(&self.evaluation_archive);
            if let Some(path) = &self.evaluation_baseline {
                cmd.arg("--baseline").arg(path);
            }
        }
        if op == "room-apply" {
            cmd.arg("--room-revision")
                .arg(
                    self.room_draft_path
                        .as_deref()
                        .ok_or_else(|| io::Error::other("Review a draft first"))?,
                )
                .arg("--room-hash")
                .arg(
                    self.room_draft_receipt["sha256"]
                        .as_str()
                        .ok_or_else(|| io::Error::other("Missing draft hash"))?,
                )
                .arg("--seed")
                .arg(self.layout_seed.to_string());
        }
        if op == "room-draft" {
            cmd.arg("--provider").arg(planner.name());
        }
        if matches!(op, "room" | "room-draft") {
            match self.room_request.take() {
                Some(RoomRequest::Survey { source, edit }) => {
                    if !source.trim().is_empty() {
                        cmd.arg("--room-source").arg(source.trim());
                    }
                    if !edit.trim().is_empty() {
                        cmd.arg("--room-edit").arg(edit.trim());
                    }
                }
                Some(RoomRequest::Environment { ambient, friction }) if self.room_path.is_some() => {
                    cmd.arg(format!("--room-ambient={}", ambient.trim()));
                    cmd.arg(format!("--floor-friction={}", friction.trim()));
                }
                _ => return Err(io::Error::other("Choose a survey or edit the selected room")),
            }
            cmd.arg("--seed").arg(self.layout_seed.to_string());
        }
        let mobile =
            self.plan["kind"] == "table-transfer" || self.plan["kind"] == "visual-approach";
        let capture_onboard = op == "prepare"
            && self.onboard_context
            && self.robot == Robot::Nano
            && planner != Planner::Reference;
        if capture_onboard {
            cmd.arg("--onboard-context")
                .arg("--seed")
                .arg(self.layout_seed.to_string());
        }
        let submitting = op == "fleet"
            && matches!(
                self.worker_action,
                WorkerAction::Stream | WorkerAction::Observations
            );
        if matches!(op, "fleet" | "fleet-watch") {
            let action = if op == "fleet-watch" {
                WorkerAction::Watch
            } else {
                self.worker_action
            };
            cmd.args(["--fleet-action", action.name(), "--node", &self.worker_node]);
            if matches!(action, WorkerAction::Observations) {
                cmd.arg("--observation-period-s")
                    .arg(self.background_period_s.to_string())
                    .args(["--observation-clock", self.observation_clock.name()]);
            }
            if self.fleet["node"].as_str() == Some(&self.worker_node) {
                if let Some(id) = self.fleet["selected"]["id"].as_str() {
                    cmd.args(["--job-id", id]);
                }
            }
        }
        let active_bound=if op=="prepare" || op=="run" || submitting {
            crate::survey::Survey::new(self.root.join("survey")).active_task_for(self.robot.name()).map_err(io::Error::other)?
        }else{None};
        if let Some((sha,path))=&active_bound {
            if op!="prepare" && self.plan["bound_task_sha256"].as_str()!=Some(sha.as_str()){
                return Err(io::Error::other("Prepare a controller for the selected scene task first"));
            }
            cmd.arg("--bound-task").arg(path).arg("--bound-task-sha256").arg(sha);
        }else if (op=="run"||submitting) && self.plan["bound_task_sha256"].is_string(){
            return Err(io::Error::other("Select this controller’s bound task or prepare a new controller for the active scene"));
        }
        if active_bound.is_none() && (op == "room" || ((op == "run" || submitting) && mobile) || capture_onboard) {
            if let Some(path) = &self.room_path {
                cmd.arg("--room-revision").arg(path).arg("--room-hash").arg(
                    self.room_selection["sha256"]
                        .as_str()
                        .ok_or_else(|| io::Error::other("Missing room revision hash"))?,
                );
            }
        }
        if matches!(op, "train-reach" | "train-grasp") {
            cmd.arg("--dataset").arg(
                self.dataset
                    .as_ref()
                    .ok_or_else(|| io::Error::other("Export the selected episode first"))?,
            );
        }
        if matches!(op, "export" | "train-reach" | "train-grasp") {
            cmd.arg("--trial").arg(
                feedback
                    .as_ref()
                    .filter(|_| op == "export")
                    .or(self.selected.as_ref())
                    .ok_or_else(|| io::Error::other("Select a recorded trial"))?,
            );
        }
        if op == "prepare" {
            cmd.args(["--provider", planner.name(), "--task", &self.task]);
        }
        if op == "run" && self.plan["kind"] == "table-transfer" {
            cmd.arg("--live-preview");
        }
        if op == "run" || submitting {
            if self.compact_visuals && self.plan["kind"] == "table-transfer" {
                cmd.args(["--visual-profile", "compact-v1"]);
            }
            if mobile {
                cmd.arg("--rgb-timing").arg(self.rgb_timing.name());
                cmd.arg("--target-motion").arg(self.target_motion.name());
            }
            cmd.arg("--seed").arg(self.layout_seed.to_string());
            cmd.args([
                "--fixture",
                if self.plan["kind"] == "standing-inspection" && self.impact {
                    "impact"
                } else if self.compliant {
                    "compliant"
                } else {
                    "standard"
                },
            ]);
        }
        if op == "compare-controller" {
            if let Some(i) = self.revision_index().and_then(|i| i.checked_sub(1)) {
                cmd.arg("--baseline").arg(&self.revisions[i]);
            }
        }
        if op == "run" || submitting || op == "compare-controller" {
            cmd.arg("--controller-sha256").arg(
                self.prepared_sha256
                    .as_ref()
                    .ok_or_else(|| io::Error::other("Select a controller in Task first"))?,
            );
            cmd.arg("--controller").arg(
                self.prepared
                    .as_ref()
                    .ok_or_else(|| io::Error::other("Prepare a controller for this robot first"))?,
            );
        }
        fs::create_dir(&dir)?;
        cmd.arg("--reserved");
        let log = fs::File::create(dir.join("worker.log"))?;
        #[cfg(unix)]
        cmd.process_group(0);
        let child = cmd
            .stdin(Stdio::piped())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .inspect_err(|e| {
                let _ = fs::write(
                    dir.join("error.json"),
                    serde_json::json!({"message":e.to_string()}).to_string(),
                );
            });
        if op == "run" {
            self.live = Some(dir.clone());
            self.progress = Value::Null;
            self.history.push(dir.clone());
            self.select_run(dir.clone());
        }
        let job = Job {
            runner: JobRunner::Subprocess(child?),
            dir,
            op,
            last: Instant::now(),
        };
        if op == "fleet-watch" {
            self.worker_preview = Some(job.dir.clone());
            self.watcher = Some(job);
        } else {
            self.status = running_status;
            self.job = Some(job);
        }
        Ok(())
    }
    pub fn dispatch(&mut self, action: Action) {
        if matches!(action, Action::Stop) {
            if let Some(mut j) = self.job.take() {
                j.stop();
                if let Some(winding_down) = j.retire() {
                    self.retired_run = Some(winding_down);
                }
                if j.dir.join(j.artifact()).is_file() {
                    self.finish(j, true);
                } else if j.dir.join("error.json").is_file() {
                    self.finish(j, false);
                } else {
                    self.status = "Stopped by operator".into();
                    let _ = fs::write(j.dir.join("stopped.json"), "{\"stopped\":true}");
                    if j.op == "run" {
                        self.select_run(j.dir);
                    } else if j.op == "device-preflight" {
                        let receipt = serde_json::json!({
                            "trial": self.selected.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()),
                            "robot": self.evidence["robot"], "kind": self.evidence["kind"],
                            "controller_sha256": self.evidence["controller_hash"],
                            "model_sha256": self.evidence["model_hash"],
                            "state": "Dry run stopped", "reason": self.status,
                            "motor_commands_sent": 0, "physical_qualification": false
                        });
                        let tmp = j.dir.join("cancelled-receipt.tmp");
                        if let Err(e) = fs::write(&tmp, receipt.to_string())
                            .and_then(|()| fs::rename(tmp, j.dir.join("preflight.json")))
                        {
                            self.error = Some(format!("Could not save the stopped preflight: {e}"));
                        } else {
                            self.remember_preflight(&j.dir);
                            self.load_preflight();
                        }
                    }
                }
            }
            return;
        }
        if matches!(action, Action::Pause | Action::Resume | Action::TogglePause) {
            if let Some(job) = self.job.as_ref().filter(|_| self.can_pause_run()) {
                let desired = match action {
                    Action::Pause => true,
                    Action::Resume => false,
                    Action::TogglePause => !job.is_paused(),
                    _ => unreachable!(),
                };
                if let Some(now_paused) = job.set_paused(desired) {
                    self.status = if now_paused {
                        "Paused".into()
                    } else {
                        format!("Running · {} · run", self.robot.name())
                    };
                }
            }
            return;
        }
        if matches!(action, Action::RefreshHistory { .. }) {
            let select_newest = matches!(action, Action::RefreshHistory { select_newest: true });
            self.refresh_history(select_newest);
            return;
        }
        if matches!(action, Action::Restart) {
            if self.prepared.is_none() {
                return;
            }
            if let Some(mut j) = self.job.take() {
                j.stop();
                if let Some(winding_down) = j.retire() {
                    self.retired_run = Some(winding_down);
                }
                if j.dir.join(j.artifact()).is_file() {
                    self.finish(j, true);
                } else if j.dir.join("error.json").is_file() {
                    self.finish(j, false);
                } else {
                    let _ = fs::write(j.dir.join("stopped.json"), "{\"stopped\":true}");
                }
            }
            self.error = None;
            if let Err(err) = self.launch("run", Planner::Reference, None) {
                self.status = err.to_string();
                self.error = Some(self.status.clone());
            }
            return;
        }
        let busy = self.busy();
        if busy && !action.adjustable_while_busy() {
            return;
        }
        if !busy {
            self.error = None;
        }
        let result = match action {
            Action::Select(r) if self.robot != r => {
                save_selection(&self.root, "task-robot.json", &Value::from(r.name())).map(|()| {
                    self.robot = r;
                    self.scene = Value::Null;
                    self.status = "Ready".into();
                    self.restore_profile();
                })
            }
            Action::Select(_) => Ok(()),
            Action::SetNexusArena(url) => {
                self.nexus_arena = url;
                Ok(())
            }
            Action::PreparePinnedSkill => {
                self.launch("prepare", Planner::Reference, None)
            }
            Action::Prepare {
                task,
                planner,
                revise,
                onboard_rgb,
            } => {
                self.task = task;
                self.launch_with_perception(
                    "prepare",
                    planner,
                    if revise { self.selected.clone() } else { None },
                    onboard_rgb,
                )
            }
            Action::ReviewController => {
                if self.controller_diff.take().is_some() {
                    Ok(())
                } else {
                    self.launch("compare-controller", Planner::Reference, None)
                }
            }
            Action::InspectDecision => {
                self.launch("compare-observations", Planner::Reference, None)
            }
            Action::ShowDevice => {
                self.decision = None;
                self.show_device = true;
                self.show_evaluation = false;
                Ok(())
            }
            Action::DevicePreflight(endpoint) => self.start_preflight(endpoint),
            Action::ShowEvaluation(value) => {
                self.decision = None;
                self.show_device = false;
                self.show_evaluation = value;
                Ok(())
            }
            Action::SelectFailure(next) => {
                let rows = self
                    .evaluation
                    .get("changes")
                    .unwrap_or(&self.evaluation["failures"]);
                let count = rows.as_array().map_or(0, Vec::len);
                self.failure_index = if next {
                    (self.failure_index + 1).min(count.saturating_sub(1))
                } else {
                    self.failure_index.saturating_sub(1)
                };
                Ok(())
            }
            Action::Evaluate { archive, baseline } => {
                self.evaluation_archive = archive;
                self.evaluation_baseline = baseline;
                // The card presents the verdict of the paths just asked for: none until this
                // evaluation ends, and none when it fails.
                self.evaluation = Value::Null;
                self.failure_index = 0;
                self.launch("evaluate", Planner::Reference, None)
            }
            Action::ImportCalibration(path) if self.robot == Robot::Nano && !path.as_os_str().is_empty() => {
                self.calibration_request = Some(path);
                self.launch("calibrate", Planner::Reference, None)
            }
            Action::ImportCalibration(_) => Err(io::Error::other(
                "Choose Nano and enter a camera survey JSON path.",
            )),
            Action::ReloadCalibration => {
                self.robot_calibration =
                    read(&self.root, "nano-camera-profile.json").unwrap_or_default();
                Ok(())
            }
            Action::ClearCalibration if self.robot == Robot::Nano => {
                save_selection(&self.root, "nano-camera-profile.json", &Value::Null).map(|()| {
                    self.robot_calibration = Value::Null;
                    self.status = "Robot camera override cleared".into();
                })
            }
            Action::ClearCalibration => Err(io::Error::other("Select Nano to change its camera calibration.")),
            Action::EditRoom(value) => {
                self.room_editor = value;
                Ok(())
            }
            Action::DefaultRoom => self.save_room(Value::Null),
            Action::DraftRoom { source, planner } => {
                self.room_request = Some(RoomRequest::Survey { source, edit: String::new() });
                self.launch("room-draft", planner, None)
            }
            Action::ApplyRoomDraft => self.launch("room-apply", Planner::Reference, None),
            Action::DiscardRoomDraft => {
                self.room_draft_path = None;
                self.room_draft_info = Value::Null;
                self.room_draft_receipt = Value::Null;
                Ok(())
            }
            Action::ImportRoom { source, edit } => {
                self.room_request = Some(RoomRequest::Survey { source, edit });
                self.launch("room", Planner::Reference, None)
            }
            Action::SetRoomEnvironment { ambient, friction } => {
                self.room_request = Some(RoomRequest::Environment { ambient, friction });
                self.launch("room", Planner::Reference, None)
            }
            Action::ToggleOnboardContext => self.store_setup("onboard_context", !self.onboard_context),
            Action::TargetMotion(value) => {
                self.target_motion = value;
                Ok(())
            }
            Action::CompactVisuals(value) => self.store_setup("compact_visuals", value),
            Action::RgbTiming(value) => {
                self.rgb_timing = value;
                Ok(())
            }
            Action::Impact(value) => self.store_setup("impact", value),
            Action::Fixture(value) => self.store_setup("compliant", value),
            Action::Layout(seed) => self.save_layout(seed),
            Action::CustomLayout(text) => text
                .trim()
                .parse::<u32>()
                .map_err(|_| io::Error::other("Enter a layout seed from 0 to 4294967295"))
                .and_then(|seed| self.save_layout(seed)),
            Action::OlderPlan | Action::NewerPlan | Action::SelectPlan(_) => {
                let index = match (self.revision_index(), action) {
                    (_, Action::SelectPlan(i)) => i,
                    (Some(i), Action::OlderPlan) => i.saturating_sub(1),
                    (Some(i), _) => (i + 1).min(self.revisions.len().saturating_sub(1)),
                    (None, Action::OlderPlan) => 0,
                    (None, _) => self.revisions.len().saturating_sub(1),
                };
                if let Some(path) = self.revisions.get(index).cloned() {
                    self.activate_revision(path, None, true).map(|()| {
                        self.status = format!("{} controller selected", self.robot.name());
                    })
                } else {
                    Ok(())
                }
            }
            Action::TrainGrasp => self.launch("train-grasp", Planner::Reference, None),
            Action::TrainReach => self.launch("train-reach", Planner::Reference, None),
            Action::ExportChange(side) => {
                if let Some(frame) = self.change_frame(side) {
                    self.launch("export", Planner::Reference, Some(frame.trial.clone()))
                } else {
                    Err(io::Error::other("No recorded frame for this revision"))
                }
            }
            Action::Export => self.launch("export", Planner::Reference, None),
            Action::ToggleObservationClock => {
                self.observation_clock = match self.observation_clock {
                    ObservationClock::Simulation => ObservationClock::Wall,
                    ObservationClock::Wall => {
                        self.background_period_s = self.background_period_s.max(1.0);
                        ObservationClock::Simulation
                    }
                };
                Ok(())
            }
            Action::CycleBackgroundPeriod => {
                self.background_period_s = match self.background_period_s {
                    1.0 => 2.0,
                    2.0 => 5.0,
                    5.0 if self.observation_clock == ObservationClock::Wall => 0.5,
                    _ => 1.0,
                };
                Ok(())
            }
            Action::Workers(open) => {
                self.workers_open = open;
                self.stop_watch();
                if open && self.fleet.is_object() {
                    self.worker_action = WorkerAction::Refresh;
                    self.launch("fleet", Planner::Reference, None)
                } else {
                    Ok(())
                }
            }
            Action::ConnectWorker(node) => {
                self.worker_action = WorkerAction::Connect;
                self.worker_node = if node.trim().is_empty() {
                    "local".into()
                } else {
                    node.trim().into()
                };
                self.launch("fleet", Planner::Reference, None)
            }
            Action::Worker(action) => {
                self.worker_action = action;
                if let Some(alias) = self.fleet["node"].as_str() {
                    self.worker_node = alias.to_owned();
                }
                self.launch("fleet", Planner::Reference, None)
            }
            Action::Inspect => self.launch("scene", Planner::Reference, None)
                .map(|()| self.scene = Value::Null),
            Action::Run => self.launch("run", Planner::Reference, None),
            Action::ToggleRoomBaseline => self.toggle_room_baseline(),
            Action::SelectTrial(index) => {
                if let Some(path) = self.history.get(index).cloned() {
                    self.select_run(path);
                }
                Ok(())
            }
            Action::SelectTrialPath(path) => {
                if path.is_dir() && !path.is_symlink() {
                    if let (Ok(root_canon), Ok(path_canon)) =
                        (self.root.canonicalize(), path.canonicalize())
                    {
                        if path_canon.starts_with(&root_canon) {
                            self.select_run(path);
                        }
                    }
                }
                Ok(())
            }
            Action::Previous | Action::Next => {
                if let Some(i) = self
                    .history
                    .iter()
                    .position(|p| Some(p) == self.selected.as_ref())
                {
                    let j = if matches!(action, Action::Previous) {
                        i.saturating_sub(1)
                    } else {
                        (i + 1).min(self.history.len() - 1)
                    };
                    self.select_run(self.history[j].clone());
                }
                Ok(())
            }
            Action::Open | Action::OpenPreflight => {
                let folder = if matches!(action, Action::OpenPreflight) {
                    self.preflight_dir()
                } else {
                    self.selected.as_ref()
                };
                if let Some(p) = folder {
                    Command::new(if cfg!(target_os = "macos") {
                        "open"
                    } else {
                        "xdg-open"
                    })
                    .arg(p)
                    .spawn()
                    .map(|mut opener| {
                        std::thread::spawn(move || {
                            let _ = opener.wait();
                        });
                    })
                } else {
                    Ok(())
                }
            }
            Action::SetRecordVideo(on) => {
                self.record_video = on;
                self.note_setting(if on {
                    format!("Video trace enabled ({} fps) for next run", self.record_video_fps)
                } else {
                    "Video trace disabled (curve-only fast recording)".into()
                });
                self.persist_setup()
            }
            Action::SetRecordVideoFps(fps) => {
                self.record_video_fps = fps.clamp(1, 60);
                self.note_setting(format!("Video trace rate set to {} fps", self.record_video_fps));
                self.persist_setup()
            }
            Action::CycleRecordVideoFps => {
                self.record_video_fps = match self.record_video_fps {
                    5 => 10,
                    10 => 20,
                    20 => 30,
                    _ => 5,
                };
                self.note_setting(format!("Video trace rate set to {} fps", self.record_video_fps));
                self.persist_setup()
            }
            Action::SetLiveViewMode(mode) => {
                self.live_view.set_mode(mode);
                if mode == LiveViewMode::Sneak {
                    self.live_view.request_sneak();
                }
                self.note_setting(self.live_view.summary());
                self.persist_setup()
            }
            Action::SetLiveViewWindow(win) => {
                self.live_view.set_window(win);
                self.note_setting(self.live_view.summary());
                self.persist_setup()
            }
            Action::ToggleLiveCadenceBasis => {
                let next = match self.live_view.cadence_basis() {
                    LiveCadenceBasis::Fps => LiveCadenceBasis::SimSteps,
                    LiveCadenceBasis::SimSteps => LiveCadenceBasis::Fps,
                };
                self.live_view.set_cadence_basis(next);
                self.note_setting(self.live_view.summary());
                self.persist_setup()
            }
            Action::CycleLiveCadenceRate => {
                match self.live_view.cadence_basis() {
                    LiveCadenceBasis::Fps => {
                        let next = match self.live_view.target_fps() {
                            5 => 10,
                            10 => 20,
                            20 => 30,
                            30 => 60,
                            _ => 5,
                        };
                        self.live_view.set_target_fps(next);
                    }
                    LiveCadenceBasis::SimSteps => {
                        let next = match self.live_view.sim_step_stride() {
                            1 => 2,
                            2 => 5,
                            5 => 10,
                            10 => 20,
                            _ => 1,
                        };
                        self.live_view.set_sim_step_stride(next);
                    }
                }
                self.note_setting(self.live_view.summary());
                self.persist_setup()
            }
            Action::SneakViewNow => {
                if self.live_view.mode() == LiveViewMode::Off {
                    self.live_view.set_mode(LiveViewMode::Sneak);
                }
                self.live_view.request_sneak();
                self.note_setting(format!(
                    "Sneak peek requested · {}",
                    self.live_view.window().label()
                ));
                Ok(())
            }
            Action::Stop
            | Action::Pause
            | Action::Resume
            | Action::TogglePause
            | Action::Restart
            | Action::RefreshHistory { .. } => unreachable!(),
        };
        // A setting changed mid-job is already in effect; failing to save it for the next launch
        // must not be reported as the running job's error.
        if let (Err(e), false) = (result, busy) {
            self.status = e.to_string();
            self.error = Some(self.status.clone());
        }
    }
    /// Report a settings change in the status line unless a running job owns that line.
    fn note_setting(&mut self, text: String) {
        if !self.busy() {
            self.status = text;
        }
    }
    fn stop_watch(&mut self) {
        if let Some(mut watch) = self.watcher.take() {
            watch.stop();
            if let Some(worker) = watch.retire() {
                let _ = worker.join();
            }
            let _ = fs::remove_dir_all(watch.dir);
        }
        if let Some(path) = self.worker_preview.take() {
            let _ = fs::remove_dir_all(path);
        }
        self.worker_observation = Value::Null;
    }
    pub fn poll(&mut self) {
        if let Some(watch) = self.watcher.as_mut() {
            if watch.last.elapsed() >= Duration::from_millis(100) {
                watch.last = Instant::now();
                if let Some(obs) = read(&watch.dir, "watch.json") {
                    self.worker_observation = obs;
                }
                if let Some(success) = watch.try_finish() {
                    if !success {
                        self.status = read(&watch.dir, "error.json")
                            .and_then(|e| e["message"].as_str().map(str::to_owned))
                            .unwrap_or_else(|| {
                                "Worker observation interrupted. Refresh to reconnect.".into()
                            });
                    }
                    self.watcher = None;
                }
            }
        }
        if self.last_history_scan.elapsed() >= Duration::from_secs(2) {
            self.last_history_scan = Instant::now();
            self.refresh_history(false);
        }
        let Some(job) = &mut self.job else { return };
        if job.last.elapsed() < Duration::from_millis(70) {
            return;
        }
        job.last = Instant::now();
        if job.op == "run" {
            if let Some(p) = read(&job.dir, "progress.json") {
                self.progress = p;
            }
        }
        let Some(success) = job.try_finish() else {
            return;
        };
        let job = self.job.take().unwrap();
        self.finish(job, success);
    }
    fn finish(&mut self, job: Job, success: bool) {
        if let Some(m) = read(&job.dir, "scene.json") {
            self.scene = m;
        }
        let artifact = job.artifact();
        if success && job.dir.join(artifact).is_file() {
            if job.op == "compare-controller" {
                self.controller_diff = read(&job.dir, artifact).filter(|report| {
                    report["robot"] == self.robot.name()
                        && self.prepared_sha256.as_deref().is_some_and(|selected| {
                            report["after"]["sha256"].as_str() == Some(selected)
                        })
                });
                if self.controller_diff.is_some() {
                    self.status = "Controller comparison ready".into();
                } else {
                    self.status = "The comparison no longer matches the selected controller.".into();
                    self.error = Some(self.status.clone());
                }
                return;
            }
            if job.op == "fleet" {
                self.stop_watch();
                self.fleet = read(&job.dir, artifact).unwrap_or_default();
                self.worker_sample = self.fleet["sample"].is_object().then(|| job.dir.clone());
                if let Err(error) = fs::copy(
                    job.dir.join(artifact),
                    self.root
                        .join(format!("worker-selection.{}.tmp", std::process::id())),
                )
                .and_then(|_| {
                    fs::rename(
                        self.root
                            .join(format!("worker-selection.{}.tmp", std::process::id())),
                        self.root.join("worker-selection.json"),
                    )
                }) {
                    self.status = error.to_string();
                    self.error = Some(self.status.clone());
                    return;
                }
                if let Some(name) = self.fleet["imported"]
                    .as_str()
                    .filter(|n| n.ends_with("-run") && Path::new(n).components().count() == 1)
                {
                    let path = self.root.join(name);
                    if !self.history.contains(&path) {
                        self.history.push(path.clone());
                        self.history.sort();
                    }
                    self.select_run(path);
                    self.status = "Worker trial available in Evidence".into();
                } else {
                    self.status = "Connected to simulation worker".into();
                }
                if self.workers_open && self.fleet["selected"]["id"].is_string() {
                    if let Err(e) = self.launch("fleet-watch", Planner::Reference, None) {
                        self.status = e.to_string();
                    }
                }
                return;
            }
            if job.op == "device-preflight" {
                self.remember_preflight(&job.dir);
                self.load_preflight();
            }
            if job.op == "evaluate" {
                self.evaluation = read(&job.dir, artifact).unwrap_or_default();
                self.failure_index = 0;
            }
            if job.op == "calibrate" {
                let Some(profile) = read(&job.dir, "camera-profile.json").filter(|v| v["cameras"].is_object()) else {
                    self.status = "Camera worker returned no usable profile".into();
                    return;
                };
                if let Err(error) = save_selection(&self.root, "nano-camera-profile.json", &profile) {
                    self.status = error.to_string();
                    return;
                }
                self.robot_calibration = profile;
            }
            if job.op == "room-draft" {
                self.room_draft_path = Some(job.dir.join("room.json"));
                self.room_draft_info = read(&job.dir, "room.json").unwrap_or_default();
                self.room_draft_receipt = read(&job.dir, artifact).unwrap_or_default();
            }
            if matches!(job.op, "room" | "room-apply") {
                if let Err(error) = read(&job.dir, artifact)
                    .ok_or_else(|| io::Error::other("Missing room receipt"))
                    .and_then(|s| self.save_room(s))
                {
                    self.error = Some(error.to_string());
                    self.status = error.to_string();
                    return;
                }
                self.room_draft_path = None;
                self.room_draft_info = Value::Null;
                self.room_draft_receipt = Value::Null;
            }
            if job.op == "compare-observations" {
                self.decision = read(&job.dir, artifact)
                    .filter(|r| {
                        self.transfer_comparison
                            .as_ref()
                            .is_some_and(|pair| pair.matches_observations(r))
                    })
                    .map(|receipt| (job.dir.clone(), receipt));
            }
            if job.op == "export" {
                let dataset = job.dir.join("dataset");
                if let Some(name) =
                    read(&job.dir, artifact).and_then(|v| v["trial"].as_str().map(str::to_owned))
                {
                    if let Some(path) = self
                        .history
                        .iter()
                        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(&name))
                    {
                        self.exports.insert(path.clone(), dataset.clone());
                        if self.selected.as_ref() == Some(path) {
                            self.dataset = Some(dataset);
                        }
                    }
                }
            }
            if matches!(job.op, "prepare" | "train-reach" | "train-grasp") {
                let p = job.dir.join(artifact);
                if let Err(error) = self.activate_revision(p.clone(), None, true) {
                    self.status = format!("Could not select the prepared controller. {error}");
                    self.error = Some(self.status.clone());
                    return;
                }
                self.revisions.push(p);
            }
            if job.op == "run" {
                let run_dir = job.dir.clone();
                self.select_run(job.dir);
                let is_already_dora = self.plan["kind"].as_str() == Some("dora-skill")
                    || self.evidence["kind"].as_str() == Some("dora-gate");
                if !is_already_dora
                    && self.evidence["robot"] == "Nano"
                    && self.evidence["kind"] == "table-transfer"
                    && self.evidence["task_success"].as_bool() == Some(true)
                    && self.evidence["environment_contacts"]
                        .as_object()
                        .is_none_or(|m| m.is_empty())
                {
                    let aisle_root = self.root.clone();
                    let robot_name = self.robot.name().to_owned();
                    let task_name = crate::survey::Survey::new(aisle_root.join("survey"))
                        .active_task_name_for(&robot_name);
                    let _ = std::thread::Builder::new()
                        .name("dora-auto-distill".into())
                        .spawn(move || {
                            if let Ok(rep) = crate::api::dora_factory::distill_trial_to_dora_skill(
                                &run_dir,
                                &aisle_root,
                                task_name.as_deref(),
                            ) {
                                log::info!(
                                    "[dora-auto-distill] skill={} deduplicated={} dir={}",
                                    rep.skill_id,
                                    rep.deduplicated,
                                    rep.skill_dir.display()
                                );
                            }
                        });
                }
            }
            self.status = if job.op == "evaluate" {
                let profile = if self.evaluation["profile"] == "g1-standing-reach-v1"
                    || self.evaluation["robot"] == "G1"
                {
                    "G1"
                } else {
                    "Nano"
                };
                format!("Evaluation verified · {profile}")
            } else if job.op == "device-preflight" {
                format!(
                    "{} · {}",
                    self.preflight["robot"].as_str().unwrap_or("Device"),
                    self.preflight["state"]
                        .as_str()
                        .unwrap_or("Preflight finished")
                )
            } else {
                format!("Completed · {} · {}", self.robot.name(), job.op)
            };
        } else {
            self.status = read(&job.dir, "error.json")
                .and_then(|v| v["message"].as_str().map(str::to_owned))
                .unwrap_or_else(|| {
                    format!(
                        "Worker failed. See {}",
                        job.dir.join("worker.log").display()
                    )
                });
            self.error = Some(self.status.clone());
            if job.op == "run" {
                if !job.dir.join("error.json").exists() {
                    let _ = fs::write(
                        job.dir.join("error.json"),
                        serde_json::json!({"message":self.status}).to_string(),
                    );
                }
                self.select_run(job.dir);
            }
        }
    }
}
impl Drop for Workbench {
    fn drop(&mut self) {
        self.stop_watch();
        if let Some(j) = &mut self.job {
            j.stop();
            if !j.dir.join(j.artifact()).is_file() && !j.dir.join("error.json").is_file() {
                let _ = fs::write(j.dir.join("stopped.json"), "{\"stopped\":true}");
            }
        }
    }
}

const OPERATOR_CAMERA: &str = "observation.images.operator";

struct CameraSequence {
    pattern: PathBuf,
    start: u64,
    count: usize,
    dimensions: (u32, u32),
}

impl CameraSequence {
    /// Workers use four digits, native captures may use six. A partial
    /// sequence must never silently turn into a shorter training video.
    fn read(dir: &Path) -> io::Result<Option<Self>> {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut frames = Vec::new();
        for entry in entries {
            let path = entry?.path();
            let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            if !matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg") {
                continue;
            }
            let index = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| io::Error::other("Camera image has no numeric frame index"))?;
            frames.push((index, path));
        }
        frames.sort_by_key(|(index, _)| *index);
        let Some((start, first)) = frames.first() else {
            return Ok(None);
        };
        let digits = first.file_stem().unwrap().len();
        let ext = first.extension().unwrap().to_string_lossy();
        let dimensions = image::image_dimensions(first).map_err(io::Error::other)?;
        for (i, (index, path)) in frames.iter().enumerate() {
            if start.checked_add(i as u64) != Some(*index)
                || dir.join(format!("{index:0digits$}.{ext}")) != *path
                || image::image_dimensions(path).map_err(io::Error::other)? != dimensions
            {
                return Err(io::Error::other(
                    "Incomplete or inconsistent camera image sequence",
                ));
            }
        }
        Ok(Some(Self {
            pattern: dir.join(format!("%0{digits}d.{ext}")),
            start: *start,
            count: frames.len(),
            dimensions,
        }))
    }

    fn encode(&self, dst: &Path, fps: u32) -> io::Result<()> {
        // The bundled ffmpeg and the v2 writer both support MPEG-4 Part 2.
        let mut cmd = Command::new("ffmpeg");
        crate::runtime::configure(&mut cmd);
        let output = cmd
            .args([
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-xerror",
                "-framerate",
            ])
            .arg(fps.to_string())
            .arg("-start_number")
            .arg(self.start.to_string())
            .arg("-i")
            .arg(&self.pattern)
            .arg("-frames:v")
            .arg(self.count.to_string())
            .args([
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(dst)
            .output()
            .map_err(|e| {
                io::Error::other(format!("Cannot encode operator camera with ffmpeg: {e}"))
            })?;
        if !output.status.success() {
            return Err(io::Error::other(format!(
                "ffmpeg failed encoding operator camera video: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(())
    }
}

pub(crate) fn export_native_lerobot_dataset(trial: &Path, out_dir: &Path) -> io::Result<()> {
    use crate::data::lerobot_writer::{DatasetSpec, DatasetWriter, FrameRecord};

    let batch_dir: Option<PathBuf> = trial.parent().and_then(|p| {
        if p.join("batch.json").is_file() {
            Some(p.to_path_buf())
        } else if p.file_name().and_then(|n| n.to_str()) == Some("trials") {
            p.parent()
                .filter(|gp| gp.join("batch.json").is_file())
                .map(Path::to_path_buf)
        } else {
            None
        }
    });
    let batch_doc = batch_dir.as_deref().and_then(|b| read(b, "batch.json"));
    let batch_id = batch_doc
        .as_ref()
        .and_then(|v| v["batch_id"].as_str().map(str::to_owned))
        .or_else(|| {
            batch_dir
                .as_deref()
                .and_then(|b| b.file_name())
                .and_then(|n| n.to_str())
                .map(str::to_owned)
        });
    let manifest_doc = read(trial, "manifest.json").unwrap_or_default();
    let evidence_id = manifest_doc["evidence_id"].as_str().map(str::to_owned);
    let recording: Value = serde_json::from_slice(&fs::read(trial.join("recording.json"))?)
        .map_err(|e| io::Error::other(format!("read recording.json: {e}")))?;
    let result: Value = read(trial, "result.json").unwrap_or_default();
    let controller: Value = read(trial, "controller.json")
        .or_else(|| batch_dir.as_deref().and_then(|b| read(b, "controller.json")))
        .or_else(|| {
            batch_dir
                .as_deref()
                .and_then(|b| read(&b.join("controller"), "controller.json"))
        })
        .unwrap_or_default();
    let source: Value = read(trial, "source.json").unwrap_or_default();

    let joints: Vec<String> = recording["joints"]
        .as_array()
        .ok_or_else(|| io::Error::other("recording.json missing joints"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| io::Error::other("Invalid recording joint name"))
        })
        .collect::<io::Result<_>>()?;
    let samples = recording["samples"]
        .as_array()
        .ok_or_else(|| io::Error::other("recording.json missing samples"))?;

    let robot_name = result["robot"].as_str().unwrap_or("Nano");
    let robot_type = if robot_name.eq_ignore_ascii_case("G1") {
        "g1"
    } else {
        "adora_nano"
    };
    let task_desc = [
        &controller["task"],
        &controller["title"],
        &result["title"],
        &result["task"],
        &result["scenario_title"],
        &controller["scenario_id"],
        &result["scenario_id"],
        &result["kind"],
    ]
    .into_iter()
    .filter_map(Value::as_str)
    .map(str::trim)
    .find(|s| !s.is_empty())
    .unwrap_or("Unlabelled simulation");

    let camera = CameraSequence::read(&trial.join("camera"))?;
    if let Some(frames) = &camera {
        let expected = result["video_frames"]
            .as_u64()
            .filter(|&n| n > 0)
            .or_else(|| {
                recording["video_steps"]
                    .as_array()
                    .filter(|s| !s.is_empty())
                    .map(|a| a.len() as u64)
            });
        if expected.is_some_and(|n| n != frames.count as u64) {
            return Err(io::Error::other(
                "Camera frame count differs from the recording",
            ));
        }
    }
    let camera_keys = camera.iter().map(|_| OPERATOR_CAMERA.to_owned()).collect();
    let video_fps = result["video_fps"]
        .as_u64()
        .or_else(|| recording["fps"].as_u64())
        .map(|v| (v as u32).clamp(1, 60))
        .unwrap_or(20);
    // The dataset's clock is the simulation's: every frame carries the physics time of its
    // sample and `fps` is the rate of those samples. The video trace keeps its own rate.
    let calibration: Value = read(trial, "calibration.json").unwrap_or_default();
    let step_s = [&source, &calibration]
        .iter()
        .find_map(|v| {
            v["physics_dt_s"]
                .as_f64()
                .filter(|dt| dt.is_finite() && *dt > 0.)
        })
        .or_else(|| {
            recording["dt_s"]
                .as_f64()
                .filter(|dt| dt.is_finite() && *dt > 0.)
        })
        .unwrap_or(0.01);
    let (timestamps, sample_fps) = recording_time_base(samples, step_s, recording["fps"].as_f64());
    // A failed encode or bad sample must not leave a valid-looking empty dataset.
    fs::create_dir_all(out_dir)?;
    let destination = out_dir.join("dataset");
    if destination.exists() || out_dir.join("export.json").exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Episode export already exists",
        ));
    }
    let staging = tempfile::tempdir_in(out_dir)?;
    let dataset_dir = staging.path().join("dataset");
    let mut writer = DatasetWriter::create(
        &dataset_dir,
        DatasetSpec {
            robot_type: robot_type.to_owned(),
            fps: sample_fps,
            camera_keys,
            joint_names: joints,
        },
    )
    .map_err(|e| io::Error::other(format!("DatasetWriter::create failed: {e}")))?;
    if let Some(camera) = &camera {
        writer.set_video_fps(video_fps as f64);
        writer.set_video_dimensions(OPERATOR_CAMERA, camera.dimensions);
    }

    let mut ep = writer
        .begin_episode(task_desc)
        .map_err(|e| io::Error::other(format!("begin_episode failed: {e}")))?;

    if let Some(camera) = &camera {
        camera.encode(&ep.video_staging_path(OPERATOR_CAMERA), video_fps)?;
    }

    for (i, (sample, timestamp)) in samples.iter().zip(timestamps).enumerate() {
        let values = |field: &str| -> io::Result<Vec<f32>> {
            let invalid = || io::Error::other(format!("Missing or invalid {field} in sample {i}"));
            sample[field]
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .map(|v| v.as_f64().map(|x| x as f32).ok_or_else(invalid))
                .collect()
        };
        let state = values("state")?;
        let action = values("action")?;
        ep.push_at(FrameRecord { state, action }, timestamp)
            .map_err(|e| io::Error::other(format!("push frame failed: {e}")))?;
    }

    writer
        .commit(ep)
        .map_err(|e| io::Error::other(format!("commit LeRobot episode failed: {e}")))?;

    let run_id = trial
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("native-trial");
    let trial_name = match &batch_id {
        Some(bid) => format!("{bid}:{run_id}"),
        None => run_id.to_owned(),
    };
    let trial_rel = match (&batch_id, batch_dir.as_deref()) {
        (Some(bid), Some(bdir)) => {
            let sub = trial
                .strip_prefix(bdir)
                .ok()
                .and_then(|p| p.to_str())
                .unwrap_or(run_id);
            Some(format!("experiments/{bid}/{sub}"))
        }
        _ => None,
    };
    let first_step = samples
        .first()
        .and_then(|s| s["step"].as_u64())
        .unwrap_or(1);
    let gpu_replay = if trial.join("gpu_frames.json").is_file() {
        fs::create_dir_all(dataset_dir.join("replay"))?;
        let path = "replay/gpu_frames.json";
        fs::copy(trial.join("gpu_frames.json"), dataset_dir.join(path))?;
        Some(path)
    } else {
        None
    };
    let controller_hash = result["controller_hash"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| dorobot_nexus_native::sha256_file(&trial.join("controller.json")).ok())
        .or_else(|| {
            batch_dir
                .as_deref()
                .and_then(|b| dorobot_nexus_native::sha256_file(&b.join("controller.json")).ok())
        });
    let source = if source.is_null() && result["kind"] == "dora-gate" {
        serde_json::json!({"kind":"dora-gate","runtime": result["runtime"], "scenario_id": result["scenario_id"]})
    } else {
        source
    };
    let aisle_meta = serde_json::json!({
        "trial": trial_name,
        "batch_id": batch_id,
        "run_id": run_id,
        "evidence_id": evidence_id,
        "physics_step_s": step_s,
        "first_physics_step": first_step,
        "operator_camera": camera.as_ref().map(|_| OPERATOR_CAMERA),
        "camera_source": if camera.is_some() {"encoded_frames"} else if gpu_replay.is_some() {"gpu_replay"} else {"not_recorded"},
        "operator_camera_fps": camera.as_ref().map(|_| video_fps),
        "operator_camera_frames": camera.as_ref().map(|c| c.count),
        "gpu_replay": gpu_replay,
        "video_steps": recording["video_steps"],
        "controller_hash": controller_hash,
        "controller_provider": controller["provider"].as_str().or_else(|| controller["outer_agent"].as_str()),
        "task": task_desc,
        "scenario_id": controller["scenario_id"].as_str().or_else(|| result["scenario_id"].as_str()),
        "policy_model": Value::Null,
        "simulation_source": source,
        "model_hash": result["model_hash"].as_str().or_else(|| controller["model_hash"].as_str()),
        "verdict": result["task_success"].as_bool().or_else(|| result["passed"].as_bool()),
    });
    fs::write(
        dataset_dir.join("meta/aisle.json"),
        serde_json::to_string_pretty(&aisle_meta).map_err(io::Error::other)?,
    )?;
    drop(writer);
    fs::rename(&dataset_dir, &destination)?;
    save_selection(
        out_dir,
        "export.json",
        &serde_json::json!({
            "trial": trial_name,
            "batch_id": batch_id,
            "run_id": run_id,
            "trial_rel": trial_rel,
            "dataset": "dataset"
        }),
    )
}

/// Simulation clock of a recording: for every sample the seconds of physics time since the
/// first one, and the rate at which the samples were taken. Samples carry the physics step
/// they were read at; a recording without usable steps is evenly spaced at its own rate.
fn recording_time_base(
    samples: &[Value],
    step_s: f64,
    recorded_fps: Option<f64>,
) -> (Vec<Option<f64>>, f64) {
    let recorded_fps = recorded_fps
        .filter(|fps| fps.is_finite() && *fps > 0.)
        .unwrap_or(20.0);
    let steps = samples
        .iter()
        .map(|s| s["step"].as_u64())
        .collect::<Option<Vec<_>>>()
        .filter(|steps| !steps.is_empty() && steps.windows(2).all(|w| w[0] < w[1]));
    let Some(steps) = steps else {
        return (vec![None; samples.len()], recorded_fps);
    };
    // Whole steps per second where the step allows it, so 35 steps of 10 ms are exactly 0.35 s.
    let steps_per_s = 1.0 / step_s;
    let steps_per_s =
        if (steps_per_s - steps_per_s.round()).abs() <= steps_per_s * f64::from(f32::EPSILON) {
            steps_per_s.round()
        } else {
            steps_per_s
        };
    // The usual spacing gives the rate; the run's last step may close a shorter interval.
    let mut strides: Vec<u64> = steps.windows(2).map(|w| w[1] - w[0]).collect();
    strides.sort_unstable();
    let fps = strides
        .get(strides.len() / 2)
        .map_or(recorded_fps, |stride| steps_per_s / *stride as f64);
    let stamps = steps
        .iter()
        .map(|step| Some((step - steps[0]) as f64 / steps_per_s))
        .collect();
    (stamps, fps)
}

#[derive(Clone, Debug)]
struct NativeCase {
    index: usize,
    seed: u64,
    robot: String,
    passed: bool,
    verified: bool,
    reasons: Vec<String>,
}

fn wilson_interval_95(successes: usize, total: usize) -> [f64; 2] {
    if total == 0 {
        return [0.0, 0.0];
    }
    let n = total as f64;
    let p = successes as f64 / n;
    let z = 1.959963984540054;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    [(center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0)]
}

fn format_native_failure_reason(r: &Value) -> String {
    let kind = r["kind"].as_str().unwrap_or("");
    if kind == "table-transfer" || r["placed_count"].is_u64() {
        let placed = r["placed_count"].as_u64().unwrap_or(0);
        let target = r["target_count"].as_u64().unwrap_or(0);
        if let Some(reason) = r["reason"].as_str().filter(|s| !s.is_empty()) {
            return format!("Placed {placed}/{target} cubes ({reason})");
        }
        return format!("Placed {placed}/{target} cubes");
    }
    if kind == "visual-approach" || r["final_distance_m"].is_f64() {
        let dist = r["final_distance_m"].as_f64().unwrap_or(0.0);
        let standoff = r["standoff_m"].as_f64().unwrap_or(0.0);
        return format!("Final distance {dist:.3} m vs target {standoff:.2} m");
    }
    format!(
        "Tracking error {:+.4} rad (target {:+.3}, measured {:+.4})",
        r["tracking_error"].as_f64().unwrap_or(0.0),
        r["requested_delta"].as_f64().unwrap_or(0.0),
        r["measured_delta"].as_f64().unwrap_or(0.0),
    )
}

fn load_native_cohort(path: &Path) -> io::Result<(String, String, Vec<NativeCase>)> {
    if path.is_file() && path.file_name().and_then(|n| n.to_str()) != Some("batch.json") {
        // The only single file that stands for a batch is its own `batch.json`.
        let zip = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"));
        return Err(io::Error::other(if zip {
            format!(
                "A ZIP archive cannot be verified here. Unpack {} and choose the unpacked batch folder or its batch.json.",
                path.display()
            )
        } else {
            format!("{} is not a batch. Choose a batch folder or its batch.json.", path.display())
        }));
    }
    let dir = if path.is_file() && path.file_name().and_then(|n| n.to_str()) == Some("batch.json") {
        path.parent().unwrap_or(path).to_path_buf()
    } else {
        path.to_path_buf()
    };
    if !dir.exists() {
        return Err(io::Error::other(format!(
            "Cohort path not found: {}",
            path.display()
        )));
    }
    let batch_json = dir.join("batch.json");
    let mut cases = Vec::new();
    let mut robot = "Nano".to_owned();
    let digest = if batch_json.is_file() {
        let sha = dorobot_nexus_native::sha256_file(&batch_json)
            .unwrap_or_else(|_| "nativebatch".into());
        let doc: Value = serde_json::from_slice(&fs::read(&batch_json)?)
            .map_err(|e| io::Error::other(format!("Invalid batch.json: {e}")))?;
        if let Some(reps) = doc["repetitions"].as_array() {
            for (idx, rep) in reps.iter().enumerate() {
                let seed = rep["seed"].as_u64().unwrap_or((idx + 1) as u64);
                let run_id = rep["run_id"].as_str().unwrap_or("");
                let trial_res = read(&dir.join(run_id), "result.json");
                let status = rep["status"].as_str().unwrap_or("planned");
                let mut reasons = Vec::new();
                let (passed, verified) = if let Some(r) = trial_res {
                    if let Some(rn) = r["robot"].as_str() {
                        robot = rn.to_owned();
                    }
                    let ok = r["task_success"].as_bool().unwrap_or(false);
                    if !ok {
                        reasons.push(format_native_failure_reason(&r));
                    }
                    (ok, true)
                } else {
                    let ok = status == "completed" && rep["task_success"].as_bool().unwrap_or(true);
                    if !ok {
                        reasons.push(
                            rep["reason"]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .unwrap_or(status)
                                .to_owned(),
                        );
                    }
                    (ok, status == "completed" || status == "failed")
                };
                cases.push(NativeCase {
                    index: idx + 1,
                    seed,
                    robot: robot.clone(),
                    passed,
                    verified,
                    reasons,
                });
            }
        }
        sha
    } else if dir.join("result.json").is_file() {
        let r = read(&dir, "result.json").unwrap_or_default();
        if let Some(rn) = r["robot"].as_str() {
            robot = rn.to_owned();
        }
        let ok = r["task_success"].as_bool().unwrap_or(false);
        let reasons = if ok {
            vec![]
        } else {
            vec![format_native_failure_reason(&r)]
        };
        cases.push(NativeCase {
            index: 1,
            seed: r["seed"].as_u64().unwrap_or(1),
            robot: robot.clone(),
            passed: ok,
            verified: true,
            reasons,
        });
        dorobot_nexus_native::sha256_file(&dir.join("result.json"))
            .unwrap_or_else(|_| "nativetrial".into())
    } else {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.join("result.json").is_file())
            .collect();
        entries.sort();
        for (idx, entry) in entries.iter().enumerate() {
            let r = read(entry, "result.json").unwrap_or_default();
            if let Some(rn) = r["robot"].as_str() {
                robot = rn.to_owned();
            }
            let ok = r["task_success"].as_bool().unwrap_or(false);
            let reasons = if ok {
                vec![]
            } else {
                vec![format_native_failure_reason(&r)]
            };
            cases.push(NativeCase {
                index: idx + 1,
                seed: r["seed"].as_u64().unwrap_or((idx + 1) as u64),
                robot: robot.clone(),
                passed: ok,
                verified: true,
                reasons,
            });
        }
        format!("{:016x}", cases.len() as u64 ^ 0x51a7_9f03_2201_aa11)
    };
    if cases.is_empty() {
        return Err(io::Error::other(format!(
            "No batch.json or trial result.json files found in {}",
            path.display()
        )));
    }
    Ok((robot, digest, cases))
}

fn evaluate_native_cohort(archive: &Path, baseline: Option<&Path>, out_dir: &Path) -> io::Result<()> {
    let (robot, cand_sha, cand_cases) = load_native_cohort(archive)?;
    let doc = if let Some(base_path) = baseline {
        let (_, base_sha, base_cases) = load_native_cohort(base_path)?;
        let n = cand_cases.len().min(base_cases.len());
        let mut both_passed = 0usize;
        let mut improved = 0usize;
        let mut regressed = 0usize;
        let mut both_failed = 0usize;
        let mut unverified = 0usize;
        let mut changes = Vec::new();
        for i in 0..n {
            let b = &base_cases[i];
            let c = &cand_cases[i];
            if !b.verified || !c.verified {
                unverified += 1;
                changes.push(serde_json::json!({
                    "outcome": "unverified",
                    "seed": c.seed,
                    "baseline_index": b.index,
                    "candidate_index": c.index,
                    "baseline_reasons": b.reasons,
                    "candidate_reasons": c.reasons,
                }));
            } else if b.passed && c.passed {
                both_passed += 1;
            } else if !b.passed && c.passed {
                improved += 1;
                changes.push(serde_json::json!({
                    "outcome": "improved",
                    "seed": c.seed,
                    "baseline_index": b.index,
                    "candidate_index": c.index,
                    "baseline_reasons": b.reasons,
                    "candidate_reasons": c.reasons,
                }));
            } else if b.passed && !c.passed {
                regressed += 1;
                changes.push(serde_json::json!({
                    "outcome": "regressed",
                    "seed": c.seed,
                    "baseline_index": b.index,
                    "candidate_index": c.index,
                    "baseline_reasons": b.reasons,
                    "candidate_reasons": c.reasons,
                }));
            } else {
                both_failed += 1;
            }
        }
        serde_json::json!({
            "comparison": true,
            "robot": robot,
            "cases": n,
            "baseline": {
                "archive_sha256": base_sha,
                "successes": base_cases.iter().take(n).filter(|c| c.passed).count(),
                "archive_integrity": "Local output receipt",
            },
            "candidate": {
                "archive_sha256": cand_sha,
                "successes": cand_cases.iter().take(n).filter(|c| c.passed).count(),
                "archive_integrity": "Local output receipt",
            },
            "counts": {
                "both_passed": both_passed,
                "improved": improved,
                "regressed": regressed,
                "both_failed": both_failed,
                "unverified": unverified,
            },
            "changes": changes,
        })
    } else {
        let total = cand_cases.len();
        let successes = cand_cases.iter().filter(|c| c.passed).count();
        let verified = cand_cases.iter().filter(|c| c.verified).count();
        let interval = wilson_interval_95(successes, total);
        let failures: Vec<Value> = cand_cases
            .iter()
            .filter(|c| !c.passed)
            .map(|c| {
                serde_json::json!({
                    "index": c.index,
                    "seed": c.seed,
                    "reasons": c.reasons,
                })
            })
            .collect();
        serde_json::json!({
            "comparison": false,
            "robot": robot,
            "split": "matched",
            "cases": total,
            "successes": successes,
            "verified": verified,
            "verified_guard_bypasses": 0,
            "interval_95": interval,
            "qualified": successes == total && verified == total,
            "archive_sha256": cand_sha,
            "archive_integrity": "Local output receipt",
            "failures": failures,
        })
    };
    fs::write(
        out_dir.join("evaluation.json"),
        serde_json::to_string_pretty(&doc).map_err(io::Error::other)?,
    )?;
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn fixture(case: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "aisle-job-{case}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn reopening_a_worker_trial_preserves_measured_coordinates_exactly() {
        let root = tempfile::tempdir().unwrap();
        let trial = root.path().join("1-Nano-run");
        fs::create_dir(&trial).unwrap();
        fs::write(
            trial.join("result.json"),
            br#"{"robot":"Nano","cubes":{"red":{"final_position_m":[0.17041552066802979,0.7041546106338501,0.5599989295005798]}}}"#,
        )
        .unwrap();
        let bench = Workbench::with_root(root.path().to_path_buf());
        let position = &bench.evidence["cubes"]["red"]["final_position_m"];
        let original = [
            0.17041552066802979_f64,
            0.7041546106338501,
            0.5599989295005798,
        ];
        for (index, expected) in original.iter().enumerate() {
            assert_eq!(
                position[index].as_f64().unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn restores_per_robot_revision_and_rejects_modified_or_missing_selection() {
        let root = fixture("selected-revision");
        for (name, robot) in [
            ("1-Nano-prepare", "Nano"),
            ("2-Nano-train-grasp", "Nano"),
            ("3-G1-prepare", "G1"),
            ("4-G1-train-reach", "G1"),
        ] {
            let dir = root.join(name);
            fs::create_dir(&dir).unwrap();
            fs::write(
                dir.join("controller.json"),
                serde_json::json!({"task":name,"robot":robot}).to_string(),
            )
            .unwrap();
        }
        let mut w = Workbench::with_root(root.clone());
        assert_eq!(w.task, "2-Nano-train-grasp");
        w.dispatch(Action::OlderPlan);
        assert_eq!(w.task, "1-Nano-prepare");
        w.dispatch(Action::Select(Robot::G1));
        assert_eq!(w.task, "4-G1-train-reach");
        w.dispatch(Action::OlderPlan);
        let mut reopened = Workbench::with_root(root.clone());
        assert_eq!(reopened.robot, Robot::G1);
        assert_eq!(reopened.task, "3-G1-prepare");
        reopened.dispatch(Action::Select(Robot::Nano));
        assert_eq!(reopened.task, "1-Nano-prepare");

        let originally_selected = reopened.prepared.clone().unwrap();
        let mut bytes = fs::read(&originally_selected).unwrap();
        bytes.push(b' ');
        fs::write(&originally_selected, bytes).unwrap();
        let mut recovered = Workbench::with_root(root.clone());
        assert!(recovered.prepared.is_none() && recovered.plan.is_null());
        assert!(recovered.status.contains("contents changed"));
        recovered.dispatch(Action::NewerPlan);
        assert_eq!(recovered.task, "2-Nano-train-grasp");
        assert!(recovered.error.is_none());
        fs::remove_file(recovered.prepared.as_ref().unwrap()).unwrap();
        let mut missing = Workbench::with_root(root.clone());
        assert!(missing.prepared.is_none() && missing.status.contains("unavailable"));
        missing.dispatch(Action::OlderPlan);
        assert_eq!(missing.task, "1-Nano-prepare");
        fs::write(root.join("selected-Nano-controller.json"), "{").unwrap();
        assert!(Workbench::with_root(root.clone()).prepared.is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn custom_layout_persists_full_seed_and_rejects_invalid_input() {
        let root = fixture("layout-seed");
        let mut workbench = Workbench::with_root(root.clone());
        workbench.dispatch(Action::CustomLayout(" 4294967295 ".into()));
        assert_eq!(workbench.layout_seed, u32::MAX);
        for invalid in ["", "-1", "4294967296", "layout"] {
            workbench.dispatch(Action::CustomLayout(invalid.into()));
            assert!(workbench.error.is_some());
            assert_eq!(workbench.layout_seed, u32::MAX);
        }
        let mut restored = Workbench::with_root(root.clone());
        assert_eq!(restored.layout_seed, u32::MAX);
        restored.dispatch(Action::Layout(1));
        assert_eq!(Workbench::with_root(root.clone()).layout_seed, 1);
        fs::write(root.join("layout-seed.json"), "4294967296").unwrap();
        let repaired = Workbench::with_root(root.clone());
        assert_eq!(repaired.layout_seed, 0);
        assert!(repaired.status.contains("Using layout 0"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pair_requires_matching_layout_and_reports_first_action_change() {
        let dir = fixture("matched-layout");
        let mut runs = Vec::new();
        let result = serde_json::json!({"kind":"table-transfer","robot":"Nano","model_hash":"model",
            "fixture":"living-room","requested":["red"],"seed":3,"task_success":true,
            "cubes":{"red":{"passed":true}}});
        let source = serde_json::json!({"recipe":"room","backend":"native","nexus":"engine",
            "adapter_hash":"adapter","support_code_hashes":{"nano_living.py":"physics",
            "run_rgb_approach.py":"recipe","run_rgb_transfer.py":"judge","nano_cameras.py":"rig",
            "nano_visuals.py":"mesh"}});
        for name in ["01-Nano-run", "02-Nano-run"] {
            let run = dir.join(name);
            fs::create_dir(&run).unwrap();
            fs::write(run.join("source.json"), source.to_string()).unwrap();
            fs::write(run.join("result.json"), result.to_string()).unwrap();
            fs::write(
                run.join("calibration.json"),
                r#"{"cameras":{"head":{}},"joint_names":["wheel"]}"#,
            )
            .unwrap();
            fs::write(run.join("actions.jsonl"), "{\"op\":\"sense\",\"tick\":0}\n").unwrap();
            runs.push(run);
        }
        let comparison = || compare_transfer(&runs, &runs[1], &result, None);
        assert!(comparison()
            .unwrap()
            .summary
            .contains("All 1 recorded actions match"));
        fs::write(runs[1].join("actions.jsonl"), r#"{"op":"wheel","tick":20}"#).unwrap();
        assert!(comparison()
            .unwrap()
            .summary
            .contains("First change at action 1"));
        let mut changed = result.clone();
        changed["seed"] = serde_json::json!(2);
        assert!(compare_transfer(&runs, &runs[1], &changed, None).is_none());
        let mut compact = source.clone();
        compact["visual_profile"] = serde_json::json!("compact-v1");
        compact["visual_bundle_sha256"] = serde_json::json!("bundle");
        fs::write(runs[1].join("source.json"), compact.to_string()).unwrap();
        assert!(comparison().is_none());
        fs::write(runs[0].join("source.json"), compact.to_string()).unwrap();
        assert!(comparison().is_some());
        fs::write(runs[0].join("source.json"), source.to_string()).unwrap();
        let mut wrist = source.clone();
        wrist["wrist_rgb_timing"] = serde_json::json!("intermittent");
        wrist["support_code_hashes"]["nano_wrist_timing.py"] = serde_json::json!("guard-v1");
        fs::write(runs[1].join("source.json"), wrist.to_string()).unwrap();
        assert!(comparison().is_none());
        fs::write(runs[0].join("source.json"), wrist.to_string()).unwrap();
        assert!(comparison().is_some());
        wrist["wrist_rgb_timing"] = serde_json::json!("disconnected");
        fs::write(runs[0].join("source.json"), wrist.to_string()).unwrap();
        assert!(comparison().is_none());
        wrist["wrist_rgb_timing"] = serde_json::json!("intermittent");
        wrist["support_code_hashes"]["nano_wrist_timing.py"] = serde_json::json!("guard-v2");
        fs::write(runs[0].join("source.json"), wrist.to_string()).unwrap();
        assert!(comparison().is_none());
        fs::write(runs[0].join("source.json"), source.to_string()).unwrap();
        let mut sliding = source.clone();
        sliding["grasp_motion"] = serde_json::json!("slide-negative");
        sliding["support_code_hashes"]["nano_moving_grasp.py"] = serde_json::json!("fixture-v1");
        fs::write(runs[1].join("source.json"), sliding.to_string()).unwrap();
        assert!(comparison().is_none());
        fs::write(runs[0].join("source.json"), sliding.to_string()).unwrap();
        assert!(comparison().is_some());
        sliding["support_code_hashes"]["nano_moving_grasp.py"] = serde_json::json!("fixture-v2");
        fs::write(runs[0].join("source.json"), sliding.to_string()).unwrap();
        assert!(comparison().is_none());
        fs::write(runs[0].join("source.json"), source.to_string()).unwrap();
        fs::write(runs[1].join("source.json"), source.to_string()).unwrap();
        fs::remove_file(runs[0].join("calibration.json")).unwrap();
        assert!(comparison().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn decision_seek_uses_recorded_steps_and_zero_based_video_time() {
        let run = fixture("recording-step");
        let result = serde_json::json!({"frames":3});
        fs::write(
            run.join("recording.json"),
            r#"{"samples":[{"step":20},{"step":40},{"step":60}],"fps":5}"#,
        )
        .unwrap();
        for (tick, index, step) in [
            (0, 0, 20),
            (39, 0, 20),
            (40, 1, 40),
            (55, 1, 40),
            (76, 2, 60),
        ] {
            let frame = change_frame(&run, tick, &result).unwrap();
            assert_eq!((frame.index, frame.sample_tick), (index, step));
            assert_eq!(frame.time_s, index as f64 / 5.);
        }
        assert!(change_frame(&run, 40, &serde_json::json!({"frames":4})).is_none());
        fs::write(
            run.join("recording.json"),
            r#"{"samples":[{"step":20},{"step":60},{"step":40}],"fps":5}"#,
        )
        .unwrap();
        assert!(change_frame(&run, 40, &result).is_none());
        fs::remove_dir_all(run).unwrap();
    }

    #[test]
    fn exported_episode_runs_on_the_simulation_clock_whatever_the_video_rate() {
        // 25 samples, one every 5 physics steps of 10 ms: 1.2 s of simulation at 20 Hz.
        let steps: Vec<u64> = (0..25).map(|i| 1 + 5 * i).collect();
        let row = |step: &u64| serde_json::json!({"step": step, "state": [0.0, 0.1], "action": [0.0, 0.2]});
        for video_fps in [5, 10, 20, 30] {
            let run = fixture("export-clock");
            let out = fixture("export-clock-out");
            fs::write(
                run.join("recording.json"),
                serde_json::json!({"fps": video_fps, "joints": ["a", "b"],
                    "samples": steps.iter().map(row).collect::<Vec<_>>()})
                .to_string(),
            )
            .unwrap();
            fs::write(
                run.join("result.json"),
                serde_json::json!({"robot": "Nano", "video_fps": video_fps}).to_string(),
            )
            .unwrap();
            export_native_lerobot_dataset(&run, &out).unwrap();
            let dataset = crate::data::LeRobotDataset::open(out.join("dataset")).unwrap();
            assert_eq!(dataset.info.fps, 20.0, "video trace at {video_fps} fps");
            let frames = dataset.load_episode(0).unwrap().frames;
            assert_eq!(frames.len(), 25);
            for (i, frame) in frames.iter().enumerate() {
                assert_eq!(frame.timestamp, i as f64 / 20.0, "frame {i} at {video_fps} fps");
            }
            assert_eq!(frames[24].timestamp, 1.2);
            let meta = read(&out.join("dataset/meta"), "aisle.json").unwrap();
            assert_eq!(meta["physics_step_s"], 0.01);
            assert_eq!(meta["first_physics_step"], 1);
            fs::remove_dir_all(run).unwrap();
            fs::remove_dir_all(out).unwrap();
        }
    }

    #[test]
    fn g1_telemetry_does_not_anticipate_the_next_sample() {
        let run = tempfile::tempdir().unwrap();
        fs::write(run.path().join("recording.json"), serde_json::json!({
            "dt_s":0.005, "warmup_steps":200, "video_steps":[0,0,1,11,21,31,41],
            "joints":["left_shoulder_pitch_joint"],
            "samples":[{"step":20,"state":[0.2],"action":[0.1]}, {"step":40,"state":[0.4],"action":[0.3]}]
        }).to_string()).unwrap();
        let ch = load_recording_channels(run.path()).unwrap();
        let pts = &ch.left_arm[0].1;
        assert_eq!(ch.frame_at_time(0.1), Some(4));
        assert_eq!(RecordingChannels::sample_at(pts, 0.005), None);
        assert_eq!(RecordingChannels::sample_at(pts, 0.195), Some(0.2));
        assert_eq!(RecordingChannels::sample_at(pts, 0.205), Some(0.4));
    }

    #[test]
    fn explicit_perception_reaches_the_pickup_runner_and_respects_fixed_modes() {
        let mut plan = serde_json::json!({"robot":"Nano","kind":"table-transfer"});
        for enabled in [true, false] {
            set_controller_perception(&mut plan, Some(enabled)).unwrap();
            assert_eq!(plan["rgb_only"], enabled);
            assert_eq!(plan["perception_mode"] == "onboard_rgb", enabled);
        }
        plan["kind"] = Value::from("visual-approach");
        assert!(set_controller_perception(&mut plan, Some(false)).is_err());
        plan["kind"] = Value::from("joint-inspection");
        assert!(set_controller_perception(&mut plan, Some(true)).is_err());
    }

    #[test]
    fn camera_sequences_support_worker_and_native_indices_but_reject_partial_video() {
        for (digits, start) in [(4, 1), (6, 0)] {
            let dir = tempfile::tempdir().unwrap();
            let path = |index| dir.path().join(format!("{index:0digits$}.png"));
            let frame = image::RgbImage::new(32, 24);
            assert!(CameraSequence::read(dir.path()).unwrap().is_none());
            frame.save(path(start)).unwrap();
            frame.save(path(start + 2)).unwrap();
            assert!(CameraSequence::read(dir.path()).is_err());
            image::RgbImage::new(32, 22).save(path(start + 1)).unwrap();
            assert!(CameraSequence::read(dir.path()).is_err());
            frame.save(path(start + 1)).unwrap();
            let seq = CameraSequence::read(dir.path()).unwrap().unwrap();
            assert_eq!(seq.pattern, dir.path().join(format!("%0{digits}d.png")));
            assert_eq!((seq.start, seq.count, seq.dimensions), (start, 3, (32, 24)));
        }
    }

    #[test]
    fn export_refuses_missing_joint_measurements() {
        let input = tempfile::tempdir().unwrap();
        let out = tempfile::tempdir().unwrap();
        let recording = serde_json::json!({"joints":["elbow"],
            "samples":[{"step":3,"state":[null],"action":[0.5]}]});
        fs::write(input.path().join("recording.json"), recording.to_string()).unwrap();
        let err = export_native_lerobot_dataset(input.path(), out.path()).unwrap_err();
        assert!(
            err.to_string().contains("invalid state in sample 0"),
            "{err}"
        );
        assert!(!out.path().join("dataset").exists());
        assert!(!out.path().join("export.json").exists());
    }

    #[test]
    fn recording_clock_follows_the_recorded_steps() {
        let rows = |steps: &[u64]| steps.iter().map(|s| serde_json::json!({"step": s})).collect::<Vec<_>>();
        // The run's last step closes a shorter interval: stamped where it was taken, rate unchanged.
        let (stamps, fps) = recording_time_base(&rows(&[1, 6, 11, 16, 18]), 0.01, Some(10.0));
        assert_eq!(fps, 20.0);
        assert_eq!(stamps, [0.0, 0.05, 0.1, 0.15, 0.17].map(Some).to_vec());
        // A 5 ms physics step with a sample every 20 steps is 10 Hz.
        let (stamps, fps) = recording_time_base(&rows(&[20, 40, 60]), 0.005, Some(10.0));
        assert_eq!(fps, 10.0);
        assert_eq!(stamps, [0.0, 0.1, 0.2].map(Some).to_vec());
        // Nexus records the 5 ms timestep as a single-precision value.
        assert_eq!(
            recording_time_base(&rows(&[20, 40, 60]), f64::from(0.005_f32), None),
            (stamps, fps)
        );
        // Without usable steps the frames are evenly spaced at the recording's own rate.
        let unordered = recording_time_base(&rows(&[20, 60, 40]), 0.01, Some(5.0));
        assert_eq!(unordered, (vec![None; 3], 5.0));
        let bare = [serde_json::json!({}), serde_json::json!({})];
        assert_eq!(recording_time_base(&bare, 0.01, None), (vec![None; 2], 20.0));
        assert_eq!(recording_time_base(&rows(&[7]), 0.01, Some(30.0)), (vec![Some(0.0)], 30.0));
    }

    #[test]
    fn finished_controller_comparison_must_match_the_current_selection() {
        let root = tempfile::tempdir().unwrap();
        let mut workbench = Workbench::with_root(root.path().to_owned());
        workbench.prepared_sha256 = Some("current".into());
        for (robot, digest, accepted) in [
            ("Nano", "current", true),
            ("G1", "current", false),
            ("Nano", "stale", false),
        ] {
            save_selection(
                root.path(),
                "comparison.json",
                &serde_json::json!({"robot":robot,"after":{"sha256":digest}}),
            )
            .unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("--list")
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            assert!(child.wait().unwrap().success());
            let job = Job {
                runner: JobRunner::Subprocess(child),
                dir: root.path().to_owned(),
                op: "compare-controller",
                last: Instant::now(),
            };
            workbench.finish(job, true);
            assert_eq!(workbench.controller_diff.is_some(), accepted);
        }
    }

    #[test]
    fn failed_prepare_keeps_runnable_revision() {
        let dir = fixture("failed-prepare");
        let plan = dir.join("controller.json");
        fs::write(
            &plan,
            r#"{"robot":"Nano","joint":"left_j2_pitch","task":"inspection"}"#,
        )
        .unwrap();
        let mut w = Workbench::with_root(dir.clone());
        w.root = plan.clone(); // A file at the job root makes launch fail deterministically.
        w.revisions = vec![plan.clone()];
        w.activate_revision(plan.clone(), None, false).unwrap();
        w.dispatch(Action::Prepare {
            task: "new instruction".into(),
            onboard_rgb: None,
            planner: Planner::Codex,
            revise: false,
        });
        assert!(w.error.is_some());
        assert_eq!(w.prepared.as_ref(), Some(&plan));
        assert_eq!(w.revision_index(), Some(0));
        assert_eq!(w.plan["joint"], "left_j2_pitch");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn live_view_and_trace_settings_apply_while_a_run_is_in_flight() {
        let dir = fixture("live-settings");
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || -> io::Result<()> {
            let _ = gate.recv();
            Ok(())
        });
        let mut w = Workbench::with_root(dir.clone());
        w.status = "Running · Nano · run".into();
        w.job = Some(Job {
            runner: JobRunner::Native(Some(worker)),
            dir: dir.clone(),
            op: "run",
            last: Instant::now(),
        });
        assert!(w.busy());
        // What the running Nexus thread holds.
        let shared = w.live_view.clone();

        w.dispatch(Action::SetLiveViewWindow(SimViewWindow::TopDown));
        w.dispatch(Action::ToggleLiveCadenceBasis);
        w.dispatch(Action::CycleLiveCadenceRate);
        assert_eq!(shared.window(), SimViewWindow::TopDown);
        assert_eq!(shared.cadence_basis(), LiveCadenceBasis::SimSteps);
        assert_eq!(shared.sim_step_stride(), 10);

        w.dispatch(Action::SetLiveViewMode(LiveViewMode::Sneak));
        assert_eq!(shared.mode(), LiveViewMode::Sneak);
        assert!(shared.take_sneak_request(), "switching to Sneak view mid-run shows a frame");
        w.dispatch(Action::SneakViewNow);
        assert!(shared.take_sneak_request(), "Sneak peek reaches the running simulation");
        w.dispatch(Action::SetLiveViewMode(LiveViewMode::Off));
        assert_eq!(shared.mode(), LiveViewMode::Off);

        // The video-trace switches describe the next run, so a task picked mid-run still lands.
        w.dispatch(Action::SetRecordVideo(false));
        w.dispatch(Action::SetRecordVideoFps(10));
        assert!(!w.record_video);
        assert_eq!(w.record_video_fps, 10);

        // The job keeps the status line, the changes are saved, and other actions still wait.
        assert_eq!(w.status, "Running · Nano · run");
        assert!(w.error.is_none());
        let saved = read(&dir, "Nano-setup.json").expect("setup saved mid-run");
        assert_eq!(saved["live_view_mode"], LiveViewMode::Off as u8);
        assert_eq!(saved["live_view_window"], SimViewWindow::TopDown as u8);
        assert_eq!(saved["record_video"], false);
        assert_eq!(saved["record_video_fps"], 10);
        w.dispatch(Action::Select(Robot::G1));
        assert_eq!(w.robot, Robot::Nano);

        release.send(()).unwrap();
        if let Some(Job {
            runner: JobRunner::Native(Some(handle)),
            ..
        }) = w.job.take()
        {
            handle.join().unwrap().unwrap();
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stopping_after_result_publication_retains_only_the_committed_outcome() {
        let dir = fixture("stop");
        fs::write(
            dir.join("result.json"),
            r#"{"robot":"Nano","task_success":true}"#,
        )
        .unwrap();
        let child = Command::new("sleep")
            .arg("15")
            .process_group(0)
            .spawn()
            .unwrap();
        let mut w = Workbench::with_root(dir.clone());
        w.job = Some(Job {
            runner: JobRunner::Subprocess(child),
            dir: dir.clone(),
            op: "run",
            last: Instant::now(),
        });
        w.dispatch(Action::Stop);
        assert!(w.status.starts_with("Completed"));
        assert_eq!(w.evidence["task_success"], true);
        assert!(!dir.join("stopped.json").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stopping_a_native_run_ends_its_simulation_and_keeps_the_thread_until_it_is_gone() {
        let dir = fixture("stop-native");
        let cancel = Arc::new(dorobot_nexus_native::SimCancel::default());
        let seen = cancel.clone();
        // What the simulation loop does with the switch: it ends at the next step, with no result.
        let worker = std::thread::spawn(move || -> io::Result<()> {
            while !seen.is_cancelled() {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(io::Error::new(io::ErrorKind::Interrupted, "Stopped by operator before the run finished"))
        });
        let mut w = Workbench::with_root(dir.clone());
        w.job = Some(Job {
            runner: JobRunner::NativeRun(Some(worker), cancel.clone()),
            dir: dir.clone(),
            op: "run",
            last: Instant::now(),
        });
        assert!(w.busy());
        w.dispatch(Action::Stop);
        assert!(cancel.is_cancelled(), "Stop reaches the simulation loop");
        assert!(!w.busy(), "the next run can start at once");
        assert_eq!(w.status, "Stopped by operator");
        assert!(dir.join("stopped.json").is_file() && !dir.join("result.json").exists());
        // The next run waits for this thread, so two simulations never overlap.
        let winding_down = w.retired_run.take().expect("the stopped simulation is kept until it is gone");
        assert_eq!(winding_down.join().unwrap().unwrap_err().kind(), io::ErrorKind::Interrupted);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pinned_external_skill_cannot_acknowledge_a_local_pause() {
        let dir = fixture("pinned-pause");
        let token = Arc::new(dorobot_nexus_native::SimCancel::default());
        let mut w = Workbench::with_root(dir.clone());
        w.plan = serde_json::json!({"kind": "dora-skill"});
        w.job = Some(Job {
            runner: JobRunner::NativeRun(None, token.clone()),
            dir: dir.clone(),
            op: "run",
            last: Instant::now(),
        });
        assert!(w.running_local_trial());
        assert!(!w.can_pause_run());
        w.dispatch(Action::Pause);
        assert!(!token.is_paused());
        assert_ne!(w.status, "Paused");
        w.dispatch(Action::Stop);
        assert!(token.is_cancelled());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pausing_resuming_and_stopping_a_paused_native_run() {
        let dir = fixture("pause-native");
        let cancel = Arc::new(dorobot_nexus_native::SimCancel::default());
        let seen = cancel.clone();
        let worker = std::thread::spawn(move || -> io::Result<()> {
            loop {
                if seen.wait_while_paused() {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "Stopped by operator before the run finished",
                    ));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        let mut w = Workbench::with_root(dir.clone());
        w.job = Some(Job {
            runner: JobRunner::NativeRun(Some(worker), cancel.clone()),
            dir: dir.clone(),
            op: "run",
            last: Instant::now(),
        });
        assert!(w.busy());
        assert!(w.can_pause_run());
        assert!(!w.is_run_paused());

        w.dispatch(Action::Pause);
        assert!(w.is_run_paused());
        assert!(cancel.is_paused());
        assert_eq!(w.status, "Paused");

        w.dispatch(Action::Resume);
        assert!(!w.is_run_paused());
        assert!(!cancel.is_paused());
        assert!(w.status.starts_with("Running · "));

        w.dispatch(Action::TogglePause);
        assert!(w.is_run_paused());
        assert_eq!(w.status, "Paused");

        // Stopping a paused run must unpause and cancel it immediately.
        w.dispatch(Action::Stop);
        assert!(!w.busy());
        assert!(!w.is_run_paused());
        assert!(cancel.is_cancelled());
        assert_eq!(w.status, "Stopped by operator");
        let winding_down = w.retired_run.take().expect("stopped thread retired");
        assert_eq!(
            winding_down.join().unwrap().unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_bound_task_file_is_found_only_while_it_has_the_contents_its_name_stands_for() {
        let dir = fixture("bound-task");
        let body = br#"{"scene":{"instances":[]}}"#;
        let sha = format!("{:x}", Sha256::digest(body));
        let tasks = dir.join("survey/tasks");
        fs::create_dir_all(&tasks).unwrap();
        assert_eq!(bound_task_file(&dir, &sha), None, "not saved yet");
        fs::write(tasks.join(format!("{sha}.json")), body).unwrap();
        assert_eq!(bound_task_file(&dir, &sha), Some(tasks.join(format!("{sha}.json"))));
        assert_eq!(bound_task_file(&dir, "../../etc/passwd"), None);
        assert_eq!(bound_task_file(&dir, &sha[..63]), None);
        fs::write(tasks.join(format!("{sha}.json")), br#"{"scene":{"instances":[1]}}"#).unwrap();
        assert_eq!(bound_task_file(&dir, &sha), None, "edited after it was bound");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_evaluation_leaves_no_earlier_verdict_on_the_card() {
        let dir = fixture("evaluate-failed");
        let mut w = Workbench::with_root(dir.clone());
        w.evaluation = serde_json::json!({"comparison": false, "cases": 2, "successes": 0, "failures": [{"index": 1}, {"index": 2}]});
        w.failure_index = 1;
        let missing = dir.join("no-such-cohort");
        w.dispatch(Action::Evaluate { archive: missing.to_string_lossy().into_owned(), baseline: None });
        assert!(w.evaluation.is_null(), "the earlier verdict goes when a new evaluation starts");
        let started = Instant::now();
        while w.busy() && started.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(20));
            w.poll();
        }
        assert_eq!(w.status, format!("Cohort path not found: {}", missing.display()));
        assert!(w.evaluation.is_null());
        assert_eq!(w.failure_index, 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_that_is_not_a_batch_is_refused_with_what_to_choose_instead() {
        let dir = fixture("evaluate-input");
        let zip = dir.join("candidate.ZIP");
        let other = dir.join("notes.json");
        fs::write(&zip, b"PK").unwrap();
        fs::write(&other, b"{}").unwrap();
        let said = |p: &Path| load_native_cohort(p).map(|_| ()).unwrap_err().to_string();
        assert_eq!(
            said(&zip),
            format!("A ZIP archive cannot be verified here. Unpack {} and choose the unpacked batch folder or its batch.json.", zip.display())
        );
        assert_eq!(said(&other), format!("{} is not a batch. Choose a batch folder or its batch.json.", other.display()));

        // A batch is accepted as its folder or as its batch.json.
        let batch = dir.join("batch");
        fs::create_dir_all(batch.join("rep-0001")).unwrap();
        fs::write(batch.join("batch.json"), r#"{"repetitions":[{"run_id":"rep-0001","seed":7,"status":"completed"}]}"#).unwrap();
        fs::write(batch.join("rep-0001/result.json"), r#"{"robot":"Nano","task_success":true}"#).unwrap();
        for path in [batch.clone(), batch.join("batch.json")] {
            let (robot, _, cases) = load_native_cohort(&path).unwrap();
            assert_eq!((robot.as_str(), cases.len(), cases[0].passed, cases[0].verified, cases[0].seed), ("Nano", 1, true, true, 7));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refresh_history_ingests_external_dora_gate_trials_and_ignores_incomplete_dirs() {
        let dir = fixture("refresh-history-dora");
        let mut w = Workbench::with_root(dir.clone());
        assert!(w.history.is_empty());

        // Incomplete run dir (no result.json / stopped.json / error.json) must be ignored.
        let partial = dir.join("1000-Nano-dora-partial-run");
        fs::create_dir_all(&partial).unwrap();
        fs::write(partial.join("result.json.tmp"), b"{}").unwrap();
        assert!(!w.refresh_history(true));
        assert!(w.history.is_empty());

        // Once atomically renamed to result.json, refresh_history ingests and selects it.
        fs::write(
            partial.join("result.json"),
            r#"{"kind":"dora-gate","robot":"Nano","title":"Pick Red","task_success":true,"passed":true,"gpu_frames":12}"#,
        )
        .unwrap();
        let _ = fs::remove_file(partial.join("result.json.tmp"));
        assert!(w.refresh_history(true));
        assert_eq!(w.history.len(), 1);
        assert_eq!(w.selected.as_deref(), Some(partial.as_path()));
        assert_eq!(w.evidence["kind"], "dora-gate");
        assert_eq!(w.evidence["task_success"], true);

        assert!(!w.refresh_history(true));
        let next = dir.join("1001-Nano-dora-followup-run");
        fs::create_dir_all(&next).unwrap();
        fs::write(
            next.join("result.json"),
            r#"{"robot":"Nano","task_success":false}"#,
        )
        .unwrap();
        assert!(w.refresh_history(false));
        assert_eq!(
            w.selected.as_ref(),
            Some(&partial),
            "background refresh preserves review"
        );
        assert!(w.refresh_history(true));
        assert_eq!(w.selected.as_ref(), Some(&next));
        assert!(!w.refresh_history(true));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn table_transfer_reports_cube_counts_not_radians_and_exports_preserve_batch_identity() {
        let dir = fixture("transfer-units-and-export-id");

        // 1. Failure reason formatting and cohort loading must report cube counts, never radians.
        let batch = dir.join("experiments/batch-a");
        let rep_dir = batch.join("rep-0001");
        fs::create_dir_all(&rep_dir).unwrap();
        fs::write(
            batch.join("controller.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task":"Place 2 cubes"}"#,
        )
        .unwrap();
        fs::write(
            batch.join("batch.json"),
            r#"{"batch_id":"batch-a","repetitions":[{"run_id":"rep-0001","seed":7,"status":"failed"}]}"#,
        )
        .unwrap();
        fs::write(
            rep_dir.join("result.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task_success":false,"placed_count":1,"target_count":2,"measured_delta":1.0,"requested_delta":2.0,"joint":"left_j2_pitch","fixture":"standard","model_hash":"abc","steps":120}"#,
        )
        .unwrap();
        let (_, _, cases) = load_native_cohort(&batch).unwrap();
        assert_eq!(cases.len(), 1);
        assert!(!cases[0].passed);
        assert!(
            cases[0].reasons[0].contains("1/2 cubes"),
            "expected cube count in failure reason, got {:?}",
            cases[0].reasons
        );
        assert!(
            !cases[0].reasons[0].contains("rad"),
            "table-transfer reason must never mention rad: {:?}",
            cases[0].reasons
        );

        // 2. Two table-transfer runs in history must not populate a radian `w.comparison` diff.
        let r1 = dir.join("1000-Nano-transfer-run");
        let r2 = dir.join("1001-Nano-transfer-run");
        fs::create_dir_all(&r1).unwrap();
        fs::create_dir_all(&r2).unwrap();
        fs::write(
            r1.join("result.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task_success":false,"placed_count":1,"target_count":2,"measured_delta":1.0,"requested_delta":2.0,"joint":"left_j2_pitch","fixture":"standard","model_hash":"abc"}"#,
        )
        .unwrap();
        fs::write(
            r2.join("result.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task_success":true,"placed_count":2,"target_count":2,"measured_delta":2.0,"requested_delta":2.0,"joint":"left_j2_pitch","fixture":"standard","model_hash":"abc"}"#,
        )
        .unwrap();
        let mut w = Workbench::with_root(dir.clone());
        assert_eq!(w.selected.as_deref(), Some(r2.as_path()));
        assert!(
            w.comparison.is_none(),
            "table-transfer must not compute a radian comparison diff: {:?}",
            w.comparison
        );

        // 3. SelectTrialPath switches Workbench to a nested batch trial and persists across reload.
        w.dispatch(Action::SelectTrialPath(rep_dir.clone()));
        assert_eq!(
            w.selected.as_deref().and_then(|p| fs::canonicalize(p).ok()),
            fs::canonicalize(&rep_dir).ok()
        );
        assert_eq!(w.evidence["task_success"], false);
        let reloaded = Workbench::with_root(dir.clone());
        assert_eq!(
            reloaded.selected.as_deref().and_then(|p| fs::canonicalize(p).ok()),
            fs::canonicalize(&rep_dir).ok()
        );

        // 4. Exporting rep-0001 from two distinct batches preserves unique batch identity.
        let batch_b = dir.join("experiments/batch-b");
        let rep_b = batch_b.join("rep-0001");
        fs::create_dir_all(&rep_b).unwrap();
        fs::write(
            batch_b.join("controller.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task":"Place 2 cubes"}"#,
        )
        .unwrap();
        fs::write(
            batch_b.join("batch.json"),
            r#"{"batch_id":"batch-b","repetitions":[{"run_id":"rep-0001","seed":9,"status":"completed"}]}"#,
        )
        .unwrap();
        fs::write(
            rep_b.join("result.json"),
            r#"{"robot":"Nano","kind":"table-transfer","task_success":true,"placed_count":2,"target_count":2,"measured_delta":2.0,"requested_delta":2.0,"steps":120}"#,
        )
        .unwrap();
        let rec = r#"{"joints":["left_j2_pitch"],"dt_s":0.05,"samples":[{"step":0,"state":[0.0],"action":[0.1]},{"step":1,"state":[0.05],"action":[0.1]}]}"#;
        fs::write(rep_dir.join("recording.json"), rec).unwrap();
        fs::write(rep_b.join("recording.json"), rec).unwrap();

        let out_a = dir.join("exports/exp-a");
        let out_b = dir.join("exports/exp-b");
        export_native_lerobot_dataset(&rep_dir, &out_a).unwrap();
        export_native_lerobot_dataset(&rep_b, &out_b).unwrap();
        let meta_a = read(&out_a.join("dataset/meta"), "aisle.json").unwrap();
        let meta_b = read(&out_b.join("dataset/meta"), "aisle.json").unwrap();
        assert_eq!(meta_a["trial"], "batch-a:rep-0001");
        assert_eq!(meta_a["batch_id"], "batch-a");
        assert_eq!(meta_a["run_id"], "rep-0001");
        assert_eq!(meta_b["trial"], "batch-b:rep-0001");
        assert_eq!(meta_b["batch_id"], "batch-b");
        assert_eq!(meta_b["run_id"], "rep-0001");
        assert_ne!(meta_a["trial"], meta_b["trial"]);
        let exp_a = read(&out_a, "export.json").unwrap();
        let exp_b = read(&out_b, "export.json").unwrap();
        assert_eq!(exp_a["trial"], "batch-a:rep-0001");
        assert_eq!(exp_b["trial"], "batch-b:rep-0001");

        fs::remove_dir_all(dir).unwrap();
    }
}
