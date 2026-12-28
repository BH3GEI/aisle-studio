//! Pure-Rust catalog, scenario builder, trial-to-skill distiller, arena health probe,
//! and process runner for the Dora 1.1.0 Atomic Skill Factory (`tools/dora_skill_factory/`
//! + writable `<user_data>/aisle/dora_skill_factory/`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JudgeCheckSummary {
    pub name: String,
    pub kind: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillRunnerManifest {
    pub engine: String,
    pub script: String,
    pub args: Vec<String>,
    pub default_arena_port: u16,
}

impl SkillRunnerManifest {
    pub fn parse_from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        let script = obj.get("script")?.as_str()?.trim();
        if script.is_empty() {
            return None;
        }
        let engine = obj
            .get("engine")
            .and_then(Value::as_str)
            .unwrap_or("mujoco")
            .to_owned();
        let args = obj
            .get("args")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
        let default_arena_port = obj
            .get("default_arena_port")
            .and_then(Value::as_u64)
            .unwrap_or(8767) as u16;
        Some(Self {
            engine,
            script: script.to_owned(),
            args,
            default_arena_port,
        })
    }
}

#[derive(Clone, Debug)]
pub struct FrozenDoraSkill {
    pub skill_dir: PathBuf,
    pub architecture: String,
    pub runner_manifest: Option<SkillRunnerManifest>,
    pub outer_agent: String,
    pub verification_tier: String,
    pub solved_on_round: u64,
    pub ticks: u64,
    pub sim_time_s: f64,
    pub wall_time_s: f64,
    pub video_frames: usize,
    pub passed: bool,
    pub gate_passed_count: Option<usize>,
    pub gate_trials: Option<usize>,
    pub gate_ratio: Option<f64>,
    pub gate_pass_rate: Option<f64>,
    pub atomic_services: Vec<String>,
    pub crystallized_skills: Vec<String>,
    pub tilt_deg: Option<f64>,
    pub contacts_count: usize,
    pub checks: Vec<JudgeCheckSummary>,
    pub skill_code_path: PathBuf,
    pub dataflow_path: PathBuf,
    pub mp4_path: Option<PathBuf>,
    pub frames: Vec<PathBuf>,
    pub keyframes: Vec<(String, PathBuf)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenarioSource {
    /// Currently active bound task in AISLE Studio's main Scene + Task workflow.
    ActiveStudioTask,
    /// Saved task in AISLE Studio's main Task Library (`survey/saved_tasks/`).
    SavedStudioTask,
    /// User-imported or custom generalization scenario JSON in `<user_data>/aisle/dora_skill_factory/scenarios/`.
    CustomScenario,
    /// Built-in starter demonstration or legacy standalone scenario.
    BuiltinDemo,
}

#[derive(Clone, Debug)]
pub struct ScenarioTrainingRun {
    pub id: String,
    pub label: String,
    pub timestamp_label: String,
    pub run_dir: PathBuf,
    pub architecture: String,
    pub outer_agent: String,
    pub passed: bool,
    pub gate_passed: Option<usize>,
    pub gate_trials: Option<usize>,
    pub sim_time_s: f64,
    pub contacts_count: usize,
    pub peak_tilt_deg: Option<f64>,
    pub summary_line: String,
    pub checks: Vec<JudgeCheckSummary>,
    pub gpu_frames_path: Option<PathBuf>,
    pub code_or_plan_path: Option<PathBuf>,
    pub dataflow_path: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    pub sort_key: u128,
}

#[derive(Clone, Debug)]
pub struct DoraScenarioSummary {
    pub id: String,
    pub title: String,
    pub instruction: String,
    pub scenario_path: PathBuf,
    pub source: ScenarioSource,
    pub scene_name: Option<String>,
    pub physics_engine: String,
    pub runner_manifest: Option<SkillRunnerManifest>,
    pub object_count: usize,
    pub dynamic_objects: Vec<String>,
    pub predicate_names: Vec<String>,
    pub training_run_count: usize,
    pub frozen: Option<FrozenDoraSkill>,
}

impl DoraScenarioSummary {
    pub fn is_mujoco(&self) -> bool {
        self.physics_engine.eq_ignore_ascii_case("mujoco")
            || self
                .runner_manifest
                .as_ref()
                .is_some_and(|m| m.engine.eq_ignore_ascii_case("mujoco"))
            || self.frozen.as_ref().is_some_and(|f| {
                f.architecture.to_ascii_lowercase().contains("mujoco")
                    || f.runner_manifest
                        .as_ref()
                        .is_some_and(|m| m.engine.eq_ignore_ascii_case("mujoco"))
            })
    }

    pub fn mujoco_runner_script(&self) -> Option<&str> {
        self.frozen
            .as_ref()
            .and_then(|f| f.runner_manifest.as_ref())
            .or(self.runner_manifest.as_ref())
            .map(|m| m.script.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenarioTemplate {
    SlalomInspect,
    PushCrate,
    ColorPickToTable,
    HybridSort,
}

impl ScenarioTemplate {
    pub const ALL: [Self; 4] = [
        Self::SlalomInspect,
        Self::PushCrate,
        Self::ColorPickToTable,
        Self::HybridSort,
    ];

    pub fn from_index(idx: usize) -> Self {
        Self::ALL.get(idx).copied().unwrap_or(Self::SlalomInspect)
    }

    pub fn label(self, zh: bool) -> &'static str {
        match (self, zh) {
            (Self::SlalomInspect, false) => "Slalom & Beacon Inspect",
            (Self::SlalomInspect, true) => "绕障导航 + 信标巡检",
            (Self::PushCrate, false) => "Heavy Crate Push",
            (Self::PushCrate, true) => "超宽重箱非抓持推箱",
            (Self::ColorPickToTable, false) => "Color Pick-and-Place to Table",
            (Self::ColorPickToTable, true) => "指定颜色抓放上桌",
            (Self::HybridSort, false) => "Hybrid Pick + Push Sort",
            (Self::HybridSort, true) => "混合抓放 + 推箱分拣",
        }
    }
}

#[derive(Clone, Debug)]
pub struct NewScenarioRequest {
    pub id: String,
    pub title: String,
    pub template: ScenarioTemplate,
    pub target_color: String,
    pub instruction: String,
}

pub fn factory_dir(studio_root: &Path) -> PathBuf {
    studio_root.join("tools/dora_skill_factory")
}

pub fn user_factory_dir_in(aisle_root: &Path) -> PathBuf {
    aisle_root.join("dora_skill_factory")
}

pub fn user_factory_dir() -> PathBuf {
    user_factory_dir_in(&crate::runtime::user_data().join("aisle"))
}

pub fn scenarios_dir(studio_root: &Path) -> PathBuf {
    factory_dir(studio_root).join("scenarios")
}

pub fn skills_dir(studio_root: &Path) -> PathBuf {
    factory_dir(studio_root).join("skills")
}

pub fn videos_dir(studio_root: &Path) -> PathBuf {
    factory_dir(studio_root).join("videos")
}

fn read_json(path: &Path) -> Option<Value> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn collect_pngs_sorted(dir: &Path) -> Vec<PathBuf> {
    let mut frames = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("jpg"))
            {
                frames.push(p);
            }
        }
    }
    frames.sort();
    frames
}

fn collect_keyframes(skill_dir: &Path) -> Vec<(String, PathBuf)> {
    let kf_dir = skill_dir.join("keyframes");
    let specs = [
        ("Start", "start.png"),
        ("Mid", "mid.png"),
        ("Final", "final.png"),
        ("Top-down", "topdown_final.png"),
        ("Robot Head", "head_final.png"),
    ];
    let mut out = Vec::new();
    for (label, file) in specs {
        let p = kf_dir.join(file);
        if p.is_file() {
            out.push((label.to_owned(), p));
        }
    }
    if out.is_empty() {
        let fallback = skill_dir.join("frame.png");
        if fallback.is_file() {
            out.push(("Final".to_owned(), fallback));
        }
    }
    out
}

fn find_mp4_for_skill_in(base_dir: &Path, skill_id: &str, skill_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        base_dir.join("videos").join(format!("{skill_id}_2x.mp4")),
        skill_dir.join(format!("{skill_id}_2x.mp4")),
        skill_dir.join("video_2x.mp4"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

pub(crate) fn load_frozen_skill_in(base_dir: &Path, skill_id: &str) -> Option<FrozenDoraSkill> {
    let dir = base_dir.join("skills").join(skill_id);
    if !dir.is_dir() {
        return None;
    }
    let skill_json = read_json(&dir.join("skill.json"))?;
    let verdict_json = read_json(&dir.join("verdict.json")).unwrap_or(Value::Null);
    let gate_json = read_json(&dir.join("gate_report.json")).unwrap_or(Value::Null);
    let comp_json = read_json(&dir.join("atomic_composition.json")).unwrap_or(Value::Null);

    let outer_agent = skill_json["outer_agent"]
        .as_str()
        .unwrap_or("codex")
        .to_owned();
    let solved_on_round = skill_json["solved_on_round"].as_u64().unwrap_or(1);
    let ticks = skill_json["ticks"]
        .as_u64()
        .or_else(|| verdict_json["tick"].as_u64())
        .unwrap_or(0);
    let sim_time_s = skill_json["sim_time_s"]
        .as_f64()
        .or_else(|| verdict_json["sim_time_s"].as_f64())
        .unwrap_or(ticks as f64 * 0.01);
    let wall_time_s = skill_json["wall_time_s"]
        .as_f64()
        .or_else(|| verdict_json["wall_time_s"].as_f64())
        .unwrap_or(0.0);
    // Historical distilled packages copied the source trial's verdict. They
    // have no execution evidence for the generated program itself.
    let inherited = skill_json["verification_tier"] == "trial-distilled";
    let passed = !inherited
        && skill_json["passed"]
            .as_bool()
            .or_else(|| gate_json["gate_passed"].as_bool())
            .or_else(|| verdict_json["passed"].as_bool())
            .unwrap_or(false);
    let gate_passed_count = gate_json["passed_count"]
        .as_u64()
        .or_else(|| skill_json["gate"]["passed_count"].as_u64())
        .map(|n| n as usize);
    let gate_trials = gate_json["trials_requested"]
        .as_u64()
        .or_else(|| skill_json["gate"]["trials_requested"].as_u64())
        .map(|n| n as usize);
    let gate_ratio = gate_json["gate_ratio"]
        .as_f64()
        .or_else(|| skill_json["gate"]["gate_ratio"].as_f64());
    let gate_pass_rate = gate_json["pass_rate"]
        .as_f64()
        .or_else(|| skill_json["gate"]["pass_rate"].as_f64());
    let atomic_services: Vec<String> = comp_json["services_used"]
        .as_array()
        .or_else(|| skill_json["atomic_services"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let crystallized_skills: Vec<String> = comp_json["crystallized_skills_used"]
        .as_array()
        .or_else(|| skill_json["crystallized_skills_used"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let verification_tier = if inherited {
        "draft-unverified".to_owned()
    } else {
        skill_json["verification_tier"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| {
                if gate_trials.is_some_and(|n| n > 1) && passed {
                    "gate-verified".to_owned()
                } else if passed {
                    "scene-verified".to_owned()
                } else {
                    "draft-unverified".to_owned()
                }
            })
    };

    let checks_src = skill_json["checks"]
        .as_array()
        .or_else(|| verdict_json["checks"].as_array())
        .filter(|_| !inherited);
    let mut checks = Vec::new();
    let mut tilt_deg = verdict_json["eval"]["wheel_guard"]["peak_tilt_deg"]
        .as_f64()
        .or_else(|| verdict_json["eval"]["wheel_guard"]["tilt_deg"].as_f64());
    let mut contacts_count = verdict_json["eval"]["contacts"]
        .as_object()
        .map_or(0, |m| m.len());
    if let Some(arr) = checks_src {
        for item in arr {
            let kind = item["type"].as_str().unwrap_or("").to_owned();
            if kind == "wheel_guard_ok" && tilt_deg.is_none() {
                tilt_deg = item["measured"]["peak_tilt_deg"]
                    .as_f64()
                    .or_else(|| item["measured"]["tilt_deg"].as_f64());
            }
            if kind == "zero_contacts" {
                if let Some(obj) = item["measured"]["forbidden_contacts"].as_object() {
                    contacts_count = obj.len();
                }
            }
            checks.push(JudgeCheckSummary {
                name: item["name"].as_str().unwrap_or("check").to_owned(),
                kind,
                passed: item["passed"].as_bool().unwrap_or(false),
                detail: item["detail"].as_str().unwrap_or("").to_owned(),
            });
        }
    }

    let keyframes = collect_keyframes(&dir);
    let cam_frames = collect_pngs_sorted(&dir.join("camera"));
    let frames = if !cam_frames.is_empty() {
        cam_frames
    } else {
        keyframes.iter().map(|(_, p)| p.clone()).collect()
    };
    let video_frames = skill_json["video_frames"]
        .as_u64()
        .or_else(|| skill_json["gpu_frames"].as_u64())
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            if !frames.is_empty() {
                frames.len()
            } else if dir.join("gpu_frames.json").is_file() {
                read_json(&dir.join("gpu_frames.json"))
                    .and_then(|v| v["frames"].as_array().map(Vec::len))
                    .unwrap_or(0)
            } else {
                0
            }
        });

    let runner_manifest = SkillRunnerManifest::parse_from_json(&skill_json["runner_manifest"]);
    let architecture = skill_json["architecture"]
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if runner_manifest
                .as_ref()
                .is_some_and(|m| m.engine.eq_ignore_ascii_case("mujoco"))
            {
                "mujoco-bimanual".to_owned()
            } else if dir.join("plan.json").is_file() || dir.join("dataflow_l2.yml").is_file() {
                "l2-composable".to_owned()
            } else {
                "l1-rust".to_owned()
            }
        });

    Some(FrozenDoraSkill {
        skill_code_path: dir.join("skill_node.rs"),
        dataflow_path: if dir.join("dataflow_l2.yml").is_file() {
            dir.join("dataflow_l2.yml")
        } else {
            dir.join("dataflow.yml")
        },
        mp4_path: find_mp4_for_skill_in(base_dir, skill_id, &dir),
        skill_dir: dir,
        architecture,
        runner_manifest,
        outer_agent,
        verification_tier,
        solved_on_round,
        ticks,
        sim_time_s,
        wall_time_s,
        video_frames,
        passed,
        gate_passed_count,
        gate_trials,
        gate_ratio,
        gate_pass_rate,
        atomic_services,
        crystallized_skills,
        tilt_deg,
        contacts_count,
        checks,
        frames,
        keyframes,
    })
}

fn collect_scenarios_from_base(
    base_dir: &Path,
    out: &mut BTreeMap<String, DoraScenarioSummary>,
) -> io::Result<()> {
    let dir = base_dir.join("scenarios");
    if !dir.is_dir() {
        return Ok(());
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    for path in paths {
        let Some(v) = read_json(&path) else { continue };
        let id = v["id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
            .unwrap_or_default();
        if id.is_empty() {
            continue;
        }
        let title = v["title"].as_str().unwrap_or(&id).to_owned();
        let instruction = v["instruction"].as_str().unwrap_or("").to_owned();
        let dynamic_objects: Vec<String> = v["dynamic_objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
        let object_count = v["scene"]["objects"]
            .as_array()
            .map(Vec::len)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                if !dynamic_objects.is_empty() {
                    dynamic_objects.len() + 1
                } else {
                    4
                }
            });
        let predicate_names = v["judge_predicates"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| p["name"].as_str().map(str::to_owned))
            .collect();
        let frozen = load_frozen_skill_in(base_dir, &id);
        let scene_name = v["scene_name"].as_str().map(str::to_owned);
        let physics_engine = v["physics_engine"]
            .as_str()
            .unwrap_or("nexus")
            .to_owned();
        let runner_manifest = SkillRunnerManifest::parse_from_json(&v["runner_manifest"]);
        let source = match v["source"].as_str() {
            Some("studio-task-active") => ScenarioSource::ActiveStudioTask,
            Some("studio-task") => ScenarioSource::SavedStudioTask,
            Some("user-imported") | Some("user-generalization-test") | Some("custom") => {
                ScenarioSource::CustomScenario
            }
            _ => ScenarioSource::BuiltinDemo,
        };
        out.insert(
            id.clone(),
            DoraScenarioSummary {
                id,
                title,
                instruction,
                scenario_path: path,
                source,
                scene_name,
                physics_engine,
                runner_manifest,
                object_count,
                dynamic_objects,
                predicate_names,
                training_run_count: 0,
                frozen,
            },
        );
    }
    Ok(())
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Ok(existing) = fs::read(path) {
        if existing == bytes {
            return Ok(());
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(tmp, path)
}

fn studio_task_scenario_id(task_id: &str, fallback_title: &str) -> String {
    let raw = if !task_id.trim().is_empty() {
        task_id.trim()
    } else {
        fallback_title.trim()
    };
    let clean = sanitize_scenario_id(raw);
    if clean.is_empty() {
        "studio_active_task".into()
    } else if clean.starts_with("task_") || clean.starts_with("task-") {
        clean.replace('-', "_")
    } else {
        format!("task_{clean}")
    }
}

fn build_studio_task_scenario_entry(
    user_dir: &Path,
    id: String,
    title: String,
    scene_name: Option<String>,
    instruction: String,
    scene_env_val: Value,
    explicit_predicates: &[Value],
    robot_start: Option<[f64; 3]>,
    timeout_s: Option<u64>,
    source: ScenarioSource,
) -> io::Result<DoraScenarioSummary> {
    let dyn_objs: Vec<String> = scene_env_val["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| o["movable"].as_bool().unwrap_or(false))
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    let predicates = if !explicit_predicates.is_empty() {
        explicit_predicates.to_vec()
    } else {
        infer_scene_task_predicates(&scene_env_val, &instruction, None)
    };
    let predicate_names: Vec<String> = predicates
        .iter()
        .filter_map(|p| p["name"].as_str().map(str::to_owned))
        .collect();
    let object_count = scene_env_val["objects"].as_array().map_or(0, Vec::len);
    let rstart = robot_start.unwrap_or([0.0, 0.0, 0.0]);
    let timeout = timeout_s.unwrap_or(300);
    let source_tag = match source {
        ScenarioSource::ActiveStudioTask => "studio-task-active",
        ScenarioSource::SavedStudioTask => "studio-task",
        ScenarioSource::CustomScenario => "user-imported",
        ScenarioSource::BuiltinDemo => "builtin-demo",
    };
    let doc = json!({
        "id": id,
        "title": title,
        "source": source_tag,
        "scene_name": scene_name,
        "max_rounds": 4,
        "timeout_s": timeout,
        "robot_start": rstart,
        "dynamic_objects": dyn_objs,
        "scene": scene_env_val,
        "instruction": instruction,
        "judge_predicates": predicates,
    });
    let sc_path = user_dir.join("scenarios").join(format!("{id}.json"));
    let bytes = serde_json::to_vec_pretty(&doc).map_err(io::Error::other)?;
    write_if_changed(&sc_path, &bytes)?;
    let frozen = load_frozen_skill_in(user_dir, &id);
    Ok(DoraScenarioSummary {
        id,
        title,
        instruction,
        scenario_path: sc_path,
        source,
        scene_name,
        physics_engine: "nexus".to_owned(),
        runner_manifest: None,
        object_count,
        dynamic_objects: dyn_objs,
        predicate_names,
        training_run_count: 0,
        frozen,
    })
}

/// Unified catalog merging AISLE Studio's main `Scene + Task` workflow (`<aisle_root>/survey/`)
/// directly with Dora Skill Factory — zero separate scenario authoring or manual import required!
///
/// Order:
/// 1. Active main-workflow `Scene + Task` (`ScenarioSource::ActiveStudioTask`)
/// 2. Other saved main-workflow tasks (`ScenarioSource::SavedStudioTask`)
/// 3. Built-in starter demos & distilled ARP skills (`ScenarioSource::BuiltinDemo`)
pub fn list_unified_tasks_and_demos(
    studio_root: &Path,
    aisle_root: &Path,
) -> io::Result<Vec<DoraScenarioSummary>> {
    let user_dir = user_factory_dir_in(aisle_root);
    let survey = crate::survey::Survey::new(aisle_root.join("survey"));
    let fallback_env = read_json(&aisle_root.join("nexus-env.json"));

    let mut studio_entries: Vec<DoraScenarioSummary> = Vec::new();
    let mut studio_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    // 1. Active Studio Task (from main Scene + Task binding)
    let active_saved = survey.active_saved_task_for("Nano");
    if let Ok(Some(bound)) = survey.active_bound_task_for("Nano") {
        let task_id = active_saved
            .as_ref()
            .map(|t| t.id.as_str())
            .unwrap_or("");
        let title = active_saved
            .as_ref()
            .map(|t| t.name.clone())
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| bound.scene.name.clone());
        let id = studio_task_scenario_id(task_id, &title);
        let bound_val = serde_json::to_value(&bound).unwrap_or(Value::Null);
        let env = dorobot_nexus_native::nexus_environment_from_bound_task_value(&bound_val);
        let env_val = if !env.objects.is_empty() {
            serde_json::to_value(&env).unwrap_or(Value::Null)
        } else {
            fallback_env.clone().unwrap_or_else(|| json!({"objects": []}))
        };
        let explicit_preds = if !bound.judge_predicates.is_empty() {
            bound.judge_predicates.clone()
        } else {
            active_saved
                .as_ref()
                .map(|t| t.judge_predicates.clone())
                .unwrap_or_default()
        };
        let robot_start = bound
            .robot_start
            .or_else(|| active_saved.as_ref().and_then(|t| t.robot_start));
        let timeout_s = bound
            .timeout_s
            .or_else(|| active_saved.as_ref().and_then(|t| t.timeout_s));
        if let Ok(entry) = build_studio_task_scenario_entry(
            &user_dir,
            id.clone(),
            title,
            Some(bound.scene.name.clone()),
            bound.instruction.clone(),
            env_val,
            &explicit_preds,
            robot_start,
            timeout_s,
            ScenarioSource::ActiveStudioTask,
        ) {
            studio_ids.insert(id);
            studio_entries.push(entry);
        }
    }

    // 2. All other saved main-workflow Tasks in Survey Task Library
    if let Ok(saved_tasks) = survey.saved_tasks() {
        for task in saved_tasks {
            if !task.robot.eq_ignore_ascii_case("Nano") && !task.robot.eq_ignore_ascii_case("Any") {
                continue;
            }
            let id = studio_task_scenario_id(&task.id, &task.name);
            if studio_ids.contains(&id) {
                continue;
            }
            let (scene_name, env_val) = if let Some(pin) = &task.scene {
                if let Ok(scene) = survey.scene_revision(pin) {
                    let assets_map = survey.pinned_assets(&scene).unwrap_or_default();
                    let mut assets: Vec<_> = assets_map.into_values().collect();
                    assets.sort_by(|a, b| (&a.id, a.revision).cmp(&(&b.id, b.revision)));
                    let doc = json!({ "scene": scene, "assets": assets });
                    let env = dorobot_nexus_native::nexus_environment_from_bound_task_value(&doc);
                    let v = serde_json::to_value(&env).unwrap_or_else(|_| json!({"objects": []}));
                    (Some(scene.name), v)
                } else if let Some(fb) = &fallback_env {
                    (None, fb.clone())
                } else {
                    continue;
                }
            } else if let Some(fb) = &fallback_env {
                (None, fb.clone())
            } else {
                continue;
            };
            if let Ok(entry) = build_studio_task_scenario_entry(
                &user_dir,
                id.clone(),
                task.name.clone(),
                scene_name,
                task.instruction.clone(),
                env_val,
                &task.judge_predicates,
                task.robot_start,
                task.timeout_s,
                ScenarioSource::SavedStudioTask,
            ) {
                studio_ids.insert(id);
                studio_entries.push(entry);
            }
        }
    }

    // 3. User-imported / custom scenarios first, then built-in starter demos (excluding stale studio-task files)
    let mut legacy = list_scenarios_with_user(studio_root, Some(&user_dir))?;
    legacy.retain(|s| {
        !studio_ids.contains(&s.id)
            && !matches!(
                s.source,
                ScenarioSource::ActiveStudioTask | ScenarioSource::SavedStudioTask
            )
    });
    let mut custom_entries: Vec<DoraScenarioSummary> = Vec::new();
    let mut builtin_entries: Vec<DoraScenarioSummary> = Vec::new();
    for s in legacy {
        if s.source == ScenarioSource::CustomScenario {
            custom_entries.push(s);
        } else {
            builtin_entries.push(s);
        }
    }
    studio_entries.extend(custom_entries);
    studio_entries.extend(builtin_entries);

    // Populate lightweight training run counts per scenario in one fast directory pass.
    let run_counts = count_training_runs_by_scenario(studio_root, aisle_root);
    for entry in &mut studio_entries {
        if let Some(&n) = run_counts.get(&entry.id) {
            entry.training_run_count = n;
        }
    }
    Ok(studio_entries)
}

fn dir_mtime_nanos(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn format_unix_mtime_short(nanos: u128) -> String {
    if nanos == 0 {
        return String::new();
    }
    let secs = (nanos / 1_000_000_000) as i64;
    // Lightweight UTC->compact HH:MM / MM-DD formatting without extra crates
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    // Civil date from Unix days (Howard Hinnant algorithm)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{m:02}-{d:02} {hh:02}:{mm:02}")
}

fn parse_checks_from_value(arr: Option<&Vec<Value>>) -> Vec<JudgeCheckSummary> {
    let mut checks = Vec::new();
    if let Some(items) = arr {
        for item in items {
            checks.push(JudgeCheckSummary {
                name: item["name"].as_str().unwrap_or("check").to_owned(),
                kind: item["type"].as_str().unwrap_or("").to_owned(),
                passed: item["passed"].as_bool().unwrap_or(false),
                detail: item["detail"].as_str().unwrap_or("").to_owned(),
            });
        }
    }
    checks
}

fn count_training_runs_by_scenario(
    studio_root: &Path,
    aisle_root: &Path,
) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    // 1. Published evidence runs directly under `aisle_root`
    if let Ok(entries) = fs::read_dir(aisle_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.contains("-dora-") {
                continue;
            }
            let ctrl = read_json(&p.join("controller.json")).unwrap_or(Value::Null);
            let res = read_json(&p.join("result.json")).unwrap_or(Value::Null);
            if let Some(sid) = res["scenario_id"]
                .as_str()
                .or_else(|| ctrl["scenario_id"].as_str())
                .filter(|s| !s.is_empty())
            {
                *counts.entry(sid.to_owned()).or_insert(0) += 1;
            }
        }
    }
    // 2. Round directories under user & builtin `dora_skill_factory/runs/`
    for runs_dir in [
        user_factory_dir_in(aisle_root).join("runs"),
        factory_dir(studio_root).join("runs"),
    ] {
        if let Ok(entries) = fs::read_dir(&runs_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_dir() {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(gate) = read_json(&p.join("gate_report.json")) {
                    if let Some(sid) = gate["scenario_id"].as_str().filter(|s| !s.is_empty()) {
                        *counts.entry(sid.to_owned()).or_insert(0) += 1;
                        continue;
                    }
                }
                for suffix in ["_l2_r", "_explore_r", "_r"] {
                    if let Some((prefix, rest)) = name.rsplit_once(suffix) {
                        if !prefix.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                            *counts.entry(prefix.to_owned()).or_insert(0) += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    counts
}

/// Lists ALL historical training rounds and Gate verification trials for `scenario_id`
/// (newest-first), unifying published evidence trials (`<aisle_root>/*-dora-*-run/`) and
/// round directories (`dora_skill_factory/runs/<scenario_id>_*`).
pub fn list_training_runs_for_scenario(
    studio_root: &Path,
    aisle_root: &Path,
    scenario_id: &str,
) -> Vec<ScenarioTrainingRun> {
    let mut runs: Vec<ScenarioTrainingRun> = Vec::new();
    let mut seen_dirs: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();

    // 1. Published evidence runs under `aisle_root` (each carries full gpu_frames.json + gate_report.json)
    if let Ok(entries) = fs::read_dir(aisle_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let dir_name = entry.file_name().to_string_lossy().into_owned();
            if !dir_name.contains("-dora-") {
                continue;
            }
            let ctrl = read_json(&p.join("controller.json")).unwrap_or(Value::Null);
            let res = read_json(&p.join("result.json")).unwrap_or(Value::Null);
            let sid = res["scenario_id"]
                .as_str()
                .or_else(|| ctrl["scenario_id"].as_str())
                .unwrap_or("");
            if sid != scenario_id {
                continue;
            }
            if !seen_dirs.insert(p.clone()) {
                continue;
            }
            let gate = read_json(&p.join("gate_report.json")).unwrap_or(Value::Null);
            let passed = gate["gate_passed"]
                .as_bool()
                .or_else(|| res["task_success"].as_bool())
                .or_else(|| res["passed"].as_bool())
                .unwrap_or(false);
            let gate_passed = gate["passed_count"]
                .as_u64()
                .or_else(|| res["gate"]["passed_trials"].as_u64())
                .map(|v| v as usize);
            let gate_trials = gate["trials_requested"]
                .as_u64()
                .or_else(|| res["gate"]["trials"].as_u64())
                .map(|v| v as usize);
            let runtime_str = ctrl["runtime"]
                .as_str()
                .or_else(|| res["runtime"].as_str())
                .unwrap_or("");
            let architecture = if runtime_str.contains("l2") || p.join("plan.json").is_file() {
                "L2".to_owned()
            } else {
                "L1".to_owned()
            };
            let outer_agent = ctrl["outer_agent"]
                .as_str()
                .or_else(|| res["outer_agent"].as_str())
                .unwrap_or("codex")
                .to_owned();
            let sim_time_s = res["sim_time_s"].as_f64().unwrap_or(0.0);
            let contacts_count = res["contacts_count"].as_u64().unwrap_or(0) as usize;
            let peak_tilt_deg = res["peak_tilt_deg"].as_f64();
            let checks = parse_checks_from_value(
                res["checks"]
                    .as_array()
                    .or_else(|| gate["trials"][0]["checks"].as_array()),
            );
            let failed_detail = checks
                .iter()
                .find(|c| !c.passed)
                .map(|c| format!("{}: {}", c.name, c.detail))
                .unwrap_or_default();
            let summary_line = if passed {
                format!(
                    "{}/{} checks passed · 0 contacts",
                    checks.iter().filter(|c| c.passed).count(),
                    checks.len().max(1)
                )
            } else if !failed_detail.is_empty() {
                failed_detail
            } else {
                "Gate did not reach pass threshold".to_owned()
            };
            let stamp_ns = dir_name
                .split('-')
                .next()
                .and_then(|s| s.parse::<u128>().ok())
                .unwrap_or_else(|| dir_mtime_nanos(&p));
            let ts_lbl = format_unix_mtime_short(stamp_ns);
            let gpu_frames_path = p.join("gpu_frames.json").is_file().then(|| p.join("gpu_frames.json"));
            let dataflow_path = p.join("dataflow.yml").is_file().then(|| p.join("dataflow.yml"));
            let log_path = p.join("dora.log").is_file().then(|| p.join("dora.log"));
            let code_or_plan_path = [p.join("plan.json"), p.join("skill_node.rs"), p.join("gate_report.json")]
                .into_iter()
                .find(|f| f.is_file());

            runs.push(ScenarioTrainingRun {
                id: dir_name,
                label: format!("Gate · {architecture} · {outer_agent}"),
                timestamp_label: ts_lbl,
                run_dir: p,
                architecture,
                outer_agent,
                passed,
                gate_passed,
                gate_trials,
                sim_time_s,
                contacts_count,
                peak_tilt_deg,
                summary_line,
                checks,
                gpu_frames_path,
                code_or_plan_path,
                dataflow_path,
                log_path,
                sort_key: stamp_ns,
            });
        }
    }

    // 2. Round directories under user & builtin `dora_skill_factory/runs/`
    for runs_dir in [
        user_factory_dir_in(aisle_root).join("runs"),
        factory_dir(studio_root).join("runs"),
    ] {
        let Ok(entries) = fs::read_dir(&runs_dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() || !seen_dirs.insert(p.clone()) {
                continue;
            }
            let dir_name = entry.file_name().to_string_lossy().into_owned();
            let prefix_with_sep = format!("{scenario_id}_");
            if !dir_name.starts_with(&prefix_with_sep) {
                continue;
            }
            let suffix = &dir_name[prefix_with_sep.len()..];
            let (arch, round_lbl) = if let Some(n) = suffix.strip_prefix("l2_r") {
                ("L2".to_owned(), format!("L2 Round {n}"))
            } else if let Some(n) = suffix.strip_prefix("explore_r") {
                ("Explore".to_owned(), format!("Explore #{n}"))
            } else if let Some(n) = suffix.strip_prefix('r') {
                ("L1".to_owned(), format!("RSI Round {n}"))
            } else {
                continue;
            };
            let gate = read_json(&p.join("gate_report.json")).unwrap_or(Value::Null);
            let trial1_dir = p.join("trial_1");
            let t1_res = read_json(&trial1_dir.join("result.json"))
                .or_else(|| read_json(&p.join("explore_verdict.json")))
                .unwrap_or(Value::Null);
            let passed = gate["gate_passed"]
                .as_bool()
                .or_else(|| t1_res["passed"].as_bool())
                .unwrap_or(false);
            let gate_passed = gate["passed_count"].as_u64().map(|v| v as usize);
            let gate_trials = gate["trials_requested"].as_u64().map(|v| v as usize);
            let first_trial = gate["trials"].as_array().and_then(|a| a.first());
            let sim_time_s = first_trial
                .and_then(|t| t["sim_time_s"].as_f64())
                .or_else(|| t1_res["sim_time_s"].as_f64())
                .unwrap_or(0.0);
            let contacts_count = first_trial
                .and_then(|t| t["contacts_count"].as_u64())
                .or_else(|| t1_res["eval"]["contacts"].as_object().map(|m| m.len() as u64))
                .unwrap_or(0) as usize;
            let peak_tilt_deg = first_trial
                .and_then(|t| t["peak_tilt_deg"].as_f64())
                .or_else(|| t1_res["eval"]["wheel_guard"]["peak_tilt_deg"].as_f64());
            let checks = parse_checks_from_value(
                t1_res["checks"]
                    .as_array()
                    .or_else(|| first_trial.and_then(|t| t["checks"].as_array())),
            );
            let failed_detail = first_trial
                .and_then(|t| t["failed_checks"].as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .or_else(|| {
                    checks
                        .iter()
                        .find(|c| !c.passed)
                        .map(|c| format!("{}: {}", c.name, c.detail))
                })
                .unwrap_or_default();
            let summary_line = if passed {
                format!("Passed · {round_lbl}")
            } else if !failed_detail.is_empty() {
                failed_detail
            } else {
                format!("{round_lbl} incomplete")
            };
            let mtime = dir_mtime_nanos(&p);
            let gpu_frames_path = [
                trial1_dir.join("gpu_frames.json"),
                p.join("gpu_frames.json"),
            ]
            .into_iter()
            .find(|f| f.is_file());
            let code_or_plan_path = [
                p.join("plan.json"),
                p.join("skill_node.rs"),
                p.join("trajectory.json"),
            ]
            .into_iter()
            .find(|f| f.is_file());
            let dataflow_path = [
                trial1_dir.join("dataflow_l2.yml"),
                trial1_dir.join("dataflow.yml"),
                p.join("dataflow.yml"),
            ]
            .into_iter()
            .find(|f| f.is_file());
            let log_path = [trial1_dir.join("dora.log"), p.join("dora.log")]
                .into_iter()
                .find(|f| f.is_file());

            runs.push(ScenarioTrainingRun {
                id: dir_name,
                label: round_lbl,
                timestamp_label: format_unix_mtime_short(mtime),
                run_dir: p,
                architecture: arch,
                outer_agent: "agent".to_owned(),
                passed,
                gate_passed,
                gate_trials,
                sim_time_s,
                contacts_count,
                peak_tilt_deg,
                summary_line,
                checks,
                gpu_frames_path,
                code_or_plan_path,
                dataflow_path,
                log_path,
                sort_key: mtime,
            });
        }
    }

    runs.sort_by(|a, b| b.sort_key.cmp(&a.sort_key).then_with(|| b.id.cmp(&a.id)));
    runs
}

/// Reads the code/plan + dataflow + gate report bundle for a specific historical training run.
pub fn read_training_run_artifacts(run: &ScenarioTrainingRun) -> String {
    let mut out = String::new();
    if let Some(p) = &run.code_or_plan_path {
        if let Ok(text) = fs::read_to_string(p) {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("artifact");
            out.push_str(&format!("# === {fname} ({}) ===\n", run.label));
            out.push_str(&text);
            out.push('\n');
        }
    }
    if let Some(df) = &run.dataflow_path {
        if let Ok(text) = fs::read_to_string(df) {
            out.push_str("\n# === dataflow.yml ===\n");
            out.push_str(&text);
            out.push('\n');
        }
    }
    if let Ok(gate) = fs::read_to_string(run.run_dir.join("gate_report.json")) {
        out.push_str("\n# === gate_report.json ===\n");
        out.push_str(&gate);
        out.push('\n');
    }
    if out.is_empty() {
        format!("No code/plan artifacts found in {}", run.run_dir.display())
    } else {
        out
    }
}

/// Reads the execution log for a specific historical training run (tail-bounded for snappy UI).
pub fn read_training_run_log(run: &ScenarioTrainingRun) -> String {
    if let Some(lp) = &run.log_path {
        if let Ok(text) = fs::read_to_string(lp) {
            let lines: Vec<&str> = text.lines().collect();
            let start = lines.len().saturating_sub(260);
            return lines[start..].join("\n");
        }
    }
    format!("No dora.log recorded for {} ({}).", run.label, run.run_dir.display())
}

/// Imports ANY saved `.json` file (Dora Scenario JSON, AISLE Saved Task JSON, or AISLE Scene JSON)
/// into `<aisle_root>/dora_skill_factory/scenarios/<id>.json` and returns the canonical scenario ID.
pub fn import_scenario_or_task_file(aisle_root: &Path, path: &Path) -> io::Result<String> {
    let raw = fs::read_to_string(path)?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("Invalid JSON: {e}")))?;
    let user_dir = user_factory_dir_in(aisle_root);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported_scenario");

    // Case A: Full Dora Scenario JSON (`doc["scene"]["objects"]`)
    if doc["scene"]["objects"].is_array() {
        let mut normalized = doc.clone();
        let raw_id = normalized["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(stem);
        let id = sanitize_scenario_id(raw_id);
        let id = if id.is_empty() {
            "imported_scenario".to_owned()
        } else {
            id
        };
        if let Some(obj) = normalized.as_object_mut() {
            obj.insert("id".into(), json!(id));
            if obj.get("title").and_then(|v| v.as_str()).is_none_or(|s| s.trim().is_empty()) {
                obj.insert("title".into(), json!(stem.replace('_', " ")));
            }
            obj.insert("source".into(), json!("user-imported"));
        }
        let dst = user_dir.join("scenarios").join(format!("{id}.json"));
        let bytes = serde_json::to_vec_pretty(&normalized).map_err(io::Error::other)?;
        write_if_changed(&dst, &bytes)?;
        return Ok(id);
    }

    // Case B: AISLE Saved Task JSON (`instruction` + optional `scene` pin)
    if let Some(instr) = doc["instruction"].as_str().filter(|s| !s.trim().is_empty()) {
        let survey = crate::survey::Survey::new(aisle_root.join("survey"));
        let title = doc["name"]
            .as_str()
            .or_else(|| doc["title"].as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(stem)
            .to_owned();
        let raw_id = doc["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(stem);
        let id = sanitize_scenario_id(raw_id);
        let id = if id.is_empty() { "imported_task".into() } else { id };

        let (scene_name, env_val) = if let Ok(pin) = serde_json::from_value::<crate::survey::scene::Revision>(doc["scene"].clone()) {
            if let Ok(scene) = survey.scene_revision(&pin) {
                let assets_map = survey.pinned_assets(&scene).unwrap_or_default();
                let mut assets: Vec<_> = assets_map.into_values().collect();
                assets.sort_by(|a, b| (&a.id, a.revision).cmp(&(&b.id, b.revision)));
                let bound = json!({ "scene": scene, "assets": assets });
                let env = dorobot_nexus_native::nexus_environment_from_bound_task_value(&bound);
                (Some(scene.name), serde_json::to_value(&env).unwrap_or_else(|_| json!({"objects": []})))
            } else {
                (None, read_json(&aisle_root.join("nexus-env.json")).unwrap_or_else(|| json!({"objects": []})))
            }
        } else {
            (None, read_json(&aisle_root.join("nexus-env.json")).unwrap_or_else(|| json!({"objects": []})))
        };
        let preds = doc["judge_predicates"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let robot_start = doc["robot_start"].as_array().and_then(|a| {
            if a.len() >= 3 {
                Some([
                    a[0].as_f64().unwrap_or(0.0),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                ])
            } else {
                None
            }
        });
        let timeout_s = doc["timeout_s"].as_u64();
        let entry = build_studio_task_scenario_entry(
            &user_dir,
            id,
            title,
            scene_name,
            instr.to_owned(),
            env_val,
            &preds,
            robot_start,
            timeout_s,
            ScenarioSource::CustomScenario,
        )?;
        return Ok(entry.id);
    }

    // Case C: Standalone AISLE / Nexus Scene JSON (`objects` or `environment.objects`)
    let env_val = if doc["objects"].is_array() {
        doc.clone()
    } else if doc["environment"]["objects"].is_array() {
        doc["environment"].clone()
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "JSON file does not contain a recognizable Dora Scenario (`scene.objects`), AISLE Task (`instruction`), or Scene (`objects`).",
        ));
    };
    let id = sanitize_scenario_id(
        doc["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(stem),
    );
    let id = if id.is_empty() { "imported_scene".into() } else { id };
    let title = doc["name"]
        .as_str()
        .or_else(|| doc["title"].as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(stem)
        .to_owned();
    let entry = build_studio_task_scenario_entry(
        &user_dir,
        id,
        title.clone(),
        Some(title),
        "Sort movable objects onto their designated surfaces with zero collisions.".into(),
        env_val,
        &[],
        None,
        Some(300),
        ScenarioSource::CustomScenario,
    )?;
    Ok(entry.id)
}

/// Scans both built-in `tools/dora_skill_factory/` and optional writable `user_dir`
/// (`<user_data>/aisle/dora_skill_factory/`), letting user-distilled skills override by ID.
pub fn list_scenarios_with_user(
    studio_root: &Path,
    user_dir: Option<&Path>,
) -> io::Result<Vec<DoraScenarioSummary>> {
    let mut merged = BTreeMap::new();
    let builtin = factory_dir(studio_root);
    collect_scenarios_from_base(&builtin, &mut merged)?;
    if let Some(ud) = user_dir {
        if ud != builtin {
            collect_scenarios_from_base(ud, &mut merged)?;
            // Also attach any user-frozen skills targeting a built-in scenario ID.
            for (id, sc) in merged.iter_mut() {
                if let Some(user_frozen) = load_frozen_skill_in(ud, id) {
                    sc.frozen = Some(user_frozen);
                }
            }
        }
    }
    Ok(merged.into_values().collect())
}

/// Scans `tools/dora_skill_factory/scenarios/*.json` and pairs each with its frozen Dora skill.
pub fn list_scenarios(studio_root: &Path) -> io::Result<Vec<DoraScenarioSummary>> {
    list_scenarios_with_user(studio_root, None)
}

pub fn read_skill_source_bundle(skill: &FrozenDoraSkill) -> String {
    let mut out = String::new();
    if let Ok(plan) = fs::read_to_string(skill.skill_dir.join("plan.json")) {
        out.push_str("# === plan.json (L2 Zero-Compile Declarative Plan · dorobot.l2.plan/1) ===\n");
        out.push_str(&plan);
        out.push('\n');
    }
    if let Ok(df_l2) = fs::read_to_string(skill.skill_dir.join("dataflow_l2.yml")) {
        out.push_str("\n# === dataflow_l2.yml (L2 Composable Multi-Node Dora 1.1.0 Graph) ===\n");
        out.push_str(&df_l2);
        out.push('\n');
    }
    if let Ok(comp) = fs::read_to_string(skill.skill_dir.join("atomic_composition.json")) {
        out.push_str("\n# === atomic_composition.json (Dora 1.1.0 Atomic Service Graph) ===\n");
        out.push_str(&comp);
        out.push('\n');
    }
    if let Ok(gate) = fs::read_to_string(skill.skill_dir.join("gate_report.json")) {
        out.push_str("\n# === gate_report.json (Multi-Trial Same-Sim Gate Verdict) ===\n");
        out.push_str(&gate);
        out.push('\n');
    }
    out.push_str("\n# === dataflow.yml (Dora 1.1.0 Arrow IPC Atomic Service Graph) ===\n");
    match fs::read_to_string(&skill.dataflow_path) {
        Ok(s) => out.push_str(&s),
        Err(_) => out.push_str("(dataflow.yml not found)\n"),
    }
    out.push_str("\n// === skill_node.rs (Pure-Rust · Relax JIT / rustc · anti-cheat verified · 0 Python) ===\n");
    match fs::read_to_string(&skill.skill_code_path) {
        Ok(s) => out.push_str(&s),
        Err(_) => out.push_str("(skill_node.rs not found — L2 zero-compile declarative package)\n"),
    }
    out
}

/// Summary of the L2 Composable Dora 1.1.0 Node Catalog (`tools/dora_skill_factory/l2_nodes/catalog.json`).
#[derive(Clone, Debug)]
pub struct L2NodeCatalogSummary {
    pub node_count: usize,
    pub node_ids: Vec<String>,
    pub reused_repos: Vec<String>,
}

pub fn load_l2_node_catalog(studio_root: &Path) -> Option<L2NodeCatalogSummary> {
    let path = factory_dir(studio_root).join("l2_nodes/catalog.json");
    let v = read_json(&path)?;
    let node_ids: Vec<String> = v["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|n| n["id"].as_str().map(str::to_owned))
        .collect();
    let reused_repos: Vec<String> = v["reused_repos"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| r["repo"].as_str().map(str::to_owned))
        .collect();
    Some(L2NodeCatalogSummary {
        node_count: node_ids.len(),
        node_ids,
        reused_repos,
    })
}

pub fn read_l2_catalog_preview(studio_root: &Path) -> String {
    let path = factory_dir(studio_root).join("l2_nodes/catalog.json");
    match fs::read_to_string(&path) {
        Ok(s) => format!(
            "# === L2 Composable Dora 1.1.0 Node Catalog (dora-node.yml manifests) ===\n# Reuses: dorobot-org/dora-pose-tree · dorobot-org/dorobot (VLM + arm_node + robot_gate) · dorobot-org/dorobot-studio (Feetech STS3215)\n{s}\n"
        ),
        Err(_) => String::new(),
    }
}

/// Runs the zero-motor-command Adora Nano L2 hardware preflight self-test via `dora_skill_factory --preflight-real-nano`.
pub fn run_real_nano_l2_preflight(studio_root: &Path) -> Result<Value, String> {
    let factory_bin = find_factory_bin(studio_root);
    let mut cmd = Command::new(&factory_bin);
    configure_runner_env(&mut cmd);
    let out = cmd
        .current_dir(studio_root)
        .arg("--preflight-real-nano")
        .output()
        .map_err(|e| format!("Failed to run dora_skill_factory --preflight-real-nano: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str::<Value>(stdout.trim()).map_err(|e| {
        format!(
            "Invalid preflight JSON ({e}): stdout={stdout} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn color_hex(name: &str) -> (&'static str, &'static str) {
    match name.trim().to_ascii_lowercase().as_str() {
        "green" => ("Green", "#1CC844"),
        "blue" => ("Blue", "#1C56EE"),
        "yellow" => ("Yellow", "#F5D818"),
        "cyan" => ("Cyan", "#10D8E8"),
        "purple" => ("Purple", "#B838E8"),
        "orange" => ("Orange", "#F07818"),
        _ => ("Red", "#EE221C"),
    }
}

pub fn sanitize_scenario_id(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() && !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_owned()
}

/// Generates and writes a new self-contained scenario JSON with inline scene & judge predicates.
pub fn create_custom_scenario(studio_root: &Path, req: &NewScenarioRequest) -> io::Result<PathBuf> {
    create_custom_scenario_in(&factory_dir(studio_root), req)
}

pub fn create_custom_scenario_in(base_dir: &Path, req: &NewScenarioRequest) -> io::Result<PathBuf> {
    let id = sanitize_scenario_id(&req.id);
    if id.is_empty() {
        return Err(io::Error::other(
            "Scenario ID must contain letters or digits (e.g. 07_custom_task)",
        ));
    }
    let (color_cap, hex) = color_hex(&req.target_color);
    let color_low = color_cap.to_ascii_lowercase();
    let title = if req.title.trim().is_empty() {
        format!("{color_cap} · {}", req.template.label(false))
    } else {
        req.title.trim().to_owned()
    };

    let (timeout_s, dyn_objs, objects, default_instruction, predicates) = match req.template {
        ScenarioTemplate::SlalomInspect => {
            let beacon_name = format!("{color_cap} Beacon");
            (
                200,
                json!([]),
                json!([
                    {
                        "id": "barrier_wall",
                        "name": "Barrier Wall",
                        "position_m": [0.78, 0.18, 0.0],
                        "dimensions_m": [0.14, 0.86, 0.52],
                        "yaw_deg": 0.0,
                        "movable": false,
                        "friction": 0.9,
                        "color": "#526075"
                    },
                    {
                        "id": "target_beacon",
                        "name": beacon_name,
                        "position_m": [1.62, 0.22, 0.0],
                        "dimensions_m": [0.12, 0.12, 0.18],
                        "yaw_deg": 0.0,
                        "movable": false,
                        "friction": 0.9,
                        "color": hex
                    }
                ]),
                format!(
                    "Slalom around Barrier Wall (center=[0.78, 0.18], half=[0.07, 0.43]) via skill.nav_plan + skill.follow_waypoints, then locate the {color_cap} Beacon via onboard RGB (skill.perceive(&[\"{color_low}\"], 0.04, &[(\"{color_low}\", 0.18)], false, false)) and stop 0.30-0.52 m in front facing it with zero wall contacts."
                ),
                json!([
                    {
                        "name": "inspect_target_beacon",
                        "type": "robot_near_object",
                        "object": format!("{color_cap} Beacon"),
                        "min_dist_m": 0.25,
                        "max_dist_m": 0.58,
                        "max_bearing_deg": 25.0
                    },
                    { "name": "zero_wall_contacts", "type": "zero_contacts", "allow": [] },
                    { "name": "upright_supported", "type": "wheel_guard_ok" }
                ]),
            )
        }
        ScenarioTemplate::PushCrate => {
            let crate_name = format!("{color_cap} Crate");
            (
                200,
                json!([crate_name]),
                json!([
                    {
                        "id": "guide_wall",
                        "name": "North Guide Wall",
                        "position_m": [0.95, 0.58, 0.0],
                        "dimensions_m": [0.95, 0.10, 0.45],
                        "yaw_deg": 0.0,
                        "movable": false,
                        "friction": 0.9,
                        "color": "#526075"
                    },
                    {
                        "id": "target_crate",
                        "name": format!("{color_cap} Crate"),
                        "position_m": [0.64, 0.02, 0.0],
                        "dimensions_m": [0.12, 0.12, 0.10],
                        "yaw_deg": 0.0,
                        "movable": true,
                        "friction": 0.75,
                        "color": hex
                    }
                ]),
                format!(
                    "Detect the wide non-graspable {color_cap} Crate (12 cm) using onboard RGB (skill.perceive(&[\"{color_low}\"], 0.04, &[(\"{color_low}\", 0.10)], false, false)) and push it forward >= 0.32 m into the East Zone X in [0.98, 1.70], Y in [-0.38, 0.38] via skill.push_sweep with zero wall contacts."
                ),
                json!([
                    {
                        "name": "crate_moved_forward",
                        "type": "object_moved_by",
                        "object": format!("{color_cap} Crate"),
                        "min_distance_m": 0.32,
                        "min_dx_m": 0.28
                    },
                    {
                        "name": "crate_in_target_zone",
                        "type": "object_in_zone",
                        "object": format!("{color_cap} Crate"),
                        "x_range": [0.98, 1.70],
                        "y_range": [-0.38, 0.38]
                    },
                    { "name": "zero_wall_contacts", "type": "zero_contacts", "allow": [] },
                    { "name": "upright_supported", "type": "wheel_guard_ok" }
                ]),
            )
        }
        ScenarioTemplate::ColorPickToTable => {
            let cube_name = format!("{color_cap} Cube");
            (
                360,
                json!([cube_name]),
                json!([
                    {
                        "id": "wood_table",
                        "name": "Wood Table",
                        "position_m": [0.22, 0.98, 0.0],
                        "dimensions_m": [0.76, 0.50, 0.44],
                        "yaw_deg": 0.0,
                        "movable": false,
                        "friction": 0.9,
                        "color": "#C89B6E"
                    },
                    {
                        "id": "target_cube",
                        "name": format!("{color_cap} Cube"),
                        "position_m": [0.58, 0.14, 0.0],
                        "dimensions_m": [0.04, 0.04, 0.04],
                        "yaw_deg": 0.0,
                        "movable": true,
                        "friction": 0.9,
                        "color": hex
                    }
                ]),
                format!(
                    "Locate the 4 cm {color_cap} Cube via onboard RGB (skill.perceive(&[\"{color_low}\"], 0.04, &[], false, false)), grasp and cradle it via skill.grasp_floor_object, dock to the Wood Table via head-RGB table_edge detection with zero contacts, and place it via skill.cradle_place_on_surface."
                ),
                json!([
                    {
                        "name": "cube_on_wood_table",
                        "type": "object_on_surface",
                        "object": format!("{color_cap} Cube"),
                        "surface": "Wood Table",
                        "min_lift_m": 0.15
                    },
                    { "name": "zero_table_contacts", "type": "zero_contacts", "allow": [] },
                    { "name": "upright_supported", "type": "wheel_guard_ok" }
                ]),
            )
        }
        ScenarioTemplate::HybridSort => {
            let cube_name = format!("{color_cap} Cube");
            (
                600,
                json!([cube_name, "Yellow Crate"]),
                json!([
                    {
                        "id": "wood_table",
                        "name": "Wood Table",
                        "position_m": [0.22, 0.98, 0.0],
                        "dimensions_m": [0.76, 0.50, 0.44],
                        "yaw_deg": 0.0,
                        "movable": false,
                        "friction": 0.9,
                        "color": "#C89B6E"
                    },
                    {
                        "id": "target_cube",
                        "name": format!("{color_cap} Cube"),
                        "position_m": [0.56, 0.20, 0.0],
                        "dimensions_m": [0.04, 0.04, 0.04],
                        "yaw_deg": 0.0,
                        "movable": true,
                        "friction": 0.9,
                        "color": hex
                    },
                    {
                        "id": "yellow_crate",
                        "name": "Yellow Crate",
                        "position_m": [0.72, -0.34, 0.0],
                        "dimensions_m": [0.11, 0.11, 0.10],
                        "yaw_deg": 0.0,
                        "movable": true,
                        "friction": 0.75,
                        "color": "#F5D818"
                    }
                ]),
                format!(
                    "1) Grasp the 4 cm {color_cap} Cube (skill.perceive(&[\"{color_low}\"], 0.04, &[], false, false)) and place it onto the Wood Table with zero contacts.\n2) Push the 11 cm Yellow Crate east >= 0.28 m into X in [0.92, 1.80], Y in [-0.75, 0.20] via skill.push_sweep."
                ),
                json!([
                    {
                        "name": "cube_on_wood_table",
                        "type": "object_on_surface",
                        "object": format!("{color_cap} Cube"),
                        "surface": "Wood Table",
                        "min_lift_m": 0.15
                    },
                    {
                        "name": "yellow_crate_moved",
                        "type": "object_moved_by",
                        "object": "Yellow Crate",
                        "min_distance_m": 0.28,
                        "min_dx_m": 0.25
                    },
                    {
                        "name": "yellow_crate_in_east_zone",
                        "type": "object_in_zone",
                        "object": "Yellow Crate",
                        "x_range": [0.92, 1.80],
                        "y_range": [-0.75, 0.20]
                    },
                    { "name": "zero_table_contacts", "type": "zero_contacts", "allow": [] },
                    { "name": "upright_supported", "type": "wheel_guard_ok" }
                ]),
            )
        }
    };

    let instruction = if req.instruction.trim().is_empty() {
        default_instruction
    } else {
        req.instruction.trim().to_owned()
    };

    let doc = json!({
        "id": id,
        "title": title,
        "max_rounds": 4,
        "timeout_s": timeout_s,
        "robot_start": [0.0, 0.0, 0.0],
        "dynamic_objects": dyn_objs,
        "scene": {
            "gravity_z": -9.81,
            "friction": 0.9,
            "objects": objects
        },
        "instruction": instruction,
        "judge_predicates": predicates
    });

    let dir = base_dir.join("scenarios");
    fs::create_dir_all(&dir)?;
    let dest = dir.join(format!("{id}.json"));
    let tmp = dir.join(format!(".{id}.json.tmp"));
    fs::write(&tmp, serde_json::to_vec_pretty(&doc).map_err(io::Error::other)?)?;
    fs::rename(&tmp, &dest)?;
    Ok(dest)
}

/// Default for the Run panel and controllers launched before the panel opens.
pub fn nexus_arena_url() -> String {
    ["AISLE_ARP_ARENA_URL", "ARENA_URL"]
        .iter()
        .filter_map(|name| std::env::var(name).ok())
        .map(|url| url.trim().trim_end_matches('/').to_owned())
        .find(|url| !url.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8766".to_owned())
}

/// Read the independent judge and the one-trial gate for this run. A process
/// exit code alone does not establish what happened in the simulator.
pub(super) fn measured_gate(
    dir: &Path,
    scenario: &str,
    exited_ok: bool,
) -> io::Result<(Value, bool, u64)> {
    let verdict = read_json(&dir.join("verdict.json"))
        .ok_or_else(|| io::Error::other("Missing Dora judge verdict"))?;
    let gate = read_json(&dir.join("gate_report.json"))
        .ok_or_else(|| io::Error::other("Missing Dora gate report"))?;
    let trial = &gate["trials"][0];
    let ticks = verdict["tick"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| io::Error::other("Missing measured Dora ticks"))?;
    if gate["scenario_id"] != scenario
        || gate["trials_executed"] != 1
        || gate["trials"].as_array().map(Vec::len) != Some(1)
        || trial["ticks"] != ticks
        || !verdict["passed"].is_boolean()
        || !gate["gate_passed"].is_boolean()
        || !trial["passed"].is_boolean()
        || !verdict["checks"]
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.iter().all(|c| c["passed"].is_boolean()))
    {
        return Err(io::Error::other(
            "Dora gate does not match the selected scenario and recorded trial",
        ));
    }
    let passed = exited_ok
        && gate["gate_passed"] == true
        && trial["passed"] == true
        && verdict["passed"] == true
        && verdict["checks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["passed"] == true);
    Ok((verdict, passed, ticks))
}

/// Lightweight zero-dependency HTTP GET `/health` probe against `nano_sim_server`.
pub fn mujoco_arena_url() -> String {
    std::env::var("DOROBOT_MUJOCO_ARENA_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8767".to_owned())
}

pub fn probe_arena_health_json(arena_url: &str) -> Result<Value, String> {
    let stripped = arena_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:8766");
    let addr = host_port
        .to_socket_addrs()
        .map_err(|e| format!("Invalid arena address '{host_port}': {e}"))?
        .next()
        .ok_or_else(|| format!("Cannot resolve '{host_port}'"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(450))
        .map_err(|e| format!("Arena offline at {host_port} ({e})"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Health request failed: {e}"))?;
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    let body = raw.split("\r\n\r\n").nth(1).unwrap_or(raw.as_str()).trim();
    serde_json::from_str(body).map_err(|_| format!("Non-JSON health response from {host_port}"))
}

pub fn probe_arena_health(arena_url: &str) -> Result<String, String> {
    let v = probe_arena_health_json(arena_url)?;
    let backend = v["backend"].as_str().unwrap_or("unknown");
    let robot = v["robot"].as_str().unwrap_or("Adora Nano");
    let tick = v["tick"].as_u64().unwrap_or(0);
    Ok(format!("Online · {backend} · {robot} · tick {tick}"))
}

pub fn probe_mujoco_arena_health(arena_url: &str) -> Result<String, String> {
    let v = probe_arena_health_json(arena_url)?;
    if !v["engine"]
        .as_str()
        .is_some_and(|e| e.eq_ignore_ascii_case("mujoco"))
    {
        return Err(format!(
            "Arena at {arena_url} is not MuJoCo (engine={:?})",
            v["engine"]
        ));
    }
    let backend = v["backend"].as_str().unwrap_or("mujoco");
    let tick = v["tick"].as_u64().unwrap_or(0);
    Ok(format!("Online · {backend} · tick {tick}"))
}

pub fn probe_nexus_arena_health(arena_url: &str) -> Result<String, String> {
    let v = probe_arena_health_json(arena_url)?;
    if v["engine"]
        .as_str()
        .is_some_and(|e| e.eq_ignore_ascii_case("mujoco"))
    {
        return Err(format!(
            "Arena at {arena_url} is MuJoCo, expected Nexus 3D"
        ));
    }
    let backend = v["backend"].as_str().unwrap_or("nexus");
    let robot = v["robot"].as_str().unwrap_or("Adora Nano");
    let tick = v["tick"].as_u64().unwrap_or(0);
    Ok(format!("Online · {backend} · {robot} · tick {tick}"))
}

/// Lightweight zero-dependency HTTP GET `/scene/frame` against `nano_sim_server`,
/// caching the static `NexusEnvironment` across ticks so steady-state polling only transfers poses.
pub fn fetch_arena_live_frame(
    arena_url: &str,
    cached_env: &mut Option<(u64, std::sync::Arc<dorobot_nexus_native::NexusEnvironment>)>,
) -> Result<dorobot_nexus_native::LiveSceneFrame, String> {
    fetch_arena_frame_for_scenario(arena_url, cached_env, None)
}

pub(crate) fn fetch_arena_frame_for_scenario(
    arena_url: &str,
    cached_env: &mut Option<(u64, std::sync::Arc<dorobot_nexus_native::NexusEnvironment>)>,
    scenario_id: Option<&str>,
) -> Result<dorobot_nexus_native::LiveSceneFrame, String> {
    let stripped = arena_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:8766");
    let addr = host_port
        .to_socket_addrs()
        .map_err(|e| format!("Invalid arena address '{host_port}': {e}"))?
        .next()
        .ok_or_else(|| format!("Cannot resolve '{host_port}'"))?;
    let path = match cached_env {
        Some((id, _)) => format!("/scene/frame?have_env_id={id}"),
        None => "/scene/frame".to_owned(),
    };
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(160))
        .map_err(|e| format!("Arena offline at {host_port} ({e})"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(450)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Frame request failed: {e}"))?;
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response".to_owned())?;
    let v: Value =
        serde_json::from_slice(&raw[sep + 4..]).map_err(|e| format!("Invalid /scene/frame JSON: {e}"))?;
    if v["ok"].as_bool() == Some(false) {
        return Err("Arena returned ok=false".into());
    }
    // While the runner starts, the server may still be showing another skill.
    if scenario_id.is_some_and(|id| v["scenario_id"] != id) {
        return Err("Waiting for the selected scenario".into());
    }
    let raw_env_id = v["env_id"].as_u64().unwrap_or(1);
    let env_arc = if v["env"].is_object() {
        let mut parsed: dorobot_nexus_native::NexusEnvironment =
            serde_json::from_value(v["env"].clone())
                .map_err(|e| format!("Invalid env JSON: {e}"))?;
        dorobot_nexus_native::hydrate_environment(&mut parsed, None);
        let arc = std::sync::Arc::new(parsed);
        *cached_env = Some((raw_env_id, std::sync::Arc::clone(&arc)));
        arc
    } else if let Some((cid, arc)) = cached_env.as_ref() {
        if *cid == raw_env_id {
            std::sync::Arc::clone(arc)
        } else {
            *cached_env = None;
            return Err("Env changed, retrying".into());
        }
    } else {
        return Err("Missing env payload".into());
    };
    let parse_3 = |val: &Value, def: [f32; 3]| -> [f32; 3] {
        val.as_array()
            .filter(|a| a.len() >= 3)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                    a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                    a[2].as_f64().unwrap_or(def[2] as f64) as f32,
                ]
            })
            .unwrap_or(def)
    };
    let parse_4 = |val: &Value, def: [f32; 4]| -> [f32; 4] {
        val.as_array()
            .filter(|a| a.len() >= 4)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                    a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                    a[2].as_f64().unwrap_or(def[2] as f64) as f32,
                    a[3].as_f64().unwrap_or(def[3] as f64) as f32,
                ]
            })
            .unwrap_or(def)
    };
    let parse_poses = |val: &Value| -> Vec<(String, [f32; 3], [f32; 4])> {
        let Some(arr) = val.as_array() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(tup) = item.as_array() else { continue };
            if tup.len() < 3 {
                continue;
            }
            let Some(name) = tup[0].as_str() else { continue };
            let Some(p) = tup[1].as_array() else { continue };
            let Some(q) = tup[2].as_array() else { continue };
            if p.len() < 3 || q.len() < 4 {
                continue;
            }
            out.push((
                name.to_owned(),
                [
                    p[0].as_f64().unwrap_or(0.0) as f32,
                    p[1].as_f64().unwrap_or(0.0) as f32,
                    p[2].as_f64().unwrap_or(0.0) as f32,
                ],
                [
                    q[0].as_f64().unwrap_or(0.0) as f32,
                    q[1].as_f64().unwrap_or(0.0) as f32,
                    q[2].as_f64().unwrap_or(0.0) as f32,
                    q[3].as_f64().unwrap_or(1.0) as f32,
                ],
            ));
        }
        out
    };
    let contacted: Vec<String> = v["contacted"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(str::to_owned))
        .collect();
    let cloth_states: Vec<dorobot_nexus_native::LiveClothState> = v
        .get("cloth_states")
        .and_then(|c| serde_json::from_value(c.clone()).ok())
        .unwrap_or_default();
    const ARENA_ENV_ID_MASK: u64 = 1u64 << 62;
    Ok(dorobot_nexus_native::LiveSceneFrame {
        tick: v["tick"].as_u64().unwrap_or(0),
        step: v["step"].as_u64().unwrap_or(0) as usize,
        robot: v["robot"].as_str().unwrap_or("Adora Nano").to_owned(),
        floor_z: v["floor_z"].as_f64().unwrap_or(0.0) as f32,
        base_pos: parse_3(&v["base_pos"], [0.0, 0.0, 0.036]),
        base_quat: parse_4(&v["base_quat"], [0.0, 0.0, 0.0, 1.0]),
        link_poses: parse_poses(&v["link_poses"]),
        dynamic_poses: parse_poses(&v["dynamic_poses"]),
        cloth_states,
        env: env_arc,
        env_id: raw_env_id | ARENA_ENV_ID_MASK,
        contacted,
        hud_note: v["hud_note"].as_str().map(str::to_owned),
    })
}

pub fn find_factory_bin(studio_root: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("DOROBOT_DORA_FACTORY_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let sib = exe.with_file_name("dora_skill_factory");
        if sib.is_file() {
            return sib;
        }
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let bundled = contents.join("Resources/runtime/bin/dora_skill_factory");
            if bundled.is_file() {
                return bundled;
            }
        }
    }
    for rel in ["target/release/dora_skill_factory", "target/debug/dora_skill_factory"] {
        let cand = studio_root.join(rel);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("dora_skill_factory")
}

pub fn find_relax_bin() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DOROBOT_RELAX_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home);
        for rel in ["home/relax/target/release/relax", "relax/target/release/relax", ".local/bin/relax"] {
            let cand = h.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn find_dora_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("DOROBOT_DORA_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let sib = exe.with_file_name("dora");
        if sib.is_file() {
            return sib;
        }
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let bundled = contents.join("Resources/runtime/bin/dora");
            if bundled.is_file() {
                return bundled;
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        for rel in [".cargo/bin/dora", ".local/bin/dora"] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return cand;
            }
        }
    }
    PathBuf::from("dora")
}

pub fn find_arena_bin(studio_root: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DOROBOT_NANO_SIM_SERVER_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let sib = exe.with_file_name("nano_sim_server");
        if sib.is_file() {
            return Some(sib);
        }
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let bundled = contents.join("Resources/runtime/bin/nano_sim_server");
            if bundled.is_file() {
                return Some(bundled);
            }
        }
    }
    let candidates = [
        studio_root.join("target/release/nano_sim_server"),
        studio_root.join("target/debug/nano_sim_server"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn configure_runner_env(cmd: &mut Command) {
    cmd.env("PATH", dorobot_agent_bridge::agent_path());
}

pub fn build_orchestrate_command(
    studio_root: &Path,
    arena_url: &str,
    extra_args: &[&str],
) -> Command {
    let factory_bin = find_factory_bin(studio_root);
    let dora = find_dora_bin();
    let workspace = user_factory_dir();
    let evidence_dir = crate::runtime::user_data().join("aisle");
    let profile_path = crate::runtime::user_data().join("agent_profile.json");
    let mut cmd = Command::new(&factory_bin);
    configure_runner_env(&mut cmd);
    cmd.current_dir(studio_root)
        .arg("--studio-root")
        .arg(studio_root)
        .arg("--workspace-dir")
        .arg(&workspace)
        .arg("--evidence-dir")
        .arg(&evidence_dir)
        .arg("--arena")
        .arg(arena_url.trim())
        .arg("--dora-bin")
        .arg(&dora);
    if profile_path.is_file() {
        cmd.arg("--agent-profile").arg(&profile_path);
    }
    if let Some(relax) = find_relax_bin() {
        cmd.arg("--relax-bin").arg(relax);
    }
    cmd.args(extra_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

// ============================================================================
// Main-Workflow -> Dora 1.1.0 Skill Distillation & Scene Importer
// ============================================================================

#[derive(Clone, Debug)]
pub struct DistilledSkillReport {
    pub skill_id: String,
    pub title: String,
    pub scenario_path: PathBuf,
    pub skill_dir: PathBuf,
    pub deduplicated: bool,
    pub verification_tier: String,
}

fn pickup_color(obj: &dorobot_nexus_native::NexusEnvObject) -> Option<&'static str> {
    let colors = ["red", "blue", "green", "yellow", "cyan", "purple", "orange"];
    let token = obj.color.as_deref().unwrap_or_default().trim();
    let declared = colors
        .iter()
        .copied()
        .find(|c| token.eq_ignore_ascii_case(c) || token.eq_ignore_ascii_case(color_hex(c).1));
    let mut words = colors.into_iter().filter(|c| {
        obj.name
            .split(|v: char| !v.is_ascii_alphabetic())
            .any(|w| w.eq_ignore_ascii_case(c))
    });
    let named = words.next();
    if words.next().is_some() || (declared.is_some() && named.is_some() && declared != named) {
        return None;
    }
    if token.is_empty() {
        named
    } else {
        declared
    }
}

fn transfer_objects(scene: &Value) -> io::Result<Vec<dorobot_nexus_native::NexusEnvObject>> {
    let objects: Vec<dorobot_nexus_native::NexusEnvObject> =
        serde_json::from_value(scene["objects"].clone()).map_err(io::Error::other)?;
    let mut names = std::collections::BTreeSet::new();
    for o in &objects {
        if o.name.is_empty() || !names.insert(&o.name) || o.dimensions_m.iter().any(|&d| d <= 0.0) {
            return Err(io::Error::other(
                "Expected unique object names and positive dimensions",
            ));
        }
    }
    Ok(objects)
}

fn write_dora_skill_manifest_and_launcher(
    pkg_dir: &Path,
    sid: &str,
    title: &str,
    outer_agent: &str,
    verification_tier: &str,
) -> io::Result<()> {
    let manifest = json!({
        "name": format!("dora-skill-{sid}"),
        "version": "1.1.0",
        "description": format!("Dora 1.1.0 skill ({verification_tier}): {title}"),
        "timeout_secs": 300,
        "requires_network": false,
        "dora": {
            "version": "1.1.0",
            "scenario_id": sid,
            "outer_agent": outer_agent,
            "verification_tier": verification_tier,
        },
        "aisle": {
            "verb": format!("vendor.dorobot.dora.skill.{sid}"),
            "profiles": {
                "Nano": {
                    "sensors": ["joint_encoders", "onboard_rgb"],
                    "action_units": ["rad", "m/s", "rad/s"]
                }
            }
        }
    });
    fs::write(
        pkg_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).map_err(io::Error::other)?,
    )?;
    let launcher = pkg_dir.join("main");
    let script = "#!/bin/sh\nset -e\nDIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nexec dora run \"$DIR/dataflow.yml\" \"$@\"\n";
    fs::write(&launcher, script)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755));
    }
    Ok(())
}

fn write_default_dora_dataflow(pkg_dir: &Path, sid: &str, install_dir: &Path) -> io::Result<()> {
    let node_bin = find_dora_node_bin();
    let skill_bin = install_dir.join("skill_node");
    let yaml = format!(
        r#"nodes:
  - id: arena_node
    path: {node}
    args: --role arena
    env:
      ARENA_URL: "http://127.0.0.1:8766"
      DORA_ATOMIC_GRAPH: "1"
    inputs:
      nav_arena_req: nav_node/nav_arena_req
      manip_arena_req: manip_node/manip_arena_req
    outputs:
      - nav_arena_res
      - manip_arena_res

  - id: perception_node
    path: {node}
    args: --role perception
    env:
      ARENA_URL: "http://127.0.0.1:8766"
    inputs:
      perceive_req: skill_node/perceive_req
    outputs:
      - perceive_res

  - id: nav_node
    path: {node}
    args: --role nav
    inputs:
      nav_req: skill_node/nav_req
      nav_arena_res: arena_node/nav_arena_res
    outputs:
      - nav_arena_req
      - nav_res

  - id: manip_node
    path: {node}
    args: --role manip
    inputs:
      manip_req: skill_node/manip_req
      manip_arena_res: arena_node/manip_arena_res
    outputs:
      - manip_arena_req
      - manip_res

  - id: skill_node
    path: {node}
    args: --role skill-bridge
    env:
      DORA_ATOMIC_GRAPH: "1"
      SKILL_RUNTIME: "binary"
      SKILL_BIN: "{bin}"
      DORA_SKILL_ID: "{sid}"
    inputs:
      perceive_res: perception_node/perceive_res
      nav_res: nav_node/nav_res
      manip_res: manip_node/manip_res
    outputs:
      - perceive_req
      - nav_req
      - manip_req
"#,
        node = node_bin.display(),
        bin = skill_bin.display(),
        sid = sid,
    );
    fs::write(pkg_dir.join("dataflow.yml"), yaml)
}

/// Synthesizes real simulator-side `judge_predicates` from a room scene, task instruction,
/// and optional live `/debug/eval` snapshot so imported scenes and ARP trajectories are evaluated
/// on actual task completion (not just `zero_contacts` + `wheel_guard_ok`).
pub fn infer_scene_task_predicates(
    scene: &Value,
    instruction: &str,
    eval_opt: Option<&Value>,
) -> Vec<Value> {
    let objects = scene["objects"].as_array().cloned().unwrap_or_default();
    let movable_objs: Vec<&Value> = objects
        .iter()
        .filter(|o| o["movable"].as_bool().unwrap_or(false))
        .collect();
    let static_surfaces: Vec<&Value> = objects
        .iter()
        .filter(|o| {
            let name = o["name"].as_str().unwrap_or("").to_ascii_lowercase();
            !o["movable"].as_bool().unwrap_or(false)
                && o["dimensions_m"][2].as_f64().unwrap_or(0.0) >= 0.20
                && !name.contains("backrest")
                && !name.contains("wall")
                && !name.contains("barrier")
        })
        .collect();

    let mut predicates = Vec::new();

    // 1. If we have a live `/debug/eval` snapshot from a passing interactive ARP session,
    //    derive exact placement or displacement predicates from observed physical outcomes!
    if let Some(ev) = eval_opt {
        let mut placed_surfaces: Vec<String> = Vec::new();
        let mut placed_cubes: Vec<String> = Vec::new();
        if let Some(obj_map) = ev["objects"].as_object() {
            for (name, st) in obj_map {
                let Some(pos) = st["pos_m"].as_array().filter(|a| a.len() >= 3) else {
                    continue;
                };
                let fx = pos[0].as_f64().unwrap_or(0.0);
                let fy = pos[1].as_f64().unwrap_or(0.0);
                let fz = pos[2].as_f64().unwrap_or(0.0);
                // Check if object is resting atop any static surface
                let on_surf = static_surfaces.iter().find(|s| {
                    let sx = s["position_m"][0].as_f64().unwrap_or(0.0);
                    let sy = s["position_m"][1].as_f64().unwrap_or(0.0);
                    let hx = s["dimensions_m"][0].as_f64().unwrap_or(0.2) * 0.5 + 0.06;
                    let hy = s["dimensions_m"][1].as_f64().unwrap_or(0.2) * 0.5 + 0.06;
                    let sz = s["dimensions_m"][2].as_f64().unwrap_or(0.4);
                    (fx - sx).abs() <= hx && (fy - sy).abs() <= hy && fz >= sz - 0.04
                });
                if let Some(s) = on_surf {
                    if let Some(sname) = s["name"].as_str() {
                        if !placed_surfaces.iter().any(|x| x == sname) {
                            placed_surfaces.push(sname.to_owned());
                        }
                        placed_cubes.push(name.clone());
                    }
                } else if let Some(init) = st["initial_pos_m"].as_array().filter(|a| a.len() >= 2) {
                    let ix = init[0].as_f64().unwrap_or(fx);
                    let iy = init[1].as_f64().unwrap_or(fy);
                    let moved = (fx - ix).hypot(fy - iy);
                    if moved >= 0.22 {
                        predicates.push(json!({
                            "name": sanitize_scenario_id(&format!("{name}_moved")),
                            "type": "object_moved_by",
                            "object": name,
                            "min_distance_m": (moved * 0.75).max(0.20)
                        }));
                    }
                }
            }
        }
        if !placed_cubes.is_empty() {
            for cname in placed_cubes {
                let pred_name = sanitize_scenario_id(&format!("{cname}_placed"));
                if placed_surfaces.len() > 1 {
                    predicates.push(json!({
                        "name": pred_name,
                        "type": "object_on_any_surface",
                        "object": cname,
                        "surfaces": placed_surfaces,
                        "min_lift_m": 0.12
                    }));
                } else if let Some(s0) = placed_surfaces.first() {
                    predicates.push(json!({
                        "name": pred_name,
                        "type": "object_on_surface",
                        "object": cname,
                        "surface": s0,
                        "min_lift_m": 0.12
                    }));
                }
            }
        }
    }

    // 2. Otherwise infer from task instruction + scene furniture & movable targets.
    if predicates.is_empty() && !movable_objs.is_empty() {
        let low = instruction.to_ascii_lowercase();
        let mentions_chair = low.contains("chair") || instruction.contains("椅");
        let mentions_table = low.contains("table") || low.contains("desk") || instruction.contains("桌");
        let mentions_place = mentions_chair
            || mentions_table
            || low.contains("place")
            || low.contains("collect")
            || low.contains("onto")
            || low.contains("pick")
            || instruction.contains("放")
            || instruction.contains("抓");

        let candidate_surfaces: Vec<String> = static_surfaces
            .iter()
            .filter_map(|s| s["name"].as_str())
            .filter(|name| {
                let nl = name.to_ascii_lowercase();
                if mentions_chair && !mentions_table {
                    nl.contains("chair")
                } else if mentions_table && !mentions_chair {
                    nl.contains("table") || nl.contains("desk") || nl.contains("bench")
                } else {
                    nl.contains("chair") || nl.contains("table") || nl.contains("desk") || nl.contains("bench")
                }
            })
            .map(str::to_owned)
            .collect();

        if mentions_place && !candidate_surfaces.is_empty() {
            for obj in &movable_objs {
                let Some(oname) = obj["name"].as_str() else { continue };
                let pred_name = sanitize_scenario_id(&format!("{oname}_placed"));
                if candidate_surfaces.len() > 1 {
                    predicates.push(json!({
                        "name": pred_name,
                        "type": "object_on_any_surface",
                        "object": oname,
                        "surfaces": candidate_surfaces,
                        "min_lift_m": 0.12
                    }));
                } else {
                    predicates.push(json!({
                        "name": pred_name,
                        "type": "object_on_surface",
                        "object": oname,
                        "surface": candidate_surfaces[0],
                        "min_lift_m": 0.12
                    }));
                }
            }
        }
    }

    predicates.push(json!({
        "name": "zero_obstacle_contacts",
        "type": "zero_contacts",
        "allow": []
    }));
    predicates.push(json!({
        "name": "upright_supported",
        "type": "wheel_guard_ok"
    }));
    predicates
}

fn find_dora_node_bin() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let sib = exe.with_file_name("nano_dora_node");
        if sib.is_file() {
            return sib;
        }
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let bundled = contents.join("Resources/runtime/bin/nano_dora_node");
            if bundled.is_file() {
                return bundled;
            }
        }
    }
    PathBuf::from("nano_dora_node")
}

/// Converts a completed main-workflow trial (`scene.json` + `controller.json` + `result.json`)
/// into a declarative Dora 1.1.0 Factory scenario JSON under `out_factory_dir/scenarios/<id>.json`.
pub fn trial_to_dora_scenario(
    trial_dir: &Path,
    task_name_override: Option<&str>,
    out_factory_dir: &Path,
    require_passed: bool,
) -> io::Result<(String, String, PathBuf, Value)> {
    let draft = pickup_draft(trial_dir, task_name_override, require_passed)?;
    let path = publish_scenario(out_factory_dir, &draft.id, &draft.scenario)?;
    Ok((draft.id, draft.title, path, draft.scenario))
}

struct PickupDraft {
    id: String,
    title: String,
    scenario: Value,
    code: String,
    result: Value,
}

fn publish_scenario(factory: &Path, id: &str, scenario: &Value) -> io::Result<PathBuf> {
    let dir = factory.join("scenarios");
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{id}.json"));
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), scenario)?;
    if let Err(e) = tmp.persist_noclobber(&path) {
        if e.error.kind() != io::ErrorKind::AlreadyExists {
            return Err(e.error);
        }
        if read_json(&path).as_ref() != Some(scenario) {
            return Err(io::Error::other(
                "Scenario name already in use for a different task or scene",
            ));
        }
    }
    Ok(path)
}

fn pickup_draft(
    trial_dir: &Path,
    task_name_override: Option<&str>,
    require_passed: bool,
) -> io::Result<PickupDraft> {
    let controller_val = read_json(&trial_dir.join("controller.json"))
        .ok_or_else(|| io::Error::other("Missing transfer controller"))?;
    let result_val = read_json(&trial_dir.join("result.json"))
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Missing trial result.json"))?;

    if controller_val["kind"] != "table-transfer"
        || result_val["kind"] != "table-transfer"
        || controller_val["robot"] != "Nano"
        || result_val["robot"] != "Nano"
        || result_val["controller_hash"]
            != dorobot_nexus_native::sha256_file(&trial_dir.join("controller.json"))?
    {
        return Err(io::Error::other(
            "Only a matching Nano table-transfer controller and result can produce a pickup draft",
        ));
    }
    let environment = trial_dir.join("environment.json");
    if let Some(expected) = result_val.get("environment_sha256") {
        if expected != &dorobot_nexus_native::sha256_file(&environment)? {
            return Err(io::Error::other(
                "Realized environment changed since the simulation",
            ));
        }
    }
    let scene_val = if environment.exists() {
        read_json(&environment)
    } else {
        read_json(&trial_dir.join("gpu_frames.json"))
            .and_then(|mut f| f.get_mut("env").map(Value::take))
            .or_else(|| read_json(&trial_dir.join("scene.json")))
    }
    .filter(|s| {
        s["objects"]
            .as_array()
            .is_some_and(|objects| !objects.is_empty())
    })
    .ok_or_else(|| io::Error::other("Missing the realized transfer environment"))?;

    if require_passed && result_val["task_success"].as_bool() != Some(true) {
        return Err(io::Error::other(
            "Trial did not pass (`task_success != true`); refusing to distill an unverified trial.",
        ));
    }
    if require_passed
        && result_val["environment_contacts"]
            .as_object()
            .is_some_and(|m| !m.is_empty())
    {
        return Err(io::Error::other(
            "Trial recorded static obstacle contacts; refusing to distill.",
        ));
    }

    let raw_task = controller_val["task"]
        .as_str()
        .or_else(|| result_val["task"].as_str())
        .unwrap_or("Distilled robot task")
        .trim()
        .to_owned();
    let title = task_name_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            let short: String = raw_task.chars().take(48).collect();
            if short.is_empty() {
                "Distilled Task".into()
            } else {
                short
            }
        });
    let mut id = sanitize_scenario_id(&title);
    if id.is_empty() {
        id = format!(
            "distilled_{}",
            trial_dir
                .file_name()
                .and_then(|s| s.to_str())
                .map(sanitize_scenario_id)
                .unwrap_or_else(|| "task".into())
        );
    }

    let objects = transfer_objects(&scene_val)?;
    let cubes = result_val["cubes"]
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| io::Error::other("No measured cube placements in this result"))?;
    let dyn_objs: Vec<String> = match result_val.get("requested") {
        Some(requested) => serde_json::from_value(requested.clone())?,
        None => cubes.keys().cloned().collect(),
    };
    if dyn_objs.len() != cubes.len() || !cubes.keys().all(|name| dyn_objs.contains(name)) {
        return Err(io::Error::other(
            "Requested targets differ from the measured cube placements",
        ));
    }
    let mut predicates = Vec::new();
    for name in &dyn_objs {
        let cube = &cubes[name];
        let target = objects
            .iter()
            .find(|o| o.name == *name && o.movable)
            .ok_or_else(|| io::Error::other(format!("Missing movable target {name}")))?;
        let dims: [f64; 3] = serde_json::from_value(cube["dimensions_m"].clone())?;
        if cube["placed"] != true
            || cube["picked_up"] != true
            || cube["passed"] != true
            || !cube["max_lift_m"].as_f64().is_some_and(|lift| lift >= 0.12)
            || dims
                .iter()
                .zip(target.dimensions_m)
                .any(|(a, b)| (a - b).abs() > 1e-6)
        {
            return Err(io::Error::other(format!(
                "No matching completed placement for {name}"
            )));
        }
        let pos: [f64; 3] =
            serde_json::from_value(cube["final_pos_m"].clone()).map_err(io::Error::other)?;
        let requested = cube["target_surface"]
            .as_str()
            .or_else(|| result_val["target_surface"].as_str());
        let mut matches = objects.iter().filter(|o| {
            requested.is_none_or(|s| s == o.name)
                && dorobot_nexus_native::pickup::supports_placement(o, pos, target.dimensions_m[2])
        });
        let surface = matches
            .next()
            .filter(|_| matches.next().is_none())
            .ok_or_else(|| io::Error::other(format!("No unique supporting surface for {name}")))?;
        predicates.push(json!({
            "name":sanitize_scenario_id(&format!("{name}_placed")),
            "type":"object_on_surface", "object":name,"surface":surface.name,"min_lift_m":0.12
        }));
    }
    predicates.push(json!({
        "name": "zero_obstacle_contacts",
        "type": "zero_contacts",
        "allow": []
    }));
    predicates.push(json!({
        "name": "upright_supported",
        "type": "wheel_guard_ok"
    }));

    // Build anti-cheat-safe instruction (lists only static room obstacles, NEVER dynamic cube coords).
    let mut static_notes = Vec::new();
    for o in &objects {
        if o.movable {
            continue;
        }
        let name = &o.name;
        let [px, py, _] = o.position_m;
        let [dx, dy, dz] = o.dimensions_m;
        static_notes.push(format!(
            "{name} at [{px:.2}, {py:.2}] size [{dx:.2}, {dy:.2}, {dz:.2}]"
        ));
    }
    let instruction = if static_notes.is_empty() {
        raw_task
    } else {
        format!(
            "{raw_task}\n- Static room furniture (for collision-free A* planning via skill.nav_plan): {}",
            static_notes.join("; ")
        )
    };

    let scenario = json!({
        "id": id,
        "title": title,
        "source": "distilled-main-workflow",
        "max_rounds": 4,
        "timeout_s": 300,
        "robot_start": [0.0, 0.0, 0.0],
        "dynamic_objects": dyn_objs,
        "scene": scene_val,
        "instruction": instruction,
        "judge_predicates": predicates,
    });

    let code = generate_pickup_dora_skill_source(&scenario)?;
    Ok(PickupDraft {
        id,
        title,
        scenario,
        code,
        result: result_val,
    })
}

/// Generates a clean, zero-LLM, anti-cheat-compliant pure-Rust `NanoSkill` `skill_node.rs`
/// template for a distilled main-workflow pickup task (uses onboard RGB `skill.perceive`,
/// A* `skill.nav_plan`, `skill.grasp_floor_object`, and `skill.cradle_place_on_surface`).
pub fn generate_pickup_dora_skill_source(scenario: &Value) -> io::Result<String> {
    let title = scenario["title"]
        .as_str()
        .unwrap_or("Distilled pickup skill");
    let objects = transfer_objects(&scenario["scene"])?;
    let goals = scenario["judge_predicates"]
        .as_array()
        .ok_or_else(|| io::Error::other("Missing placement goals"))?;
    let targets = scenario["dynamic_objects"]
        .as_array()
        .filter(|t| !t.is_empty())
        .ok_or_else(|| io::Error::other("Missing pickup targets"))?;
    let mut target_lines = Vec::new();
    for name in targets {
        let obj = objects
            .iter()
            .find(|o| o.movable && name == o.name.as_str())
            .ok_or_else(|| io::Error::other("Missing target cube"))?;
        let color =
            pickup_color(obj).ok_or_else(|| io::Error::other("Unrecognized pickup color"))?;
        if objects
            .iter()
            .filter(|o| o.movable && pickup_color(o) == Some(color))
            .count()
            != 1
        {
            return Err(io::Error::other(format!(
                "Perception cannot distinguish multiple {color} objects"
            )));
        }
        let [size, width, height] = obj.dimensions_m;
        if obj.shape != dorobot_nexus_native::NexusObjectShape::Box
            || (size - width).abs() > 1e-6
            || (size - height).abs() > 1e-6
        {
            return Err(io::Error::other("Pickup drafts support cubes only"));
        }
        let goal = goals
            .iter()
            .find(|p| p["type"] == "object_on_surface" && p["object"] == *name)
            .ok_or_else(|| io::Error::other("Missing cube placement goal"))?;
        let surface = objects
            .iter()
            .find(|o| !o.movable && goal["surface"] == o.name)
            .ok_or_else(|| io::Error::other("Missing target surface"))?;
        let [x, y, z] = surface.position_m;
        let top = z + surface.dimensions_m[2];
        target_lines.push(format!(
            "    ({color:?}, {size:?}, [{x:?}, {y:?}], {top:?}),"
        ));
    }
    let targets_block = target_lines.join("\n");
    let mut static_obs_lines = Vec::new();
    for o in objects.iter().filter(|o| !o.movable) {
        let [px, py, _] = o.position_m;
        let [dx, dy, _] = o.dimensions_m;
        let yaw = o.yaw_deg;
        // The SDK inserts this string inside a JSON string literal.
        let encoded = serde_json::to_string(&o.name).map_err(io::Error::other)?;
        let safe_name = &encoded[1..encoded.len() - 1];
        static_obs_lines.push(format!(
            "    Obstacle {{ name: {safe_name:?}, center: [{px:?}, {py:?}], half: [{:?}, {:?}], yaw_deg: {yaw:?} }},",
            dx * 0.5, dy * 0.5
        ));
    }
    let obs_block = static_obs_lines.join("\n");

    Ok(format!(
        r#"//! Auto-distilled Pure-Rust Dora 1.1.0 Skill: {title}
//! Uses strictly onboard RGB perception + A* navigation + guarded manipulation via `NanoSkill`.

use crate::sdk::{{dist2, obj_world_xy, NanoSkill, Obstacle}};

const OBSTACLES: &[Obstacle<'static>] = &[
{obs_block}
];

const TARGETS: &[(&str, f64, [f64; 2], f64)] = &[
{targets_block}
];

pub fn run(skill: &NanoSkill) -> Result<(), String> {{
    println!("[skill] starting distilled Dora 1.1.0 skill: {{}}", "{title}");
    skill.observe_posture()?;
    let scan_yaws = [0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0];

    for &(color, cube_size_m, surface_xy, surface_z_m) in TARGETS {{
        let mut found_world: Option<[f64; 2]> = None;
        for &yaw in &scan_yaws {{
            skill.turn_to_yaw(yaw, 0.65)?;
            let det = skill.perceive(&[color], cube_size_m, &[], false, false)?;
            if !det.wheel_guard_ok {{
                return Err(format!("wheel guard tripped: tilt={{:.2}}", det.tilt_deg));
            }}
            if let Some(c) = det.cube(color) {{
                found_world = Some(obj_world_xy(det.odometry, c.base_xy));
                break;
            }}
        }}
        let Some(cube_w) = found_world else {{
            return Err(format!("No {{color}} cube detected"));
        }};
        let s = skill.sense()?;
        let dir_x = cube_w[0] - s.odometry.x_m;
        let dir_y = cube_w[1] - s.odometry.y_m;
        let d = dir_x.hypot(dir_y).max(1e-3);
        let stand = [cube_w[0] - 0.34 * dir_x / d, cube_w[1] - 0.34 * dir_y / d];
        skill.nav_posture()?;
        let pts = skill.nav_plan([s.odometry.x_m, s.odometry.y_m], stand, OBSTACLES, 0.25, None)?;
        if !pts.is_empty() {{
            skill.follow_waypoints(&pts, 0.16, 0.04)?;
        }}
        let yaw_deg = (cube_w[1] - stand[1]).atan2(cube_w[0] - stand[0]).to_degrees();
        skill.turn_to_yaw(yaw_deg, 0.65)?;
        skill.observe_posture()?;
        let det = skill.perceive(&[color], cube_size_m, &[], false, false)?;
        let c = det.cube(color).ok_or_else(|| format!("Lost the {{color}} cube"))?;
        skill.grasp_floor_object(c.base_xy, cube_size_m, cube_size_m)?;

        // Navigate toward placement surface and dock cleanly before releasing.
        let s2 = skill.sense()?;
        let dx = surface_xy[0] - s2.odometry.x_m;
        let dy = surface_xy[1] - s2.odometry.y_m;
        let sd = dx.hypot(dy).max(1e-3);
        let dock = [surface_xy[0] - 0.48 * dx / sd, surface_xy[1] - 0.48 * dy / sd];
        if dist2([s2.odometry.x_m, s2.odometry.y_m], dock) > 0.06 {{
            let pts2 = skill.nav_plan([s2.odometry.x_m, s2.odometry.y_m], dock, OBSTACLES, 0.25, None)?;
            if !pts2.is_empty() {{
                skill.follow_waypoints(&pts2, 0.15, 0.04)?;
            }}
        }}
        let dock_yaw = dy.atan2(dx).to_degrees();
        skill.turn_to_yaw(dock_yaw, 0.55)?;
        skill.cradle_place_on_surface(surface_z_m, 0.34, 0.14, cube_size_m)?;
    }}
    skill.stop()?;
    Ok(())
}}
"#,
        title = title.escape_default(),
        obs_block = obs_block,
        targets_block = targets_block,
    ))
}

/// Distills a passing main-workflow trial into a deduplicated Dora 1.1.0 skill package under
/// `<aisle_root>/dora_skill_factory/` with standard `manifest.json` + executable `main` so it is
/// immediately discoverable in BOTH `Run -> Dora Skill Factory` and `Task -> Skill library`.
pub fn distill_trial_to_dora_skill(
    trial_dir: &Path,
    aisle_root: &Path,
    task_name_override: Option<&str>,
) -> io::Result<DistilledSkillReport> {
    let out_factory = user_factory_dir_in(aisle_root);
    // Serialize the shared index update, including automatic distillation on job completion.
    static PUBLISH: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
    let PickupDraft {
        id,
        title,
        scenario,
        code,
        result: result_val,
    } = pickup_draft(trial_dir, task_name_override, true)?;
    let controller_hash = result_val["controller_hash"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let scene_bytes = serde_json::to_vec(&scenario["scene"]).map_err(io::Error::other)?;
    let scene_sha = format!("{:x}", Sha256::digest(&scene_bytes));
    let code_sha = format!("{:x}", Sha256::digest(code.as_bytes()));
    let fingerprint = format!("draft-v2:{id}:{controller_hash}:{scene_sha}:{code_sha}");

    let index_path = out_factory.join("distilled_index.json");
    let mut index = read_json(&index_path).unwrap_or_else(|| json!({}));
    let pkg_dir = out_factory.join("skills").join(&id);
    if pkg_dir.exists() {
        let metadata = read_json(&pkg_dir.join("skill.json")).unwrap_or_default();
        if metadata["draft_fingerprint"] != fingerprint
            || !pkg_dir.join("manifest.json").is_file()
            || !pkg_dir.join("main").is_file()
            || !pkg_dir.join("dataflow.yml").is_file()
            || dorobot_nexus_native::sha256_file(&pkg_dir.join("skill_node.rs"))? != code_sha
        {
            return Err(io::Error::other(
                "A different or incomplete skill already uses this name",
            ));
        }
        let scenario_path = publish_scenario(&out_factory, &id, &scenario)?;
        return Ok(DistilledSkillReport {
            skill_id: id,
            title,
            scenario_path,
            skill_dir: pkg_dir,
            deduplicated: true,
            verification_tier: "draft-unverified".into(),
        });
    }

    fs::create_dir_all(out_factory.join("skills"))?;
    // The catalogs only see complete packages. Keep generated references pointed
    // at the final location even while writing in the private staging directory.
    let stage = tempfile::tempdir_in(&out_factory)?;
    let pending = stage.path();
    fs::write(pending.join("skill_node.rs"), &code)?;
    write_default_dora_dataflow(pending, &id, &pkg_dir)?;
    write_dora_skill_manifest_and_launcher(
        pending,
        &id,
        &title,
        "main-workflow-distiller",
        "draft-unverified",
    )?;

    // The imported evidence belongs to the parent simulation. Only a later
    // independent execution can create a skill verdict or verification checks.
    let source = pending.join("source_trial");
    fs::create_dir(&source)?;
    for fname in [
        "result.json",
        "controller.json",
        "environment.json",
        "gpu_frames.json",
        "frame.png",
        "recording.json",
    ] {
        let src = trial_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, source.join(fname))?;
        }
    }
    if read_json(&source.join("result.json")).as_ref() != Some(&result_val)
        || dorobot_nexus_native::sha256_file(&source.join("controller.json"))? != controller_hash
    {
        return Err(io::Error::other(
            "The source trial changed during distillation",
        ));
    }
    let skill_meta = json!({
        "id": id,
        "title": title,
        "draft_fingerprint": fingerprint,
        "source_result_sha256": dorobot_nexus_native::sha256_file(&source.join("result.json"))?,
        "outer_agent": "main-workflow-distiller",
        "runtime": "dora1.1.0+trial-distilled",
        "dora_version": "1.1.0",
        "verification_tier": "draft-unverified",
        "language": "rust",
        "passed": false,
        "status": "unverified",
        "source_trial": trial_dir.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "source_task_success": result_val["task_success"],
        "source_controller_sha256": controller_hash,
        "source_scene_sha256": scene_sha,
        "checks": [],
    });
    fs::write(
        pending.join("skill.json"),
        serde_json::to_vec_pretty(&skill_meta)?,
    )?;
    let scenario_path = publish_scenario(&out_factory, &id, &scenario)?;
    fs::rename(pending, &pkg_dir)?;

    if !index["fingerprints"].is_object() {
        index["fingerprints"] = json!({});
    }
    index["fingerprints"][&fingerprint] = json!(id);
    super::aisle::save_selection(&out_factory, "distilled_index.json", &index)?;

    Ok(DistilledSkillReport {
        skill_id: id,
        title,
        scenario_path,
        skill_dir: pkg_dir,
        deduplicated: false,
        verification_tier: "draft-unverified".into(),
    })
}

/// Saves a draft Dora 1.1.0 skill + trajectory + scenario with real inferred judge predicates
/// from an interactive ARP `robot-exec/2` session.
///
/// NOTE: Never fakes `passed: true`! Marks `verification_tier: "draft-unverified"` and `passed: false`
/// until `dora_skill_factory --rsi --trajectory ... --gate-trials N --gate-ratio R` verifies and freezes it.
pub fn save_distilled_arp_skill_with_trajectory(
    aisle_root: &Path,
    id: &str,
    title: &str,
    instruction: &str,
    skill_src: &str,
    trajectory_json: &Value,
    explicit_predicates: Option<Vec<Value>>,
    eval_snapshot: Option<&Value>,
    outer_agent: &str,
) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let out_factory = user_factory_dir_in(aisle_root);
    let sc_dir = out_factory.join("scenarios");
    let pkg_dir = out_factory.join("skills").join(id);
    fs::create_dir_all(&sc_dir)?;
    fs::create_dir_all(&pkg_dir)?;

    let scene = read_json(&aisle_root.join("nexus-env.json")).unwrap_or_else(|| {
        json!({ "gravity_z": -9.81, "friction": 0.9, "objects": [] })
    });
    let dyn_objs: Vec<String> = scene["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| o["movable"].as_bool().unwrap_or(false))
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    let predicates = explicit_predicates
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| infer_scene_task_predicates(&scene, instruction, eval_snapshot));

    let scenario_path = sc_dir.join(format!("{id}.json"));
    let scenario = json!({
        "id": id,
        "title": title,
        "source": "arp-robot-exec-2",
        "max_rounds": 4,
        "timeout_s": 300,
        "robot_start": [0.0, 0.0, 0.0],
        "dynamic_objects": dyn_objs,
        "scene": scene,
        "instruction": instruction,
        "judge_predicates": predicates,
    });
    fs::write(
        &scenario_path,
        serde_json::to_vec_pretty(&scenario).map_err(io::Error::other)?,
    )?;

    let trajectory_path = pkg_dir.join("trajectory.json");
    fs::write(
        &trajectory_path,
        serde_json::to_vec_pretty(trajectory_json).map_err(io::Error::other)?,
    )?;
    fs::write(pkg_dir.join("skill_node.rs"), skill_src)?;
    write_default_dora_dataflow(&pkg_dir, id, &pkg_dir)?;
    // Do NOT emit `manifest.json` / executable `main` on unverified drafts — only `freeze_skill_package`
    // after passing the multi-trial Gate promotes a skill into `Task -> Skill library`!
    let _ = fs::remove_file(pkg_dir.join("manifest.json"));
    let _ = fs::remove_file(pkg_dir.join("main"));
    let motion_count = trajectory_json["steps"]
        .as_array()
        .map_or(0, Vec::len);
    let skill_meta = json!({
        "id": id,
        "title": title,
        "outer_agent": outer_agent,
        "runtime": "dora1.1.0-atomic+draft",
        "dora_version": "1.1.0",
        "verification_tier": "draft-unverified",
        "language": "rust",
        "passed": false,
        "solved_on_round": 0,
        "recorded_motions": motion_count,
        "checks": [
            {
                "name": "gate_verification_pending",
                "type": "rsi_gate",
                "passed": false,
                "detail": format!("{motion_count} ARP trajectory steps recorded; awaiting Dora 1.1.0 multi-trial Gate verification")
            }
        ],
    });
    fs::write(
        pkg_dir.join("skill.json"),
        serde_json::to_vec_pretty(&skill_meta).map_err(io::Error::other)?,
    )?;
    Ok((scenario_path, trajectory_path, pkg_dir))
}

/// Legacy compatibility wrapper — saves ARP draft package without faking `passed: true`.
pub fn save_distilled_arp_skill(
    aisle_root: &Path,
    id: &str,
    title: &str,
    instruction: &str,
    skill_src: &str,
    motion_count: usize,
) -> io::Result<PathBuf> {
    let traj = json!({
        "schema": "dorobot.rsi.trajectory/1",
        "scenario_id": id,
        "outer_agent": "arp-robot-exec-2",
        "steps": (0..motion_count).map(|i| json!({ "seq": i + 1, "service": "manip_node", "op": "step", "args": {} })).collect::<Vec<_>>(),
    });
    let (_, _, pkg_dir) = save_distilled_arp_skill_with_trajectory(
        aisle_root,
        id,
        title,
        instruction,
        skill_src,
        &traj,
        None,
        None,
        "arp-robot-exec-2",
    )?;
    Ok(pkg_dir)
}

/// Imports the active AISLE Studio Scene Editor room (`nexus-env.json`) + active task into
/// `<aisle_root>/dora_skill_factory/scenarios/<id>.json` with task-aware physical judge predicates.
pub fn import_studio_scene_as_scenario(
    aisle_root: &Path,
    task_name: Option<&str>,
    instruction: Option<&str>,
) -> io::Result<(String, PathBuf)> {
    let env_path = aisle_root.join("nexus-env.json");
    let scene = read_json(&env_path).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "No active Scene Editor room exported yet (save or open a scene first)",
        )
    })?;
    let title = task_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Imported Studio Scene");
    let mut id = sanitize_scenario_id(title);
    if id.is_empty() {
        id = "imported_studio_scene".into();
    }
    let dyn_objs: Vec<String> = scene["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| o["movable"].as_bool().unwrap_or(false))
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    let instr = instruction
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Inspect and manipulate the movable objects cleanly without hitting furniture.");
    let predicates = infer_scene_task_predicates(&scene, instr, None);
    let doc = json!({
        "id": id,
        "title": title,
        "source": "studio-scene-editor",
        "max_rounds": 4,
        "timeout_s": 300,
        "robot_start": [0.0, 0.0, 0.0],
        "dynamic_objects": dyn_objs,
        "scene": scene,
        "instruction": instr,
        "judge_predicates": predicates,
    });
    let sc_dir = user_factory_dir_in(aisle_root).join("scenarios");
    fs::create_dir_all(&sc_dir)?;
    let dest = sc_dir.join(format!("{id}.json"));
    let tmp = sc_dir.join(format!(".{id}.json.tmp"));
    fs::write(&tmp, serde_json::to_vec_pretty(&doc).map_err(io::Error::other)?)?;
    fs::rename(&tmp, &dest)?;
    Ok((id, dest))
}

pub fn build_start_mujoco_arena_command(
    studio_root: &Path,
    arena_url: &str,
    scenario_path: Option<&Path>,
) -> io::Result<Command> {
    let bind = arena_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let home = std::env::var("HOME").unwrap_or_default();
    let mut script_cands = vec![
        studio_root.join("tools/mujoco_sim_server/mujoco_sim_server.py"),
        PathBuf::from("tools/mujoco_sim_server/mujoco_sim_server.py"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            script_cands.push(
                contents.join("Resources/studio/tools/mujoco_sim_server/mujoco_sim_server.py"),
            );
        }
    }
    let script = script_cands
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| io::Error::other("Missing tools/mujoco_sim_server/mujoco_sim_server.py"))?;

    let mut py_cands = Vec::new();
    if let Ok(p) = std::env::var("DOROBOT_MUJOCO_PYTHON") {
        py_cands.push(PathBuf::from(p));
    }
    py_cands.push(PathBuf::from(&home).join("home/dorobot/dorobot-nexus/mujoco-stack/venv/bin/python"));
    py_cands.push(PathBuf::from(&home).join("home/dorobot-nexus/mujoco-stack/venv/bin/python"));
    py_cands.push(PathBuf::from("python3"));
    let py = py_cands
        .into_iter()
        .find(|p| p.to_string_lossy() == "python3" || p.is_file())
        .unwrap_or_else(|| PathBuf::from("python3"));

    let mut urdf_cands = vec![
        studio_root.join("data/adora_nano/adora_nano.urdf"),
        PathBuf::from("data/adora_nano/adora_nano.urdf"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            urdf_cands.push(contents.join("Resources/studio/data/adora_nano/adora_nano.urdf"));
        }
    }
    let urdf = urdf_cands
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| studio_root.join("data/adora_nano/adora_nano.urdf"));

    let mut cmd = Command::new(py);
    cmd.current_dir(studio_root)
        .arg(script)
        .arg("--bind")
        .arg(bind)
        .arg("--urdf")
        .arg(urdf)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(sc) = scenario_path.filter(|p| p.is_file()) {
        cmd.arg("--scene").arg(sc);
    }
    Ok(cmd)
}

pub fn build_start_arena_command(studio_root: &Path, arena_url: &str) -> io::Result<Command> {
    let bin = find_arena_bin(studio_root).ok_or_else(|| {
        io::Error::other(
            "Missing nano_sim_server binary (build with cargo build -p dorobot-nexus-native --release --bin nano_sim_server)",
        )
    })?;
    let bind = arena_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let mut cmd = Command::new(bin);
    configure_runner_env(&mut cmd);
    cmd.current_dir(studio_root)
        .arg("--bind")
        .arg(bind)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_scenarios_round_trip_all_templates() {
        let tmp = tempfile::tempdir().unwrap();
        for (idx, tpl) in ScenarioTemplate::ALL.iter().enumerate() {
            let req = NewScenarioRequest {
                id: format!("9{idx}_Test Scenario!"),
                title: format!("Custom {idx}"),
                template: *tpl,
                target_color: "cyan".into(),
                instruction: String::new(),
            };
            let saved = create_custom_scenario(tmp.path(), &req).unwrap();
            assert!(saved.is_file());
        }
        let listed = list_scenarios(tmp.path()).unwrap();
        assert_eq!(listed.len(), 4);
        assert_eq!(listed[0].id, "90_test_scenario");
        assert!(listed[0].object_count >= 2);
        assert!(!listed[0].predicate_names.is_empty());
        assert!(listed[0].frozen.is_none());
    }

    #[test]
    fn frozen_skill_pairs_with_scenario_and_keyframes() {
        let tmp = tempfile::tempdir().unwrap();
        let req = NewScenarioRequest {
            id: "01_demo".into(),
            title: "Demo".into(),
            template: ScenarioTemplate::SlalomInspect,
            target_color: "yellow".into(),
            instruction: "Go".into(),
        };
        create_custom_scenario(tmp.path(), &req).unwrap();
        let sk = skills_dir(tmp.path()).join("01_demo");
        fs::create_dir_all(sk.join("keyframes")).unwrap();
        fs::write(
            sk.join("skill.json"),
            serde_json::to_vec(&json!({
                "id": "01_demo",
                "outer_agent": "codex",
                "passed": true,
                "solved_on_round": 2,
                "ticks": 3000,
                "sim_time_s": 30.0,
                "wall_time_s": 120.5,
                "video_frames": 150,
                "checks": [
                    { "name": "zero_wall_contacts", "type": "zero_contacts", "passed": true, "detail": "0 contacts", "measured": { "forbidden_contacts": {} } },
                    { "name": "upright", "type": "wheel_guard_ok", "passed": true, "detail": "ok", "measured": { "tilt_deg": 0.11 } }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(sk.join("skill_node.rs"), "pub fn run() {}\n").unwrap();
        fs::write(sk.join("dataflow.yml"), "nodes: []\n").unwrap();
        fs::write(sk.join("keyframes/start.png"), b"png").unwrap();
        fs::write(sk.join("keyframes/final.png"), b"png").unwrap();
        fs::create_dir_all(videos_dir(tmp.path())).unwrap();
        fs::write(videos_dir(tmp.path()).join("01_demo_2x.mp4"), b"mp4").unwrap();

        let listed = list_scenarios(tmp.path()).unwrap();
        assert_eq!(listed.len(), 1);
        let frozen = listed[0].frozen.as_ref().expect("paired frozen skill");
        assert_eq!(frozen.outer_agent, "codex");
        assert_eq!(frozen.ticks, 3000);
        assert_eq!(frozen.frames.len(), 2);
        assert_eq!(frozen.keyframes.len(), 2);
        assert!(frozen.mp4_path.is_some());
        assert!((frozen.tilt_deg.unwrap() - 0.11).abs() < 1e-6);
        let src = read_skill_source_bundle(frozen);
        assert!(src.contains("dataflow.yml") && src.contains("skill_node.rs"));
    }

    #[test]
    fn pinned_skill_needs_measured_checks_from_its_own_gate() {
        let dir = tempfile::tempdir().unwrap();
        let check = |ok| measured_gate(dir.path(), "crate", ok).map(|v| v.1);
        assert!(check(true).is_err());
        let verdict = json!({"tick": 42, "passed":true, "checks":[{"passed":true}]});
        fs::write(dir.path().join("verdict.json"), verdict.to_string()).unwrap();
        let mut gate = json!({"scenario_id":"different","trials_executed":1,"gate_passed":true,
            "trials":[{"ticks":42,"passed":true}]});
        let save = |gate: &Value| {
            fs::write(dir.path().join("gate_report.json"), gate.to_string()).unwrap()
        };
        save(&gate);
        assert!(check(true).is_err());
        gate["scenario_id"] = json!("crate");
        save(&gate);
        assert!(check(true).unwrap());
        assert!(!check(false).unwrap());
        gate["trials"][0]["ticks"] = json!(43);
        save(&gate);
        assert!(check(true).is_err());
    }

    #[test]
    fn trial_distillation_produces_dora_1_1_package_and_deduplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let aisle_root = tmp.path().join("aisle");
        let trial = aisle_root.join("179999999-Nano-run");
        fs::create_dir_all(&trial).unwrap();
        fs::write(
            trial.join("scene.json"),
            serde_json::to_vec(&json!({
                "gravity_z": -9.81,
                "friction": 0.9,
                "objects": [
                    { "id": "chair1", "name": "Chair 1", "position_m": [0.9, 0.3, 0.0], "dimensions_m": [0.44, 0.44, 0.45], "yaw_deg": 0.0, "movable": false, "color": "#886644" },
                    { "id": "chair2", "name": "Chair 2", "position_m": [0.9, -0.3, 0.0], "dimensions_m": [0.44, 0.44, 0.45], "yaw_deg": 0.0, "movable": false, "color": "#886644" },
                    { "id": "red1", "name": "Red Cube 1", "position_m": [-0.3, 0.2, 0.015], "dimensions_m": [0.03, 0.03, 0.03], "yaw_deg": 0.0, "movable": true, "color": "#EE221C" },
                    { "id": "blue1", "name": "Blue Cube 1", "position_m": [-0.3, -0.2, 0.015], "dimensions_m": [0.03, 0.03, 0.03], "yaw_deg": 0.0, "movable": true, "color": "#1C56EE" }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            trial.join("controller.json"),
            serde_json::to_vec(&json!({
                "robot": "Nano",
                "kind": "table-transfer",
                "task": "Place all red and blue cubes onto the chair seats."
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            trial.join("result.json"),
            serde_json::to_vec(&json!({
                "task_success": true,
                "robot": "Nano",
                "kind": "table-transfer",
                "controller_hash": dorobot_nexus_native::sha256_file(&trial.join("controller.json")).unwrap(),
                "environment_contacts": {},
                "cubes": {
                    "Red Cube 1": { "placed": true, "picked_up": true, "passed": true, "max_lift_m": 0.5, "dimensions_m":[0.03,0.03,0.03], "final_pos_m": [0.91, 0.29, 0.47] },
                    "Blue Cube 1": { "placed": true, "picked_up": true, "passed": true, "max_lift_m": 0.5, "dimensions_m":[0.03,0.03,0.03], "final_pos_m": [0.89, -0.31, 0.47] }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let rep1 = distill_trial_to_dora_skill(&trial, &aisle_root, Some("Collect cubes onto chairs")).unwrap();
        assert!(!rep1.deduplicated);
        assert_eq!(rep1.skill_id, "collect_cubes_onto_chairs");
        assert!(rep1.skill_dir.join("manifest.json").is_file());
        assert!(rep1.skill_dir.join("main").is_file());
        assert!(rep1.skill_dir.join("skill_node.rs").is_file());
        assert!(rep1.skill_dir.join("dataflow.yml").is_file());
        let sc = read_json(&rep1.scenario_path).unwrap();
        let goals = sc["judge_predicates"].as_array().unwrap();
        let src = fs::read_to_string(rep1.skill_dir.join("skill_node.rs")).unwrap();
        for (name, surface, program) in [
            (
                "Red Cube 1",
                "Chair 1",
                r#"("red", 0.03, [0.9, 0.3], 0.45)"#,
            ),
            (
                "Blue Cube 1",
                "Chair 2",
                r#"("blue", 0.03, [0.9, -0.3], 0.45)"#,
            ),
        ] {
            assert!(goals.iter().any(|p| p["type"] == "object_on_surface"
                && p["object"] == name
                && p["surface"] == surface));
            assert!(src.contains(program));
        }
        let mut ambiguous = sc.clone();
        ambiguous["scene"]["objects"][3]["color"] = json!("red");
        assert!(generate_pickup_dora_skill_source(&ambiguous).is_err());

        let mut sphere = sc.clone();
        sphere["scene"]["objects"][3]["shape"] = json!("sphere");
        assert!(generate_pickup_dora_skill_source(&sphere).is_err());

        // Second call with identical trial deduplicates cleanly
        let rep2 = distill_trial_to_dora_skill(&trial, &aisle_root, Some("Collect cubes onto chairs")).unwrap();
        assert!(rep2.deduplicated);
        let mut bad = read_json(&trial.join("result.json")).unwrap();
        bad["environment_sha256"] = json!("different");
        fs::copy(trial.join("scene.json"), trial.join("environment.json")).unwrap();
        fs::write(trial.join("result.json"), bad.to_string()).unwrap();
        assert!(distill_trial_to_dora_skill(&trial, &aisle_root, Some("Changed room")).is_err());
        assert!(!user_factory_dir_in(&aisle_root)
            .join("scenarios/changed_room.json")
            .exists());

        // Dual-catalog list_scenarios_with_user surfaces the distilled skill
        let listed = list_scenarios_with_user(tmp.path(), Some(&user_factory_dir_in(&aisle_root))).unwrap();
        assert_eq!(listed.len(), 1);
        let draft = listed[0].frozen.as_ref().unwrap();
        assert!(!draft.passed);
        assert_eq!(draft.verification_tier, "draft-unverified");
        assert!(rep1.skill_dir.join("source_trial/result.json").is_file());
        assert!(!rep1.skill_dir.join("verdict.json").exists());
        assert_eq!(
            read_json(&rep1.skill_dir.join("skill.json")).unwrap()["checks"],
            json!([])
        );
    }

    #[test]
    fn arp_draft_never_fakes_passed_and_gate_metadata_parses_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let aisle_root = tmp.path().join("aisle");
        fs::create_dir_all(&aisle_root).unwrap();
        fs::write(
            aisle_root.join("nexus-env.json"),
            serde_json::to_vec(&json!({
                "gravity_z": -9.81,
                "friction": 0.9,
                "objects": [
                    { "id": "chair1", "name": "Chair 1", "position_m": [1.0, 1.0, 0.0], "dimensions_m": [0.44, 0.44, 0.45], "yaw_deg": 0.0, "movable": false },
                    { "id": "chair2", "name": "Chair 2", "position_m": [1.0, -1.0, 0.0], "dimensions_m": [0.44, 0.44, 0.45], "yaw_deg": 0.0, "movable": false },
                    { "id": "chair1_br", "name": "Chair 1 backrest", "position_m": [1.2, 1.0, 0.45], "dimensions_m": [0.06, 0.44, 0.45], "yaw_deg": 0.0, "movable": false },
                    { "id": "red1", "name": "Red Cube 1", "position_m": [0.3, 0.2, 0.015], "dimensions_m": [0.03, 0.03, 0.03], "yaw_deg": 0.0, "movable": true }
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        let (sc_path, traj_path, pkg_dir) = save_distilled_arp_skill_with_trajectory(
            &aisle_root,
            "collect_chairs_arp",
            "Collect cubes onto chairs",
            "Pick up Red Cube 1 and place it onto Chair 1 or Chair 2.",
            "use crate::sdk::NanoSkill; pub fn run(skill: &NanoSkill) -> Result<(), String> { skill.stop() }",
            &json!({ "schema": "dorobot.rsi.trajectory/1", "scenario_id": "collect_chairs_arp", "outer_agent": "codex", "steps": [] }),
            None,
            None,
            "codex",
        )
        .unwrap();
        assert!(sc_path.is_file());
        assert!(traj_path.is_file());

        // Real task predicates inferred (NOT just zero_contacts!)
        let sc = read_json(&sc_path).unwrap();
        let preds = sc["judge_predicates"].as_array().unwrap();
        assert!(
            preds.iter().any(|p| p["type"] == "object_on_any_surface" && p["object"] == "Red Cube 1"),
            "expected inferred object_on_any_surface predicate, got {preds:?}"
        );

        // Draft MUST NOT fake passed=true!
        let user_dir = user_factory_dir_in(&aisle_root);
        let listed = list_scenarios_with_user(tmp.path(), Some(&user_dir)).unwrap();
        let f = listed[0].frozen.as_ref().unwrap();
        assert!(!f.passed);
        assert_eq!(f.verification_tier, "draft-unverified");

        // Now simulate a real Gate freeze writing gate_report.json + atomic_composition.json
        fs::write(
            pkg_dir.join("gate_report.json"),
            serde_json::to_vec(&json!({
                "trials_requested": 5,
                "trials_executed": 5,
                "passed_count": 4,
                "pass_rate": 0.8,
                "gate_ratio": 0.8,
                "gate_passed": true
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            pkg_dir.join("atomic_composition.json"),
            serde_json::to_vec(&json!({
                "services_used": ["perception_node", "nav_node", "manip_node"]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            pkg_dir.join("skill.json"),
            serde_json::to_vec(&json!({
                "id": "collect_chairs_arp",
                "outer_agent": "codex",
                "verification_tier": "gate-verified",
                "passed": true,
                "solved_on_round": 1
            }))
            .unwrap(),
        )
        .unwrap();

        let listed2 = list_scenarios_with_user(tmp.path(), Some(&user_dir)).unwrap();
        let f2 = listed2[0].frozen.as_ref().unwrap();
        assert!(f2.passed);
        assert_eq!(f2.verification_tier, "gate-verified");
        assert_eq!(f2.gate_passed_count, Some(4));
        assert_eq!(f2.gate_trials, Some(5));
        assert_eq!(f2.atomic_services.len(), 3);
    }

    #[test]
    fn unified_catalog_auto_syncs_active_and_saved_studio_tasks_first() {
        let tmp = tempfile::tempdir().unwrap();
        let aisle_root = tmp.path().join("aisle");
        let survey = crate::survey::Survey::new(aisle_root.join("survey"));
        let scenes = survey.ensure_default_scenes().unwrap();
        let tabletop_pin = scenes
            .iter()
            .find(|s| s.name.contains("Tabletop"))
            .unwrap()
            .reference()
            .unwrap();
        let saved = survey
            .save_task_doc(
                &crate::survey::task::SavedTask {
                    name: "Red cube to bench".into(),
                    robot: "Nano".into(),
                    scene: Some(tabletop_pin.clone()),
                    instruction: "Pick up the red cube and place it on the workbench table.".into(),
                    robot_start: Some([0.1, -0.05, 0.0]),
                    timeout_s: Some(240),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        let mut bound = survey
            .bind_general_task(
                &tabletop_pin,
                "Nano",
                &saved.instruction,
                vec!["Red cube".into()],
                vec!["Workbench table".into()],
                vec![],
            )
            .unwrap();
        bound.robot_start = saved.robot_start;
        bound.timeout_s = saved.timeout_s;
        survey.activate_task_from(&bound, &saved.id).unwrap();

        let catalog = list_unified_tasks_and_demos(tmp.path(), &aisle_root).unwrap();
        assert!(!catalog.is_empty());
        assert_eq!(catalog[0].source, ScenarioSource::ActiveStudioTask);
        assert_eq!(catalog[0].title, "Red cube to bench");
        assert!(catalog[0].scene_name.as_deref().unwrap_or("").contains("Tabletop"));
        assert!(catalog[0].object_count > 0);
        let synced = read_json(&catalog[0].scenario_path).unwrap();
        assert_eq!(synced["timeout_s"], json!(240));
        assert_eq!(synced["robot_start"], json!([0.1, -0.05, 0.0]));
    }

    #[test]
    fn import_scenario_or_task_file_handles_scenario_and_scene_and_lists_training_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let aisle_root = tmp.path().join("aisle");
        fs::create_dir_all(&aisle_root).unwrap();

        // 1. Import a standalone Dora Scenario JSON
        let src_scenario = tmp.path().join("custom_loft.json");
        fs::write(
            &src_scenario,
            serde_json::to_vec(&json!({
                "id": "custom_loft_test",
                "title": "Custom Loft Import",
                "instruction": "Place red cube on desk.",
                "scene": {
                    "objects": [
                        {"name": "Oak Desk", "position_m": [1.0, 0.0, 0.0], "dimensions_m": [0.5, 0.8, 0.42], "movable": false},
                        {"name": "Red Cube", "position_m": [0.4, 0.1, 0.0], "dimensions_m": [0.04, 0.04, 0.04], "movable": true}
                    ]
                },
                "dynamic_objects": ["Red Cube"],
                "judge_predicates": []
            }))
            .unwrap(),
        )
        .unwrap();
        let imported_id = import_scenario_or_task_file(&aisle_root, &src_scenario).unwrap();
        assert_eq!(imported_id, "custom_loft_test");

        // 2. Seed both a published evidence trial and an L2 round directory for that scenario
        let ev_dir = aisle_root.join("1700000000000000000-Nano-dora-custom_loft_test-run");
        fs::create_dir_all(&ev_dir).unwrap();
        fs::write(
            ev_dir.join("controller.json"),
            serde_json::to_vec(&json!({
                "scenario_id": "custom_loft_test",
                "outer_agent": "codex",
                "runtime": "l2-zero-compile"
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            ev_dir.join("result.json"),
            serde_json::to_vec(&json!({
                "scenario_id": "custom_loft_test",
                "task_success": true,
                "sim_time_s": 142.5,
                "contacts_count": 0,
                "peak_tilt_deg": 0.45,
                "checks": [{"name": "red_on_desk", "type": "on_surface", "passed": true, "detail": "ok"}]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            ev_dir.join("gate_report.json"),
            serde_json::to_vec(&json!({
                "scenario_id": "custom_loft_test",
                "passed_count": 2,
                "trials_requested": 3,
                "gate_passed": true
            }))
            .unwrap(),
        )
        .unwrap();

        let r2_dir = user_factory_dir_in(&aisle_root).join("runs/custom_loft_test_l2_r2");
        fs::create_dir_all(r2_dir.join("trial_1")).unwrap();
        fs::write(
            r2_dir.join("plan.json"),
            serde_json::to_vec(&json!({"schema": "dorobot.l2.plan/1"})).unwrap(),
        )
        .unwrap();
        fs::write(
            r2_dir.join("gate_report.json"),
            serde_json::to_vec(&json!({
                "scenario_id": "custom_loft_test",
                "passed_count": 0,
                "trials_requested": 3,
                "gate_passed": false,
                "trials": [{"sim_time_s": 55.0, "contacts_count": 1, "peak_tilt_deg": 2.1, "failed_checks": ["zero_contacts: hit wall"]}]
            }))
            .unwrap(),
        )
        .unwrap();

        let catalog = list_unified_tasks_and_demos(tmp.path(), &aisle_root).unwrap();
        let entry = catalog.iter().find(|s| s.id == "custom_loft_test").expect("imported scenario visible");
        assert_eq!(entry.source, ScenarioSource::CustomScenario);
        assert_eq!(entry.training_run_count, 2);

        let runs = list_training_runs_for_scenario(tmp.path(), &aisle_root, "custom_loft_test");
        assert_eq!(runs.len(), 2);
        assert!(runs.iter().any(|r| r.passed && r.gate_passed == Some(2) && r.architecture == "L2"));
        assert!(runs.iter().any(|r| !r.passed && r.summary_line.contains("hit wall")));
    }
}
