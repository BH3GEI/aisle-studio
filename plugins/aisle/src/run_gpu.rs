//! Native Metal GPU live 3D simulation viewport driven by in-memory `LiveSceneFrame`
//! snapshots from Nexus3D (full Retina DPI, PBR lighting, CSM shadows, smooth URDF meshes,
//! and interactive mouse orbit/zoom).

use super::*;
use dorobot_nexus_native::{
    hydrate_environment, is_floor_support_object, object_library,
    renderer::{is_architectural_wall, parse_env_color, segment_intersects_env_obj},
    synthesize_initial_cloth_states, LiveClothState, LiveSceneFrame, NexusEnvMesh, NexusEnvObject,
    NexusObjectShape, SimViewWindow,
};
use makepad_urdf_player::robot_view::{ExternalItem, RobotView};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const UNIT_BOX_KEY: u64 = 1;
const CUSTOM_MESH_BASE_KEY: u64 = 100;
const CLOTH_MESH_BASE_KEY: u64 = 10_000;
const ARENA_ENV_ID_MASK: u64 = 0xA2E4_0000_0000_0000;
const PREVIEW_ENV_ID_MASK: u64 = 0x5CE4_0000_0000_0000;

pub(crate) fn prepared_frame(w: &Workbench) -> Option<LiveSceneFrame> {
    if w.plan["kind"] == "dora-skill" {
        let path = std::path::Path::new(w.plan["spec_skill"]["package"]["scenario_path"].as_str()?);
        let raw = std::fs::read_to_string(path).ok()?;
        if w.plan["scenario_sha256"] != dorobot_nexus_native::sha256_bytes(raw.as_bytes()) {
            return None;
        }
        return scenario_preview(path, w.prepared_digest()?, &raw);
    }
    let env = w.prepared_environment()?;
    let floor_z = w.preview_floor_z()?;
    let id = u64::from_str_radix(w.prepared_digest()?.get(..12)?, 16).ok()?;
    Some(LiveSceneFrame {
        tick: 0,
        step: 0,
        robot: w.robot.name().to_owned(),
        floor_z,
        base_pos: [0.0, 0.0, if w.robot == Robot::G1 { 0.0 } else { 0.036 }],
        base_quat: [0.0, 0.0, 0.0, 1.0],
        link_poses: Vec::new(),
        dynamic_poses: Vec::new(),
        cloth_states: synthesize_initial_cloth_states(&env),
        env: Arc::new(env),
        env_id: PREVIEW_ENV_ID_MASK | id,
        contacted: Vec::new(),
        hud_note: Some(w.task.clone()),
    })
}

/// Builds a lightweight interactive Metal 3D `LiveSceneFrame` directly from a Dora Skill Factory
/// scenario JSON (`scene` + `robot_start`) so unfrozen tasks immediately display their full 3D room
/// and objects even before an Auto-RSI run begins.
pub(crate) fn preview_frame_from_scenario_json(
    path: &std::path::Path,
    id: &str,
) -> Option<LiveSceneFrame> {
    let raw = std::fs::read_to_string(path).ok()?;
    scenario_preview(path, id, &raw)
}

fn scenario_preview(path: &std::path::Path, id: &str, raw: &str) -> Option<LiveSceneFrame> {
    let doc: serde_json::Value = serde_json::from_str(raw).ok()?;
    let scene_val = doc.get("scene")?;
    let mut env: dorobot_nexus_native::NexusEnvironment =
        serde_json::from_value(scene_val.clone()).ok()?;
    let start = doc
        .get("robot_start")
        .and_then(|v| v.as_array())
        .map(|a| {
            [
                a.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0]);
    if start[0].abs() > 1e-4 || start[1].abs() > 1e-4 || start[2].abs() > 1e-4 {
        // Static preview leaves URDF links at local origin (0, 0, 0); transform env into robot-start frame.
        let (sy, cy) = (-start[2]).sin_cos();
        let yaw_deg_delta = (-start[2]).to_degrees();
        for obj in &mut env.objects {
            let dx = obj.position_m[0] - start[0];
            let dy = obj.position_m[1] - start[1];
            obj.position_m[0] = dx * cy - dy * sy;
            obj.position_m[1] = dx * sy + dy * cy;
            obj.yaw_deg += yaw_deg_delta;
        }
    }
    hydrate_environment(&mut env, path.parent());
    let cloth_states = synthesize_initial_cloth_states(&env);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in id.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for b in raw.len().to_le_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let env_id = (hash & 0x0000_FFFF_FFFF_FFFF) | PREVIEW_ENV_ID_MASK;
    Some(LiveSceneFrame {
        tick: 0,
        step: 0,
        robot: "Adora Nano".to_owned(),
        floor_z: 0.0,
        base_pos: [0.0, 0.0, 0.036],
        base_quat: [0.0, 0.0, 0.0, 1.0],
        link_poses: Vec::new(),
        dynamic_poses: Vec::new(),
        cloth_states,
        env: Arc::new(env),
        env_id,
        contacted: Vec::new(),
        hud_note: doc
            .get("title")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SimPhysicsEngine {
    #[default]
    Nexus,
    MuJoCo,
}

impl SimPhysicsEngine {
    pub(crate) fn from_env() -> Self {
        match std::env::var("AISLE_SIM_ENGINE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "mujoco" | "mj" => Self::MuJoCo,
            _ => Self::Nexus,
        }
    }

    pub(crate) fn arena_url(self) -> String {
        match self {
            Self::Nexus => dorobot_studio_core::api::dora_factory::nexus_arena_url(),
            Self::MuJoCo => std::env::var("AISLE_MUJOCO_ARENA_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8767".to_owned()),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ArenaLiveMeta {
    pub scenario_id: String,
    pub scenario_title: String,
    pub task_summary: String,
    pub run_source: String,
    pub engine: String,
    pub peak_tilt_deg: Option<f64>,
    pub contacts_count: usize,
    pub sim_time_s: f64,
}

#[derive(Clone)]
pub(crate) struct ArenaLiveSnapshot {
    pub frame: Arc<LiveSceneFrame>,
    pub meta: ArenaLiveMeta,
    pub last_heartbeat: Instant,
    pub last_tick_changed: Option<Instant>,
}

/// Fetches a lightweight native Metal GPU `LiveSceneFrame` snapshot AND active scenario metadata
/// from a running `nano_sim_server` (`GET /scene/frame?have_env_id=...`), caching the static
/// `NexusEnvironment` across ticks so steady-state polling only transfers ~2 KB of link & object poses.
pub(crate) fn fetch_scene_frame_with_meta_http(
    arena_url: &str,
    cached_env: &mut Option<(u64, Arc<dorobot_nexus_native::NexusEnvironment>)>,
) -> Option<(LiveSceneFrame, ArenaLiveMeta)> {
    let host_port = arena_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .split('/')
        .next()
        .unwrap_or("127.0.0.1:8766");
    let addr = host_port.to_socket_addrs().ok()?.next()?;
    let path = match cached_env {
        Some((id, _)) => format!("/scene/frame?have_env_id={id}"),
        None => "/scene/frame".to_owned(),
    };
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(300)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(2000)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let v: serde_json::Value = serde_json::from_slice(&raw[sep + 4..]).ok()?;
    if v["ok"].as_bool() == Some(false) {
        return None;
    }
    let raw_env_id = v["env_id"].as_u64().unwrap_or(1);
    let env_arc = if v["env"].is_object() {
        let mut parsed: dorobot_nexus_native::NexusEnvironment =
            serde_json::from_value(v["env"].clone()).ok()?;
        hydrate_environment(&mut parsed, None);
        let arc = Arc::new(parsed);
        *cached_env = Some((raw_env_id, Arc::clone(&arc)));
        arc
    } else if let Some((cid, arc)) = cached_env.as_ref() {
        if *cid == raw_env_id {
            Arc::clone(arc)
        } else {
            *cached_env = None;
            return None;
        }
    } else {
        return None;
    };
    let parse_3 = |val: &serde_json::Value, def: [f32; 3]| -> [f32; 3] {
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
    let parse_4 = |val: &serde_json::Value, def: [f32; 4]| -> [f32; 4] {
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
    let parse_poses = |val: &serde_json::Value| -> Vec<(String, [f32; 3], [f32; 4])> {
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
    let cloth_states: Vec<LiveClothState> = v
        .get("cloth_states")
        .and_then(|c| serde_json::from_value(c.clone()).ok())
        .unwrap_or_default();
    let engine_tag = v["engine"]
        .as_str()
        .or_else(|| v["backend"].as_str())
        .unwrap_or("nexus")
        .trim()
        .to_owned();
    // Mix port / engine tag into `env_id` so switching between Nexus (:8766) and MuJoCo (:8767)
    // ALWAYS re-uploads env meshes cleanly even if both servers start at `env_id = 1`.
    let engine_salt: u64 = if engine_tag.to_ascii_lowercase().contains("mujoco") {
        0x0000_0001_0000_0000
    } else {
        0
    };
    let step = v["step"].as_u64().unwrap_or(0) as usize;
    let frame = LiveSceneFrame {
        tick: v["tick"].as_u64().unwrap_or(0),
        step,
        robot: v["robot"].as_str().unwrap_or("Adora Nano").to_owned(),
        floor_z: v["floor_z"].as_f64().unwrap_or(0.0) as f32,
        base_pos: parse_3(&v["base_pos"], [0.0, 0.0, 0.036]),
        base_quat: parse_4(&v["base_quat"], [0.0, 0.0, 0.0, 1.0]),
        link_poses: parse_poses(&v["link_poses"]),
        dynamic_poses: parse_poses(&v["dynamic_poses"]),
        cloth_states,
        env: env_arc,
        env_id: raw_env_id | engine_salt | ARENA_ENV_ID_MASK,
        contacted,
        hud_note: v["hud_note"].as_str().map(str::to_owned),
    };
    let meta = ArenaLiveMeta {
        scenario_id: v["scenario_id"].as_str().unwrap_or("").trim().to_owned(),
        scenario_title: v["scenario_title"].as_str().unwrap_or("").trim().to_owned(),
        task_summary: v["task_summary"].as_str().unwrap_or("").trim().to_owned(),
        run_source: v["run_source"].as_str().unwrap_or("").trim().to_owned(),
        engine: engine_tag,
        peak_tilt_deg: v["peak_tilt_deg"].as_f64(),
        contacts_count: v["contacts_count"].as_u64().unwrap_or(0) as usize,
        sim_time_s: v["sim_time_s"]
            .as_f64()
            .unwrap_or_else(|| step as f64 * 0.01),
    };
    Some((frame, meta))
}

pub(crate) fn fetch_scene_frame_http(
    arena_url: &str,
    cached_env: &mut Option<(u64, Arc<dorobot_nexus_native::NexusEnvironment>)>,
) -> Option<LiveSceneFrame> {
    fetch_scene_frame_with_meta_http(arena_url, cached_env).map(|(f, _)| f)
}

/// Lightweight background bridge unifying AISLE Studio's main Run Metal 3D viewport with
/// the active physics arena (`nano_sim_server` Nexus 3D on :8766 or `mujoco_sim_server.py` on :8767).
pub(crate) struct ArenaLiveBridge {
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    arena_url: Arc<Mutex<String>>,
    latest: Arc<Mutex<Option<ArenaLiveSnapshot>>>,
    started: bool,
}

impl Default for ArenaLiveBridge {
    fn default() -> Self {
        let initial_url = SimPhysicsEngine::from_env().arena_url();
        Self {
            enabled: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            arena_url: Arc::new(Mutex::new(initial_url)),
            latest: Arc::new(Mutex::new(None)),
            started: false,
        }
    }
}

impl ArenaLiveBridge {
    pub(crate) fn set_arena_url(&mut self, next_url: &str) {
        if let Ok(mut g) = self.arena_url.lock() {
            if g.as_str() != next_url {
                *g = next_url.to_owned();
                if let Ok(mut snap) = self.latest.lock() {
                    *snap = None;
                }
            }
        }
    }

    pub(crate) fn set_enabled(&mut self, on: bool) {
        self.enabled.store(on, Ordering::Release);
        if on && !self.started {
            self.started = true;
            let enabled = Arc::clone(&self.enabled);
            let stop = Arc::clone(&self.stop);
            let arena_url = Arc::clone(&self.arena_url);
            let latest = Arc::clone(&self.latest);
            let _ = std::thread::Builder::new()
                .name("aisle-arena-live-bridge".into())
                .spawn(move || {
                    let mut active_url = arena_url
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| "http://127.0.0.1:8766".to_owned());
                    let mut cached_env: Option<(u64, Arc<dorobot_nexus_native::NexusEnvironment>)> =
                        None;
                    let mut last_key: Option<(u64, u64)> = None;
                    let mut last_meta: Option<ArenaLiveMeta> = None;
                    let mut consecutive_failures: u32 = 0;
                    while !stop.load(Ordering::Acquire) {
                        if !enabled.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(250));
                            continue;
                        }
                        if let Ok(desired) = arena_url.lock().map(|g| g.clone()) {
                            if desired != active_url {
                                active_url = desired;
                                cached_env = None;
                                last_key = None;
                                last_meta = None;
                                consecutive_failures = 0;
                            }
                        }
                        let reply = fetch_scene_frame_with_meta_http(&active_url, &mut cached_env);
                        // The user can switch arenas while the old HTTP request
                        // is in flight. Never publish that response into the new view.
                        let Ok(selected) = arena_url.lock() else {
                            break;
                        };
                        if *selected != active_url {
                            continue;
                        }
                        match reply {
                            Some((frame, meta)) => {
                                consecutive_failures = 0;
                                let now = Instant::now();
                                let key = (frame.env_id, frame.tick);
                                let is_initial = last_key.is_none();
                                let tick_changed = last_key != Some(key);
                                let tick_advanced = !is_initial && tick_changed;
                                let meta_changed = last_meta.as_ref() != Some(&meta);
                                if tick_changed || meta_changed {
                                    last_key = Some(key);
                                    last_meta = Some(meta.clone());
                                    if let Ok(mut g) = latest.lock() {
                                        let prev_tick_ts = g
                                            .as_ref()
                                            .and_then(|s| s.last_tick_changed);
                                        *g = Some(ArenaLiveSnapshot {
                                            frame: Arc::new(frame),
                                            meta,
                                            last_heartbeat: now,
                                            last_tick_changed: if tick_advanced { Some(now) } else { prev_tick_ts },
                                        });
                                    }
                                    SignalToUI::set_ui_signal();
                                } else if let Ok(mut g) = latest.lock() {
                                    // Refresh heartbeat without wiping or triggering unnecessary redraws
                                    // so pauses between Codex rounds never bounce back to stale local frames.
                                    if let Some(snap) = g.as_mut() {
                                        snap.last_heartbeat = now;
                                    }
                                }
                                drop(selected);
                                std::thread::sleep(Duration::from_millis(50));
                            }
                            None => {
                                consecutive_failures = consecutive_failures.saturating_add(1);
                                // Require >= 8 consecutive misses (~4s) before clearing the live
                                // frame so transient hiccups NEVER flash or wipe scene objects.
                                if consecutive_failures >= 8 {
                                    if last_key.take().is_some() {
                                        last_meta = None;
                                        cached_env = None;
                                        if let Ok(mut g) = latest.lock() {
                                            *g = None;
                                        }
                                        SignalToUI::set_ui_signal();
                                    }
                                    drop(selected);
                                    std::thread::sleep(Duration::from_millis(1000));
                                } else {
                                    drop(selected);
                                    std::thread::sleep(Duration::from_millis(350));
                                }
                            }
                        }
                    }
                });
        }
    }

    pub(crate) fn latest_snapshot(&self) -> Option<ArenaLiveSnapshot> {
        self.latest.lock().ok().and_then(|g| g.clone())
    }

    pub(crate) fn latest_frame(&self) -> Option<(Arc<LiveSceneFrame>, Instant)> {
        self.latest_snapshot()
            .map(|s| (s.frame, s.last_heartbeat))
    }
}

impl Drop for ArenaLiveBridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

static MUJOCO_SERVER_CHILD: std::sync::Mutex<Option<std::process::Child>> =
    std::sync::Mutex::new(None);

/// Ensures `mujoco_sim_server.py` is listening on `arena_url` (default `127.0.0.1:8767`),
/// launching it in the background using the workspace or sibling `dorobot-nexus` MuJoCo venv.
pub(crate) fn ensure_mujoco_server_running(arena_url: &str) {
    let url = arena_url.to_owned();
    let _ = std::thread::Builder::new()
        .name("aisle-mujoco-launcher".into())
        .spawn(move || {
            if dorobot_studio_core::api::dora_factory::probe_mujoco_arena_health(&url).is_ok() {
                return;
            }
            if dorobot_studio_core::api::dora_factory::probe_nexus_arena_health(&url).is_ok() {
                // Another engine is already occupying this endpoint; do not spawn a conflicting
                // MuJoCo server onto the same port (callers will fail closed on engine mismatch).
                return;
            }
            if let Ok(mut guard) = MUJOCO_SERVER_CHILD.lock() {
                if let Some(child) = guard.as_mut() {
                    if matches!(child.try_wait(), Ok(None)) {
                        return;
                    }
                    *guard = None;
                }
            }
            let bind = url
                .trim()
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .trim_end_matches('/')
                .to_owned();
            let home = std::env::var("HOME").unwrap_or_default();
            let mut script_cands = vec![
                std::path::PathBuf::from("tools/mujoco_sim_server/mujoco_sim_server.py"),
                std::path::PathBuf::from(&home).join("home/dorobot/aisle-studio/tools/mujoco_sim_server/mujoco_sim_server.py"),
            ];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
                    script_cands.push(
                        contents.join("Resources/studio/tools/mujoco_sim_server/mujoco_sim_server.py"),
                    );
                }
            }
            let Some(script) = script_cands.into_iter().find(|p| p.is_file()) else {
                return;
            };
            let mut py_cands = Vec::new();
            if let Ok(p) = std::env::var("DOROBOT_MUJOCO_PYTHON") {
                py_cands.push(std::path::PathBuf::from(p));
            }
            py_cands.push(
                std::path::PathBuf::from(&home)
                    .join("home/dorobot/dorobot-nexus/mujoco-stack/venv/bin/python"),
            );
            py_cands.push(
                std::path::PathBuf::from(&home)
                    .join("home/dorobot-nexus/mujoco-stack/venv/bin/python"),
            );
            py_cands.push(std::path::PathBuf::from("python3"));
            let py = py_cands
                .into_iter()
                .find(|p| p.to_string_lossy() == "python3" || p.is_file())
                .unwrap_or_else(|| std::path::PathBuf::from("python3"));

            let mut urdf_cands = vec![
                std::path::PathBuf::from("data/adora_nano/adora_nano.urdf"),
                std::path::PathBuf::from(&home).join("home/dorobot/aisle-studio/data/adora_nano/adora_nano.urdf"),
            ];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
                    urdf_cands.push(contents.join("Resources/studio/data/adora_nano/adora_nano.urdf"));
                }
            }
            let urdf = urdf_cands
                .into_iter()
                .find(|p| p.is_file())
                .unwrap_or_else(|| std::path::PathBuf::from("data/adora_nano/adora_nano.urdf"));

            let mut scene_cands = vec![
                std::path::PathBuf::from("tools/dora_skill_factory/scenarios/tidybot_10_bimanual_tshirt_fold.json"),
                std::path::PathBuf::from(&home).join("home/dorobot/aisle-studio/tools/dora_skill_factory/scenarios/tidybot_10_bimanual_tshirt_fold.json"),
            ];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
                    scene_cands.push(contents.join(
                        "Resources/studio/tools/dora_skill_factory/scenarios/tidybot_10_bimanual_tshirt_fold.json",
                    ));
                }
            }
            let mut cmd = std::process::Command::new(py);
            cmd.arg(script).arg("--bind").arg(&bind).arg("--urdf").arg(urdf);
            if let Some(scene) = scene_cands.into_iter().find(|p| p.is_file()) {
                cmd.arg("--scene").arg(scene);
            }
            if let Ok(child) = cmd
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let Ok(mut guard) = MUJOCO_SERVER_CHILD.lock() {
                    *guard = Some(child);
                }
            }
        });
}

#[derive(Default)]
pub(crate) struct LiveGpuState {
    loaded_robot: Option<Robot>,
    uploaded_env_id: Option<u64>,
    mesh_parts: HashMap<String, Vec<(u64, [u8; 3])>>,
    cloth_parts: Vec<Vec<(u64, object_library::ClothPartKind)>>,
    last_frame_key: Option<(u64, u64)>,
    last_cloth_key: Option<(u64, u64, usize)>,
    last_camera_key: Option<(u64, SimViewWindow)>,
    last_eye_key: Option<([i32; 3], SimViewWindow)>,
    fps_samples: VecDeque<Instant>,
    last_fps_tick: Option<u64>,
}

impl LiveGpuState {
    pub(crate) fn reset_pose_cache(&mut self) {
        self.last_frame_key = None;
        self.last_cloth_key = None;
        self.last_camera_key = None;
    }

    pub(crate) fn record_tick(&mut self, tick: u64) {
        let now = Instant::now();
        if self.last_fps_tick.is_some_and(|prev| tick < prev) {
            self.fps_samples.clear();
        }
        if self.last_fps_tick != Some(tick) {
            self.last_fps_tick = Some(tick);
            self.fps_samples.push_back(now);
        }
        let window = Duration::from_millis(1500);
        while self
            .fps_samples
            .front()
            .is_some_and(|first| now.saturating_duration_since(*first) >= window)
        {
            self.fps_samples.pop_front();
        }
    }

    pub(crate) fn measured_fps(&self) -> Option<f64> {
        let now = Instant::now();
        if let (Some(first), Some(last)) = (self.fps_samples.front(), self.fps_samples.back()) {
            if now.saturating_duration_since(*last) < Duration::from_millis(1500) {
                let span = last.saturating_duration_since(*first);
                if span >= Duration::from_millis(400) && self.fps_samples.len() >= 2 {
                    let fps = (self.fps_samples.len() - 1) as f64 / span.as_secs_f64();
                    return Some(fps);
                }
            }
        }
        None
    }

    pub(crate) fn cadence_label(&self) -> String {
        self.measured_fps()
            .map(|fps| format!("{fps:.1} FPS · Metal 3D"))
            .unwrap_or_else(|| "Metal 3D".into())
    }
}

fn mat4_from_pos_quat(pos: [f32; 3], quat: [f32; 4]) -> [f32; 16] {
    let len_sq = quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
    let (x, y, z, w) = if len_sq > 1e-12 {
        let inv = len_sq.sqrt().recip();
        (quat[0] * inv, quat[1] * inv, quat[2] * inv, quat[3] * inv)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy + wz),
        2.0 * (xz - wy),
        0.0,
        2.0 * (xy - wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz + wx),
        0.0,
        2.0 * (xz + wy),
        2.0 * (yz - wx),
        1.0 - 2.0 * (xx + yy),
        0.0,
        pos[0],
        pos[1],
        pos[2],
        1.0,
    ]
}

fn quat_from_yaw(yaw: f32) -> [f32; 4] {
    let half = yaw * 0.5;
    [0.0, 0.0, half.sin(), half.cos()]
}

fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]
}

/// Converts a Z-up `(eye, target)` camera pair to `RobotView`'s `(yaw, pitch, distance)`.
fn look_at_to_orbit(eye: [f32; 3], target: [f32; 3]) -> (f32, f32, f32) {
    let dx = target[0] - eye[0];
    let dy = target[1] - eye[1];
    let dz = target[2] - eye[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.15);
    let fx = dx / dist;
    let fy = dy / dist;
    let fz = (dz / dist).clamp(-0.992, 0.992);
    let pitch = fz.asin();
    let yaw = fx.atan2(fy);
    (yaw, pitch, dist)
}

fn orbit_to_eye_z_up(target: [f32; 3], yaw: f32, pitch: f32, dist: f32) -> [f32; 3] {
    let cp = pitch.cos();
    let fx = yaw.sin() * cp;
    let fy = yaw.cos() * cp;
    let fz = pitch.sin();
    [
        target[0] - fx * dist,
        target[1] - fy * dist,
        target[2] - fz * dist,
    ]
}

fn unit_box_mesh() -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    // 6 faces x 4 vertices with sharp face normals in [-0.5, +0.5]^3.
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        // +Z top
        (
            [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]],
            [0.0, 0.0, 1.0],
        ),
        // -Z bottom
        (
            [[-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, -0.5], [-0.5, -0.5, -0.5]],
            [0.0, 0.0, -1.0],
        ),
        // +X right
        (
            [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]],
            [1.0, 0.0, 0.0],
        ),
        // -X left
        (
            [[-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]],
            [-1.0, 0.0, 0.0],
        ),
        // +Y front
        (
            [[0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [0.0, 1.0, 0.0],
        ),
        // -Y back
        (
            [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]],
            [0.0, -1.0, 0.0],
        ),
    ];
    let mut positions = Vec::with_capacity(24 * 3);
    let mut normals = Vec::with_capacity(24 * 3);
    let mut indices = Vec::with_capacity(36);
    for (fi, (corners, nrm)) in faces.iter().enumerate() {
        let base = (fi * 4) as u32;
        for c in corners {
            positions.extend_from_slice(c);
            normals.extend_from_slice(nrm);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (positions, normals, indices)
}

/// Splits a `NexusEnvMesh` into per-color normalized `[-0.5, +0.5]^3` GPU sub-meshes so
/// multi-material procedural and `.glb`/`.gltf` assets (hardcover books with cream pages & gold
/// foil, plush toys with cream muzzles & glossy eyes, sneakers, cans) render with true per-part colors.
fn build_normalized_env_mesh_parts(
    mesh: &NexusEnvMesh,
) -> Vec<([u8; 3], Vec<f32>, Vec<f32>, Vec<u32>)> {
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
        return Vec::new();
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let mid_x = (lo[0] + hi[0]) * 0.5;
    let mid_y = (lo[1] + hi[1]) * 0.5;
    let base_z = lo[2];
    let inv_x = if hi[0] - lo[0] > 1e-5 { 1.0 / (hi[0] - lo[0]) } else { 1.0 };
    let inv_y = if hi[1] - lo[1] > 1e-5 { 1.0 / (hi[1] - lo[1]) } else { 1.0 };
    let inv_z = if hi[2] - lo[2] > 1e-5 { 1.0 / (hi[2] - lo[2]) } else { 1.0 };

    let norm_v = |v: [f32; 3]| -> [f32; 3] {
        [
            (v[0] - mid_x) * inv_x,
            (v[1] - mid_y) * inv_y,
            (v[2] - base_z) * inv_z - 0.5,
        ]
    };

    // Group triangles by exact RGB color while preserving order of appearance.
    let mut groups: Vec<([u8; 3], Vec<[u32; 3]>)> = Vec::new();
    let mut group_idx: HashMap<[u8; 3], usize> = HashMap::new();
    for (ti, &tri) in mesh.triangles.iter().enumerate() {
        let col = mesh.colors.get(ti).copied().unwrap_or([200, 204, 212]);
        let gi = match group_idx.get(&col) {
            Some(&i) => i,
            None => {
                let i = groups.len();
                groups.push((col, Vec::new()));
                group_idx.insert(col, i);
                i
            }
        };
        groups[gi].1.push(tri);
    }

    let n_src = mesh.vertices.len();
    let mut parts = Vec::with_capacity(groups.len());
    for (col, tris) in groups {
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut positions: Vec<f32> = Vec::new();
        let mut accum: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);

        for [i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n_src || u1 >= n_src || u2 >= n_src {
                continue;
            }
            let p0 = norm_v(mesh.vertices[u0]);
            let p1 = norm_v(mesh.vertices[u1]);
            let p2 = norm_v(mesh.vertices[u2]);
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let mut local_tri = [0u32; 3];
            for (slot, (src_i, p)) in [(i0, p0), (i1, p1), (i2, p2)].into_iter().enumerate() {
                let li = match remap.get(&src_i) {
                    Some(&v) => v,
                    None => {
                        let v = (positions.len() / 3) as u32;
                        positions.extend_from_slice(&p);
                        accum.push([0.0, 0.0, 0.0]);
                        remap.insert(src_i, v);
                        v
                    }
                };
                accum[li as usize][0] += cr[0];
                accum[li as usize][1] += cr[1];
                accum[li as usize][2] += cr[2];
                local_tri[slot] = li;
            }
            indices.extend_from_slice(&local_tri);
        }
        if indices.is_empty() {
            continue;
        }
        let mut normals = Vec::with_capacity(accum.len() * 3);
        for a in accum {
            let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if len > 1e-6 {
                normals.extend_from_slice(&[a[0] / len, a[1] / len, a[2] / len]);
            } else {
                normals.extend_from_slice(&[0.0, 0.0, 1.0]);
            }
        }
        parts.push((col, positions, normals, indices));
    }
    parts
}

fn rgb_u8_to_f4(c: [u8; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]
}

fn mesh_average_color(mesh: &NexusEnvMesh, fallback: [u8; 3]) -> [u8; 3] {
    if mesh.colors.is_empty() {
        return fallback;
    }
    let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
    for c in &mesh.colors {
        r += c[0] as u64;
        g += c[1] as u64;
        b += c[2] as u64;
    }
    let n = mesh.colors.len() as u64;
    [(r / n) as u8, (g / n) as u8, (b / n) as u8]
}

fn room_center_xy(frame: &LiveSceneFrame) -> Option<[f32; 2]> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut count = 0usize;
    for o in &frame.env.objects {
        if is_floor_support_object(o, frame.floor_z) || is_architectural_wall(o) {
            continue;
        }
        let x = o.position_m[0] as f32;
        let y = o.position_m[1] as f32;
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some([
            ((min_x + max_x) * 0.5).clamp(-2.0, 2.0),
            ((min_y + max_y) * 0.5).clamp(-2.0, 2.0),
        ])
    }
}

fn preset_eye_and_target(frame: &LiveSceneFrame, win: SimViewWindow) -> ([f32; 3], [f32; 3]) {
    let is_g1 = frame.robot.eq_ignore_ascii_case("G1");
    let has_env_objects = frame
        .env
        .objects
        .iter()
        .any(|o| !is_floor_support_object(o, frame.floor_z));
    let [bx, by, bz] = frame.base_pos;
    let local_to_world = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        let r = quat_rotate(frame.base_quat, [lx, ly, lz]);
        [bx + r[0], by + r[1], bz + r[2]]
    };

    match win {
        SimViewWindow::Operator => {
            if is_g1 {
                (
                    [bx + 1.55, by + 1.20, bz + 0.47],
                    [bx + 0.05, by, bz - 0.10],
                )
            } else if has_env_objects {
                // Stable room-anchored target with gentle robot tracking (zero yaw-swing and
                // zero vertical wheel-bounce jitter) so walls, furniture, and cubes stay rock-solid.
                let [rx, ry] = room_center_xy(frame).unwrap_or([bx, by]);
                let tx = rx * 0.65 + bx * 0.35;
                let ty = ry * 0.65 + by * 0.35;
                let tz = frame.floor_z + 0.24;
                ([tx + 1.95, ty - 1.90, frame.floor_z + 1.52], [tx, ty, tz])
            } else {
                (
                    [bx + 0.92, by + 0.88, frame.floor_z + 0.72],
                    [bx, by, frame.floor_z + 0.27],
                )
            }
        }
        SimViewWindow::TopDown => {
            let z = if is_g1 {
                3.35
            } else if has_env_objects {
                4.10
            } else {
                1.95
            };
            let [tx, ty] = if has_env_objects {
                let [rx, ry] = room_center_xy(frame).unwrap_or([bx, by]);
                [rx * 0.75 + bx * 0.25, ry * 0.75 + by * 0.25]
            } else {
                [bx + 0.12, by]
            };
            ([tx, ty - 0.10, z], [tx, ty, 0.0])
        }
        SimViewWindow::SideProfile => {
            if is_g1 {
                (
                    [bx + 0.08, by - 2.15, bz + 0.06],
                    [bx + 0.08, by, bz - 0.10],
                )
            } else {
                let y = if has_env_objects { -1.95 } else { -1.30 };
                (
                    [bx + 0.14, by + y, frame.floor_z + 0.48],
                    [bx + 0.14, by, frame.floor_z + 0.26],
                )
            }
        }
        SimViewWindow::RobotHead => {
            if is_g1 {
                (
                    local_to_world(-0.14, -0.04, 0.64),
                    local_to_world(1.10, 0.06, 0.05),
                )
            } else {
                (
                    local_to_world(-0.22, -0.06, 0.64),
                    local_to_world(0.95, 0.06, 0.24),
                )
            }
        }
    }
}

fn resolve_obj_mesh_parts<'a>(
    obj: &NexusEnvObject,
    mesh_parts: &'a HashMap<String, Vec<(u64, [u8; 3])>>,
) -> Option<&'a [(u64, [u8; 3])]> {
    if !obj.id.is_empty() {
        if let Some(parts) = mesh_parts.get(&obj.id) {
            if !parts.is_empty() {
                return Some(parts.as_slice());
            }
        }
    }
    mesh_parts
        .get(&obj.name)
        .filter(|p| !p.is_empty())
        .map(Vec::as_slice)
}

fn build_external_items(
    frame: &LiveSceneFrame,
    win: SimViewWindow,
    eye_z_up: [f32; 3],
    target_z_up: [f32; 3],
    mesh_parts: &HashMap<String, Vec<(u64, [u8; 3])>>,
    cloth_parts: &[Vec<(u64, object_library::ClothPartKind)>],
) -> Vec<ExternalItem> {
    let is_g1 = frame.robot.eq_ignore_ascii_case("G1");
    let dyn_map: HashMap<&str, ([f32; 3], [f32; 4])> = frame
        .dynamic_poses
        .iter()
        .map(|(n, p, q)| (n.as_str(), (*p, *q)))
        .collect();
    let contacted: HashSet<&str> = frame.contacted.iter().map(String::as_str).collect();
    let cloth_names: HashSet<&str> = frame
        .cloth_states
        .iter()
        .map(|c| c.name.as_str())
        .collect();

    let mut items = Vec::with_capacity(frame.env.objects.len() + frame.cloth_states.len() + 6);
    let mut has_floor = false;

    for obj in &frame.env.objects {
        if is_floor_support_object(obj, frame.floor_z) {
            has_floor = true;
            let col = parse_env_color(obj.color.as_deref());
            let floor_parts = resolve_obj_mesh_parts(obj, mesh_parts);
            let mesh_key = floor_parts.and_then(|p| p.first().map(|(k, _)| *k));
            let dz = obj.dimensions_m[2].max(0.01) as f32;
            let center = [
                obj.position_m[0] as f32,
                obj.position_m[1] as f32,
                obj.position_m[2] as f32 + dz * 0.5,
            ];
            let q = quat_from_yaw((obj.yaw_deg as f32).to_radians());
            let final_col = mesh_key
                .and_then(|_| {
                    frame
                        .env
                        .meshes
                        .get(&obj.id)
                        .or_else(|| frame.env.meshes.get(&obj.name))
                        .map(|m| mesh_average_color(m, col))
                })
                .unwrap_or(col);
            items.push(ExternalItem {
                mesh_key: mesh_key.unwrap_or(UNIT_BOX_KEY),
                transform: mat4_from_pos_quat(center, q),
                scale: [
                    obj.dimensions_m[0].max(0.01) as f32,
                    obj.dimensions_m[1].max(0.01) as f32,
                    dz,
                ],
                color: rgb_u8_to_f4(final_col),
                roughness: 0.86,
                metallic: 0.02,
                cast_shadow: false,
                surface_style: 1.0,
            });
        }
    }

    if !has_floor {
        let floor_col = if is_g1 {
            [0.78, 0.81, 0.86, 1.0]
        } else {
            [0.34, 0.37, 0.42, 1.0]
        };
        items.push(ExternalItem {
            mesh_key: UNIT_BOX_KEY,
            transform: mat4_from_pos_quat([0.0, 0.0, frame.floor_z - 0.01], [0.0, 0.0, 0.0, 1.0]),
            scale: [8.0, 8.0, 0.02],
            color: floor_col,
            roughness: 0.88,
            metallic: 0.0,
            cast_shadow: false,
            surface_style: 1.0,
        });
    }

    for obj in &frame.env.objects {
        if is_floor_support_object(obj, frame.floor_z) {
            continue;
        }
        if cloth_names.contains(obj.name.as_str()) {
            continue;
        }
        if win == SimViewWindow::TopDown && obj.position_m[2] as f32 >= 1.70 {
            continue;
        }
        if win != SimViewWindow::TopDown
            && is_architectural_wall(obj)
            && segment_intersects_env_obj(eye_z_up, target_z_up, obj, 0.08)
        {
            continue;
        }

        let is_hit = contacted.contains(obj.name.as_str());
        let base_col = if is_hit && obj.name != "disturbance_block" {
            [236, 68, 62]
        } else {
            parse_env_color(obj.color.as_deref())
        };
        let live_pose = dyn_map.get(obj.name.as_str()).copied();
        let obj_parts = resolve_obj_mesh_parts(obj, mesh_parts);

        if live_pose.is_none() && obj_parts.is_none() && !obj.colliders.is_empty() {
            let cx = obj.position_m[0] as f32;
            let cy = obj.position_m[1] as f32;
            let pz = obj.position_m[2] as f32;
            let yaw = (obj.yaw_deg as f32).to_radians();
            let (sy, cy_rot) = yaw.sin_cos();
            let q = quat_from_yaw(yaw);
            for sub in &obj.colliders {
                let lx = sub.center_m[0] as f32;
                let ly = sub.center_m[1] as f32;
                let lz = sub.center_m[2] as f32;
                let wx = cx + lx * cy_rot - ly * sy;
                let wy = cy + lx * sy + ly * cy_rot;
                let wz = pz + lz;
                let sub_lower = sub.name.to_ascii_lowercase();
                let sub_col = if !is_hit && sub_lower.contains("bin_floor") {
                    [
                        ((base_col[0] as u16 * 66) / 100) as u8,
                        ((base_col[1] as u16 * 66) / 100) as u8,
                        ((base_col[2] as u16 * 66) / 100) as u8,
                    ]
                } else if !is_hit && sub_lower.contains("leg") {
                    [
                        ((base_col[0] as u16 * 84) / 100) as u8,
                        ((base_col[1] as u16 * 84) / 100) as u8,
                        ((base_col[2] as u16 * 84) / 100) as u8,
                    ]
                } else {
                    base_col
                };
                let lower_name = obj.name.to_ascii_lowercase();
                let (roughness, style) = if obj.shape == NexusObjectShape::HollowBin {
                    (0.74, 4.0)
                } else if lower_name.contains("table")
                    || lower_name.contains("desk")
                    || lower_name.contains("wood")
                    || lower_name.contains("bench")
                    || lower_name.contains("cabinet")
                    || lower_name.contains("shelf")
                {
                    (0.56, 2.0)
                } else if lower_name.contains("chair")
                    || lower_name.contains("sofa")
                    || lower_name.contains("stool")
                    || lower_name.contains("couch")
                {
                    (0.76, 4.0)
                } else {
                    (0.56, 0.0)
                };
                items.push(ExternalItem {
                    mesh_key: UNIT_BOX_KEY,
                    transform: mat4_from_pos_quat([wx, wy, wz], q),
                    scale: [
                        sub.size_m[0].max(0.005) as f32,
                        sub.size_m[1].max(0.005) as f32,
                        sub.size_m[2].max(0.005) as f32,
                    ],
                    color: rgb_u8_to_f4(sub_col),
                    roughness,
                    metallic: 0.03,
                    cast_shadow: true,
                    surface_style: style,
                });
            }
            continue;
        }

        let (center, q) = if let Some((p, q)) = live_pose {
            (p, q)
        } else {
            let dz = obj.dimensions_m[2].max(0.0004) as f32;
            (
                [
                    obj.position_m[0] as f32,
                    obj.position_m[1] as f32,
                    obj.position_m[2] as f32 + dz * 0.5,
                ],
                quat_from_yaw((obj.yaw_deg as f32).to_radians()),
            )
        };
        let final_col = if is_hit && obj.name != "disturbance_block" {
            base_col
        } else if obj_parts.is_some() && obj.color.is_none() {
            frame
                .env
                .meshes
                .get(&obj.id)
                .or_else(|| frame.env.meshes.get(&obj.name))
                .map(|m| mesh_average_color(m, base_col))
                .unwrap_or(base_col)
        } else {
            base_col
        };
        let is_wall = is_architectural_wall(obj);
        let lower_name = obj.name.to_ascii_lowercase();
        let asset_lower = obj
            .asset_id
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let (roughness, metallic, cast_shadow, surface_style) =
            if matches!(asset_lower.as_str(), "soda_can" | "snack_tin") {
                (0.24, 0.55, true, 0.0)
            } else if matches!(
                asset_lower.as_str(),
                "water_bottle"
                    | "ceramic_mug"
                    | "bowl"
                    | "apple"
                    | "pet_ball"
                    | "rubiks_cube"
                    | "marker_pen"
                    | "plastic_fork"
                    | "plastic_bag"
            ) {
                (0.22, 0.06, true, 0.0)
            } else if matches!(asset_lower.as_str(), "toy_car") {
                (0.22, 0.16, true, 0.0)
            } else if matches!(asset_lower.as_str(), "chips_bag" | "snack_bar") {
                (0.28, 0.14, true, 0.0)
            } else if matches!(asset_lower.as_str(), "wrench" | "hammer") {
                (0.46, 0.08, true, 0.0)
            } else if matches!(asset_lower.as_str(), "rubber_gloves") {
                (0.58, 0.02, true, 0.0)
            } else if matches!(asset_lower.as_str(), "teddy_bear" | "plush_dog") {
                (0.92, 0.01, true, 4.0)
            } else if matches!(
                asset_lower.as_str(),
                "rolled_sock"
                    | "sneaker"
                    | "hardcover_book"
                    | "baseball_cap"
                    | "tote_bag"
                    | "sofa"
            ) || obj.shape == NexusObjectShape::Capsule
            {
                (0.80, 0.02, true, 4.0)
            } else if matches!(
                asset_lower.as_str(),
                "coffee_table" | "bookshelf" | "wooden_drawer" | "bedroom_chair"
            ) {
                (0.52, 0.04, true, 2.0)
            } else if asset_lower == "trash_can" {
                (0.42, 0.25, true, 0.0)
            } else if obj.shape == NexusObjectShape::HollowBin {
                (0.68, 0.03, true, 4.0)
            } else if obj.movable {
                (0.32, 0.06, true, 0.0)
            } else if is_wall {
                (0.92, 0.0, false, 3.0)
            } else if lower_name.contains("table")
                || lower_name.contains("desk")
                || lower_name.contains("wood")
                || lower_name.contains("bench")
                || lower_name.contains("cabinet")
                || lower_name.contains("shelf")
            {
                (0.52, 0.04, true, 2.0)
            } else if lower_name.contains("chair")
                || lower_name.contains("sofa")
                || lower_name.contains("stool")
                || lower_name.contains("couch")
            {
                (0.84, 0.02, true, 4.0)
            } else {
                (0.62, 0.04, true, 0.0)
            };
        let xform = mat4_from_pos_quat(center, q);
        let obj_scale = [
            obj.dimensions_m[0].max(0.005) as f32,
            obj.dimensions_m[1].max(0.005) as f32,
            obj.dimensions_m[2].max(0.0004) as f32,
        ];
        if let Some(parts) = obj_parts {
            for &(sub_key, sub_col) in parts {
                let part_col = if is_hit && obj.name != "disturbance_block" {
                    [236, 68, 62]
                } else {
                    sub_col
                };
                let (part_rough, part_metal, part_style) = if matches!(
                    asset_lower.as_str(),
                    "teddy_bear" | "plush_dog"
                ) {
                    if sub_col[0] < 45 && sub_col[1] < 45 && sub_col[2] < 45 {
                        (0.14, 0.12, 0.0)
                    } else if sub_col[0] > 195 && sub_col[1] < 70 {
                        (0.34, 0.10, 0.0)
                    } else if sub_col[0] > 210 && sub_col[1] > 170 && sub_col[2] < 95 {
                        (0.24, 0.78, 0.0)
                    } else {
                        (0.92, 0.01, 4.0)
                    }
                } else if asset_lower == "hardcover_book" {
                    if sub_col[0] > 200 && sub_col[1] > 160 && sub_col[2] < 100 {
                        (0.24, 0.74, 0.0)
                    } else if sub_col[0] > 210 && sub_col[1] > 200 && sub_col[2] > 175 {
                        (0.90, 0.0, 0.0)
                    } else {
                        (0.76, 0.02, 4.0)
                    }
                } else if matches!(asset_lower.as_str(), "wrench" | "hammer") {
                    let is_steel = sub_col[0] > 145
                        && (sub_col[0] as i16 - sub_col[2] as i16).abs() < 28
                        && (sub_col[0] as i16 - sub_col[1] as i16).abs() < 20;
                    if is_steel {
                        (0.22, 0.84, 0.0)
                    } else {
                        (0.54, 0.04, 0.0)
                    }
                } else if asset_lower == "toy_car" {
                    if sub_col[0] < 40 && sub_col[1] < 40 && sub_col[2] < 40 {
                        (0.86, 0.02, 0.0)
                    } else if sub_col[2] > 220 && sub_col[0] < 180 {
                        (0.10, 0.12, 0.0)
                    } else if sub_col[0] > 195 && sub_col[1] > 200 && sub_col[2] > 210 {
                        (0.20, 0.84, 0.0)
                    } else {
                        (0.22, 0.16, 0.0)
                    }
                } else if matches!(asset_lower.as_str(), "chips_bag" | "snack_bar")
                    && sub_col[0] > 200
                    && sub_col[1] > 205
                    && sub_col[2] > 215
                {
                    (0.20, 0.80, 0.0)
                } else if asset_lower == "wooden_drawer"
                    && sub_col[0] > 205
                    && sub_col[1] > 165
                    && sub_col[2] < 95
                {
                    (0.24, 0.78, 0.0)
                } else if asset_lower == "bedroom_chair"
                    && sub_col[0] > 210
                    && sub_col[1] > 200
                    && sub_col[2] > 190
                {
                    (0.86, 0.01, 4.0)
                } else if asset_lower == "sofa"
                    && sub_col[0] < 115
                    && sub_col[1] < 85
                    && sub_col[2] < 60
                {
                    (0.50, 0.04, 2.0)
                } else if matches!(
                    asset_lower.as_str(),
                    "soda_can" | "snack_tin" | "trash_can"
                ) && sub_col[0] > 170
                    && sub_col[1] > 175
                    && sub_col[2] > 180
                {
                    (0.20, 0.82, 0.0)
                } else {
                    (roughness, metallic, surface_style)
                };
                items.push(ExternalItem {
                    mesh_key: sub_key,
                    transform: xform,
                    scale: obj_scale,
                    color: rgb_u8_to_f4(part_col),
                    roughness: part_rough,
                    metallic: part_metal,
                    cast_shadow,
                    surface_style: part_style,
                });
            }
        } else {
            items.push(ExternalItem {
                mesh_key: UNIT_BOX_KEY,
                transform: xform,
                scale: obj_scale,
                color: rgb_u8_to_f4(final_col),
                roughness,
                metallic,
                cast_shadow,
                surface_style,
            });
        }
    }

    // Live articulated deformable SoftCloth garments skinned as multi-part 2-level Loop-subdivided
    // woven cotton jersey meshes (BodyFront + heather BodyBack + darker RibbedTrim + cream ChestAccent).
    for (ci, cloth) in frame.cloth_states.iter().enumerate() {
        let is_hit = contacted.contains(cloth.name.as_str());
        let raw_col = if is_hit {
            [236, 68, 62]
        } else {
            frame
                .env
                .objects
                .iter()
                .find(|o| o.name == cloth.name)
                .map(|o| parse_env_color(o.color.as_deref()))
                .unwrap_or([232, 236, 244])
        };
        let blend = |a: [u8; 3], b: [u8; 3], w_a: f32| -> [u8; 3] {
            let w_b = 1.0 - w_a;
            [
                (a[0] as f32 * w_a + b[0] as f32 * w_b).clamp(0.0, 255.0) as u8,
                (a[1] as f32 * w_a + b[1] as f32 * w_b).clamp(0.0, 255.0) as u8,
                (a[2] as f32 * w_a + b[2] as f32 * w_b).clamp(0.0, 255.0) as u8,
            ]
        };
        let scale_rgb = |a: [u8; 3], s: f32| -> [u8; 3] {
            [
                (a[0] as f32 * s).clamp(0.0, 255.0) as u8,
                (a[1] as f32 * s).clamp(0.0, 255.0) as u8,
                (a[2] as f32 * s).clamp(0.0, 255.0) as u8,
            ]
        };
        if let Some(parts) = cloth_parts.get(ci) {
            for &(mesh_key, kind) in parts {
                let part_col = if is_hit {
                    raw_col
                } else {
                    match kind {
                        object_library::ClothPartKind::BodyFront => {
                            blend(raw_col, [242, 238, 230], 0.88)
                        }
                        object_library::ClothPartKind::BodyBack => {
                            blend(raw_col, [235, 233, 228], 0.68)
                        }
                        object_library::ClothPartKind::RibbedTrim => scale_rgb(raw_col, 0.72),
                        object_library::ClothPartKind::ChestAccent => [248, 245, 238],
                    }
                };
                items.push(ExternalItem {
                    mesh_key,
                    transform: mat4_from_pos_quat([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    scale: [1.0, 1.0, 1.0],
                    color: rgb_u8_to_f4(part_col),
                    roughness: 0.96,
                    metallic: 0.0,
                    cast_shadow: true,
                    surface_style: 5.0,
                });
            }
        }
    }

    items
}

fn ensure_env_meshes_uploaded(
    cx: &mut Cx,
    viewer: &mut RobotView,
    state: &mut LiveGpuState,
    frame: &LiveSceneFrame,
) {
    if state.uploaded_env_id == Some(frame.env_id) {
        return;
    }
    viewer.clear_external(cx);
    state.mesh_parts.clear();
    let (pos, nrm, idx) = unit_box_mesh();
    viewer.upsert_external_mesh(cx, UNIT_BOX_KEY, &pos, &nrm, &idx);
    let mut next_key = CUSTOM_MESH_BASE_KEY;
    for (name, mesh) in &frame.env.meshes {
        let built = build_normalized_env_mesh_parts(mesh);
        if !built.is_empty() {
            let mut uploaded = Vec::with_capacity(built.len());
            for (part_col, m_pos, m_nrm, m_idx) in built {
                viewer.upsert_external_mesh(cx, next_key, &m_pos, &m_nrm, &m_idx);
                uploaded.push((next_key, part_col));
                next_key += 1;
            }
            state.mesh_parts.insert(name.clone(), uploaded);
        }
    }
    state.uploaded_env_id = Some(frame.env_id);
    state.last_cloth_key = None;
    state.cloth_parts.clear();
}

fn ensure_cloth_meshes_uploaded(
    cx: &mut Cx,
    viewer: &mut RobotView,
    state: &mut LiveGpuState,
    frame: &LiveSceneFrame,
) -> bool {
    if frame.cloth_states.is_empty() {
        state.cloth_parts.clear();
        return false;
    }
    let key = (frame.env_id, frame.tick, frame.cloth_states.len());
    if state.last_cloth_key == Some(key) {
        return false;
    }
    state.cloth_parts.clear();
    for (ci, cloth) in frame.cloth_states.iter().enumerate() {
        let parts = object_library::skin_draped_cloth_parts(cloth, 2);
        let mut slot = Vec::with_capacity(parts.len());
        for (pi, (kind, pos, nrm, idx)) in parts.into_iter().enumerate() {
            let mesh_key = CLOTH_MESH_BASE_KEY + (ci as u64) * 8 + (pi as u64);
            viewer.upsert_external_mesh(cx, mesh_key, &pos, &nrm, &idx);
            slot.push((mesh_key, kind));
        }
        state.cloth_parts.push(slot);
    }
    state.last_cloth_key = Some(key);
    true
}

pub(crate) fn init_studio_light(cx: &mut Cx, viewer: &mut RobotView) {
    // Elevated soft overhead indoor studio key light: keeps soft shadows directly
    // beneath the robot, table legs, chairs, and cubes without harsh horizontal glare.
    viewer.set_light_on(cx, true);
    viewer.set_light_angles(cx, 0.55, 1.06);
}

/// Applies a `LiveSceneFrame` directly to any native Metal GPU `RobotView`
/// (shared by both the main Run tab and the Dora Skill Factory / Gate RSI pane).
pub(crate) fn apply_live_scene_frame(
    cx: &mut Cx,
    viewer: &mut RobotView,
    state: &mut LiveGpuState,
    frame: &LiveSceneFrame,
    win: SimViewWindow,
) {
    ensure_env_meshes_uploaded(cx, viewer, state, frame);
    let cloth_changed = ensure_cloth_meshes_uploaded(cx, viewer, state, frame);

    let frame_key = (frame.env_id, frame.tick);
    let tick_changed = state.last_frame_key != Some(frame_key);
    // For the live external arena, preserve the user's orbit/zoom across consecutive Gate trial
    // resets (different `env_id`s sharing ARENA_ENV_ID_MASK) instead of snapping the camera.
    let cam_group_id = if (frame.env_id & ARENA_ENV_ID_MASK) == ARENA_ENV_ID_MASK {
        ARENA_ENV_ID_MASK
    } else {
        frame.env_id
    };
    let cam_key = (cam_group_id, win);
    let cam_preset_changed = state.last_camera_key != Some(cam_key);

    let (preset_eye, preset_target) = preset_eye_and_target(frame, win);
    if cam_preset_changed || (win == SimViewWindow::RobotHead && tick_changed) {
        let (yaw, pitch, dist) = look_at_to_orbit(preset_eye, preset_target);
        viewer.set_camera_target(cx, preset_target);
        viewer.set_view_angles(cx, yaw, pitch);
        viewer.set_view_distance(cx, dist);
        state.last_camera_key = Some(cam_key);
    } else if tick_changed {
        // Only track camera target when the robot actually navigates (> 30 cm displacement);
        // keep the camera 100% locked during stationary manipulation / cloth folding and mouse orbit.
        let cur = viewer.camera_target();
        let dx = preset_target[0] - cur[0];
        let dy = preset_target[1] - cur[1];
        let dz = preset_target[2] - cur[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if dist_sq > 0.09 {
            let next_target = if dist_sq > 2.25 {
                preset_target
            } else {
                let alpha = 0.12;
                [
                    cur[0] + dx * alpha,
                    cur[1] + dy * alpha,
                    cur[2] + dz * alpha,
                ]
            };
            viewer.set_camera_target(cx, next_target);
        }
    }

    let target_now = viewer.camera_target();
    let [yaw_now, pitch_now] = viewer.view_angles();
    let dist_now = viewer.view_distance();
    let eye_now = orbit_to_eye_z_up(target_now, yaw_now, pitch_now, dist_now);
    let eye_key = (
        [
            (eye_now[0] * 20.0).round() as i32,
            (eye_now[1] * 20.0).round() as i32,
            (eye_now[2] * 20.0).round() as i32,
        ],
        win,
    );
    let eye_changed = state.last_eye_key != Some(eye_key);

    if tick_changed {
        viewer.set_link_world_poses(cx, &frame.link_poses);
        state.last_frame_key = Some(frame_key);
        state.record_tick(frame.tick);
    }

    if tick_changed || cam_preset_changed || eye_changed || cloth_changed {
        let items = build_external_items(
            frame,
            win,
            eye_now,
            target_now,
            &state.mesh_parts,
            &state.cloth_parts,
        );
        viewer.set_external_items(cx, items);
        state.last_eye_key = Some(eye_key);
    }
}

impl Panel {
    /// Synchronizes the Run tab's native Metal GPU `RobotView` (`live_gpu`) — and when 2×2
    /// quad view is active, the secondary camera viewport (`live_gpu_aux`) — with either the
    /// active in-process Nexus simulation, the live `nano_sim_server` arena (ARP / Dora), or
    /// the selected Scene+Task Browser scenario's interactive 3D room preview.
    /// Returns `(has_frame, using_arena_live, active_frame)`.
    pub(crate) fn sync_live_gpu(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        win: SimViewWindow,
        aux_win: Option<SimViewWindow>,
        preview_frame: Option<Arc<LiveSceneFrame>>,
        prefer_preview: bool,
    ) -> (bool, bool, Option<Arc<LiveSceneFrame>>) {
        let viewer_ref = self.root.robot_view(cx, ids!(live_gpu));
        let aux_ref = self.root.robot_view(cx, ids!(live_gpu_aux));

        let local_frame = w.live_view.latest_scene_frame();
        let arena_entry = (!w.running_local_trial())
            .then(|| self.arena_bridge.latest_frame())
            .flatten();
        // Prefer in-process simulation while actively running; otherwise honor an explicit
        // browser scene preview when idle, or stay connected to the live Metal arena.
        let (frame_opt, using_arena) = if w.running_local_trial() {
            (local_frame.or(preview_frame), false)
        } else if self.prepared_run {
            let current = w
                .prepared_digest()
                .is_some_and(|s| w.evidence["controller_hash"] == s);
            (
                local_frame
                    .filter(|f| current && f.robot.contains(w.robot.name()))
                    .or(preview_frame),
                false,
            )
        } else if prefer_preview && preview_frame.is_some() {
            (preview_frame, false)
        } else if let Some((a_frame, last_heartbeat)) = arena_entry {
            if local_frame.is_none() || last_heartbeat.elapsed() <= Duration::from_secs(10) {
                (Some(a_frame), true)
            } else {
                (local_frame.or(preview_frame), false)
            }
        } else if preview_frame.is_some() {
            (preview_frame, false)
        } else {
            (local_frame, false)
        };

        // 1. Load or swap the full high-res URDF mesh asynchronously on robot switch.
        let wanted_robot =
            if using_arena || (!self.prepared_run && prefer_preview && frame_opt.is_some()) {
                Robot::Nano
            } else {
                w.robot
            };
        let robot_path = wanted_robot.model();
        let needs_robot = self.live_gpu_state.loaded_robot != Some(wanted_robot);
        if needs_robot
            && self.model.request(Some((
                robot_path.clone(),
                robot_path.parent().unwrap().into(),
            )))
        {
            // Drop the previous model and room together, even if the user
            // switches straight back before the mesh loader responds.
            for view in [&viewer_ref, &aux_ref] {
                view.clear_robot(cx);
                if let Some(mut viewer) = view.borrow_mut() {
                    viewer.clear_external(cx);
                }
            }
            self.live_gpu_state = LiveGpuState::default();
            self.live_gpu_aux_state = LiveGpuState::default();
        }
        if let Some(Ok(robot)) = self.model.take_ready() {
            if let Some(mut viewer) = viewer_ref.borrow_mut() {
                viewer.set_robot(cx, robot.clone());
                init_studio_light(cx, &mut viewer);
                self.live_gpu_state.loaded_robot = Some(wanted_robot);
                self.live_gpu_state.last_frame_key = None;
                self.live_gpu_state.last_camera_key = None;
            }
            if let Some(mut aux) = aux_ref.borrow_mut() {
                aux.set_robot(cx, robot);
                init_studio_light(cx, &mut aux);
                self.live_gpu_aux_state.loaded_robot = Some(wanted_robot);
                self.live_gpu_aux_state.last_frame_key = None;
                self.live_gpu_aux_state.last_camera_key = None;
            }
        } else if aux_win.is_some() && self.live_gpu_aux_state.loaded_robot != Some(wanted_robot) {
            self.model_aux.request(Some((
                robot_path.clone(),
                robot_path.parent().unwrap().into(),
            )));
            if let Some(Ok(robot)) = self.model_aux.take_ready() {
                if let Some(mut aux) = aux_ref.borrow_mut() {
                    aux.set_robot(cx, robot);
                    init_studio_light(cx, &mut aux);
                    self.live_gpu_aux_state.loaded_robot = Some(wanted_robot);
                    self.live_gpu_aux_state.last_frame_key = None;
                    self.live_gpu_aux_state.last_camera_key = None;
                }
            }
        }

        let Some(frame) =
            frame_opt.filter(|_| self.live_gpu_state.loaded_robot == Some(wanted_robot))
        else {
            if self.live_gpu_state.uploaded_env_id.is_some() {
                if let Some(mut viewer) = viewer_ref.borrow_mut() {
                    viewer.clear_external(cx);
                }
                self.live_gpu_state.uploaded_env_id = None;
                self.live_gpu_state.last_frame_key = None;
                self.live_gpu_state.last_camera_key = None;
                self.live_gpu_state.last_eye_key = None;
            }
            if self.live_gpu_aux_state.uploaded_env_id.is_some() {
                if let Some(mut aux) = aux_ref.borrow_mut() {
                    aux.clear_external(cx);
                }
                self.live_gpu_aux_state.uploaded_env_id = None;
                self.live_gpu_aux_state.last_frame_key = None;
                self.live_gpu_aux_state.last_camera_key = None;
                self.live_gpu_aux_state.last_eye_key = None;
            }
            return (false, false, None);
        };

        if let Some(mut viewer) = viewer_ref.borrow_mut() {
            apply_live_scene_frame(cx, &mut viewer, &mut self.live_gpu_state, &frame, win);
        }
        if let Some(a_win) = aux_win {
            if let Some(mut aux) = aux_ref.borrow_mut() {
                apply_live_scene_frame(cx, &mut aux, &mut self.live_gpu_aux_state, &frame, a_win);
            }
        }
        (true, using_arena, Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn look_at_orbit_round_trips_eye_position() {
        let eye = [1.38, -1.24, 1.06];
        let target = [0.12, 0.0, 0.27];
        let (yaw, pitch, dist) = look_at_to_orbit(eye, target);
        let back = orbit_to_eye_z_up(target, yaw, pitch, dist);
        for k in 0..3 {
            assert!(
                (back[k] - eye[k]).abs() < 1e-4,
                "axis {k}: expected {}, got {}",
                eye[k],
                back[k]
            );
        }
    }

    #[test]
    fn mat4_from_pos_quat_matches_90_deg_z_rotation() {
        let q = quat_from_yaw(std::f32::consts::FRAC_PI_2);
        let m = mat4_from_pos_quat([1.0, 2.0, 3.0], q);
        // Column 0 should be [0, 1, 0, 0] (+X -> +Y)
        assert!(m[0].abs() < 1e-5 && (m[1] - 1.0).abs() < 1e-5);
        // Column 1 should be [-1, 0, 0, 0] (+Y -> -X)
        assert!((m[4] + 1.0).abs() < 1e-5 && m[5].abs() < 1e-5);
        // Column 3 should be translation [1, 2, 3, 1]
        assert_eq!([m[12], m[13], m[14], m[15]], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn unit_box_mesh_has_24_verts_and_36_indices() {
        let (pos, nrm, idx) = unit_box_mesh();
        assert_eq!(pos.len(), 24 * 3);
        assert_eq!(nrm.len(), 24 * 3);
        assert_eq!(idx.len(), 36);
    }
}
