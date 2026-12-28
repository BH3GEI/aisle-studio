//! Real 4-slot concurrent RSI Worker Pool (`W1 :8766` .. `W4 :8769`).
//!
//! Each slot runs an isolated `dora_skill_factory` subprocess bound to its own
//! `nano_sim_server` port (`8766..8769`), auto-spawning an auxiliary `nano_sim_server`
//! on demand if that slot's port is offline, streaming stdout/stderr, polling real
//! `<exp_id>/<sid>_rsi_status.json`, and auto-dispatching multi-scenario queues.

use dorobot_studio_core::api::{
    dora_factory::{self, DoraScenarioSummary},
    rsi_experiments::{self, RsiExperimentSpec},
};
use dorobot_studio_plugin::SignalToUI;
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, Stdio},
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant},
};

pub const WORKER_PORTS: [u16; 4] = [8766, 8768, 8769, 8770];

/// Recursively collects all descendant PIDs (children before parents) using `pgrep -P`,
/// immediately sends `SIGTERM`, and follows up with `SIGKILL` after 120 ms on a background
/// thread so `dora_skill_factory -> dora run -> nano_dora_node` process trees never leave
/// orphaned nodes driving a simulation arena after the user clicks Stop.
pub fn kill_process_tree(root_pid: u32) {
    fn collect_descendants(pid: u32, out: &mut Vec<u32>) {
        let Ok(res) = std::process::Command::new("pgrep")
            .args(["-P", &pid.to_string()])
            .output()
        else {
            return;
        };
        let text = String::from_utf8_lossy(&res.stdout);
        for tok in text.split_whitespace() {
            if let Ok(child) = tok.parse::<u32>() {
                if !out.contains(&child) {
                    collect_descendants(child, out);
                    out.push(child);
                }
            }
        }
    }
    let mut pids = Vec::new();
    collect_descendants(root_pid, &mut pids);
    if !pids.contains(&root_pid) {
        pids.push(root_pid);
    }
    let pid_strs: Vec<String> = pids.iter().map(|p| p.to_string()).collect();
    let _ = std::process::Command::new("kill")
        .arg("-TERM")
        .args(&pid_strs)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        let _ = std::process::Command::new("kill")
            .arg("-KILL")
            .args(&pid_strs)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    });
}

/// Sends a best-effort non-blocking `POST /act/stop` to immediately zero wheel/arm motion.
pub fn send_arena_stop(arena_url: &str) {
    let base = arena_url.trim().trim_end_matches('/').to_owned();
    if base.is_empty() {
        return;
    }
    std::thread::spawn(move || {
        let url = format!("{base}/act/stop");
        let _ = std::process::Command::new("curl")
            .args(["-s", "--max-time", "1", "-X", "POST", &url])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    });
}

#[derive(Clone, Debug)]
pub struct QueuedRsiTask {
    pub experiment_id: String,
    pub experiment_name: String,
    pub scenario_id: String,
    pub scenario_title: String,
    pub arch_tag: String,
    pub agent_tag: String,
    pub max_rounds: usize,
    pub gate_trials: usize,
    pub extra_args: Vec<String>,
    /// Optional preferred slot (`Some(0)` for Live Sim primary `:8766`).
    pub preferred_slot: Option<usize>,
    /// Explicit MuJoCo engine flag so L2 MuJoCo skills never auto-spawn `nano_sim_server`.
    pub is_mujoco: bool,
}

#[derive(Clone, Debug)]
pub struct ActiveSlotJob {
    pub experiment_id: String,
    pub experiment_name: String,
    pub scenario_id: String,
    pub scenario_title: String,
    pub arch_tag: String,
    pub agent_tag: String,
    pub started_at: Instant,
    pub phase: String,
    pub round: usize,
    pub max_rounds: usize,
    pub trial: usize,
    pub gate_trials: usize,
    pub gate_passed_so_far: usize,
    pub message: String,
}

enum WorkerEvent {
    Log(String),
    Finished { summary: String },
}

// A stop can arrive during the health probe or between spawn and the first UI
// poll. The slot and launcher share ownership before either operation starts.
#[derive(Default)]
struct WorkerProcess {
    cancelled: bool,
    child: Option<Child>,
}

impl WorkerProcess {
    fn stop(&mut self) -> bool {
        self.cancelled = true;
        let Some(child) = self.child.as_mut() else { return false };
        if !matches!(child.try_wait(), Ok(None)) {
            return false;
        }
        #[cfg(unix)]
        {
            // Workers are spawned in their own process group, so signaling -pgid
            // terminates the whole dora/node tree before reaping without PID-reuse hazards.
            let pgid = format!("-{}", child.id());
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &pgid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let deadline = Instant::now() + Duration::from_millis(120);
            while Instant::now() < deadline {
                if !matches!(child.try_wait(), Ok(None)) {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &pgid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let _ = child.kill();
        let _ = child.wait();
        true
    }

    fn start(&mut self, cmd: &mut std::process::Command) -> std::io::Result<Option<&mut Child>> {
        if self.cancelled {
            return Ok(None);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        self.child = Some(cmd.spawn()?);
        Ok(self.child.as_mut())
    }
}

pub struct WorkerSlot {
    pub idx: usize,
    pub port: u16,
    pub arena_url: String,
    pub active: Option<ActiveSlotJob>,
    pub last_summary: String,
    pub log_lines: Vec<String>,
    process: Option<Arc<Mutex<WorkerProcess>>>,
    arena_child: Option<Child>,
    rx: Option<mpsc::Receiver<WorkerEvent>>,
}

impl Drop for WorkerSlot {
    fn drop(&mut self) {
        self.kill_job();
        if let Some(mut arena) = self.arena_child.take() {
            let _ = arena.kill();
            let _ = arena.wait();
        }
    }
}

impl WorkerSlot {
    fn new(idx: usize, port: u16) -> Self {
        Self {
            idx,
            port,
            arena_url: format!("http://127.0.0.1:{port}"),
            active: None,
            last_summary: String::new(),
            log_lines: Vec::new(),
            process: None,
            arena_child: None,
            rx: None,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active.is_some()
    }

    pub fn progress_ratio(&self) -> f64 {
        let Some(job) = self.active.as_ref() else {
            return 0.0;
        };
        let r_max = job.max_rounds.max(1) as f64;
        let r_done = job.round.saturating_sub(1) as f64;
        let in_round = match job.phase.as_str() {
            "explore" => 0.15,
            "plan" | "distill" => 0.25,
            "repair" => 0.30,
            "gate" => {
                let gt = job.gate_trials.max(1) as f64;
                0.35 + 0.60 * ((job.trial.saturating_sub(1) as f64 + 0.4) / gt).min(1.0)
            }
            "frozen" | "passed" => 1.0,
            _ => 0.1,
        };
        ((r_done + in_round) / r_max).clamp(0.05, 0.98)
    }

    pub fn elapsed_mm_ss(&self) -> String {
        let Some(job) = self.active.as_ref() else {
            return "--:--".into();
        };
        let s = job.started_at.elapsed().as_secs();
        format!("{:02}:{:02}", s / 60, s % 60)
    }

    fn kill_job(&mut self) {
        if let Some(process) = self.process.take() {
            if process.lock().unwrap_or_else(|e| e.into_inner()).stop() {
                send_arena_stop(&self.arena_url);
            }
        }
        self.rx = None;
        if let Some(job) = self.active.take() {
            self.last_summary = format!("Stopped {}", job.scenario_title);
            self.push_log(format!("[worker W{}] Stopped by user.", self.idx + 1));
        }
    }

    fn push_log(&mut self, line: String) {
        self.log_lines.push(line);
        if self.log_lines.len() > 320 {
            let drain = self.log_lines.len() - 320;
            self.log_lines.drain(0..drain);
        }
    }

    fn poll_status_file(&mut self, aisle_root: &Path) {
        let Some(job) = self.active.as_mut() else {
            return;
        };
        let exp_status = rsi_experiments::experiments_root(aisle_root)
            .join(&job.experiment_id)
            .join(format!("{}_rsi_status.json", job.scenario_id));
        let legacy_status = dora_factory::user_factory_dir_in(aisle_root)
            .join("runs")
            .join(format!("{}_rsi_status.json", job.scenario_id));
        let path = if exp_status.is_file() {
            exp_status
        } else if legacy_status.is_file() {
            legacy_status
        } else {
            return;
        };
        let Ok(raw) = fs::read_to_string(&path) else {
            return;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return;
        };
        if let Some(p) = v["phase"].as_str() {
            job.phase = p.to_owned();
        }
        if let Some(r) = v["round"].as_u64() {
            job.round = r as usize;
        }
        if let Some(mr) = v["max_rounds"].as_u64() {
            job.max_rounds = mr as usize;
        }
        if let Some(t) = v["trial"].as_u64() {
            job.trial = t as usize;
        }
        if let Some(gt) = v["gate_trials"].as_u64() {
            job.gate_trials = gt as usize;
        }
        if let Some(gp) = v["gate_passed_so_far"]
            .as_u64()
            .or_else(|| v["gate_passed_count"].as_u64())
        {
            job.gate_passed_so_far = gp as usize;
        }
        if let Some(m) = v["message"].as_str() {
            job.message = m.to_owned();
        }
    }
}

pub struct RsiWorkerPool {
    pub slots: [WorkerSlot; 4],
    pub queue: VecDeque<QueuedRsiTask>,
    max_concurrent: usize,
    last_status_poll: Option<Instant>,
}

impl Default for RsiWorkerPool {
    fn default() -> Self {
        Self {
            slots: [
                WorkerSlot::new(0, WORKER_PORTS[0]),
                WorkerSlot::new(1, WORKER_PORTS[1]),
                WorkerSlot::new(2, WORKER_PORTS[2]),
                WorkerSlot::new(3, WORKER_PORTS[3]),
            ],
            queue: VecDeque::new(),
            max_concurrent: 4,
            last_status_poll: None,
        }
    }
}

impl Drop for RsiWorkerPool {
    fn drop(&mut self) {
        self.stop_all();
        for slot in &mut self.slots {
            if let Some(mut arena) = slot.arena_child.take() {
                let _ = arena.kill();
                let _ = arena.wait();
            }
        }
    }
}

impl RsiWorkerPool {
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_busy()).count()
    }

    pub fn is_any_running(&self) -> bool {
        self.active_count() > 0 || !self.queue.is_empty()
    }

    pub fn primary_running_scenario_id(&self) -> Option<String> {
        self.slots
            .iter()
            .find_map(|s| s.active.as_ref().map(|j| j.scenario_id.clone()))
    }

    pub fn primary_running_label(&self) -> String {
        let busy = self.active_count();
        if busy == 0 {
            return String::new();
        }
        if let Some(job) = self.slots.iter().find_map(|s| s.active.as_ref()) {
            if busy > 1 {
                format!("{} (+{} RSI)", job.scenario_title, busy - 1)
            } else {
                format!("{} · {}", job.scenario_title, job.phase)
            }
        } else {
            String::new()
        }
    }

    pub fn running_experiment_phases(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for s in &self.slots {
            if let Some(job) = &s.active {
                map.insert(job.experiment_id.clone(), job.phase.clone());
            }
        }
        map
    }

    pub fn slot_for_experiment(&self, exp_id: &str) -> Option<usize> {
        self.slots.iter().position(|s| {
            s.active
                .as_ref()
                .is_some_and(|j| j.experiment_id == exp_id)
        })
    }

    pub fn enqueue_experiment(
        &mut self,
        spec: &RsiExperimentSpec,
        catalog: &[DoraScenarioSummary],
        studio_root: &Path,
        aisle_root: &Path,
        primary_arena_url: &str,
        zh: bool,
    ) -> usize {
        let s = spec.normalized();
        self.max_concurrent = s.max_workers.clamp(1, 4);
        if !primary_arena_url.trim().is_empty() {
            self.slots[0].arena_url = primary_arena_url.trim().to_owned();
        }
        let mut queued = 0usize;
        for sid in &s.scenarios {
            let sc_opt = catalog.iter().find(|c| &c.id == sid);
            let title = sc_opt
                .map(|c| {
                    dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                        &c.id, &c.title, zh,
                    )
                })
                .unwrap_or_else(|| sid.clone());
            let extra_args =
                s.compile_extra_args(sid, sc_opt.map(|c| c.scenario_path.as_path()));
            self.queue.push_back(QueuedRsiTask {
                experiment_id: s.id.clone(),
                experiment_name: s.name.clone(),
                scenario_id: sid.clone(),
                scenario_title: title,
                arch_tag: s.architecture.to_ascii_uppercase(),
                agent_tag: format!("{} {}", s.outer_agent, s.reasoning_effort),
                max_rounds: s.max_rounds,
                gate_trials: s.gate_trials,
                extra_args,
                preferred_slot: None,
                is_mujoco: sc_opt.is_some_and(|c| c.is_mujoco()),
            });
            queued += 1;
        }
        self.dispatch_pending(studio_root, aisle_root);
        queued
    }

    /// Launches a single fast 1-trial live skill run on slot W1 (`:8766`) for `实时仿真`.
    pub fn start_live_skill_on_primary(
        &mut self,
        sc: &DoraScenarioSummary,
        studio_root: &Path,
        aisle_root: &Path,
        arena_url: &str,
        zh: bool,
    ) {
        // Stop the old job on its own endpoint before replacing that endpoint.
        self.slots[0].kill_job();
        if !arena_url.trim().is_empty() {
            self.slots[0].arena_url = arena_url.trim().to_owned();
        }
        let is_mujoco_skill = sc.is_mujoco();
        let is_l2 = sc
            .frozen
            .as_ref()
            .is_some_and(|f| f.architecture.contains("l2"));
        let student_profile: Option<&str> = std::env::var_os("HOME")
            .map(PathBuf::from)
            .and_then(|h| {
                if h.join(".octos/profiles/oasp-ms001.json").is_file() {
                    Some("oasp-ms001")
                } else if h.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() {
                    Some("oasp-ms001-qwen4")
                } else {
                    None
                }
            });
        let mut extra = Vec::new();
        let agent_tag = if is_mujoco_skill && !is_l2 {
            let script = sc
                .mujoco_runner_script()
                .unwrap_or("tools/mujoco_sim_server/bimanual_tshirt_fold_runner.py")
                .to_owned();
            extra.extend([
                "--mujoco-runner".to_owned(),
                script,
                sc.scenario_path.to_string_lossy().into_owned(),
            ]);
            "MuJoCo 3.11".to_owned()
        } else if let (true, Some(prof)) = (is_l2, student_profile) {
            extra.extend([
                "--run-student".to_owned(),
                sc.id.clone(),
                "--outer-agent".to_owned(),
                "octos".to_owned(),
                "--model".to_owned(),
                prof.to_owned(),
                "--scenario-file".to_owned(),
                sc.scenario_path.to_string_lossy().into_owned(),
                "--gate-trials".to_owned(),
                "1".to_owned(),
                "--gate-perturb-xy".to_owned(),
                "0.0".to_owned(),
                "--gate-perturb-yaw-deg".to_owned(),
                "0.0".to_owned(),
                "--no-freeze".to_owned(),
            ]);
            format!("octos {prof}")
        } else if is_l2 {
            extra.extend([
                "--l2".to_owned(),
                "--scenario".to_owned(),
                sc.id.clone(),
                "--scenario-file".to_owned(),
                sc.scenario_path.to_string_lossy().into_owned(),
                "--gate-trials".to_owned(),
                "1".to_owned(),
                "--gate-perturb-xy".to_owned(),
                "0.0".to_owned(),
                "--gate-perturb-yaw-deg".to_owned(),
                "0.0".to_owned(),
                "--no-freeze".to_owned(),
            ]);
            "live-skill".to_owned()
        } else {
            extra.extend([
                "--run-frozen".to_owned(),
                sc.id.clone(),
                "--scenario-file".to_owned(),
                sc.scenario_path.to_string_lossy().into_owned(),
                "--gate-trials".to_owned(),
                "1".to_owned(),
                "--no-freeze".to_owned(),
            ]);
            "live-skill".to_owned()
        };
        let title = dorobot_studio_core::api::skill_registry::friendly_scenario_title(
            &sc.id, &sc.title, zh,
        );
        let task = QueuedRsiTask {
            experiment_id: format!("live_{}", sc.id),
            experiment_name: title.clone(),
            scenario_id: sc.id.clone(),
            scenario_title: title,
            arch_tag: if is_mujoco_skill {
                "MuJoCo".into()
            } else if is_l2 {
                "L2".into()
            } else {
                "L1".into()
            },
            agent_tag,
            max_rounds: 1,
            gate_trials: 1,
            extra_args: extra,
            preferred_slot: Some(0),
            is_mujoco: is_mujoco_skill,
        };
        self.spawn_on_slot(0, task, studio_root, aisle_root);
    }

    pub fn stop_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.kill_job();
        }
    }

    pub fn stop_all(&mut self) {
        self.queue.clear();
        for s in &mut self.slots {
            s.kill_job();
        }
    }

    /// Drains worker stdout/stderr events, polls disk `rsi_status.json`, and dispatches
    /// queued scenarios into newly freed slots. Returns `true` if any job finished.
    pub fn poll(&mut self, studio_root: &Path, aisle_root: &Path) -> bool {
        let mut any_finished = false;
        let should_poll_disk = self
            .last_status_poll
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(400));
        if should_poll_disk {
            self.last_status_poll = Some(Instant::now());
        }

        for slot in &mut self.slots {
            let mut finished_msg: Option<String> = None;
            if let Some(rx) = slot.rx.take() {
                let mut keep = true;
                while let Ok(ev) = rx.try_recv() {
                    match ev {
                        WorkerEvent::Log(line) => slot.push_log(line),
                        WorkerEvent::Finished { summary } => {
                            finished_msg = Some(summary);
                            keep = false;
                        }
                    }
                }
                if keep {
                    slot.rx = Some(rx);
                }
            }
            if let Some(summary) = finished_msg {
                slot.active = None;
                slot.process = None;
                slot.last_summary = summary.clone();
                slot.push_log(format!("[worker W{}] {summary}", slot.idx + 1));
                any_finished = true;
            } else if should_poll_disk && slot.is_busy() {
                slot.poll_status_file(aisle_root);
            }
        }

        if !self.queue.is_empty() {
            self.dispatch_pending(studio_root, aisle_root);
        }
        any_finished
    }

    fn dispatch_pending(&mut self, studio_root: &Path, aisle_root: &Path) {
        while self.active_count() < self.max_concurrent {
            let Some(next) = self.queue.front() else {
                break;
            };
            if next.is_mujoco
                && self
                    .slots
                    .iter()
                    .any(|s| s.is_busy() && s.arena_url == dora_factory::mujoco_arena_url())
            {
                break;
            }
            let target_slot = if let Some(pref) = next.preferred_slot {
                if pref < self.slots.len() && !self.slots[pref].is_busy() {
                    Some(pref)
                } else {
                    None
                }
            } else {
                self.slots.iter().position(|s| !s.is_busy())
            };
            let Some(idx) = target_slot else {
                break;
            };
            let task = self.queue.pop_front().unwrap();
            self.spawn_on_slot(idx, task, studio_root, aisle_root);
        }
    }

    fn spawn_on_slot(
        &mut self,
        slot_idx: usize,
        task: QueuedRsiTask,
        studio_root: &Path,
        aisle_root: &Path,
    ) {
        let slot = &mut self.slots[slot_idx];
        let is_mujoco_runner = task
            .extra_args
            .first()
            .is_some_and(|s| s == "--mujoco-runner");
        let is_mujoco = task.is_mujoco || is_mujoco_runner;
        // Route MuJoCo jobs exclusively to the dedicated MuJoCo arena and restore
        // Nexus slots to their dedicated WORKER_PORTS so L2 MuJoCo never hits Nexus.
        let arena_url = if is_mujoco {
            dora_factory::mujoco_arena_url()
        } else if slot.arena_url == dora_factory::mujoco_arena_url() {
            format!("http://127.0.0.1:{}", slot.port)
        } else {
            slot.arena_url.clone()
        };
        slot.arena_url = arena_url.clone();

        // Reap any previously exited arena child before potentially spawning a new one.
        if let Some(prev) = slot.arena_child.as_mut() {
            if !matches!(prev.try_wait(), Ok(None)) {
                slot.arena_child = None;
            }
        }

        // Ensure this slot's physics arena port is online (auto-start MuJoCo or Nexus server on demand).
        if is_mujoco {
            crate::run_gpu::ensure_mujoco_server_running(&arena_url);
        } else if dora_factory::probe_nexus_arena_health(&arena_url).is_err() {
            if let Ok(mut cmd) = dora_factory::build_start_arena_command(studio_root, &arena_url) {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
                if let Ok(arena_proc) = cmd.spawn() {
                    slot.push_log(format!(
                        "[worker W{}] Auto-started nano_sim_server at {arena_url}",
                        slot_idx + 1
                    ));
                    slot.arena_child = Some(arena_proc);
                }
            }
        }

        slot.log_lines.clear();
        slot.push_log(format!(
            "[worker W{}] Launching {} ({}) on {arena_url}",
            slot_idx + 1,
            task.experiment_name,
            task.scenario_id
        ));
        slot.active = Some(ActiveSlotJob {
            experiment_id: task.experiment_id.clone(),
            experiment_name: task.experiment_name.clone(),
            scenario_id: task.scenario_id.clone(),
            scenario_title: task.scenario_title.clone(),
            arch_tag: task.arch_tag.clone(),
            agent_tag: task.agent_tag.clone(),
            started_at: Instant::now(),
            phase: "starting".into(),
            round: 1,
            max_rounds: task.max_rounds,
            trial: 0,
            gate_trials: task.gate_trials,
            gate_passed_so_far: 0,
            message: format!("Starting on {arena_url} ..."),
        });

        let (tx, rx) = mpsc::channel();
        slot.rx = Some(rx);
        let studio_root_owned = studio_root.to_path_buf();
        let aisle_root_owned = aisle_root.to_path_buf();
        let extra = task.extra_args;
        let process = Arc::new(Mutex::new(WorkerProcess::default()));
        slot.process = Some(Arc::clone(&process));
        std::thread::spawn(move || {
            // Wait up to 8s for the matching physics engine (MuJoCo vs Nexus) on this slot's port.
            let mut engine_ready = false;
            for _ in 0..32 {
                if process.lock().unwrap_or_else(|e| e.into_inner()).cancelled {
                    return;
                }
                let ok = if is_mujoco {
                    dora_factory::probe_mujoco_arena_health(&arena_url).is_ok()
                } else {
                    dora_factory::probe_nexus_arena_health(&arena_url).is_ok()
                };
                if ok {
                    engine_ready = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            if !engine_ready {
                let expected = if is_mujoco { "MuJoCo" } else { "Nexus 3D" };
                let _ = tx.send(WorkerEvent::Finished {
                    summary: format!("{expected} simulator unavailable at {arena_url}"),
                });
                SignalToUI::set_ui_signal();
                return;
            }
            let mut cmd = if is_mujoco_runner {
                let home = std::env::var("HOME").unwrap_or_default();
                let mut py_cands = Vec::new();
                if let Ok(p) = std::env::var("DOROBOT_MUJOCO_PYTHON") {
                    py_cands.push(PathBuf::from(p));
                }
                py_cands.push(
                    PathBuf::from(&home)
                        .join("home/dorobot/dorobot-nexus/mujoco-stack/venv/bin/python"),
                );
                py_cands.push(
                    PathBuf::from(&home).join("home/dorobot-nexus/mujoco-stack/venv/bin/python"),
                );
                py_cands.push(PathBuf::from("python3"));
                let py = py_cands
                    .into_iter()
                    .find(|p| p.to_string_lossy() == "python3" || p.is_file())
                    .unwrap_or_else(|| PathBuf::from("python3"));
                let rel_script = extra
                    .get(1)
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("tools/mujoco_sim_server/bimanual_tshirt_fold_runner.py");
                let mut runner_cands = vec![
                    PathBuf::from(rel_script),
                    studio_root_owned.join(rel_script),
                    PathBuf::from(&home).join("home/dorobot/aisle-studio").join(rel_script),
                ];
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
                        runner_cands.push(contents.join("Resources/studio").join(rel_script));
                    }
                }
                let runner = runner_cands
                    .into_iter()
                    .find(|p| p.is_file())
                    .unwrap_or_else(|| studio_root_owned.join(rel_script));
                let mut c = std::process::Command::new(py);
                c.arg(runner)
                    .arg("--arena")
                    .arg(&arena_url)
                    .arg("--realtime")
                    .arg("--publish-run")
                    .arg(&aisle_root_owned);
                if let Some(sc_path) = extra.get(2).filter(|s| !s.is_empty()) {
                    c.arg("--scenario").arg(sc_path);
                }
                c.stdout(Stdio::piped()).stderr(Stdio::piped());
                c
            } else {
                let arg_refs: Vec<&str> = extra.iter().map(String::as_str).collect();
                dora_factory::build_orchestrate_command(&studio_root_owned, &arena_url, &arg_refs)
            };
            let streams = {
                let mut guard = process.lock().unwrap_or_else(|e| e.into_inner());
                guard.start(&mut cmd).map(|child| {
                    child.map(|c| (c.stdout.take(), c.stderr.take()))
                })
            };
            match streams {
                Ok(None) => return,
                Ok(Some((stdout, stderr))) => {
                    let tx_out = tx.clone();
                    let t_out = std::thread::spawn(move || {
                        if let Some(out) = stdout {
                            for line in BufReader::new(out).lines().map_while(Result::ok) {
                                let _ = tx_out.send(WorkerEvent::Log(line));
                                SignalToUI::set_ui_signal();
                            }
                        }
                    });
                    let tx_err = tx.clone();
                    let t_err = std::thread::spawn(move || {
                        if let Some(err) = stderr {
                            for line in BufReader::new(err).lines().map_while(Result::ok) {
                                let _ = tx_err.send(WorkerEvent::Log(line));
                                SignalToUI::set_ui_signal();
                            }
                        }
                    });
                    let status = loop {
                        {
                            let mut guard = process.lock().unwrap_or_else(|e| e.into_inner());
                            let Some(child) = guard.child.as_mut() else { return };
                            match child.try_wait() {
                                Ok(Some(st)) => break Ok(st),
                                Ok(None) => {}
                                Err(e) => break Err(e),
                            }
                        }
                        std::thread::sleep(Duration::from_millis(120));
                    };
                    let _ = t_out.join();
                    let _ = t_err.join();
                    let summary = match status {
                        Ok(st) if st.success() => "Completed · Gate passed".into(),
                        Ok(st) => format!("Finished with exit code {}", st.code().unwrap_or(1)),
                        Err(e) => format!("Wait error: {e}"),
                    };
                    let _ = tx.send(WorkerEvent::Finished { summary });
                    SignalToUI::set_ui_signal();
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Finished {
                        summary: format!("Spawn failed: {e}"),
                    });
                    SignalToUI::set_ui_signal();
                }
            }
        });
    }
}

#[cfg(test)]
mod worker_tests {
    use super::*;

    #[test]
    fn stop_before_spawn_prevents_late_launch() {
        let mut process = WorkerProcess::default();
        assert!(!process.stop());
        let mut cmd = std::process::Command::new("must-not-be-started");
        assert!(process.start(&mut cmd).unwrap().is_none());
        assert!(process.child.is_none());
    }
}
