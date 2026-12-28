//! One local execution path for the experiment pane, evidence reruns and control bus.
//! The batch file is the durable job record. Only a registered worker may claim a row.
use super::aisle::{bound_task_file, Robot};
use dorobot_nexus_native::{
    run_native_simulation, sample_trial_layout, sha256_file, NativeSimRequest, SimCancel,
};
use makepad_widgets::SignalToUI;
use serde_json::{json, Value};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::{SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn read(p: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(p).map_err(err)?).map_err(err)
}

fn write(p: &Path, doc: &Value) -> Result<()> {
    let tmp = p.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(doc).map_err(err)?).map_err(err)?;
    fs::rename(tmp, p).map_err(err)
}

static LAST_STAMP: Mutex<u128> = Mutex::new(0);

pub(super) fn stamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut last = LAST_STAMP.lock().unwrap_or_else(|e| e.into_inner());
    let next = now.max(last.saturating_add(1));
    *last = next;
    next.to_string()
}

pub fn controller_file(batch: &Path) -> PathBuf {
    let native = batch.join("controller.json");
    if native.is_file() {
        native
    } else {
        batch.join("controller/controller.json")
    }
}

/// Only an unbound controller may run without a scene. Check the contents
/// even for copies saved beside a prepared or archived controller.
pub fn bound_task_source(root: &Path, controller: &Path) -> Result<Option<PathBuf>> {
    let beside = controller.with_file_name("bound-task.json");
    let doc = read(controller)?;
    let Some(sha) = doc["bound_task_sha256"].as_str() else {
        return Ok(beside.is_file().then_some(beside));
    };
    if beside.is_file() && sha256_file(&beside).map_err(err)? == sha {
        return Ok(Some(beside));
    }
    bound_task_file(root, sha).map(Some)
        .ok_or_else(|| "The scene task bound to this controller is missing or changed. Prepare it again in Task.".into())
}

fn robot(controller: &Value) -> Result<Robot> {
    let kind = controller["kind"].as_str().unwrap_or("");
    if kind.starts_with("dora")
        || controller["spec_skill"]["package"]["kind"]
            .as_str()
            .is_some_and(|k| k.starts_with("dora"))
    {
        return Err(
            "Dora skill packages run through Run -> Live / Dora Factory, not local Nexus batches."
                .into(),
        );
    }
    let supported_kind = matches!(kind, "table-transfer" | "visual-approach")
        || (controller["joint"].as_str().is_some_and(|s| !s.trim().is_empty())
            && controller["delta_rad"].as_f64().is_some_and(f64::is_finite));
    if !supported_kind {
        return Err(
            "This controller cannot run in a local Nexus batch (missing native joint or task recipe)."
                .into(),
        );
    }
    match controller["robot"].as_str() {
        Some("Nano") => Ok(Robot::Nano),
        Some("G1") => Ok(Robot::G1),
        _ => Err("Choose a prepared Nano or G1 controller".into()),
    }
}

pub fn validate_controller(controller: &Path) -> Result<Robot> {
    robot(&read(controller)?)
}

pub fn seeds(cfg: &Value) -> Result<Vec<u64>> {
    let count = cfg["repeat_count"]
        .as_u64()
        .filter(|n| (1..=10000).contains(n))
        .ok_or("Enter 1–10000 repetitions")?;
    let base = cfg["base_seed"].as_u64().unwrap_or(42);
    match cfg["seed_mode"].as_str().unwrap_or("sequence") {
        "explicit" => cfg["seeds"]
            .as_array()
            .filter(|a| a.len() == count as usize)
            .ok_or("Enter one seed per repetition")?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| "Invalid seed".to_owned()))
            .collect(),
        "identical" => Ok(vec![base; count as usize]),
        "sequence" | "sequential" => (0..count)
            .map(|i| {
                base.checked_add(i)
                    .ok_or_else(|| "Seed overflow".to_owned())
            })
            .collect(),
        _ => Err("Unknown seed mode".into()),
    }
}

pub fn preview(root: &Path, controller: &Path, cfg: &Value, seeds: &[u64]) -> Result<Vec<Value>> {
    validate_controller(controller)?;
    let task = bound_task_source(root, controller)?
        .map(|p| read(&p))
        .transpose()?;
    seeds
        .iter()
        .map(|&seed| sample_trial_layout(task.as_ref(), cfg, seed))
        .collect()
}

pub fn create(root: &Path, controller: &Path, cfg: &Value, compliant: bool) -> Result<PathBuf> {
    let ctrl_hash = sha256_file(controller).map_err(err)?;
    if cfg["controller_sha256"]
        .as_str()
        .is_some_and(|s| !s.is_empty() && s != ctrl_hash)
    {
        return Err("The prepared controller changed. Select it again in Task.".into());
    }
    let robot = robot(&read(controller)?)?;
    let task_src = bound_task_source(root, controller)?;
    let task_sha = task_src
        .as_deref()
        .map(sha256_file)
        .transpose()
        .map_err(err)?;
    let task = task_src.as_deref().map(read).transpose()?;
    let created = stamp();
    let batch_id = format!("{created}-native-batch");
    let folder = root.join("experiments").join(&batch_id);
    // Reject invalid configurations before writing any batch data.
    let mut rows = Vec::new();
    for (i, seed) in seeds(cfg)?.into_iter().enumerate() {
        let n = i + 1;
        let layout = sample_trial_layout(task.as_ref(), cfg, seed)?;
        let channel = |k: &str| {
            cfg["overrides"][n.to_string()][k]
                .as_bool()
                .or_else(|| cfg["recording"][k].as_bool())
                .unwrap_or(false)
        };
        let mut row = json!({
            "repetition": n, "run_id": format!("rep-{n:04}"), "trial_dir":format!("rep-{n:04}"),
            "seed": seed, "status": "planned",
            "robot": robot.name(), "created": created, "controller_sha256": ctrl_hash,
            "task_sha256": task_sha, "recording": {"robot_trace": channel("robot_trace"), "agent_history": channel("agent_history")},
            "sampled_values": layout["values"], "placements": layout["placements"], "reason": "",
        });
        if let Some(task) = &task {
            row["scene"] =
                json!({"id": task["scene"]["id"], "revision": task["scene"]["revision"]});
        }
        rows.push(row);
    }
    fs::create_dir_all(root.join("experiments")).map_err(err)?;
    fs::create_dir(&folder).map_err(err)?;
    fs::create_dir(folder.join("requests")).map_err(err)?;
    fs::copy(controller, folder.join("controller.json")).map_err(err)?;
    if let Some(src) = task_src {
        fs::copy(src, folder.join("bound-task.json")).map_err(err)?;
    }
    let archived = controller.with_file_name("environment.json");
    let env = if archived.is_file() {
        archived
    } else {
        root.join("nexus-env.json")
    };
    if env.is_file() {
        fs::copy(env, folder.join("nexus-env.json")).map_err(err)?;
    }
    write(
        &folder.join("batch.json"),
        &json!({
            "batch_id": batch_id, "created": created, "status": "planned", "engine": "nexus3d-native",
            "robot": robot.name(), "urdf_path": robot.model(), "fixture": if compliant {"compliant"} else {"standard"},
            "controller_sha256": ctrl_hash, "task_sha256": task_sha, "configuration": cfg, "repetitions": rows,
        }),
    )?;
    Ok(folder)
}

/// Attach the control-bus id to the scheduled row, so a restart can join
/// the authored patch to the measured result without trusting editable notes.
pub(crate) fn link_variant(
    folder: &Path,
    id: &str,
    parent: &str,
    parent_sha: &str,
    patch: &Value,
) -> Result<()> {
    let file = folder.join("batch.json");
    let mut doc = read(&file)?;
    if doc["repetitions"].as_array().map(Vec::len) != Some(1) || doc["status"] != "planned" {
        return Err("A comparison requires one planned repetition".into());
    }
    doc["repetitions"][0]["evidence_id"] = json!(id);
    doc["repetitions"][0]["parent_evidence_id"] = json!(parent);
    doc["repetitions"][0]["parent_result_sha256"] = json!(parent_sha);
    doc["repetitions"][0]["variant_patch"] = patch.clone();
    doc["parent"]["evidence_id"] = json!(parent);
    doc["parent"]["measured_result_sha256"] = json!(parent_sha);
    write(&file, &doc)
}

const OWNER: &str = "native-worker.lock";

fn acquire(folder: &Path) -> Result<fs::File> {
    let path = folder.join(OWNER);
    if folder.is_symlink() || path.is_symlink() {
        return Err("Invalid batch owner path".into());
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(err)?;
    file.try_lock()
        .map_err(|e| format!("Cannot claim this local batch: {e}"))?;
    Ok(file)
}

/// Only this scheduler creates OWNER. A closed process releases the OS lock,
/// even if it exited between Stop All and the worker's last write. Never
/// relaunch those rows on startup or touch another instance's active batch.
pub fn recover_interrupted(folder: &Path) -> Result<bool> {
    if !folder.join(OWNER).is_file() {
        return Ok(false);
    }
    let jobs = active();
    if jobs.iter().any(|a| a.folder == folder) {
        return Ok(true);
    }
    let _owner = acquire(folder)?;
    // Re-read under OWNER so we never drop recovery if another process wrote
    // progress and crashed immediately before we acquired the lock.
    let mut doc = read(&folder.join("batch.json"))?;
    if doc["engine"] != "nexus3d-native" {
        return Ok(false);
    }
    let rows = doc["repetitions"]
        .as_array()
        .ok_or("Missing batch repetitions")?;
    let changed: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, row)| {
            matches!(row["status"].as_str(), Some("running" | "planned")).then_some(i)
        })
        .collect();
    if !changed.is_empty() {
        for &i in &changed {
            let row = &mut doc["repetitions"][i];
            cancel(row);
            row["reason"] = json!("Interrupted when Studio closed. Retry to run again.");
        }
        persist(folder, &mut doc, &changed, false)?;
    }
    Ok(true)
}

struct Active {
    _owner: fs::File,
    root: PathBuf,
    folder: PathBuf,
    stopping: bool,
    current: Option<(String, Arc<SimCancel>)>,
}

// Lock only while claiming work or changing a batch record, never while simulating.
static ACTIVE: Mutex<Vec<Active>> = Mutex::new(Vec::new());

fn active() -> MutexGuard<'static, Vec<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn is_active(root: &Path) -> bool {
    active().iter().any(|a| a.root == root)
}

/// Running physics cooperatively observes SimCancel. The stop flag also prevents
/// the worker from claiming another queued row while the current one drains.
pub fn stop_all(root: &Path) -> usize {
    let mut count = 0;
    for a in active().iter_mut().filter(|a| a.root == root) {
        a.stopping = true;
        if let Some((_, token)) = &a.current {
            token.cancel();
        }
        count += 1;
    }
    count
}

pub(crate) fn trial_dir(folder: &Path, row: &Value) -> Result<PathBuf> {
    let id = row["run_id"]
        .as_str()
        .filter(|id| !id.is_empty() && *id != "." && *id != ".." && !id.contains(['/', '\\']))
        .ok_or("Invalid repetition id")?;
    let relative = match row["trial_dir"].as_str() {
        None => id.to_owned(),
        Some(rel) if rel == id || rel == format!("trials/{id}") => rel.to_owned(),
        _ => return Err("Invalid trial directory".into()),
    };
    let dir = folder.join(relative);
    if dir.is_symlink() || folder.join("trials").is_symlink() {
        return Err("Trial directory must be inside the batch".into());
    }
    Ok(dir)
}

fn persist(folder: &Path, doc: &mut Value, changed: &[usize], worker_active: bool) -> Result<()> {
    let rows = doc["repetitions"].as_array().ok_or("Missing repetitions")?;
    for &i in changed {
        let dir = trial_dir(folder, &rows[i])?;
        if rows[i]["trial_dir"].is_string() {
            fs::create_dir_all(&dir).map_err(err)?;
            write(&dir.join("manifest.json"), &rows[i])?;
        }
    }
    let any = |state: &str| rows.iter().any(|r| r["status"] == state);
    doc["status"] = json!(if any("running") || (worker_active && any("planned")) {
        "running"
    } else if any("planned") {
        "planned"
    } else if any("failed") {
        "failed"
    } else if any("cancelled") {
        "cancelled"
    } else {
        "completed"
    });
    write(&folder.join("batch.json"), doc)?;
    SignalToUI::set_ui_signal();
    Ok(())
}

fn cancel(row: &mut Value) {
    row["status"] = json!("cancelled");
    row["reason"] = json!("Cancelled by operator");
    if let Some(fields) = row.as_object_mut() {
        for k in ["task_success", "outcome", "backend"] {
            fields.remove(k);
        }
    }
}

pub fn request(root: &Path, folder: &Path, id: &str, retry: bool) -> Result<String> {
    request_with_origin(root, folder, id, retry, None)
}

pub(crate) fn request_with_origin(
    root: &Path,
    folder: &Path,
    id: &str,
    retry: bool,
    tx: Option<&str>,
) -> Result<String> {
    let mut jobs = active();
    let has_job = jobs.iter().any(|j| j.folder == folder);
    let stopping = jobs
        .iter()
        .find(|j| j.folder == folder)
        .is_some_and(|j| j.stopping);

    // Pre-validate before creating OWNER so invalid requests or cancellations of
    // unstarted batches never leave a stale native-worker.lock sentinel on disk.
    let pre = read(&folder.join("batch.json"))?;
    let pre_idx = pre["repetitions"]
        .as_array()
        .and_then(|a| a.iter().position(|r| r["run_id"] == id))
        .ok_or("Unknown trial")?;
    trial_dir(folder, &pre["repetitions"][pre_idx])?;
    if retry {
        if stopping {
            return Err("Wait for the batch to stop".into());
        }
        if !matches!(
            pre["repetitions"][pre_idx]["status"].as_str(),
            Some("cancelled" | "failed" | "stopped")
        ) {
            return Err("Only a failed or cancelled trial can be retried".into());
        }
    } else if !matches!(
        pre["repetitions"][pre_idx]["status"].as_str(),
        Some("planned" | "running")
    ) {
        return Err("Only a planned or running trial can be cancelled".into());
    }

    let owner = if !has_job && (retry || folder.join(OWNER).is_file()) {
        Some(acquire(folder)?)
    } else {
        None
    };
    let job = jobs.iter_mut().find(|j| j.folder == folder);
    let mut doc = read(&folder.join("batch.json"))?;
    let mut idx = doc["repetitions"]
        .as_array()
        .and_then(|a| a.iter().position(|r| r["run_id"] == id))
        .ok_or("Unknown trial")?;
    let batch_id = doc["batch_id"].clone();
    let row = &mut doc["repetitions"][idx];
    trial_dir(folder, row)?;
    if retry {
        if job.is_some_and(|j| j.stopping) {
            return Err("Wait for the batch to stop".into());
        }
        if !matches!(
            row["status"].as_str(),
            Some("cancelled" | "failed" | "stopped")
        ) {
            return Err("Only a failed or cancelled trial can be retried".into());
        }
        // Preserve the parent row and directory, including annotations and hashes.
        let mut child = row.clone();
        let created = stamp();
        let run_id = format!("retry-{created}");
        child["retry_of"] = json!(id);
        child["parent_run_id"] = json!(id);
        child["parent_batch_id"] = batch_id;
        child["parent_result_sha256"] = row["outcome"]["result_sha256"].clone();
        child["parent_evidence_id"] = row["evidence_id"].clone();
        child["created"] = json!(created);
        child["run_id"] = json!(run_id);
        child["trial_dir"] = if row["trial_dir"]
            .as_str()
            .is_some_and(|s| s.starts_with("trials/"))
        {
            json!(format!("trials/{run_id}"))
        } else {
            json!(run_id)
        };
        if trial_dir(folder, &child)?.exists() {
            return Err("Retry id already exists".into());
        }
        if let Some(m) = child.as_object_mut() {
            for k in [
                "evidence_id",
                "variant_patch",
                "task_success",
                "outcome",
                "backend",
                "channels",
                "sample_sha256",
                "started",
                "ended",
            ] {
                m.remove(k);
            }
        }
        child["status"] = json!("planned");
        child["reason"] = json!("Queued for retry");
        child["agent_tx_id"] = json!(tx);
        let rows = doc["repetitions"]
            .as_array_mut()
            .ok_or("Missing batch repetitions")?;
        if rows.iter().any(|r| {
            r["parent_run_id"] == id && matches!(r["status"].as_str(), Some("planned" | "running"))
        }) {
            return Err("This trial already has a pending retry".into());
        }
        idx = rows.len();
        rows.push(child);
    } else {
        match row["status"].as_str() {
            Some("planned") => cancel(row),
            Some("running") => {
                let (_, token) = job
                    .and_then(|a| a.current.as_ref())
                    .filter(|(rid, _)| rid == id)
                    .ok_or("This trial is not running in this process")?;
                if !token.cancel() {
                    return Err("The result is already being published".into());
                }
                row["reason"] = json!("Cancellation requested");
            }
            _ => return Err("Only a planned or running trial can be cancelled".into()),
        }
    }
    let worker_active = has_job || retry;
    persist(folder, &mut doc, &[idx], worker_active)?;
    if let Some(owner) = owner.filter(|_| retry) {
        launch(&mut jobs, root, folder, owner)?;
    }
    Ok(doc["repetitions"][idx]["run_id"]
        .as_str()
        .ok_or("Missing trial id")?
        .into())
}

/// Pin the controller command ID before a worker can claim its first row.
pub(crate) fn start_from_control(root: &Path, folder: &Path, tx: &str) -> Result<()> {
    let mut jobs = active();
    let owner = acquire(folder)?;
    let path = folder.join("batch.json");
    let mut doc = read(&path)?;
    for row in doc["repetitions"].as_array_mut().ok_or("No trials")? {
        if row["status"] != "planned" {
            return Err("Trial already started".into());
        }
        row["agent_tx_id"] = json!(tx);
    }
    write(&path, &doc)?;
    launch(&mut jobs, root, folder, owner)
}

pub(crate) fn record_launch(dir: &Path, tx: Option<&str>, controller: &Path) -> io::Result<()> {
    use std::io::Write;
    let doc = read(controller).map_err(io::Error::other)?;
    let sha = sha256_file(controller)?;
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dir.join("agent-history.jsonl"))?;
    writeln!(
        file,
        "{}",
        json!({"step":0, "event":"launch", "tx_id":tx, "timestamp_ns":stamp(),
        "provider":doc["provider"], "model":doc["model"], "controller_sha256":sha})
    )
}

pub fn supervise(root: &Path, folder: &Path) -> Result<()> {
    let mut jobs = active();
    if jobs.iter().any(|a| a.folder == folder) {
        return Ok(());
    }
    launch(&mut jobs, root, folder, acquire(folder)?)
}

fn launch(jobs: &mut Vec<Active>, root: &Path, folder: &Path, owner: fs::File) -> Result<()> {
    struct ActiveCleanup(PathBuf);
    impl Drop for ActiveCleanup {
        fn drop(&mut self) {
            active().retain(|a| a.folder != self.0);
            SignalToUI::set_ui_signal();
        }
    }

    let path = folder.to_owned();
    let state_dir = root.to_owned();
    std::thread::Builder::new()
        .name("aisle-native-batch".into())
        .spawn(move || {
            let _cleanup = ActiveCleanup(path.clone());
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker(&state_dir, &path)
            }));
            let failure = match outcome {
                Ok(Ok(())) => None,
                Ok(Err(why)) => Some(why),
                Err(_) => Some("Native batch worker panicked".into()),
            };
            if let Some(why) = failure {
                let mut jobs = active();
                if let Ok(mut doc) = read(&path.join("batch.json")) {
                    let mut changed = Vec::new();
                    for (i, row) in doc["repetitions"]
                        .as_array_mut()
                        .into_iter()
                        .flatten()
                        .enumerate()
                    {
                        if matches!(row["status"].as_str(), Some("running" | "planned")) {
                            row["status"] = json!("failed");
                            row["reason"] = json!(why);
                            changed.push(i);
                        }
                    }
                    let _ = persist(&path, &mut doc, &changed, false);
                }
                jobs.retain(|a| a.folder != path);
                log::error!("Native batch {} failed: {why}", path.display());
            }
        })
        .map_err(err)?;
    jobs.push(Active {
        _owner: owner,
        root: root.to_owned(),
        folder: folder.to_owned(),
        stopping: false,
        current: None,
    });
    Ok(())
}

fn worker(root: &Path, folder: &Path) -> Result<()> {
    let path = folder.join("batch.json");
    loop {
        let (mut doc, idx, stop) = {
            let mut jobs = active();
            let job = jobs
                .iter_mut()
                .find(|j| j.folder == folder)
                .ok_or("Missing native batch")?;
            job.current = None;
            let mut doc = read(&path)?;
            let rows = doc["repetitions"]
                .as_array_mut()
                .ok_or("Missing batch repetitions")?;
            let mut changed = Vec::new();
            let mut next = None;
            for (i, row) in rows
                .iter_mut()
                .enumerate()
                .filter(|(_, row)| row["status"] == "planned")
            {
                let dir = trial_dir(folder, row)?;
                let id = row["run_id"].as_str().ok_or("Missing run id")?;
                if job.stopping
                    || folder
                        .join("requests")
                        .join(format!("{id}.cancel"))
                        .exists()
                {
                    cancel(row);
                    changed.push(i);
                } else if next.is_none() {
                    let stop = Arc::new(SimCancel::default());
                    job.current = Some((id.to_owned(), stop.clone()));
                    fs::create_dir_all(dir).map_err(err)?;
                    row["status"] = json!("running");
                    next = Some((i, stop));
                    changed.push(i);
                    break;
                }
            }
            if !changed.is_empty() {
                persist(folder, &mut doc, &changed, next.is_some())?;
            }
            let Some((idx, stop)) = next else {
                jobs.retain(|j| j.folder != folder);
                return Ok(());
            };
            (doc, idx, stop)
        };
        let row = &mut doc["repetitions"][idx];
        let dir = trial_dir(folder, row)?;
        let attempt = execute(root, folder, &dir, &doc, idx, stop);
        // A cancellation or retry for another row may have arrived in the meantime.
        let _jobs = active();
        let mut latest = read(&path)?;
        let row = &mut latest["repetitions"][idx];
        if row["run_id"] != doc["repetitions"][idx]["run_id"] {
            return Err("Batch changed during execution".into());
        }
        if let Ok(layout) = read(&dir.join("sampled-layout.json")) {
            row["sampled_values"] = layout["values"].clone();
            row["placements"] = layout["placements"].clone();
            row["sample_sha256"] =
                json!(sha256_file(&dir.join("sampled-layout.json")).map_err(err)?);
        }
        let finished = attempt.is_ok();
        match attempt {
            Ok(outcome) => {
                let result_doc = read(&dir.join("result.json")).ok();
                let kind = result_doc
                    .as_ref()
                    .and_then(|r| r["kind"].as_str())
                    .unwrap_or("");
                row["status"] = json!(if outcome.task_success {
                    "completed"
                } else {
                    "failed"
                });
                row["task_success"] = json!(outcome.task_success);
                row["backend"] = json!(outcome.backend);
                let label = if outcome.task_success {
                    "Passed"
                } else {
                    "Failed"
                };
                row["reason"] = json!(if kind == "table-transfer"
                    || result_doc
                        .as_ref()
                        .is_some_and(|r| r["placed_count"].is_u64())
                {
                    let placed = result_doc
                        .as_ref()
                        .and_then(|r| r["placed_count"].as_u64())
                        .unwrap_or(outcome.measured_delta.round().max(0.0) as u64);
                    let target = result_doc
                        .as_ref()
                        .and_then(|r| r["target_count"].as_u64())
                        .unwrap_or(outcome.requested_delta.round().max(0.0) as u64);
                    format!(
                        "{label} · placed {placed}/{target} cubes ({} steps, {})",
                        outcome.steps, outcome.backend
                    )
                } else if kind == "visual-approach"
                    || result_doc
                        .as_ref()
                        .is_some_and(|r| r["final_distance_m"].is_f64())
                {
                    let dist = result_doc
                        .as_ref()
                        .and_then(|r| r["final_distance_m"].as_f64())
                        .unwrap_or(outcome.measured_delta);
                    let standoff = result_doc
                        .as_ref()
                        .and_then(|r| r["standoff_m"].as_f64())
                        .unwrap_or(outcome.requested_delta);
                    format!(
                        "{label} · distance {dist:.3} m (target {standoff:.2} m, {} steps, {})",
                        outcome.steps, outcome.backend
                    )
                } else {
                    format!(
                        "{label} · measured {:+.4} rad (err {:+.4} rad, {} steps, {})",
                        outcome.measured_delta,
                        outcome.measured_delta - outcome.requested_delta,
                        outcome.steps,
                        outcome.backend
                    )
                });
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => cancel(row),
            Err(e) => {
                row["status"] = json!("failed");
                row["reason"] = json!(e.to_string());
            }
        }
        native_trial_record(row, &dir, finished);
        persist(folder, &mut latest, &[idx], true)?;
    }
}

fn execute(
    root: &Path,
    folder: &Path,
    dir: &Path,
    doc: &Value,
    idx: usize,
    stop: Arc<SimCancel>,
) -> io::Result<dorobot_nexus_native::NativeSimOutcome> {
    let row = &doc["repetitions"][idx];
    let cfg = &doc["configuration"];
    let controller_path = controller_file(folder);
    let controller = read(&controller_path).map_err(io::Error::other)?;
    let bot = robot(&controller).map_err(io::Error::other)?;
    if doc["robot"].as_str().is_some_and(|name| name != bot.name()) {
        return Err(io::Error::other(
            "Batch robot differs from the prepared controller",
        ));
    }
    let ctrl_sha = sha256_file(&controller_path)?;
    if row["controller_sha256"]
        .as_str()
        .or_else(|| doc["controller_sha256"].as_str())
        .is_some_and(|s| !s.is_empty() && s != ctrl_sha)
    {
        return Err(io::Error::other("Batch controller changed"));
    }
    if row["recording"]["agent_history"] == true {
        record_launch(dir, row["agent_tx_id"].as_str(), &controller_path)?;
    }
    let source = bound_task_source(root, &controller_path).map_err(io::Error::other)?;
    let task_sha = source.as_deref().map(sha256_file).transpose()?;
    if row["task_sha256"]
        .as_str()
        .or_else(|| doc["task_sha256"].as_str())
        .is_some_and(|s| !s.is_empty() && Some(s) != task_sha.as_deref())
    {
        return Err(io::Error::other("Batch task changed"));
    }
    let task = source
        .as_deref()
        .map(read)
        .transpose()
        .map_err(io::Error::other)?;
    let seed = row["seed"]
        .as_u64()
        .ok_or_else(|| io::Error::other("Missing repetition seed"))?;
    let layout = sample_trial_layout(task.as_ref(), cfg, seed).map_err(io::Error::other)?;
    let layout_path = dir.join("sampled-layout.json");
    write(&layout_path, &layout).map_err(io::Error::other)?;
    let env = folder.join("nexus-env.json");
    let env = if !env.is_file() && doc["engine"] != "nexus3d-native" {
        root.join("nexus-env.json")
    } else {
        env
    };
    let cancel_path = folder.join("requests").join(format!(
        "{}.cancel",
        row["run_id"].as_str().unwrap_or_default()
    ));
    let req = NativeSimRequest {
        robot: bot.name().to_owned(),
        urdf_path: doc["urdf_path"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .unwrap_or_else(|| bot.model()),
        controller_path,
        fixture: doc["fixture"].as_str().unwrap_or("standard").to_owned(),
        out_dir: dir.to_owned(),
        bound_scene_path: task.is_some().then_some(layout_path),
        env_path: env.is_file().then_some(env),
        record_video: cfg["record_cameras"].as_bool().unwrap_or(true),
        record_fps: cfg["record_fps"].as_u64().unwrap_or(20).clamp(1, 60) as _,
        live_view: None,
        cancel: Some(stop.clone()),
        robot_trace: row["recording"]["robot_trace"] == true,
    };
    // Preserve compatibility with file-based worker cancellation requests.
    let (done, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                rx.recv_timeout(std::time::Duration::from_millis(100))
            {
                if cancel_path.exists() {
                    stop.cancel();
                    break;
                }
            }
        });
        let result = run_native_simulation(&req);
        let _ = done.send(());
        let result = result?;
        let measured = read(&dir.join("result.json")).map_err(io::Error::other)?;
        if measured["controller_hash"] != ctrl_sha
            || measured["task_success"] != result.task_success
        {
            return Err(io::Error::other("Missing or inconsistent measured result"));
        }
        Ok(result)
    })
}

/// What a finished native trial leaves in its batch row for Evidence: the measured outcome and
/// which optional recordings exist.
fn native_trial_record(row: &mut Value, trial: &Path, finished: bool) {
    let result = read(&trial.join("result.json")).ok().filter(|_| finished);
    if let Some(result) = &result {
        row["outcome"] = json!({
            "passed": result["task_success"] == true,
            "physics_ticks": result["steps"].as_u64()
                .or_else(|| result["physics_ticks"].as_u64()).or_else(|| result["scored_steps"].as_u64()),
            "result_sha256": sha256_file(&trial.join("result.json")).ok(),
        });
    } else if let Some(fields) = row.as_object_mut() {
        fields.remove("outcome");
    }
    for (key, name) in [
        ("robot_trace", "robot-trace.jsonl"),
        ("agent_history", "agent-history.jsonl"),
    ] {
        let requested = row["recording"][key] == true;
        let present = trial.join(name).is_file();
        let status = match (requested, present) {
            (false, _) => "disabled",
            (true, false) => "missing",
            (true, true) => "complete",
        };
        row["channels"][key] =
            json!({"requested": requested, "present": present, "status": status});
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reopen_recovers_abandoned_trials_without_disturbing_another_worker() {
        let root = std::env::temp_dir().join(format!("aisle-recovery-{}", stamp()));
        let batch = root.join("experiments/test");
        fs::create_dir_all(&batch).unwrap();
        let job = json!({"engine":"nexus3d-native","status":"running","repetitions":[
            {"run_id":"a","status":"completed","outcome":{"passed":true}},
            {"run_id":"b","trial_dir":"b","status":"running"},
            {"run_id":"c","trial_dir":"c","status":"planned"}
        ]});
        let file = batch.join("batch.json");
        write(&file, &job).unwrap();
        assert!(!recover_interrupted(&batch).unwrap());
        let owner = acquire(&batch).unwrap();
        let _ = recover_interrupted(&batch);
        assert_eq!(read(&file).unwrap(), job);
        assert!(request(&root, &batch, "c", false).is_err());
        drop(owner);
        assert!(recover_interrupted(&batch).unwrap());
        let restored = read(&file).unwrap();
        assert_eq!(restored["status"], "cancelled");
        assert_eq!(restored["repetitions"][0], job["repetitions"][0]);
        for id in ["b", "c"] {
            let row = read(&batch.join(id).join("manifest.json")).unwrap();
            assert_eq!(row["status"], "cancelled");
            assert!(row["outcome"].is_null());
            assert!(row["reason"].as_str().unwrap().contains("Interrupted"));
        }
        assert!(recover_interrupted(&batch).unwrap());
        assert_eq!(restored, read(&file).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_native_trial_row_says_what_was_measured_and_which_recordings_exist() {
        let trial =
            std::env::temp_dir().join(format!("aisle-native-trial-row-{}", std::process::id()));
        let _ = fs::remove_dir_all(&trial);
        fs::create_dir_all(&trial).unwrap();
        fs::write(
            trial.join("result.json"),
            r#"{"task_success":false,"steps":121}"#,
        )
        .unwrap();
        fs::write(trial.join("robot-trace.jsonl"), "{}\n").unwrap();
        let mut row = json!({"recording": {"robot_trace": true, "agent_history": true}});
        native_trial_record(&mut row, &trial, true);
        assert_eq!(row["outcome"]["passed"], false);
        assert_eq!(row["outcome"]["physics_ticks"], 121);
        assert_eq!(
            row["outcome"]["result_sha256"],
            sha256_file(&trial.join("result.json")).unwrap()
        );
        assert_eq!(
            row["channels"]["robot_trace"],
            json!({"requested": true, "present": true, "status": "complete"})
        );
        // A requested channel without its file must remain visibly missing.
        assert_eq!(
            row["channels"]["agent_history"],
            json!({"requested": true, "present": false, "status": "missing"})
        );

        // A cancelled trial has no outcome, whatever an earlier attempt left in the row.
        let mut row = json!({"recording": {"robot_trace": false, "agent_history": false}, "outcome": {"passed": true}});
        native_trial_record(&mut row, &trial, false);
        assert!(row.get("outcome").is_none());
        assert_eq!(row["channels"]["robot_trace"]["status"], "disabled");
        fs::remove_dir_all(&trial).unwrap();
    }

    #[test]
    fn cancelling_planned_row_in_unstarted_batch_keeps_planned_and_rejects_dora_skill() {
        let root = std::env::temp_dir().join(format!(
            "aisle-native-unstarted-cancel-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let batch = root.join("experiments/unstarted");
        fs::create_dir_all(&batch).unwrap();
        let job = json!({"engine":"nexus3d-native","status":"planned","repetitions":[
            {"run_id":"r1","trial_dir":"r1","status":"planned"},
            {"run_id":"r2","trial_dir":"r2","status":"planned"}
        ]});
        let file = batch.join("batch.json");
        write(&file, &job).unwrap();

        // Rejected retry must not create OWNER lock sentinel.
        assert!(request(&root, &batch, "r1", true).is_err());
        assert!(!batch.join(OWNER).exists());

        // Cancelling one planned row leaves the batch planned without OWNER lock.
        assert_eq!(request(&root, &batch, "r1", false).unwrap(), "r1");
        assert!(!batch.join(OWNER).exists());
        let after = read(&file).unwrap();
        assert_eq!(after["status"], "planned");
        assert_eq!(after["repetitions"][0]["status"], "cancelled");
        assert_eq!(after["repetitions"][1]["status"], "planned");
        // Startup recovery must not cancel the remaining planned row.
        assert!(!recover_interrupted(&batch).unwrap());
        assert_eq!(read(&file).unwrap()["repetitions"][1]["status"], "planned");

        // Monotonic stamp produces unique values under rapid calls.
        let s1 = stamp();
        let s2 = stamp();
        assert_ne!(s1, s2);

        // Dora-skill controllers are rejected upfront before creating a batch.
        let dora_ctrl = root.join("dora-ctrl.json");
        write(&dora_ctrl, &json!({"robot": "Nano", "kind": "dora-skill"})).unwrap();
        let cfg = json!({"repeat_count": 1, "seed_mode": "sequence", "base_seed": 1});
        assert!(preview(&root, &dora_ctrl, &cfg, &[1]).is_err());
        assert!(create(&root, &dora_ctrl, &cfg, false).is_err());

        let _ = fs::remove_dir_all(root);
    }
}
