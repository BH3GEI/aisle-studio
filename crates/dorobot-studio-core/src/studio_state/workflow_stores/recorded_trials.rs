//! Connect control-bus records to files created by the simulator. Paths and
//! verdicts come from the archive, never from a caller's editable annotations.
use super::*;
use dorobot_nexus_native::sha256_file;

#[derive(Clone)]
pub(super) struct Recording {
    pub(super) dir: PathBuf,
    batch: Option<(PathBuf, String)>,
    result_sha: Option<String>,
    parent_sha: Option<String>,
}

fn invalid(msg: impl ToString) -> AgentError {
    AgentError::InvalidArgs(msg.to_string())
}

fn name(path: &Path) -> Option<&str> {
    path.file_name()?.to_str()
}

/// Cursor bound to exactly one recorded trial. Camera presets are renderer
/// viewpoints. They do not imply that onboard RGB was recorded.
#[derive(Default)]
pub(super) struct ReplayState {
    pub(super) dir: Option<PathBuf>,
    steps: Vec<u64>,
    dt: Option<f64>,
    index: Option<usize>,
    tick: Option<u64>,
    cameras: Vec<&'static str>,
    pub(super) camera: Option<&'static str>,
    pending_index: Option<usize>,
    pending_camera: Option<&'static str>,
}

impl ReplayState {
    fn open(dir: &Path) -> Self {
        let manifest = read_json_file(&dir.join("recording.json")).unwrap_or_default();
        let result = read_json_file(&dir.join("result.json")).unwrap_or_default();
        let dt = manifest["dt_s"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.);
        let gpu = result["video_trace"] != false && dir.join("gpu_frames.json").is_file();
        let legacy = result["video_trace"] != false
            && (dir.join("frame.png").is_file()
                || fs::read_dir(dir.join("camera"))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .any(|f| {
                        f.path()
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|x| {
                                matches!(x.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
                            })
                    }));
        let cameras = if gpu {
            vec!["operator", "topdown", "side", "head"]
        } else if legacy {
            vec!["operator"]
        } else {
            vec![]
        };
        let ticks = if !cameras.is_empty() {
            manifest["video_steps"]
                .as_array()
                .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
        } else {
            read_json_file(&dir.join("trajectory.json")).and_then(|t| {
                t.as_array()?
                    .iter()
                    .map(|v| v["step"].as_u64())
                    .collect::<Option<Vec<_>>>()
            })
        };
        let steps = ticks
            .filter(|t| t.windows(2).all(|w| w[0] <= w[1]))
            .unwrap_or_default();
        Self {
            dir: Some(dir.to_owned()),
            dt,
            index: steps.len().checked_sub(1),
            tick: steps.last().copied(),
            steps,
            camera: cameras.first().copied(),
            cameras,
            ..Default::default()
        }
    }

    pub(super) fn snapshot(&self) -> Value {
        json!({
            "tick": self.tick, "time_s": self.tick.zip(self.dt).map(|(t,dt)| t as f64 * dt),
            "frame_index": self.index, "dt_s": self.dt,
            "camera_id": self.camera, "available_cameras": self.cameras,
        })
    }

    pub(super) fn seek(&mut self, args: &Value, failure: Option<u64>) -> Result<(), AgentError> {
        if ["tick", "time_s", "event"]
            .iter()
            .filter(|k| args.get(**k).is_some())
            .count()
            != 1
        {
            return Err(invalid("Provide one of tick, time_s or event"));
        }
        let target = if let Some(t) = args["tick"].as_u64() {
            t
        } else if let Some(seconds) = args["time_s"]
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.)
        {
            let dt = self
                .dt
                .ok_or_else(|| invalid("Recording has no physics clock"))?;
            (seconds / dt).round() as u64
        } else if args["event"] == "failure" {
            failure.ok_or_else(|| invalid("This trial has no recorded failure event"))?
        } else {
            return Err(invalid(
                "Expected a nonnegative tick or time, or event 'failure'",
            ));
        };
        // Legacy diagnosis packets can contain a failure tick without a clock
        // or video. Never invent a timestamp or claim a frame in that case.
        if self.dir.is_none() && args["event"] == "failure" {
            self.tick = Some(target);
            return Ok(());
        }
        let i = self.steps.partition_point(|&tick| tick < target);
        let tick = self
            .steps
            .get(i)
            .copied()
            .ok_or_else(|| invalid("No recorded frame at or after the requested time"))?;
        self.index = Some(i);
        self.pending_index = Some(i);
        self.tick = Some(tick);
        Ok(())
    }

    pub(super) fn camera(&mut self, args: &Value) -> Result<(), AgentError> {
        let requested = args["camera_id"]
            .as_str()
            .ok_or_else(|| invalid("Select a camera"))?;
        let cam = self
            .cameras
            .iter()
            .copied()
            .find(|&c| c == requested)
            .ok_or_else(|| invalid("Camera unavailable in this recording"))?;
        self.camera = Some(cam);
        self.pending_camera = Some(cam);
        Ok(())
    }
}

pub(super) fn safe_trial_id(id: &str) -> bool {
    !id.is_empty() && !matches!(id, "." | "..") && !id.contains(['/', '\\', '\0'])
}

impl EvidenceStore {
    pub(super) fn select_recording(&mut self, id: &str) {
        let dir = self.recordings.get(id).map(|r| r.dir.as_path());
        if self.selected_trial_id.as_deref() != Some(id) || self.replay.dir.as_deref() != dir {
            self.selected_trial_id = Some(id.to_owned());
            self.replay = dir.map(ReplayState::open).unwrap_or_default();
        }
    }

    pub fn take_requested_trial_dir(&mut self, w: &Workbench) -> Option<PathBuf> {
        if w.busy() {
            return None;
        }
        let dir = self.pending_ui_selection.take().or_else(|| {
            if self.replay.pending_index.is_some() || self.replay.pending_camera.is_some() {
                self.replay.dir.clone()
            } else {
                None
            }
        })?;
        if Some(&dir) == w.selected.as_ref() {
            return None;
        }
        Some(dir)
    }

    pub fn take_catalog_selection(&mut self) -> Option<PathBuf> {
        self.pending_catalog_selection.take()
    }

    pub fn requested_trial_index(&self, w: &Workbench) -> Option<usize> {
        let dir = self.replay.dir.as_ref()?;
        if w.busy()
            || Some(dir) == w.selected.as_ref()
            || (self.replay.pending_index.is_none() && self.replay.pending_camera.is_none())
        {
            return None;
        }
        w.history.iter().position(|p| p == dir)
    }

    /// Consume only requests for the trial actually shown by this panel.
    pub fn take_replay_request(&mut self, dir: &Path) -> (Option<usize>, Option<&'static str>) {
        if self.replay.dir.as_deref() != Some(dir) {
            return (None, None);
        }
        (
            self.replay.pending_index.take(),
            self.replay.pending_camera.take(),
        )
    }

    pub fn observe_replay(
        &mut self,
        dir: &Path,
        index: usize,
        tick: Option<u64>,
        camera: Option<&str>,
    ) {
        let r = &mut self.replay;
        if r.dir.as_deref() != Some(dir) {
            return;
        }
        if r.pending_index.is_none() {
            r.tick = tick.or_else(|| r.steps.get(index).copied());
            r.index = Some(index);
        }
        if r.pending_camera.is_none() {
            r.camera = r.cameras.iter().copied().find(|&c| Some(c) == camera);
        }
    }

    pub fn sync_workbench(&mut self, w: &Workbench) {
        // The workbench selects its output directory as soon as a run starts.
        // Wait for final publication before counting it as a recorded trial.
        if w.running_local_trial() {
            self.observing_run = true;
            return;
        }
        let completed = std::mem::take(&mut self.observing_run);
        if completed || self.history != w.history {
            self.history.clone_from(&w.history);
            for path in &w.history {
                let Some(id) = name(path) else {
                    continue;
                };
                if !self.recordings.contains_key(id)
                    && !path.is_symlink()
                    && ["result.json", "stopped.json", "error.json"]
                        .iter()
                        .any(|f| path.join(f).is_file())
                {
                    self.index_record(id, path, &Value::Null, None, None);
                }
            }
        }
        if (completed || self.last_selection != w.selected) && self.pending_ui_selection.is_none() {
            self.last_selection.clone_from(&w.selected);
            if let Some(selected_path) = w.selected.as_deref() {
                let matched_id = self
                    .recordings
                    .iter()
                    .find(|(_, r)| r.dir == selected_path)
                    .map(|(k, _)| k.clone())
                    .or_else(|| {
                        name(selected_path)
                            .filter(|id| self.recordings.contains_key(*id))
                            .map(str::to_owned)
                    });
                if let Some(id) = matched_id {
                    let changed = self.selected_trial_id.as_deref() != Some(id.as_str());
                    self.select_recording(&id);
                    if changed {
                        self.state_rev += 1;
                    }
                }
            }
        }
    }

    pub fn refresh_batches(&mut self) {
        let root = self.aisle_root.join("experiments");
        for entry in fs::read_dir(root).into_iter().flatten().flatten() {
            let folder = entry.path();
            if !folder.is_dir() || folder.is_symlink() {
                continue;
            }
            let Some(job) = read_json_file(&folder.join("batch.json")) else {
                continue;
            };
            if job["engine"] != "nexus3d-native" {
                continue;
            }
            let Some(batch) = name(&folder) else {
                continue;
            };
            for row in job["repetitions"].as_array().into_iter().flatten() {
                let Some(rid) = row["run_id"].as_str() else {
                    continue;
                };
                let Ok(dir) = native_batch::trial_dir(&folder, row) else {
                    continue;
                };
                let key = format!("{batch}:{rid}");
                let id = match row["evidence_id"].as_str() {
                    Some(raw) if safe_trial_id(raw) => raw,
                    Some(_) => continue,
                    None if safe_trial_id(&key) => &key,
                    None => continue,
                };
                let status = row["status"].as_str().unwrap_or("unknown");
                if matches!(status, "running" | "planned") && !row["evidence_id"].is_string() {
                    continue;
                }
                let sha = row["outcome"]["result_sha256"].as_str();
                if self.recordings.get(id).is_some_and(|r| {
                    r.dir == dir && r.result_sha.is_some() && r.result_sha.as_deref() == sha
                }) {
                    continue;
                }
                // A copied experiment can outlive its optional trials/ annotation.
                // The immutable batch owns the lineage and the requested changes.
                let mut archived;
                let row = if row["evidence_id"].is_string() {
                    archived = row.clone();
                    archived["variant_name"] = job["configuration"]["name"].clone();
                    if archived["parent_evidence_id"].is_null() {
                        archived["parent_evidence_id"] = job["parent"]["evidence_id"].clone();
                    }
                    // Legacy standalone comparisons put the explicit patch in configuration.
                    if archived["variant_patch"].is_null() && !row["parent_batch_id"].is_string() {
                        for key in ["seed", "record_cameras", "pose_edits", "parameters"] {
                            if let Some(value) = job["configuration"].get(key) {
                                archived["variant_patch"][key] = value.clone();
                            }
                        }
                    }
                    &archived
                } else {
                    row
                };
                let has_row_parent =
                    row["retry_of"].is_string() || row["parent_run_id"].is_string();
                let parent_sha = if has_row_parent {
                    row["parent_result_sha256"].as_str()
                } else {
                    row["parent_result_sha256"]
                        .as_str()
                        .or_else(|| job["parent"]["measured_result_sha256"].as_str())
                };
                self.index_record(
                    id,
                    &dir,
                    row,
                    Some((folder.clone(), rid.into())),
                    parent_sha,
                );
            }
        }
    }

    fn index_record(
        &mut self,
        id: &str,
        dir: &Path,
        row: &Value,
        batch: Option<(PathBuf, String)>,
        parent_sha: Option<&str>,
    ) {
        let result_path = dir.join("result.json");
        let pending = matches!(
            row["status"].as_str(),
            Some("planned" | "running" | "cancelled")
        );
        let result = if pending {
            Value::Null
        } else {
            read_json_file(&result_path).unwrap_or_default()
        };
        let sha = if result.is_object() {
            sha256_file(&result_path).ok()
        } else {
            None
        };
        let expected = row["outcome"]["result_sha256"].as_str();
        let ctrl = read_json_file(&dir.join("controller.json")).unwrap_or_default();
        let valid = sha.is_some()
            && (expected.is_none() || expected == sha.as_deref())
            && (batch.is_none() || row["outcome"]["passed"] == result["task_success"]);
        let status = match result["task_success"].as_bool().filter(|_| valid) {
            Some(true) => "passed",
            Some(false) => "failed",
            None if pending => row["status"].as_str().unwrap_or("pending"),
            None if dir.join("stopped.json").is_file() => "cancelled",
            None => "unavailable",
        };
        let original = self.find_trial(id).ok().cloned();
        let mut t = original.clone().unwrap_or_else(|| TrialRecord {
            id: id.into(),
            name: row["variant_name"]
                .as_str()
                .or_else(|| ctrl["task"].as_str())
                .or_else(|| ctrl["title"].as_str())
                .or_else(|| result["title"].as_str())
                .unwrap_or(id)
                .into(),
            verdict: String::new(),
            failure_tick: None,
            peak_contact_n: None,
            wheel_support_gap_ms: None,
            scene_ref: serde_json::from_value(row["scene"].clone()).ok(),
            notes: String::new(),
            tags: vec![],
            metadata: json!({}),
            parent_trial_id: None,
            diff_patch: None,
        });
        if let Some(id) = row["parent_evidence_id"].as_str() {
            t.parent_trial_id = Some(id.to_owned());
        } else if let (Some(parent), Some(run)) = (
            row["parent_batch_id"].as_str(),
            row["parent_run_id"].as_str(),
        ) {
            t.parent_trial_id = Some(format!("{parent}:{run}"));
        }
        if row["variant_patch"].is_object() {
            t.diff_patch = Some(row["variant_patch"].clone());
        }
        if t.scene_ref.is_none() {
            t.scene_ref = ctrl["bound_task_sha256"]
                .as_str()
                .and_then(|s| crate::api::aisle::bound_task_file(&self.aisle_root, s))
                .and_then(|p| read_json_file(&p))
                .and_then(|doc| serde_json::from_value(doc["scene"].clone()).ok());
        }
        t.verdict = status.into();
        t.failure_tick = result["failure_tick"].as_u64().filter(|_| valid);
        t.peak_contact_n = result["peak_contact_n"].as_f64().filter(|_| valid);
        t.wheel_support_gap_ms = result["wheel_support_gap_ms"].as_f64().filter(|_| valid);
        if !t.metadata.is_object() {
            t.metadata = json!({});
        }
        t.metadata["result_sha256"] = json!(sha);
        t.metadata["seed"] = row["seed"]
            .as_u64()
            .or_else(|| result["seed"].as_u64())
            .into();
        t.metadata["robot"] = result["robot"].clone();
        t.metadata["kind"] = result["kind"].clone();
        t.metadata["scenario_id"] = result["scenario_id"].clone();
        t.metadata["steps"] = result["steps"].clone();
        if result["kind"] == "table-transfer" || result["placed_count"].is_u64() {
            t.metadata["placed_count"] = result["placed_count"].clone();
            t.metadata["target_count"] = result["target_count"].clone();
        } else {
            t.metadata["measured_delta"] = result["measured_delta"].clone();
        }
        t.metadata["reason"] = json!([&result["error"], &result["reason"], &row["reason"]]
            .into_iter()
            .filter_map(Value::as_str)
            .find(|reason| !reason.trim().is_empty()));
        t.metadata["perception_mode"] = result["perception_mode"].clone();
        self.recordings.insert(
            id.into(),
            Recording {
                dir: dir.to_owned(),
                batch,
                result_sha: sha.filter(|_| valid),
                parent_sha: parent_sha.map(str::to_owned),
            },
        );
        if original.as_ref() != Some(&t) {
            self.upsert_trial(t);
            self.state_rev += 1;
        }
    }

    fn measured(&self, id: &str) -> Result<&Recording, AgentError> {
        let rec = self
            .recordings
            .get(id)
            .ok_or_else(|| invalid("This trial has no simulator archive"))?;
        if !matches!(self.find_trial(id)?.verdict.as_str(), "passed" | "failed")
            || rec.result_sha.is_none()
            || sha256_file(&rec.dir.join("result.json")).ok() != rec.result_sha
        {
            return Err(invalid(
                "A completed, unchanged simulation result is required",
            ));
        }
        Ok(rec)
    }

    pub(super) fn compare(&self, p: &TrialRecord, v: &TrialRecord) -> Result<Value, AgentError> {
        if v.parent_trial_id.as_deref() != Some(&p.id) {
            return Err(invalid("The variant belongs to a different parent"));
        }
        let parent = self.measured(&p.id)?;
        let variant = self.measured(&v.id)?;
        if variant.parent_sha != parent.result_sha {
            return Err(invalid(
                "The parent result changed after this variant was created",
            ));
        }
        let diff = |a: Option<f64>, b: Option<f64>| a.zip(b).map(|(a, b)| b - a);
        let parent_result = read_json_file(&parent.dir.join("result.json"))
            .ok_or_else(|| invalid("Missing parent"))?;
        let variant_result = read_json_file(&variant.dir.join("result.json"))
            .ok_or_else(|| invalid("Missing variant"))?;
        let kind = parent_result["kind"]
            .as_str()
            .or_else(|| variant_result["kind"].as_str())
            .unwrap_or("");
        let is_transfer = kind == "table-transfer"
            || parent_result["placed_count"].is_u64()
            || variant_result["placed_count"].is_u64();
        let is_approach = kind == "visual-approach"
            || parent_result["final_distance_m"].is_f64()
            || variant_result["final_distance_m"].is_f64();
        let mut out = json!({
            "parent_id": p.id, "variant_id": v.id, "parent_verdict": p.verdict, "variant_verdict": v.verdict,
            "delta_peak_contact_n": diff(p.peak_contact_n, v.peak_contact_n),
            "delta_wheel_support_gap_ms": diff(p.wheel_support_gap_ms, v.wheel_support_gap_ms),
            "delta_measured_rad": if is_transfer || is_approach {
                None
            } else {
                diff(parent_result["measured_delta"].as_f64(), variant_result["measured_delta"].as_f64())
            },
            "parent_result_sha256": parent.result_sha, "variant_result_sha256": variant.result_sha,
            "diff_patch": v.diff_patch,
        });
        if is_transfer {
            let p_placed = parent_result["placed_count"]
                .as_i64()
                .or_else(|| parent_result["measured_delta"].as_f64().map(|v| v.round() as i64));
            let v_placed = variant_result["placed_count"]
                .as_i64()
                .or_else(|| variant_result["measured_delta"].as_f64().map(|v| v.round() as i64));
            out["delta_placed_cubes"] = json!(p_placed.zip(v_placed).map(|(a, b)| b - a));
        } else if is_approach {
            let p_dist = parent_result["final_distance_m"]
                .as_f64()
                .or_else(|| parent_result["measured_delta"].as_f64());
            let v_dist = variant_result["final_distance_m"]
                .as_f64()
                .or_else(|| variant_result["measured_delta"].as_f64());
            out["delta_final_distance_m"] = json!(diff(p_dist, v_dist));
        }
        Ok(out)
    }

    pub(super) fn run_variant(&mut self, id: &str, tx: &str) -> Result<Value, AgentError> {
        let variant = self.find_trial(id)?.clone();
        let parent = variant
            .parent_trial_id
            .as_deref()
            .ok_or_else(|| invalid("Select a derived variant"))?;
        if variant.verdict != "pending" || self.recordings.contains_key(id) {
            return Err(invalid("This variant was already submitted"));
        }
        let src = self.measured(parent)?;
        let result = read_json_file(&src.dir.join("result.json"))
            .ok_or_else(|| invalid("Missing result"))?;
        let controller = src.dir.join("controller.json");
        let sha = sha256_file(&controller).map_err(invalid)?;
        if result["engine"] != "nexus3d-native" || result["controller_hash"] != sha {
            return Err(invalid("This trial needs its original Nexus controller"));
        }
        let patch = variant
            .diff_patch
            .as_ref()
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or_else(|| invalid("Provide a patch for this variant"))?;
        if let Some(key) = patch.keys().find(|k| {
            !matches!(
                k.as_str(),
                "seed" | "pose_edits" | "parameters" | "record_cameras"
            )
        }) {
            return Err(invalid(format!(
                "Unsupported patch {key}. Use pose_edits or bound parameters."
            )));
        }
        if patch.get("seed").is_some_and(|v| !v.is_u64())
            || patch.get("record_cameras").is_some_and(|v| !v.is_boolean())
            || patch.get("pose_edits").is_some_and(|v| !v.is_object())
            || patch.get("parameters").is_some_and(|v| !v.is_array())
        {
            return Err(invalid("Invalid variant patch"));
        }
        for param in patch
            .get("parameters")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if !matches!(
                param["binding"]["kind"].as_str(),
                Some("position" | "yaw" | "spacing" | "friction")
            ) {
                return Err(invalid("Variant parameters must affect simulated physics"));
            }
        }
        let mut data = Value::Object(patch.clone());
        data["name"] = json!(variant.name);
        let folder = if let Some((batch, run_id)) = &src.batch {
            let doc = trial_revision::save_variant(batch, run_id, &data).map_err(invalid)?;
            trial_revision::create_derived_batch(batch, run_id, doc["id"].as_str())
                .map_err(invalid)?
                .0
        } else {
            if !src.dir.join("environment.json").is_file() {
                return Err(invalid(
                    "The original room was not archived. Start a new measured trial first.",
                ));
            }
            let seed = data["seed"]
                .as_u64()
                .or_else(|| result["seed"].as_u64())
                .unwrap_or(0);
            data["seeds"] = json!([seed]);
            data["seed_mode"] = json!("explicit");
            // Preserve the parent trial's effective recording channels rather than
            // silently re-enabling disabled channels on seed-only variants.
            let parent_rec = read_json_file(&src.dir.join("recording.json")).unwrap_or_default();
            let robot_trace = parent_rec["robot_trace"]
                .as_bool()
                .unwrap_or_else(|| src.dir.join("robot-trace.jsonl").is_file());
            let agent_history = src.dir.join("agent-history.jsonl").is_file();
            data["recording"] = json!({
                "agent_history": agent_history,
                "robot_trace": robot_trace,
            });
            if data.get("record_cameras").is_none() {
                if let Some(vt) = parent_rec["video_trace"]
                    .as_bool()
                    .or_else(|| result["video_trace"].as_bool())
                {
                    data["record_cameras"] = json!(vt);
                }
            }
            data["repeat_count"] = json!(1);
            data["controller_sha256"] = json!(sha);
            native_batch::create(
                &self.aisle_root,
                &controller,
                &data,
                result["fixture"] == "compliant",
            )
            .map_err(invalid)?
        };
        native_batch::link_variant(
            &folder,
            id,
            parent,
            src.result_sha.as_deref().unwrap(),
            &Value::Object(patch.clone()),
        )
        .map_err(invalid)?;
        native_batch::start_from_control(&self.aisle_root, &folder, tx).map_err(invalid)?;
        self.refresh_batches();
        Ok(
            json!({"variant": self.find_trial(id)?, "batch_id": name(&folder), "state_rev": self.state_rev}),
        )
    }

    pub(super) fn trial_path(&self, id: &str) -> Result<&Path, AgentError> {
        Ok(&self.measured(id)?.dir)
    }

    pub(super) fn export_trial(&self, id: &str) -> Result<PathBuf, AgentError> {
        let source = self.trial_path(id)?;
        let out = self.aisle_root.join("exports");
        fs::create_dir_all(&out).map_err(invalid)?;
        let temp = tempfile::Builder::new()
            .prefix("episode-")
            .tempdir_in(out)
            .map_err(invalid)?;
        crate::api::aisle::export_native_lerobot_dataset(source, temp.path()).map_err(invalid)?;
        Ok(temp.keep().join("dataset"))
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn replay_uses_the_archive_clock_and_limits_views_to_the_recording() {
        let folder = tempfile::tempdir().unwrap();
        let dir = folder.path();
        fs::write(
            dir.join("recording.json"),
            br#"{"dt_s":0.005,"video_steps":[0,0,1,11,21,31,41]}"#,
        )
        .unwrap();
        fs::write(dir.join("gpu_frames.json"), b"{}").unwrap();
        let mut replay = ReplayState::open(dir);
        replay.seek(&json!({"time_s":0.10}), None).unwrap();
        assert_eq!(replay.tick, Some(21));
        assert_eq!(replay.index, Some(4));
        assert!((replay.snapshot()["time_s"].as_f64().unwrap() - 0.105).abs() < 1e-8);
        replay.seek(&json!({"event":"failure"}), Some(11)).unwrap();
        assert_eq!(replay.index, Some(3));
        replay.camera(&json!({"camera_id":"topdown"})).unwrap();
        assert!(replay
            .camera(&json!({"camera_id":"left_wrist_rgb"}))
            .is_err());
        assert_eq!(replay.camera, Some("topdown"));
        for args in [
            json!({}),
            json!({"event":"failure"}),
            json!({"time_s":-1.0}),
            json!({"tick":99}),
            json!({"tick":0,"time_s":0.1}),
        ] {
            assert!(replay.seek(&args, None).is_err());
        }
        assert_eq!(replay.tick, Some(11));
        let mut store = EvidenceStore::new(dir.to_owned());
        store.replay = replay;
        assert_eq!(store.take_replay_request(&dir.join("other")), (None, None));
        assert_eq!(store.take_replay_request(dir), (Some(3), Some("topdown")));
        assert_eq!(store.take_replay_request(dir), (None, None));
        store.observe_replay(dir, 6, Some(41), Some("side"));
        assert_eq!(store.replay.camera, Some("side"));
        assert_eq!(store.replay.tick, Some(41));
        fs::remove_file(dir.join("gpu_frames.json")).unwrap();
        let mut disabled = ReplayState::open(dir);
        assert!(disabled.camera(&json!({"camera_id":"operator"})).is_err());
        assert!(disabled.seek(&json!({"tick":1}), None).is_err());
    }
}
