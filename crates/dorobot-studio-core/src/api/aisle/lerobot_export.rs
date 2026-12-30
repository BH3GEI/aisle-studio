//! Native LeRobot dataset export and operator camera sequence encoding.

use super::{read, save_selection};
use serde_json::Value;
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

const OPERATOR_CAMERA: &str = "observation.images.operator";

pub(super) struct CameraSequence {
    pub(super) pattern: PathBuf,
    pub(super) start: u64,
    pub(super) count: usize,
    pub(super) dimensions: (u32, u32),
}

impl CameraSequence {
    /// Workers use four digits, native captures may use six. A partial
    /// sequence must never silently turn into a shorter training video.
    pub(super) fn read(dir: &Path) -> io::Result<Option<Self>> {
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
pub(super) fn recording_time_base(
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

