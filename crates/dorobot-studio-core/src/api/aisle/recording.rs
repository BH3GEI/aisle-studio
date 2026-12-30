//! Multi-channel joint & tracking-error timeline loader for `recording.json`.

use serde_json::Value;
use std::{fs, path::Path};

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

pub(super) fn ordered_ticks(ticks: impl Iterator<Item = Option<u64>>) -> Vec<u64> {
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

