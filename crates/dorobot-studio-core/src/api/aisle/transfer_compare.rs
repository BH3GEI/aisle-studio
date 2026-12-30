//! Action-trace and room-baseline transfer comparison between trial revisions.

use super::{read, room_pair};
use serde_json::Value;
use std::{
    fs, io,
    io::BufRead,
    path::{Path, PathBuf},
};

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
    pub(super) result_sha256: String,
    #[serde(default)]
    pub(super) source_calibration_sha256: [String; 2],
}

#[derive(serde::Serialize)]
pub struct TransferComparison {
    pub room: Option<room_pair::Measurements>,
    pub summary: String,
    pub frames: [Option<ChangeFrame>; 2],
    pub packets: [Option<(PathBuf, u64)>; 2],
}

impl TransferComparison {
    pub(super) fn matches_observations(&self, receipt: &Value) -> bool {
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
pub(super) fn change_frame(trial: &Path, action_tick: u64, result: &Value) -> Option<ChangeFrame> {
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

pub(super) fn compare_transfer(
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
                crate::api::observation::retained_tick(previous, a)
                    .map(|tick| (previous.clone(), tick)),
                crate::api::observation::retained_tick(path, b)
                    .map(|tick| (path.to_owned(), tick)),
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

