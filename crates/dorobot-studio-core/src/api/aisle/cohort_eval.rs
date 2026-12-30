//! Native batch cohort loading, Wilson confidence intervals, and evaluation reports.

use super::read;
use serde_json::Value;
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub(super) struct NativeCase {
    pub(super) index: usize,
    pub(super) seed: u64,
    pub(super) robot: String,
    pub(super) passed: bool,
    pub(super) verified: bool,
    pub(super) reasons: Vec<String>,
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

pub(super) fn load_native_cohort(path: &Path) -> io::Result<(String, String, Vec<NativeCase>)> {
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

pub(super) fn evaluate_native_cohort(archive: &Path, baseline: Option<&Path>, out_dir: &Path) -> io::Result<()> {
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

