//! Evidence tab (Run evidence, Batch evaluation, Decision RGB, and ReplayScrubber) synchronization.
use super::*;

pub(crate) fn collect_run_video_frames(run_dir: &std::path::Path, video_disabled: bool) -> Vec<PathBuf> {
    if video_disabled {
        return Vec::new();
    }
    let cam_dir = run_dir.join("camera");
    let mut frames = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&cam_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("png")
                    || e.eq_ignore_ascii_case("jpg")
                    || e.eq_ignore_ascii_case("jpeg")
            }) {
                frames.push(path);
            }
        }
    }
    frames.sort();
    if frames.is_empty() {
        let fallback = run_dir.join("frame.png");
        if fallback.is_file() {
            frames.push(fallback);
        }
    }
    frames
}

fn map_timeline_index(index: usize, timeline_len: usize, target_len: usize) -> usize {
    if target_len <= 1 || timeline_len <= 1 {
        return 0;
    }
    ((index * (target_len - 1) + (timeline_len - 1) / 2) / (timeline_len - 1)).min(target_len - 1)
}

/// Align the marker to the last measurement available at this frame. Legacy
/// recordings without timestamps retain their proportional cursor.
pub(crate) fn sample_for_frame(
    frame_step: Option<u64>,
    steps: &[u64],
    trace_len: usize,
    cursor: usize,
    timeline_len: usize,
) -> Option<usize> {
    if trace_len == 0 {
        return None;
    }
    if let Some(step) = frame_step.filter(|_| steps.len() == trace_len) {
        return steps.partition_point(|&s| s <= step).checked_sub(1);
    }
    Some(map_timeline_index(cursor, timeline_len, trace_len))
}

pub(crate) fn replay_duration(w: &Workbench, video: bool) -> Option<f64> {
    if let Some(ch) = &w.recording_channels {
        let steps = if video {
            &ch.video_steps
        } else {
            &ch.sample_steps
        };
        if let (Some(first), Some(last)) = (steps.first(), steps.last()) {
            let warmup = if video && *first == 0 {
                ch.warmup_steps
            } else {
                0
            };
            return Some((last.saturating_sub(*first) + warmup) as f64 * ch.dt_s);
        }
    }
    w.evidence["steps"]
        .as_f64()
        .map(|steps| (steps - 1.) * 0.01)
}

pub(crate) fn replay_step_ms(timeline_len: usize, duration_s: Option<f64>, video_fps: u32) -> u64 {
    match duration_s {
        Some(s) if s > 0.0 && timeline_len > 1 => {
            (s * 1000.0 / (timeline_len - 1) as f64).round().max(1.0) as u64
        }
        _ => (1000 / u64::from(video_fps.max(1))).max(16),
    }
}

impl Panel {
    pub(crate) fn sync_evidence(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        _robot_caps: RobotCapabilities,
        light: f64,
        standing: bool,
        transfer: bool,
        mobile: bool,
        bus: Option<&dorobot_studio_core::studio_state::StudioControlBus>,
    ) {
        let decision = w.decision.is_some();
        let can_pin = w.can_pin_room();
        let pinned = w.room_baseline.is_some();
        let show_baseline = !decision && !w.show_evaluation && !w.show_device && (can_pin || pinned);
        self.root.widget(cx, ids!(room_baseline)).set_visible(cx, show_baseline);
        let button = self.root.button(cx, ids!(room_baseline));
        button.set_enabled(cx, !w.busy() && (can_pin || pinned));
        button.set_text(
            cx,
            if pinned {
                "Clear room baseline"
            } else {
                "Use as room baseline"
            },
        );
        let paired_room = w.transfer_comparison.as_ref().and_then(|pair| pair.room.as_ref());
        if paired_room.is_none() || self.detailed_trial.as_ref() != w.selected.as_ref() {
            self.detailed_trial = None;
        }
        self.root
            .widget(cx, ids!(room_details))
            .set_visible(cx, show_baseline && paired_room.is_some());
        self.root.button(cx, ids!(room_details)).set_text(
            cx,
            if self.detailed_trial.is_some() {
                "Room comparison"
            } else {
                "Trial details"
            },
        );
        let has_packets = w
            .transfer_comparison
            .as_ref()
            .is_some_and(|c| c.packets.iter().any(Option::is_some));
        self.root
            .widget(cx, ids!(decision_card))
            .set_visible(cx, decision);
        self.root
            .widget(cx, ids!(decision_rgb))
            .set_visible(cx, has_packets);
        self.root
            .button(cx, ids!(decision_rgb))
            .set_enabled(cx, !w.busy() && has_packets);
        let has_frames = w
            .transfer_comparison
            .as_ref()
            .is_some_and(|c| c.frames.iter().any(Option::is_some));
        self.root.widget(cx, ids!(change_bar)).set_visible(
            cx,
            (has_frames || has_packets) && !decision && !w.show_device && !w.show_evaluation,
        );
        let trial = !decision && !w.show_evaluation && !w.show_device;
        self.root.widget(cx, ids!(plot)).set_visible(cx, trial);
        let has_selected = w.selected.is_some();
        self.root
            .widget(cx, ids!(ev_toolbar_card))
            .set_visible(cx, trial && has_selected);
        self.root
            .widget(cx, ids!(trial_bar))
            .set_visible(cx, trial && has_selected);
        self.root.widget(cx, ids!(summary)).set_visible(cx, trial);
        let show_prepare = trial && !has_selected;
        self.root
            .widget(cx, ids!(prepare_evidence_bar))
            .set_visible(cx, show_prepare);
        self.root
            .widget(cx, ids!(prepare_evidence))
            .set_visible(cx, show_prepare);
        self.root.button(cx, ids!(prepare_evidence)).set_text(
            cx,
            if w.prepared.is_some() {
                "Open Run"
            } else {
                "Open Task"
            },
        );
        self.root
            .widget(cx, ids!(context_label))
            .set_visible(cx, false);
        self.root
            .widget(cx, ids!(room_actions))
            .set_visible(cx, show_baseline);
        if !has_selected {
            self.root.widget(cx, ids!(ev_quad_top)).set_visible(cx, false);
            self.root.widget(cx, ids!(ev_quad_bottom)).set_visible(cx, trial);
            self.root.widget(cx, ids!(ev_curve_box)).set_visible(cx, false);
            self.root.widget(cx, ids!(ev_scrubber_card)).set_visible(cx, false);
        }
        self.root
            .widget(cx, ids!(cohort))
            .set_visible(cx, w.show_evaluation);
        self.root
            .widget(cx, ids!(device))
            .set_visible(cx, w.show_device);
        if let Some((dir, receipt)) = &w.decision {
            self.sync_evidence_decision(cx, dir, receipt);
            return;
        }
        if w.show_device {
            self.device_panel(cx, w, false);
            return;
        }
        if w.show_evaluation {
            self.sync_evidence_evaluation(cx, w);
            return;
        }
        let dora_gate = w.evidence["kind"].as_str() == Some("dora-gate");
        let lang = dorobot_studio_core::i18n::language();
        let zh_ev = lang == dorobot_studio_core::i18n::Language::Chinese;
        let dora_verdict: Option<String> = if dora_gate {
            let passed = w.evidence["task_success"]
                .as_bool()
                .or_else(|| w.evidence["passed"].as_bool())
                .unwrap_or(false);
            let gp = w.evidence["gate"]["passed_count"].as_u64();
            let gt = w.evidence["gate"]["trials_requested"].as_u64();
            Some(match (gp, gt) {
                (Some(p), Some(n)) if n > 0 => {
                    if zh_ev {
                        if passed {
                            format!("验收通过 · {p}/{n}")
                        } else {
                            format!("未通过 · {p}/{n}")
                        }
                    } else if passed {
                        format!("Verified · {p}/{n}")
                    } else {
                        format!("Failed · {p}/{n}")
                    }
                }
                _ => {
                    if zh_ev {
                        if passed { "验收通过".into() } else { "未通过".into() }
                    } else if passed {
                        "Verified".into()
                    } else {
                        "Failed".into()
                    }
                }
            })
        } else {
            None
        };
        let verdict = match w.evidence["task_success"].as_bool() {
            Some(true) => "Passed",
            Some(false) => "Failed",
            None => {
                if w.selected.is_some() {
                    w.evidence["outcome"].as_str().unwrap_or("Unscored")
                } else {
                    "No runs yet"
                }
            }
        };
        let room = paired_room.filter(|_| self.detailed_trial.is_none());
        let title = if let Some(_) = room {
            Some(format!("Room comparison · layout {}", w.evidence["seed"]))
        } else if dora_gate {
            let sid = w.evidence["scenario_id"].as_str().unwrap_or("");
            let raw_t = w.evidence["title"]
                .as_str()
                .or_else(|| w.evidence["scenario_id"].as_str())
                .unwrap_or("Local Policy");
            let friendly = dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                sid, raw_t, zh_ev,
            );
            Some(if zh_ev {
                format!("验收报告 · {friendly}")
            } else {
                format!("Verification Report · {friendly}")
            })
        } else {
            None
        };
        self.label(
            cx,
            ids!(summary_title),
            title.as_deref().unwrap_or("Task outcome"),
        );
        let verdict_text = room.map_or_else(
            || dora_verdict.as_deref().unwrap_or(verdict),
            |r| r.outcome.as_str(),
        );
        self.label(cx, ids!(verdict), verdict_text);
        let verdict_col = if verdict_text.contains("Failed")
            || verdict_text.contains("未通过")
            || verdict_text.contains("失败")
        {
            if light > 0.5 {
                vec4(0.863, 0.149, 0.149, 1.0)
            } else {
                vec4(0.973, 0.443, 0.443, 1.0)
            }
        } else if verdict_text.contains("Passed")
            || verdict_text.contains("Verified")
            || verdict_text.contains("通过")
        {
            if light > 0.5 {
                vec4(0.082, 0.502, 0.239, 1.0)
            } else {
                vec4(0.204, 0.827, 0.600, 1.0)
            }
        } else if light > 0.5 {
            vec4(0.110, 0.118, 0.137, 1.0)
        } else {
            vec4(0.950, 0.960, 0.980, 1.0)
        };
        let mut verdict_w = self.root.widget(cx, ids!(verdict));
        script_apply_eval!(cx, verdict_w, { draw_text +: { color: #(verdict_col) } });
        let text = if dora_gate {
            let mut lines = Vec::new();
            let g = &w.evidence["gate"];
            let gp = g["passed_count"].as_u64().unwrap_or(0);
            let gt = g["trials_requested"].as_u64().unwrap_or(1).max(1);
            let rate = g["pass_rate"].as_f64().unwrap_or(0.0) * 100.0;
            let ratio = g["gate_ratio"].as_f64().unwrap_or(0.8) * 100.0;
            let perturb_cm = g["perturb_xy_m"].as_f64().unwrap_or(0.0) * 100.0;
            let agent = w.evidence["outer_agent"].as_str().unwrap_or("dora");
            let sim_s = w.evidence["sim_time_s"].as_f64().unwrap_or(0.0);
            let tilt = w.evidence["peak_tilt_deg"].as_f64().unwrap_or(0.0);
            let contacts = w.evidence["contacts_count"].as_u64().unwrap_or(0);
            lines.push(if zh_ev {
                format!(
                    "多轮扰动测试：{gp}/{gt} 通过（{rate:.0}% · 门槛 ≥ {ratio:.0}% · 随机偏差 ±{perturb_cm:.1} cm）· 离线本地运行（{agent} 提炼）"
                )
            } else {
                format!(
                    "Perturbation test: {gp}/{gt} passed ({rate:.0}% · req ≥ {ratio:.0}% · ±{perturb_cm:.1} cm) · offline local policy ({agent})"
                )
            });
            lines.push(if zh_ev {
                format!(
                    "安全与表现：障碍碰撞 {contacts} 次 · 机身最大晃动 {tilt:.2}° · 仿真时长 {sim_s:.1} 秒"
                )
            } else {
                format!(
                    "Safety & performance: {contacts} contacts · peak tilt {tilt:.2}° · {sim_s:.1}s sim"
                )
            });
            let mut failed_checks = Vec::new();
            let mut passed_checks = Vec::new();
            for chk in w.evidence["checks"].as_array().into_iter().flatten() {
                let ok = chk["passed"].as_bool().unwrap_or(false);
                let name = chk["name"].as_str().unwrap_or("check");
                let detail = chk["detail"].as_str().unwrap_or("");
                let row = dorobot_studio_core::api::skill_registry::humanize_judge_check(
                    name, detail, ok, zh_ev,
                );
                if ok {
                    passed_checks.push(row);
                } else {
                    failed_checks.push(row);
                }
            }
            lines.extend(failed_checks);
            lines.extend(passed_checks);
            lines.join("\n")
        } else if transfer {
            let mut lines = vec![];
            if w.evidence["wrist_clearance"] == true {
                lines.push("Wrist clearance".to_string());
            }
            let wrist = &w.evidence["wrist_timing"];
            if let Some(fixture) = wrist["fixture"].as_str() {
                let outcome = if wrist["received"] == 0 {
                    "no pick samples"
                } else if wrist["timed_out"] == true {
                    "stopped on timeout"
                } else if wrist["recoveries"].as_u64().unwrap_or(0) > 0 {
                    "resumed on fresh RGB"
                } else {
                    "fresh"
                };
                lines.push(format!("Left wrist RGB · {fixture} · {outcome}"));
            }
            if let Some(cubes) = w.evidence["moving_grasp"]["cubes"].as_object() {
                for (color, slide) in cubes {
                    let contact = &slide["first_contact"];
                    let verdict = if slide["passed"] == true {
                        "confirmed"
                    } else {
                        "incomplete"
                    };
                    if let Some(speed) = contact["prior_velocity_y_m_s"].as_f64() {
                        lines.push(format!(
                            "{color} moving grasp {verdict} · {:+.1} mm/s before contact · {} two-finger lift steps",
                            1000. * speed,
                            slide["first_attempt_lift_ticks"].as_u64().unwrap_or(0)
                        ));
                    } else {
                        lines.push(format!(
                            "{color} moving grasp {verdict} · no finger contact observed"
                        ));
                    }
                }
            }
            if let Some(checkpoint) = w.evidence["grasp_checkpoint"].as_str() {
                lines.push(format!(
                    "Trained wrist detector {}",
                    checkpoint.get(..8).unwrap_or(checkpoint)
                ));
            }
            let zh_t = dorobot_studio_core::i18n::language() == dorobot_studio_core::i18n::Language::Chinese;
            if let Some(reason) = w.evidence["error"].as_str() {
                let tilt_summary = w.evidence["peak_tilt_deg"]
                    .as_f64()
                    .map(|t| {
                        if zh_t {
                            format!(" · 峰值倾角 {t:.2}°")
                        } else {
                            format!(" · peak tilt {t:.2}°")
                        }
                    })
                    .unwrap_or_default();
                let collision_summary = w.evidence["robot_furniture_contacts"]
                    .as_object()
                    .map(|c| {
                        if zh_t {
                            format!(" · 障碍碰撞 {} 次", c.len())
                        } else {
                            format!(" · {} obstacle contacts", c.len())
                        }
                    })
                    .unwrap_or_default();
                if zh_t {
                    let translated = if let Some(rest) = reason.strip_prefix("Placed ") {
                        if let Some((ratio, tail)) = rest.split_once(" cubes on target surface") {
                            let lifted = tail
                                .split('(')
                                .nth(1)
                                .and_then(|s| s.split_whitespace().next())
                                .map(|n| format!("（已抓起 {n} 个）"))
                                .unwrap_or_default();
                            format!("总览：目标表面已放稳 {ratio} 个目标物体{lifted}{tilt_summary}{collision_summary}")
                        } else {
                            format!("总览：{reason}{tilt_summary}{collision_summary}")
                        }
                    } else {
                        format!("总览：{reason}{tilt_summary}{collision_summary}")
                    };
                    lines.push(translated);
                } else {
                    lines.push(format!("Summary: {reason}{tilt_summary}{collision_summary}"));
                }
            }
            let mut failed_cube_lines = Vec::new();
            let mut passed_cube_lines = Vec::new();
            for color in w.evidence["requested"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|s| s.as_str())
            {
                let record = &w.evidence["cubes"][color];
                let contacts = record["table_contact_tail_ticks"].as_u64().unwrap_or(0);
                let ok = record["passed"] == true;
                if zh_t {
                    let prefix = if ok { "✓" } else { "✗" };
                    let state = if ok { "已放稳" } else { "未完成" };
                    let inset = record["nearest_table_edge_m"]
                        .as_f64()
                        .map_or_else(String::new, |m| {
                            format!(" · 距边缘内侧 {:.0} mm", m * 1000.0)
                        });
                    let row = format!(
                        "{prefix} {color} · {state} · 目标表面接触 {contacts}/100 帧{inset}"
                    );
                    if ok {
                        passed_cube_lines.push(row);
                    } else {
                        failed_cube_lines.push(row);
                    }
                } else {
                    let prefix = if ok { "✓" } else { "✗" };
                    let state = if ok { "settled" } else { "incomplete" };
                    let inset = record["nearest_table_edge_m"]
                        .as_f64()
                        .map_or_else(String::new, |m| {
                            format!(" · {:.0} mm inside rim", m * 1000.0)
                        });
                    let row = format!(
                        "{prefix} {color} · {state} · {contacts}/100 target contacts{inset}"
                    );
                    if ok {
                        passed_cube_lines.push(row);
                    } else {
                        failed_cube_lines.push(row);
                    }
                }
            }
            // Show failed / incomplete targets first so root cause is immediately visible without scrolling.
            lines.extend(failed_cube_lines);
            lines.extend(passed_cube_lines);
            if zh_t {
                lines.push(format!(
                    "布局 {} · 轮地稳定支撑 {}/{} 步",
                    w.evidence["seed"],
                    w.evidence["wheel_supported_ticks"],
                    w.evidence["physics_ticks"]
                ));
            } else {
                lines.push(format!(
                    "Layout {} · wheel support {}/{} steps",
                    w.evidence["seed"],
                    w.evidence["wheel_supported_ticks"],
                    w.evidence["physics_ticks"]
                ));
            }
            if let Some(gaps) = w.evidence["unsupported_wheel_ranges"].as_array() {
                for gap in gaps.iter().take(2) {
                    if let (Some(start), Some(end), Some(phase)) = (
                        gap["first_step"].as_u64(),
                        gap["last_step"].as_u64(),
                        gap["phase"].as_str(),
                    ) {
                        let ticks = if start == end {
                            start.to_string()
                        } else {
                            format!("{start}–{end}")
                        };
                        if zh_t {
                            lines.push(format!("轮地支撑丢失 · {phase} · 步数 {ticks}"));
                        } else {
                            lines.push(format!("Wheel support lost · {phase} · tick {ticks}"));
                        }
                    }
                }
                if gaps.len() > 2 {
                    if zh_t {
                        lines.push(format!("另有 {} 处间隔详见 result.json", gaps.len() - 2));
                    } else {
                        lines.push(format!("{} more intervals in result.json", gaps.len() - 2));
                    }
                }
            }
            let audit = &w.evidence["actuator_audit"];
            if audit.is_object() {
                if zh_t {
                    lines.push(format!(
                        "电机控制审计 {} · {} 条有效写入",
                        if audit["passed"] == true { "通过" } else { "未通过" },
                        audit["applied_rows"],
                    ));
                } else {
                    lines.push(format!(
                        "Motor audit {} · {} recorded writes",
                        if audit["passed"] == true {
                            "passed"
                        } else {
                            "failed"
                        },
                        audit["applied_rows"],
                    ));
                }
            }
            if let Some(peak_tilt) = w.evidence["peak_tilt_deg"].as_f64() {
                if zh_t {
                    let status = if peak_tilt < 5.0 { "通过" } else { "超限" };
                    lines.push(format!(
                        "底盘峰值倾角 {peak_tilt:.2}°（< 5.0° 限制 · {status}）"
                    ));
                } else {
                    let status = if peak_tilt < 5.0 { "OK" } else { "exceeded" };
                    lines.push(format!(
                        "Peak chassis tilt {peak_tilt:.2}° (< 5.0° limit · {status})"
                    ));
                }
            }
            if let Some(contacts) = w.evidence["robot_furniture_contacts"].as_object() {
                if contacts.is_empty() {
                    lines.push(if zh_t {
                        "无家具障碍碰撞（0 次）".into()
                    } else {
                        "No furniture contacts".into()
                    });
                } else {
                    for (pair, ticks) in contacts {
                        if zh_t {
                            lines.push(format!(
                                "碰撞发生于 {} · {ticks} 步",
                                pair.replace('/', " / ")
                            ));
                        } else {
                            lines.push(format!(
                                "Contact during {} · {ticks} steps",
                                pair.replace('/', " / ")
                            ));
                        }
                    }
                }
            }
            lines.join("\n")
        } else if mobile {
            let mut detail = format!(
                "{} cube · requested {:.3} m · final distance {:.3} m\nWheel support {}/{} physics steps · {} obstacle-contact steps",
                w.evidence["color"].as_str().unwrap_or(""),
                w.evidence["standoff_m"].as_f64().unwrap_or_default(),
                w.evidence["final_distance_m"].as_f64().unwrap_or_default(),
                w.evidence["wheel_supported_ticks"],
                w.evidence["physics_ticks"],
                w.evidence["obstacle_contact_ticks"]
            );
            let motion = &w.evidence["target_motion"];
            if let Some(displacement) = motion["displacement_y_m"].as_f64() {
                detail.push_str(&format!(
                    "\nCube travel {:+.1} cm along Y · localized in {}/{} moving exposures",
                    displacement * 100.,
                    motion["localized_moving_exposures"],
                    motion["moving_exposures"]
                ));
                if let Some(error) = motion["max_moving_error_m"].as_f64() {
                    detail.push_str(&format!(" · worst error {:.1} mm", error * 1000.));
                }
            }
            let timing = &w.evidence["sensor_timing"];
            if let Some(fixture) = timing["fixture"].as_str() {
                let held: u64 = timing["rejected"]
                    .as_object()
                    .into_iter()
                    .flat_map(|m| m.values())
                    .filter_map(|n| n.as_u64())
                    .sum();
                let recovered = timing["recoveries"].as_u64().unwrap_or_default();
                let noun = if recovered == 1 { "recovery" } else { "recoveries" };
                detail.push_str(&format!(
                    "\nCamera timing {fixture} · {held} withheld observations · {recovered} {noun}"
                ));
                if timing["timed_out"] == true {
                    detail.push_str(" · stopped after timeout");
                }
            }
            detail
        } else if standing {
            let steps = w.evidence["scored_steps"]
                .as_u64()
                .or_else(|| w.evidence["steps"].as_u64())
                .map(|n| n.to_string())
                .unwrap_or_else(|| "—".into());
            let loaded = w.evidence["both_feet_loaded_steps"]
                .as_u64()
                .map(|n| n.to_string())
                .unwrap_or_else(|| "—".into());
            let joint = w.evidence["joint"].as_str().unwrap_or("Shoulder");
            let target = w.evidence["requested_delta"]
                .as_f64()
                .map(|v| format!("{v:+.3} rad"))
                .unwrap_or_else(|| "—".into());
            let measured = w.evidence["measured_delta"]
                .as_f64()
                .map(|v| format!("{v:+.4} rad"))
                .unwrap_or_else(|| "—".into());
            let mut summary = if zh_ev {
                format!("{joint} · 目标 {target} · 实测 {measured}\n双脚承重 {loaded}/{steps} 步")
            } else {
                format!("{joint} · requested {target} · measured {measured}\nBoth feet loaded {loaded}/{steps} steps")
            };
            if let Some(tilt) = w.evidence["peak_tilt_deg"].as_f64() {
                summary.push_str(&if zh_ev {
                    format!("\n峰值倾角 {tilt:.1}°")
                } else {
                    format!("\nPeak tilt {tilt:.1}°")
                });
            }
            if let Some(drift) = w.evidence["max_pelvis_drift_m"].as_f64() {
                let cm = drift * 100.;
                summary.push_str(&if zh_ev {
                    format!(" · 骨盆最大偏移 {cm:.1} cm")
                } else {
                    format!(" · maximum pelvis drift {cm:.1} cm")
                });
            }
            if let Some(target) = w.evidence["trunk_yaw_target_rad"]
                .as_f64()
                .filter(|&v| v != 0.0)
            {
                if let Some(actual) = w.evidence["settled_trunk_yaw_rad"].as_f64() {
                    summary.push_str(&format!(
                        "\nWaist turn · {:.1}° requested · {:.1}° measured",
                        target.to_degrees(),
                        actual.to_degrees()
                    ));
                }
            }
            if w.evidence["trunk_pitch_target_rad"]
                .as_f64()
                .is_some_and(|v| v != 0.0)
            {
                if let Some(measured) = w.evidence["settled_trunk_pitch_rad"].as_f64() {
                    summary.push_str(&format!(
                        "\nUpright trunk · measured waist pitch {measured:+.3} rad"
                    ));
                }
            }
            if let Some(joules) = w.evidence["estimated_positive_joint_work_j"].as_f64() {
                summary.push_str(&format!("\nEstimated positive joint work {joules:.2} J"));
            }
            if let Some(error) = w.evidence["wrist_reach"]["max_final_100_error_m"].as_f64() {
                summary.push_str(&format!(
                    "\nWrist error in final 0.50 s · {:.1} mm",
                    error * 1000.
                ));
            }
            if w.evidence["reach_checkpoint"].is_string() {
                summary.push_str("\nController uses the trained shoulder correction");
            }
            let impact = &w.evidence["disturbance"];
            if impact.is_object() {
                if let Some(links) = impact["links"].as_array() {
                    let labels = links
                        .iter()
                        .filter_map(|link| link.as_str())
                        .map(|name| name.trim_end_matches("_link").replace('_', " "))
                        .collect::<Vec<_>>();
                    if labels.is_empty() {
                        summary.push_str("\nNo block contact recorded");
                    } else {
                        summary.push_str(&format!("\nBlock contacted {}", labels.join(", ")));
                    }
                }
                let recovery = impact["recovery_s"]
                    .as_f64()
                    .map(|t| format!("stable after {t:.2} s"))
                    .unwrap_or_else(|| "recovery unconfirmed".into());
                summary.push_str(&format!(
                    "\nImpact {:.3} N·s · {recovery}",
                    impact["normal_impulse_sum_ns"].as_f64().unwrap_or(0.0)
                ));
            }
            summary
        } else if w.evidence["kind"] == "table-transfer" || w.evidence["placed_count"].is_u64() {
            let placed = w.evidence["placed_count"]
                .as_u64()
                .unwrap_or_else(|| w.evidence["measured_delta"].as_f64().unwrap_or(0.0).round().max(0.0) as u64);
            let target = w.evidence["target_count"]
                .as_u64()
                .unwrap_or_else(|| w.evidence["requested_delta"].as_f64().unwrap_or(0.0).round().max(0.0) as u64);
            let steps = w.evidence["steps"].as_u64().unwrap_or(0);
            if dorobot_studio_core::i18n::language() == dorobot_studio_core::i18n::Language::Chinese {
                format!("桌面放稳 {placed}/{target} 个方块 · {steps} 物理步")
            } else {
                format!("Placed {placed}/{target} cubes · {steps} physics steps")
            }
        } else if let Some(angle) = w.evidence["measured_delta"].as_f64() {
            let lang = dorobot_studio_core::i18n::language();
            let req = w.evidence["requested_delta"].as_f64().unwrap_or_default();
            let err = angle - req;
            let robot = w.evidence["robot"].as_str().unwrap_or("");
            let joint = w.evidence["joint"].as_str().unwrap_or("");
            let fixture_raw = w.evidence["fixture"].as_str().unwrap_or("standard");
            let frames = w.evidence["frames"].as_u64().unwrap_or(0);
            let steps = w.evidence["steps"].as_u64().unwrap_or(0);
            let ok_lim = w.evidence["within_limits"].as_bool() == Some(true);
            let backend = match w.evidence["backend"].as_str() {
                Some("metal") => "Apple Metal",
                Some("cpu") => "CPU",
                _ => "Nexus3D",
            };
            let env_objs = w.evidence["environment_objects"]
                .as_array()
                .map_or(0, Vec::len);
            let gravity_z = w.evidence["gravity_z"].as_f64().unwrap_or(0.0);
            let contact_line = w.evidence["environment_contacts"]
                .as_object()
                .filter(|m| !m.is_empty())
                .map(|m| {
                    let list = m
                        .iter()
                        .map(|(k, v)| format!("{k} ({} obs)", v.as_u64().unwrap_or(0)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    if lang == dorobot_studio_core::i18n::Language::Chinese {
                        format!("\n⚠ 环境碰撞：{list}")
                    } else {
                        format!("\n⚠ Obstacle contact: {list}")
                    }
                })
                .unwrap_or_default();
            let env_line = if env_objs > 0 || gravity_z.abs() > 0.05 {
                if lang == dorobot_studio_core::i18n::Language::Chinese {
                    format!("\nNexus 环境：{env_objs} 个物体 · 重力 {gravity_z:.2} m/s²")
                } else {
                    format!("\nNexus env: {env_objs} object(s) · gravity {gravity_z:.2} m/s²")
                }
            } else {
                String::new()
            };
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                let fx = if fixture_raw == "compliant" { "柔顺夹具" } else { "标准夹具" };
                let lim = if ok_lim { "符合关节限位" } else { "超出关节限位" };
                format!(
                    "{robot} · {joint} · {fx} · {backend}\n目标 {req:+.3} rad    实测 {angle:+.5} rad    误差 {err:+.5} rad    {frames} 帧观测\n全程 {steps} 个物理步均{lim}。{env_line}{contact_line}"
                )
            } else {
                format!(
                    "{robot} · {joint} · {fixture_raw} fixture · {backend}\nRequested {req:+.3} rad    Measured {angle:+.5} rad    Error {err:+.5} rad    {frames} observations\nLimits {} over {steps} physics steps.{env_line}{contact_line}",
                    if ok_lim { "respected" } else { "exceeded" },
                )
            }
        } else {
            w.evidence["reason"]
                .as_str()
                .map(dorobot_studio_core::i18n::tr)
                .unwrap_or_else(|| {
                    dorobot_studio_core::i18n::tr("Run a prepared controller to record its outcome.")
                })
        };
        let status = if let Some(comparison) = &w.transfer_comparison {
            for (id, side, label) in [
                (
                    ids!(previous_change) as &[LiveId],
                    RevisionSide::Previous,
                    if comparison.room.is_some() {
                        "baseline"
                    } else {
                        "previous"
                    },
                ),
                (ids!(current_change), RevisionSide::Current, "current"),
            ] {
                let frame = w.change_frame(side);
                self.root.widget(cx, id).set_visible(cx, frame.is_some());
                if let Some(frame) = frame {
                    let verb = if w.dataset_for(&frame.trial).is_some() {
                        "Replay"
                    } else {
                        "Export"
                    };
                    self.root.button(cx, id).set_text(
                        cx,
                        &format!("{verb} {label} · tick {}", frame.sample_tick),
                    );
                    self.root.button(cx, id).set_enabled(cx, !w.busy());
                }
            }
            comparison.summary.clone()
        } else if let Some(note) = &w.room_pair_note {
            note.clone()
        } else if let Some(diff) = w.comparison {
            format!(
                "Compared with previous matching trial: {diff:+.6} rad. Open the run folder for controller.json, trajectory.json and gpu_frames.json."
            )
        } else if let Some(request) = w.evidence["spec_request_id"].as_str() {
            format!(
                "SPEC request {request} · {} · package {}. Open the run folder for the bridge receipt.",
                w.evidence["spec_skill"]["package"]["source"]
                    .as_str()
                    .unwrap_or(""),
                w.evidence["spec_skill"]["package"]["package_sha256"]
                    .as_str()
                    .unwrap_or("")
            )
        } else if dora_gate {
            if zh_ev {
                "打开运行文件夹可查看 gate_report.json、atomic_composition.json、gpu_frames.json 与 dora.log。".to_owned()
            } else {
                "Open the run folder for gate_report.json, atomic_composition.json, gpu_frames.json and dora.log.".to_owned()
            }
        } else if w.evidence["task_success"].is_boolean() {
            "Open the run folder for controller.json, trajectory.json and gpu_frames.json.".to_owned()
        } else {
            String::new()
        };
        let msg = if w.busy() {
            &w.status
        } else {
            w.error.as_ref().unwrap_or(&status)
        };
        self.label(cx, ids!(status), msg);
        // Export / dataset navigation now lives cleanly in the top ribbon bar (`ev_ribbon_export`),
        // avoiding duplicate primary buttons in the bottom trial switcher bar.
        self.root.widget(cx, ids!(export)).set_visible(cx, false);
        self.root.widget(cx, ids!(replay)).set_visible(cx, false);
        self.label(cx, ids!(detail), room.map_or(text.as_str(), |r| r.detail.as_str()));
        let ev_replay = self.root.metal_replay_view(cx, ids!(ev_replay));
        let ev_replay_aux = self.root.metal_replay_view(cx, ids!(ev_replay_aux));
        if !self.ev_aux_cam_inited {
            ev_replay_aux.set_window(SimViewWindow::TopDown);
            self.ev_aux_cam_inited = true;
        }
        let trace: Vec<_> = w.trace.iter().map(|&x| x as f64).collect();
        let video_disabled = w.evidence["video_trace"].as_bool() == Some(false);
        let expected_vframes = w.evidence["video_frames"]
            .as_u64()
            .or_else(|| w.evidence["gpu_frames"].as_u64())
            .unwrap_or(0) as usize;
        let current_vframes = ev_replay.frame_count().max(self.run_video_frames.len());
        let now = std::time::Instant::now();
        let need_scan = self.run_video_dir != w.selected
            || (w.busy()
                && self
                    .run_video_scan_at
                    .is_none_or(|t| now.duration_since(t).as_millis() >= 250))
            || (expected_vframes > current_vframes && !video_disabled);
        if need_scan {
            self.run_video_dir = w.selected.clone();
            self.run_video_scan_at = Some(now);
            ev_replay.clear_gpu_frames();
            ev_replay_aux.clear_gpu_frames();
            self.run_video_frames.clear();
            self.run_video_shown = None;
            if let Some(dir) = w.selected.as_deref() {
                let gpu_path = dir.join("gpu_frames.json");
                let loaded = if !video_disabled && gpu_path.is_file() {
                    ev_replay.reload_gpu_frames(&gpu_path)
                } else {
                    0
                };
                if loaded > 0 {
                    ev_replay.share_gpu_frames_to(&ev_replay_aux);
                } else {
                    // Read-only fallback for legacy pre-migration runs on disk that only have PNGs.
                    self.run_video_frames = collect_run_video_frames(dir, video_disabled);
                }
            }
            if self.run_video_frames.is_empty() {
                ev_replay.clear_legacy_rgb(cx);
            }
        }
        let has_gpu_video = ev_replay.has_gpu_frames();
        let video_len = if has_gpu_video {
            ev_replay.frame_count()
        } else {
            self.run_video_frames.len()
        };
        let has_video = video_len > 0;
        let has_trace = !trace.is_empty();
        let video_fps = if has_gpu_video && ev_replay.fps() > 0 {
            ev_replay.fps()
        } else {
            w.evidence["video_fps"]
                .as_u64()
                .map(|v| (v as u32).clamp(1, 60))
                .unwrap_or(20)
        };
        let effective_mode = if has_video && !has_trace {
            EvidenceViewMode::Video
        } else if has_video {
            self.ev_view_mode
        } else {
            EvidenceViewMode::Curve
        };
        let show_video = has_selected
            && has_video
            && matches!(effective_mode, EvidenceViewMode::Both | EvidenceViewMode::Video);
        let show_aux_video =
            show_video && has_gpu_video && effective_mode == EvidenceViewMode::Both;
        let show_curve = has_selected
            && has_trace
            && (!has_video || matches!(effective_mode, EvidenceViewMode::Both | EvidenceViewMode::Curve));
        let show_summary = !has_selected
            || effective_mode != EvidenceViewMode::Video
            || !has_video;
        let show_bottom_row = show_curve || show_summary;
        self.root.widget(cx, ids!(ev_quad_top)).set_visible(cx, show_video);
        self.root.widget(cx, ids!(ev_video_box)).set_visible(cx, show_video);
        self.root.widget(cx, ids!(ev_replay)).set_visible(cx, show_video);
        self.root.widget(cx, ids!(ev_aux_card)).set_visible(cx, show_aux_video);
        self.root.widget(cx, ids!(ev_replay_aux)).set_visible(cx, show_aux_video);
        self.root
            .widget(cx, ids!(ev_video_label))
            .set_visible(cx, show_video && !has_gpu_video);
        self.root
            .widget(cx, ids!(ev_quad_bottom))
            .set_visible(cx, show_bottom_row);
        self.root
            .widget(cx, ids!(summary))
            .set_visible(cx, show_summary);
        self.root
            .button(cx, ids!(ev_view_both))
            .set_text(cx, "⊞ 2×2");
        self.root
            .button(cx, ids!(ev_view_video))
            .set_text(cx, if zh_ev { "单屏 3D" } else { "3D" });
        self.root
            .button(cx, ids!(ev_view_curve))
            .set_text(cx, if zh_ev { "仅波形" } else { "Telemetry" });
        self.label(
            cx,
            ids!(ev_video_label),
            if zh_ev {
                "历史静态帧回放"
            } else {
                "Legacy recorded frames"
            },
        );
        self.root.widget(cx, ids!(ev_curve_box)).set_visible(cx, show_curve);
        let rec_opt = w.recording_channels.as_ref();
        let has_stacked_lanes = rec_opt.is_some_and(|r| {
            !r.left_arm.is_empty()
                || !r.right_arm.is_empty()
                || !r.grippers.is_empty()
                || !r.wheels_head.is_empty()
                || !r.tracking_err.is_empty()
        });
        let show_stacked_lanes = show_curve && has_stacked_lanes;
        self.root
            .widget(cx, ids!(ev_lanes_box))
            .set_visible(cx, show_stacked_lanes);
        self.root
            .widget(cx, ids!(ev_lanes_time))
            .set_visible(cx, show_stacked_lanes);
        self.root
            .widget(cx, ids!(trace))
            .set_visible(cx, has_trace && !show_stacked_lanes);
        self.root
            .widget(cx, ids!(ev_scale_bar))
            .set_visible(cx, show_curve && !show_stacked_lanes);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(ev_view_both)), effective_mode == EvidenceViewMode::Both, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(ev_view_video)), effective_mode == EvidenceViewMode::Video, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(ev_view_curve)), effective_mode == EvidenceViewMode::Curve, light);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(ev_view_both)), has_video && has_trace);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(ev_view_video)), has_video);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(ev_view_curve)), has_trace);
        let video_status = if has_gpu_video {
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!("Metal 3D 轨迹已录制 · {} 帧 · {} fps", video_len, video_fps)
            } else {
                format!("Metal 3D trace · {} frames · {} fps", video_len, video_fps)
            }
        } else if has_video {
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!("视频轨迹已录制 · {} 帧 · {} fps", video_len, video_fps)
            } else {
                format!("Video trace · {} frames · {} fps", video_len, video_fps)
            }
        } else if video_disabled {
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                "该任务已关闭视频轨迹录制（仅记录曲线）".into()
            } else {
                "Video trace turned off for this task (curve only)".into()
            }
        } else if lang == dorobot_studio_core::i18n::Language::Chinese {
            "暂无已录制的视频帧".into()
        } else {
            "No video frames recorded".into()
        };
        self.label(cx, ids!(ev_video_status), &video_status);
        self.label(
            cx,
            ids!(trace_label),
            if w.trace_is_tracking_error {
                if zh_ev {
                    "关节跟踪误差 · 弧度"
                } else {
                    "Joint tracking error · radians"
                }
            } else if transfer {
                if zh_ev {
                    "目标表面接触数"
                } else {
                    "Target surface contacts"
                }
            } else if mobile {
                if zh_ev {
                    "RGB 估算距离 · 米"
                } else {
                    "RGB-estimated range · metres"
                }
            } else if zh_ev {
                "实测关节角度 · 弧度"
            } else {
                "Measured joint angle · radians"
            },
        );
        let dt = w
            .recording_channels
            .as_ref()
            .map(|ch| ch.dt_s)
            .unwrap_or(0.01);
        let first_s = w.trace_steps.first().map(|&s| s as f64 * dt);
        let last_s = w.trace_steps.last().map(|&s| s as f64 * dt);
        let (scale_left, scale_right) = if transfer && !trace.is_empty() {
            let sim_s = w.evidence["physics_ticks"].as_f64().unwrap_or_default() * 0.01;
            if zh_ev {
                (
                    format!("最终目标接触数 {:.0}", trace[trace.len() - 1]),
                    format!("已仿真 {sim_s:.1} 秒"),
                )
            } else {
                (
                    format!("Final target contacts {:.0}", trace[trace.len() - 1]),
                    format!("{sim_s:.1} s simulated"),
                )
            }
        } else if mobile && !trace.is_empty() {
            (
                format!("First {:.3} m", trace[0]),
                format!("Last {:.3} m", trace[trace.len() - 1]),
            )
        } else if let (Some(start), Some(end)) = (trace.first(), trace.last()) {
            let total_s = last_s
                .or_else(|| w.evidence["steps"].as_f64().map(|n| n * dt))
                .unwrap_or_else(|| trace.len() as f64 / video_fps.max(1) as f64);
            let start_s = first_s.unwrap_or(dt);
            let goal_hint = w.evidence["requested_delta"]
                .as_f64()
                .map(|g| {
                    if lang == dorobot_studio_core::i18n::Language::Chinese {
                        format!("（目标 {g:+.3} rad）")
                    } else {
                        format!("  (target {g:+.3} rad)")
                    }
                })
                .unwrap_or_default();
            (
                format!("{start_s:.2} s · {start:+.5} rad"),
                format!("{total_s:.2} s · {end:+.5} rad{goal_hint}"),
            )
        } else {
            ("Awaiting completed trajectory".into(), String::new())
        };
        self.label(cx, ids!(scale_start), &scale_left);
        self.label(cx, ids!(scale_end), &scale_right);
        let timeline_len = video_len.max(trace.len());
        let replay_key = (w.selected.clone(), timeline_len);
        if self.run_replay_key.as_ref() != Some(&replay_key) {
            self.run_replay.reset(timeline_len);
            if timeline_len > 0 {
                self.run_replay.seek_index(timeline_len - 1);
            }
            self.run_replay_key = Some(replay_key);
        } else {
            self.run_replay.set_len(timeline_len);
            let step_ms = replay_step_ms(timeline_len, replay_duration(w, has_video), video_fps);
            self.run_replay.advance(now, step_ms);
        }
        let has_timeline = timeline_len > 0;
        if let (Some(bus), Some(dir)) = (bus, w.selected.as_deref()) {
            let (position, camera) = bus
                .evidence
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take_replay_request(dir);
            if let Some(index) = position.filter(|_| has_timeline) {
                self.run_replay.pause();
                let source_len = if has_video { video_len } else { trace.len() };
                self.run_replay
                    .seek_index(map_timeline_index(index, source_len, timeline_len));
            }
            if let Some(view) = camera.filter(|_| has_gpu_video) {
                ev_replay.set_window(metal_replay_view::window_for_camera_name(Some(view)));
            }
        }
        self.root
            .widget(cx, ids!(ev_scrubber_card))
            .set_visible(cx, has_selected && has_timeline);
        self.root
            .widget(cx, ids!(run_scrubber))
            .set_visible(cx, has_selected && has_timeline);

        let video_idx = if has_gpu_video {
            let idx = map_timeline_index(self.run_replay.index, timeline_len, ev_replay.frame_count());
            if show_video {
                ev_replay.sync_external_index(cx, idx, light);
            }
            if show_aux_video {
                ev_replay_aux.sync_external_index(cx, idx, light);
            }
            Some(idx)
        } else if has_video {
            let idx = map_timeline_index(self.run_replay.index, timeline_len, self.run_video_frames.len());
            if show_video {
                let frame_path = &self.run_video_frames[idx];
                if self.run_video_shown.as_ref().map(|(p, i)| (p, *i)) != Some((frame_path, idx)) {
                    if let Ok((fw, fh, rgb)) = dorobot_nexus_native::load_rgb_frame(frame_path) {
                        ev_replay.set_legacy_rgb(cx, fw, fh, &rgb);
                        self.run_video_shown = Some((frame_path.clone(), idx));
                    }
                }
            }
            Some(idx)
        } else {
            None
        };
        let frame_step = video_idx.and_then(|idx| {
            if has_gpu_video {
                ev_replay.frame_step_at(idx)
            } else {
                w.recording_channels
                    .as_ref()
                    .filter(|ch| ch.video_steps.len() == video_len)
                    .and_then(|ch| ch.video_steps.get(idx).copied())
            }
        });
        let curve_idx = sample_for_frame(
            frame_step,
            &w.trace_steps,
            trace.len(),
            self.run_replay.index,
            timeline_len,
        );
        if let (Some(bus), Some(dir)) = (bus, w.selected.as_deref()) {
            if has_timeline {
                let camera = if has_gpu_video {
                    Some(metal_replay_view::camera_name_for_window(
                        ev_replay.window(),
                    ))
                } else {
                    has_video.then_some("operator")
                };
                let tick = frame_step.or_else(|| w.trace_steps.get(curve_idx?).copied());
                bus.evidence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .observe_replay(
                        dir,
                        video_idx.unwrap_or(self.run_replay.index),
                        tick,
                        camera,
                    );
            }
        }
        let clock = if has_timeline {
            let frame_prefix = video_idx
                .map(|vi| {
                    if lang == dorobot_studio_core::i18n::Language::Chinese {
                        format!("帧 {} / {}   ·   ", vi + 1, video_len)
                    } else {
                        format!("frame {} / {}   ·   ", vi + 1, video_len)
                    }
                })
                .unwrap_or_default();
            if let Some(idx) = curve_idx {
                let val = trace[idx];
                if transfer {
                    let total_s = w.evidence["physics_ticks"].as_f64().unwrap_or_default() * 0.01;
                    let t = if let Some(&step) = w.trace_steps.get(idx) {
                        step as f64 * dt
                    } else if trace.len() > 1 {
                        total_s * idx as f64 / (trace.len() - 1) as f64
                    } else {
                        total_s
                    };
                    if zh_ev {
                        format!(
                            "{frame_prefix}{t:.2} 秒   ·   样本 {} / {}   ·   目标表面已放稳 {val:.0} 个",
                            idx + 1,
                            trace.len()
                        )
                    } else {
                        format!("{frame_prefix}{t:.2} s   ·   sample {} / {}   ·   {val:.0} on target", idx + 1, trace.len())
                    }
                } else if mobile {
                    if zh_ev {
                        format!("{frame_prefix}样本 {} / {}   ·   距离 {val:.3} m", idx + 1, trace.len())
                    } else {
                        format!("{frame_prefix}sample {} / {}   ·   range {val:.3} m", idx + 1, trace.len())
                    }
                } else if standing {
                    let sample_time = w
                        .trace_steps
                        .get(idx)
                        .map(|&t| format!("{:.3} s · ", t as f64 * dt))
                        .unwrap_or_default();
                    if zh_ev {
                        format!(
                            "{frame_prefix}{sample_time}样本 {} / {}   ·   肩关节 {val:+.4} rad",
                            idx + 1,
                            trace.len()
                        )
                    } else {
                        format!("{frame_prefix}{sample_time}sample {} / {}   ·   shoulder {val:+.4} rad", idx + 1, trace.len())
                    }
                } else if lang == dorobot_studio_core::i18n::Language::Chinese {
                    format!("{frame_prefix}样本 {} / {}   ·   {val:+.5} rad", idx + 1, trace.len())
                } else {
                    format!("{frame_prefix}sample {} / {}   ·   {val:+.5} rad", idx + 1, trace.len())
                }
            } else if has_trace && frame_step.is_some() {
                let waiting = match (zh_ev, frame_step == Some(0)) {
                    (true, true) => "预热",
                    (false, true) => "Warm-up",
                    (true, false) => "等待首个样本",
                    (false, false) => "Awaiting first sample",
                };
                format!("{frame_prefix}{waiting}")
            } else {
                frame_prefix.trim_end_matches("   ·   ").to_owned()
            }
        } else {
            String::new()
        };
        self.root
            .replay_scrubber(cx, ids!(run_scrubber))
            .sync(cx, &self.run_replay, &clock);
        let goal = (!transfer && !mobile).then(|| w.evidence["requested_delta"].as_f64()).flatten();
        let spark = self.root.spark(cx, ids!(trace));
        spark.set(cx, &trace, goal, 3, light as f32);
        spark.set_cursor(cx, curve_idx);
        if show_stacked_lanes {
            if let Some(rec) = rec_opt {
                let dur = rec.duration_s.max(0.1);
                let cur_t = if let Some(step) = frame_step {
                    step as f64 * rec.dt_s
                } else if timeline_len > 1 {
                    dur * self.run_replay.index as f64 / (timeline_len - 1) as f64
                } else {
                    dur
                };
                self.label(
                    cx,
                    ids!(trace_label),
                    &if zh_ev {
                        format!(
                            "全关节同步遥测时间轴 · {} 关节 · {} 帧",
                            rec.joint_count, rec.sample_count
                        )
                    } else {
                        format!(
                            "Synchronized Joint Telemetry · {} joints · {} frames",
                            rec.joint_count, rec.sample_count
                        )
                    },
                );
                self.label(cx, ids!(ev_lanes_time), &format!("t = {cur_t:.1}s / {dur:.1}s"));
                let lane_ids: [(&[LiveId], &[LiveId], &[LiveId], &[LiveId]); 5] = [
                    (ids!(ev_lane_0), ids!(ev_lbl_0), ids!(ev_val_0), ids!(ev_plot_0)),
                    (ids!(ev_lane_1), ids!(ev_lbl_1), ids!(ev_val_1), ids!(ev_plot_1)),
                    (ids!(ev_lane_2), ids!(ev_lbl_2), ids!(ev_val_2), ids!(ev_plot_2)),
                    (ids!(ev_lane_3), ids!(ev_lbl_3), ids!(ev_val_3), ids!(ev_plot_3)),
                    (ids!(ev_lane_4), ids!(ev_lbl_4), ids!(ev_val_4), ids!(ev_plot_4)),
                ];
                let err_series: Vec<(String, Vec<(f64, f64)>)> = if rec.tracking_err.is_empty() {
                    Vec::new()
                } else {
                    vec![("err".to_owned(), rec.tracking_err.clone())]
                };
                let lane_data: [(&str, &str, &[(String, Vec<(f64, f64)>)]); 5] = [
                    ("左臂 L1–L5", "Left Arm", &rec.left_arm),
                    ("右臂 R1–R5", "Right Arm", &rec.right_arm),
                    ("双夹爪 L/R", "Grippers", &rec.grippers),
                    ("底盘 & 云台", "Base & Head", &rec.wheels_head),
                    ("追踪误差", "Track Error", &err_series),
                ];
                let need_upload = self.ev_lanes_upload_key != w.selected;
                for (i, ((lane_w, lbl_w, val_w, plot_w), (t_zh, t_en, series_list))) in
                    lane_ids.iter().zip(lane_data.iter()).enumerate()
                {
                    let has_series = !series_list.is_empty();
                    self.root.widget(cx, lane_w).set_visible(cx, has_series);
                    if !has_series {
                        continue;
                    }
                    self.label(cx, lbl_w, if zh_ev { t_zh } else { t_en });
                    let plot = self.root.time_series_plot(cx, plot_w);
                    if need_upload {
                        plot.clear();
                        plot.set_auto_scale_y(true);
                        plot.set_window_size(0.0);
                        plot.set_time_range(0.0, dur);
                        for (ci, (name, pts)) in series_list.iter().enumerate() {
                            plot.set_channel_data(ci, name, pts.clone());
                        }
                        plot.recompute_scale(cx);
                    }
                    plot.set_cursor_time(cx, cur_t);
                    let live_vals: Vec<String> = series_list
                        .iter()
                        .take(2)
                        .filter_map(|(name, pts)| {
                            dorobot_studio_core::api::aisle::RecordingChannels::sample_at(pts, cur_t)
                                .map(|v| {
                                    if i == 4 {
                                        format!("{v:.3} rad")
                                    } else {
                                        let short = name.split('_').next().unwrap_or(name);
                                        format!("{short}:{v:+.2}")
                                    }
                                })
                        })
                        .collect();
                    self.label(cx, val_w, &live_vals.join(" "));
                }
                if need_upload {
                    self.ev_lanes_upload_key = w.selected.clone();
                }
                self.label(
                    cx,
                    ids!(scale_start),
                    if zh_ev {
                        "提示：在任意波形泳道上点击或拖拽即可同步定位 3D 回放与全部关节时刻"
                    } else {
                        "Tip: Click or drag any lane to scrub the 3D replay and all joints in sync"
                    },
                );
                self.label(cx, ids!(scale_end), "");
            }
        }
        // Only highlight Diagnose & Fix as primary blue when the trial failed;
        // on Passed trials, keep Export episode / Open in Replay as the single primary CTA.
        let promote_diag: f64 = if w.evidence["task_success"] == false { 1.0 } else { 0.0 };
        let mut diag_btn = self.root.widget(cx, ids!(diagnose_ev));
        script_apply_eval!(cx, diag_btn, {
            draw_bg +: { light: #(light), promote: #(promote_diag) }
            draw_text +: { light: #(light), promote: #(promote_diag) }
        });
        let show_sidebar =
            self.ev_history_open && !w.show_evaluation && !w.show_device && w.decision.is_none();
        self.root
            .widget(cx, ids!(ev_history_list))
            .set_visible(cx, show_sidebar);
        if show_sidebar {
            self.root.run_history_list(cx, ids!(ev_history_list)).sync(
                cx,
                &w.history,
                w.selected.as_ref(),
                light,
            );
        }
        let pos = w
            .history
            .iter()
            .position(|p| Some(p) == w.selected.as_ref());
        let history_key = (
            w.history.len(),
            w.selected.clone(),
            dorobot_studio_core::i18n::language_revision(),
        );
        if self.history_labels_key != history_key {
            self.history_labels_key = history_key;
            let drop = self.root.drop_down(cx, ids!(trial_selector));
            if w.history.is_empty() {
                drop.set_labels(cx, vec![dorobot_studio_core::i18n::tr("No recorded runs")]);
                drop.set_selected_item(cx, 0);
                drop.set_disabled(cx, true);
            } else {
                let labels = w
                    .history
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let raw = p.file_name().and_then(|s| s.to_str()).unwrap_or("run");
                        let short = raw
                            .split_once('-')
                            .filter(|(head, rest)| {
                                head.len() >= 10
                                    && head.bytes().all(|b| b.is_ascii_digit())
                                    && !rest.is_empty()
                            })
                            .map_or(raw, |(_, rest)| rest);
                        dorobot_studio_core::i18n::tr(&format!("Run {} · {short}", i + 1))
                    })
                    .collect();
                drop.set_labels(cx, labels);
                drop.set_selected_item(cx, pos.unwrap_or(0));
                drop.set_disabled(cx, false);
            }
        }
        for id in [ids!(previous) as &[LiveId], ids!(next), ids!(folder)] {
            frame::sync_icon_button(cx, &self.root.widget(cx, id), light);
        }
        self.root
            .button(cx, ids!(previous))
            .set_enabled(cx, !w.busy() && pos.is_some_and(|i| i > 0));
        self.root.button(cx, ids!(next)).set_enabled(
            cx,
            !w.busy() && pos.is_some_and(|i| i + 1 < w.history.len()),
        );
        self.root
            .button(cx, ids!(folder))
            .set_enabled(cx, !w.busy() && w.selected.is_some());
    }

    fn sync_evidence_decision(
        &mut self,
        cx: &mut Cx,
        dir: &PathBuf,
        receipt: &serde_json::Value,
    ) {
        self.root.button(cx, ids!(trial_mode)).set_enabled(cx, true);
        self.label(
            cx,
            ids!(context_label),
            "Onboard policy observations",
        );
        self.label(
            cx,
            ids!(decision_title),
            match receipt["identical_inputs"].as_bool() {
                Some(true) => "Both revisions received identical RGB, encoders and timestamps",
                Some(false) => "The recorded policy inputs differ",
                None => "Recorded policy observation",
            },
        );
        for (side, label, view, name) in [
            (
                "previous",
                ids!(prev_label) as &[LiveId],
                ids!(prev_rgb) as &[LiveId],
                "Previous",
            ),
            ("current", ids!(curr_label), ids!(curr_rgb), "Current"),
        ] {
            let row = &receipt["views"][side];
            self.root.widget(cx, view).set_visible(cx, row.is_object());
            let content = if row.is_object() {
                format!(
                    "{name} revision · physics tick {} · {} s",
                    row["tick"],
                    row["stamp_ns"].as_u64().unwrap_or(0) as f64 / 1e9
                )
            } else {
                format!("{name} revision · no retained exposure")
            };
            self.label(cx, label, &content);
            if row.is_object() && self.decision_preview.as_ref() != Some(dir) {
                let camera = self.root.video_player(cx, view);
                if let Some(mut player) = camera.borrow_mut() {
                    player.clear(cx);
                    if let Ok(rgb) = std::fs::read(dir.join(format!("{side}.rgb"))) {
                        let width = row["width"].as_u64().unwrap_or(1440) as usize;
                        let height = row["height"].as_u64().unwrap_or(360) as usize;
                        if width.checked_mul(height).and_then(|n| n.checked_mul(3))
                            == Some(rgb.len())
                        {
                            player.set_frame(cx, width, height, &rgb);
                        }
                    }
                };
            }
        }
        self.decision_preview = Some(dir.clone());
        self.label(cx, ids!(status), "");
    }

    fn sync_evidence_evaluation(&mut self, cx: &mut Cx, w: &Workbench) {
        let result = &w.evaluation;
        let comparing = result["comparison"] == true;
        let g1 = result["profile"] == "g1-standing-reach-v1" || result["robot"] == "G1";
        let robot_lbl = result["robot"].as_str().unwrap_or("");
        self.label(
            cx,
            ids!(context_label),
            if !robot_lbl.is_empty() {
                "Nexus simulation   /   Batch evaluation"
            } else {
                "Nexus simulation   /   Batch evaluation"
            },
        );
        let has_archive = !self
            .root
            .text_input(cx, ids!(archive_path))
            .text()
            .trim()
            .is_empty();
        let has_baseline = !self
            .root
            .text_input(cx, ids!(baseline_path))
            .text()
            .trim()
            .is_empty();
        self.root
            .button(cx, ids!(verify_archive))
            .set_enabled(cx, !w.busy() && has_archive);
        self.root
            .button(cx, ids!(compare_archives))
            .set_enabled(cx, !w.busy() && has_archive && has_baseline);
        let failures = result[if comparing { "changes" } else { "failures" }].as_array();
        self.root.button(cx, ids!(earlier_failure)).set_text(
            cx,
            if comparing {
                "Previous case"
            } else {
                "Previous failure"
            },
        );
        self.root.button(cx, ids!(later_failure)).set_text(
            cx,
            if comparing {
                "Next case"
            } else {
                "Next failure"
            },
        );
        let count = failures.map_or(0, Vec::len);
        self.root
            .widget(cx, ids!(failure_bar))
            .set_visible(cx, count > 1);
        self.root
            .button(cx, ids!(earlier_failure))
            .set_enabled(cx, w.failure_index > 0);
        self.root
            .button(cx, ids!(later_failure))
            .set_enabled(cx, w.failure_index + 1 < count);
        if comparing {
            let counts = &result["counts"];
            let archive_id = |side: &str| {
                result[side]["archive_sha256"]
                    .as_str()
                    .and_then(|s| s.get(..8))
                    .unwrap_or("?")
            };
            let mut detail = format!(
                "Baseline {} · {} of {} passed\nCandidate {} · {} of {} passed\nBoth passed {} · gained {} · lost {} · both failed {} · unverified {}",
                archive_id("baseline"),
                result["baseline"]["successes"],
                result["cases"],
                archive_id("candidate"),
                result["candidate"]["successes"],
                result["cases"],
                counts["both_passed"],
                counts["improved"],
                counts["regressed"],
                counts["both_failed"],
                counts["unverified"]
            );
            let receipts = [
                result["baseline"]["archive_integrity"].as_str(),
                result["candidate"]["archive_integrity"].as_str(),
            ];
            if receipts.contains(&Some("Local output receipt")) {
                detail.push_str("\nIncludes a locally supplied camera archive receipt.");
            } else if receipts == [Some("Published Studio output digest"); 2] {
                detail.push_str("\nBoth camera archives match published digests.");
            }
            self.label(cx, ids!(cohort_verdict), "Matched cohort comparison");
            self.label(cx, ids!(cohort_detail), &detail);
            let selected = failures.and_then(|v| v.get(w.failure_index));
            let detail = selected
                .map(|row| {
                    let identity = if g1 {
                        let recipe = &row["recipe"];
                        format!(
                            "impact {} kg at {} m/s · offset {} m",
                            recipe["mass_kg"], recipe["speed_m_s"], recipe["lateral_m"]
                        )
                    } else {
                        format!("seed {}", row["seed"])
                    };
                    let verdict = match row["outcome"].as_str() {
                        Some("improved") => "Candidate gained this case",
                        Some("regressed") => "Candidate lost this case",
                        _ => "Incomplete evidence",
                    };
                    let mut lines = vec![format!(
                        "{verdict} · {} of {count}\nBaseline case {} · candidate case {} · {identity}",
                        w.failure_index + 1,
                        row["baseline_index"],
                        row["candidate_index"]
                    )];
                    for (key, label) in [
                        ("baseline_reasons", "Baseline"),
                        ("candidate_reasons", "Candidate"),
                    ] {
                        if let Some(reasons) = row[key].as_array() {
                            for reason in reasons.iter().filter_map(|v| v.as_str()) {
                                lines.push(format!("{label} · {reason}"));
                            }
                        }
                    }
                    lines.join("\n")
                })
                .unwrap_or_else(|| "All paired cases have matching verified outcomes.".into());
            self.label(cx, ids!(failure_detail), &detail);
            return;
        }
        let (title, mut detail) = if result["cases"].is_number() {
            let title = if result["split"] == "development" {
                "Development results"
            } else if result["split"] == "matched" {
                "Matched evaluation"
            } else if result["qualified"] == true {
                "Qualified"
            } else {
                "Qualification failed"
            };
            (
                title,
                if g1 {
                    format!(
                        "{} of {} passed · {} verified traces\n{} measured guard bypasses{}",
                        result["successes"],
                        result["cases"],
                        result["verified"],
                        result["verified_guard_bypasses"],
                        result["requirement"]
                            .as_u64()
                            .map(|n| format!(" · {n} required"))
                            .unwrap_or_default()
                    )
                } else {
                    format!(
                        "{} of {} passed · 95% Wilson interval {:.1}–{:.1}%\n{} verified trials · {} measured guard bypasses{}",
                        result["successes"],
                        result["cases"],
                        result["interval_95"][0].as_f64().unwrap_or(0.) * 100.,
                        result["interval_95"][1].as_f64().unwrap_or(0.) * 100.,
                        result["verified"],
                        result["verified_guard_bypasses"],
                        result["requirement"]
                            .as_u64()
                            .map(|n| format!(" · {n} required"))
                            .unwrap_or_default()
                    )
                },
            )
        } else {
            ("No evaluation selected", String::new())
        };
        if let (Some(count), Some(receipt)) = (
            result["release_exposures"].as_u64(),
            result["archive_integrity"].as_str(),
        ) {
            detail.push_str(&format!("\n{count} camera packets · {receipt}"));
        }
        self.label(cx, ids!(cohort_verdict), title);
        self.label(cx, ids!(cohort_detail), &detail);
        let failure = failures
            .and_then(|v| v.get(w.failure_index))
            .map(|row| {
                let reasons = row["reasons"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                format!(
                    "Failure {} of {count} · case {}{}\n{reasons}",
                    w.failure_index + 1,
                    row["index"],
                    row["seed"]
                        .as_u64()
                        .map(|s| format!(" · seed {s}"))
                        .unwrap_or_default()
                )
            })
            .unwrap_or_default();
        self.label(cx, ids!(failure_detail), &failure);
    }
}

#[cfg(test)]
mod tests {
    use super::{replay_step_ms, sample_for_frame};

    #[test]
    fn standing_warmup_never_shows_future_measurements() {
        let steps = (1..=100).map(|n| n * 20).collect::<Vec<u64>>();
        let at = |tick| sample_for_frame(Some(tick), &steps, steps.len(), 21, 221);
        assert_eq!(at(0), None);
        assert_eq!(at(1), None);
        assert_eq!(at(20), Some(0));
        assert_eq!(at(41), Some(1));
        assert_eq!(at(2000), Some(99));
        assert_eq!(sample_for_frame(None, &[], 5, 2, 5), Some(2));
        assert_eq!(replay_step_ms(221, Some(11.0), 20), 50);
    }

    #[test]
    fn a_video_trace_replays_in_simulated_time_at_any_recorded_rate() {
        // 121 physics steps of 10 ms: 1.2 s from the first sample to the last.
        let total = |timeline_len: usize, fps: u32| {
            replay_step_ms(timeline_len, Some(1.2), fps) * (timeline_len as u64 - 1)
        };
        assert_eq!(total(25, 5), 1200); // 7 frames, timeline follows the 25 curve samples
        assert_eq!(total(25, 10), 1200); // 13 frames
        assert_eq!(total(25, 20), 1200); // 25 frames
        assert_eq!(total(41, 30), 1200); // 41 frames
        assert_eq!(total(121, 60), 1200); // a frame per step: 10 ms, below one display frame
    }

    #[test]
    fn without_a_finished_run_the_pace_follows_the_recorded_rate() {
        assert_eq!(replay_step_ms(14, None, 20), 50);
        assert_eq!(replay_step_ms(14, None, 10), 100);
        assert_eq!(replay_step_ms(14, None, 60), 16);
        assert_eq!(replay_step_ms(1, Some(1.2), 20), 50);
    }
}
