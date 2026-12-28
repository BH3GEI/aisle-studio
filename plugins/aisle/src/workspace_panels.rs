//! Robot, Scene, and Task workspace panel synchronization.
use super::*;

impl Panel {
    pub(crate) fn sync_task(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        robot_caps: RobotCapabilities,
        light: f64,
        transfer: bool,
        mobile: bool,
    ) {
        if !self.providers_checked {
            self.providers_checked = true;
            let has_agent = has_cli("codex") || has_cli("claude") || has_cli("octos");
            let hint = if has_agent {
                ""
            } else {
                "Connect a coding agent in Agent setup, or generate a local baseline controller."
            };
            self.root.widget(cx, ids!(author_hint)).set_visible(cx, !hint.is_empty());
            if !hint.is_empty() {
                self.label(cx, ids!(author_hint), hint);
            }
        }
        self.skill_sync(cx, w);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(onboard)), w.onboard_context, light);
        // One video-trace setting, three switches: keep the task's own switch (Scene binding)
        // in step with the one below and the one on the Run inspector.
        self.root
            .task_binding(cx, ids!(project_task))
            .reflect_video_trace(cx, w.robot, w.record_video, w.record_video_fps);
        frame::sync_nav_button(
            cx,
            &self.root.widget(cx, ids!(task_record_toggle)),
            w.record_video,
            light,
        );
        let zh = dorobot_studio_core::i18n::language() == dorobot_studio_core::i18n::Language::Chinese;
        let lang_rev = dorobot_studio_core::i18n::language_revision();
        if self.ribbon_menu_lang_rev != lang_rev {
            self.ribbon_menu_lang_rev = lang_rev;
            let items = if zh {
                vec![
                    "任务".into(),
                    "打开任务文件…".into(),
                    "另存任务文件…".into(),
                    "AI 生成当前任务策略".into(),
                    "离线生成基线策略".into(),
                    "前往「自动学习与验收」".into(),
                ]
            } else {
                vec![
                    "Task".into(),
                    "Open task file…".into(),
                    "Save task file as…".into(),
                    "Synthesize with Agent".into(),
                    "Generate baseline".into(),
                    "Open Learn & Verify".into(),
                ]
            };
            let dd = self.root.drop_down(cx, ids!(task_menu));
            dd.set_labels(cx, items);
            dd.set_selected_item(cx, 0);
        }
        controls::sync_ribbon_menu(cx, &self.root.widget(cx, ids!(task_menu)), light);
        for id in [
            ids!(task_ribbon_ai) as &[LiveId],
            ids!(task_ribbon_base),
            ids!(task_ribbon_rsi),
        ] {
            controls::sync_ribbon_btn(cx, &self.root.widget(cx, id), false, light);
            self.root.button(cx, id).set_enabled(cx, !w.busy());
        }
        controls::sync_ribbon_primary(cx, &self.root.widget(cx, ids!(next_run)), light);
        for id in [
            ids!(expand_instruction_btn) as &[LiveId],
            ids!(task_open_file_btn),
            ids!(task_save_file_btn),
            ids!(older),
            ids!(newer),
        ] {
            frame::sync_icon_button(cx, &self.root.widget(cx, id), light);
        }
        frame::sync_nav_button(
            cx,
            &self.root.widget(cx, ids!(expand_instruction_btn)),
            self.task_full_text_open,
            light,
        );
        self.root
            .widget(cx, ids!(model_card))
            .set_visible(cx, !self.task_full_text_open);
        let mut ed = self.root.widget(cx, ids!(editor));
        if self.task_full_text_open {
            script_apply_eval!(cx, ed, { width: mod.turtle.Fill });
        } else {
            script_apply_eval!(cx, ed, { width: 394 });
        }
        self.root.button(cx, ids!(task_record_toggle)).set_text(
            cx,
            match (zh, w.record_video) {
                (true, true) => "视频轨迹 · 开启",
                (true, false) => "视频轨迹 · 关闭",
                (false, true) => "Video trace · On",
                (false, false) => "Video trace · Off",
            },
        );
        self.root
            .button(cx, ids!(task_record_toggle))
            .set_enabled(cx, !w.busy());
        self.root
            .button(cx, ids!(task_video_fps_btn))
            .set_text(cx, &format!("{} fps", w.record_video_fps));
        self.root
            .button(cx, ids!(task_video_fps_btn))
            .set_enabled(cx, w.record_video && !w.busy());
        self.root
            .button(cx, ids!(task_open_file_btn))
            .set_enabled(cx, !w.busy());
        self.root
            .button(cx, ids!(task_save_file_btn))
            .set_enabled(cx, !w.busy());
        self.root.widget(cx, ids!(controller_section)).set_visible(cx, w.prepared.is_some());
        self.root.widget(cx, ids!(revision_history)).set_visible(cx, w.revisions.len() > 1);

        let capture = w.plan["scene_observation"]["files"]["onboard-head.rgb"].is_string();
        let reviewing = w.controller_diff.is_some();
        let review = self.root.button(cx, ids!(review_controller));
        review.set_visible(cx, w.prepared.is_some());
        review.set_enabled(cx, w.prepared.is_some() && !w.busy());
        review.set_text(cx, if reviewing { "Close review" } else { "Review changes" });
        self.root.widget(cx, ids!(diff_scroll)).set_visible(cx, reviewing);
        if let Some(report) = &w.controller_diff {
            self.label(cx, ids!(controller_changes), report["display"].as_str().unwrap_or(""));
        }
        self.root.widget(cx, ids!(robot)).set_visible(cx, !capture && !reviewing);
        self.root
            .widget(cx, ids!(onboard_photo))
            .set_visible(cx, capture && !reviewing);
        self.label(
            cx,
            ids!(preview_title),
            if reviewing {
                "Controller changes"
            } else if capture {
                "Head camera at task authoring"
            } else {
                "Robot preview"
            },
        );
        let inputs = &w.plan["scene_observation"]["author_input"];
        let label = match (inputs["provider"].as_str(), inputs["images"].as_array()) {
            (Some("codex"), Some(images)) if images.len() == 3 => "Sent to Codex · Head and both wrist images plus measured positions",
            (Some("octos-deepseek"), Some(images)) if images.is_empty() => "Sent to agent · Positions measured from onboard RGB",
            _ => "",
        };
        self.root.widget(cx, ids!(author_inputs)).set_visible(cx, !reviewing && !label.is_empty());
        self.label(cx, ids!(author_inputs), label);
        let draft = (w.robot, w.prepared.clone());
        if self.draft.as_ref() != Some(&draft) {
            self.root
                .text_input(cx, ids!(instruction))
                .set_text(cx, &w.task);
            let photo = self.root.video_player(cx, ids!(onboard_photo));
            photo.clear(cx);
            if capture {
                if let Some(raw) = w
                    .prepared
                    .as_ref()
                    .and_then(|p| std::fs::read(p.with_file_name("onboard-head.rgb")).ok())
                {
                    if raw.len() == 480 * 360 * 3 {
                        photo.set_frame(cx, 480, 360, &raw);
                    }
                }
            }
            self.draft = Some(draft);
        }
        let lang_now = dorobot_studio_core::i18n::language();
        let zh_now = lang_now == dorobot_studio_core::i18n::Language::Chinese;
        let mut detail = if w.plan.is_null() {
            if zh_now {
                "请在上方描述任务或从「场景绑定」中选择任务，然后生成控制器。".into()
            } else {
                "Describe a task or select one from Scene binding, then synthesize or generate a controller.".into()
            }
        } else if w.plan["kind"].as_str() == Some("dora-skill") {
            let pkg = &w.plan["spec_skill"]["package"];
            let sid = pkg["scenario_id"]
                .as_str()
                .or_else(|| pkg["name"].as_str())
                .unwrap_or("");
            let raw_title = pkg["title"]
                .as_str()
                .or_else(|| pkg["name"].as_str())
                .unwrap_or("Local Policy");
            let title =
                dorobot_studio_core::api::skill_registry::friendly_scenario_title(sid, raw_title, zh_now);
            let rev_i = w.revision_index().unwrap_or(0) + 1;
            let rev_n = w.revisions.len();
            let gate_part = match (
                pkg["gate"]["passed_count"].as_u64(),
                pkg["gate"]["trials"].as_u64(),
            ) {
                (Some(p), Some(n)) if n > 0 => {
                    if zh_now {
                        format!("扰动验收 {p}/{n} 通过 · ")
                    } else {
                        format!("Verified {p}/{n} · ")
                    }
                }
                _ => String::new(),
            };
            if zh_now {
                format!("✓ 已验证本地策略 · {title}\n{gate_part}可离线运行 · 版本 {rev_i}/{rev_n}")
            } else {
                format!("✓ Verified local policy · {title}\n{gate_part}Offline ready · revision {rev_i}/{rev_n}")
            }
        } else if transfer {
            let targets = w.plan["color_order"]
                .as_str()
                .map(|s| s.trim().replace(',', " → "))
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    w.plan["target_objects"].as_array().and_then(|arr| {
                        let names: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                        (!names.is_empty()).then(|| names.join(" → "))
                    })
                });
            let raw_model = w.plan["policy_model"].as_str().unwrap_or("Baseline");
            let model = if zh_now && raw_model.eq_ignore_ascii_case("Baseline") {
                "基线控制器"
            } else {
                raw_model
            };
            let rev_i = w.revision_index().unwrap_or(0) + 1;
            let rev_n = w.revisions.len();
            let prefix = targets.map(|t| format!("{t} · ")).unwrap_or_default();
            if zh_now {
                format!(
                    "工作区搬运策略{}\n{prefix}{model} · 版本 {rev_i}/{rev_n}",
                    if w.plan["wrist_clearance"] == true {
                        " · 腕部净空保护"
                    } else {
                        ""
                    },
                )
            } else {
                format!(
                    "Workspace transfer policy{}\n{prefix}{model} · revision {rev_i}/{rev_n}",
                    if w.plan["wrist_clearance"] == true {
                        " · Wrist clearance"
                    } else {
                        ""
                    },
                )
            }
        } else if mobile {
            let raw_model = w.plan["policy_model"].as_str().unwrap_or("");
            if zh_now {
                format!(
                    "视觉接近 · 停止距离 {:.2} m\n{raw_model} · 版本 {}/{}",
                    w.plan["standoff_m"].as_f64().unwrap_or_default(),
                    w.revision_index().unwrap_or(0) + 1,
                    w.revisions.len()
                )
            } else {
                format!(
                    "Visual approach · stop at {:.2} m\n{raw_model} · revision {}/{}",
                    w.plan["standoff_m"].as_f64().unwrap_or_default(),
                    w.revision_index().unwrap_or(0) + 1,
                    w.revisions.len()
                )
            }
        } else {
            let lang = dorobot_studio_core::i18n::language();
            let ready_lbl = dorobot_studio_core::i18n::text(lang, "✓ Ready to run");
            let rev_lbl = dorobot_studio_core::i18n::text(lang, "revision");
            let gains = match (w.plan["kp"].as_f64(), w.plan["kd"].as_f64()) {
                (Some(kp), Some(kd)) => format!("   ·   Kp {kp:.1}  Kd {kd:.2}"),
                _ => String::new(),
            };
            format!(
                "{ready_lbl}   ·   {}   ·   {}\n{:+.3} rad{gains}\n{}   ·   {rev_lbl} {}/{}",
                w.robot.name(),
                w.plan["joint"].as_str().unwrap_or(""),
                w.plan["delta_rad"].as_f64().unwrap_or_default(),
                w.plan["policy_model"]
                    .as_str()
                    .or_else(|| w.plan["provider"].as_str())
                    .unwrap_or("Baseline"),
                w.revision_index().unwrap_or(0) + 1,
                w.revisions.len()
            )
        };
        if let Some(request) = w.plan["revision_instruction"].as_str() {
            detail.push_str(&format!("\nRevision request · {request}"));
        } else if let Some(request) = w.plan["preparation_instruction"].as_str() {
            detail.push_str(&format!("\nRequested posture · {request}"));
        }
        if w.plan["track_grasp"] == true {
            detail.push_str("\nWrist-guided interception during descent");
        }
        if let Some(cap) = w.plan["max_forward_speed_m_s"].as_f64() {
            detail.push_str(&format!("\nForward speed limit · {cap:.3} m/s"));
        }
        if let Some(reason) = w.plan["pickup_revision"]["rationale"].as_str() {
            let revision = &w.plan["pickup_revision"];
            let label = |v: &str| {
                if v == "wrist-agreement-v1" {
                    "wrist agreement"
                } else {
                    "unique detection per view"
                }
            };
            if let (Some(before), Some(after)) = (
                revision["previous_association"].as_str(),
                revision["grasp_association"].as_str(),
            ) {
                detail.push_str(&format!(
                    "\nPickup rule · {} → {}\n{reason}",
                    label(before),
                    label(after)
                ));
            }
        }
        if let Some(target) = w.plan["trunk_yaw_rad"].as_f64() {
            detail.push_str(&format!("\nTrunk yaw · {:.1}°", target.to_degrees()));
        }
        if let Some(target) = w.plan["trunk_pitch_rad"].as_f64() {
            detail.push_str(&format!(
                "\nUpright trunk · waist pitch target {target:+.2} rad"
            ));
        }
        if let (Some(checkpoint), Some(dataset)) = (
            w.plan["grasp_checkpoint"].as_str(),
            w.plan["training_dataset"].as_str(),
        ) {
            detail.push_str(&format!(
                "\nWrist detector {} · dataset {}",
                checkpoint.get(..8).unwrap_or(checkpoint),
                dataset.get(..8).unwrap_or(dataset)
            ));
        }
        if let Some(n) = w.plan["scene_observation"]["visible"].as_u64() {
            detail.push_str(&format!(
                "\nAuthored from onboard RGB · {n} objects localized"
            ));
        }
        self.label(cx, ids!(detail), &detail);
        self.root
            .widget(cx, ids!(onboard))
            .set_visible(cx, robot_caps.supports_onboard_rgb);
        let onboard = self.root.button(cx, ids!(onboard));
        onboard.set_enabled(cx, !w.busy());
        onboard.set_text(
            cx,
            if w.onboard_context {
                "Onboard RGB on"
            } else {
                "Onboard RGB off"
            },
        );
        let index = w.revision_index();
        self.root.button(cx, ids!(older)).set_enabled(
            cx,
            !w.busy() && !w.revisions.is_empty() && index.is_none_or(|i| i > 0),
        );
        self.root.button(cx, ids!(newer)).set_enabled(
            cx,
            !w.busy()
                && !w.revisions.is_empty()
                && index.is_none_or(|i| i + 1 < w.revisions.len()),
        );
        self.root.widget(cx, ids!(revision_actions)).set_visible(
            cx,
            w.evidence["robot"].as_str() == Some(w.robot.name())
                && w.evidence["task_success"].is_boolean(),
        );
        self.root.button(cx, ids!(revise_codex)).set_enabled(cx, !w.busy());
        self.model(cx, w);
        for id in [ids!(reference), ids!(codex)] {
            self.root.button(cx, id).set_enabled(cx, !w.busy());
        }
    }

    pub(crate) fn sync_robot(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        robot_caps: RobotCapabilities,
        light: f64,
        _standing: bool,
        _transfer: bool,
        _mobile: bool,
    ) {
        if self.joint_robot.is_some_and(|robot| robot != w.robot) {
            self.joint_robot = None;
            self.robot_mode = RobotMode::Model;
        }
        let zh_r = dorobot_studio_core::i18n::language() == dorobot_studio_core::i18n::Language::Chinese;
        let lang_rev = dorobot_studio_core::i18n::language_revision();
        if self.ribbon_menu_lang_rev != lang_rev {
            self.ribbon_menu_lang_rev = lang_rev;
            let items = if zh_r {
                vec![
                    "机器人".into(),
                    "切换 Adora Nano · 双臂 (17 DOF)".into(),
                    "切换 Unitree G1 · 人形 (29 DOF)".into(),
                    "检验 URDF 模型".into(),
                    "清除相机标定覆盖".into(),
                ]
            } else {
                vec![
                    "Robot".into(),
                    "Adora Nano · Dual-Arm (17 DOF)".into(),
                    "Unitree G1 · Humanoid (29 DOF)".into(),
                    "Inspect URDF model".into(),
                    "Clear camera override".into(),
                ]
            };
            let dd = self.root.drop_down(cx, ids!(robot_menu));
            dd.set_labels(cx, items);
            dd.set_selected_item(cx, 0);
        }
        controls::sync_ribbon_menu(cx, &self.root.widget(cx, ids!(robot_menu)), light);
        for (id, mode) in [
            (ids!(robot_mode) as &[LiveId], RobotMode::Model),
            (ids!(joint_mode), RobotMode::Joints),
            (ids!(cameras_mode), RobotMode::Cameras),
            (ids!(hardware_mode), RobotMode::Hardware),
        ] {
            controls::sync_ribbon_btn(cx, &self.root.widget(cx, id), self.robot_mode == mode, light);
        }
        controls::sync_ribbon_btn(cx, &self.root.widget(cx, ids!(robot_ribbon_inspect)), false, light);
        self.root.button(cx, ids!(robot_ribbon_inspect)).set_enabled(cx, !w.busy());
        controls::sync_ribbon_primary(cx, &self.root.widget(cx, ids!(next_scene)), light);
        let robot_choice = self.root.drop_down(cx, ids!(robot_choice));
        let robot_idx = match w.robot {
            Robot::Nano => 0,
            Robot::G1 => 1,
        };
        if robot_choice.selected_item() != robot_idx {
            robot_choice.set_selected_item(cx, robot_idx);
        }
        robot_choice.set_disabled(cx, w.busy());
        let hardware = self.robot_mode == RobotMode::Hardware;
        let cameras = self.robot_mode == RobotMode::Cameras;
        let joints = self.robot_mode == RobotMode::Joints;
        self.root.widget(cx, ids!(row)).set_visible(cx, !hardware);
        self.root.widget(cx, ids!(device)).set_visible(cx, hardware);
        self.root.widget(cx, ids!(fixture_controls)).set_visible(cx, self.robot_mode == RobotMode::Model);
        self.root.widget(cx, ids!(joint_card)).set_visible(cx, joints);
        self.root.widget(cx, ids!(calibration)).set_visible(cx, cameras);
        self.label(
            cx,
            ids!(robot_heading),
            match self.robot_mode {
                RobotMode::Model => "Robot setup",
                RobotMode::Joints => "Joint limits",
                RobotMode::Cameras => "Onboard calibration",
                RobotMode::Hardware => "Hardware preflight",
            },
        );
        if hardware {
            self.device_panel(cx, w, true);
            return;
        }
        if cameras {
            let has_cal = robot_caps.supports_camera_calibration;
            for id in [ids!(calibration_path) as &[LiveId], ids!(browse_calibration), ids!(import_calibration)] {
                self.root.widget(cx, id).set_visible(cx, has_cal);
            }
            // An import cannot start while a job runs, so neither button offers one then.
            self.root.button(cx, ids!(import_calibration)).set_enabled(cx, !w.busy());
            self.root.button(cx, ids!(browse_calibration)).set_enabled(cx, !w.busy());
            self.root
                .widget(cx, ids!(clear_calibration))
                .set_visible(cx, has_cal && !w.robot_calibration.is_null());
            self.root.button(cx, ids!(clear_calibration)).set_enabled(cx, !w.busy());
            let mut lines = Vec::new();
            if !has_cal {
                lines.push(robot_caps.calibration_note.to_string());
            } else {
                let profile = if w.robot_calibration.is_null() {
                    &w.room_info["settings"]
                } else {
                    &w.robot_calibration
                };
                lines.push(
                    profile["calibration_source"]
                        .as_str()
                        .unwrap_or("URDF camera defaults")
                        .to_owned(),
                );
                for &(name, label) in robot_caps.camera_mounts {
                    let check = &profile["camera_mount_checks"][name];
                    lines.push(match check["max_check_px"].as_f64() {
                        Some(error) => {
                            format!("{label} · {error:.2} px max on {} check points", check["check_points"])
                        }
                        // A surveyed camera is described by the survey, not by the defaults.
                        None => capabilities::surveyed_camera_line(label, &profile["cameras"][name])
                            .unwrap_or_else(|| match name {
                                "head" => format!("{label} · 640×480 RGB-D · FOV 69° · head_tilt"),
                                "left_wrist" => format!("{label} · 640×480 RGB · FOV 64° · left_wrist_cam"),
                                "right_wrist" => format!("{label} · 640×480 RGB · FOV 64° · right_wrist_cam"),
                                _ => format!("{label} · 640×480 RGB · URDF default mount"),
                            }),
                    });
                }
                if w.robot_calibration.is_null() && profile["cameras"].is_object() {
                    lines.push("Camera mounts loaded from the active workspace survey.".into());
                }
            }
            self.label(cx, ids!(calibration_detail), &lines.join("\n"));
        }
        self.model(cx, w);
        self.sync_joint_inspector(cx, w, joints);
        self.root.button(cx, ids!(inspect)).set_enabled(cx, !w.busy());
        let inspected = w.scene["robot"].as_str() == Some(w.robot.name())
            && w.scene["joint_count"].as_u64().is_some();
        let lang = dorobot_studio_core::i18n::language();
        let ballast_note = match w.robot {
            Robot::Nano => {
                if lang == dorobot_studio_core::i18n::Language::Chinese {
                    "\n总质量 10.99 kg · +5.0 kg 底盘配重 · 质心 −4.76 cm"
                } else {
                    "\n10.99 kg total · +5.0 kg chassis ballast · CoM −4.76 cm"
                }
            }
            Robot::G1 => "",
        };
        let summary_text = if inspected {
            let jc = w.scene["joint_count"].as_u64().unwrap_or(0);
            let mc = w.scene["mesh_count"].as_u64().unwrap_or(0);
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!("{jc} 个可动关节 · {mc} 个网格资产{ballast_note}")
            } else {
                format!("{jc} movable joints · {mc} mesh assets{ballast_note}")
            }
        } else {
            let base = match w.robot {
                Robot::Nano => dorobot_studio_core::i18n::text(
                    lang,
                    "17 movable joints · 28 visual STLs · click Inspect model to hash URDF",
                ),
                Robot::G1 => dorobot_studio_core::i18n::text(
                    lang,
                    "29 movable joints · 35 visual STLs · click Inspect model to hash URDF",
                ),
            };
            format!("{base}{ballast_note}")
        };
        self.label(cx, ids!(detail), &summary_text);
        let chip_tone: f64 = if inspected { 1.0 } else { 0.0 };
        let mut chip = self.root.widget(cx, ids!(urdf_ok_chip));
        script_apply_eval!(cx, chip, { draw_bg +: { light: #(light), tone: #(chip_tone) } });
        let mut chip_txt = self.root.widget(cx, ids!(urdf_ok_chip.chip_text));
        script_apply_eval!(cx, chip_txt, { draw_text +: { light: #(light), tone: #(chip_tone) } });
        self.root.label(cx, ids!(urdf_ok_chip.chip_text)).set_text(
            cx,
            &if inspected {
                dorobot_studio_core::i18n::text(lang, "✓ URDF verified")
            } else {
                dorobot_studio_core::i18n::text(lang, "○ URDF loaded")
            },
        );
    }

    pub(crate) fn sync_scene(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        _robot_caps: RobotCapabilities,
        light: f64,
        _standing: bool,
        _transfer: bool,
        _mobile: bool,
    ) {
        if self.root.scene_editor_pane(cx, ids!(composer)).take_open_request() {
            self.composer_open = true;
            self.survey_open = false;
        }
        let conditions = !self.survey_open && !self.composer_open;
        for (id, selected) in [
            (ids!(asset_mode) as &[LiveId], self.survey_open),
            (ids!(composer_mode), self.composer_open),
            (ids!(conditions_mode), conditions),
        ] {
            controls::sync_ribbon_btn(cx, &self.root.widget(cx, id), selected, light);
        }
        controls::sync_ribbon_btn(cx, &self.root.widget(cx, ids!(next_task)), false, light);
        controls::sync_ribbon_primary(cx, &self.root.widget(cx, ids!(create_bound_task)), light);
        self.root
            .widget(cx, ids!(project_survey))
            .set_visible(cx, self.survey_open);
        let active_scene = if self.composer_open {
            self.root
                .scene_editor_pane(cx, ids!(composer))
                .active_scene_info()
        } else {
            None
        };
        if let Some((ref rev, ref name)) = active_scene {
            dorobot_studio_core::studio_state::set_active_editor_scene(Some(
                dorobot_studio_core::studio_state::ActiveSceneRef {
                    id: rev.id.clone(),
                    revision: rev.revision,
                    name: name.clone(),
                },
            ));
        }
        let zh = dorobot_studio_core::i18n::language()
            == dorobot_studio_core::i18n::Language::Chinese;
        let scene_task_count = if let Some((ref rev, _)) = active_scene {
            let now = std::time::Instant::now();
            let cached = self.scene_task_count_cache.as_ref().and_then(|(id, r, n, t)| {
                if id == &rev.id && *r == rev.revision && now.duration_since(*t).as_secs() < 3 {
                    Some(*n)
                } else {
                    None
                }
            });
            if let Some(n) = cached {
                n
            } else {
                let survey = dorobot_studio_core::survey::Survey::new(
                    dorobot_studio_core::runtime::user_data().join("aisle/survey"),
                );
                let n = survey
                    .saved_tasks()
                    .map(|tasks| {
                        tasks
                            .iter()
                            .filter(|t| t.scene.as_ref().is_some_and(|s| s.id == rev.id))
                            .count()
                    })
                    .unwrap_or(0);
                self.scene_task_count_cache = Some((rev.id.clone(), rev.revision, n, now));
                n
            }
        } else {
            0
        };
        let can_bind = self.composer_open && active_scene.is_some();
        if can_bind {
            if scene_task_count > 0 {
                self.root.widget(cx, ids!(next_task)).set_visible(cx, true);
                self.root.button(cx, ids!(next_task)).set_text(
                    cx,
                    &if zh {
                        format!("打开此场景任务 ({scene_task_count})")
                    } else {
                        format!("Scene tasks ({scene_task_count})")
                    },
                );
                self.root
                    .widget(cx, ids!(create_bound_task))
                    .set_visible(cx, true);
                self.root.button(cx, ids!(create_bound_task)).set_text(
                    cx,
                    if zh { "新建任务" } else { "New task" },
                );
            } else {
                // Avoid a blind "Open Task" jump when this scene has no bound task yet — offer
                // a single unambiguous primary CTA to create one for this exact scene.
                self.root.widget(cx, ids!(next_task)).set_visible(cx, false);
                self.root
                    .widget(cx, ids!(create_bound_task))
                    .set_visible(cx, true);
                self.root.button(cx, ids!(create_bound_task)).set_text(
                    cx,
                    if zh {
                        "为此场景创建任务"
                    } else {
                        "Create task for scene"
                    },
                );
            }
        } else {
            self.root
                .widget(cx, ids!(create_bound_task))
                .set_visible(cx, false);
            self.root.widget(cx, ids!(next_task)).set_visible(cx, true);
            self.root
                .button(cx, ids!(next_task))
                .set_text(cx, if zh { "打开任务" } else { "Open Task" });
        }
        self.root
            .widget(cx, ids!(composer))
            .set_visible(cx, self.composer_open);
        let expanded = self.composer_open
            && self.root.scene_editor_pane(cx, ids!(composer)).expanded();
        self.root
            .widget(cx, ids!(context_label))
            .set_visible(cx, false);
        self.root
            .widget(cx, ids!(scene_modes))
            .set_visible(cx, !expanded);
        self.root
            .widget(cx, ids!(row))
            .set_visible(cx, conditions);
        self.label(
            cx,
            ids!(scene_heading),
            if self.survey_open {
                "Survey & assets"
            } else if self.composer_open {
                "Scene editor"
            } else {
                "Simulation settings"
            },
        );
        if self.survey_open || self.composer_open {
            return;
        }
        self.root.widget(cx, ids!(inspector)).set_visible(cx, conditions);
        self.label(
            cx,
            ids!(fixture_kind),
            if w.compliant {
                "Compliant actuator stiffness"
            } else {
                "Standard actuator stiffness"
            },
        );
        self.root
            .widget(cx, ids!(room_env_section))
            .set_visible(cx, w.room_path.is_some());
        self.root
            .button(cx, ids!(save_environment))
            .set_enabled(cx, !w.busy() && w.room_path.is_some());
        if conditions && self.room_preview.as_ref() != w.room_path.as_ref() {
            let settings = &w.room_info["settings"];
            let ambient = settings["ambient_rgb"]
                .as_array()
                .map(|rgb| rgb.iter().map(ToString::to_string).collect::<Vec<_>>().join(" "))
                .unwrap_or_default();
            let friction = settings["floor_friction"]
                .as_f64()
                .map(|value| value.to_string())
                .unwrap_or_default();
            self.root.text_input(cx, ids!(room_ambient)).set_text(cx, &ambient);
            self.root.text_input(cx, ids!(room_friction)).set_text(cx, &friction);
            self.room_preview = w.room_path.clone();
        }
        self.root
            .widget(cx, ids!(physics_fixture_bar))
            .set_visible(cx, true);
        self.root.button(cx, ids!(standard)).set_enabled(cx, !w.busy());
        self.root.button(cx, ids!(compliant)).set_enabled(cx, !w.busy());
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(standard)), !w.compliant, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(compliant)), w.compliant, light);
        let physics_detail = if w.compliant {
            "Engine: Nexus3D Native (Apple Metal / CPU)\nTimestep: 0.010 s (100 Hz) · Horizon: 121 physics steps (1.21 s)\nColliders: Active scene OBB colliders & floor plane\nActuator profile: Compliant · Softened joint stiffness and damping"
        } else {
            "Engine: Nexus3D Native (Apple Metal / CPU)\nTimestep: 0.010 s (100 Hz) · Horizon: 121 physics steps (1.21 s)\nColliders: Active scene OBB colliders & floor plane\nActuator profile: Standard · Nominal joint stiffness and damping"
        };
        self.label(cx, ids!(fixture), physics_detail);
    }
}
