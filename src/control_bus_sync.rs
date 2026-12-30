//! StudioControlBus initialization, profile/session persistence, and UI drain.

use super::*;

impl App {
    pub(super) fn init_control_bus(&mut self) {
        let aisle_root = dorobot_studio_core::runtime::user_data().join("aisle");
        let bus = Arc::new(StudioControlBus::new(aisle_root.clone()));
        bus.set_ui_wake(Arc::new(|| {
            SignalToUI::set_ui_signal();
        }));
        let dispatcher = StudioControlBus::build_dispatcher(Arc::clone(&bus), self.agent_profile.policy);
        let origin = AgentOrigin {
            runtime: self.agent_profile.runtime,
            model: self.agent_profile.model_or_profile.clone(),
            session_id: "studio-default".into(),
            turn_id: "turn-0".into(),
            prompt_sha256: String::new(),
        };
        bus.set_origin(origin.clone());
        dispatcher.set_origin(origin);

        // Restore persisted session transcript if present (ADR 0003 D3.2).
        if let Some(saved) = bus.load_session_transcript("studio-default") {
            let restored = feed_from_chat(&saved.chat.items);
            if !restored.is_empty() {
                self.agent_feed = restored;
                self.persisted_feed = self.agent_feed.clone();
            }
            self.codex_thread_id = saved.codex_thread_id;
            self.agy_session_id = saved.agy_session_id;
            self.claude_session_id = saved.claude_session_id;
            self.chat_model = saved.chat;
        }

        // Start authenticated owner-only (0600) local Unix control socket.
        // External MCP discovery file is written ONLY when opt-in DOROBOT_STUDIO_MCP_LISTEN=1 is set.
        #[cfg(unix)]
        {
            let external = std::env::var("DOROBOT_STUDIO_MCP_LISTEN")
                .map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
                .unwrap_or(false);
            let sock_path = if external {
                if let Ok(explicit) = std::env::var("DOROBOT_STUDIO_MCP_SOCK") {
                    std::path::PathBuf::from(explicit)
                } else {
                    dorobot_agent_bridge::security::short_runtime_dir("mcp")
                        .unwrap_or_else(|_| std::env::temp_dir())
                        .join("aisle.sock")
                }
            } else {
                dorobot_agent_bridge::security::short_runtime_dir("ctl")
                    .unwrap_or_else(|_| std::env::temp_dir())
                    .join("ctl.sock")
            };
            let creds = BridgeCredentials::generate(sock_path.clone(), "studio-default", 1);
            match ControlSocketServer::start(creds.clone(), Arc::clone(&dispatcher)) {
                Ok(server) => {
                    let meta = serde_json::json!({
                        "socket_path": creds.socket_path.to_string_lossy(),
                        "capability_token": creds.capability_token,
                        "session_id": creds.session_id,
                        "fence_generation": creds.fence_generation,
                        "pid": std::process::id(),
                    });
                    if let Ok(bytes) = serde_json::to_vec_pretty(&meta) {
                        // Owner-only (0600) control descriptor for local `aisle-studio --ctl ...`.
                        let _ = write_owner_only_file(&aisle_root.join("studio-ctl.json"), &bytes);
                        if external {
                            let _ = write_owner_only_file(&aisle_root.join("external-mcp.json"), &bytes);
                        }
                    }
                    if external {
                        self.external_mcp_active = true;
                        bus.shell
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .set_external_mcp(true, Some(sock_path.to_string_lossy().into_owned()));
                    }
                    self.bridge_creds = Some(creds);
                    self.control_server = Some(server);
                }
                Err(err) => {
                    log!("Could not start Studio control socket: {}", err);
                }
            }
        }

        self.last_synced_scene_rev = bus
            .scene
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state_rev();
        self.last_synced_task_rev = bus
            .task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state_rev();
        self.last_nav_page = self.pages.selected().unwrap_or("aisle_robot").to_owned();
        self.control_bus = Some(bus);
        self.security_dispatcher = Some(dispatcher);
    }

    pub(super) fn sync_bus_profile(&self) {
        let origin = AgentOrigin {
            runtime: self.agent_profile.runtime,
            model: self.agent_profile.model_or_profile.clone(),
            session_id: "studio-default".into(),
            turn_id: format!("turn-{}", self.agent_feed.len()),
            prompt_sha256: String::new(),
        };
        if let Some(bus) = &self.control_bus {
            bus.set_policy(self.agent_profile.policy);
            bus.set_origin(origin.clone());
        }
        if let Some(disp) = &self.security_dispatcher {
            *disp.policy.lock().unwrap_or_else(|e| e.into_inner()) = self.agent_profile.policy;
            disp.set_origin(origin);
        }
    }

    pub(super) fn persist_agent_session(&self) {
        let Some(bus) = &self.control_bus else {
            return;
        };
        let summary = self
            .agent_feed
            .iter()
            .rev()
            .find_map(|item| match item {
                AgentFeedItem::Assistant { text, .. } => Some(text.clone()),
                _ => None,
            })
            .unwrap_or_default();
        // The session file holds the conversation the operator sees, not only their prompts.
        let mut chat = self.chat_model.clone();
        chat.items = chat_from_feed(&self.agent_feed);
        let rec = AgentSessionRecord {
            session_id: "studio-default".into(),
            runtime: self.agent_profile.runtime,
            model: self.agent_profile.model_or_profile.clone(),
            rolling_summary: summary,
            chat,
            codex_thread_id: self.codex_thread_id.clone(),
            agy_session_id: self.agy_session_id.clone(),
            claude_session_id: self.claude_session_id.clone(),
        };
        let _ = bus.save_session_transcript(&rec);
    }

    /// Writes the conversation when it has changed since the last write and no answer is still
    /// streaming (a streaming answer is written once, when its turn ends).
    pub(super) fn persist_agent_session_if_changed(&mut self) {
        if self.agent_rx.is_some() || self.agent_feed == self.persisted_feed {
            return;
        }
        self.persist_agent_session();
        self.persisted_feed = self.agent_feed.clone();
    }

    pub(super) fn pending_view_from_gate(
        &self,
        pending: &dorobot_agent_bridge::PendingApproval,
        spec: Option<&dorobot_agent_bridge::ToolSpec>,
    ) -> PendingApprovalView {
        let robot = self
            .backend
            .aisle()
            .map(|w| match w.robot {
                Robot::Nano => "Adora Nano",
                Robot::G1 => "Unitree G1",
            })
            .unwrap_or("Adora Nano");
        let (action, target, risk_scope, reversible) = match pending.tool.as_str() {
            "robot.run_hardware_preflight" => {
                let ep = pending
                    .args
                    .get("endpoint")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en0@0");
                (
                    i18n::text(self.language, "Run read-only hardware preflight over DDS"),
                    format!("{} · {ep}", pending.args["robot"].as_str().unwrap_or(robot)),
                    i18n::text(
                        self.language,
                        "Connects to live robot network (read-only telemetry; no motor commands)",
                    ),
                    i18n::text(self.language, "Yes — stops cleanly on disconnect"),
                )
            }
            "evidence.qualification_decision" => {
                let suite = pending
                    .args
                    .get("suite_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("qualification");
                let decision = pending
                    .args
                    .get("decision")
                    .and_then(|v| v.as_str())
                    .unwrap_or("approve");
                (
                    format!("Qualification sign-off ({decision})"),
                    suite.to_owned(),
                    spec.and_then(|s| s.impact_summary.clone())
                        .unwrap_or_else(|| "Records release qualification verdict".into()),
                    "Recorded in immutable audit log".into(),
                )
            }
            other => (
                other.to_owned(),
                robot.to_owned(),
                spec.and_then(|s| s.impact_summary.clone())
                    .unwrap_or_else(|| "Host-gated high-impact operation".into()),
                "Operator confirmation required".into(),
            ),
        };
        let payload = serde_json::json!({
            "approval_id": pending.id,
            "tool": pending.tool,
            "safety_tier": "RequiresHumanApproval (host-enforced)",
            "args": pending.args,
        });
        let rem = pending
            .deadline
            .saturating_sub(pending.created_at.elapsed())
            .as_secs();
        PendingApprovalView {
            request_id: pending.id.clone(),
            action,
            target,
            risk_scope,
            reversible,
            origin_label: format!(
                "{} · {}",
                self.agent_profile.runtime.display_name(),
                self.agent_profile.model_or_profile
            ),
            payload_json: serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into()),
            remaining_secs: rem,
            allow_session_approval: false,
        }
    }

    pub(super) fn drain_control_bus(&mut self, cx: &mut Cx) -> bool {
        let Some(bus) = self.control_bus.clone() else {
            return false;
        };
        let mut changed = false;

        if let Some(w) = self.backend.aisle() {
            bus.robot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .poll_preflight(w);
        }

        if let Some((tx, rev, commit, scene)) = self
            .ui
            .scene_editor_pane(cx, ids!(aisle_scene.composer))
            .take_preview_choice()
        {
            let resolved = bus
                .scene
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .resolve_editor_preview(&tx, rev, commit, &scene);
            if let Some(disp) = &self.security_dispatcher {
                let outcome = match &resolved {
                    Ok(_) if commit => format!("applied_by_operator:{tx}"),
                    Ok(_) => format!("discarded_by_operator:{tx}"),
                    Err(e) => format!("error:{e}"),
                };
                disp.audit_agent_event(
                    "scene.resolve_preview",
                    SafetyTier::DraftMutation,
                    &outcome,
                );
            }
            self.agent_feed.push(AgentFeedItem::Tool {
                name: "scene.resolve_preview".into(),
                warn: resolved.is_err(),
                detail: match resolved {
                    Ok(_) if commit => format!("Applied scene preview {tx}"),
                    Ok(_) => format!("Discarded scene preview {tx}"),
                    Err(e) => e.to_string(),
                },
            });
            self.update_bound_status();
            self.sync_scene_export_to_ui(cx);
            changed = true;
        }

        // 1. Check live ApprovalGate waiting entries from MCP socket or in-process calls.
        if let Some(disp) = &self.security_dispatcher {
            let waiting = disp.waiting_approvals();
            if let Some((first, spec)) = waiting.first() {
                let needs_open = self
                    .pending_approval
                    .as_ref()
                    .is_none_or(|p| p.request_id != first.id);
                if needs_open {
                    self.open_approval(first, spec.as_ref());
                    changed = true;
                }
            }
        }

        // 2. Drain store invalidations emitted by MCP socket / agent tool calls.
        if let Some(_inv) = bus.take_invalidation() {
            changed = true;
            // Global Stop All triggered over bus
            let stop_n = bus
                .shell
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stop_counter;
            if stop_n != self.last_stop_counter {
                self.last_stop_counter = stop_n;
                self.stop_agent_work(cx);
                self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
            }

            // Apply explicit robot selections/fixture/calibration/preflight before shell.navigate
            // so switching robots and navigating to a robot sub-mode in the same tick preserves
            // the requested sub-mode.
            let (selection, fixture, compact, reload, preflight_ep) = {
                let mut robot = bus.robot.lock().unwrap_or_else(|e| e.into_inner());
                let selection = std::mem::take(&mut robot.pending_selection).then_some(
                    if robot.robot == "G1" {
                        Robot::G1
                    } else {
                        Robot::Nano
                    },
                );
                (
                    selection,
                    robot.pending_fixture.take(),
                    robot.pending_compact.take(),
                    std::mem::take(&mut robot.reload_calibration),
                    robot.pending_preflight_endpoint.take(),
                )
            };
            if let Some(r) = selection {
                self.backend.dispatch(Intent::Aisle(AisleAction::Select(r)));
                self.update_bound_status();
            }
            if let Some(value) = fixture {
                self.backend
                    .dispatch(Intent::Aisle(AisleAction::Fixture(value)));
            }
            if let Some(value) = compact {
                self.backend
                    .dispatch(Intent::Aisle(AisleAction::CompactVisuals(value)));
            }
            if reload {
                self.backend
                    .dispatch(Intent::Aisle(AisleAction::ReloadCalibration));
            }
            if let Some(ep) = preflight_ep {
                let _ = self.run_authorized_effect(
                    "robot.run_hardware_preflight",
                    &serde_json::json!({ "endpoint": ep }),
                );
            }

            // Navigation requested via `shell.navigate` (page + optional sub_mode)
            let (desired_page, desired_sub) = {
                let sh = bus.shell.lock().unwrap_or_else(|e| e.into_inner());
                (sh.active_page.clone(), sh.active_sub_mode.clone())
            };
            if desired_page != self.last_nav_page && !desired_page.is_empty() {
                self.last_nav_page = desired_page.clone();
                self.last_nav_sub_mode.clear();
                self.navigate(&desired_page);
            }
            if !desired_sub.is_empty() && desired_sub != self.last_nav_sub_mode {
                self.last_nav_sub_mode = desired_sub.clone();
                let sub_lc = desired_sub.to_ascii_lowercase();
                if desired_page == "aisle_run" || self.pages.selected() == Some("aisle_run") {
                    dorobot_studio_core::studio_state::request_run_sub_mode(&sub_lc);
                } else if desired_page == "aisle_task" || self.pages.selected() == Some("aisle_task") {
                    match sub_lc.as_str() {
                        "scene" | "scene_binding" | "binding" => {
                            self.select_task_view(cx, TaskView::Scene);
                            self.sync(cx);
                            self.ui
                                .task_binding(cx, ids!(aisle_task.project_task))
                                .browse(cx, None, self.bound_robot.unwrap_or(Robot::Nano));
                        }
                        "controller" => {
                            self.select_task_view(cx, TaskView::Controller);
                        }
                        "skills" | "skill" | "skill_library" => {
                            self.select_task_view(cx, TaskView::Skills);
                        }
                        _ => {}
                    }
                } else {
                    self.pages.select_sub_mode(&sub_lc, &mut self.backend);
                }
            }

            // An inspect or replay request for any trial (standalone run or derived
            // batch variant) must switch the visible Evidence selection to that trial.
            let requested_trial_dir = self.backend.aisle().and_then(|w| {
                bus.evidence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_requested_trial_dir(w)
            });
            if let Some(dir) = requested_trial_dir {
                self.backend
                    .dispatch(Intent::Aisle(AisleAction::SelectTrialPath(dir)));
            }

            // SceneStore updates -> push live into Makepad 3D SceneEditorPane
            let scene_rev = bus
                .scene
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .state_rev();
            if scene_rev != self.last_synced_scene_rev {
                let export = bus
                    .scene
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .export_for_ui();
                if self
                    .ui
                    .scene_editor_pane(cx, ids!(aisle_scene.composer))
                    .apply_store_export(cx, &export)
                {
                    self.last_synced_scene_rev = export.state_rev;
                }
                self.persist_nexus_environment();
                self.update_bound_status();
            }

            // TaskStore controller prepare request -> dispatch to real Backend
            let prep = bus
                .task
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_prepare_request
                .take();
            let selected = bus
                .task
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_revision
                .take();
            if let Some(index) = selected {
                self.backend
                    .dispatch(Intent::Aisle(AisleAction::SelectPlan(index)));
            }
            if let Some((instruction, provider, revise, onboard_rgb)) = prep {
                self.update_bound_status();
                self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                    onboard_rgb,
                    task: instruction,
                    planner: match provider.as_str() {
                        "reference" => AislePlanner::Reference,
                        "octos" | "octos-deepseek" => AislePlanner::OctosDeepSeek,
                        _ => AislePlanner::Codex, // uses the selected agent profile
                    },
                    revise,
                }));
            }

            // RunStore simulation start/stop -> dispatch to real Backend
            let (sim_act, tx) = {
                let mut run = bus.run.lock().unwrap_or_else(|e| e.into_inner());
                (run.pending_sim_action.take(), run.pending_sim_tx.take())
            };
            if let Some(act) = sim_act {
                if act == "start" {
                    let idle = self.backend.aisle().is_some_and(|w| !w.busy());
                    self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                    if let (Some(tx), Some(w)) = (tx.filter(|_| idle), self.backend.aisle()) {
                        if let Err(e) = w.record_control_launch(&tx) {
                            eprintln!("Could not link trial to the control audit · {e}");
                        }
                    }
                } else if act == "stop" {
                    self.reset_aisle_loop_state();
                    self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
                } else if act == "pause" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Pause));
                } else if act == "resume" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Resume));
                } else if act == "restart" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Restart));
                }
            }

        } else {
            // Sync manual UI edits back into lifted stores so optimistic CAS detects manual edits!
            if !self.onboarding_open
                && !self.replay
                && !dorobot_studio_core::studio_state::has_pending_run_sub_mode()
            {
                if let Some(page) = self.pages.selected() {
                    let mode = if page == "aisle_task" {
                        match self.task_view {
                            TaskView::Scene => "scene_binding",
                            TaskView::Controller => "controller",
                            TaskView::Skills => "skills",
                        }
                    } else {
                        self.pages
                            .selected_sub_mode(&self.backend)
                            .unwrap_or("overview")
                    };
                    self.last_nav_page = page.to_owned();
                    self.last_nav_sub_mode = mode.to_owned();
                    bus.shell
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .sync_from_ui(page, mode);
                }
            }
            if let Some(w) = self.backend.aisle() {
                let rname = match w.robot {
                    Robot::Nano => "Nano",
                    Robot::G1 => "G1",
                };
                bus.robot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sync_from_ui(rname, if w.compliant { "compliant" } else { "standard" });
            }
            if let Some((scene, pinned, catalog, selected)) = self
                .ui
                .scene_editor_pane(cx, ids!(aisle_scene.composer))
                .snapshot_for_store()
            {
                let synced_rev = bus
                    .scene
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sync_from_ui(Some(self.last_synced_scene_rev), scene, pinned, catalog, selected);
                if let Some(rev) = synced_rev {
                    if rev != self.last_synced_scene_rev {
                        self.last_synced_scene_rev = rev;
                        self.persist_nexus_environment();
                    }
                }
            }
        }

        // Always pull SceneStore changes into SceneEditorPane whenever store rev moved ahead of UI.
        let current_scene_rev = bus
            .scene
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state_rev();
        if current_scene_rev != self.last_synced_scene_rev {
            let export = bus
                .scene
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .export_for_ui();
            if self
                .ui
                .scene_editor_pane(cx, ids!(aisle_scene.composer))
                .apply_store_export(cx, &export)
            {
                self.last_synced_scene_rev = export.state_rev;
            }
            self.persist_nexus_environment();
            self.update_bound_status();
            changed = true;
        }

        {
            let mut robot = bus.robot.lock().unwrap_or_else(|e| e.into_inner());
            dorobot_plugin_aisle::sync_robot_preview(cx, &self.ui, &mut robot);
        }
        if let Some(w) = self.backend.aisle() {
            {
                let mut robot = bus.robot.lock().unwrap_or_else(|e| e.into_inner());
                robot.sync_calibration(&w.robot_calibration);
                robot.sync_rendering(w.compact_visuals);
            }
            let ready = {
                let mut task = bus.task.lock().unwrap_or_else(|e| e.into_inner());
                task.sync_workbench(
                    w,
                    self.bound_digest.as_deref(),
                    self.agent_profile.runtime.default_binary(),
                );
                task.prepared_controller_ready()
            };
            bus.run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sync_workbench(w, ready);
            bus.evidence
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sync_workbench(w);
        }

        let (current_task_rev, last_saved_task_id) = {
            let task_store = bus.task.lock().unwrap_or_else(|e| e.into_inner());
            (
                task_store.state_rev(),
                task_store.last_saved_task_id.clone(),
            )
        };
        if current_task_rev != self.last_synced_task_rev {
            self.last_synced_task_rev = current_task_rev;
            self.update_bound_status();
            let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
            self.ui
                .task_binding(cx, ids!(aisle_task.project_task))
                .sync_external_tasks(cx, robot, last_saved_task_id.as_deref());
            changed = true;
        }

        changed
    }

}
