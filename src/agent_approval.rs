//! Approval modal workflow, runtime harness stop/approval bridge, and policy refusals.

use super::*;

impl App {
    /// Shows the sheet for a request the host is holding, and lists it in the conversation once.
    pub(super) fn open_approval(
        &mut self,
        pending: &dorobot_agent_bridge::PendingApproval,
        spec: Option<&dorobot_agent_bridge::ToolSpec>,
    ) {
        self.approval_started = Some(pending.created_at);
        self.pending_approval = Some(self.pending_view_from_gate(pending, spec));
        let listed = self.agent_feed.iter().any(|item| {
            matches!(item, AgentFeedItem::Approval { request_id, .. } if request_id == &pending.id)
        });
        if !listed {
            self.agent_feed.push(AgentFeedItem::Approval {
                request_id: pending.id.clone(),
                title: pending.tool.clone(),
                status: "Waiting for operator".into(),
            });
        }
    }

    /// `status` is the English source text: the panel translates it when it draws the row.
    pub(super) fn set_approval_status(&mut self, request_id: &str, status: &str) {
        for item in self.agent_feed.iter_mut().rev() {
            if let AgentFeedItem::Approval { request_id: id, status: shown, .. } = item {
                if id == request_id {
                    *shown = status.to_owned();
                    return;
                }
            }
        }
    }

    pub(super) fn shutdown_runtime_harness(&self, runtime: RuntimeKind) {
        self.agent_harness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_runtime(runtime);
    }

    pub(super) fn shutdown_all_harnesses(&self) {
        self.agent_harness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_all();
    }

    pub(super) fn respond_runtime_approval(
        &self,
        runtime: RuntimeKind,
        approval_id: &str,
        approve: bool,
        note: &str,
    ) {
        self.agent_harness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .respond_approval(runtime, approval_id, approve, note);
    }

    pub(super) fn respond_runtime_question(
        &self,
        runtime: RuntimeKind,
        question_id: String,
        selected_labels: Vec<String>,
        free_text: Option<String>,
    ) -> Result<(), AgentError> {
        self.agent_harness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .respond_question(runtime, question_id, selected_labels, free_text)
    }

    /// Ends the agent turn in flight, if there is one: Claude subprocesses are killed, while
    /// persistent Octos OUP, Codex app-server, and Antigravity ACP sessions receive graceful
    /// `turn/interrupt` / `session/cancel` so native session/thread history stays intact.
    pub(super) fn stop_agent_turn(&mut self, reason: &str) {
        if let Some((rt, approval_id, _)) = self.pending_runtime_approval.take() {
            self.respond_runtime_approval(rt, &approval_id, false, reason);
            if self
                .pending_approval
                .as_ref()
                .is_some_and(|p| p.request_id == approval_id)
            {
                self.pending_approval = None;
                self.approval_started = None;
            }
            self.set_approval_status(&approval_id, "Withdrawn");
        }
        self.pending_runtime_question = None;
        let Some((stop, finished)) = self.turn_live.take() else {
            return;
        };
        if finished.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        stop.stop();
        self.agent_harness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .interrupt_active_turns();
        self.agent_rx = None;
        self.agent_streaming_active = false;
        self.pending_native_actions.clear();
        self.audit_turn_event("turn", &format!("stopped: {reason}"));
        // English source text: the panel translates it when it draws the row.
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "Agent turn stopped".into(),
            detail: reason.to_owned(),
            warn: true,
        });
    }

    /// Whether an agent turn is still running (its runtime process is alive).
    pub(super) fn agent_turn_in_flight(&self) -> bool {
        self.turn_live
            .as_ref()
            .is_some_and(|(_, finished)| !finished.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Writes what the runtime of the current turn did to the audit log, under the policy the
    /// turn was started with.
    pub(super) fn audit_turn_event(&self, name: &str, outcome: &str) -> bool {
        let (policy, runtime, _) = self.turn_started_under.unwrap_or((
            self.agent_profile.policy,
            self.agent_profile.runtime,
            self.agent_profile
                .yolo_runtimes
                .contains(&self.agent_profile.runtime),
        ));
        self.security_dispatcher.as_ref().is_some_and(|disp| {
            disp.audit_runtime_event(&format!("{}.{name}", runtime.default_binary()), outcome, policy)
        })
    }

    /// Clear any staged prepare->run->evidence state so cancelled/stopped runs never block
    /// future native `AISLE_ACTION` commands.
    pub(super) fn reset_aisle_loop_state(&mut self) {
        self.aisle_loop_stage = 0;
        self.pending_task_ready_notify = None;
    }

    /// Stop All: the turn in flight ends, and every request still waiting for the operator is
    /// withdrawn (the host logs each one) and says so in its row.
    pub(super) fn stop_agent_work(&mut self, cx: &mut Cx) {
        let pane = self
            .ui
            .dora_factory_pane(cx, ids!(aisle_run.dora_factory_pane));
        if pane.is_running() {
            pane.stop_active_job();
        }
        self.stop_agent_turn("Stop All");
        self.agent_rx = None;
        self.pending_native_actions.clear();
        self.reset_aisle_loop_state();
        self.pending_approval = None;
        self.approval_started = None;
        if let Some(disp) = self.security_dispatcher.clone() {
            for id in disp.stop_all() {
                self.set_approval_status(&id, "Withdrawn by Stop All");
            }
        }
    }

    /// Stores the agent profile; a failure is told to the operator, because the file is what
    /// the next launch enforces.
    pub(super) fn store_agent_profile(&mut self) {
        if save_agent_profile(&self.agent_profile).is_err() {
            self.agent_feed.push(AgentFeedItem::Tool {
                name: "Agent setup".into(),
                detail: "The agent profile could not be saved. This change holds only until you quit.".into(),
                warn: true,
            });
        }
    }

    /// Why the host did not run a tool, in the operator's words.
    pub(super) fn refusal_text(&self, err: &AgentError) -> String {
        match err {
            // English source text: the panel translates it when it draws the row.
            AgentError::ReadOnlyPolicyBlocked(_) => {
                "Not run: the Read-only policy does not let the agent change or start anything. Change it in Agent setup."
                    .to_owned()
            }
            other => format!("{}: {other}", i18n::text(self.language, "Not run")),
        }
    }

    /// Asks the host for a tool that only the operator can authorize. The sheet opens when the
    /// host holds the request; when the host refuses it outright (the Read-only policy, an
    /// unknown tool) the conversation says so and nothing else happens.
    fn request_approval(&mut self, tool: &str, args: serde_json::Value) {
        let Some(disp) = self.security_dispatcher.clone() else {
            self.agent_feed.push(AgentFeedItem::Tool {
                name: format!("{tool}()"),
                detail: "Control bus not initialized".into(),
                warn: true,
            });
            return;
        };
        match disp.dispatch_tool(tool, &args, None, None) {
            Err(AgentError::ApprovalRequired { approval_id, .. }) => {
                let pending = disp
                    .approval_gate
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&approval_id);
                if let Some(pending) = pending {
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: format!("{tool}()"),
                        detail: "approval required".into(),
                        warn: true,
                    });
                    let spec = disp.registry.get(&pending.tool).cloned();
                    self.open_approval(&pending, spec.as_ref());
                }
            }
            Err(err) => {
                let detail = self.refusal_text(&err);
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{tool}()"),
                    detail,
                    warn: true,
                });
            }
            Ok((result, _)) => {
                let detail = self.run_authorized_effect(tool, &result);
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{tool}()"),
                    detail,
                    warn: false,
                });
            }
        }
    }

    pub(super) fn run_authorized_effect(&mut self, tool: &str, result: &serde_json::Value) -> String {
        if tool != "robot.run_hardware_preflight" {
            return "Approved once".into();
        }
        if let Some(bus) = &self.control_bus {
            bus.robot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_preflight_endpoint = None;
        }
        let Some(endpoint) = result["endpoint"].as_str() else {
            return "Device observation unavailable".into();
        };
        if self
            .backend
            .aisle()
            .is_none_or(|w| w.busy() || w.robot != Robot::G1)
        {
            if let Some(bus) = &self.control_bus {
                bus.robot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .preflight_unavailable();
            }
            return "Device observation unavailable while busy or without the selected G1".into();
        }
        self.backend
            .dispatch(Intent::Aisle(AisleAction::DevicePreflight(Some(
                endpoint.to_owned(),
            ))));
        if let (Some(bus), Some(w)) = (&self.control_bus, self.backend.aisle()) {
            bus.robot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .watch_preflight(w);
            return w.error.clone().unwrap_or_else(|| w.status.clone());
        }
        "Device observation unavailable".into()
    }

    pub(super) fn trigger_hardware_approval(&mut self, endpoint: &str) {
        let robot = self
            .backend
            .aisle()
            .map(|w| match w.robot {
                Robot::Nano => "Adora Nano",
                Robot::G1 => "Unitree G1",
            })
            .unwrap_or("Adora Nano");
        self.request_approval(
            "robot.run_hardware_preflight",
            serde_json::json!({ "robot": robot, "endpoint": endpoint }),
        );
    }

    /// The operator said no (button or Esc): the host records it and the request cannot run.
    pub(super) fn deny_pending_approval(&mut self) {
        let Some(pending) = self.pending_approval.take() else {
            return;
        };
        self.approval_started = None;
        if let Some((rt, req_id, tool)) = self
            .pending_runtime_approval
            .take()
            .filter(|(_, id, _)| id == &pending.request_id)
        {
            self.respond_runtime_approval(rt, &req_id, false, "Denied by operator in AISLE Studio");
            self.audit_turn_event("approval", &format!("denied by operator: {tool}"));
            self.set_approval_status(&pending.request_id, "Denied by operator");
            self.agent_feed.push(AgentFeedItem::Assistant {
                speaker: "Studio Agent".into(),
                text: format!("Denied by operator — sent to {} runtime.", rt.display_name()),
            });
            self.persist_agent_session();
            return;
        }
        if let Some(disp) = &self.security_dispatcher {
            disp.decide_approval(&pending.request_id, false);
        }
        self.set_approval_status(&pending.request_id, "Denied by operator");
        self.agent_feed.push(AgentFeedItem::Assistant {
            speaker: "Studio Agent".into(),
            text: "Denied by operator (host security boundary enforced & logged).".into(),
        });
        self.persist_agent_session();
    }

    /// The operator approved: the host records it, then decides again whether the tool may run.
    pub(super) fn approve_pending_approval(&mut self, always_session: bool) {
        let Some(pending) = self.pending_approval.take() else {
            return;
        };
        self.approval_started = None;
        if let Some((rt, req_id, tool)) = self
            .pending_runtime_approval
            .take()
            .filter(|(_, id, _)| id == &pending.request_id)
        {
            if always_session {
                self.session_auto_approve_runtime = true;
            }
            let reason = if always_session {
                "Always approved for this session in AISLE Studio"
            } else {
                "Approved once in AISLE Studio"
            };
            self.respond_runtime_approval(rt, &req_id, true, reason);
            self.audit_turn_event(
                "approval",
                &format!(
                    "{}: {tool}",
                    if always_session {
                        "always approved (session) by operator"
                    } else {
                        "approved by operator"
                    }
                ),
            );
            self.set_approval_status(
                &pending.request_id,
                if always_session {
                    "Always approved (session)"
                } else {
                    "Approved once"
                },
            );
            self.agent_feed.push(AgentFeedItem::Tool {
                name: format!("{tool}()"),
                detail: format!(
                    "{} · {} resumed",
                    if always_session {
                        "always approved (session)"
                    } else {
                        "approved once"
                    },
                    rt.display_name()
                ),
                warn: false,
            });
            self.persist_agent_session();
            return;
        }
        let Some(disp) = self.security_dispatcher.clone() else {
            return;
        };
        let Some(entry) = disp.decide_approval(&pending.request_id, true) else {
            self.set_approval_status(&pending.request_id, "Timed out (denied)");
            self.agent_feed.push(AgentFeedItem::Assistant {
                speaker: "Studio Agent".into(),
                text: "Approval timed out (default deny enforced by AISLE Studio host).".into(),
            });
            return;
        };
        match disp.dispatch_tool(&entry.tool, &entry.args, None, Some(&pending.request_id)) {
            Ok((result, _)) => {
                self.set_approval_status(&pending.request_id, "Approved once");
                let detail = self.run_authorized_effect(&entry.tool, &result);
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{}()", entry.tool),
                    detail,
                    warn: false,
                });
            }
            Err(err) => {
                self.set_approval_status(&pending.request_id, "Approved, not run");
                let detail = self.refusal_text(&err);
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{}()", entry.tool),
                    detail,
                    warn: true,
                });
            }
        }
        self.persist_agent_session();
    }

    /// Review on an approval row: show that request again. A request that is still waiting is
    /// shown as it is; one that was denied, approved or timed out is asked for anew.
    pub(super) fn review_approval(&mut self, feed_index: usize) {
        if self.pending_approval.is_some() {
            return;
        }
        let Some(AgentFeedItem::Approval { request_id, .. }) = self.agent_feed.get(feed_index) else {
            return;
        };
        let request_id = request_id.clone();
        let Some(disp) = self.security_dispatcher.clone() else {
            return;
        };
        let entry = disp
            .approval_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&request_id);
        match entry {
            Some(p) if p.decision.is_none() && p.created_at.elapsed() < p.deadline => {
                let spec = disp.registry.get(&p.tool).cloned();
                self.open_approval(&p, spec.as_ref());
            }
            Some(p) => self.request_approval(&p.tool, p.args.clone()),
            None => self.agent_feed.push(AgentFeedItem::Assistant {
                speaker: "Studio Agent".into(),
                text: "That request is from an earlier session and can no longer be reviewed. Ask for it again.".into(),
            }),
        }
    }

}
