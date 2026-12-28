//! Unified `StudioControlBus` coordinating all lifted domain stores across AISLE Studio
//! (`ShellStore`, `RobotStore`, `SceneStore`, `SurveyStore`, `TaskStore`, `RunStore`, `EvidenceStore`),
//! implementing `dorobot_agent_bridge::ToolHandler` with zero Makepad UI coupling (ADR 0003 D4 & D5).

pub mod arp_store;
pub mod scene_store;
pub mod workflow_stores;

pub use arp_store::{ArpExecStore, RecordedArpMotion};
pub use scene_store::{SceneStore, SceneUiExport, StagedSceneTx, SurveyStore, ViewportOverlays};
pub use workflow_stores::{
    BatchJobRecord, BatchTrialRecord, ControllerRevisionRecord, EvidenceStore, JointLimitSpec,
    PendingQuestion, RobotStore, RunStore, ShellStore, TaskStore, TrialRecord,
};

use dorobot_agent_bridge::{
    write_owner_only_file, AgentCommand, AgentControllable, AgentError, AgentOrigin, AgentPolicy,
    ApplyMode, ApprovalHook, ChatModel, HostSecurityDispatcher, RuntimeKind, ToolHandler,
    ToolRegistry, ToolSpec, UiInvalidation,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub type UiWakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Durable session transcript + rolling summary persisted in
/// `<user_data>/aisle/agent-sessions/<session_id>.json` (owner-only `0600`, ADR 0003 D3.2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentSessionRecord {
    pub session_id: String,
    pub runtime: RuntimeKind,
    pub model: String,
    pub rolling_summary: String,
    pub chat: ChatModel,
    /// Persistent Codex `app-server` thread ID so restarts resume the same native Codex thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codex_thread_id: Option<String>,
    /// Persistent Antigravity (`agy acp --stdio`) session ID for `session/resume` across restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agy_session_id: Option<String>,
    /// Persistent Claude Code (`claude --resume`) session ID across turns & restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claude_session_id: Option<String>,
}

/// Central UI-decoupled control bus shared between:
/// 1. Live Makepad UI panels (`App`, `SceneEditorPane`, `AgentPane`, `ApprovalModal`, etc.)
/// 2. In-process quick agent actions & background Codex/Claude/Octos transports
/// 3. Authenticated owner-only (`0600`) local Unix control socket (`ControlSocketServer`)
pub struct StudioControlBus {
    aisle_root: PathBuf,
    pub shell: Mutex<ShellStore>,
    pub robot: Mutex<RobotStore>,
    pub scene: Mutex<SceneStore>,
    pub survey: Mutex<SurveyStore>,
    pub task: Mutex<TaskStore>,
    pub run: Mutex<RunStore>,
    pub evidence: Mutex<EvidenceStore>,
    pub arp: Mutex<ArpExecStore>,
    pending_invalidation: Mutex<Option<UiInvalidation>>,
    ui_wake: Mutex<Option<UiWakeCallback>>,
    origin: Mutex<AgentOrigin>,
    policy: Mutex<AgentPolicy>,
    next_tx: AtomicU64,
}

impl StudioControlBus {
    pub fn new(aisle_root: PathBuf) -> Self {
        Self {
            shell: Mutex::new(ShellStore::default()),
            robot: Mutex::new(RobotStore::new(aisle_root.clone())),
            scene: Mutex::new(SceneStore::new(aisle_root.clone())),
            survey: Mutex::new(SurveyStore::new(aisle_root.clone())),
            task: Mutex::new(TaskStore::new(aisle_root.clone())),
            run: Mutex::new(RunStore::new(aisle_root.clone())),
            evidence: Mutex::new(EvidenceStore::new(aisle_root.clone())),
            arp: Mutex::new(ArpExecStore::new(aisle_root.clone())),
            aisle_root,
            pending_invalidation: Mutex::new(None),
            ui_wake: Mutex::new(None),
            origin: Mutex::new(AgentOrigin {
                runtime: RuntimeKind::Codex,
                model: "gpt-5.4".into(),
                session_id: "studio-default".into(),
                turn_id: "turn-0".into(),
                prompt_sha256: String::new(),
            }),
            policy: Mutex::new(AgentPolicy::PreviewFirst),
            next_tx: AtomicU64::new(1),
        }
    }

    pub fn aisle_root(&self) -> &Path {
        &self.aisle_root
    }

    pub fn audit_log_path(&self) -> PathBuf {
        self.aisle_root.join("agent-audit.jsonl")
    }

    pub fn set_ui_wake(&self, cb: UiWakeCallback) {
        *self.ui_wake.lock().unwrap_or_else(|e| e.into_inner()) = Some(cb);
    }

    pub fn wake_ui(&self) {
        if let Some(cb) = self.ui_wake.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            cb();
        }
    }

    pub fn set_origin(&self, origin: AgentOrigin) {
        *self.origin.lock().unwrap_or_else(|e| e.into_inner()) = origin;
    }

    pub fn set_policy(&self, policy: AgentPolicy) {
        *self.policy.lock().unwrap_or_else(|e| e.into_inner()) = policy;
    }

    /// Collect all authoritative host-side tool specs across all 7 lifted stores.
    pub fn build_registry(&self) -> ToolRegistry {
        let mut reg = ToolRegistry::default();
        for spec in self.shell.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.robot.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.scene.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.survey.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.task.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.run.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.evidence.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        for spec in self.arp.lock().unwrap_or_else(|e| e.into_inner()).tool_specs() {
            reg.register(spec);
        }
        // Keep the first page small. The second MCP page and shell.list_tools
        // expose the remaining workflow controls without advertising raw ARP sessions.
        for compat_hidden in [
            // Raw ARP session plumbing (replaced in tools/list by host-managed `robot_v2_exec`)
            "robot_v2_discover",
            "robot_v2_describe",
            "robot_v2_open_session",
            "robot_v2_claim",
            "robot_v2_heartbeat",
            "robot_v2_get_session",
            "robot_v2_release_session",
            "robot_v2_submit_motion",
            "robot_v2_lookup_submission",
            "robot_v2_get_task",
            "robot_v2_request_cancel",
            "robot_v2_get_stop",
            // Narrow single-field / viewport micro-ops in Scene
            "scene.import_mesh",
            "scene.set_viewport_overlays",
            "scene.set_fixed_camera",
            "scene.set_start_area",
            "scene.upsert_rule",
            "scene.select_and_frame",
            "scene.redo",
            // Narrow calibration & preview micro-ops in Robot
            "robot.validate_calibration",
            "robot.highlight_joints",
            "robot.set_joint_positions",
            "robot.import_calibration",
            "robot.clear_calibration",
            // Photo-survey sub-steps (keep survey.get_state + survey.propose_asset_from_photos)
            "survey.update_asset_draft",
            "survey.commit_asset_revision",
            // Minor task revision helpers
            "task.diff_revisions",
            "task.clear_binding",
            "task.select_revision",
            // Minor run batch helpers
            "run.preview_batch_layouts",
            "run.cancel_trial",
            "run.retry_trial",
            // Evidence UI scrubber/annotation micro-ops
            "evidence.seek_replay",
            "evidence.set_replay_camera",
            "evidence.annotate_trial",
            "evidence.open_in_scene_editor",
            "evidence.export_episode",
        ] {
            reg.hide_from_list(compat_hidden);
        }
        reg
    }

    /// Construct a fully configured `HostSecurityDispatcher` backed by this `StudioControlBus`,
    /// with owner-only `agent-audit.jsonl` provenance logging and UI wakeup on approval requests.
    pub fn build_dispatcher(
        bus: Arc<Self>,
        policy: AgentPolicy,
    ) -> Arc<HostSecurityDispatcher> {
        bus.set_policy(policy);
        let reg = bus.build_registry();
        let dispatcher = Arc::new(HostSecurityDispatcher::new(
            reg,
            policy,
            Arc::clone(&bus) as Arc<dyn ToolHandler>,
        ));
        dispatcher.set_audit_path(Some(bus.audit_log_path()));
        let wake_bus = Arc::clone(&bus);
        let hook: ApprovalHook = Arc::new(move |_pending, _spec| {
            wake_bus.record_invalidation(UiInvalidation {
                pages: vec!["shell".into()],
                refresh_pipeline_badges: true,
                refresh_viewport: false,
            });
        });
        dispatcher.set_approval_hook(hook);
        dispatcher
    }

    pub fn record_invalidation(&self, inv: UiInvalidation) {
        {
            let mut slot = self
                .pending_invalidation
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = slot.as_mut() {
                for p in inv.pages {
                    if !existing.pages.contains(&p) {
                        existing.pages.push(p);
                    }
                }
                existing.refresh_pipeline_badges |= inv.refresh_pipeline_badges;
                existing.refresh_viewport |= inv.refresh_viewport;
            } else {
                *slot = Some(inv);
            }
        }
        self.wake_ui();
    }

    pub fn take_invalidation(&self) -> Option<UiInvalidation> {
        self.pending_invalidation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Aggregated workflow snapshot used both by `shell.get_workflow_state` and
    /// host-provisioned per-turn `TrustedGuidance` (ADR 0003 D2.4).
    pub fn workflow_snapshot(&self) -> Value {
        let shell = self.shell.lock().unwrap_or_else(|e| e.into_inner());
        let robot = self.robot.lock().unwrap_or_else(|e| e.into_inner());
        let scene = self.scene.lock().unwrap_or_else(|e| e.into_inner());
        let survey = self.survey.lock().unwrap_or_else(|e| e.into_inner());
        let task = self.task.lock().unwrap_or_else(|e| e.into_inner());
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        run.refresh_batches();
        let mut evidence = self.evidence.lock().unwrap_or_else(|e| e.into_inner());
        evidence.refresh_batches();

        let scene_snap = scene.snapshot();
        let issue_count = scene_snap["issue_count"].as_u64().unwrap_or(0);
        let survey_disk = crate::survey::Survey::new(self.aisle_root.join("survey"));
        let active_bound = survey_disk
            .active_bound_task_for(&robot.robot)
            .ok()
            .flatten();
        let active_saved = survey_disk.active_saved_task_for(&robot.robot);
        let active_task_name = active_saved
            .as_ref()
            .map(|t| t.name.clone())
            .filter(|n| !n.trim().is_empty());
        let (target_objects, target_surfaces) = match active_bound.as_ref().map(|b| &b.goal) {
            Some(crate::survey::task::SceneGoal::General {
                target_objects,
                target_surfaces,
                ..
            }) => (target_objects.clone(), target_surfaces.clone()),
            _ => active_saved
                .as_ref()
                .map(|s| (s.target_objects.clone(), s.target_surfaces.clone()))
                .unwrap_or_default(),
        };
        let editor_rev = scene.scene().revision;
        let effective_scene_name = if editor_rev > 0 {
            scene.scene().name.clone()
        } else if let Some(bt) = &active_bound {
            bt.scene.name.clone()
        } else {
            scene.scene().name.clone()
        };
        let effective_scene_rev = if editor_rev > 0 {
            editor_rev
        } else if let Some(bt) = &active_bound {
            bt.scene.revision
        } else {
            0
        };
        let scene_status = if issue_count > 0 {
            "warning"
        } else if effective_scene_rev > 0 {
            "ready"
        } else {
            "unassigned"
        };
        let task_ready = task.prepared_controller_ready();
        let trial_count = evidence.trials.len();

        json!({
            "active_page": shell.active_page,
            "active_sub_mode": shell.active_sub_mode,
            "external_mcp_active": shell.external_mcp_active,
            "mission_recipe": {
                "robot": robot.robot,
                "scene_name": effective_scene_name,
                "scene_revision": effective_scene_rev,
                "bound_task_sha": task.bound_task_sha,
                "bound_task_name": active_task_name,
                "bound_task_instruction": active_bound.as_ref().map(|b| b.instruction.clone()),
                "target_objects": target_objects,
                "target_surfaces": target_surfaces,
                "controller_ready": task_ready,
                "trial_count": trial_count,
            },
            "workflow_readiness": {
                "robot": "ready",
                "scene": scene_status,
                "task": if task_ready { "ready" } else { "next" },
                "run": if run.sim_running || crate::api::native_batch::is_active(&self.aisle_root) { "running" } else if task_ready { "next" } else { "waiting" },
                "evidence": if trial_count > 0 { "ready" } else { "waiting" },
            },
            "state_revs": {
                "shell": shell.state_rev(),
                "robot": robot.state_rev(),
                "scene": scene.state_rev(),
                "survey": survey.state_rev(),
                "task": task.state_rev(),
                "run": run.state_rev(),
                "evidence": evidence.state_rev(),
                "arp": self.arp.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            },
            "selected_object_id": scene_snap["selected_id"],
            "scene_instance_count": scene_snap["instance_count"],
            "scene_issue_count": issue_count,
            "pending_previews": scene_snap["staged_previews"],
            "pending_questions": shell.pending_questions,
            "running_jobs": {
                "simulation": run.sim_running,
                "batches": run.batches.len(),
            },
        })
    }

    /// Format concise host-owned `TrustedGuidance` prefix attached to every agent turn (ADR 0003 D2.4).
    pub fn trusted_guidance_prompt(&self) -> String {
        let snap = self.workflow_snapshot();
        format!(
            "[AISLE Studio Live Context — Host TrustedGuidance]\n{}\n\
             ARP robot-exec/2 live visual control is available via `robot_v2_observe` (returns live camera image blocks), \
             `robot_v2_open_session`, `robot_v2_claim` (`base < arm < gripper`), `robot_v2_submit_motion`, `robot_v2_stop`, \
             `robot_v2_rearm`, `robot_v2_sync_scene`, and `robot_v2_distill_skill`. Passing main-workflow trials can also be \
             distilled into Dora 1.1.0 skills via `evidence.distill_dora_skill`.\n",
            serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".into())
        )
    }

    /// Persist canonical session transcript + rolling summary in owner-only `0600` JSON (ADR 0003 D3.2).
    pub fn save_session_transcript(&self, record: &AgentSessionRecord) -> std::io::Result<PathBuf> {
        let safe_id: String = record
            .session_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let path = self
            .aisle_root
            .join("agent-sessions")
            .join(format!("{safe_id}.json"));
        let bytes = serde_json::to_vec_pretty(record).map_err(std::io::Error::other)?;
        write_owner_only_file(&path, &bytes)?;
        Ok(path)
    }

    pub fn load_session_transcript(&self, session_id: &str) -> Option<AgentSessionRecord> {
        let safe_id: String = session_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let path = self
            .aisle_root
            .join("agent-sessions")
            .join(format!("{safe_id}.json"));
        let bytes = std::fs::read(path).ok()?;
        serde_json::from_slice(&bytes).ok()
    }
}

impl ToolHandler for StudioControlBus {
    fn configured_batch_count(&self) -> u64 {
        self.run
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .configured_batch_count()
    }

    fn execute(
        &self,
        spec: &ToolSpec,
        arguments: &Value,
        expected_state_rev: Option<u64>,
    ) -> Result<(Value, u64), AgentError> {
        let tx_num = self.next_tx.fetch_add(1, Ordering::Relaxed);
        self.execute_transaction(
            spec,
            arguments,
            expected_state_rev,
            &format!("local-{tx_num:06}"),
        )
    }

    fn audit_snapshot(&self, target_page: &str) -> Option<Value> {
        let snapshot = match target_page {
            "shell" => self
                .shell
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "robot" => self
                .robot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "scene" => self
                .scene
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "survey" => self
                .survey
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "task" => self
                .task
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "run" => self
                .run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "evidence" => self
                .evidence
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            "arp" => self
                .arp
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            _ => return None,
        };
        Some(snapshot)
    }

    fn execute_transaction(
        &self,
        spec: &ToolSpec,
        arguments: &Value,
        expected_state_rev: Option<u64>,
        tx_id: &str,
    ) -> Result<(Value, u64), AgentError> {
        let policy = *self.policy.lock().unwrap_or_else(|e| e.into_inner());
        let mode = match policy {
            AgentPolicy::PreviewFirst => ApplyMode::PreviewOnly,
            _ => ApplyMode::AutoCommitWithUndo,
        };
        let origin = self.origin.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let cmd = AgentCommand {
            tx_id: tx_id.to_owned(),
            target_page: spec.target_page.clone(),
            op: spec.name.clone(),
            args: arguments.clone(),
            mode,
            expected_state_rev: expected_state_rev
                .or_else(|| arguments.get("expected_state_rev").and_then(Value::as_u64)),
            provenance: origin,
        };

        // Special cross-store operations
        if cmd.op == "shell.list_tools" {
            let page = arguments.get("page").and_then(Value::as_str);
            let additional = arguments["additional_only"].as_bool().unwrap_or(false);
            let registry = self.build_registry();
            let primary = registry.list_visible();
            let tools = registry.list().into_iter()
                .filter(|t| page.is_none_or(|p| t.target_page == p))
                .filter(|t| {
                    let first = primary.iter().any(|p| p.name == t.name);
                    if first { !additional } else { t.target_page != "arp" }
                })
                .map(|t| json!({
                    "name": t.name, "wire_name": dorobot_agent_bridge::mcp_wire_tool_name(&t.name),
                    "description": t.description, "inputSchema": t.input_schema,
                    "target_page": t.target_page, "safety_tier": t.safety_tier,
                })).collect::<Vec<_>>();
            return Ok((json!({"tools":tools}), self.current_state_rev("shell")));
        }
        if cmd.op == "shell.get_workflow_state" {
            let rev = self.current_state_rev("shell");
            return Ok((self.workflow_snapshot(), rev));
        }
        if cmd.op == "shell.stop_all" {
            let stop = self
                .run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stop_all_runs();
            self.arp
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .trigger_emergency_stop("shell.stop_all");
            let res = self
                .shell
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .execute_command(&cmd)?;
            self.record_invalidation(UiInvalidation {
                pages: vec!["shell".into(), "aisle_run".into()],
                refresh_pipeline_badges: true,
                refresh_viewport: false,
            });
            let mut payload = res.payload;
            for key in ["status", "stopped", "batches_signalled"] {
                payload[key] = stop[key].clone();
            }
            return Ok((payload, res.state_rev));
        }

        let res = match spec.target_page.as_str() {
            "shell" => self
                .shell
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .execute_command(&cmd)?,
            "robot" => {
                if cmd.op == "robot.select" {
                    let task = self.task.lock().unwrap_or_else(|e| e.into_inner());
                    let run = self.run.lock().unwrap_or_else(|e| e.into_inner());
                    if task.changing_controller() || run.workbench_in_use() {
                        return Err(AgentError::InvalidArgs(
                            "Wait for the active workbench job".into(),
                        ));
                    }
                }
                let res = self
                    .robot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .execute_command(&cmd)?;
                if cmd.op == "robot.select" {
                    let (robot_name, reach_m) = {
                        let r = self.robot.lock().unwrap_or_else(|e| e.into_inner());
                        (r.robot.clone(), r.reach_m())
                    };
                    self.scene
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_robot_reach_m(reach_m);
                    self.task
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .set_robot(&robot_name);
                    self.run
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .changing_setup();
                }
                res
            }
            "scene" => {
                let head = (cmd.op == "scene.render_view" && cmd.args["view"] == "robot_head")
                    .then(|| {
                        let robot = self.robot.lock().unwrap_or_else(|e| e.into_inner());
                        (robot.robot.clone(), robot.joint_positions_rad.clone())
                    });
                let mut scene = self.scene.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((name, pose)) = head {
                    scene.update_head_pose(&name, &pose)?;
                }
                scene.execute_command(&cmd)?
            }
            "survey" => {
                let res = self
                    .survey
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .execute_command(&cmd)?;
                if cmd.op == "survey.commit_asset_revision" {
                    self.scene
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .reload_catalog();
                }
                res
            }
            "task" => {
                let result = self
                    .task
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .execute_command(&cmd)?;
                if matches!(
                    cmd.op.as_str(),
                    "task.prepare_controller"
                        | "task.select_revision"
                        | "task.clear_binding"
                        | "task.bind_scene"
                ) {
                    self.run
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .changing_setup();
                }
                result
            }
            "run" => self
                .run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .execute_command(&cmd)?,
            "evidence" => {
                let res = self
                    .evidence
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .execute_command(&cmd)?;
                if cmd.op == "evidence.open_in_scene_editor" {
                    let pin = self
                        .evidence
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending_open_scene
                        .take();
                    if let Some(pin) = pin {
                        let _ = self
                            .scene
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .open_scene_revision(&pin);
                    }
                    self.shell
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .sync_from_ui("aisle_scene", "composer_mode");
                }
                res
            }
            "arp" => self
                .arp
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .execute_command(&cmd)?,
            other => return Err(AgentError::UnknownTool(format!("unknown target_page `{other}`"))),
        };

        if !res.invalidation.pages.is_empty()
            || res.invalidation.refresh_pipeline_badges
            || res.invalidation.refresh_viewport
        {
            self.record_invalidation(res.invalidation);
        }
        Ok((res.payload, res.state_rev))
    }

    fn current_state_rev(&self, target_page: &str) -> u64 {
        match target_page {
            "shell" => self.shell.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "robot" => self.robot.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "scene" => self.scene.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "survey" => self.survey.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "task" => self.task.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "run" => self.run.lock().unwrap_or_else(|e| e.into_inner()).state_rev(),
            "evidence" => {
                let mut evidence = self.evidence.lock().unwrap_or_else(|e| e.into_inner());
                evidence.refresh_batches();
                evidence.state_rev()
            }
            "arp" => self
                .arp
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .state_rev(),
            _ => 1,
        }
    }
}

static PENDING_RUN_SUB_MODE: std::sync::OnceLock<Mutex<Option<String>>> =
    std::sync::OnceLock::new();

static PENDING_DORA_FACTORY_SCENARIO: std::sync::OnceLock<Mutex<Option<String>>> =
    std::sync::OnceLock::new();

#[derive(Clone, Debug)]
pub enum PendingDoraAction {
    /// Immediately select `scenario_id` in `仿真管理` and execute its frozen/patched Dora skill live.
    RerunLiveSkill { scenario_id: String },
    /// Immediately persist `spec`, switch to `自进化实验`, and dispatch it into the W1–W4 worker pool.
    LaunchRsiExperiment {
        spec: crate::api::rsi_experiments::RsiExperimentSpec,
    },
}

static PENDING_DORA_ACTION: std::sync::OnceLock<Mutex<Option<PendingDoraAction>>> =
    std::sync::OnceLock::new();

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveSceneRef {
    pub id: String,
    pub revision: u64,
    pub name: String,
}

static ACTIVE_EDITOR_SCENE: std::sync::OnceLock<Mutex<Option<ActiveSceneRef>>> =
    std::sync::OnceLock::new();

/// Publishes the currently open saved scene in `2 Scene` so `3 Task` and `4 Run -> Learn & Verify`
/// stay contextually synced to the scene the operator is actually editing.
pub fn set_active_editor_scene(scene: Option<ActiveSceneRef>) {
    let slot = ACTIVE_EDITOR_SCENE.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        if *g != scene {
            *g = scene;
        }
    }
}

/// Reads the most recently active saved scene from `2 Scene`.
pub fn active_editor_scene() -> Option<ActiveSceneRef> {
    let slot = ACTIVE_EDITOR_SCENE.get_or_init(|| Mutex::new(None));
    slot.lock().ok().and_then(|g| g.clone())
}

/// Requests a sub-mode switch on the Run tab (`live`, `batch`, or `dora_factory`).
pub fn request_run_sub_mode(sub_mode: &str) {
    let slot = PENDING_RUN_SUB_MODE.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        *g = Some(sub_mode.trim().to_ascii_lowercase());
    }
}

/// Drains any pending Run tab sub-mode switch requested by `shell.navigate`.
pub fn take_pending_run_sub_mode() -> Option<String> {
    let slot = PENDING_RUN_SUB_MODE.get_or_init(|| Mutex::new(None));
    slot.lock().ok().and_then(|mut g| g.take())
}

/// Returns whether a Run tab sub-mode switch is still waiting to be applied by the UI.
pub fn has_pending_run_sub_mode() -> bool {
    let slot = PENDING_RUN_SUB_MODE.get_or_init(|| Mutex::new(None));
    slot.lock().ok().is_some_and(|g| g.is_some())
}

/// Requests that Dora Skill Factory pre-select a specific scenario/skill ID when opened.
pub fn request_dora_factory_scenario(scenario_id: Option<&str>) {
    let slot = PENDING_DORA_FACTORY_SCENARIO.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        *g = scenario_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
}

/// Drains any pending Dora Skill Factory scenario pre-selection.
pub fn take_pending_dora_factory_scenario() -> Option<String> {
    let slot = PENDING_DORA_FACTORY_SCENARIO.get_or_init(|| Mutex::new(None));
    slot.lock().ok().and_then(|mut g| g.take())
}

/// Queues a host-dispatched Dora skill live re-run or RSI repair experiment for `4 Run`.
pub fn request_dora_action(action: PendingDoraAction) {
    let slot = PENDING_DORA_ACTION.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = slot.lock() {
        *g = Some(action);
    }
}

/// Drains any pending Dora live re-run or RSI repair experiment request.
pub fn take_pending_dora_action() -> Option<PendingDoraAction> {
    let slot = PENDING_DORA_ACTION.get_or_init(|| Mutex::new(None));
    slot.lock().ok().and_then(|mut g| g.take())
}
