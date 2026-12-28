//! Host-owned MCP stdio bridge (`aisle-mcp-bridge`) and authenticated owner-only (`0600`)
//! local Unix control socket server (ADR 0003 D3.2, D4.2, D5).

use crate::security::{
    append_audit_record, constant_time_eq, mcp_wire_tool_name, now_unix_ms, set_owner_only_dir,
    set_owner_only_file, ApprovalGate, AuditRecord, BridgeCredentials, ComputeGuard,
    PendingApproval, ToolRegistry, APPROVAL_DEFAULT_DENY_SECS, ENV_AGENT_CAPABILITY,
    ENV_CONTROL_SOCK, ENV_FENCE_GEN, ENV_SESSION_ID,
};
use crate::types::{AgentError, AgentOrigin, AgentPolicy, RuntimeKind, SafetyTier, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Envelope sent from `aisle-mcp-bridge` to the running Studio host over the local socket.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SocketRequest {
    pub capability_token: String,
    pub session_id: String,
    pub fence_generation: u64,
    pub kind: SocketRequestKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SocketRequestKind {
    ListTools,
    CallTool {
        tool: String,
        arguments: Value,
        expected_state_rev: Option<u64>,
        approval_id: Option<String>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SocketResponse {
    pub ok: bool,
    pub result: Option<Value>,
    pub error: Option<AgentError>,
    pub state_rev: Option<u64>,
}

/// Callback implemented by Studio's `StudioControlBus` (or a Phase 0 test harness).
pub trait ToolHandler: Send + Sync {
    fn execute(
        &self,
        spec: &ToolSpec,
        arguments: &Value,
        expected_state_rev: Option<u64>,
    ) -> Result<(Value, u64), AgentError>;
    /// The host allocates the ID before execution so a scene revision or
    /// recorded trial can refer back to the same audit entry.
    fn execute_transaction(
        &self,
        spec: &ToolSpec,
        arguments: &Value,
        expected_state_rev: Option<u64>,
        _tx_id: &str,
    ) -> Result<(Value, u64), AgentError> {
        self.execute(spec, arguments, expected_state_rev)
    }
    fn audit_snapshot(&self, _page: &str) -> Option<Value> {
        None
    }
    fn current_state_rev(&self, target_page: &str) -> u64;
    fn configured_batch_count(&self) -> u64 {
        1
    }
}

struct CommandAudit {
    tx_id: String,
    args_sha256: String,
    before_hash: Option<String>,
    after_hash: Option<String>,
}

fn digest_json(value: &Value) -> String {
    use sha2::{Digest, Sha256};
    let mut canonical = value.clone();
    canonical.sort_all_objects();
    format!("{:x}", Sha256::digest(canonical.to_string().as_bytes()))
}

pub type ApprovalHook = Arc<dyn Fn(&PendingApproval, &ToolSpec) + Send + Sync>;

/// Single enforcement point for all Studio MCP tool calls (ADR 0003 D3.2 & D5).
pub struct HostSecurityDispatcher {
    pub registry: ToolRegistry,
    pub policy: Mutex<AgentPolicy>,
    pub compute_guard: Mutex<ComputeGuard>,
    pub approval_gate: Mutex<ApprovalGate>,
    pub handler: Arc<dyn ToolHandler>,
    audit_path: Mutex<Option<PathBuf>>,
    origin: Mutex<AgentOrigin>,
    approval_hook: Mutex<Option<ApprovalHook>>,
    next_tx: std::sync::atomic::AtomicU64,
}

impl HostSecurityDispatcher {
    pub fn new(registry: ToolRegistry, policy: AgentPolicy, handler: Arc<dyn ToolHandler>) -> Self {
        Self {
            registry,
            policy: Mutex::new(policy),
            compute_guard: Mutex::new(ComputeGuard::default()),
            approval_gate: Mutex::new(ApprovalGate::default()),
            handler,
            audit_path: Mutex::new(None),
            origin: Mutex::new(AgentOrigin {
                runtime: RuntimeKind::Codex,
                model: "local".into(),
                session_id: "default".into(),
                turn_id: "t0".into(),
                prompt_sha256: String::new(),
            }),
            approval_hook: Mutex::new(None),
            next_tx: std::sync::atomic::AtomicU64::new(1),
        }
    }

    pub fn set_audit_path(&self, path: Option<PathBuf>) {
        *self.audit_path.lock().unwrap_or_else(|e| e.into_inner()) = path;
    }

    pub fn set_origin(&self, origin: AgentOrigin) {
        *self.origin.lock().unwrap_or_else(|e| e.into_inner()) = origin;
    }

    pub fn set_approval_hook(&self, hook: ApprovalHook) {
        *self.approval_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    }

    pub fn waiting_approvals(&self) -> Vec<(PendingApproval, Option<ToolSpec>)> {
        let gate = self.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.waiting()
            .into_iter()
            .map(|p| {
                let spec = self.registry.get(&p.tool).cloned();
                (p, spec)
            })
            .collect()
    }

    fn transaction_id(&self) -> String {
        let seq = self.next_tx.fetch_add(1, Ordering::Relaxed);
        format!("tx-{}-{}-{seq:06}", now_unix_ms(), std::process::id())
    }

    fn record_audit(
        &self,
        page: &str,
        op: &str,
        tier: SafetyTier,
        approval_id: Option<&str>,
        rev_before: u64,
        rev_after: u64,
        outcome: &str,
    ) -> bool {
        let policy = *self.policy.lock().unwrap_or_else(|e| e.into_inner());
        self.record_audit_under(
            page,
            op,
            tier,
            approval_id,
            rev_before,
            rev_after,
            outcome,
            policy,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_audit_under(
        &self,
        page: &str,
        op: &str,
        tier: SafetyTier,
        approval_id: Option<&str>,
        rev_before: u64,
        rev_after: u64,
        outcome: &str,
        policy: AgentPolicy,
        command: Option<CommandAudit>,
    ) -> bool {
        let Some(path) = self
            .audit_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return false;
        };
        let origin = self
            .origin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let rec = AuditRecord {
            tx_id: command
                .as_ref()
                .map(|c| c.tx_id.clone())
                .unwrap_or_else(|| self.transaction_id()),
            args_sha256: command.as_ref().map(|c| c.args_sha256.clone()),
            before_hash: command.as_ref().and_then(|c| c.before_hash.clone()),
            after_hash: command.and_then(|c| c.after_hash),
            timestamp_ms: now_unix_ms(),
            origin,
            page: page.to_owned(),
            op: op.to_owned(),
            safety_tier: tier,
            approval_id: approval_id.map(str::to_owned),
            state_rev_before: rev_before,
            state_rev_after: rev_after,
            outcome: outcome.to_owned(),
            policy: Some(policy),
        };
        append_audit_record(&path, &rec).is_ok()
    }

    /// Gate events make no change to the target document. Take one snapshot
    /// so an unrelated UI edit cannot look like a change caused by a denial.
    fn record_gate_event(&self, tool: &str, args: &Value, approval: Option<&str>, outcome: &str) {
        let Some(spec) = self.registry.get(tool) else {
            self.record_audit(
                "host",
                tool,
                SafetyTier::RequiresHumanApproval,
                approval,
                0,
                0,
                outcome,
            );
            return;
        };
        let page = &spec.target_page;
        let revision = self.handler.current_state_rev(page);
        let digest = self.handler.audit_snapshot(page).as_ref().map(digest_json);
        let policy = *self.policy.lock().unwrap_or_else(|e| e.into_inner());
        self.record_audit_under(
            page,
            &spec.name,
            spec.safety_tier,
            approval,
            revision,
            revision,
            outcome,
            policy,
            Some(CommandAudit {
                tx_id: self.transaction_id(),
                args_sha256: digest_json(args),
                before_hash: digest.clone(),
                after_hash: digest,
            }),
        );
    }

    /// Records the operator's decision on a pending approval and writes it to the audit log.
    /// Returns the request when the decision was accepted (not unknown, not past its deadline).
    pub fn decide_approval(&self, approval_id: &str, approved: bool) -> Option<PendingApproval> {
        let (accepted, entry) = {
            let mut gate = self.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
            let accepted = gate.decide(approval_id, approved);
            (accepted, gate.get(approval_id))
        };
        let entry = entry?;
        let outcome = match (accepted, approved) {
            (true, true) => "approved_by_operator",
            (true, false) => "denied_by_operator",
            (false, _) => "approval_expired",
        };
        self.record_gate_event(&entry.tool, &entry.args, Some(approval_id), outcome);
        accepted.then_some(entry)
    }

    /// Writes one audit entry for something the agent runtime did outside the Studio tool
    /// catalog (a shell command or a file change by an unsandboxed runtime). `policy` is the
    /// policy the turn was started under, which is what decided its sandbox. Returns whether the
    /// entry reached the log.
    pub fn audit_runtime_event(&self, op: &str, outcome: &str, policy: AgentPolicy) -> bool {
        self.record_audit_under(
            "runtime",
            op,
            SafetyTier::RequiresHumanApproval,
            None,
            0,
            0,
            outcome,
            policy,
            None,
        )
    }

    /// Writes one audit entry for a request of the agent that the Studio itself refused or
    /// carried out outside the tool catalog (an `AISLE_ACTION`), with the tier of that request.
    pub fn audit_agent_event(&self, op: &str, tier: SafetyTier, outcome: &str) -> bool {
        self.record_audit("agent", op, tier, None, 0, 0, outcome)
    }

    /// Writes one audit entry for something the operator did by hand in the Studio (page
    /// `operator`), such as choosing another safety policy. Returns whether it reached the log.
    pub fn audit_operator_event(&self, op: &str, outcome: &str) -> bool {
        self.record_audit("operator", op, SafetyTier::RequiresHumanApproval, None, 0, 0, outcome)
    }

    /// Total number of dispatchable tools (including compat aliases omitted from `tools/list`).
    pub fn registry_len(&self) -> usize {
        self.registry.len()
    }

    /// Reset per-turn compute budget at the start of a new operator chat turn.
    pub fn reset_turn(&self) {
        self.compute_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_turn();
    }

    pub fn list_tools_json(&self) -> Value {
        let tools: Vec<Value> = self
            .registry
            .list_visible()
            .into_iter()
            .map(|spec| {
                json!({
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.input_schema,
                })
            })
            .collect();
        json!({ "tools": tools })
    }

    /// Authoritative single-enforcement-point call path:
    /// 1. Host-side `ToolRegistry::authorize_call` (strictly rejects `safety_tier` in arguments).
    /// 2. Mandatory `expected_state_rev` CAS check on all mutating (`DraftMutation`) calls.
    /// 3. `ComputeGuard` per-call & per-turn cumulative trial cap on `ComputeJob` calls.
    /// 4. `ApprovalGate` default-deny block on `RequiresHumanApproval` (or escalated compute).
    pub fn dispatch_tool(
        &self,
        tool: &str,
        arguments: &Value,
        expected_state_rev: Option<u64>,
        approval_id: Option<&str>,
    ) -> Result<(Value, u64), AgentError> {
        let policy = *self.policy.lock().unwrap_or_else(|e| e.into_inner());
        let spec = match self.registry.authorize_call(tool, arguments, policy) {
            Ok(s) => s,
            Err(err) => {
                self.record_gate_event(tool, arguments, approval_id, &format!("rejected:{err}"));
                return Err(err);
            }
        };
        if !arguments.is_object() {
            let err = AgentError::InvalidArgs("Tool arguments must be a JSON object".into());
            self.record_gate_event(&spec.name, arguments, approval_id, "invalid_args");
            return Err(err);
        }
        // Pin the number of repetitions before applying the compute budget. The
        // worker must receive this exact count even if the UI changes its config.
        let normalized;
        let arguments = if spec.name == "run.start_batch" {
            let mut args = arguments.clone();
            let seeds = args["seeds"].as_array().map(|a| a.len() as u64);
            let count = args["trial_count"]
                .as_u64()
                .or(seeds)
                .unwrap_or_else(|| self.handler.configured_batch_count());
            if count == 0
                || seeds.is_some_and(|n| n != count)
                || (args.get("trial_count").is_some() && !args["trial_count"].is_u64())
            {
                self.record_gate_event(&spec.name, arguments, approval_id, "invalid_batch_size");
                return Err(AgentError::InvalidArgs(
                    "Batch size must be positive and match the seed list".into(),
                ));
            }
            args["trial_count"] = json!(count);
            normalized = args;
            &normalized
        } else {
            arguments
        };
        let current_rev = self.handler.current_state_rev(&spec.target_page);

        // Enforce mandatory CAS expected_state_rev for all mutating commands (ADR 0003 Rev 4),
        // except ARP robot-exec/2 (`target_page == "arp"`), which enforces its own control_epoch + request_id fencing.
        if spec.safety_tier == SafetyTier::DraftMutation && spec.target_page != "arp" {
            let supplied = expected_state_rev.or_else(|| {
                arguments
                    .get("expected_state_rev")
                    .and_then(Value::as_u64)
            });
            if supplied != Some(current_rev) {
                let err = AgentError::ConflictStaleRevision {
                    expected: supplied,
                    current: current_rev,
                };
                self.record_gate_event(tool, arguments, approval_id, "conflict_stale_revision");
                return Err(err);
            }
        }

        // Enforce ComputeJob blast-radius limits (per-call <= 8, per-turn <= 16, remote fleet escalation).
        // Interactive single-step local ARP sim motions (`robot_v2_submit_motion` / `robot_v2_exec`
        // with `!remote_fleet && trials <= 1`) are governed by ARP's token-bucket, stop-latch, and
        // self-collision guards rather than the multi-trial batch sweep budget.
        let remote_fleet = arguments
            .get("remote_fleet")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let trials = arguments
            .get("trial_count")
            .or_else(|| arguments.get("repeats"))
            .and_then(Value::as_u64)
            .unwrap_or(1) as usize;
        let is_single_local_arp_motion = !remote_fleet
            && trials <= 1
            && matches!(spec.name.as_str(), "robot_v2_submit_motion" | "robot_v2_exec");
        let enforce_compute = spec.safety_tier == SafetyTier::ComputeJob
            && !is_single_local_arp_motion
            && (remote_fleet || policy.enforces_compute_budget());
        let mut budget_snapshot: Option<(usize, usize, usize)> = None;
        if enforce_compute {
            let consume_res = {
                let mut guard = self.compute_guard.lock().unwrap_or_else(|e| e.into_inner());
                let res = guard.try_consume(trials, remote_fleet);
                if res.is_ok() {
                    budget_snapshot = Some((
                        guard.remaining_in_turn(),
                        guard.max_auto_trials_per_turn,
                        guard.max_auto_batch_trials,
                    ));
                }
                res
            };
            if let Err(err) = consume_res {
                // Escalate over-budget compute calls to human approval if not already approved.
                if !self.redeem_approval(approval_id, &spec.name, arguments) {
                    self.record_gate_event(tool, arguments, approval_id, "compute_budget_exceeded");
                    return Err(err);
                }
            }
        }

        // Hard safety boundary: `RequiresHumanApproval` ALWAYS blocks until explicitly approved
        // (under every policy; see `AgentPolicy::requires_human_approval`).
        if policy.requires_human_approval(spec.safety_tier)
            && !self.redeem_approval(approval_id, &spec.name, arguments)
        {
            let (id, pending) = {
                let mut gate = self.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
                let id = gate.request(
                    spec.name.clone(),
                    arguments.clone(),
                    Duration::from_secs(APPROVAL_DEFAULT_DENY_SECS),
                );
                let pending = gate.get(&id);
                (id, pending)
            };
            if let (Some(p), Some(hook)) = (
                pending.as_ref(),
                self.approval_hook
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone(),
            ) {
                hook(p, spec);
            }
            self.record_gate_event(tool, arguments, Some(&id), "approval_required");
            return Err(AgentError::ApprovalRequired {
                tool: spec.name.clone(),
                approval_id: id,
            });
        }

        let audited = spec.safety_tier != SafetyTier::ReadOnly
            || matches!(
                spec.name.as_str(),
                "shell.stop_all" | "robot.highlight_joints"
            );
        let tx_id = self.transaction_id();
        let snapshot = || {
            self.handler
                .audit_snapshot(&spec.target_page)
                .as_ref()
                .map(digest_json)
        };
        let before_hash = if audited { snapshot() } else { None };
        let mut res = self
            .handler
            .execute_transaction(spec, arguments, expected_state_rev, &tx_id);
        if audited {
            let (rev_after, outcome) = match &res {
                Ok((value, rev)) if value["status"] == "preview_staged" => {
                    (*rev, "preview_staged".into())
                }
                Ok((_, rev)) => (*rev, "committed".into()),
                Err(err) => (
                    self.handler.current_state_rev(&spec.target_page),
                    format!("error:{err}"),
                ),
            };
            self.record_audit_under(
                &spec.target_page,
                &spec.name,
                spec.safety_tier,
                approval_id,
                current_rev,
                rev_after,
                &outcome,
                policy,
                Some(CommandAudit {
                    tx_id,
                    args_sha256: digest_json(arguments),
                    before_hash,
                    after_hash: snapshot(),
                }),
            );
        }
        if let (Ok((ref mut val, _)), Some((rem, turn_max, per_call_max))) =
            (&mut res, budget_snapshot)
        {
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "_compute_budget".into(),
                    json!({
                        "turn_remaining": rem,
                        "turn_max": turn_max,
                        "per_call_max": per_call_max,
                    }),
                );
            }
        }
        res
    }

    /// Whether this very call (tool and arguments) was approved by the operator and has not
    /// run yet; a true answer uses the approval up.
    fn redeem_approval(&self, approval_id: Option<&str>, tool: &str, arguments: &Value) -> bool {
        let Some(id) = approval_id else {
            return false;
        };
        let mut gate = self.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.redeem(id, tool, arguments, Instant::now())
    }

    /// Stop All: withdraws every request still waiting for the operator (each one is written
    /// to the audit log) and resets the turn's compute budget. Returns the withdrawn ids.
    pub fn stop_all(&self) -> Vec<String> {
        let waiting = {
            let mut gate = self.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
            let waiting = gate.waiting();
            gate.withdraw_all();
            waiting
        };
        for entry in &waiting {
            self.record_gate_event(
                &entry.tool,
                &entry.args,
                Some(&entry.id),
                "withdrawn_by_stop_all",
            );
        }
        self.compute_guard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_turn();
        waiting.into_iter().map(|entry| entry.id).collect()
    }
}

/// Phase 0 minimal echo + workflow-state store for standalone spike & automated integration tests.
pub struct EchoTestHandler {
    revs: Mutex<HashMap<String, u64>>,
    notes: Mutex<Vec<String>>,
}

impl Default for EchoTestHandler {
    fn default() -> Self {
        let mut revs = HashMap::new();
        revs.insert("shell".into(), 1);
        revs.insert("scene".into(), 1);
        revs.insert("run".into(), 1);
        revs.insert("robot".into(), 1);
        Self {
            revs: Mutex::new(revs),
            notes: Mutex::new(Vec::new()),
        }
    }
}

impl EchoTestHandler {
    pub fn default_registry() -> ToolRegistry {
        let mut reg = ToolRegistry::default();
        reg.register(ToolSpec {
            name: "studio.echo".into(),
            target_page: "shell".into(),
            description: "Echo structured payload to verify AISLE Studio MCP bridge round-trip.".into(),
            input_schema: json!({
                "type": "object",
                "properties": { "message": { "type": "string" } },
                "required": ["message"]
            }),
            safety_tier: SafetyTier::ReadOnly,
            impact_summary: None,
        });
        reg.register(ToolSpec {
            name: "scene.append_note".into(),
            target_page: "scene".into(),
            description: "Reversible draft mutation guarded by expected_state_rev CAS.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "note": { "type": "string" },
                    "expected_state_rev": { "type": "integer" }
                },
                "required": ["note", "expected_state_rev"]
            }),
            safety_tier: SafetyTier::DraftMutation,
            impact_summary: None,
        });
        reg.register(ToolSpec {
            name: "run.start_batch".into(),
            target_page: "run".into(),
            description: "Launch a seeded Nexus batch sweep (subject to ComputeJob limits).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "trial_count": { "type": "integer" },
                    "remote_fleet": { "type": "boolean" }
                }
            }),
            safety_tier: SafetyTier::ComputeJob,
            impact_summary: Some("Launches simulation trials".into()),
        });
        reg.register(ToolSpec {
            name: "robot.run_hardware_preflight".into(),
            target_page: "robot".into(),
            description: "Read-only DDS preflight against physical robot network (human approval required).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "endpoint": { "type": "string" },
                    "robot": { "type": "string" }
                },
                "required": ["endpoint", "robot"]
            }),
            safety_tier: SafetyTier::RequiresHumanApproval,
            impact_summary: Some("Connects read-only DDS observer to physical robot network".into()),
        });
        reg
    }

    pub fn bump_manual_edit(&self, page: &str) -> u64 {
        let mut revs = self.revs.lock().unwrap_or_else(|e| e.into_inner());
        let e = revs.entry(page.to_owned()).or_insert(1);
        *e += 1;
        *e
    }
}

impl ToolHandler for EchoTestHandler {
    fn execute(
        &self,
        spec: &ToolSpec,
        arguments: &Value,
        _expected_state_rev: Option<u64>,
    ) -> Result<(Value, u64), AgentError> {
        let mut revs = self.revs.lock().unwrap_or_else(|e| e.into_inner());
        let rev = revs.entry(spec.target_page.clone()).or_insert(1);
        match spec.name.as_str() {
            "studio.echo" => {
                let msg = arguments
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                Ok((json!({ "echo": msg, "bridge": "aisle_studio" }), *rev))
            }
            "scene.append_note" => {
                let note = arguments
                    .get("note")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `note`".into()))?;
                self.notes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(note.to_owned());
                *rev += 1;
                Ok((json!({ "stored": note, "state_rev": *rev }), *rev))
            }
            "run.start_batch" => {
                let n = arguments
                    .get("trial_count")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                *rev += 1;
                Ok((json!({ "launched_trials": n, "state_rev": *rev }), *rev))
            }
            "robot.run_hardware_preflight" => {
                let ep = arguments
                    .get("endpoint")
                    .and_then(Value::as_str)
                    .unwrap_or("en0@0");
                Ok((json!({ "dds_preflight": "ok", "endpoint": ep }), *rev))
            }
            other => Err(AgentError::UnknownTool(other.to_owned())),
        }
    }

    fn current_state_rev(&self, target_page: &str) -> u64 {
        *self
            .revs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(target_page)
            .unwrap_or(&1)
    }
}

/// Owner-only (`0600`) local Unix domain socket server running inside the AISLE Studio host.
#[cfg(unix)]
pub struct ControlSocketServer {
    socket_path: PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl ControlSocketServer {
    pub fn start(
        creds: BridgeCredentials,
        dispatcher: Arc<HostSecurityDispatcher>,
    ) -> std::io::Result<Self> {
        if let Some(parent) = creds.socket_path.parent() {
            std::fs::create_dir_all(parent)?;
            set_owner_only_dir(parent)?;
        }
        let _ = std::fs::remove_file(&creds.socket_path);
        let listener = UnixListener::bind(&creds.socket_path)?;
        set_owner_only_file(&creds.socket_path)?;
        listener.set_nonblocking(true)?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let socket_path = creds.socket_path.clone();

        let handle = std::thread::Builder::new()
            .name("aisle-control-sock".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let c = creds.clone();
                            let d = Arc::clone(&dispatcher);
                            let _ = std::thread::Builder::new()
                                .name("aisle-control-client".into())
                                .spawn(move || {
                                    let _ = handle_socket_client(stream, &c, &d);
                                });
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            socket_path,
            stop,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

#[cfg(unix)]
impl Drop for ControlSocketServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

#[cfg(unix)]
fn handle_socket_client(
    stream: UnixStream,
    expected: &BridgeCredentials,
    dispatcher: &HostSecurityDispatcher,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        let resp = match serde_json::from_str::<SocketRequest>(&line) {
            Err(err) => SocketResponse {
                ok: false,
                result: None,
                error: Some(AgentError::Protocol(format!("invalid socket frame: {err}"))),
                state_rev: None,
            },
            Ok(req) => {
                if !constant_time_eq(&req.capability_token, &expected.capability_token)
                    || req.session_id != expected.session_id
                {
                    SocketResponse {
                        ok: false,
                        result: None,
                        error: Some(AgentError::Unauthorized),
                        state_rev: None,
                    }
                } else if req.fence_generation != expected.fence_generation {
                    SocketResponse {
                        ok: false,
                        result: None,
                        error: Some(AgentError::StaleFenceGeneration {
                            received: req.fence_generation,
                            current: expected.fence_generation,
                        }),
                        state_rev: None,
                    }
                } else {
                    match req.kind {
                        SocketRequestKind::ListTools => SocketResponse {
                            ok: true,
                            result: Some(dispatcher.list_tools_json()),
                            error: None,
                            state_rev: None,
                        },
                        SocketRequestKind::CallTool {
                            tool,
                            arguments,
                            expected_state_rev,
                            approval_id,
                        } => match dispatcher.dispatch_tool(
                            &tool,
                            &arguments,
                            expected_state_rev,
                            approval_id.as_deref(),
                        ) {
                            Ok((val, rev)) => SocketResponse {
                                ok: true,
                                result: Some(val),
                                error: None,
                                state_rev: Some(rev),
                            },
                            Err(err) => SocketResponse {
                                ok: false,
                                result: None,
                                error: Some(err),
                                state_rev: None,
                            },
                        },
                    }
                }
            }
        };
        let encoded = serde_json::to_string(&resp).map_err(std::io::Error::other)?;
        writeln!(writer, "{encoded}")?;
        writer.flush()?;
        line.clear();
    }
    Ok(())
}

/// Client helper used by `aisle-mcp-bridge` to forward an MCP call to the Studio host socket.
#[cfg(unix)]
pub fn call_host_socket(
    creds: &BridgeCredentials,
    kind: SocketRequestKind,
) -> Result<SocketResponse, AgentError> {
    let mut stream = UnixStream::connect(&creds.socket_path)
        .map_err(|e| AgentError::Protocol(format!("connect control socket failed: {e}")))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .map_err(|e| AgentError::Protocol(e.to_string()))?;
    let req = SocketRequest {
        capability_token: creds.capability_token.clone(),
        session_id: creds.session_id.clone(),
        fence_generation: creds.fence_generation,
        kind,
    };
    let line = serde_json::to_string(&req).map_err(|e| AgentError::Protocol(e.to_string()))?;
    writeln!(stream, "{line}").map_err(|e| AgentError::Protocol(e.to_string()))?;
    stream
        .flush()
        .map_err(|e| AgentError::Protocol(e.to_string()))?;
    let mut reader = BufReader::new(stream);
    let mut reply = String::new();
    reader
        .read_line(&mut reply)
        .map_err(|e| AgentError::Protocol(format!("read socket reply failed: {e}")))?;
    serde_json::from_str(&reply)
        .map_err(|e| AgentError::Protocol(format!("malformed socket reply: {e}")))
}

/// Runs the newline-delimited MCP JSON-RPC 2.0 server over arbitrary `BufRead` / `Write` streams.
/// Used directly by `aisle-mcp-bridge` (stdin/stdout) and by in-process tests.
pub fn serve_mcp_stdio<R: BufRead, W: Write, F>(
    reader: R,
    mut writer: W,
    mut dispatch: F,
) -> std::io::Result<()>
where
    F: FnMut(SocketRequestKind) -> SocketResponse,
{
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {err}") }
                });
                writeln!(writer, "{err_resp}")?;
                writer.flush()?;
                continue;
            }
        };
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications (no `id`) receive no response per JSON-RPC 2.0.
        let Some(req_id) = id else {
            continue;
        };

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": {
                        "name": "aisle_studio",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
            "tools/list" => {
                // Older socket servers still work and never advertise page 2.
                const MORE: &str = "aisle-workflow-v1";
                let res = match params.get("cursor") {
                    None | Some(Value::Null) => dispatch(SocketRequestKind::ListTools),
                    Some(Value::String(cursor)) if cursor == MORE => {
                        dispatch(SocketRequestKind::CallTool {
                            tool: "shell.list_tools".into(),
                            arguments: json!({"additional_only":true}),
                            expected_state_rev: None,
                            approval_id: None,
                        })
                    }
                    _ => SocketResponse {
                        ok: false,
                        result: None,
                        state_rev: None,
                        error: Some(AgentError::InvalidArgs("Unknown tools/list cursor".into())),
                    },
                };
                if res.ok {
                    let mut payload = res.result.unwrap_or_else(|| json!({"tools": []}));
                    if payload["tools"]
                        .as_array()
                        .is_some_and(|tools| tools.iter().any(|t| t["name"] == "shell.list_tools"))
                    {
                        payload["nextCursor"] = json!(MORE);
                    }
                    // Rewrite tool names to MCP-compliant `[A-Za-z0-9_-]` wire names (e.g.
                    // `scene.patch` -> `scene_patch`) so Antigravity/Gemini/Claude register all
                    // Studio tools instead of silently filtering dotted names.
                    if let Some(arr) = payload.get_mut("tools").and_then(Value::as_array_mut) {
                        for entry in arr {
                            if let Some(fields) = entry.as_object_mut() {
                                for key in ["target_page", "wire_name", "safety_tier"] {
                                    fields.remove(key);
                                }
                            }
                            if let Some(name) =
                                entry.get("name").and_then(Value::as_str).map(str::to_owned)
                            {
                                let wire = mcp_wire_tool_name(&name);
                                if wire != name {
                                    entry["name"] = Value::String(wire);
                                }
                            }
                        }
                    }
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": payload
                    })
                } else {
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32001,
                            "message": res.error.map_or_else(|| "list_tools failed".into(), |e| e.to_string())
                        }
                    })
                }
            }
            "tools/call" => {
                let tool = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let arguments = params
                    .get("arguments")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let expected_state_rev = arguments
                    .get("expected_state_rev")
                    .and_then(Value::as_u64);
                let approval_id = params
                    .get("_meta")
                    .and_then(|m| m.get("approval_id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let res = dispatch(SocketRequestKind::CallTool {
                    tool,
                    arguments,
                    expected_state_rev,
                    approval_id,
                });
                if res.ok {
                    let mut payload = res.result.unwrap_or_else(|| json!({}));
                    let mut content = Vec::new();
                    let mut images = Vec::new();
                    if let Some(obj) = payload.as_object_mut() {
                        if let Some(Value::Array(arr)) = obj.remove("_mcp_images") {
                            images = arr;
                        }
                    }
                    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into());
                    content.push(json!({ "type": "text", "text": text }));
                    for img in images {
                        if let (Some(data), Some(mime)) = (
                            img.get("data_base64").and_then(Value::as_str),
                            img.get("mime_type").and_then(Value::as_str),
                        ) {
                            if !data.is_empty() {
                                content.push(json!({
                                    "type": "image",
                                    "data": data,
                                    "mimeType": mime,
                                }));
                            }
                        }
                    }
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": content,
                            "isError": false
                        }
                    })
                } else {
                    let msg_text = res
                        .error
                        .map_or_else(|| "tool execution rejected".into(), |e| e.to_string());
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": msg_text }],
                            "isError": true
                        }
                    })
                }
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32601, "message": format!("method not found: {other}") }
            }),
        };
        writeln!(writer, "{response}")?;
        writer.flush()?;
    }
    Ok(())
}

/// Runs the stdio MCP bridge connecting back to the AISLE Studio host socket via environment vars.
/// Used identically by both `aisle-mcp-bridge` and `aisle-studio --mcp-bridge`.
pub fn serve_env_mcp_stdio() -> std::io::Result<()> {
    let stdin = BufReader::new(std::io::stdin());
    let stdout = std::io::stdout();
    #[cfg(unix)]
    {
        let sock = std::env::var(ENV_CONTROL_SOCK).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("missing {ENV_CONTROL_SOCK}"),
            )
        })?;
        let token = std::env::var(ENV_AGENT_CAPABILITY).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("missing {ENV_AGENT_CAPABILITY}"),
            )
        })?;
        let session_id = std::env::var(ENV_SESSION_ID).unwrap_or_else(|_| "default".into());
        let fence_generation = std::env::var(ENV_FENCE_GEN)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1);
        let creds = BridgeCredentials {
            socket_path: PathBuf::from(sock),
            capability_token: token,
            session_id,
            fence_generation,
        };
        serve_mcp_stdio(stdin, stdout.lock(), |kind| match call_host_socket(&creds, kind) {
            Ok(resp) => resp,
            Err(err) => SocketResponse {
                ok: false,
                result: None,
                error: Some(err),
                state_rev: None,
            },
        })
    }
    #[cfg(not(unix))]
    {
        let _ = (stdin, stdout);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "local socket MCP bridge requires Unix domain sockets",
        ))
    }
}

/// Resolves credentials for direct native CLI control (`aisle-studio --ctl ...`) from either
/// explicit environment variables or an owner-only (`0600`) Studio control descriptor JSON file.
pub fn resolve_ctl_credentials(
    metadata_paths: &[PathBuf],
) -> Result<(BridgeCredentials, Option<u32>), String> {
    if let (Ok(sock), Ok(token)) = (
        std::env::var(ENV_CONTROL_SOCK),
        std::env::var(ENV_AGENT_CAPABILITY),
    ) {
        let session_id = std::env::var(ENV_SESSION_ID).unwrap_or_else(|_| "studio-default".into());
        let fence_generation = std::env::var(ENV_FENCE_GEN)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1);
        return Ok((
            BridgeCredentials {
                socket_path: PathBuf::from(sock),
                capability_token: token,
                session_id,
                fence_generation,
            },
            None,
        ));
    }
    for path in metadata_paths {
        let Ok(raw) = std::fs::read_to_string(path) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(sock) = v.get("socket_path").and_then(Value::as_str) else {
            continue;
        };
        let Some(token) = v.get("capability_token").and_then(Value::as_str) else {
            continue;
        };
        if !Path::new(sock).exists() {
            continue;
        }
        let session_id = v
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or("studio-default")
            .to_owned();
        let fence_generation = v
            .get("fence_generation")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let pid = v.get("pid").and_then(Value::as_u64).map(|p| p as u32);
        return Ok((
            BridgeCredentials {
                socket_path: PathBuf::from(sock),
                capability_token: token.to_owned(),
                session_id,
                fence_generation,
            },
            pid,
        ));
    }
    Err("No running AISLE Studio control socket found. Start AISLE Studio first or set AISLE_CONTROL_SOCK + AISLE_AGENT_CAPABILITY.".into())
}

fn infer_state_tool_for_rev(tool: &str) -> Option<&'static str> {
    if tool.starts_with("robot_v2_") {
        return None;
    }
    let prefix = tool
        .split(['.', '_'])
        .next()
        .unwrap_or("");
    match prefix {
        "scene" => Some("scene.get_state"),
        "robot" => Some("robot.get_state"),
        "task" => Some("task.get_state"),
        "run" => Some("run.get_state"),
        "evidence" => Some("evidence.get_state"),
        "survey" => Some("survey.get_state"),
        "shell" => Some("shell.get_workflow_state"),
        _ => None,
    }
}

/// Direct native CLI over AISLE Studio's local `0600` Unix control socket (`aisle-studio --ctl ...`).
/// Supports `help`, `status`, `list [--names] [--all]`, and `call <tool> [json_args | -]`.
pub fn run_native_ctl_cli(args: &[String], metadata_paths: &[PathBuf]) -> Result<i32, String> {
    #[cfg(not(unix))]
    {
        let _ = (args, metadata_paths);
        return Err("Native CLI control requires Unix domain sockets".into());
    }
    #[cfg(unix)]
    {
        let sub = args.first().map(String::as_str).unwrap_or("help");
        if matches!(sub, "help" | "-h" | "--help") {
            println!(
                "AISLE Studio Native Control CLI (--ctl)\n\
                 \n\
                 Usage:\n\
                   aisle-studio --ctl status\n\
                   aisle-studio --ctl list [--names] [--all]\n\
                   aisle-studio --ctl call <tool> [json_args | -]\n\
                 \n\
                 Examples:\n\
                   aisle-studio --ctl status\n\
                   aisle-studio --ctl call scene.get_state\n\
                   aisle-studio --ctl call scene.patch '{{\"ops\":[{{\"op\":\"resize_asset\",\"target\":\"Red Cube 1\",\"dimensions_m\":[0.03,0.03,0.03]}}]}}'\n\
                   aisle-studio --ctl call scene.save_revision '{{\"name\":\"room-table-cube-01\",\"save_as\":false}}'\n\
                   aisle-studio --ctl call run.start_simulation\n\
                   aisle-studio --ctl call shell.stop_all\n\
                 \n\
                 Note: both dotted (`scene.patch`) and underscore (`scene_patch`) tool names are accepted.\n\
                 If `expected_state_rev` is omitted on a mutating call, --ctl fetches the latest revision automatically."
            );
            return Ok(0);
        }

        let (creds, pid) = resolve_ctl_credentials(metadata_paths)?;
        match sub {
            "status" => {
                let resp = call_host_socket(
                    &creds,
                    SocketRequestKind::CallTool {
                        tool: "shell.get_workflow_state".into(),
                        arguments: json!({}),
                        expected_state_rev: None,
                        approval_id: None,
                    },
                )
                .map_err(|e| e.to_string())?;
                let out = json!({
                    "connected": resp.ok,
                    "pid": pid,
                    "socket_path": creds.socket_path.to_string_lossy(),
                    "session_id": creds.session_id,
                    "workflow": resp.result,
                    "error": resp.error,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string())
                );
                Ok(if resp.ok { 0 } else { 1 })
            }
            "list" => {
                let names_only = args.iter().any(|a| a == "--names");
                let query = if args.iter().any(|a| a == "--all") {
                    SocketRequestKind::CallTool {
                        tool: "shell.list_tools".into(),
                        arguments: json!({}),
                        expected_state_rev: None,
                        approval_id: None,
                    }
                } else {
                    SocketRequestKind::ListTools
                };
                let resp = call_host_socket(&creds, query).map_err(|e| e.to_string())?;
                if !resp.ok {
                    eprintln!(
                        "error: {}",
                        resp.error
                            .map_or_else(|| "list_tools failed".into(), |e| e.to_string())
                    );
                    return Ok(1);
                }
                let payload = resp.result.unwrap_or_else(|| json!({"tools": []}));
                if names_only {
                    if let Some(arr) = payload.get("tools").and_then(Value::as_array) {
                        for t in arr {
                            if let Some(name) = t.get("name").and_then(Value::as_str) {
                                println!("{name}");
                            }
                        }
                    }
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload)
                            .unwrap_or_else(|_| payload.to_string())
                    );
                }
                Ok(0)
            }
            "call" => {
                let tool = args
                    .get(1)
                    .map(String::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| "Usage: aisle-studio --ctl call <tool> [json_args | -]".to_owned())?;
                let mut arguments: Value = match args.get(2).map(String::as_str) {
                    None => json!({}),
                    Some("-") => {
                        let mut buf = String::new();
                        std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                            .map_err(|e| format!("read stdin json: {e}"))?;
                        if buf.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(&buf)
                                .map_err(|e| format!("invalid stdin JSON arguments: {e}"))?
                        }
                    }
                    Some(raw) => serde_json::from_str(raw)
                        .map_err(|e| format!("invalid JSON arguments: {e}"))?,
                };
                if !arguments.is_object() {
                    return Err("tool arguments must be a JSON object".into());
                }
                let mut expected_state_rev = arguments
                    .get("expected_state_rev")
                    .and_then(Value::as_u64);
                let approval_id = args
                    .windows(2)
                    .find(|w| w[0] == "--approval-id")
                    .map(|w| w[1].clone());

                // Auto-fetch current state_rev for convenience on mutating calls when omitted.
                if expected_state_rev.is_none()
                    && !tool.ends_with("get_state")
                    && !tool.ends_with("get_workflow_state")
                {
                    if let Some(state_tool) = infer_state_tool_for_rev(tool) {
                        if let Ok(state_resp) = call_host_socket(
                            &creds,
                            SocketRequestKind::CallTool {
                                tool: state_tool.into(),
                                arguments: json!({}),
                                expected_state_rev: None,
                                approval_id: None,
                            },
                        ) {
                            if let Some(rev) = state_resp.state_rev {
                                expected_state_rev = Some(rev);
                                if let Some(obj) = arguments.as_object_mut() {
                                    obj.insert("expected_state_rev".into(), json!(rev));
                                }
                            }
                        }
                    }
                }

                let resp = call_host_socket(
                    &creds,
                    SocketRequestKind::CallTool {
                        tool: tool.to_owned(),
                        arguments,
                        expected_state_rev,
                        approval_id,
                    },
                )
                .map_err(|e| e.to_string())?;
                if resp.ok {
                    let out = json!({
                        "ok": true,
                        "state_rev": resp.state_rev,
                        "result": resp.result,
                    });
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string())
                    );
                    Ok(0)
                } else {
                    let out = json!({
                        "ok": false,
                        "error": resp.error,
                    });
                    eprintln!(
                        "{}",
                        serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string())
                    );
                    Ok(1)
                }
            }
            other => Err(format!(
                "unknown --ctl subcommand `{other}`. Run `aisle-studio --ctl help`."
            )),
        }
    }
}
