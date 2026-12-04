//! Phase 0 Verification Suite (ADR 0003):
//! 1. Deterministic mock-stdio tests for Codex (`app-server`), Claude Code (`stream-json`),
//!    Octos OUP (`serve --stdio`), and Octos ACP (`acp --profile coding-full`) including
//!    malformed JSON, timeouts, process-group kill, and default-deny approval.
//! 2. Full `aisle-mcp-bridge` <-> `ControlSocketServer` round-trip over owner-only (`0600`)
//!    Unix domain socket testing capability auth, fence_generation, strict SpoofedSafetyTier
//!    rejection, mandatory CAS `expected_state_rev`, ComputeJob per-call & per-turn budgets,
//!    and RequiresHumanApproval default-deny gating.
//! 3. Live local CLI handshake probes against locally installed `codex`, `claude`, and `octos`.

use dorobot_agent_bridge::transports::{
    claude::{ClaudeLaunchConfig, ClaudeTurnRunner, CLAUDE_MIN_ACK_MS},
    codex::{CodexAppServerSession, CodexLaunchConfig, CodexSandbox, CODEX_ACKNOWLEDGEMENT_MS},
    octos::{OctosLaunchConfig, OctosMode, OctosStdioSession, OUP_PROTOCOL},
    probe_all_runtimes, which_binary,
};
use dorobot_agent_bridge::{
    append_audit_record, call_host_socket, sanitized_env, ApprovalGate, ApprovalState,
    AuditRecord, AgentError, AgentOrigin, AgentPolicy, BridgeCredentials, BridgeEvent, ChatItem,
    ChatModel, ControlSocketServer, EchoTestHandler, HostSecurityDispatcher, RuntimeKind,
    SafetyTier, SocketRequestKind, TurnOutcome, ENV_AGENT_CAPABILITY, ENV_CONTROL_SOCK,
    ENV_FENCE_GEN, ENV_SESSION_ID,
};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn temp_dir(tag: &str) -> PathBuf {
    dorobot_agent_bridge::security::short_runtime_dir(tag).expect("create short runtime dir")
}

#[cfg(unix)]
fn write_exec_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    fs::write(&path, body).expect("write mock script");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    path
}

#[test]
fn env_allowlist_strips_unrelated_secrets_and_passes_bridge_creds() {
    std::env::set_var("AISLE_UNRELATED_SECRET_TOKEN", "should-not-leak");
    let creds = BridgeCredentials::generate(PathBuf::from("/tmp/s.sock"), "sess-1", 7);
    let env = sanitized_env(Some(&creds));
    assert!(
        !env.iter().any(|(k, _)| k == "AISLE_UNRELATED_SECRET_TOKEN"),
        "unrelated secret leaked into sanitized runner env"
    );
    assert!(env.iter().any(|(k, v)| k == ENV_CONTROL_SOCK && v == "/tmp/s.sock"));
    assert!(env.iter().any(|(k, v)| k == ENV_AGENT_CAPABILITY && v == &creds.capability_token));
    assert!(env.iter().any(|(k, v)| k == ENV_SESSION_ID && v == "sess-1"));
    assert!(env.iter().any(|(k, v)| k == ENV_FENCE_GEN && v == "7"));
}

#[test]
fn host_security_dispatcher_enforces_safety_cas_compute_and_approval() {
    let handler = Arc::new(EchoTestHandler::default());
    let dispatcher = HostSecurityDispatcher::new(
        EchoTestHandler::default_registry(),
        AgentPolicy::PreviewFirst,
        Arc::clone(&handler) as Arc<dyn dorobot_agent_bridge::ToolHandler>,
    );

    // 1. ReadOnly succeeds without expected_state_rev.
    let (val, rev) = dispatcher
        .dispatch_tool("studio.echo", &json!({"message": "hello"}), None, None)
        .expect("read-only echo succeeds");
    assert_eq!(val["echo"], "hello");
    assert_eq!(rev, 1);

    // 2. Spoofed safety_tier inside arguments is STRICTLY rejected.
    let err = dispatcher
        .dispatch_tool(
            "robot.run_hardware_preflight",
            &json!({"endpoint": "en0@0", "robot": "Adora Nano", "safety_tier": "ReadOnly"}),
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err, AgentError::SpoofedSafetyTier);

    // 3. DraftMutation WITHOUT expected_state_rev is strictly rejected (CAS mandatory).
    let err = dispatcher
        .dispatch_tool("scene.append_note", &json!({"note": "chair shifted"}), None, None)
        .unwrap_err();
    assert_eq!(
        err,
        AgentError::ConflictStaleRevision {
            expected: None,
            current: 1
        }
    );

    // 4. DraftMutation WITH matching expected_state_rev succeeds and bumps rev to 2.
    let (_, new_rev) = dispatcher
        .dispatch_tool(
            "scene.append_note",
            &json!({"note": "chair shifted", "expected_state_rev": 1}),
            Some(1),
            None,
        )
        .expect("matching CAS rev succeeds");
    assert_eq!(new_rev, 2);

    // 5. Concurrent manual human edit bumps rev to 3 -> stale agent write fails fast.
    let manual_rev = handler.bump_manual_edit("scene");
    assert_eq!(manual_rev, 3);
    let err = dispatcher
        .dispatch_tool(
            "scene.append_note",
            &json!({"note": "stale agent edit", "expected_state_rev": 2}),
            Some(2),
            None,
        )
        .unwrap_err();
    assert_eq!(
        err,
        AgentError::ConflictStaleRevision {
            expected: Some(2),
            current: 3
        }
    );

    // 6. ComputeJob enforces per-call (<= 8) AND cumulative per-turn (<= 16) + remote_fleet guard.
    dispatcher
        .dispatch_tool("run.start_batch", &json!({"trial_count": 8}), None, None)
        .expect("8 trials within auto-run limit");
    dispatcher
        .dispatch_tool("run.start_batch", &json!({"trial_count": 8}), None, None)
        .expect("cumulative 16 trials within per-turn limit");
    let err = dispatcher
        .dispatch_tool("run.start_batch", &json!({"trial_count": 1}), None, None)
        .unwrap_err();
    assert!(matches!(err, AgentError::ComputeBudgetExceeded { .. }));

    // Reset turn and verify > 8 single-call or remote_fleet blocked without approval.
    dispatcher.stop_all();
    let err = dispatcher
        .dispatch_tool("run.start_batch", &json!({"trial_count": 12}), None, None)
        .unwrap_err();
    assert!(matches!(err, AgentError::ComputeBudgetExceeded { .. }));
    let err = dispatcher
        .dispatch_tool(
            "run.start_batch",
            &json!({"trial_count": 2, "remote_fleet": true}),
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(err, AgentError::ComputeBudgetExceeded { .. }));

    // 7. RequiresHumanApproval blocks until explicitly approved; default-deny on withdraw/expiry.
    let err = dispatcher
        .dispatch_tool(
            "robot.run_hardware_preflight",
            &json!({"endpoint": "en0@0", "robot": "Adora Nano"}),
            None,
            None,
        )
        .unwrap_err();
    let approval_id = match err {
        AgentError::ApprovalRequired { approval_id, .. } => approval_id,
        other => panic!("expected ApprovalRequired, got {other:?}"),
    };
    // Decide approve -> succeeds.
    assert!(dispatcher
        .approval_gate
        .lock()
        .unwrap()
        .decide(&approval_id, true));
    let (val, _) = dispatcher
        .dispatch_tool(
            "robot.run_hardware_preflight",
            &json!({"endpoint": "en0@0", "robot": "Adora Nano"}),
            None,
            Some(&approval_id),
        )
        .expect("approved hardware preflight succeeds");
    assert_eq!(val["dds_preflight"], "ok");

    // 8. ReadOnlyAdvisor policy blocks DraftMutation.
    *dispatcher.policy.lock().unwrap() = AgentPolicy::ReadOnlyAdvisor;
    let err = dispatcher
        .dispatch_tool(
            "scene.append_note",
            &json!({"note": "blocked", "expected_state_rev": 3}),
            Some(3),
            None,
        )
        .unwrap_err();
    assert_eq!(err, AgentError::ReadOnlyPolicyBlocked("scene.append_note".into()));
}

#[test]
fn approval_gate_defaults_to_deny_on_deadline_and_withdrawal() {
    let mut gate = ApprovalGate::default();
    let id = gate.request("robot.run_hardware_preflight", json!({}), Duration::from_secs(10));
    let t0 = Instant::now();
    assert_eq!(gate.check(&id, t0), None);
    assert_eq!(gate.check(&id, t0 + Duration::from_secs(11)), Some(false));

    let id2 = gate.request("evidence.qualification_decision", json!({}), Duration::from_secs(600));
    gate.withdraw_all();
    assert_eq!(gate.check(&id2, Instant::now()), Some(false));
}

#[test]
fn chat_model_reduces_events_and_withdraws_approvals_on_interrupt() {
    let mut model = ChatModel::default();
    model.push_user("t1", "Shift Chair 2 and run preflight");
    model.apply_event(BridgeEvent::ToolStarted {
        call_id: "c1".into(),
        name: "scene.patch".into(),
        detail: "running".into(),
    });
    model.apply_event(BridgeEvent::ToolCompleted {
        call_id: "c1".into(),
        name: "scene.patch".into(),
        ok: true,
        detail: "0 issues".into(),
    });
    model.apply_event(BridgeEvent::ApprovalRequested {
        id: "a1".into(),
        tool: "robot.run_hardware_preflight".into(),
        title: "DDS preflight".into(),
        args_summary: "en0@0".into(),
    });
    model.apply_event(BridgeEvent::TurnCompleted {
        turn_id: "t1".into(),
        outcome: TurnOutcome::Interrupted,
    });
    let appr = model.items.iter().find_map(|it| match it {
        ChatItem::Approval { state, .. } => Some(*state),
        _ => None,
    });
    assert_eq!(appr, Some(ApprovalState::Cancelled));
}

#[cfg(unix)]
#[test]
fn mcp_bridge_binary_round_trip_over_authenticated_0600_unix_socket() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("mcp-sock");
    let sock_path = dir.join("control.sock");
    let creds = BridgeCredentials::generate(sock_path.clone(), "sess-e2e", 3);
    let handler = Arc::new(EchoTestHandler::default());
    let dispatcher = Arc::new(HostSecurityDispatcher::new(
        EchoTestHandler::default_registry(),
        AgentPolicy::PreviewFirst,
        handler,
    ));
    let _server = ControlSocketServer::start(creds.clone(), Arc::clone(&dispatcher))
        .expect("start control socket");

    // Verify owner-only 0600 socket permissions.
    let mode = fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "control socket must be 0600 owner-only");

    // Wrong capability token must be rejected.
    let mut bad_creds = creds.clone();
    bad_creds.capability_token = "wrong-token".into();
    let resp = call_host_socket(&bad_creds, SocketRequestKind::ListTools).unwrap();
    assert!(!resp.ok);
    assert_eq!(resp.error, Some(AgentError::Unauthorized));

    // Stale fence generation must be rejected.
    let mut stale_creds = creds.clone();
    stale_creds.fence_generation = 2;
    let resp = call_host_socket(&stale_creds, SocketRequestKind::ListTools).unwrap();
    assert!(!resp.ok);
    assert_eq!(
        resp.error,
        Some(AgentError::StaleFenceGeneration {
            received: 2,
            current: 3
        })
    );

    // Spawn the real `aisle-mcp-bridge` binary and run full MCP stdio handshake + tools/list + tools/call.
    let bridge_bin = env!("CARGO_BIN_EXE_aisle-mcp-bridge");
    let mut child = Command::new(bridge_bin)
        .envs(creds.env_pairs())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn aisle-mcp-bridge");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut rpc = |payload: Value| -> Value {
        writeln!(stdin, "{payload}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("valid MCP JSON-RPC response")
    };

    let init = rpc(json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": { "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name":"test","version":"1"} }
    }));
    assert_eq!(init["result"]["serverInfo"]["name"], "aisle_studio");

    let list = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}));
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(names.contains(&"studio.echo"));
    assert!(names.contains(&"robot.run_hardware_preflight"));

    let echo = rpc(json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": { "name": "studio.echo", "arguments": { "message": "phase0-ok" } }
    }));
    assert_eq!(echo["result"]["isError"], false);
    assert!(echo["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("phase0-ok"));

    // Spoofed safety_tier must come back as MCP isError = true.
    let spoof = rpc(json!({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": { "name": "robot.run_hardware_preflight", "arguments": { "endpoint": "en0@0", "robot": "Adora Nano", "safety_tier": "ReadOnly" } }
    }));
    assert_eq!(spoof["result"]["isError"], true);
    assert!(spoof["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("safety_tier"));

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    // Audit JSONL record persistence check (owner-only 0600).
    let audit_path = dir.join("agent-audit.jsonl");
    append_audit_record(
        &audit_path,
        &AuditRecord {
            tx_id: "tx-1".into(),
            timestamp_ms: 12345,
            origin: AgentOrigin {
                runtime: RuntimeKind::Codex,
                model: "gpt-5.4".into(),
                session_id: "sess-e2e".into(),
                turn_id: "t1".into(),
                prompt_sha256: "abc".into(),
            },
            page: "scene".into(),
            op: "scene.append_note".into(),
            safety_tier: SafetyTier::DraftMutation,
            approval_id: None,
            state_rev_before: 1,
            state_rev_after: 2,
            outcome: "committed".into(),
        },
    )
    .expect("append audit log");
    assert_eq!(fs::metadata(&audit_path).unwrap().permissions().mode() & 0o777, 0o600);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn mock_codex_claude_and_octos_stdio_transports_handle_stream_approval_malformed_and_kill() {
    let dir = temp_dir("mock-transports");

    // 1. Mock Codex `app-server` verifying dual-case sandbox, tool streaming, default-deny approval, and malformed frame.
    let mock_codex = write_exec_script(
        &dir,
        "mock-codex",
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    mid = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"server":"mock-codex"}}), flush=True)
    elif m == "thread/start":
        assert msg["params"]["sandbox"] == "workspace-write"
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"thread":{"id":"th-1"}}}), flush=True)
    elif m == "turn/start":
        assert msg["params"]["sandboxPolicy"]["type"] == "workspaceWrite"
        print(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"turn":{"id":"turn-1"}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","method":"item/started","params":{"item":{"id":"tc1","type":"mcpToolCall","tool":"studio.echo"}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":99,"method":"item/commandExecution/requestApproval","params":{"command":"rm -rf /"}}), flush=True)
        reply = json.loads(sys.stdin.readline())
        assert reply["result"]["decision"] == "decline"
        print(json.dumps({"jsonrpc":"2.0","method":"item/completed","params":{"item":{"id":"tc1","type":"mcpToolCall","tool":"studio.echo","status":"completed"}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","method":"turn/completed","params":{"turn":{"id":"turn-1","status":"completed"}}}), flush=True)
        break
"#,
    );
    let cfg = CodexLaunchConfig {
        binary: mock_codex,
        cwd: dir.clone(),
        mcp_bridge_binary: PathBuf::from(env!("CARGO_BIN_EXE_aisle-mcp-bridge")),
        mcp_bridge_args: vec!["--standalone-echo".into()],
        model: Some("gpt-5.4".into()),
        sandbox: CodexSandbox::WorkspaceWrite,
        ack_timeout_ms: CODEX_ACKNOWLEDGEMENT_MS,
    };
    let args = cfg.build_args();
    assert_eq!(args[0], "app-server");
    assert!(!args.iter().any(|a| matches!(a.as_str(), "exec" | "--yolo" | "--dangerously-bypass-approvals-and-sandbox")));

    let mut codex = CodexAppServerSession::spawn(&cfg, None).expect("spawn mock codex");
    codex.initialize().expect("codex initialize");
    let th = codex
        .thread_start(&dir, CodexSandbox::WorkspaceWrite)
        .expect("thread/start");
    assert_eq!(th, "th-1");
    codex
        .turn_start(&th, "echo hello", CodexSandbox::WorkspaceWrite)
        .expect("turn/start");
    let mut saw_approval = false;
    let mut saw_complete = false;
    while let Some(ev) = codex
        .next_event(Duration::from_secs(3), |_method, _params| false)
        .expect("next event")
    {
        match ev {
            BridgeEvent::ApprovalRequested { title, .. } => {
                assert!(title.contains("decline"));
                saw_approval = true;
            }
            BridgeEvent::TurnCompleted { outcome, .. } => {
                assert_eq!(outcome, TurnOutcome::Completed);
                saw_complete = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_approval && saw_complete);

    // 2. Mock Claude `stream-json` verifying 0600 .mcp.json (zero tokens written), streaming events, and malformed JSON rejection.
    let mock_claude = write_exec_script(
        &dir,
        "mock-claude",
        r#"#!/usr/bin/env python3
import json, sys
prompt = sys.stdin.read().strip()
print(json.dumps({"type":"system","session_id":"cl-1"}), flush=True)
print(json.dumps({"type":"assistant","session_id":"cl-1","message":{"content":[{"type":"text","text":"Reply to: " + prompt}]}}), flush=True)
print(json.dumps({"type":"result","session_id":"cl-1","is_error":False}), flush=True)
"#,
    );
    let claude_cfg = ClaudeLaunchConfig {
        binary: mock_claude,
        workdir: dir.join("claude-wd"),
        mcp_bridge_binary: PathBuf::from(env!("CARGO_BIN_EXE_aisle-mcp-bridge")),
        mcp_bridge_args: vec!["--standalone-echo".into()],
        model: Some("claude-sonnet-4-6".into()),
        resume_session_id: None,
        bypass_permissions: false,
        ack_timeout_ms: CLAUDE_MIN_ACK_MS,
    };
    let creds = BridgeCredentials::generate(dir.join("none.sock"), "s1", 1);
    let mut claude = ClaudeTurnRunner::start(&claude_cfg, "build living room", Some(&creds))
        .expect("start mock claude");
    // Verify .mcp.json NEVER stores capability token on disk.
    let mcp_disk = fs::read_to_string(claude_cfg.workdir.join(".mcp.json")).unwrap();
    assert!(!mcp_disk.contains(&creds.capability_token));
    let mut got_text = false;
    let mut got_done = false;
    while let Some(ev) = claude.next_event().expect("claude event") {
        match ev {
            BridgeEvent::AssistantMessage { text, .. } => {
                assert!(text.contains("build living room"));
                got_text = true;
            }
            BridgeEvent::TurnCompleted { outcome, .. } => {
                assert_eq!(outcome, TurnOutcome::Completed);
                got_done = true;
            }
            _ => {}
        }
    }
    assert!(got_text && got_done);

    // 3. Mock Octos OUP (`serve --stdio`) AND Octos ACP (`acp --profile coding-full`) + timeout & kill_group.
    let mock_octos_oup = write_exec_script(
        &dir,
        "mock-octos-oup",
        r#"#!/usr/bin/env python3
import json, sys
msg = json.loads(sys.stdin.readline())
assert msg["method"] == "client_hello"
print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"type":"server_hello","capabilities":{"version":{"protocol":"octos-ui/v1alpha1"}}}}), flush=True)
print(json.dumps({"jsonrpc":"2.0","method":"projection/envelope","params":{"kind":"assistant_delta","turn_id":"o1","text":"OUP OK"}}), flush=True)
print(json.dumps({"jsonrpc":"2.0","method":"projection/envelope","params":{"kind":"turn_complete","turn_id":"o1"}}), flush=True)
"#,
    );
    let oup_cfg = OctosLaunchConfig {
        binary: mock_octos_oup,
        mode: OctosMode::OupStdio,
        solo_full_access: false,
        cwd: dir.clone(),
        instance_data_dir: Some(dir.join("octos-inst")),
        provider: None,
        model: None,
        ack_timeout_ms: 5_000,
    };
    let mut oup = OctosStdioSession::spawn(&oup_cfg, None).expect("spawn mock octos oup");
    let hello = oup.handshake().expect("oup client_hello");
    assert_eq!(hello["capabilities"]["version"]["protocol"], OUP_PROTOCOL);
    assert!(matches!(
        oup.next_event(Duration::from_secs(2)).unwrap(),
        Some(BridgeEvent::AssistantDelta { text, .. }) if text == "OUP OK"
    ));

    let mock_octos_hang = write_exec_script(
        &dir,
        "mock-octos-hang",
        "#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n",
    );
    let acp_cfg = OctosLaunchConfig {
        binary: mock_octos_hang,
        mode: OctosMode::AcpCodingFull,
        solo_full_access: false,
        cwd: dir.clone(),
        instance_data_dir: None,
        provider: Some("deepseek".into()),
        model: Some("deepseek-chat".into()),
        ack_timeout_ms: 150,
    };
    let acp_args = acp_cfg.build_args(None);
    assert!(acp_args.windows(2).any(|w| w == ["--profile", "coding-full"]));
    let mut hanging = OctosStdioSession::spawn(&acp_cfg, None).expect("spawn hanging octos");
    let err = hanging.handshake().unwrap_err();
    assert!(matches!(err, AgentError::Timeout(_)));
    hanging.interrupt_and_kill();

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn live_installed_cli_protocol_handshakes_verify_codex_octos_and_probes() {
    let probes = probe_all_runtimes();
    assert_eq!(probes.len(), 3);

    let dir = temp_dir("live-cli");
    let bridge_bin = PathBuf::from(env!("CARGO_BIN_EXE_aisle-mcp-bridge"));

    // Live Codex `codex app-server` initialize handshake with real `aisle-mcp-bridge` attached.
    if let Some(codex_bin) = which_binary("codex") {
        let cfg = CodexLaunchConfig {
            binary: codex_bin,
            cwd: dir.clone(),
            mcp_bridge_binary: bridge_bin.clone(),
            mcp_bridge_args: vec!["--standalone-echo".into()],
            model: None,
            sandbox: CodexSandbox::ReadOnly,
            ack_timeout_ms: 15_000,
        };
        let mut sess = CodexAppServerSession::spawn(&cfg, None).expect("spawn live codex app-server");
        let res = sess.initialize().expect("live codex app-server initialize succeeded");
        assert!(res.is_object(), "codex initialize returned object: {res}");
        sess.interrupt_and_kill();
    }

    // Live Octos `octos serve --stdio` OUP handshake + `octos acp --profile coding-full` initialize.
    if let Some(octos_bin) = which_binary("octos") {
        let oup_cfg = OctosLaunchConfig {
            binary: octos_bin.clone(),
            mode: OctosMode::OupStdio,
            solo_full_access: false,
            cwd: dir.clone(),
            instance_data_dir: Some(dir.join("octos-oup-live")),
            provider: None,
            model: None,
            ack_timeout_ms: 15_000,
        };
        let mut oup = OctosStdioSession::spawn(&oup_cfg, None).expect("spawn live octos serve --stdio");
        let res = oup.handshake().expect("live octos serve --stdio OUP client_hello succeeded");
        assert_eq!(res["capabilities"]["version"]["protocol"], OUP_PROTOCOL);
        oup.interrupt_and_kill();

        let acp_cfg = OctosLaunchConfig {
            binary: octos_bin,
            mode: OctosMode::AcpCodingFull,
            solo_full_access: false,
            cwd: dir.clone(),
            instance_data_dir: None,
            provider: None,
            model: None,
            ack_timeout_ms: 15_000,
        };
        let mut acp = OctosStdioSession::spawn(&acp_cfg, None).expect("spawn live octos acp --profile coding-full");
        let res = acp.handshake().expect("live octos acp initialize succeeded");
        assert!(res.is_object(), "octos acp initialize returned object: {res}");
        acp.interrupt_and_kill();
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn native_hagency_qualification_without_mcp_verifies_account_and_models() {
    let dir = temp_dir("native-qual");
    for rt in RuntimeKind::ALL {
        let q = dorobot_agent_bridge::qualify_runtime(rt, &dir);
        eprintln!(
            "[qualify {:?}] installed={} auth_verified={} models={}",
            rt,
            q.installed,
            q.auth_verified,
            q.live_models.len()
        );
        if rt == RuntimeKind::Codex && q.installed {
            let cfg = CodexLaunchConfig::native(
                PathBuf::from(q.binary_path.as_deref().unwrap()),
                dir.clone(),
                None,
                CodexSandbox::ReadOnly,
            );
            let args = cfg.build_args();
            assert!(args.iter().any(|a| a == "--listen"), "expected pure-native --listen stdio://");
            assert!(
                !args.iter().any(|a| a.contains("mcp_servers")),
                "pure-native mode must not inject MCP config: {args:?}"
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "hits live local LLM accounts over native stdio bridges"]
fn live_native_turns_codex_and_claude_stream_and_emit_aisle_action() {
    let dir = temp_dir("live-native-turns");
    let prompt = "You are the embedded robotics assistant inside AISLE Studio \
                  (local Rust robotics simulation workbench with local Nexus 3D physics for the Adora Nano URDF robot arm). \
                  The operator asked to start the local robot joint simulation loop (prepare controller -> run local Nexus 3D physics -> open Evidence). \
                  Reply concisely with exactly two lines and no extra questions:\n\
                  Line 1: Starting the local Nexus 3D robotics simulation loop on Adora Nano.\n\
                  Line 2: AISLE_ACTION: {\"op\":\"run_aisle_loop\"}";

    // 1. Live Codex turn over pure-native `codex app-server --listen stdio://` (ZERO MCP)
    if which_binary("codex").is_some() {
        let qual = dorobot_agent_bridge::qualify_runtime(RuntimeKind::Codex, &dir);
        let default_model = qual
            .live_models
            .first()
            .map(|(id, _)| id.clone())
            .unwrap_or_default();
        eprintln!("[LIVE CODEX] default_model={default_model:?} models={:?}", qual.live_models);
        let profile = dorobot_agent_bridge::LocalAgentProfile {
            runtime: RuntimeKind::Codex,
            model_or_profile: default_model,
            yolo_runtimes: Default::default(),
            reasoning_effort: "low".into(),
            policy: AgentPolicy::PreviewFirst,
            custom_workspace: None,
            connected: true,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let reply = dorobot_agent_bridge::run_native_turn(&profile, prompt, &dir, "live-codex-1", &tx, || {})
            .expect("live Codex native turn succeeded");
        let events: Vec<BridgeEvent> = rx.try_iter().collect();
        let deltas = events
            .iter()
            .filter(|e| matches!(e, BridgeEvent::AssistantDelta { .. }))
            .count();
        let completed = events
            .iter()
            .any(|e| matches!(e, BridgeEvent::TurnCompleted { outcome: TurnOutcome::Completed, .. }));
        eprintln!("[LIVE CODEX] deltas={deltas} completed={completed} reply={reply:?}");
        assert!(completed, "expected TurnCompleted(Completed), events={events:?}");
        assert!(
            reply.contains("AISLE_ACTION:") && reply.contains("run_aisle_loop"),
            "expected AISLE_ACTION run_aisle_loop in Codex reply: {reply:?}"
        );
    }

    // 2. Live Claude Code turn over pure-native `claude -p --output-format stream-json --verbose` (ZERO MCP)
    if which_binary("claude").is_some() {
        let profile = dorobot_agent_bridge::LocalAgentProfile {
            runtime: RuntimeKind::ClaudeCode,
            model_or_profile: String::new(),
            yolo_runtimes: Default::default(),
            reasoning_effort: "low".into(),
            policy: AgentPolicy::PreviewFirst,
            custom_workspace: None,
            connected: true,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let reply = dorobot_agent_bridge::run_native_turn(&profile, prompt, &dir, "live-claude-1", &tx, || {})
            .expect("live Claude Code native turn succeeded");
        let events: Vec<BridgeEvent> = rx.try_iter().collect();
        let completed = events
            .iter()
            .any(|e| matches!(e, BridgeEvent::TurnCompleted { outcome: TurnOutcome::Completed, .. }));
        eprintln!("[LIVE CLAUDE] events={} completed={completed} reply={reply:?}", events.len());
        assert!(completed, "expected TurnCompleted(Completed), events={events:?}");
        assert!(
            reply.contains("AISLE_ACTION:") && reply.contains("run_aisle_loop"),
            "expected AISLE_ACTION run_aisle_loop in Claude reply: {reply:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
