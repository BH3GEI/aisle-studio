//! ADR 0003 Phase 2 & Phase 3 Verification Suite:
//! - Complete ADR 0003 D4.3 tool catalog registration across all 7 lifted stores
//! - Closed-loop Scene build (`get_state` -> `create_asset` -> `patch` w/ deliberate collision ->
//!   `validate` -> self-correct -> `render_view` PNG -> `set_robot_start` -> `save_revision` -> `undo`/`redo`)
//! - Staged preview (`PreviewOnly` apply & discard) + Optimistic CAS (`ConflictStaleRevision`)
//! - Cross-page orchestration (`task.bind_scene` -> `task.prepare_controller` -> `run.configure_experiment`
//!   -> `run.start_batch` -> `evidence.inspect_trial` -> `seek_replay` -> `propose_variant` -> `run_variant`
//!   -> `compare_trials`)
//! - Security boundaries (`SpoofedSafetyTier`, `ComputeBudgetExceeded`, `RequiresHumanApproval` on
//!   `robot.run_hardware_preflight` & `evidence.qualification_decision`, `shell.stop_all`, `agent-audit.jsonl`,
//!   owner-only session transcript persistence, and live `0600` Unix socket round-trip).

use dorobot_agent_bridge::{
    AgentError, AgentPolicy, BridgeCredentials, ChatModel, RuntimeKind, SocketRequestKind,
};
#[cfg(unix)]
use dorobot_agent_bridge::{call_host_socket, ControlSocketServer};
use dorobot_studio_core::studio_state::{AgentSessionRecord, StudioControlBus, TrialRecord};
use dorobot_studio_core::survey::scene::Revision;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn phase2_closed_loop_scene_build_self_correction_render_undo_and_cas() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let wake_count = Arc::new(AtomicUsize::new(0));
    let wake_clone = Arc::clone(&wake_count);
    bus.set_ui_wake(Arc::new(move || {
        wake_clone.fetch_add(1, Ordering::Relaxed);
    }));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::AutoApplyWithUndo);

    // Verify full catalog is dispatchable (> 75 registered across all stores) while LLM-facing
    // `tools/list` stays compact & unbloated (<= 50 composable primary tools).
    assert!(
        dispatcher.registry_len() >= 75,
        "expected full ADR 0003 dispatchable catalog (>= 75), found {}",
        dispatcher.registry_len()
    );
    let list = dispatcher.list_tools_json();
    let tools = list["tools"].as_array().expect("tools array");
    assert!(
        (25..=50).contains(&tools.len()),
        "expected consolidated LLM-facing MCP tool surface (25..=50), found {}",
        tools.len()
    );

    // 1. Start from empty Untitled room.
    let (state, mut rev) = dispatcher
        .dispatch_tool("scene.get_state", &json!({}), None, None)
        .expect("scene.get_state");
    assert_eq!(state["instance_count"], 0);
    assert_eq!(state["catalog"].as_array().unwrap().len(), 0);

    // 2. Create Coffee table (four_leg_table w/ tabletop), Chair, and Red cube (movable + graspable).
    let (table_res, r2) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Coffee table",
                "shape": "four_leg_table",
                "dimensions_m": [1.0, 0.6, 0.45],
                "appearance": "wood",
                "surface_name": "tabletop",
                "physics": { "movable": false, "friction": 0.65 },
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("create Coffee table");
    rev = r2;
    assert_eq!(table_res["asset"]["surfaces"][0], "tabletop");

    let (_, r3) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Chair",
                "shape": "box",
                "dimensions_m": [0.5, 0.5, 0.8],
                "appearance": "gray",
                "physics": { "movable": false, "friction": 0.6 },
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("create Chair");
    rev = r3;

    let (_, r4) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Red cube",
                "shape": "box",
                "dimensions_m": [0.06, 0.06, 0.06],
                "appearance": "red",
                "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("create Red cube");
    rev = r4;

    // 3. Place Coffee table + overlapping Chair 1 + Red cube within reach -> validate catches collision!
    let (patch1, r5) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "instruction": "Build initial living room layout",
                "ops": [
                    { "op": "add", "asset": "Coffee table", "name": "Coffee table", "position_m": [0.75, 0.0, 0.0], "yaw_deg": 0.0 },
                    { "op": "add", "asset": "Chair", "name": "Chair 1", "position_m": [0.95, 0.15, 0.0], "yaw_deg": 0.0 },
                    { "op": "add", "asset": "Red cube", "name": "Red cube", "position_m": [0.45, -0.25, 0.0], "yaw_deg": 0.0 }
                ],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("scene.patch initial");
    rev = r5;
    assert!(
        patch1["issue_count"].as_u64().unwrap() >= 1,
        "expected deliberate Chair 1 / Coffee table collision to be detected: {patch1}"
    );

    let (val_bad, _) = dispatcher
        .dispatch_tool("scene.validate", &json!({}), None, None)
        .expect("scene.validate");
    assert_eq!(val_bad["valid"], false);

    // 4. Self-correct Chair 1 position clear of Coffee table -> 0 validation issues!
    let (patch2, r6) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "instruction": "Move Chair 1 clear of coffee table",
                "ops": [
                    { "op": "translate", "target": "Chair 1", "delta_m": [0.85, 0.55, 0.0] }
                ],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("scene.patch self-correct");
    rev = r6;
    assert_eq!(
        patch2["issue_count"], 0,
        "expected 0 collision issues after self-correction: {patch2}"
    );

    // 5. Render top-down viewport PNG for multimodal inspection.
    let (render_res, _) = dispatcher
        .dispatch_tool(
            "scene.render_view",
            &json!({ "view": "top", "overlays": ["axes", "colliders"] }),
            None,
            None,
        )
        .expect("scene.render_view");
    let png_path = render_res["path"].as_str().expect("png path");
    let png_bytes = fs::read(png_path).expect("read rendered png");
    assert!(png_bytes.len() > 100 && png_bytes.starts_with(b"\x89PNG"));

    // 6. Set robot start pose, toggle viewport overlays, and save immutable Scene revision 1.
    let (_, r7) = dispatcher
        .dispatch_tool(
            "scene.set_robot_start",
            &json!({ "x_m": -0.2, "y_m": 0.0, "yaw_deg": 0.0, "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .expect("set_robot_start");
    rev = r7;
    let (_, r8) = dispatcher
        .dispatch_tool(
            "scene.set_viewport_overlays",
            &json!({ "axes": true, "colliders": true, "camera_fov": true, "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .expect("set_viewport_overlays");
    rev = r8;
    let (saved, r9) = dispatcher
        .dispatch_tool(
            "scene.save_revision",
            &json!({ "name": "Living room", "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .expect("save_revision");
    rev = r9;
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["instance_count"], 3);
    assert_eq!(saved["issue_count"], 0);

    // 7. PreviewOnly staged tx -> discard, then re-stage & commit.
    let (staged, r_still) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "apply_mode": "preview",
                "ops": [{ "op": "rename", "target": "Chair 1", "name": "Lounge chair" }],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("staged preview");
    assert_eq!(staged["status"], "preview_staged");
    assert!(r_still > rev);
    rev = r_still;
    let tx_id = staged["tx_id"].as_str().unwrap().to_owned();
    let (applied, r10) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({ "tx_id": tx_id, "commit": true, "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .expect("resolve_preview commit");
    rev = r10;
    assert_eq!(applied["status"], "applied");

    // 8. Undo restores previous name cleanly.
    let (_, r11) = dispatcher
        .dispatch_tool(
            "scene.undo",
            &json!({ "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .expect("scene.undo");
    rev = r11;
    let (after_undo, _) = dispatcher
        .dispatch_tool("scene.get_state", &json!({}), None, None)
        .expect("get_state after undo");
    assert!(
        after_undo["instances"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["name"] == "Chair 1"),
        "expected Undo to restore Chair 1"
    );

    // 9. Optimistic CAS: concurrent manual UI edit bumps state_rev -> stale agent edit rejected!
    let ui_export = bus.scene.lock().unwrap().export_for_ui();
    let mut manual_scene = ui_export.scene.clone();
    manual_scene.name = "Manually renamed".into();
    let new_rev = bus
        .scene
        .lock()
        .unwrap()
        .sync_from_ui(
            Some(rev),
            manual_scene,
            ui_export.pinned,
            ui_export.catalog,
            ui_export.selected_id,
        )
        .expect("matching base rev syncs manual edit");
    assert_eq!(new_rev, rev + 1);
    let stale_err = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [{ "op": "translate", "target": "Chair 1", "delta_m": [0.1, 0.0, 0.0] }],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .unwrap_err();
    assert_eq!(
        stale_err,
        AgentError::ConflictStaleRevision {
            expected: Some(rev),
            current: new_rev,
        }
    );
    assert!(wake_count.load(Ordering::Relaxed) > 0, "SignalToUI wake hook must fire on mutations");
}

#[test]
fn phase3_cross_page_orchestration_security_audit_and_unix_socket() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::AutoApplyWithUndo);

    // Build & save a valid Scene rev 1 (Red cube + Coffee table with tabletop).
    let mut srev = dispatcher.handler.current_state_rev("scene");
    (_, srev) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Coffee table",
                "shape": "four_leg_table",
                "dimensions_m": [0.9, 0.55, 0.45],
                "appearance": "wood",
                "surface_name": "tabletop",
                "physics": { "movable": false },
                "expected_state_rev": srev,
            }),
            Some(srev),
            None,
        )
        .unwrap();
    (_, srev) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Red cube",
                "shape": "box",
                "dimensions_m": [0.06, 0.06, 0.06],
                "appearance": "red",
                "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                "expected_state_rev": srev,
            }),
            Some(srev),
            None,
        )
        .unwrap();
    let (placed, r3) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [
                    { "op": "add", "asset": "Coffee table", "name": "Coffee table", "position_m": [0.85, 0.0, 0.0] },
                    { "op": "add", "asset": "Red cube", "name": "Red cube", "position_m": [0.35, -0.35, 0.0] }
                ],
                "expected_state_rev": srev,
            }),
            Some(srev),
            None,
        )
        .unwrap();
    srev = r3;
    let table_id = placed["created_ids"][0].as_str().unwrap().to_owned();
    let cube_id = placed["created_ids"][1].as_str().unwrap().to_owned();
    let (saved_scene, _) = dispatcher
        .dispatch_tool(
            "scene.save_revision",
            &json!({ "name": "Task room", "expected_state_rev": srev }),
            Some(srev),
            None,
        )
        .unwrap();
    let scene_id = saved_scene["scene_id"].as_str().unwrap().to_owned();

    // 1. Robot joint clamping to URDF limits.
    let rrev = dispatcher.handler.current_state_rev("robot");
    let (fk_res, _) = dispatcher
        .dispatch_tool(
            "robot.set_joint_positions",
            &json!({
                "joint_rad_map": { "left_j2_pitch": 99.0 },
                "expected_state_rev": rrev,
            }),
            Some(rrev),
            None,
        )
        .expect("clamped FK joint set");
    assert_eq!(fk_res["joints"]["left_j2_pitch"]["clamped"], true);
    assert!(
        (fk_res["joints"]["left_j2_pitch"]["applied_rad"]
            .as_f64()
            .unwrap()
            - 2.61799387799)
            .abs()
            < 1e-6
    );

    // 2. Task bind_scene -> prepare_controller -> Run configure_experiment -> start_batch (2 seeds).
    let (task_state, trev) = dispatcher
        .dispatch_tool("task.get_state", &json!({}), None, None)
        .unwrap();
    assert_eq!(task_state["valid_pickups"].as_array().unwrap().len(), 1);
    assert_eq!(task_state["valid_surfaces"].as_array().unwrap().len(), 1);

    let (bound, _trev2) = dispatcher
        .dispatch_tool(
            "task.bind_scene",
            &json!({
                "scene_ref": { "id": scene_id, "revision": 1 },
                "instruction": "Pick up the red cube and place it on the coffee table.",
                "goal": {
                    "pickup": cube_id,
                    "placement": { "instance": table_id, "surface": "tabletop" }
                },
                "expected_state_rev": trev,
            }),
            Some(trev),
            None,
        )
        .expect("task.bind_scene");
    assert!(bound["bound_task_sha"].as_str().unwrap().len() == 64);

    dispatcher
        .dispatch_tool(
            "task.prepare_controller",
            &json!({
                "instruction": "Pick up the red cube and place it on the coffee table.",
                "provider": "reference",
                "onboard_rgb": true
            }),
            None,
            None,
        )
        .expect("task.prepare_controller");

    let run_rev = dispatcher.handler.current_state_rev("run");
    dispatcher
        .dispatch_tool(
            "run.configure_experiment",
            &json!({
                "config_patch": { "name": "Table reach sweep", "repeats": 2, "seeds": [101, 102] },
                "expected_state_rev": run_rev,
            }),
            Some(run_rev),
            None,
        )
        .expect("run.configure_experiment");
    dispatcher
        .dispatch_tool(
            "run.start_batch",
            &json!({ "trial_count": 2, "seeds": [101, 102] }),
            None,
            None,
        )
        .expect_err("an undispatched prepare request is not a runnable controller");
    assert!(bus.run.lock().unwrap().batches.is_empty());
    assert!(!bus.task.lock().unwrap().prepared_controller_ready());

    // 3. Evidence inspection -> seek failure tick -> propose variant -> run variant -> compare!
    bus.evidence.lock().unwrap().upsert_trial(TrialRecord {
        id: "trial-fail-01".into(),
        name: "Living room pickup #1".into(),
        verdict: "failed".into(),
        failure_tick: Some(412),
        peak_contact_n: Some(18.4),
        wheel_support_gap_ms: Some(42.0),
        scene_ref: Some(Revision {
            id: scene_id.clone(),
            revision: 1,
        }),
        notes: "Wrist clipped chair backrest".into(),
        tags: vec!["contact".into()],
        metadata: json!({}),
        parent_trial_id: None,
        diff_patch: None,
    });
    let (inspected, _) = dispatcher
        .dispatch_tool(
            "evidence.inspect_trial",
            &json!({ "trial_id": "trial-fail-01" }),
            None,
            None,
        )
        .expect("inspect_trial");
    assert_eq!(inspected["diagnosis_packet"]["divergence_tick"], 412);

    let (seeked, _) = dispatcher
        .dispatch_tool(
            "evidence.seek_replay",
            &json!({ "event": "failure" }),
            None,
            None,
        )
        .expect("seek_replay");
    assert_eq!(seeked["tick"], 412);

    let ev_rev = dispatcher.handler.current_state_rev("evidence");
    let (var_res, _) = dispatcher
        .dispatch_tool(
            "evidence.propose_variant",
            &json!({
                "base_trial_id": "trial-fail-01",
                "diff_patch": { "chair_offset_m": [0.0, -0.20, 0.0] },
                "expected_state_rev": ev_rev,
            }),
            Some(ev_rev),
            None,
        )
        .expect("propose_variant");
    let var_id = var_res["variant"]["id"].as_str().unwrap().to_owned();
    dispatcher
        .dispatch_tool(
            "evidence.run_variant",
            &json!({ "variant_id": var_id }),
            None,
            None,
        )
        .expect_err("a seeded diagnosis has no runnable archive");
    let (pending, _) = dispatcher
        .dispatch_tool(
            "evidence.inspect_trial",
            &json!({"trial_id": var_id}),
            None,
            None,
        )
        .unwrap();
    assert_eq!(pending["trial"]["verdict"], "pending");
    assert!(pending["trial"]["peak_contact_n"].is_null());
    dispatcher
        .dispatch_tool(
            "evidence.compare_trials",
            &json!({ "parent_id": "trial-fail-01", "variant_id": var_id }),
            None,
            None,
        )
        .expect_err("unmeasured comparisons must not produce deltas");

    // 4. Security boundaries: spoofed safety_tier, over-budget batch, hardware & qualification approval gates!
    assert_eq!(
        dispatcher
            .dispatch_tool(
                "evidence.qualification_decision",
                &json!({ "suite_id": "suite-1", "decision": "approve", "safety_tier": "ReadOnly" }),
                None,
                None,
            )
            .unwrap_err(),
        AgentError::SpoofedSafetyTier
    );
    assert!(matches!(
        dispatcher
            .dispatch_tool("run.start_batch", &json!({ "trial_count": 12 }), None, None)
            .unwrap_err(),
        AgentError::ComputeBudgetExceeded { .. }
    ));

    let hw_err = dispatcher
        .dispatch_tool(
            "robot.run_hardware_preflight",
            &json!({ "endpoint": "en0@0", "robot": "Nano" }),
            None,
            None,
        )
        .unwrap_err();
    let hw_appr = match hw_err {
        AgentError::ApprovalRequired { approval_id, .. } => approval_id,
        other => panic!("expected ApprovalRequired, got {other:?}"),
    };
    assert_eq!(dispatcher.waiting_approvals().len(), 1);
    assert!(dispatcher.decide_approval(&hw_appr, true).is_some());
    let unavailable = dispatcher
        .dispatch_tool(
            "robot.run_hardware_preflight",
            &json!({ "endpoint": "en0@0", "robot": "Nano" }),
            None,
            Some(&hw_appr),
        )
        .expect_err("approval cannot turn a Nano profile into a G1 DDS observation");
    assert!(matches!(unavailable, AgentError::InvalidArgs(_)));
    assert!(bus.robot.lock().unwrap().last_preflight.is_none());

    let qa_err = dispatcher
        .dispatch_tool(
            "evidence.qualification_decision",
            &json!({ "suite_id": "suite-1", "decision": "approve", "reviewer": "lead" }),
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(qa_err, AgentError::ApprovalRequired { .. }));

    // Global Stop All withdraws pending approvals cleanly.
    dispatcher.stop_all();
    dispatcher
        .dispatch_tool("shell.stop_all", &json!({}), None, None)
        .expect("shell.stop_all");
    assert!(dispatcher.waiting_approvals().is_empty());

    // 5. Verify agent-audit.jsonl written with owner-only permissions & session transcript round-trip.
    let audit_raw = fs::read_to_string(bus.audit_log_path()).expect("read agent-audit.jsonl");
    let lines: Vec<&str> = audit_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines.len() >= 10, "expected >= 10 audit records, found {}", lines.len());
    let first: Value = serde_json::from_str(lines[0]).expect("valid audit jsonl");
    assert!(first["tx_id"].as_str().is_some());
    let records = lines
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    let approvals = records
        .iter()
        .filter(|r| r["approval_id"] == hw_appr)
        .collect::<Vec<_>>();
    assert_eq!(approvals.len(), 3);
    assert_eq!(approvals[0]["outcome"], "approval_required");
    assert_eq!(approvals[1]["outcome"], "approved_by_operator");
    for rec in &approvals {
        assert_eq!(rec["args_sha256"], approvals[0]["args_sha256"]);
        for field in ["args_sha256", "before_hash", "after_hash"] {
            assert_eq!(rec[field].as_str().unwrap().len(), 64);
        }
    }
    for gate in records.iter().filter(|r| {
        matches!(
            r["outcome"].as_str(),
            Some(
                "withdrawn_by_stop_all"
                    | "approval_required"
                    | "approved_by_operator"
                    | "compute_budget_exceeded"
            )
        )
    }) {
        assert!(gate["before_hash"].is_string());
        assert_eq!(gate["before_hash"], gate["after_hash"]);
    }
    assert!(!audit_raw.contains("en0@0"));

    let mut chat = ChatModel::default();
    chat.push_user("t1", "Build living room");
    let sess = AgentSessionRecord {
        session_id: "sess-test-1".into(),
        runtime: RuntimeKind::Codex,
        model: "gpt-5.4".into(),
        rolling_summary: "Built living room rev 1 and bound Nano pickup task.".into(),
        chat,
        codex_thread_id: Some("thr-test-123".into()),
        agy_session_id: Some("agy-sess-456".into()),
        claude_session_id: Some("claude-sess-789".into()),
    };
    let sess_path = bus.save_session_transcript(&sess).expect("save session");
    assert!(Path::new(&sess_path).is_file());
    let loaded = bus
        .load_session_transcript("sess-test-1")
        .expect("load session");
    assert_eq!(loaded.rolling_summary, sess.rolling_summary);
    assert_eq!(loaded.codex_thread_id.as_deref(), Some("thr-test-123"));
    assert_eq!(loaded.agy_session_id.as_deref(), Some("agy-sess-456"));
    assert_eq!(loaded.claude_session_id.as_deref(), Some("claude-sess-789"));

    // 6. Live authenticated 0600 Unix control socket round-trip against StudioControlBus!
    #[cfg(unix)]
    {
        let sock_dir = dorobot_agent_bridge::security::short_runtime_dir("bus").unwrap();
        let creds = BridgeCredentials::generate(sock_dir.join("ctl.sock"), "live-1", 1);
        let _server = ControlSocketServer::start(creds.clone(), Arc::clone(&dispatcher))
            .expect("start control socket");
        let resp = call_host_socket(
            &creds,
            SocketRequestKind::CallTool {
                tool: "shell.get_workflow_state".into(),
                arguments: json!({}),
                expected_state_rev: None,
                approval_id: None,
            },
        )
        .expect("socket call shell.get_workflow_state");
        assert!(resp.ok, "expected ok socket response: {resp:?}");
        let wf = resp.result.unwrap();
        assert_eq!(wf["mission_recipe"]["scene_revision"], 1);
        assert_eq!(
            wf["mission_recipe"]["controller_ready"], false,
            "the test host has no UI to finish the controller request"
        );
    }
}

#[test]
fn saving_an_open_scene_under_a_new_name_leaves_the_original_alone() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher = StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);
    let save = |args: Value| {
        let rev = dispatcher.handler.current_state_rev("scene");
        let mut args = args;
        args["expected_state_rev"] = json!(rev);
        dispatcher
            .dispatch_tool("scene.save_revision", &args, Some(rev), None)
            .expect("scene.save_revision")
            .0
    };

    let first = save(json!({ "name": "Lab" }));
    assert_eq!(first["revision"], 1);
    let lab_id = first["scene_id"].as_str().unwrap().to_owned();

    // The same name again: a new revision of the same scene.
    let again = save(json!({ "name": "Lab" }));
    assert_eq!(again["scene_id"], lab_id.as_str());
    assert_eq!(again["revision"], 2);

    // A new name: a new scene; "Lab" keeps its name and its two revisions.
    let copy = save(json!({ "name": "Lab with shelf" }));
    let copy_id = copy["scene_id"].as_str().unwrap().to_owned();
    assert_ne!(copy_id, lab_id, "a new name must not rewrite the open scene");
    assert_eq!(copy["revision"], 1);
    let lab_dir = tmp.path().join("aisle").join("survey").join("scenes").join(&lab_id);
    let lab_revisions = fs::read_dir(&lab_dir).unwrap().count();
    assert_eq!(lab_revisions, 2, "the original scene has no new revision");
    let lab_latest: Value = serde_json::from_slice(&fs::read(lab_dir.join("2.json")).unwrap()).unwrap();
    assert_eq!(lab_latest["name"], "Lab");

    // Renaming is still there for a caller that asks for it.
    let renamed = save(json!({ "name": "Lab with two shelves", "save_as": false }));
    assert_eq!(renamed["scene_id"], copy_id.as_str());
    assert_eq!(renamed["revision"], 2);
    assert_eq!(renamed["name"], "Lab with two shelves");
}


#[test]
fn the_scene_selection_brief_names_the_selected_object_like_the_full_export() {
    use dorobot_studio_core::survey::scene::Instance;
    let tmp = tempfile::tempdir().expect("tempdir");
    let bus = StudioControlBus::new(tmp.path().join("aisle"));
    let mut store = bus.scene.lock().unwrap();
    let object = |id: &str, name: &str, x: f64| -> Instance {
        serde_json::from_value(json!({
            "id": id, "name": name, "asset": {"id": "asset-not-loaded", "revision": 1},
            "position_m": [x, 0.1, 0.0], "yaw_deg": 30.0
        }))
        .expect("instance")
    };
    let mut scene = store.export_for_ui().scene;
    scene.name = "Bench".into();
    scene.instances = vec![object("a", "Red cube", 0.4), object("b", "Blue cube", 0.5)];

    // The operator has the second object selected on the page.
    let sync = |store: &mut dorobot_studio_core::studio_state::SceneStore, selected: Option<&str>| {
        store
            .sync_from_ui(None, scene.clone(), Default::default(), Vec::new(), selected.map(str::to_owned))
            .expect("sync")
    };
    sync(&mut store, Some("b"));
    let brief = store.selection_brief();
    let export = store.export_for_ui();
    assert_eq!((brief.scene_name.as_str(), brief.object_count), ("Bench", 2));
    assert_eq!(export.selected_id.as_deref(), Some("b"), "the brief and the export read the same selection");
    let selected = brief.selected.expect("a selected object");
    assert_eq!(selected.name, "Blue cube");
    assert_eq!(selected.position_m, [0.5, 0.1, 0.0]);
    assert_eq!(selected.yaw_deg, 30.0);
    assert_eq!(selected.asset_name, None, "an asset that is not loaded has no name to show");

    // Another object, then none: the brief follows, and the scene stays named.
    sync(&mut store, Some("a"));
    assert_eq!(store.selection_brief().selected.map(|s| s.name), Some("Red cube".to_owned()));
    sync(&mut store, None);
    let none = store.selection_brief();
    assert_eq!((none.scene_name.as_str(), none.object_count, none.selected), ("Bench", 2, None));
    // An id that is not in the scene selects nothing.
    sync(&mut store, Some("gone"));
    assert_eq!(store.selection_brief().selected, None);
}

#[test]
fn scene_patch_resize_asset_updates_dimensions_and_handles_shared_assets() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::AutoApplyWithUndo);

    let mut rev = dispatcher.handler.current_state_rev("scene");
    (_, rev) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Red Cube",
                "shape": "box",
                "dimensions_m": [0.08, 0.08, 0.08],
                "appearance": "red",
                "physics": { "movable": true, "graspable": true, "mass_kg": 0.1 },
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("create Red Cube asset");

    // Place two instances sharing the same base asset ID.
    (_, rev) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [
                    { "op": "add", "asset": "Red Cube", "name": "Red Cube 1", "position_m": [-0.3, 0.2, 0.0], "yaw_deg": 41.0 },
                    { "op": "add", "asset": "Red Cube", "name": "Red Cube 2", "position_m": [0.4, -0.5, 0.0], "yaw_deg": 15.0 }
                ],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("add two cubes");

    // Batch resize both instances to exact 3x3x3 cm in one patch (must not hit AlreadyExists).
    (_, rev) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [
                    { "op": "resize_asset", "target": "Red Cube 1", "dimensions_m": [0.03, 0.03, 0.03] },
                    { "op": "resize_asset", "target": "Red Cube 2", "dimensions_m": [0.03, 0.03, 0.03] }
                ],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("batch resize shared-asset cubes to 3cm");

    let export = bus.scene.lock().unwrap().export_for_ui();
    assert_eq!(export.scene.instances.len(), 2);
    for (name, expected_pos, expected_yaw) in [
        ("Red Cube 1", [-0.3, 0.2, 0.0], 41.0),
        ("Red Cube 2", [0.4, -0.5, 0.0], 15.0),
    ] {
        let inst = export
            .scene
            .instances
            .iter()
            .find(|i| i.name == name)
            .expect("cube instance");
        assert_eq!(inst.position_m, expected_pos, "pose must be preserved");
        assert_eq!(inst.yaw_deg, expected_yaw, "yaw must be preserved");
        let asset = export.pinned.get(&inst.asset).expect("pinned resized asset");
        let size = asset.geometry.colliders[0].size_m;
        for axis in 0..3 {
            assert!((size[axis] - 0.03).abs() < 1e-6, "{name} axis {axis} size={}", size[axis]);
        }
        assert!(
            (asset.geometry.colliders[0].center_m[2] - 0.015).abs() < 1e-6,
            "bottom stays resting on floor z=0"
        );
    }

    // Also verify scalar scale works on scale_asset and SelectionBrief exposes dimensions_m.
    (_, _) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [
                    { "op": "scale_asset", "target": "Red Cube 2", "scale": 2.0 }
                ],
                "expected_state_rev": rev,
            }),
            Some(rev),
            None,
        )
        .expect("scalar scale_asset");
    let brief = bus.scene.lock().unwrap().selection_brief();
    let sel = brief.selected.expect("selected Red Cube 2");
    assert_eq!(sel.name, "Red Cube 2");
    let dims = sel.dimensions_m.expect("dimensions_m populated");
    for axis in 0..3 {
        assert!((dims[axis] - 0.06).abs() < 1e-6, "scaled axis {axis}={}", dims[axis]);
    }
}

#[test]
fn the_experiment_form_and_control_service_share_seeds_switches_and_invalid_drafts() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("aisle");
    let bus = Arc::new(StudioControlBus::new(root.clone()));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);
    let configure = |patch: Value| {
        let rev = dispatcher.handler.current_state_rev("run");
        dispatcher.dispatch_tool(
            "run.configure_experiment",
            &json!({"config_patch":patch,"expected_state_rev":rev}),
            Some(rev),
            None,
        )
    };
    for patch in [
        json!({"seeds":[0,4294967296u64]}),
        json!({"record_robot_trace":"false"}),
        json!({"recording":4}),
        json!({"overrides":{"1":{"robot_trace":1}}}),
        json!({"worker":"remote"}),
    ] {
        assert!(configure(patch).is_err());
    }
    let (response, _) = configure(json!({"seeds":[9,7],"record_agent_history":false})).unwrap();
    let mut editor = bus.run.lock().unwrap().take_config_for_editor().unwrap();
    assert_eq!(editor, response["experiment_config"]);
    assert_eq!(editor["repeat_count"], 2);
    assert_eq!(editor["recording"]["agent_history"], false);
    editor["name"] = json!("Changed by operator");
    editor["recording"]["agent_history"] = json!(true);
    bus.run
        .lock()
        .unwrap()
        .observe_editor(Ok(editor), true)
        .unwrap();
    let mut reopened = dorobot_studio_core::studio_state::RunStore::new(root);
    let saved = reopened.take_config_for_editor().unwrap();
    assert_eq!(saved["name"], "Changed by operator");
    assert_eq!(saved["seeds"], json!([9, 7]));
    assert_eq!(saved["record_agent_history"], true);
    bus.run
        .lock()
        .unwrap()
        .observe_editor(Err("Incomplete input".into()), false)
        .unwrap();
    let (state, _) = dispatcher
        .dispatch_tool("run.get_state", &json!({}), None, None)
        .unwrap();
    assert!(state["experiment_error"].is_string());
    assert_eq!(state["preflight_checks"][2]["passed"], false);
    assert!(state["progress"].is_null() && state["fps"].is_null());
    assert!(dispatcher
        .dispatch_tool("run.preview_batch_layouts", &json!({}), None, None)
        .is_err());
    configure(json!({"name":"Recovered"})).unwrap();
    let (state, _) = dispatcher
        .dispatch_tool("run.get_state", &json!({}), None, None)
        .unwrap();
    assert!(state["experiment_error"].is_null());
}

#[test]
fn native_batch_and_derived_evidence_use_measured_results_and_obey_stop_all() {
    use dorobot_studio_core::api::{aisle::Robot, native_batch};
    use std::time::{Duration, Instant};
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("aisle");
    let prep = root.join("test-prepare");
    fs::create_dir_all(&prep).unwrap();
    let bus = Arc::new(StudioControlBus::new(root.clone()));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);
    let controller = prep.join("controller.json");
    dorobot_nexus_native::prepare_controller(
        "Nano",
        &Robot::Nano.model(),
        "Inspect shoulder",
        "reference",
        &prep,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let task = json!({
        "scene": {"id":"lab", "revision":2, "instances":[{"id":"cube","name":"Test cube",
            "asset":{"id":"a","revision":1},"position_m":[0.65,0.8,0.0],"yaw_deg":0.0}]},
        "assets":[{"id":"a","revision":1,"name":"Cube","dimensions_m":[0.04,0.04,0.04]}]
    });
    let bound = prep.join("bound-task.json");
    fs::write(&bound, serde_json::to_vec(&task).unwrap()).unwrap();
    let mut ctrl: Value = serde_json::from_slice(&fs::read(&controller).unwrap()).unwrap();
    ctrl["bound_task_sha256"] = json!(dorobot_nexus_native::sha256_file(&bound).unwrap());
    fs::write(&controller, serde_json::to_vec(&ctrl).unwrap()).unwrap();
    let read = |path: &Path| -> Value { serde_json::from_slice(&fs::read(path).unwrap()).unwrap() };
    let wait = || {
        let start = Instant::now();
        while native_batch::is_active(&root) {
            assert!(
                start.elapsed() < Duration::from_secs(150),
                "batch did not finish"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    };
    let cfg = json!({"name":"Local", "repeat_count":1, "seed_mode":"explicit", "seeds":[17],
        "record_cameras":false, "recording":{"robot_trace":true,"agent_history":true}});
    let folder = native_batch::create(&root, &controller, &cfg, false).unwrap();
    native_batch::supervise(&root, &folder).unwrap();
    wait();
    let base = read(&folder.join("batch.json"));
    assert!(
        base["repetitions"][0]["outcome"]["passed"].is_boolean(),
        "{base}"
    );
    let parent_id = format!("{}:rep-0001", base["batch_id"].as_str().unwrap());
    let history = read(&folder.join("rep-0001/agent-history.jsonl"));
    assert_eq!(history["provider"], ctrl["provider"]);
    assert_eq!(history["controller_sha256"], base["controller_sha256"]);
    assert!(history["tx_id"].is_null());
    let parent = read(&folder.join("rep-0001/result.json"));
    let rev = dispatcher.handler.current_state_rev("evidence");
    let (draft, _) = dispatcher
        .dispatch_tool(
            "evidence.propose_variant",
            &json!({
                "base_trial_id":parent_id, "name":"Edited",
                "diff_patch":{"seed":27, "pose_edits":{"cube":{"x":0.33}}},
                "expected_state_rev":rev
            }),
            Some(rev),
            None,
        )
        .unwrap();
    let id = &draft["variant"]["id"];
    let (response, _) = dispatcher
        .dispatch_tool(
            "evidence.run_variant",
            &json!({"variant_id":id}),
            None,
            None,
        )
        .unwrap();
    wait();
    let derived = root
        .join("experiments")
        .join(response["batch_id"].as_str().unwrap());
    let job = read(&derived.join("batch.json"));
    let row = &job["repetitions"][0];
    assert_eq!(job["parent"]["batch_id"], base["batch_id"]);
    assert_eq!(row["scene"]["revision"], 2);
    assert_eq!(row["parent_batch_id"], base["batch_id"]);
    assert_eq!(row["parent_run_id"], "rep-0001");
    let mut archive = dorobot_studio_core::studio_state::EvidenceStore::new(root.clone());
    archive.trials.clear();
    archive.refresh_batches();
    let restored = archive
        .trials
        .iter()
        .find(|trial| Some(trial.id.as_str()) == id.as_str())
        .unwrap();
    assert_eq!(
        restored.parent_trial_id.as_deref(),
        Some(parent_id.as_str())
    );
    assert_eq!(restored.name, "Edited");
    assert_eq!(
        restored.diff_patch.as_ref(),
        Some(&draft["variant"]["diff_patch"])
    );
    assert!(row["outcome"]["passed"].is_boolean(), "{job}");
    let dir = derived.join(row["trial_dir"].as_str().unwrap());
    let sample = read(&dir.join("sampled-layout.json"));
    assert_eq!(sample["seed"], 27);
    assert_eq!(sample["scene"]["instances"][0]["position_m"][0], 0.33);
    assert_eq!(read(&dir.join("manifest.json")), *row);
    let launch = read(&dir.join("agent-history.jsonl"));
    assert_eq!(launch["tx_id"], row["agent_tx_id"]);
    let audit = fs::read_to_string(bus.audit_log_path()).unwrap();
    let command = audit
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|e| e["tx_id"] == launch["tx_id"])
        .expect("matching command");
    assert_eq!(command["op"], "evidence.run_variant");
    for key in ["args_sha256", "before_hash", "after_hash"] {
        let digest = command[key].as_str().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
    }
    assert_ne!(command["before_hash"], command["after_hash"]);
    let result = read(&dir.join("result.json"));
    assert_eq!(result["environment_source"], "bound_scene");
    assert_eq!(row["outcome"]["passed"], result["task_success"]);
    assert!(dir.join("robot-trace.jsonl").is_file());
    let (comparison, _) = dispatcher
        .dispatch_tool(
            "evidence.compare_trials",
            &json!({"parent_id":parent_id,"variant_id":id}),
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        comparison["parent_verdict"] == "passed",
        parent["task_success"] == true
    );
    assert_eq!(
        comparison["variant_verdict"] == "passed",
        result["task_success"] == true
    );
    assert!(comparison["delta_peak_contact_n"].is_null());
    assert!(comparison["delta_wheel_support_gap_ms"].is_null());
    assert_eq!(
        comparison["variant_result_sha256"],
        dorobot_nexus_native::sha256_file(&dir.join("result.json")).unwrap()
    );
    assert!(dispatcher
        .dispatch_tool(
            "evidence.run_variant",
            &json!({"variant_id":id}),
            None,
            None
        )
        .is_err());

    let stopped = native_batch::create(
        &root,
        &controller,
        &json!({"name":"Stop", "repeat_count":4,
        "seed_mode":"sequence","base_seed":55,"record_cameras":false}),
        false,
    )
    .unwrap();
    native_batch::supervise(&root, &stopped).unwrap();
    let (ack, _) = dispatcher
        .dispatch_tool("shell.stop_all", &json!({}), None, None)
        .unwrap();
    assert_eq!(ack["batches_signalled"], 1);
    assert_eq!(ack["status"], "stop_requested");
    assert_eq!(ack["stopped"], false);
    wait();
    let stopped_doc = read(&stopped.join("batch.json"));
    assert_eq!(stopped_doc["status"], "cancelled");
    for r in stopped_doc["repetitions"].as_array().unwrap() {
        assert_eq!(r["status"], "cancelled");
        assert!(r["outcome"].is_null());
        assert!(!stopped
            .join(r["run_id"].as_str().unwrap())
            .join("result.json")
            .exists());
    }
    let old_id = format!("{}:rep-0004", stopped_doc["batch_id"].as_str().unwrap());
    let (retry, _) = dispatcher
        .dispatch_tool("run.retry_trial", &json!({"id":old_id}), None, None)
        .unwrap();
    assert_eq!(retry["parent_id"], old_id);
    assert_ne!(retry["id"], old_id);
    wait();
    let retried = read(&stopped.join("batch.json"));
    let rows = retried["repetitions"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(
        &rows[..4],
        stopped_doc["repetitions"].as_array().unwrap().as_slice()
    );
    assert_eq!(rows[4]["parent_run_id"], "rep-0004");
    assert_eq!(rows[4]["seed"], rows[3]["seed"]);
    assert!(stopped
        .join(rows[4]["trial_dir"].as_str().unwrap())
        .join("result.json")
        .is_file());
    assert!(!stopped.join("rep-0004/result.json").exists());
    let (evidence, _) = dispatcher
        .dispatch_tool("evidence.get_state", &json!({}), None, None)
        .unwrap();
    let recorded = evidence["trials"].as_array().unwrap();
    let child = recorded.iter().find(|r| r["id"] == retry["id"]).unwrap();
    assert_eq!(child["parent_trial_id"], old_id);
    assert_eq!(
        recorded.iter().find(|r| r["id"] == old_id).unwrap()["verdict"],
        "cancelled"
    );
    let entries =
        dorobot_studio_core::api::experiment_replay::catalog(&root.join("experiments")).unwrap();
    let child = entries.iter().find(|e| e.batch == derived).unwrap();
    assert_eq!(child.parent(&entries).unwrap().batch, folder);
    let mut legacy = child.clone();
    legacy.row["parent_batch_id"] = Value::Null;
    legacy.row["parent_result_sha256"] = Value::Null;
    assert!(
        legacy.parent(&entries).is_none(),
        "reused row ID is ambiguous"
    );
    assert!(!stopped.join("rep-0001/result.json").exists());
}

#[test]
fn preview_discard_or_invalid_patch_never_publishes_an_asset_revision() {
    let tmp = tempfile::tempdir().unwrap();
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher = StudioControlBus::build_dispatcher(bus.clone(), AgentPolicy::PreviewFirst);
    let call = |tool: &str, args: Value| {
        let rev = dispatcher.handler.current_state_rev("scene");
        dispatcher.dispatch_tool(tool, &args, Some(rev), None)
    };
    call(
        "scene.create_asset",
        json!({"name":"Sample","shape":"box","dimensions_m":[0.07,0.07,0.07],
        "physics":{"movable":true,"mass_kg":0.10}}),
    )
    .unwrap();
    let latest = || {
        let scene = bus.scene.lock().unwrap();
        let a = scene
            .survey()
            .assets()
            .unwrap()
            .into_iter()
            .find(|a| a.name == "Sample")
            .unwrap();
        (a.revision, a.physics.mass_kg.value)
    };
    let patch =
        json!({"ops":[{"op":"add","asset":"Sample","name":"Cube","position_m":[0.6,0.2,0.0]}]});
    let (stage, _) = call("scene.patch", patch).unwrap();
    assert_eq!(stage["status"], "preview_staged");
    assert!(bus.scene.lock().unwrap().scene().instances.is_empty());
    call(
        "scene.resolve_preview",
        json!({"tx_id":stage["tx_id"],"commit":true}),
    )
    .unwrap();
    let mass = json!({"op":"set_asset_physics","target":"Cube","mass_kg":0.78});
    let (stage, _) = call("scene.patch", json!({"ops":[mass],"apply_mode":"auto"})).unwrap();
    assert_eq!(
        stage["status"], "preview_staged",
        "a command cannot override the host preview setting"
    );
    assert_eq!(latest(), (1, Some(0.10)));
    let export = bus.scene.lock().unwrap().export_for_ui();
    let pin = &export.candidate.unwrap().instances[0].asset;
    assert_eq!(export.pinned[pin].physics.mass_kg.value, Some(0.78));
    call(
        "scene.resolve_preview",
        json!({"tx_id":stage["tx_id"],"commit":false}),
    )
    .unwrap();
    assert_eq!(latest(), (1, Some(0.10)));
    let rev = dispatcher.handler.current_state_rev("scene");
    assert!(call(
        "scene.patch",
        json!({"ops":[mass,{"op":"rotate","target":"missing","yaw_deg":90.0}]})
    )
    .is_err());
    assert_eq!(dispatcher.handler.current_state_rev("scene"), rev);
    assert_eq!(latest(), (1, Some(0.10)));
    let (stage, _) = call("scene.patch", json!({"ops":[mass]})).unwrap();
    call(
        "scene.resolve_preview",
        json!({"tx_id":stage["tx_id"],"commit":true}),
    )
    .unwrap();
    assert_eq!(latest(), (2, Some(0.78)));
}

#[test]
fn mcp_discovery_paginates_the_workflow_and_excludes_runtime_internals() {
    use dorobot_agent_bridge::{serve_mcp_stdio, SocketResponse};
    use std::collections::BTreeSet;
    let tmp = tempfile::tempdir().unwrap();
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher = StudioControlBus::build_dispatcher(bus, AgentPolicy::PreviewFirst);
    let list = |params: Value| {
        let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":params});
        let mut output = Vec::new();
        serve_mcp_stdio(req.to_string().as_bytes(), &mut output, |kind| {
            let result = match kind {
                SocketRequestKind::ListTools => dispatcher.list_tools_json(),
                SocketRequestKind::CallTool {
                    tool,
                    arguments,
                    expected_state_rev,
                    approval_id,
                } => {
                    assert_eq!(tool, "shell.list_tools");
                    dispatcher
                        .dispatch_tool(
                            &tool,
                            &arguments,
                            expected_state_rev,
                            approval_id.as_deref(),
                        )
                        .unwrap()
                        .0
                }
            };
            SocketResponse {
                ok: true,
                result: Some(result),
                error: None,
                state_rev: None,
            }
        })
        .unwrap();
        serde_json::from_slice::<Value>(&output).unwrap()
    };
    let first = list(json!({}));
    let cursor = first["result"]["nextCursor"].as_str().unwrap();
    let second = list(json!({"cursor":cursor}));
    assert!(second["result"]["nextCursor"].is_null());
    assert!(list(json!({"cursor":"missing"}))["error"].is_object());
    let mut names = BTreeSet::new();
    for page in [&first, &second] {
        let specs = page["result"]["tools"].as_array().unwrap();
        assert!(!specs.is_empty() && specs.len() <= 50);
        for spec in specs {
            let name = spec["name"].as_str().unwrap();
            assert!(
                !name.contains('.')
                    && !matches!(
                        name,
                        "robot_v2_claim" | "robot_v2_submit_motion" | "robot_v2_open_session"
                    ),
                "{name}"
            );
            assert!(spec["inputSchema"].is_object());
            assert!(names.insert(name), "Repeated {name}");
        }
    }
    for op in [
        "shell_list_tools",
        "scene_resolve_preview",
        "run_preview_batch_layouts",
        "evidence_export_episode",
        "robot_validate_calibration",
        "survey_update_asset_draft",
    ] {
        assert!(names.contains(op), "Missing {op}");
    }
    let all = dispatcher
        .dispatch_tool("shell.list_tools", &json!({}), None, None)
        .unwrap()
        .0;
    assert_eq!(names.len(), all["tools"].as_array().unwrap().len());
}

#[test]
fn navigation_reports_real_modes_and_rejects_cross_page_modes() {
    let tmp = tempfile::tempdir().unwrap();
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::AutoApplyWithUndo);
    for (page, mode, expected) in [
        ("robot", "joints", "joint_mode"),
        ("scene", "survey", "asset_mode"),
        ("task", "binding", "scene_binding"),
        ("run", "experiment", "batch"),
        ("evidence", "replay", "trial_mode"),
    ] {
        let rev = dispatcher.handler.current_state_rev("shell");
        let (res, _) = dispatcher
            .dispatch_tool(
                "shell.navigate",
                &json!({"page":page,"sub_mode":mode,
            "expected_state_rev":rev}),
                Some(rev),
                None,
            )
            .unwrap();
        assert_eq!(res["active_sub_mode"], expected);
        assert_eq!(bus.workflow_snapshot()["active_sub_mode"], expected);
    }
    let rev = dispatcher.handler.current_state_rev("shell");
    assert!(dispatcher
        .dispatch_tool(
            "shell.navigate",
            &json!({"page":"robot","sub_mode":"batch",
        "expected_state_rev":rev}),
            Some(rev),
            None
        )
        .is_err());
    assert_eq!(bus.workflow_snapshot()["active_sub_mode"], "trial_mode");
    bus.shell
        .lock()
        .unwrap()
        .sync_from_ui("aisle_scene", "composer_mode");
    assert!(dispatcher.handler.current_state_rev("shell") > rev);
}

#[test]
fn security_and_state_hardening_regressions() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("aisle");
    fs::create_dir_all(root.join("experiments/bad-batch/r1")).unwrap();

    // 1. Path traversal in `row["evidence_id"]` must be ignored and cannot write outside trials/.
    let batch_json = json!({
        "batch_id": "bad-batch",
        "engine": "nexus3d-native",
        "status": "completed",
        "repetitions": [{
            "run_id": "r1",
            "trial_dir": "r1",
            "evidence_id": "../escaped-outside-trials",
            "status": "completed",
            "outcome": {"passed": true}
        }]
    });
    fs::write(
        root.join("experiments/bad-batch/batch.json"),
        serde_json::to_vec_pretty(&batch_json).unwrap(),
    )
    .unwrap();
    let mut ev = dorobot_studio_core::studio_state::EvidenceStore::new(root.clone());
    ev.refresh_batches();
    assert!(
        !ev.trials.iter().any(|t| t.id.contains("..")),
        "traversal evidence_id must not be indexed"
    );
    assert!(!root.join("escaped-outside-trials.json").exists());

    // 2. `trial_revision` must reject traversal/absolute `trial_dir`.
    let trav_batch = root.join("experiments/trav-batch");
    fs::create_dir_all(&trav_batch).unwrap();
    fs::write(
        trav_batch.join("batch.json"),
        serde_json::to_vec_pretty(&json!({
            "batch_id": "trav-batch",
            "engine": "nexus3d-native",
            "status": "completed",
            "repetitions": [{
                "run_id": "r1",
                "trial_dir": "../../outside",
                "status": "completed"
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        dorobot_studio_core::api::trial_revision::annotate(&trav_batch, "r1", &json!({"notes":"x"}))
            .is_err()
    );

    // 3. `dora_skill_digest` must cover prebuilt `skill_node` binary.
    let skill_dir = tmp.path().join("skill-pkg");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(skill_dir.join("plan.json"), b"{}").unwrap();
    fs::write(skill_dir.join("skill_node"), b"binary-v1").unwrap();
    let d1 = dorobot_studio_core::api::skill_registry::dora_skill_digest(&skill_dir).unwrap();
    fs::write(skill_dir.join("skill_node"), b"binary-v2-tampered").unwrap();
    let d2 = dorobot_studio_core::api::skill_registry::dora_skill_digest(&skill_dir).unwrap();
    assert_ne!(d1, d2, "modifying skill_node binary must change digest");

    // 4. Staged scene preview can still be discarded even after another scene mutation bumps rev.
    let bus = Arc::new(StudioControlBus::new(root.clone()));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);
    let rev0 = dispatcher.handler.current_state_rev("scene");
    let (_, rev) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Sample",
                "shape": "box",
                "dimensions_m": [0.07, 0.07, 0.07],
                "physics": {"movable": true, "mass_kg": 0.10},
                "expected_state_rev": rev0
            }),
            Some(rev0),
            None,
        )
        .unwrap();
    let (staged, _) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [{"op": "add", "asset": "Sample", "name": "Cube", "position_m": [0.6, 0.2, 0.0]}],
                "expected_state_rev": rev
            }),
            Some(rev),
            None,
        )
        .unwrap();
    assert_eq!(staged["status"], "preview_staged");
    let tx_id = staged["tx_id"].as_str().unwrap().to_owned();
    let rev_after_stage = dispatcher.handler.current_state_rev("scene");
    // Toggling viewport overlays must NOT block either discarding OR applying a staged proposal.
    let (_, rev_after_overlay) = dispatcher
        .dispatch_tool(
            "scene.set_viewport_overlays",
            &json!({"axes": false, "expected_state_rev": rev_after_stage}),
            Some(rev_after_stage),
            None,
        )
        .unwrap();
    let (discarded_after_overlay, _) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({"tx_id": tx_id, "commit": false, "expected_state_rev": rev_after_overlay}),
            Some(rev_after_overlay),
            None,
        )
        .unwrap();
    assert_eq!(discarded_after_overlay["status"], "discarded");
    assert!(bus.scene.lock().unwrap().export_for_ui().candidate.is_none());

    // Stage again, toggle overlay -> apply succeeds too; then stage again and perform a real
    // scene edit (resize_room): committing must return ConflictStaleRevision, while discarding
    // still succeeds cleanly.
    let rev2 = dispatcher.handler.current_state_rev("scene");
    let (staged2, _) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [{"op": "add", "asset": "Sample", "name": "Cube2", "position_m": [0.6, 0.3, 0.0]}],
                "expected_state_rev": rev2
            }),
            Some(rev2),
            None,
        )
        .unwrap();
    let tx_id2 = staged2["tx_id"].as_str().unwrap().to_owned();
    let rev_stage2 = dispatcher.handler.current_state_rev("scene");
    let (_, rev_overlay2) = dispatcher
        .dispatch_tool(
            "scene.set_viewport_overlays",
            &json!({"colliders": true, "expected_state_rev": rev_stage2}),
            Some(rev_stage2),
            None,
        )
        .unwrap();
    let (applied2, _) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({"tx_id": tx_id2, "commit": true, "expected_state_rev": rev_overlay2}),
            Some(rev_overlay2),
            None,
        )
        .unwrap();
    assert_eq!(applied2["status"], "applied");

    let rev3 = dispatcher.handler.current_state_rev("scene");
    let (staged3, _) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "ops": [{"op": "add", "asset": "Sample", "name": "Cube3", "position_m": [0.6, -0.3, 0.0]}],
                "expected_state_rev": rev3
            }),
            Some(rev3),
            None,
        )
        .unwrap();
    let tx_id3 = staged3["tx_id"].as_str().unwrap().to_owned();
    let rev_stage3 = dispatcher.handler.current_state_rev("scene");
    let (_, rev_bumped) = dispatcher
        .dispatch_tool(
            "scene.resize_room",
            &json!({"width_m": 4.5, "depth_m": 4.5, "expected_state_rev": rev_stage3}),
            Some(rev_stage3),
            None,
        )
        .unwrap();
    // Committing after a real scene mutation still returns ConflictStaleRevision...
    let commit_err = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({"tx_id": tx_id3, "commit": true, "expected_state_rev": rev_bumped}),
            Some(rev_bumped),
            None,
        )
        .unwrap_err();
    assert!(matches!(commit_err, AgentError::ConflictStaleRevision { .. }));
    // ...but discarding via control bus or UI editor succeeds cleanly.
    let (discarded, _) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({"tx_id": tx_id3, "commit": false, "expected_state_rev": rev_bumped}),
            Some(rev_bumped),
            None,
        )
        .unwrap();
    assert_eq!(discarded["status"], "discarded");
    assert!(bus.scene.lock().unwrap().export_for_ui().candidate.is_none());
}

#[test]
fn release_blocker_and_probe_regressions() {
    use dorobot_studio_core::api::{
        aisle::{Action as AisleAction, Workbench},
        dora_factory, native_batch, skill_registry, trial_revision,
    };
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("aisle");
    fs::create_dir_all(&root).unwrap();

    // -------------------------------------------------------------------------
    // P1 #1: Verified Dora controller fails batch preflight & batch execution upfront
    //        rather than passing preflight and crashing on missing `joint`.
    // -------------------------------------------------------------------------
    let dora_dir = root.join("dora-prepared");
    fs::create_dir_all(&dora_dir).unwrap();
    let dora_ctrl = dora_dir.join("controller.json");
    fs::write(
        &dora_ctrl,
        serde_json::to_vec_pretty(&json!({
            "robot": "Nano",
            "kind": "dora-skill",
            "task": "Verified Dora skill",
            "spec_skill": {"package": {"kind": "dora-skill", "scenario_id": "pick_cube"}}
        }))
        .unwrap(),
    )
    .unwrap();
    let mut wb = Workbench::with_root(root.clone());
    wb.prepared = Some(dora_ctrl.clone());
    let bus = Arc::new(StudioControlBus::new(root.clone()));
    bus.run.lock().unwrap().sync_workbench(&wb, true);
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);
    let (run_state, _) = dispatcher
        .dispatch_tool("run.get_state", &json!({}), None, None)
        .unwrap();
    assert_eq!(run_state["controller_ready"], true);
    assert_eq!(run_state["batch_ready"], false);
    assert_eq!(run_state["preflight_checks"][2]["passed"], false);
    assert_eq!(run_state["preflight_checks"][3]["check"], "batch_controller_supported");
    assert_eq!(run_state["preflight_checks"][3]["passed"], false);
    assert!(dispatcher
        .dispatch_tool("run.preview_batch_layouts", &json!({}), None, None)
        .is_err());
    let start_err = dispatcher
        .dispatch_tool("run.start_batch", &json!({"trial_count": 1}), None, None)
        .unwrap_err()
        .to_string();
    assert!(
        start_err.contains("Dora"),
        "expected Dora batch rejection message, got: {start_err}"
    );
    assert!(
        !start_err.contains("joint"),
        "must reject before deserializing joint field: {start_err}"
    );

    // -------------------------------------------------------------------------
    // P1 #2: Engine-specific arena health probing prevents launching Nexus for MuJoCo
    //        or accepting a Nexus server on a MuJoCo endpoint (and vice versa).
    // -------------------------------------------------------------------------
    let serve_once = |body: &'static str| -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });
        format!("http://127.0.0.1:{}", addr.port())
    };
    let nexus_url = serve_once(r#"{"ok":true,"backend":"metal","robot":"Adora Nano","tick":1}"#);
    assert!(dora_factory::probe_nexus_arena_health(&nexus_url).is_ok());
    assert!(dora_factory::probe_mujoco_arena_health(&nexus_url).is_err());

    let mujoco_url =
        serve_once(r#"{"ok":true,"engine":"mujoco","backend":"mujoco-3.11","tick":1}"#);
    assert!(dora_factory::probe_mujoco_arena_health(&mujoco_url).is_ok());
    assert!(dora_factory::probe_nexus_arena_health(&mujoco_url).is_err());

    // -------------------------------------------------------------------------
    // P1 #3: Verified L2 frozen skill package without legacy `skill_node.rs` digests cleanly.
    // -------------------------------------------------------------------------
    let l2_pkg = root.join("dora_skill_factory/skills/bimanual_fold_l2");
    fs::create_dir_all(&l2_pkg).unwrap();
    fs::write(
        l2_pkg.join("skill.json"),
        r#"{"scenario_id":"bimanual_fold_l2","architecture":"l2","physics_engine":"mujoco"}"#,
    )
    .unwrap();
    fs::write(
        l2_pkg.join("plan.json"),
        r#"{"schema":"dorobot.l2.plan/1","scenario_id":"bimanual_fold_l2","steps":[]}"#,
    )
    .unwrap();
    fs::write(
        l2_pkg.join("gate_report.json"),
        r#"{"gate_passed":true,"passed_count":3,"trials_requested":3}"#,
    )
    .unwrap();
    assert!(!l2_pkg.join("skill_node.rs").exists());
    let d1 = skill_registry::dora_skill_digest(&l2_pkg).expect("L2 digest without skill_node.rs");
    fs::write(
        l2_pkg.join("plan.json"),
        r#"{"schema":"dorobot.l2.plan/1","scenario_id":"bimanual_fold_l2","steps":[{"op":"wait"}]}"#,
    )
    .unwrap();
    let d2 = skill_registry::dora_skill_digest(&l2_pkg).unwrap();
    assert_ne!(d1, d2, "L2 digest must cover plan.json");

    // -------------------------------------------------------------------------
    // Other #4 & #5 & #6 & #7: Evidence variant selection sync, cube counts (no rad),
    //   seed-only variant recording channels, and unique batch export identity.
    // -------------------------------------------------------------------------
    let parent_batch = root.join("experiments/batch-parent");
    let parent_trial = parent_batch.join("rep-0001");
    fs::create_dir_all(&parent_trial).unwrap();
    let ctrl_json = json!({
        "robot": "Nano",
        "kind": "table-transfer",
        "task": "Place 2 cubes on table",
        "provider": "reference",
        "model_hash": "hash123"
    });
    fs::write(
        parent_batch.join("controller.json"),
        serde_json::to_vec_pretty(&ctrl_json).unwrap(),
    )
    .unwrap();
    let ctrl_sha = dorobot_nexus_native::sha256_file(&parent_batch.join("controller.json")).unwrap();
    let parent_res = json!({
        "robot": "Nano",
        "kind": "table-transfer",
        "task_success": false,
        "placed_count": 1,
        "target_count": 2,
        "measured_delta": 1.0,
        "requested_delta": 2.0,
        "steps": 100,
        "controller_hash": ctrl_sha,
        "video_trace": false
    });
    fs::write(
        parent_trial.join("result.json"),
        serde_json::to_vec_pretty(&parent_res).unwrap(),
    )
    .unwrap();
    let parent_res_sha = dorobot_nexus_native::sha256_file(&parent_trial.join("result.json")).unwrap();
    fs::write(
        parent_trial.join("trajectory.json"),
        r#"[{"step":0,"time_s":0.0,"cubes_placed":0},{"step":1,"time_s":0.05,"cubes_placed":1}]"#,
    )
    .unwrap();
    fs::write(
        parent_trial.join("recording.json"),
        r#"{"joints":["left_j2_pitch"],"dt_s":0.05,"samples":[{"step":0,"state":[0.0],"action":[0.1]},{"step":1,"state":[0.05],"action":[0.1]}]}"#,
    )
    .unwrap();
    // Parent configuration has recording enabled AND stale override on rep 1,
    // while the source row itself had BOTH recording channels disabled.
    fs::write(
        parent_batch.join("batch.json"),
        serde_json::to_vec_pretty(&json!({
            "batch_id": "batch-parent",
            "engine": "nexus3d-native",
            "robot": "Nano",
            "fixture": "standard",
            "status": "failed",
            "controller_sha256": ctrl_sha,
            "configuration": {
                "name": "Transfer",
                "repeat_count": 1,
                "seed_mode": "explicit",
                "seeds": [11],
                "record_cameras": false,
                "recording": {"robot_trace": true, "agent_history": true},
                "overrides": {"1": {"robot_trace": true, "agent_history": true}}
            },
            "repetitions": [{
                "run_id": "rep-0001",
                "index": 1,
                "seed": 11,
                "status": "failed",
                "task_success": false,
                "controller_sha256": ctrl_sha,
                "recording": {"robot_trace": false, "agent_history": false},
                "outcome": {"passed": false, "result_sha256": parent_res_sha}
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    // Other #6: Seed-only variant must preserve disabled recording channels!
    let var_doc = trial_revision::save_variant(
        &parent_batch,
        "rep-0001",
        &json!({"name": "Seed 27", "seed": 27}),
    )
    .unwrap();
    assert_eq!(var_doc["configuration"]["recording"]["robot_trace"], false);
    assert_eq!(var_doc["configuration"]["recording"]["agent_history"], false);
    assert!(var_doc["configuration"].get("overrides").is_none());
    let (derived_dir, _, _, derived_runs) = trial_revision::create_derived_batch(
        &parent_batch,
        "rep-0001",
        var_doc["id"].as_str(),
    )
    .unwrap();
    let derived_batch_doc: Value =
        serde_json::from_slice(&fs::read(derived_dir.join("batch.json")).unwrap()).unwrap();
    assert_eq!(
        derived_batch_doc["repetitions"][0]["recording"]["robot_trace"],
        false
    );
    assert_eq!(
        derived_batch_doc["repetitions"][0]["recording"]["agent_history"],
        false
    );
    assert_eq!(derived_batch_doc["configuration"]["record_cameras"], false);

    // Populate passing result for the derived variant trial.
    let derived_batch_id = derived_dir.file_name().unwrap().to_string_lossy().into_owned();
    let derived_run_id = derived_runs[0].0.clone();
    let derived_trial = derived_dir.join("trials").join(&derived_run_id);
    let derived_res = json!({
        "robot": "Nano",
        "kind": "table-transfer",
        "task_success": true,
        "placed_count": 2,
        "target_count": 2,
        "measured_delta": 2.0,
        "requested_delta": 2.0,
        "steps": 110,
        "controller_hash": ctrl_sha
    });
    fs::write(
        derived_trial.join("result.json"),
        serde_json::to_vec_pretty(&derived_res).unwrap(),
    )
    .unwrap();
    let derived_res_sha =
        dorobot_nexus_native::sha256_file(&derived_trial.join("result.json")).unwrap();
    let mut updated_derived = derived_batch_doc.clone();
    updated_derived["status"] = json!("completed");
    updated_derived["repetitions"][0]["status"] = json!("completed");
    updated_derived["repetitions"][0]["task_success"] = json!(true);
    updated_derived["repetitions"][0]["outcome"] =
        json!({"passed": true, "result_sha256": derived_res_sha});
    fs::write(
        derived_dir.join("batch.json"),
        serde_json::to_vec_pretty(&updated_derived).unwrap(),
    )
    .unwrap();
    fs::write(
        derived_trial.join("manifest.json"),
        serde_json::to_vec_pretty(&updated_derived["repetitions"][0]).unwrap(),
    )
    .unwrap();

    // Other #4: Evidence inspects the passing variant -> requests Workbench selection ->
    //           Workbench switches from failed parent to passing variant, and sync_workbench keeps it.
    wb.dispatch(AisleAction::SelectTrialPath(parent_trial.clone()));
    assert_eq!(wb.evidence["task_success"], false);
    let variant_trial_id = format!("{derived_batch_id}:{derived_run_id}");
    let (inspected, _) = dispatcher
        .dispatch_tool(
            "evidence.inspect_trial",
            &json!({"trial_id": variant_trial_id}),
            None,
            None,
        )
        .unwrap();
    assert_eq!(inspected["trial"]["verdict"], "passed");
    let requested_dir = bus
        .evidence
        .lock()
        .unwrap()
        .take_requested_trial_dir(&wb)
        .expect("inspect_trial must request UI Workbench selection");
    assert_eq!(
        fs::canonicalize(&requested_dir).unwrap(),
        fs::canonicalize(&derived_trial).unwrap()
    );
    wb.dispatch(AisleAction::SelectTrialPath(requested_dir));
    assert_eq!(wb.evidence["task_success"], true);
    bus.evidence.lock().unwrap().sync_workbench(&wb);
    let (ev_state, _) = dispatcher
        .dispatch_tool("evidence.get_state", &json!({}), None, None)
        .unwrap();
    assert_eq!(ev_state["selected_trial_id"], variant_trial_id);

    // Other #5: Comparing table-transfer trials reports delta_placed_cubes and leaves
    //           delta_measured_rad null (never treating cube counts as radians).
    let (cmp, _) = dispatcher
        .dispatch_tool(
            "evidence.compare_trials",
            &json!({
                "parent_id": "batch-parent:rep-0001",
                "variant_id": variant_trial_id
            }),
            None,
            None,
        )
        .unwrap();
    assert_eq!(cmp["delta_placed_cubes"], 1);
    assert!(cmp["delta_measured_rad"].is_null());

    // Other #7: evidence.export_episode preserves unique batch identity in export metadata.
    let (exp_out, _) = dispatcher
        .dispatch_tool(
            "evidence.export_episode",
            &json!({"trial_id": "batch-parent:rep-0001"}),
            None,
            None,
        )
        .unwrap();
    let exp_dir = PathBuf::from(exp_out["path"].as_str().unwrap());
    let aisle_meta: Value =
        serde_json::from_slice(&fs::read(exp_dir.join("meta/aisle.json")).unwrap()).unwrap();
    assert_eq!(aisle_meta["trial"], "batch-parent:rep-0001");
    assert_eq!(aisle_meta["batch_id"], "batch-parent");
    assert_eq!(aisle_meta["run_id"], "rep-0001");

    // Sanity-check native_batch controller validator accepts valid recipes and rejects bad ones.
    let good_transfer = root.join("good-transfer.json");
    fs::write(
        &good_transfer,
        r#"{"robot":"Nano","kind":"table-transfer"}"#,
    )
    .unwrap();
    assert!(native_batch::validate_controller(&good_transfer).is_ok());
    let missing_joint = root.join("bad-joint.json");
    fs::write(&missing_joint, r#"{"robot":"Nano","kind":"joint-inspection"}"#).unwrap();
    assert!(native_batch::validate_controller(&missing_joint).is_err());
}

#[test]
fn ui_selection_sync_preserves_state_rev_undo_stack_and_staged_preview() {
    let tmp = tempfile::tempdir().unwrap();
    let bus = Arc::new(StudioControlBus::new(tmp.path().join("aisle")));
    let dispatcher =
        StudioControlBus::build_dispatcher(Arc::clone(&bus), AgentPolicy::PreviewFirst);

    let (_, mut rev) = dispatcher
        .dispatch_tool("scene.get_state", &json!({}), None, None)
        .unwrap();
    let (_, next_rev) = dispatcher
        .dispatch_tool(
            "scene.create_asset",
            &json!({
                "name": "Bench cube",
                "shape": "box",
                "dimensions_m": [0.06, 0.06, 0.06],
                "appearance": "red",
                "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                "expected_state_rev": rev
            }),
            Some(rev),
            None,
        )
        .unwrap();
    rev = next_rev;

    let (staged, next_rev) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "instruction": "Add bench cube",
                "ops": [{ "op": "add", "asset": "Bench cube", "name": "Bench cube", "position_m": [0.4, 0.0, 0.0] }],
                "expected_state_rev": rev
            }),
            Some(rev),
            None,
        )
        .unwrap();
    rev = next_rev;
    let tx_id = staged["tx_id"].as_str().unwrap().to_owned();
    let (_, next_rev) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({ "tx_id": tx_id, "commit": true, "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .unwrap();
    rev = next_rev;

    // Simulate SceneEditorPane::sync auto-selecting the first object after applying the export.
    let export = bus.scene.lock().unwrap().export_for_ui();
    assert_eq!(export.selected_id, None);
    let first_id = export.scene.instances[0].id.clone();
    let synced_rev = bus
        .scene
        .lock()
        .unwrap()
        .sync_from_ui(
            Some(rev),
            export.scene.clone(),
            export.pinned.clone(),
            export.catalog.clone(),
            Some(first_id.clone()),
        )
        .expect("selection-only sync succeeds");

    // Selection is reflected in selection_brief, while state_rev stays unchanged for CAS.
    assert_eq!(synced_rev, rev);
    assert_eq!(
        bus.scene
            .lock()
            .unwrap()
            .selection_brief()
            .selected
            .map(|s| s.name),
        Some("Bench cube".to_owned())
    );

    // Immediate MCP undo with the same expected_state_rev succeeds and actually undoes the add
    // (no duplicate no-op undo frame was pushed by the selection-only UI sync).
    let (undone, rev_after_undo) = dispatcher
        .dispatch_tool(
            "scene.undo",
            &json!({ "expected_state_rev": rev }),
            Some(rev),
            None,
        )
        .unwrap();
    assert_eq!(undone["instance_count"], 0);
    assert_eq!(rev_after_undo, rev + 1);

    // Redo restores the object and a staged preview survives a subsequent selection-only UI sync.
    let (_, rev_after_redo) = dispatcher
        .dispatch_tool(
            "scene.redo",
            &json!({ "expected_state_rev": rev_after_undo }),
            Some(rev_after_undo),
            None,
        )
        .unwrap();
    let (staged2, rev_staged) = dispatcher
        .dispatch_tool(
            "scene.patch",
            &json!({
                "instruction": "Shift bench cube",
                "ops": [{ "op": "translate", "target": "Bench cube", "delta_m": [0.1, 0.0, 0.0] }],
                "expected_state_rev": rev_after_redo
            }),
            Some(rev_after_redo),
            None,
        )
        .unwrap();
    let tx2 = staged2["tx_id"].as_str().unwrap().to_owned();
    let export2 = bus.scene.lock().unwrap().export_for_ui();
    let synced_rev2 = bus
        .scene
        .lock()
        .unwrap()
        .sync_from_ui(
            Some(rev_staged),
            export2.scene,
            export2.pinned,
            export2.catalog,
            Some(first_id),
        )
        .expect("selection sync during preview");
    assert_eq!(synced_rev2, rev_staged);
    let (committed2, _) = dispatcher
        .dispatch_tool(
            "scene.resolve_preview",
            &json!({ "tx_id": tx2, "commit": true, "expected_state_rev": rev_staged }),
            Some(rev_staged),
            None,
        )
        .unwrap();
    assert_eq!(committed2["status"], "applied");
}
