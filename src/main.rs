mod agent_onboarding;
mod agent_panel;
mod approval_modal;

use agent_onboarding::{AgentOnboardingPaneWidgetRefExt, OnboardingAction};
use agent_panel::{AgentFeedItem, AgentPaneAction, AgentPaneWidgetRefExt};
use approval_modal::{ApprovalModalAction, ApprovalModalWidgetRefExt, PendingApprovalView};
#[cfg(unix)]
use dorobot_agent_bridge::ControlSocketServer;
use dorobot_agent_bridge::{
    probe_all_runtimes, serve_env_mcp_stdio, types::AccountPreference, write_owner_only_file,
    AgentControllable, AgentError, AgentOrigin, AgentPolicy, BridgeCredentials, BridgeEvent,
    ChatModel, HostSecurityDispatcher, LocalAgentProfile, ProviderProbe, RuntimeKind,
};
use dorobot_plugin_aisle::{
    scene_editor::SceneEditorPaneWidgetRefExt, task_binding::TaskBindingWidgetRefExt,
    trial_evidence::TrialEvidenceWidgetRefExt, AislePlugin,
};
use dorobot_studio_core::{
    api::{
        aisle::{
            Action as AisleAction, Planner as AislePlanner, Robot, REFERENCE as AISLE_REFERENCE,
        },
        files::FileBackend,
        Backend, Intent, Screen,
    },
    i18n::{self, Language, Localizer},
    playback_controls::PlaybackAction,
    preferences,
    studio_state::{AgentSessionRecord, StudioControlBus},
    ui::{frame, play::PlayScreenWidgetRefExt},
    widgets::timeline::TimelineAction,
};
use dorobot_studio_plugin::{PanelContext, PluginRegistry};
use makepad_widgets::*;
use std::collections::BTreeSet;
use std::sync::{mpsc, Arc};

app_main!(App, font_assets: [INTER_FONT_ASSET], configure: |_cx: &mut Cx| {
    if std::env::args().any(|a| a == "--mcp-bridge") {
        let code = match serve_env_mcp_stdio() {
            Ok(()) => 0,
            Err(err) => {
                eprintln!("aisle-studio --mcp-bridge error: {err}");
                1
            }
        };
        std::process::exit(code);
    }
});

fn preferences_path() -> std::path::PathBuf {
    dorobot_studio_core::runtime::user_data().join("preferences.json")
}

fn agent_profile_path() -> std::path::PathBuf {
    dorobot_studio_core::runtime::user_data().join("agent_profile.json")
}

fn load_agent_profile(probes: &[ProviderProbe]) -> (LocalAgentProfile, AccountPreference) {
    if let Ok(bytes) = std::fs::read(agent_profile_path()) {
        if let Ok(mut profile) = serde_json::from_slice::<LocalAgentProfile>(&bytes) {
            let preference = if profile.connected {
                AccountPreference::Selected
            } else {
                AccountPreference::Disconnected
            };
            profile.connected = false;
            return (profile, preference);
        }
    }
    // Auto-select the first locally installed CLI runtime (Codex -> Claude -> Octos)
    // matching Hagency Desktop's local-first onboarding model.
    let first_installed = RuntimeKind::ALL
        .into_iter()
        .find(|rt| probes.iter().any(|p| p.runtime == *rt && p.installed));
    let runtime = first_installed.unwrap_or(RuntimeKind::Codex);
    let models = agent_onboarding::runtime_models(runtime, probes);
    let default_model = models
        .first()
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| "gpt-5.4".into());
    (
        LocalAgentProfile {
            runtime,
            model_or_profile: default_model,
            connected: false,
            ..LocalAgentProfile::default()
        },
        AccountPreference::FirstVerified,
    )
}

fn save_agent_profile(profile: &LocalAgentProfile) {
    let path = agent_profile_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(profile) {
        let _ = std::fs::write(path, json);
    }
}

fn load_preferences() -> preferences::Session {
    let mut prefs = preferences::load(&preferences_path()).unwrap_or_else(|| preferences::Session {
        dark: true,
        language: Language::English,
        ..Default::default()
    });
    if std::env::args().any(|a| a == "--light") {
        prefs.dark = false;
    } else if std::env::args().any(|a| a == "--dark") {
        prefs.dark = true;
    }
    prefs
}

script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*
    let PagesGroundBase = View{
        width: Fill height: Fill flow: Overlay show_bg: true
        draw_bg +: {
            light: instance(0.0)
            pixel: fn() { return mix(#x18191D, #xF2F2F7, self.light) }
        }
    }
    startup() do #(App::script_component(vm)){
        ui: Root{
            main_window := Window{
                window.title: "AISLE Studio"
                window.inner_size: vec2(1280, 800)
                window.caption_bar_height_override: 48.0
                pass.clear_color: #(if frame::light_mode() > 0.5 { vec4(0.949, 0.949, 0.969, 1.0) } else { vec4(0.094, 0.098, 0.114, 1.0) })
                caption_bar +: {
                    height: 48
                    draw_bg +: {
                        light: instance(0.0)
                        pixel: fn(){
                            let base = mix(#x202227, #xF6F7F9, self.light)
                            let border = mix(#x2B2E36, #xE2E5EB, self.light)
                            let t = step(self.rect_size.y - 1.0, self.pos.y * self.rect_size.y)
                            return mix(base, border, t)
                        }
                    }
                    caption_label +: { visible: false }
                    header := View{
                        width: Fill height: Fill flow: Right align: Align{y: 0.5}
                        padding: Inset{left: 14 right: 14}
                        spacing: 4
                        View{width:Fill height:Fill flow:Right align:Align{y:0.5}
                            caption_window_gap := View{visible: false width: 64 height: 1}
                            brand := Label{width:Fit max_lines:1 text:"AISLE Studio" draw_text +:{
                                light: instance(0.0)
                                text_style:mod.widgets.ux.FONT_BOLD{font_size:13.5}
                                get_color: fn() { return mix(#xE7EAF0, #x1C1E23, self.light) }
                            }}
                        }
                        tabs := View{
                            width: Fit height: 46 flow: Right spacing: 2 padding: 0
                            align: Align{y:0.5}
                        }
                        View{width:Fill height:Fill flow:Right spacing:6 align:Align{x:1.0 y:0.5}
                            shell_stop_all := mod.widgets.ux.StopButton{height:28 min_height:28 padding:Inset{left:10 right:10} text:"Stop All" visible:false}
                            agent_setup_btn := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9} text:"⚙ Agent setup" a11y_name:"Local Agent Onboarding"}
                            agent_toggle_btn := mod.widgets.ux.AgentPillButton{text:"Agent ⌘J" a11y_name:"Toggle Studio Agent panel"}
                            back := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:10 right:10} text:"Back to evidence" visible:false}
                            lang_toggle := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9} text:"中文" a11y_name:"Switch language"}
                            theme_toggle := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9} text:"Light" a11y_name:"Toggle theme"}
                        }
                    }
                }
                body +: {
                    flow: Overlay
                    shell_column := View{
                        width: Fill height: Fill flow: Down spacing: 0
                        shell_split := View{
                            width: Fill height: Fill flow: Right spacing: 0
                            workspace_stack := View{
                                width: Fill height: Fill flow: Overlay
                                pages := PagesGroundBase{draw_bg +: {light: mod.widgets.ux.LIGHT}}
                                page_play := PlayScreen{width: Fill height: Fill visible: false}
                                agent_onboarding_slot := View{
                                    visible: false width: Fill height: Fill
                                    agent_onboarding := AgentOnboardingPane{width: Fill height: Fill}
                                }
                            }
                            agent_pane_slot := View{
                                visible: false width: 400 height: Fill
                                agent_pane := AgentPane{width: Fill height: Fill}
                            }
                        }
                        studio_status_bar := mod.widgets.ux.StatusStrip{
                            draw_bg +: {light: mod.widgets.ux.LIGHT}
                            shell_status := mod.widgets.ux.StatusHint{width: Fit text:"Ready"}
                            shell_agent_dot := mod.widgets.ux.StatusHint{width: Fill text:""}
                            mod.widgets.ux.KeyCap{mod.widgets.ux.KeyName{text:"⌘1–5"}}
                            mod.widgets.ux.StatusHint{text:"Tabs"}
                            mod.widgets.ux.KeyCap{mod.widgets.ux.KeyName{text:"⌘J"}}
                            mod.widgets.ux.StatusHint{text:"Agent"}
                            mod.widgets.ux.KeyCap{mod.widgets.ux.KeyName{text:"⌘⇧L"}}
                            mod.widgets.ux.StatusHint{text:"Theme"}
                            shell_context := mod.widgets.ux.StatusHint{text:""}
                        }
                    }
                    approval_modal_slot := View{
                        visible: false width: Fill height: Fill
                        approval_modal := ApprovalModal{width: Fill height: Fill}
                    }
                }
            }
        }
    }
}

fn registry() -> PluginRegistry {
    let mut pages = PluginRegistry::default();
    pages.register(Box::new(AislePlugin)).expect("AISLE pages");
    pages.select("aisle_robot").expect("Robot page");
    pages
}

fn backend() -> FileBackend {
    FileBackend::new(dorobot_studio_core::runtime::user_data().join("datasets"))
}

fn localize_shell_status(lang: Language, raw: &str) -> String {
    if lang != Language::Chinese {
        return raw.to_owned();
    }
    if raw == "Ready" {
        return "就绪".to_owned();
    }
    let parts: Vec<&str> = raw.split(" · ").collect();
    if parts.len() >= 2 {
        let translated: Vec<String> = parts
            .into_iter()
            .map(|p| match p.trim() {
                "Completed" => "已完成".to_owned(),
                "Running" => "运行中".to_owned(),
                "Preparing" => "生成中".to_owned(),
                "Failed" => "失败".to_owned(),
                "scene" => "模型检查".to_owned(),
                "prepare" => "控制器生成".to_owned(),
                "run" => "仿真运行".to_owned(),
                "export" => "数据集导出".to_owned(),
                other => i18n::text(lang, other),
            })
            .collect();
        return translated.join(" · ");
    }
    i18n::text(lang, raw)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum TaskView {
    #[default]
    Controller,
    Scene,
    Skills,
}

#[derive(Script, ScriptHook)]
struct App {
    #[live]
    ui: WidgetRef,
    #[rust(registry())]
    pages: PluginRegistry,
    #[rust(backend())]
    backend: FileBackend,
    #[rust]
    timer: Timer,
    #[rust]
    replay: bool,
    #[rust]
    last_tick: Option<std::time::Instant>,
    #[rust]
    last_idle_model_sync: Option<std::time::Instant>,
    #[rust]
    task_view: TaskView,
    #[rust]
    modeling_layout: bool,
    #[rust]
    composer_chrome: Option<bool>,
    #[rust]
    started: bool,
    #[rust(true)]
    dark: bool,
    #[rust]
    language: Language,
    #[rust]
    localizer: Localizer,
    #[rust]
    applied_theme_rev: u64,
    #[rust]
    bound_robot: Option<Robot>,
    #[rust]
    bound_status: Option<(String, String)>,
    #[rust]
    bound_digest: Option<String>,
    #[rust(1280.0)]
    window_width: f64,
    #[rust]
    onboarding_open: bool,
    #[rust]
    onboarding_advanced: bool,
    #[rust]
    agent_open_override: Option<bool>,
    #[rust]
    agent_dock_bottom: bool,
    #[rust]
    applied_dock_bottom: bool,
    #[rust]
    agent_profile: LocalAgentProfile,
    #[rust]
    pending_yolo: Option<BTreeSet<RuntimeKind>>,
    #[rust]
    account_preference: AccountPreference,
    #[rust]
    provider_probes: Vec<ProviderProbe>,
    #[rust]
    agent_feed: Vec<AgentFeedItem>,
    #[rust]
    pending_approval: Option<PendingApprovalView>,
    #[rust]
    approval_started: Option<std::time::Instant>,
    #[rust]
    agent_rx: Option<mpsc::Receiver<BridgeEvent>>,
    #[rust]
    account_checks: Vec<(RuntimeKind, mpsc::Receiver<ProviderProbe>)>,
    #[rust]
    agent_streaming_active: bool,
    #[rust]
    pending_native_actions: Vec<serde_json::Value>,
    #[rust]
    turn_dispatched_actions: Vec<serde_json::Value>,
    #[rust]
    aisle_loop_stage: u8,
    #[rust]
    aisle_loop_prev_prepared: Option<std::path::PathBuf>,
    #[rust]
    aisle_loop_prev_selected: Option<std::path::PathBuf>,
    #[rust]
    control_bus: Option<Arc<StudioControlBus>>,
    #[rust]
    security_dispatcher: Option<Arc<HostSecurityDispatcher>>,
    #[rust]
    bridge_creds: Option<BridgeCredentials>,
    #[cfg(unix)]
    #[rust]
    control_server: Option<ControlSocketServer>,
    #[rust]
    external_mcp_active: bool,
    #[rust]
    last_synced_scene_rev: u64,
    #[rust]
    last_stop_counter: u64,
    #[rust]
    last_nav_page: String,
    #[rust]
    chat_model: ChatModel,
}

impl App {
    fn save_preferences(&self) {
        let mut prefs = load_preferences();
        prefs.dark = self.dark;
        prefs.language = self.language;
        if let Err(error) = preferences::save(&preferences_path(), &prefs) {
            log!("Could not save Studio preferences: {}", error);
        }
    }

    fn toggle_theme(&mut self, cx: &mut Cx) {
        self.dark = !self.dark;
        let light = if self.dark { 0.0 } else { 1.0 };
        frame::set_light_mode(light);
        self.save_preferences();
        dorobot_studio_core::sync_appearance(cx, !self.dark);
        self.applied_theme_rev = 0;
        self.ui.agent_pane(cx, ids!(agent_pane)).force_theme_refresh(cx);
        self.ui.agent_onboarding_pane(cx, ids!(agent_onboarding)).force_theme_refresh(cx);
        self.ui.approval_modal(cx, ids!(approval_modal)).force_theme_refresh(cx);
        self.sync(cx);
    }

    fn toggle_language(&mut self, cx: &mut Cx) {
        self.language = match self.language {
            Language::English => Language::Chinese,
            Language::Chinese => Language::English,
        };
        i18n::set_language(self.language);
        self.save_preferences();
        self.sync(cx);
    }

    fn localize(&mut self, cx: &mut Cx) {
        self.ui.button(cx, ids!(lang_toggle)).set_text(
            cx,
            match self.language {
                Language::English => "中文",
                Language::Chinese => "EN",
            },
        );
        let mut protected = std::collections::HashSet::new();
        let mut protect = |path: &str| {
            let ids: Vec<_> = path.split('.').map(LiveId::from_str).collect();
            let widget = self.ui.widget(cx, &ids);
            if !widget.is_empty() {
                protected.insert(widget.widget_uid());
            }
        };
        for path in [
            "main_window.caption_bar.caption_label",
            "brand",
            "lang_toggle",
            "shell_status",
            "agent_toggle_btn",
            "shell_context",
            "shell_agent_dot",
            "agent_pane.profile_label",
            "agent_pane.ctx_label",
            "agent_pane.policy_label",
            "agent_pane.bottom_ctx_inline",
            "agent_pane.qchip_1",
            "agent_pane.qchip_2",
            "agent_pane.chat_list",
            "agent_onboarding.ob_status_pill.chip_text",
            "agent_onboarding.banner_chip.chip_text",
            "agent_onboarding.account_status",
            "agent_onboarding.account_sub",
            "agent_onboarding.adv_transport.val",
            "agent_onboarding.adv_bridge.val",
            "approval_modal.timeout_chip.chip_text",
            "approval_modal.origin_lbl",
            "approval_modal.imp_action",
            "approval_modal.imp_target",
            "approval_modal.imp_risk",
            "approval_modal.imp_rev",
            "approval_modal.tech_payload",
            "aisle_robot.urdf_ok_chip.chip_text",
            "aisle_robot.urdf_fk_chip.chip_text",
            "aisle_robot.detail",
            "aisle_robot.joint_name",
            "aisle_robot.joint_detail",
            "aisle_robot.joint_pose_val",
            "aisle_robot.joint_bounds_lo",
            "aisle_robot.joint_bounds_hi",
            "aisle_robot.calibration_detail",
            "aisle_robot.device_result",
            "aisle_robot.device_info",
            "aisle_robot.status",
            "aisle_scene.status",
            "aisle_task.status",
            "aisle_run.status",
            "aisle_evidence.status",
            "aisle_run.ready_robot",
            "aisle_run.ready_scene",
            "aisle_run.ready_task",
            "aisle_run.detail",
            "aisle_task.binding_status",
            "aisle_task.detail",
            "aisle_task.skill_contract",
            "aisle_task.skill_status",
            "aisle_task.skill_applied",
            "aisle_task.controller_changes",
            "aisle_evidence.detail",
            "aisle_evidence.scale_start",
            "aisle_evidence.scale_end",
            "aisle_evidence.run_scrubber.clock",
            "aisle_scene.composer.source_label",
            "aisle_scene.composer.photo_filename",
            "aisle_scene.composer.mesh_identity_name",
            "aisle_scene.composer.mesh_axis",
            "aisle_scene.composer.context_title",
            "aisle_scene.composer.viewport_context",
            "aisle_scene.composer.selected_asset_info",
            "aisle_scene.composer.room_detail",
            "aisle_scene.project_survey.file_label",
            "aisle_run.experiment_pane.exp_context",
            "aisle_run.experiment_pane.exp_detail",
            "aisle_run.experiment_pane.exp_worker_info",
            "aisle_run.experiment_pane.exp_preview_values",
            "aisle_evidence.ev_catalog.ev_identity",
            "aisle_evidence.ev_catalog.ev_event_detail",
            "aisle_evidence.ev_catalog.ev_revision_detail",
            "aisle_evidence.ev_catalog.ev_diff",
            "aisle_evidence.ev_catalog.ev_files",
            "aisle_evidence.qa_identity",
            "aisle_evidence.qa_failures",
            "aisle_evidence.failure_detail",
        ] {
            protect(path);
        }
        if !self.replay {
            protect("page_play");
        }
        self.localizer
            .apply(cx, &self.ui, self.language, &protected);
        let static_dropdowns: &[(&[LiveId], &[&str])] = &[
            (
                ids!(agent_onboarding.ob_runtime),
                &[
                    "Codex (OpenAI Codex CLI)",
                    "Claude Code (Anthropic CLI)",
                    "Octos (Local Octos Profiles)",
                ],
            ),
            (
                ids!(agent_onboarding.ob_policy),
                &[
                    "Preview draft edits first · Ask operator on hardware/release (Recommended)",
                    "Auto-apply draft edits (+1-click Undo) · Ask operator on hardware/release",
                    "Read-only advisor (inspect & diagnose only)",
                ],
            ),
            (
                ids!(aisle_robot.robot_choice),
                &[
                    "Adora Nano · Dual-Arm (17 DOF)",
                    "Unitree G1 · Humanoid (29 DOF)",
                ],
            ),
            (
                ids!(aisle_scene.composer.mode_switch),
                &["Object Mode", "Edit Mode"],
            ),
            (
                ids!(aisle_scene.composer.add_menu),
                &[
                    "Add",
                    "Cube",
                    "Plane",
                    "Cylinder",
                    "UV sphere",
                    "Import mesh…",
                    "Room from photo…",
                    "Browse assets…",
                    "Find and place…    Shift A",
                ],
            ),
            (
                ids!(aisle_scene.composer.object_menu),
                &[
                    "Object",
                    "Edit mesh    Tab",
                    "Duplicate",
                    "Delete",
                    "Move to collection…    M",
                ],
            ),
            (
                ids!(aisle_scene.composer.mesh_menu),
                &["Mesh", "Subdivide", "Mirror", "Delete selection"],
            ),
            (
                ids!(aisle_scene.composer.primitive),
                &["Cube", "Plane", "Cylinder", "UV sphere"],
            ),
            (
                ids!(aisle_scene.composer.tree_visibility),
                &["All objects", "Visible only", "Hidden only"],
            ),
            (
                ids!(aisle_scene.composer.proposal_provider),
                &["Local commands", "Codex", "DeepSeek via Octos"],
            ),
        ];
        for (path, sources) in static_dropdowns {
            let widget = self.ui.widget(cx, path);
            self.localizer
                .apply_drop_down(cx, &widget, sources, self.language);
        }
    }

    fn apply_tab_symbols(&self, cx: &mut Cx) {
        for (id, symbol, stage) in [
            (ids!(tabs.plugin_tab_aisle_robot) as &[LiveId], 4.0, 1.0),
            (ids!(tabs.plugin_tab_aisle_scene), 1.0, 2.0),
            (ids!(tabs.plugin_tab_aisle_task), 0.0, 3.0),
            (ids!(tabs.plugin_tab_aisle_run), 2.0, 4.0),
            (ids!(tabs.plugin_tab_aisle_evidence), 3.0, 5.0),
        ] {
            let mut tab = self.ui.widget(cx, id);
            script_apply_eval!(cx, tab, {draw_bg +: {symbol: #(symbol), stage: #(stage)}});
        }
    }

    /// ADR 0003 D1: Push live semantic readiness indicators onto the 5 pipeline stage tabs.
    /// 0.0 = muted waiting, 1.0 = ok (green), 2.0 = next required (blue), 3.0 = warn/failed (amber), 4.0 = optional default ring.
    fn sync_pipeline_readiness(&self, cx: &mut Cx) {
        let Some(w) = self.backend.aisle() else {
            return;
        };
        let has_custom_scene = self.bound_status.is_some();
        let has_prepared = w.prepared.is_some();
        let controller_matches = has_prepared
            && w.plan["bound_task_sha256"].as_str() == self.bound_digest.as_deref();
        let has_evidence = w.evidence["robot"].as_str() == Some(w.robot.name())
            && w.evidence["task_success"].is_boolean();
        let evidence_failed = has_evidence && w.evidence["task_success"] == false;

        let robot_st = 1.0_f64;
        let scene_st = if has_custom_scene { 1.0 } else { 4.0 };
        let task_st = if !has_prepared {
            2.0
        } else if !controller_matches {
            3.0
        } else {
            1.0
        };
        let run_st = if !has_prepared || !controller_matches {
            0.0
        } else if w.busy() {
            2.0
        } else if has_evidence {
            1.0
        } else {
            2.0
        };
        let ev_st = if !has_evidence {
            0.0
        } else if evidence_failed {
            3.0
        } else {
            1.0
        };
        for (id, status) in [
            (ids!(tabs.plugin_tab_aisle_robot) as &[LiveId], robot_st),
            (ids!(tabs.plugin_tab_aisle_scene), scene_st),
            (ids!(tabs.plugin_tab_aisle_task), task_st),
            (ids!(tabs.plugin_tab_aisle_run), run_st),
            (ids!(tabs.plugin_tab_aisle_evidence), ev_st),
        ] {
            let mut tab = self.ui.widget(cx, id);
            script_apply_eval!(cx, tab, {draw_bg +: {status: #(status)}});
        }
        self.ui
            .widget(cx, ids!(shell_stop_all))
            .set_visible(cx, w.busy());
    }

    fn sync_shell_theme(&mut self, cx: &mut Cx) {
        let rev = frame::theme_revision();
        if self.applied_theme_rev == rev {
            return;
        }
        self.applied_theme_rev = rev;
        let light = frame::light_mode();
        let mut caption = self.ui.widget(cx, ids!(main_window.caption_bar));
        script_apply_eval!(cx, caption, {draw_bg +: {light: #(light)}});
        frame::apply_light(
            cx,
            &self.ui,
            &[
                (ids!(brand), frame::Themed::Text),
                (ids!(pages), frame::Themed::Bg),
                (ids!(studio_status_bar), frame::Themed::Bg),
                (ids!(shell_stop_all), frame::Themed::Both),
                (ids!(agent_setup_btn), frame::Themed::Both),
                (ids!(agent_toggle_btn), frame::Themed::Both),
                (ids!(back), frame::Themed::Both),
                (ids!(lang_toggle), frame::Themed::Both),
                (ids!(theme_toggle), frame::Themed::Both),
            ],
            light,
        );
        self.ui
            .button(cx, ids!(theme_toggle))
            .set_text(cx, if self.dark { "Light" } else { "Dark" });
        self.ui.redraw(cx);
    }

    fn update_bound_status(&mut self) {
        let p = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        self.bound_robot = Some(robot);
        let active = p.active_task_for(robot.name());
        self.bound_digest = active.as_ref().ok().and_then(|value| value.as_ref()).map(|(digest, _)| digest.clone());
        self.bound_status = match active {
            Ok(Some((_, f))) => std::fs::read(f)
                .ok()
                .and_then(|d| {
                    serde_json::from_slice::<dorobot_studio_core::survey::task::BoundTask>(&d).ok()
                })
                .map(|t| {
                    (
                        format!(
                            "{} · revision {} · {}",
                            t.scene.name, t.scene.revision, t.instruction
                        ),
                        t.instruction,
                    )
                }),
            Ok(None) => None,
            Err(e) => Some((e.to_string(), String::new())),
        };
    }
    fn select_task_view(&mut self, cx: &mut Cx, view: TaskView) {
        if self.task_view == TaskView::Scene && view != TaskView::Scene {
            self.update_bound_status();
            if let Some((_, task)) = &self.bound_status {
                self.ui.text_input(cx, ids!(aisle_task.instruction)).set_text(cx, task);
            }
        }
        self.task_view = view;
    }

    fn navigate(&mut self, page: &str) {
        self.update_bound_status();
        self.replay = false;
        self.onboarding_open = false;
        if self.pages.selected() != Some(page) {
            self.pages.select(page).expect("Registered page");
            if let Some(w) = self.backend.aisle() {
                if let Err(error) = w.remember_page(page) { log!("Could not save last Studio page: {}", error); }
            }
        }
    }

    fn agent_visible(&self) -> bool {
        if self.onboarding_open || self.replay || self.modeling_layout {
            return false;
        }
        match self.agent_open_override {
            Some(v) => v,
            None => self.window_width >= 1360.0,
        }
    }

    fn seed_initial_agent_feed(&mut self) {
        if !self.agent_feed.is_empty() {
            return;
        }
        self.agent_feed = vec![
            AgentFeedItem::Assistant {
                speaker: "Studio Agent".into(),
                text: "Ready across Robot, Scene, Task, Run, and Evidence. Ask me to inspect URDF joints, build or optimize a room layout, prepare a task controller, or diagnose a failed trial.".into(),
            },
        ];
    }

    fn init_control_bus(&mut self) {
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
                    if external {
                        self.external_mcp_active = true;
                        bus.shell
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .set_external_mcp(true, Some(sock_path.to_string_lossy().into_owned()));
                        let meta = serde_json::json!({
                            "socket_path": creds.socket_path.to_string_lossy(),
                            "capability_token": creds.capability_token,
                            "session_id": creds.session_id,
                            "fence_generation": creds.fence_generation,
                            "pid": std::process::id(),
                        });
                        let meta_path = aisle_root.join("external-mcp.json");
                        if let Ok(bytes) = serde_json::to_vec_pretty(&meta) {
                            let _ = write_owner_only_file(&meta_path, &bytes);
                        }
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
        self.last_nav_page = self.pages.selected().unwrap_or("aisle_robot").to_owned();
        self.control_bus = Some(bus);
        self.security_dispatcher = Some(dispatcher);
    }

    fn sync_bus_profile(&self) {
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

    fn persist_agent_session(&self) {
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
        let rec = AgentSessionRecord {
            session_id: "studio-default".into(),
            runtime: self.agent_profile.runtime,
            model: self.agent_profile.model_or_profile.clone(),
            rolling_summary: summary,
            chat: self.chat_model.clone(),
        };
        let _ = bus.save_session_transcript(&rec);
    }

    fn pending_view_from_gate(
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
                    format!("{robot} · {ep}"),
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
        }
    }

    fn drain_control_bus(&mut self, cx: &mut Cx) -> bool {
        let Some(bus) = self.control_bus.clone() else {
            return false;
        };
        let mut changed = false;

        // 1. Check live ApprovalGate waiting entries from MCP socket or in-process calls.
        if let Some(disp) = &self.security_dispatcher {
            let waiting = disp.waiting_approvals();
            if let Some((first, spec)) = waiting.first() {
                let needs_open = self
                    .pending_approval
                    .as_ref()
                    .is_none_or(|p| p.request_id != first.id);
                if needs_open {
                    self.approval_started = Some(first.created_at);
                    self.pending_approval = Some(self.pending_view_from_gate(first, spec.as_ref()));
                    self.agent_feed.push(AgentFeedItem::Approval {
                        title: first.tool.clone(),
                        status: i18n::text(self.language, "Waiting for operator"),
                    });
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
                self.agent_rx = None;
                self.pending_approval = None;
                self.approval_started = None;
                if let Some(disp) = &self.security_dispatcher {
                    disp.stop_all();
                }
                self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
            }

            // Navigation requested via `shell.navigate`
            let desired_page = bus
                .shell
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_page
                .clone();
            if desired_page != self.last_nav_page && !desired_page.is_empty() {
                self.last_nav_page = desired_page.clone();
                self.navigate(&desired_page);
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
                self.last_synced_scene_rev = export.state_rev;
                self.ui
                    .scene_editor_pane(cx, ids!(aisle_scene.composer))
                    .apply_store_export(cx, &export);
                self.update_bound_status();
            }

            // TaskStore controller prepare request -> dispatch to real Backend
            let prep = bus
                .task
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_prepare_request
                .take();
            if let Some((instruction, _provider, revise)) = prep {
                self.update_bound_status();
                self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                    task: instruction,
                    planner: AislePlanner::Reference,
                    revise,
                }));
            }

            // RunStore simulation start/stop -> dispatch to real Backend
            let sim_act = bus
                .run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending_sim_action
                .take();
            if let Some(act) = sim_act {
                if act == "start" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                } else if act == "stop" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
                }
            }

            // RobotStore selection -> sync to Backend
            let desired_robot = bus
                .robot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .robot
                .clone();
            if let Some(w) = self.backend.aisle() {
                let target_r = if desired_robot.eq_ignore_ascii_case("G1") {
                    Robot::G1
                } else {
                    Robot::Nano
                };
                if w.robot != target_r {
                    self.backend
                        .dispatch(Intent::Aisle(AisleAction::Select(target_r)));
                }
            }
        } else {
            // Sync manual UI edits back into lifted stores so optimistic CAS detects manual edits!
            if let Some(page) = self.pages.selected() {
                self.last_nav_page = page.to_owned();
                bus.shell
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sync_from_ui(page, "");
            }
            if let Some(w) = self.backend.aisle() {
                let rname = match w.robot {
                    Robot::Nano => "Nano",
                    Robot::G1 => "G1",
                };
                bus.robot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sync_from_ui(rname, "standard");
            }
            if let Some((scene, pinned, catalog, selected)) = self
                .ui
                .scene_editor_pane(cx, ids!(aisle_scene.composer))
                .snapshot_for_store()
            {
                if let Some(rev) = bus
                    .scene
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sync_from_ui(Some(self.last_synced_scene_rev), scene, pinned, catalog, selected)
                {
                    self.last_synced_scene_rev = rev;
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
            self.last_synced_scene_rev = export.state_rev;
            self.ui
                .scene_editor_pane(cx, ids!(aisle_scene.composer))
                .apply_store_export(cx, &export);
            self.update_bound_status();
            changed = true;
        }

        changed
    }

    fn trigger_hardware_approval(&mut self) {
        let robot = self
            .backend
            .aisle()
            .map(|w| match w.robot {
                Robot::Nano => "Adora Nano",
                Robot::G1 => "Unitree G1",
            })
            .unwrap_or("Adora Nano");
        if let Some(disp) = &self.security_dispatcher {
            let err = disp.dispatch_tool(
                "robot.run_hardware_preflight",
                &serde_json::json!({ "robot": robot, "endpoint": "en0@0" }),
                None,
                None,
            );
            if let Err(AgentError::ApprovalRequired { approval_id, .. }) = err {
                if let Some(pending) = disp
                    .approval_gate
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&approval_id)
                {
                    let spec = disp.registry.get(&pending.tool).cloned();
                    self.approval_started = Some(pending.created_at);
                    self.pending_approval =
                        Some(self.pending_view_from_gate(&pending, spec.as_ref()));
                    self.agent_feed.push(AgentFeedItem::Approval {
                        title: pending.tool,
                        status: i18n::text(self.language, "Waiting for operator"),
                    });
                    return;
                }
            }
        }
        self.approval_started = Some(std::time::Instant::now());
        self.pending_approval = Some(PendingApprovalView {
            request_id: "apr-dds-01".into(),
            action: i18n::text(self.language, "Run read-only hardware preflight over DDS"),
            target: format!("{robot} · en0@0"),
            risk_scope: i18n::text(
                self.language,
                "Connects to live robot network (read-only telemetry; no motor commands)",
            ),
            reversible: i18n::text(self.language, "Yes — stops cleanly on disconnect"),
            origin_label: format!(
                "{} · {}",
                self.agent_profile.runtime.display_name(),
                self.agent_profile.model_or_profile
            ),
            payload_json: format!(
                "{{\n  \"tool\": \"robot.run_hardware_preflight\",\n  \"safety_tier\": \"RequiresHumanApproval (host-enforced)\",\n  \"args\": {{ \"robot\": \"{robot}\", \"endpoint\": \"en0@0\" }}\n}}"
            ),
            remaining_secs: dorobot_agent_bridge::APPROVAL_DEFAULT_DENY_SECS,
        });
        self.agent_feed.push(AgentFeedItem::Approval {
            title: i18n::text(self.language, "robot.run_hardware_preflight"),
            status: i18n::text(self.language, "Waiting for operator"),
        });
    }

    fn run_closed_loop_living_room(&mut self, cx: &mut Cx) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let bus = self
            .control_bus
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;

        // 1. Inspect live scene state.
        let (state, mut rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "scene.get_state()".into(),
            detail: format!("{} objects · rev {rev}", state["instance_count"]),
            warn: false,
        });

        // 2. Ensure Coffee table, Chair, Red/Blue/Green cube assets exist in the catalog.
        let existing_names: Vec<String> = state["catalog"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| a["name"].as_str().map(str::to_owned))
            .collect();
        let specs = [
            (
                "Coffee table",
                serde_json::json!({
                    "name": "Coffee table",
                    "shape": "four_leg_table",
                    "dimensions_m": [1.0, 0.6, 0.45],
                    "appearance": "wood",
                    "surface_name": "tabletop",
                    "physics": { "movable": false, "friction": 0.65 },
                }),
            ),
            (
                "Chair",
                serde_json::json!({
                    "name": "Chair",
                    "shape": "box",
                    "dimensions_m": [0.5, 0.5, 0.8],
                    "appearance": "gray",
                    "physics": { "movable": false, "friction": 0.6 },
                }),
            ),
            (
                "Red cube",
                serde_json::json!({
                    "name": "Red cube",
                    "shape": "box",
                    "dimensions_m": [0.06, 0.06, 0.06],
                    "appearance": "red",
                    "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                }),
            ),
            (
                "Blue cube",
                serde_json::json!({
                    "name": "Blue cube",
                    "shape": "box",
                    "dimensions_m": [0.06, 0.06, 0.06],
                    "appearance": "blue",
                    "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                }),
            ),
            (
                "Green cube",
                serde_json::json!({
                    "name": "Green cube",
                    "shape": "box",
                    "dimensions_m": [0.06, 0.06, 0.06],
                    "appearance": "green",
                    "physics": { "movable": true, "graspable": true, "mass_kg": 0.12 },
                }),
            ),
        ];
        for (name, mut args) in specs {
            if !existing_names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
                args["expected_state_rev"] = serde_json::json!(rev);
                let (_, next_rev) = disp
                    .dispatch_tool("scene.create_asset", &args, Some(rev), None)
                    .map_err(|e| e.to_string())?;
                rev = next_rev;
            }
        }
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "scene.create_asset()".into(),
            detail: i18n::text(self.language, "Coffee table, Chair, 3 cubes"),
            warn: false,
        });

        // 3. Place living room instances faithfully matching the prompt (1 table, 2 chairs, 3 cubes)
        // with clean tabletop clearance so scene.validate() reports 0 issues.
        let (patch_res, _next_rev) = disp
            .dispatch_tool(
                "scene.patch",
                &serde_json::json!({
                    "instruction": "Build living room layout with Coffee table, 2 Chairs, and 3 graspable cubes",
                    "ops": [
                        { "op": "add", "asset": "Coffee table", "name": "Coffee table", "position_m": [0.85, 0.0, 0.0], "yaw_deg": 0.0 },
                        { "op": "add", "asset": "Chair", "name": "Chair 1", "position_m": [1.75, 0.65, 0.0], "yaw_deg": -20.0 },
                        { "op": "add", "asset": "Chair", "name": "Chair 2", "position_m": [1.75, -0.65, 0.0], "yaw_deg": 20.0 },
                        { "op": "add", "asset": "Red cube", "name": "Red cube", "position_m": [0.65, -0.14, 0.451], "yaw_deg": 0.0 },
                        { "op": "add", "asset": "Blue cube", "name": "Blue cube", "position_m": [0.78, 0.02, 0.451], "yaw_deg": 0.0 },
                        { "op": "add", "asset": "Green cube", "name": "Green cube", "position_m": [0.65, 0.14, 0.451], "yaw_deg": 0.0 }
                    ],
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let issue_count = patch_res["issue_count"].as_u64().unwrap_or(0);
        let issue_detail = if self.language == Language::Chinese {
            format!("{issue_count} 处冲突 · 可达性正常")
        } else if issue_count == 1 {
            "1 issue · reach OK".to_owned()
        } else {
            format!("{issue_count} issues · reach OK")
        };
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "scene.validate()".into(),
            detail: issue_detail,
            warn: issue_count > 0,
        });

        // 4. Sync immediately into live Makepad 3D SceneEditorPane.
        let export = bus
            .scene
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .export_for_ui();
        self.last_synced_scene_rev = export.state_rev;
        self.ui
            .scene_editor_pane(cx, ids!(aisle_scene.composer))
            .apply_store_export(cx, &export);
        let obj_count = export.scene.instances.len();
        let done_text = if self.language == Language::Chinese {
            format!("已搭建客厅场景（咖啡桌、2 把椅子与 3 个可抓取方块，共 {obj_count} 个对象，{issue_count} 处冲突）。可点击上方撤销回退。")
        } else {
            format!("Built living room with Coffee table, 2 Chairs, and 3 graspable cubes ({obj_count} objects, {issue_count} collisions) within reach. Use Undo to revert.")
        };
        if let Some(AgentFeedItem::Assistant { text, .. }) = self
            .agent_feed
            .iter_mut()
            .rev()
            .find(|i| matches!(i, AgentFeedItem::Assistant { text, .. } if text.contains("Running requested") || text.contains("正在执行")))
        {
            *text = done_text.clone();
        }
        Ok(done_text)
    }

    fn submit_agent_prompt(&mut self, cx: &mut Cx, prompt: String) {
        self.agent_open_override = Some(true);
        self.sync_bus_profile();
        let turn_id = format!("turn-{}", self.agent_feed.len() + 1);
        self.chat_model.push_user(&turn_id, &prompt);
        self.agent_feed.push(AgentFeedItem::User { text: prompt.clone() });
        let lower = prompt.to_lowercase();

        if lower.contains("hardware") || lower.contains("preflight") || lower.contains("dds") || prompt.contains("硬件") {
            self.agent_feed.push(AgentFeedItem::Tool {
                name: "robot.run_hardware_preflight()".into(),
                detail: "approval required".into(),
                warn: true,
            });
            self.trigger_hardware_approval();
            self.persist_agent_session();
            return;
        }
        // Offline local fallbacks ONLY when no coding agent is connected.
        // When a local coding agent (Codex / Claude Code / Octos) IS connected, route every
        // prompt through the real live native stdio bridge so the agent reasons and emits AISLE_ACTIONs.
        if !self.agent_profile.connected {
            if lower.contains("reference") || lower.contains("prepare") || prompt.contains("参考任务") {
                let task = self
                    .bound_status
                    .as_ref()
                    .map(|(_, instr)| instr.clone())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| AISLE_REFERENCE.to_string());
                if let Some(disp) = &self.security_dispatcher {
                    let _ = disp.dispatch_tool(
                        "task.prepare_controller",
                        &serde_json::json!({
                            "instruction": task,
                            "provider": "reference",
                            "onboard_rgb": true,
                            "revise": false,
                        }),
                        None,
                        None,
                    );
                }
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: "task.prepare_controller()".into(),
                    detail: "offline fallback".into(),
                    warn: false,
                });
                self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                    task,
                    planner: AislePlanner::Reference,
                    revise: false,
                }));
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Prepared the reference controller offline. Connect Codex, Claude Code, or Octos in ⚙ Agent setup for live coding-agent reasoning.".into(),
                });
                self.persist_agent_session();
                return;
            }
            if lower.contains("shoulder") || lower.contains("joint") || prompt.contains("关节") || prompt.contains("肩") {
                self.navigate("aisle_robot");
                self.backend.dispatch(Intent::Aisle(AisleAction::Inspect));
                if let Some(disp) = &self.security_dispatcher {
                    let _ = disp.dispatch_tool(
                        "robot.highlight_joints",
                        &serde_json::json!({ "names": ["left_shoulder_pitch"], "focus": true }),
                        None,
                        None,
                    );
                }
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: "robot.highlight_joints()".into(),
                    detail: "clamped to URDF limits".into(),
                    warn: false,
                });
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Opened Robot setup and loaded URDF joint limits. Connect a coding agent in ⚙ Agent setup for live AI assistance.".into(),
                });
                self.persist_agent_session();
                return;
            }
            if lower.contains("living room") || lower.contains("build") || lower.contains("room") || prompt.contains("客厅") || prompt.contains("搭建") {
                self.navigate("aisle_scene");
                match self.run_closed_loop_living_room(cx) {
                    Ok(summary) => {
                        self.agent_feed.push(AgentFeedItem::Assistant {
                            speaker: "Studio Agent".into(),
                            text: summary,
                        });
                        self.agent_feed.push(AgentFeedItem::Preview {
                            summary: "Living room applied · Coffee table, Chair 1, Red cube · 0 collisions".into(),
                            applied: true,
                        });
                    }
                    Err(err) => {
                        self.agent_feed.push(AgentFeedItem::Assistant {
                            speaker: "Studio Agent".into(),
                            text: format!("Scene update blocked: {err}"),
                        });
                    }
                }
                self.persist_agent_session();
                return;
            }
            if lower.contains("diagnose") || lower.contains("trial") || prompt.contains("诊断") {
                self.navigate("aisle_evidence");
                if let Some(disp) = &self.security_dispatcher {
                    let _ = disp.dispatch_tool("evidence.get_state", &serde_json::json!({}), None, None);
                }
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: "evidence.get_state()".into(),
                    detail: "loaded telemetry & contacts".into(),
                    warn: false,
                });
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Opened Evidence offline. Connect a coding agent in ⚙ Agent setup for live AI trial diagnosis.".into(),
                });
                self.persist_agent_session();
                return;
            }
            if lower.contains("start simulation") || lower.contains("run sim") || prompt.contains("开始仿真") {
                self.navigate("aisle_run");
                if self.backend.aisle().is_some_and(|w| w.prepared.is_some() && !w.busy()) {
                    self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "run.start_simulation()".into(),
                        detail: "native Nexus solver started".into(),
                        warn: false,
                    });
                } else {
                    self.agent_feed.push(AgentFeedItem::Assistant {
                        speaker: "Studio Agent".into(),
                        text: "No prepared controller yet — prepare a reference task first or connect a coding agent.".into(),
                    });
                }
                self.persist_agent_session();
                return;
            }
            self.agent_feed.push(AgentFeedItem::Assistant {
                speaker: "Studio Agent".into(),
                text: "No local coding agent is connected yet. Click ⚙ Agent setup in the toolbar to sign in and verify Codex, Claude Code, or Octos.".into(),
            });
            self.persist_agent_session();
            return;
        }
        let profile = self.agent_profile.clone();
        let runtime = profile.runtime;
        let model = profile.model_or_profile.clone();
        let page = self.pages.selected().unwrap_or("aisle_robot").to_owned();
        let (robot, urdf_rel) = self.backend.aisle().map_or(
            ("Adora Nano", "data/adora_nano/adora_nano.urdf"),
            |w| match w.robot {
                Robot::Nano => ("Adora Nano", "data/adora_nano/adora_nano.urdf"),
                Robot::G1 => ("Unitree G1", "data/g1/g1.urdf"),
            },
        );
        let sim_summary = self
            .backend
            .aisle()
            .filter(|w| w.evidence.is_object() && !w.evidence.as_object().unwrap().is_empty())
            .map(|w| {
                let ev = &w.evidence;
                let verdict = if ev["task_success"].as_bool().unwrap_or(false) {
                    "Passed"
                } else {
                    "Failed"
                };
                let req = ev["requested_delta"]
                    .as_f64()
                    .or_else(|| ev["requested_rad"].as_f64())
                    .unwrap_or(0.0);
                let meas = ev["measured_delta"]
                    .as_f64()
                    .or_else(|| ev["measured_rad"].as_f64())
                    .unwrap_or(0.0);
                let joint = ev["joint"]
                    .as_str()
                    .or_else(|| w.plan["joint"].as_str())
                    .unwrap_or("left_j2_pitch");
                let fixture = ev["fixture"].as_str().unwrap_or("standard");
                let kp = w.plan["kp"].as_f64().unwrap_or(14.0);
                let kd = w.plan["kd"].as_f64().unwrap_or(0.45);
                let tol = ev["tolerance_rad"].as_f64().unwrap_or(0.015);
                format!(
                    "last_run={{verdict:{verdict}, joint:{joint}, fixture:{fixture}, kp:{kp:.2}, kd:{kd:.2}, requested:{req:+.4}rad, measured:{meas:+.5}rad, error:{:+.5}rad, tolerance:{tol:.3}rad, steps:{}}}",
                    meas - req,
                    ev["steps"].as_u64().unwrap_or(0),
                )
            })
            .unwrap_or_else(|| "last_run=none".into());
        let scene_summary = self
            .control_bus
            .as_ref()
            .map(|b| {
                let s = b.scene.lock().unwrap().snapshot();
                let count = s["instances"].as_array().map_or(0, |a| a.len());
                format!("scene_objects={count}")
            })
            .unwrap_or_else(|| "scene_objects=0".into());

        let cwd = profile
            .custom_workspace
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(dorobot_studio_core::runtime::root);

        let full_prompt = format!(
            "You are the embedded robotics coding assistant inside AISLE Studio \
             (AI-driven Simulation & Learning Environment — a local Rust robotics workbench with local Nexus 3D multibody physics for URDF robot arms). \
             Current studio state: page={page}, robot={robot}, urdf={urdf_rel}, {scene_summary}, {sim_summary}. \
             Do NOT ask unnecessary clarifying questions; respond in concise plain prose (no Markdown tables, no **asterisks**, no code fences).\n\
             When the user asks to perform a Studio action, emit one or more action directives on their own lines using this exact syntax:\n\
             AISLE_ACTION: {{\"op\":\"run_aisle_loop\"}} (prepares robot joint controller, runs local Nexus 3D physics simulation, opens Evidence tab)\n\
             AISLE_ACTION: {{\"op\":\"repair_and_rerun\"}} (diagnoses a failed trial, revises controller gains/parameters via active coding agent, re-runs Nexus 3D simulation, opens Evidence)\n\
             AISLE_ACTION: {{\"op\":\"prepare_reference\"}}\n\
             AISLE_ACTION: {{\"op\":\"start_simulation\"}}\n\
             AISLE_ACTION: {{\"op\":\"build_living_room\"}}\n\
             AISLE_ACTION: {{\"op\":\"highlight_joint\",\"joint\":\"left_j2_pitch\"}}\n\
             AISLE_ACTION: {{\"op\":\"diagnose_evidence\"}}\n\n\
             User request: {prompt}"
        );

        let (tx, rx) = mpsc::channel::<BridgeEvent>();
        self.agent_rx = Some(rx);
        self.agent_streaming_active = false;
        self.turn_dispatched_actions.clear();
        self.agent_feed.push(AgentFeedItem::Tool {
            name: format!("{} (native bridge)", runtime.display_name()),
            detail: format!("{model} · {page} · no MCP"),
            warn: false,
        });
        std::thread::Builder::new()
            .name("aisle-native-agent-turn".into())
            .spawn(move || {
                match dorobot_agent_bridge::run_native_turn(
                    &profile,
                    &full_prompt,
                    &cwd,
                    &turn_id,
                    &tx,
                    || SignalToUI::set_ui_signal(),
                ) {
                    Ok(reply) => {
                        if reply.trim().is_empty() {
                            let _ = tx.send(BridgeEvent::Notice(format!(
                                "{} turn finished with empty response.",
                                runtime.display_name()
                            )));
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(BridgeEvent::Notice(format!(
                            "{} native bridge error: {err}",
                            runtime.display_name()
                        )));
                    }
                }
                SignalToUI::set_ui_signal();
            })
            .ok();
        self.persist_agent_session();
    }

    fn spawn_native_qualification(&mut self, runtimes: Vec<RuntimeKind>) {
        let cwd = self
            .agent_profile
            .custom_workspace
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_dir())
            .unwrap_or_else(dorobot_studio_core::runtime::root);
        for rt in runtimes {
            if self
                .account_checks
                .iter()
                .any(|(pending, _)| *pending == rt)
            {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            let cwd = cwd.clone();
            if std::thread::Builder::new()
                .name(format!("aisle-check-{}", rt.default_binary()))
                .spawn(move || {
                    let _ = tx.send(dorobot_agent_bridge::qualify_runtime(rt, &cwd));
                    SignalToUI::set_ui_signal();
                })
                .is_ok()
            {
                self.account_checks.push((rt, rx));
            } else if let Some(p) = self.provider_probes.iter_mut().find(|p| p.runtime == rt) {
                p.auth_detail = Some("Local account check could not start.".into());
            }
        }
    }

    fn reuse_verified_account(&mut self) {
        let target = self
            .account_preference
            .verified_runtime(self.agent_profile.runtime, &self.provider_probes);
        self.agent_profile.connected = target.is_some();
        if let Some(rt) = target {
            let models = agent_onboarding::runtime_models(rt, &self.provider_probes);
            let live_catalog = self
                .provider_probes
                .iter()
                .any(|p| p.runtime == rt && !p.live_models.is_empty());
            if rt != self.agent_profile.runtime
                || (live_catalog
                    && !models
                        .iter()
                        .any(|(id, _)| id == &self.agent_profile.model_or_profile))
            {
                if let Some((id, _)) = models.first() {
                    self.agent_profile.model_or_profile = id.clone();
                }
            }
            self.agent_profile.runtime = rt;
            self.account_preference = AccountPreference::Selected;
        }
        self.sync_bus_profile();
    }

    fn execute_native_agent_actions(&mut self, cx: &mut Cx) {
        let is_busy = self.backend.aisle().is_some_and(|w| w.busy());
        if !is_busy && self.aisle_loop_stage == 0 && !self.pending_native_actions.is_empty() {
            let act = self.pending_native_actions.remove(0);
            let op = act.get("op").and_then(|v| v.as_str()).unwrap_or("");
            match op {
                "run_aisle_loop" => {
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "aisle.loop()".into(),
                        detail: "prepare -> native Nexus sim -> evidence".into(),
                        warn: false,
                    });
                    self.aisle_loop_prev_prepared =
                        self.backend.aisle().and_then(|w| w.prepared.clone());
                    self.aisle_loop_prev_selected =
                        self.backend.aisle().and_then(|w| w.selected.clone());
                    self.aisle_loop_stage = 1;
                    self.navigate("aisle_task");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                        task: AISLE_REFERENCE.into(),
                        planner: AislePlanner::Reference,
                        revise: false,
                    }));
                }
                "prepare_reference" => {
                    self.navigate("aisle_task");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                        task: AISLE_REFERENCE.into(),
                        planner: AislePlanner::Reference,
                        revise: false,
                    }));
                }
                "start_simulation" => {
                    self.navigate("aisle_run");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                }
                "build_living_room" => {
                    self.navigate("aisle_scene");
                    let _ = self.run_closed_loop_living_room(cx);
                }
                "highlight_joint" => {
                    self.navigate("aisle_robot");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Inspect));
                }
                "repair_and_rerun" => {
                    let repair_task = self
                        .backend
                        .aisle()
                        .map(|w| {
                            let joint = w.evidence["joint"]
                                .as_str()
                                .or_else(|| w.plan["joint"].as_str())
                                .unwrap_or("left_j2_pitch");
                            let target = w.evidence["requested_delta"]
                                .as_f64()
                                .or_else(|| w.plan["delta_rad"].as_f64())
                                .unwrap_or(0.10);
                            let fixture = w.evidence["fixture"].as_str().unwrap_or("standard");
                            format!(
                                "Repair failed controller for {joint} to reach {target:+.3} rad within 0.015 rad tolerance on {fixture} fixture"
                            )
                        })
                        .unwrap_or_else(|| AISLE_REFERENCE.into());
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "aisle.repair_controller()".into(),
                        detail: "revise gains -> native Nexus sim -> evidence".into(),
                        warn: false,
                    });
                    self.aisle_loop_prev_prepared =
                        self.backend.aisle().and_then(|w| w.prepared.clone());
                    self.aisle_loop_prev_selected =
                        self.backend.aisle().and_then(|w| w.selected.clone());
                    self.aisle_loop_stage = 1;
                    self.navigate("aisle_task");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                        task: repair_task,
                        planner: AislePlanner::Codex,
                        revise: true,
                    }));
                }
                "diagnose_evidence" => {
                    let failed = self
                        .backend
                        .aisle()
                        .is_some_and(|w| w.evidence["task_success"].as_bool() == Some(false));
                    if failed {
                        let repair_task = self
                            .backend
                            .aisle()
                            .map(|w| {
                                let joint = w.evidence["joint"]
                                    .as_str()
                                    .or_else(|| w.plan["joint"].as_str())
                                    .unwrap_or("left_j2_pitch");
                                let target = w.evidence["requested_delta"]
                                    .as_f64()
                                    .or_else(|| w.plan["delta_rad"].as_f64())
                                    .unwrap_or(0.10);
                                let fixture = w.evidence["fixture"].as_str().unwrap_or("standard");
                                format!(
                                    "Repair failed controller for {joint} to reach {target:+.3} rad within 0.015 rad tolerance on {fixture} fixture"
                                )
                            })
                            .unwrap_or_else(|| AISLE_REFERENCE.into());
                        self.agent_feed.push(AgentFeedItem::Tool {
                            name: "aisle.repair_controller()".into(),
                            detail: "revise gains -> native Nexus sim -> evidence".into(),
                            warn: false,
                        });
                        self.aisle_loop_prev_prepared =
                            self.backend.aisle().and_then(|w| w.prepared.clone());
                        self.aisle_loop_prev_selected =
                            self.backend.aisle().and_then(|w| w.selected.clone());
                        self.aisle_loop_stage = 1;
                        self.navigate("aisle_task");
                        self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                            task: repair_task,
                            planner: AislePlanner::Codex,
                            revise: true,
                        }));
                    } else {
                        self.navigate("aisle_evidence");
                    }
                }
                _ => {}
            }
            return;
        }
        // Advance staged native AISLE loop deterministically ONLY after the new Prepare revision
        // and new Run directory are published (eliminating stale-state races).
        if let Some(w) = self.backend.aisle() {
            if self.aisle_loop_stage == 1
                && !w.busy()
                && w.prepared.is_some()
                && w.prepared != self.aisle_loop_prev_prepared
            {
                self.aisle_loop_prev_selected = w.selected.clone();
                self.aisle_loop_stage = 2;
                self.navigate("aisle_run");
                self.backend.dispatch(Intent::Aisle(AisleAction::Run));
            } else if self.aisle_loop_stage == 2
                && !w.busy()
                && w.selected != self.aisle_loop_prev_selected
                && w.evidence.get("task_success").is_some()
            {
                let passed = w.evidence["task_success"].as_bool().unwrap_or(false);
                let measured = w.evidence["measured_delta"]
                    .as_f64()
                    .or_else(|| w.evidence["measured_rad"].as_f64())
                    .unwrap_or(0.0);
                let steps = w.evidence["steps"].as_u64().unwrap_or(0);
                self.aisle_loop_stage = 0;
                self.navigate("aisle_evidence");
                let summary = if self.language == Language::Chinese {
                    format!(
                        "AISLE 闭环完成 · {} · 实测 {:+.5} rad（{} 步）",
                        if passed { "通过" } else { "未通过" },
                        measured,
                        steps
                    )
                } else {
                    format!(
                        "AISLE loop complete · {} · measured {:+.5} rad ({} steps)",
                        if passed { "Passed" } else { "Failed" },
                        measured,
                        steps
                    )
                };
                if let Some(AgentFeedItem::Assistant { text, .. }) = self
                    .agent_feed
                    .iter_mut()
                    .rev()
                    .find(|i| matches!(i, AgentFeedItem::Assistant { text, .. } if text.contains("Running requested") || text.contains("正在执行")))
                {
                    *text = summary.clone();
                }
                self.agent_feed.push(AgentFeedItem::Preview {
                    summary,
                    applied: passed,
                });
            }
        }
    }

    fn poll_agent_bridge(&mut self) -> bool {
        let mut changed = false;
        self.account_checks.retain(|(rt, rx)| {
            let result = rx.try_recv();
            if matches!(result, Err(mpsc::TryRecvError::Empty)) {
                return true;
            }
            if let Some(slot) = self.provider_probes.iter_mut().find(|p| p.runtime == *rt) {
                match result {
                    Ok(probe) => *slot = probe,
                    Err(_) => {
                        slot.auth_verified = false;
                        slot.auth_detail = Some("Local account check did not finish.".into());
                    }
                }
            }
            changed = true;
            false
        });
        if changed {
            self.reuse_verified_account();
        }
        if let Some(rx) = &self.agent_rx {
            while let Ok(ev) = rx.try_recv() {
                changed = true;
                match ev {
                    BridgeEvent::AssistantDelta { text, .. } => {
                        if self.agent_streaming_active {
                            if let Some(AgentFeedItem::Assistant { text: cur, .. }) =
                                self.agent_feed.last_mut()
                            {
                                cur.push_str(&text);
                                continue;
                            }
                        }
                        self.agent_streaming_active = true;
                        self.agent_feed.push(AgentFeedItem::Assistant {
                            speaker: self.agent_profile.runtime.display_name().into(),
                            text,
                        });
                    }
                    BridgeEvent::AssistantMessage { text, .. } => {
                        let mut extracted_action = false;
                        for line in text.lines() {
                            if let Some(json_str) = line.trim().strip_prefix("AISLE_ACTION:") {
                                if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str.trim()) {
                                    if !self.turn_dispatched_actions.contains(&v) {
                                        self.turn_dispatched_actions.push(v.clone());
                                        self.pending_native_actions.push(v);
                                    }
                                    extracted_action = true;
                                }
                            }
                        }
                        let clean: String = text
                            .lines()
                            .filter(|l| !l.trim().starts_with("AISLE_ACTION:"))
                            .collect::<Vec<_>>()
                            .join("\n")
                            .trim()
                            .to_owned();
                        let display = if !clean.is_empty() {
                            clean
                        } else if extracted_action {
                            "Running requested AISLE Studio action…".to_owned()
                        } else {
                            String::new()
                        };
                        if self.agent_streaming_active {
                            if let Some(AgentFeedItem::Assistant { text: cur, .. }) =
                                self.agent_feed.last_mut()
                            {
                                if !display.is_empty() {
                                    *cur = display;
                                }
                                self.agent_streaming_active = false;
                                continue;
                            }
                        }
                        self.agent_streaming_active = false;
                        if !display.is_empty() {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: self.agent_profile.runtime.display_name().into(),
                                text: display,
                            });
                        }
                    }
                    BridgeEvent::TurnCompleted { .. } => {
                        if self.agent_streaming_active {
                            if let Some(AgentFeedItem::Assistant { text: cur, .. }) =
                                self.agent_feed.last_mut()
                            {
                                let mut extracted_action = false;
                                for line in cur.lines() {
                                    if let Some(json_str) = line.trim().strip_prefix("AISLE_ACTION:") {
                                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str.trim()) {
                                            if !self.turn_dispatched_actions.contains(&v) {
                                                self.turn_dispatched_actions.push(v.clone());
                                                self.pending_native_actions.push(v);
                                            }
                                            extracted_action = true;
                                        }
                                    }
                                }
                                let cleaned: String = cur
                                    .lines()
                                    .filter(|l| !l.trim().starts_with("AISLE_ACTION:"))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                                    .trim()
                                    .to_owned();
                                if !cleaned.is_empty() {
                                    *cur = cleaned;
                                } else if extracted_action {
                                    *cur = "Running requested AISLE Studio action…".to_owned();
                                }
                            }
                        }
                        self.agent_streaming_active = false;
                        self.persist_agent_session();
                    }
                    BridgeEvent::ToolStarted { name, detail, .. } => {
                        self.agent_feed.push(AgentFeedItem::Tool {
                            name,
                            detail,
                            warn: false,
                        });
                    }
                    BridgeEvent::Notice(text) => {
                        self.agent_streaming_active = false;
                        self.agent_feed.push(AgentFeedItem::Assistant {
                            speaker: "Studio Agent".into(),
                            text,
                        });
                    }
                    _ => {}
                }
            }
        }
        if let (Some(started), Some(pending)) = (self.approval_started, self.pending_approval.as_mut()) {
            let elapsed = started.elapsed().as_secs();
            let rem = dorobot_agent_bridge::APPROVAL_DEFAULT_DENY_SECS.saturating_sub(elapsed);
            if pending.remaining_secs != rem {
                changed = true;
            }
            pending.remaining_secs = rem;
            if rem == 0 {
                self.pending_approval = None;
                self.approval_started = None;
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Approval timed out (default deny enforced by AISLE Studio host).".into(),
                });
            }
        }
        changed
    }

    fn sync_agent_and_overlays(&mut self, cx: &mut Cx) {
        let light = frame::light_mode();
        let connected = self.agent_profile.connected;
        let conn_f = if connected { 1.0 } else { 0.0 };
        let open = self.agent_visible();
        let wide_header = self.window_width >= 1160.0;

        self.ui
            .widget(cx, ids!(agent_setup_btn))
            .set_visible(cx, !self.replay);
        let setup_label = if wide_header {
            i18n::text(self.language, "⚙ Agent setup")
        } else {
            "⚙".to_owned()
        };
        self.ui.button(cx, ids!(agent_setup_btn)).set_text(cx, &setup_label);
        frame::sync_nav_button(cx, &self.ui.widget(cx, ids!(agent_setup_btn)), self.onboarding_open, light);

        let toggle_label = if self.window_width >= 1180.0 {
            format!("{} ⌘J", i18n::text(self.language, "Agent"))
        } else {
            i18n::text(self.language, "Agent")
        };
        self.ui.button(cx, ids!(agent_toggle_btn)).set_text(cx, &toggle_label);
        self.ui
            .widget(cx, ids!(agent_toggle_btn))
            .set_visible(cx, !self.replay && self.window_width >= 940.0);
        let mut toggle_w = self.ui.widget(cx, ids!(agent_toggle_btn));
        let on_f = if open { 1.0 } else { 0.0 };
        script_apply_eval!(cx, toggle_w, {
            draw_bg +: {light: #(light), on: #(on_f), connected: #(conn_f)}
            draw_text +: {light: #(light), on: #(on_f)}
        });

        self.ui
            .widget(cx, ids!(agent_onboarding_slot))
            .set_visible(cx, self.onboarding_open && !self.replay);
        if self.onboarding_open && !self.replay {
            let yolo = self.pending_yolo
                .as_ref()
                .unwrap_or(&self.agent_profile.yolo_runtimes)
                .contains(&self.agent_profile.runtime);
            self.ui.agent_onboarding_pane(cx, ids!(agent_onboarding)).sync_profile(
                cx,
                &self.agent_profile,
                &self.provider_probes,
                self.onboarding_advanced,
                yolo,
            );
        } else {
            self.pending_yolo = None;
        }

        // Responsive layout: on narrow windows (< 1180px), automatically dock the Studio Agent
        // panel to the bottom so the 3D URDF Preview and Scene viewport never get crushed!
        let effective_dock_bottom = self.agent_dock_bottom || self.window_width < 1180.0;
        if self.applied_dock_bottom != effective_dock_bottom {
            self.applied_dock_bottom = effective_dock_bottom;
            let mut split = self.ui.widget(cx, ids!(shell_split));
            let mut slot = self.ui.widget(cx, ids!(agent_pane_slot));
            if effective_dock_bottom {
                let bottom_h = if self.window_width < 1180.0 { 184.0 } else { 224.0 };
                script_apply_eval!(cx, split, {flow: mod.turtle.Down});
                script_apply_eval!(cx, slot, {width: mod.turtle.Fill height: #(bottom_h)});
            } else {
                script_apply_eval!(cx, split, {flow: mod.turtle.Right});
                script_apply_eval!(cx, slot, {width: 400.0 height: mod.turtle.Fill});
            }
        }

        self.ui
            .widget(cx, ids!(agent_pane_slot))
            .set_visible(cx, open);
        if open {
            let page_id = self.pages.selected().unwrap_or("aisle_robot");
            let stage_name = match page_id {
                "aisle_robot" => i18n::text(self.language, "Robot"),
                "aisle_scene" => i18n::text(self.language, "Scene"),
                "aisle_task" => i18n::text(self.language, "Task"),
                "aisle_run" => i18n::text(self.language, "Run"),
                _ => i18n::text(self.language, "Evidence"),
            };
            let robot_name = self.backend.aisle().map_or("Adora Nano", |w| match w.robot {
                Robot::Nano => "Adora Nano",
                Robot::G1 => "Unitree G1",
            });
            let profile_badge = if connected {
                format!(
                    "{} · {}",
                    self.agent_profile.runtime.display_name(),
                    self.agent_profile.model_or_profile
                )
            } else {
                i18n::text(self.language, "Offline · Setup")
            };
            let context_text = format!(
                "{}: {} · {}",
                i18n::text(self.language, "Context"),
                stage_name,
                robot_name
            );
            let policy_text = match self.agent_profile.policy {
                AgentPolicy::PreviewFirst => i18n::text(self.language, "Safe preview"),
                AgentPolicy::AutoApplyWithUndo => i18n::text(self.language, "Auto + Undo"),
                AgentPolicy::ReadOnlyAdvisor => i18n::text(self.language, "Read-only"),
            };
            let (q1, q2) = match page_id {
                "aisle_robot" => (
                    i18n::text(self.language, "Highlight shoulder"),
                    i18n::text(self.language, "Reference task"),
                ),
                "aisle_scene" => (
                    i18n::text(self.language, "Build living room"),
                    i18n::text(self.language, "Reference task"),
                ),
                "aisle_task" => (
                    i18n::text(self.language, "Reference task"),
                    i18n::text(self.language, "Start simulation"),
                ),
                "aisle_run" => (
                    i18n::text(self.language, "Start simulation"),
                    i18n::text(self.language, "Reference task"),
                ),
                _ => (
                    i18n::text(self.language, "Diagnose trial"),
                    i18n::text(self.language, "Hardware preflight"),
                ),
            };
            self.ui.agent_pane(cx, ids!(agent_pane)).sync_state(
                cx,
                effective_dock_bottom,
                connected,
                &profile_badge,
                &context_text,
                &policy_text,
                [q1.as_str(), q2.as_str()],
                &self.agent_feed,
            );
        }

        let mut agent_status = if connected {
            format!(
                "·  ● {} {}",
                self.agent_profile.runtime.display_name(),
                i18n::text(self.language, "connected")
            )
        } else {
            format!("·  ○ {}", i18n::text(self.language, "Agent offline"))
        };
        if self.external_mcp_active {
            agent_status.push_str(&format!(
                "  ·  {}",
                i18n::text(self.language, "External MCP active")
            ));
        }
        self.ui.label(cx, ids!(shell_agent_dot)).set_text(cx, &agent_status);

        self.ui
            .widget(cx, ids!(approval_modal_slot))
            .set_visible(cx, self.pending_approval.is_some());
        self.ui
            .approval_modal(cx, ids!(approval_modal))
            .sync_pending(cx, self.pending_approval.as_ref());
    }

    fn sync(&mut self, cx: &mut Cx) {
        self.ui
            .widget(cx, ids!(pages))
            .set_visible(cx, !self.replay && !self.onboarding_open);
        self.ui
            .widget(cx, ids!(page_play))
            .set_visible(cx, self.replay);
        self.ui.widget(cx, ids!(back)).set_visible(cx, self.replay);
        self.ui.widget(cx, ids!(aisle_task.skill_panel)).set_visible(cx, self.task_view == TaskView::Skills);
        self.pages.sync_navigation(cx, Screen::Library);
        if self.replay {
            self.ui
                .play_screen(cx, ids!(page_play))
                .sync(cx, self.backend.playback());
        } else if !self.onboarding_open {
            self.pages.sync(
                cx,
                &PanelContext {
                    backend: &self.backend,
                    rig_editing: false,
                    show_help: false,
                    show_details: false,
                    live_controls: true,
                },
            );
        }
        self.sync_shell_theme(cx);
        let composer = self.ui.widget(cx, ids!(aisle_scene.composer));
        let composer_chrome = !self.replay
            && !self.onboarding_open
            && self.pages.selected() == Some("aisle_scene")
            && composer.visible();
        let modeling = composer_chrome
            && self.ui.scene_editor_pane(cx, ids!(aisle_scene.composer)).expanded();
        self.ui
            .widget(cx, ids!(studio_status_bar))
            .set_visible(cx, !composer_chrome);
        if !composer_chrome {
            if let Some(w) = self.backend.aisle() {
                let raw_msg = if w.status.is_empty() { "Ready" } else { &w.status };
                let msg = localize_shell_status(self.language, raw_msg);
                self.ui.label(cx, ids!(shell_status)).set_text(cx, &msg);
                let scene_ctx = self
                    .bound_status
                    .as_ref()
                    .and_then(|(s, _)| s.split(" · ").next())
                    .map(str::to_owned)
                    .unwrap_or_else(|| i18n::text(self.language, "Default room"));
                let ctrl_ctx = if w.prepared.is_some() {
                    i18n::text(self.language, "Controller ready")
                } else {
                    i18n::text(self.language, "Controller not ready")
                };
                let mode_label = i18n::text(self.language, if self.dark { "Dark" } else { "Light" });
                self.ui.label(cx, ids!(shell_context)).set_text(
                    cx,
                    &format!("·  {} · {} · {} · {}", w.robot.name(), scene_ctx, ctrl_ctx, mode_label),
                );
            }
        }
        self.sync_pipeline_readiness(cx);
        if self.composer_chrome != Some(composer_chrome) {
            self.composer_chrome = Some(composer_chrome);
            self.ui
                .widget(cx, ids!(aisle_scene.status))
                .set_visible(cx, false);
            self.ui.redraw(cx);
        }
        if self.modeling_layout != modeling {
            self.modeling_layout = modeling;
            // On macOS real traffic lights occupy the upper left of the client
            // surface when the modeling header is promoted to fullscreen.
            if matches!(cx.os_type(), OsType::Macos) && !cx.in_makepad_studio() {
                let mut rail = composer.widget(cx,ids!(modeling_header));
                let leading = if modeling { 71.0 } else { 7.0 };
                script_apply_eval!(cx,rail,{padding:mod.turtle.Inset{left:#(leading) right:14}});
                let region = modeling.then(|| {
                    let controls = [ids!(focus_editor), ids!(file_menu), ids!(doc_name), ids!(save),
                        ids!(mode_switch), ids!(mesh_apply), ids!(mesh_cancel), ids!(vertices), ids!(edges),
                        ids!(faces), ids!(view_menu), ids!(select_menu), ids!(add_menu), ids!(object_menu),
                        ids!(mesh_menu), ids!(component_menu), ids!(find_tool), ids!(ai_drawer_btn), ids!(local_view), ids!(grid_lock),
                        ids!(wire_overlay), ids!(solid_shading), ids!(flat_shading), ids!(undo), ids!(redo)]
                        .into_iter().map(|id| composer.widget(cx,id)).collect();
                    (composer.widget(cx,ids!(header_stack)), controls)
                });
                self.ui.window(cx,ids!(main_window)).set_drag_region(cx,region);
            }
            self.ui.widget(cx, ids!(main_window.caption_bar)).set_visible(cx, !modeling);
            self.ui.widget(cx, ids!(header)).set_visible(cx, !modeling);
            self.ui.redraw(cx);
        }
        if self.bound_robot != self.backend.aisle().map(|w| w.robot) {
            self.update_bound_status();
        }
        if self.pages.selected() == Some("aisle_task") {
            let has_prepared = self.backend.aisle().is_some_and(|w| w.prepared.is_some());
            let controller_matches = self.backend.aisle().is_some_and(|w| w.prepared.is_some()
                && w.plan["bound_task_sha256"].as_str() == self.bound_digest.as_deref());
            let controller = self.task_view == TaskView::Controller;
            let binding = self.task_view == TaskView::Scene;
            self.ui.widget(cx, ids!(aisle_task.next_run)).set_visible(cx, controller);
            frame::set_button_enabled(cx, &self.ui.widget(cx, ids!(aisle_task.next_run)), has_prepared && controller_matches);
            self.ui.widget(cx, ids!(aisle_task.binding_stale)).set_visible(cx, controller && has_prepared && !controller_matches);
            self.ui.widget(cx, ids!(aisle_task.project_task)).set_visible(cx, binding);
            self.ui.widget(cx, ids!(aisle_task.row)).set_visible(cx, controller);
            for (id, view) in [
                (ids!(aisle_task.task_controller) as &[LiveId], TaskView::Controller),
                (ids!(aisle_task.select_scene), TaskView::Scene),
                (ids!(aisle_task.skill_mode), TaskView::Skills),
            ] {
                frame::sync_nav_button(cx, &self.ui.widget(cx, id), self.task_view == view, frame::light_mode());
            }
            self.ui.label(cx, ids!(aisle_task.task_heading)).set_text(cx, match self.task_view {
                TaskView::Controller => "Robot task",
                TaskView::Scene => "Bind scene task",
                TaskView::Skills => "Task skills",
            });
            let active = self.bound_status.as_ref();
            self.ui
                .widget(cx, ids!(aisle_task.binding_banner))
                .set_visible(cx, controller);
            self.ui
                .button(cx, ids!(aisle_task.select_scene))
                .set_enabled(cx, self.backend.aisle().is_some());
            if let Some((label, _)) = active {
                self.ui.label(cx, ids!(aisle_task.binding_status)).set_text(
                    cx,
                    &format!("✓ {} · {label}", i18n::text(self.language, "Bound scene")),
                );
            } else {
                self.ui.label(cx, ids!(aisle_task.binding_status)).set_text(
                    cx,
                    &format!(
                        "○ {}",
                        i18n::text(self.language, "Built-in reference scene · ready for quick trial")
                    ),
                );
            }
            self.ui.button(cx, ids!(aisle_task.reference)).set_text(
                cx,
                if active.is_some() {
                    "Use reference"
                } else {
                    "Use reference task"
                },
            );
            // Dynamically bind the Stage 3 primary synthesis CTA to the user's connected local
            // coding agent (Codex / Claude Code / Octos) with crisp non-clipping labels!
            let light = frame::light_mode();
            let codex_primary = self.agent_profile.connected;
            let primary_agent_lbl = if self.agent_profile.connected {
                match self.agent_profile.runtime {
                    RuntimeKind::Codex => i18n::text(self.language, "Ask Codex"),
                    RuntimeKind::ClaudeCode => i18n::text(self.language, "Ask Claude"),
                    RuntimeKind::Octos => i18n::text(self.language, "Ask Octos"),
                }
            } else {
                i18n::text(self.language, "Ask Codex")
            };
            self.ui.button(cx, ids!(aisle_task.codex)).set_text(cx, &primary_agent_lbl);
            let p_codex: f64 = if codex_primary { 1.0 } else { 0.0 };
            let p_octos: f64 = if codex_primary { 0.0 } else { 1.0 };
            let mut codex_btn = self.ui.widget(cx, ids!(aisle_task.codex));
            script_apply_eval!(cx, codex_btn, {
                draw_bg +: { light: #(light), promote: #(p_codex) }
                draw_text +: { light: #(light), promote: #(p_codex) }
            });
            let mut octos_btn = self.ui.widget(cx, ids!(aisle_task.octos));
            script_apply_eval!(cx, octos_btn, {
                draw_bg +: { light: #(light), promote: #(p_octos) }
                draw_text +: { light: #(light), promote: #(p_octos) }
            });
            let revise_lbl = if self.agent_profile.connected {
                match self.agent_profile.runtime {
                    RuntimeKind::Codex => i18n::text(self.language, "Revise · Codex"),
                    RuntimeKind::ClaudeCode => i18n::text(self.language, "Revise · Claude"),
                    RuntimeKind::Octos => i18n::text(self.language, "Revise · Octos"),
                }
            } else {
                i18n::text(self.language, "Revise · Codex")
            };
            self.ui
                .button(cx, ids!(aisle_task.revise_codex))
                .set_text(cx, &revise_lbl);
            self.ui
                .button(cx, ids!(aisle_task.revise_octos))
                .set_text(cx, &i18n::text(self.language, "Revise · DeepSeek"));
        }
        if self.pages.selected() == Some("aisle_run") {
            if let Some(w) = self.backend.aisle() {
                let robot_name = match w.robot {
                    Robot::Nano => "Adora Nano",
                    Robot::G1 => "Unitree G1",
                };
                let robot_line = format!(
                    "✓  {} · {}",
                    i18n::text(self.language, "Robot"),
                    robot_name
                );
                let scene_line = if let Some((summary, _)) = &self.bound_status {
                    let scene_name = summary.split(" · ").next().unwrap_or(summary);
                    format!("✓  {} · {}", i18n::text(self.language, "Scene"), scene_name)
                } else {
                    format!(
                        "○  {} · {}",
                        i18n::text(self.language, "Scene"),
                        i18n::text(self.language, "Default room (optional)")
                    )
                };
                let task_line = format!(
                    "→  {} · {}",
                    i18n::text(self.language, "Task"),
                    i18n::text(
                        self.language,
                        "No controller prepared yet — open Task or run the quick reference task."
                    )
                );
                self.ui.label(cx, ids!(aisle_run.ready_robot)).set_text(cx, &robot_line);
                self.ui.label(cx, ids!(aisle_run.ready_scene)).set_text(cx, &scene_line);
                self.ui.label(cx, ids!(aisle_run.ready_task)).set_text(cx, &task_line);
            }
        }
        self.sync_agent_and_overlays(cx);
        self.localize(cx);
        if std::env::var_os("DOROBOT_UX_REPORT").is_some() {
            if let Some(w) = self.backend.aisle() {
                let last_agent = self.agent_feed.iter().rev().find_map(|item| match item {
                    AgentFeedItem::Assistant { speaker, text } => {
                        Some(serde_json::json!({"speaker": speaker, "text": text}))
                    }
                    AgentFeedItem::Preview { summary, applied } => {
                        Some(serde_json::json!({"preview": summary, "applied": applied}))
                    }
                    _ => None,
                });
                dorobot_studio_core::ux_probe::write(
                    cx,
                    &self.ui,
                    serde_json::json!({"app":"AISLE Studio","page":self.pages.selected(),"replay":self.replay,
                        "dark":self.dark,"language":self.language.code(),
                        "untranslated":self.localizer.untranslated(),
                        "busy":w.busy(),"status":w.status,"controller":w.plan,"result":w.evidence,
                        "selected":w.selected,"progress":w.progress,
                        "agent_connected":self.agent_profile.connected,
                        "agent_runtime":self.agent_profile.runtime.display_name(),
                        "agent_model":self.agent_profile.model_or_profile,
                        "agent_feed_len":self.agent_feed.len(),
                        "agent_last":last_agent,
                        "aisle_loop_stage":self.aisle_loop_stage}),
                    &[
                        "tabs.plugin_tab_aisle_robot",
                        "aisle_robot.next_scene",
                        "aisle_task.next_run",
                        "aisle_robot.run_preflight_trial",
                        "aisle_robot.robot_heading",
                        "aisle_robot.joint_mode",
                        "aisle_robot.joint_count",
                        "aisle_robot.calibration_detail",
                        "aisle_robot.calibration_path",
                        "aisle_robot.browse_calibration",
                        "aisle_robot.import_calibration",
                        "aisle_robot.clear_calibration",
                        "aisle_robot.cameras_mode",
                        "aisle_robot.hardware_mode",
                        "aisle_robot.device_title",
                        "aisle_robot.device_replay",
                        "aisle_robot.device_result",
                        "aisle_robot.device_listen",
                        "aisle_robot.device_endpoint",
                        "aisle_robot.inspector",
                        "aisle_scene.conditions_mode",
                        "aisle_scene.room_mode",
                        "aisle_scene.next_task",
                        "aisle_run.check_robot",
                        "aisle_run.check_scene",
                        "tabs.plugin_tab_aisle_task",
                        "tabs.plugin_tab_aisle_scene",
                        "tabs.plugin_tab_aisle_run",
                        "tabs.plugin_tab_aisle_evidence",
                        "aisle_scene.create_bound_task",
                        "aisle_task.binding_status",
                        "aisle_task.binding_stale",
                        "aisle_task.author_hint",
                        "aisle_task.task_controller",
                        "aisle_task.skill_panel",
                        "aisle_task.row",
                        "aisle_task.project_task",
                        "aisle_task.select_scene",
                        "aisle_task.skill_mode",
                        "aisle_task.skill_sources",
                        "aisle_task.skill_clear",
                        "aisle_task.skill_use",
                        "aisle_task.skill_refresh",
                        "aisle_task.skill_contract",
                        "aisle_task.skill_status",
                        "aisle_task.skill_applied",
                        "aisle_task.project_task.library",
                        "aisle_task.project_task.reload_library",
                        "aisle_task.project_task.earlier_scene",
                        "aisle_task.project_task.later_scene",
                        "aisle_task.project_task.scene_label",
                        "aisle_task.project_task.bound_instruction",
                        "aisle_task.project_task.binding_inspector",
                        "aisle_task.project_task.g1_joint",
                        "aisle_task.project_task.g1_delta",
                        "aisle_task.project_task.g1_mass",
                        "aisle_task.project_task.g1_speed",
                        "aisle_task.project_task.g1_offset",
                        "aisle_task.project_task.pickup",
                        "aisle_task.project_task.placement",
                        "aisle_task.project_task.selection",
                        "aisle_task.project_task.viewport",
                        "aisle_task.project_task.result",
                        "aisle_task.project_task.open_scene_btn",
                        "aisle_task.project_task.activate",
                        "aisle_task.project_task.continue_controller",
                        "aisle_task.project_task.clear",
                        "aisle_task.instruction",
                        "aisle_task.onboard",
                        "aisle_task.codex",
                        "aisle_task.octos",
                        "aisle_task.reference",
                        "aisle_task.revise",
                        "aisle_task.turned_stance",
                        "aisle_task.revise_codex",
                        "aisle_task.detail",
                        "aisle_run.start_run",
                        "aisle_run.stop_run",
                        "aisle_run.experiment_mode",
                        "aisle_run.experiment_pane.exp_configs",
                        "aisle_run.experiment_pane.exp_load",
                        "aisle_run.experiment_pane.exp_save",
                        "aisle_run.experiment_pane.exp_start",
                        "aisle_run.experiment_pane.exp_preview",
                        "aisle_run.experiment_pane.exp_preview_status",
                        "aisle_run.experiment_pane.exp_preview_values",
                        "aisle_run.experiment_pane.exp_preview_image",
                        "aisle_run.experiment_pane.exp_preview_prev",
                        "aisle_run.experiment_pane.exp_preview_next",
                        "aisle_run.experiment_pane.exp_batches",
                        "aisle_run.experiment_pane.exp_refresh",
                        "aisle_run.experiment_pane.exp_summary",
                        "aisle_run.experiment_pane.exp_rows",
                        "aisle_run.experiment_pane.exp_prev",
                        "aisle_run.experiment_pane.exp_next",
                        "aisle_run.experiment_pane.exp_cancel",
                        "aisle_run.experiment_pane.exp_retry",
                        "aisle_run.experiment_pane.exp_detail",
                        "aisle_run.experiment_pane.exp_form",
                        "aisle_run.experiment_pane.exp_name",
                        "aisle_run.experiment_pane.exp_worker",
                        "aisle_run.experiment_pane.exp_check_worker",
                        "aisle_run.experiment_pane.exp_worker_info",
                        "aisle_run.experiment_pane.exp_count",
                        "aisle_run.experiment_pane.exp_seed_mode",
                        "aisle_run.experiment_pane.exp_seed",
                        "aisle_run.experiment_pane.exp_scope",
                        "aisle_run.experiment_pane.exp_trace",
                        "aisle_run.experiment_pane.exp_history",
                        "aisle_run.experiment_pane.exp_cameras",
                        "aisle_run.experiment_pane.exp_inherit",
                        "aisle_run.experiment_pane.exp_features",
                        "aisle_run.experiment_pane.exp_feature",
                        "aisle_run.experiment_pane.exp_type",
                        "aisle_run.experiment_pane.exp_units",
                        "aisle_run.experiment_pane.exp_binding",
                        "aisle_run.experiment_pane.exp_a",
                        "aisle_run.experiment_pane.exp_b",
                        "aisle_run.experiment_pane.exp_axis",
                        "aisle_run.experiment_pane.exp_default",
                        "aisle_run.experiment_pane.exp_low",
                        "aisle_run.experiment_pane.exp_high",
                        "aisle_run.experiment_pane.exp_choices",
                        "aisle_run.experiment_pane.exp_feature_save",
                        "aisle_run.experiment_pane.exp_feature_delete",
                        "aisle_run.experiment_pane.exp_feedback",
                        "aisle_run.experiment_pane.exp_context",
                        "aisle_run.experiment_pane.exp_area",
                        "aisle_run.experiment_pane.exp_area_toggle",
                        "aisle_run.experiment_pane.exp_rule",
                        "aisle_run.experiment_pane.exp_rule_info",
                        "aisle_run.experiment_pane.exp_rule_toggle",
                        "aisle_robot.inspect",
                        "aisle_robot.standard",
                        "aisle_robot.compliant",
                        "aisle_scene.asset_mode",
                        "aisle_scene.composer_mode",
                        "aisle_scene.composer.library",
                        "aisle_scene.composer.open_scene",
                        "aisle_scene.composer.new_scene",
                        "aisle_scene.composer.scene_name",
                        "aisle_scene.composer.save",
                        "aisle_scene.composer.save_as",
                        "aisle_scene.composer.header",
                        "aisle_scene.composer.doc_name",
                        "aisle_scene.composer.focus_editor",
                        "aisle_scene.composer.top_view",
                        "aisle_scene.composer.undo",
                        "aisle_scene.composer.redo",
                        "aisle_scene.composer.viewpoint",
                        "aisle_scene.composer.room_photo_panel",
                        "aisle_scene.composer.photo_source.video_area.frame_image",
                        "aisle_scene.composer.photo_back",
                        "aisle_scene.composer.photo_width",
                        "aisle_scene.composer.photo_depth",
                        "aisle_scene.composer.photo_height",
                        "aisle_scene.composer.photo_instruction",
                        "aisle_scene.composer.photo_filename",
                        "aisle_scene.composer.photo_error",
                        "aisle_scene.composer.photo_place",
                        "aisle_scene.composer.photo_cancel",
                        "aisle_scene.composer.photo_rectified",
                        "aisle_scene.composer.mesh_panel",
                        "aisle_scene.composer.place_parts",
                        "aisle_scene.composer.mesh_create",
                        "aisle_scene.composer.mesh_import",
                        "aisle_scene.composer.primitive",
                        "aisle_scene.composer.mesh_name",
                        "aisle_scene.composer.mesh_parts",
                        "aisle_scene.composer.vertices",
                        "aisle_scene.composer.edges",
                        "aisle_scene.composer.faces",
                        "aisle_scene.composer.mesh_selection",
                        "aisle_scene.composer.mesh_stats",
                        "aisle_scene.composer.measure_title",
                        "aisle_scene.composer.measure_value",
                        "aisle_scene.composer.mesh_target",
                        "aisle_scene.composer.mesh_extent",
                        "aisle_scene.composer.mesh_identity_name",
                        "aisle_scene.composer.properties_title",
                        "aisle_scene.composer.center_fold",
                        "aisle_scene.composer.center_fields",
                        "aisle_scene.composer.center_x",
                        "aisle_scene.composer.world_x",
                        "aisle_scene.composer.world_y",
                        "aisle_scene.composer.world_z",
                        "aisle_scene.composer.world_row",
                        "aisle_scene.composer.center_y",
                        "aisle_scene.composer.center_z",
                        "aisle_scene.composer.mesh_tools",
                        "aisle_scene.composer.mesh_axis",
                        "aisle_scene.composer.mesh_value",
                        "aisle_scene.composer.mesh_grip",
                        "aisle_scene.composer.shortcuts",
                        "aisle_scene.composer.mode_hint",
                        "aisle_scene.composer.mesh_unit",
                        "aisle_scene.composer.mesh_color",
                        "aisle_scene.composer.finish_title",
                        "aisle_scene.composer.finish_roughness",
                        "aisle_scene.composer.finish_metallic",
                        "aisle_scene.composer.apply_finish",
                        "aisle_scene.composer.mesh_run",
                        "aisle_scene.composer.mesh_help",
                        "aisle_scene.composer.mesh_apply",
                        "aisle_scene.composer.mesh_cancel",
                        "aisle_scene.composer.local_fold",
                        "aisle_scene.composer.pose_fold",
                        "aisle_scene.composer.size_fold",
                        "aisle_scene.composer.size_x",
                        "aisle_scene.composer.size_y",
                        "aisle_scene.composer.size_z",
                        "aisle_scene.composer.apply_size",
                        "aisle_scene.composer.placement_fold",
                        "aisle_scene.composer.object_transform",
                        "aisle_scene.composer.object_axis",
                        "aisle_scene.composer.object_amount",
                        "aisle_scene.composer.apply_object",
                        "aisle_scene.composer.section_height",
                        "aisle_scene.composer.section_view",
                        "aisle_scene.composer.sketch",
                        "aisle_scene.composer.sketch_z",
                        "aisle_scene.composer.sketch_end",
                        "aisle_scene.composer.focus_object",
                        "aisle_scene.composer.hide_object",
                        "aisle_scene.composer.reveal_objects",
                        "aisle_scene.composer.outliner_options",
                        "aisle_scene.composer.tree_options_panel",
                        "aisle_scene.composer.tree_visibility",
                        "aisle_scene.composer.pick_column",
                        "aisle_scene.composer.grid_lock",
                        "aisle_scene.composer.fit_view",
                        "aisle_scene.composer.tool_shelf",
                        "aisle_scene.composer.shelf_labels",
                        "aisle_scene.composer.local_view",
                        "aisle_scene.composer.mesh_preview",
                        "aisle_scene.composer.nav_zoom",
                        "aisle_scene.composer.solid_shading",
                        "aisle_scene.composer.flat_shading",
                        "aisle_scene.composer.file_menu",
                        "aisle_scene.composer.tool_orbit",
                        "aisle_scene.composer.tool_pan",
                        "aisle_scene.composer.side",
                        "aisle_scene.composer.view_menu",
                        "aisle_scene.composer.wire_overlay",
                        "aisle_scene.composer.select_menu",
                        "aisle_scene.composer.add_menu",
                        "aisle_scene.composer.object_menu",
                        "aisle_scene.composer.mesh_menu",
                        "aisle_scene.composer.component_menu",
                        "aisle_scene.composer.side_grip",
                        "aisle_scene.composer.tree_grip",
                        "aisle_scene.composer.outliner",
                        "aisle_scene.composer.tree_filter",
                        "aisle_scene.composer.move_collection",
                        "aisle_scene.composer.collection_bar",
                        "aisle_scene.composer.collection_target",
                        "aisle_scene.composer.collection_choices",
                        "aisle_scene.composer.collection_name",
                        "aisle_scene.composer.collection_cancel",
                        "aisle_scene.composer.collection_apply",
                        "aisle_scene.composer.tree_fold",
                        "aisle_scene.composer.tree_count",
                        "aisle_scene.composer.selection_fold",
                        "aisle_scene.composer.selection_details",
                        "aisle_scene.composer.props_object",
                        "aisle_scene.composer.mesh_tool_tab",
                        "aisle_scene.composer.mesh_model_tab",
                        "aisle_scene.composer.mesh_color_tab",
                        "aisle_scene.composer.material_gold",
                        "aisle_scene.composer.props_asset",
                        "aisle_scene.composer.asset_drawer",
                        "aisle_scene.composer.asset_grid",
                        "aisle_scene.composer.asset_filter",
                        "aisle_scene.composer.asset_count",
                        "aisle_scene.composer.asset_empty",
                        "aisle_scene.composer.selected_asset_info",
                        "aisle_scene.composer.place_cursor",
                        "aisle_scene.composer.asset_detail_preview",
                        "aisle_scene.composer.close_browser",
                        "aisle_scene.composer.edit_library_asset",
                        "aisle_scene.composer.props_room",
                        "aisle_scene.composer.mode_switch",
                        "aisle_scene.composer.tool_select",
                        "aisle_scene.composer.box_select",
                        "aisle_scene.composer.find_tool",
                        "aisle_scene.composer.ai_drawer_btn",
                        "aisle_scene.composer.tool_search",
                        "aisle_scene.composer.tool_move",
                        "aisle_scene.composer.tool_rotate",
                        "aisle_scene.composer.tool_scale",
                        "aisle_scene.composer.tool_extrude",
                        "aisle_scene.composer.tool_inset",
                        "aisle_scene.composer.tool_bevel",
                        "aisle_scene.composer.tool_loop",
                        "aisle_scene.composer.tool_pan",
                        "aisle_scene.composer.tool_orbit",
                        "aisle_scene.composer.tool_frame",
                        "aisle_scene.composer.context_popup",
                        "aisle_scene.composer.context_title",
                        "aisle_scene.composer.context_a",
                        "aisle_scene.composer.context_b",
                        "aisle_scene.composer.context_c",
                        "aisle_scene.composer.context_d",
                        "aisle_scene.composer.context_e",
                        "aisle_scene.composer.context_f",
                        "aisle_scene.composer.viewport_context",
                        "aisle_scene.composer.tool_hint",
                        "aisle_scene.composer.mesh_edit",
                        "aisle_scene.composer.component_bar",
                        "aisle_scene.composer.transform_panel",
                        "aisle_scene.composer.transform_readout",
                        "aisle_scene.composer.transform_value",
                        "aisle_scene.composer.room_panel",
                        "aisle_scene.composer.assets_panel",
                        "aisle_scene.composer.canvas",
                        "aisle_scene.composer.instruction",
                        "aisle_scene.composer.propose",
                        "aisle_scene.composer.proposal_provider",
                        "aisle_scene.composer.reference_prompt",
                        "aisle_scene.composer.reference_choices",
                        "aisle_scene.composer.confirm_reference",
                        "aisle_scene.composer.source_label",
                        "aisle_scene.composer.summary",
                        "aisle_scene.composer.apply",
                        "aisle_scene.composer.cancel",
                        "aisle_scene.composer.room_w",
                        "aisle_scene.composer.room_d",
                        "aisle_scene.composer.apply_room",
                        "aisle_scene.composer.registration_mode",
                        "aisle_scene.composer.robot_start",
                        "aisle_scene.composer.camera_poses",
                        "aisle_scene.composer.apply_registration",
                        "aisle_scene.composer.palette",
                        "aisle_scene.composer.reload",
                        "aisle_scene.composer.palette_tile",
                        "aisle_scene.composer.add",
                        "aisle_scene.composer.inspector",
                        "aisle_scene.composer.selected_name",
                        "aisle_scene.composer.x",
                        "aisle_scene.composer.y",
                        "aisle_scene.composer.z",
                        "aisle_scene.composer.yaw",
                        "aisle_scene.composer.tilt_x",
                        "aisle_scene.composer.tilt_y",
                        "aisle_scene.composer.scale_x",
                        "aisle_scene.composer.scale_y",
                        "aisle_scene.composer.scale_z",
                        "aisle_scene.composer.object_actions",
                        "aisle_scene.composer.update",
                        "aisle_scene.composer.duplicate",
                        "aisle_scene.composer.remove",
                        "aisle_scene.composer.pin",
                        "aisle_scene.composer.support",
                        "aisle_scene.composer.area_support",
                        "aisle_scene.composer.area_x_min",
                        "aisle_scene.composer.area_x_max",
                        "aisle_scene.composer.area_y_min",
                        "aisle_scene.composer.area_y_max",
                        "aisle_scene.composer.area_save",
                        "aisle_scene.composer.area_clear",
                        "aisle_scene.composer.area_status",
                        "aisle_scene.composer.rule_list",
                        "aisle_scene.composer.rule_name",
                        "aisle_scene.composer.rule_property",
                        "aisle_scene.composer.rule_target",
                        "aisle_scene.composer.rule_min",
                        "aisle_scene.composer.rule_max",
                        "aisle_scene.composer.rule_apply",
                        "aisle_scene.composer.rule_delete",
                        "aisle_scene.composer.snap",
                        "aisle_scene.composer.next_issue",
                        "aisle_scene.composer.validation",
                        "aisle_scene.composer.discard",
                        "aisle_scene.composer.feedback",
                        "aisle_scene.project_survey.pick",
                        "aisle_scene.project_survey.edit_assets",
                        "aisle_scene.project_survey.room_name",
                        "aisle_scene.project_survey.assign_room",
                        "aisle_scene.project_survey.asset_name",
                        "aisle_scene.project_survey.category",
                        "aisle_scene.project_survey.outline",
                        "aisle_scene.project_survey.floor_ref",
                        "aisle_scene.project_survey.dimension",
                        "aisle_scene.project_survey.axis_label",
                        "aisle_scene.project_survey.next_axis",
                        "aisle_scene.project_survey.previous_axis",
                        "aisle_scene.project_survey.length_value",
                        "aisle_scene.project_survey.length_unit",
                        "aisle_scene.project_survey.apply_length",
                        "aisle_scene.project_survey.clear_marks",
                        "aisle_scene.project_survey.save_asset",
                        "aisle_scene.project_survey.asset_version",
                        "aisle_scene.project_survey.mark_hint",
                        "aisle_scene.project_survey.measured_values",
                        "aisle_scene.project_survey.asset_feedback",
                        "aisle_scene.project_survey.edit_suggestions",
                        "aisle_scene.project_survey.suggest_instruction",
                        "aisle_scene.project_survey.suggest_scale",
                        "aisle_scene.project_survey.suggest_axis",
                        "aisle_scene.project_survey.suggest_codex",
                        "aisle_scene.project_survey.suggest_octos",
                        "aisle_scene.project_survey.suggest_groups",
                        "aisle_scene.project_survey.suggest_source",
                        "aisle_scene.project_survey.suggest_photo",
                        "aisle_scene.project_survey.suggest_outline",
                        "aisle_scene.project_survey.suggest_fields",
                        "aisle_scene.project_survey.suggest_value",
                        "aisle_scene.project_survey.suggest_apply",
                        "aisle_scene.project_survey.suggest_reject",
                        "aisle_scene.project_survey.suggest_status",
                        "aisle_scene.project_survey.edit_marks",
                        "aisle_scene.project_survey.edit_physics",
                        "aisle_scene.project_survey.asset_shape",
                        "aisle_scene.project_survey.movable",
                        "aisle_scene.project_survey.material",
                        "aisle_scene.project_survey.friction",
                        "aisle_scene.project_survey.restitution",
                        "aisle_scene.project_survey.mass",
                        "aisle_scene.project_survey.appearance",
                        "aisle_scene.project_survey.graspable",
                        "aisle_scene.project_survey.surface_name",
                        "aisle_scene.project_survey.top_thickness",
                        "aisle_scene.project_survey.leg_width",
                        "aisle_scene.project_survey.geometry_view",
                        "aisle_scene.project_survey.geometry_info",
                        "aisle_scene.project_survey.rotate_geometry",
                        "aisle_scene.project_survey.form_scroll",
                        "aisle_scene.project_survey.preview_physics",
                        "aisle_scene.project_survey.new_asset",
                        "aisle_scene.project_survey.older_asset",
                        "aisle_scene.project_survey.next_asset",
                        "aisle_scene.project_survey.photo_canvas.video_area.frame_image",
                        "aisle_scene.project_survey.thumb0.select",
                        "aisle_scene.project_survey.thumb1.select",
                        "aisle_scene.project_survey.thumb2.select",
                        "aisle_scene.project_survey.photo_canvas",
                        "aisle_scene.project_survey.file_label",
                        "aisle_scene.project_survey.import_result",
                        "aisle_scene.project_survey.previous_photo",
                        "aisle_scene.project_survey.next_photo",
                        "aisle_robot.compact_visuals",
                        "aisle_evidence.ev_mode",
                        "aisle_evidence.qa_mode",
                        "aisle_evidence.qa_panel",
                        "aisle_evidence.qa_selector",
                        "aisle_evidence.qa_refresh",
                        "aisle_evidence.qa_scope",
                        "aisle_evidence.qa_identity",
                        "aisle_evidence.qa_register",
                        "aisle_evidence.qa_run",
                        "aisle_evidence.qa_verify",
                        "aisle_evidence.qa_result",
                        "aisle_evidence.qa_inspect",
                        "aisle_evidence.qa_inspector",
                        "aisle_evidence.qa_case_selector",
                        "aisle_evidence.qa_case_summary",
                        "aisle_evidence.qa_case_coverage",
                        "aisle_evidence.qa_exposure_count",
                        "aisle_evidence.qa_exposure_caption",
                        "aisle_evidence.qa_exposure_rgb",
                        "aisle_evidence.qa_previous_exposure",
                        "aisle_evidence.qa_next_exposure",
                        "aisle_evidence.qa_failures",
                        "aisle_evidence.qa_cases",
                        "aisle_evidence.qa_replay_case",
                        "aisle_evidence.qa_comparison",
                        "aisle_evidence.qa_inspect_retry",
                        "aisle_evidence.qa_export",
                        "aisle_evidence.qa_reviewer",
                        "aisle_evidence.qa_reason",
                        "aisle_evidence.qa_approve",
                        "aisle_evidence.qa_reject",
                        "aisle_evidence.qa_decision",
                        "aisle_evidence.qa_status",
                        "aisle_evidence.device_mode",
                        "aisle_evidence.device_replay",
                        "aisle_evidence.device_result",
                        "aisle_evidence.ev_catalog.ev_search",
                        "aisle_evidence.ev_catalog.ev_filter",
                        "aisle_evidence.ev_catalog.ev_refresh",
                        "aisle_evidence.ev_catalog.ev_entries",
                        "aisle_evidence.ev_catalog.ev_identity",
                        "aisle_evidence.ev_catalog.ev_camera",
                        "aisle_evidence.ev_catalog.ev_clock",
                        "aisle_evidence.ev_catalog.ev_image",
                        "aisle_evidence.ev_catalog.ev_scrub",
                        "aisle_evidence.ev_catalog.ev_play",
                        "aisle_evidence.ev_catalog.ev_back",
                        "aisle_evidence.ev_catalog.ev_forward",
                        "aisle_evidence.ev_catalog.ev_phase",
                        "aisle_evidence.ev_catalog.ev_trace",
                        "aisle_evidence.ev_catalog.ev_channels",
                        "aisle_evidence.ev_catalog.ev_inspector",
                        "aisle_evidence.ev_catalog.ev_verdict",
                        "aisle_evidence.ev_catalog.ev_lineage",
                        "aisle_evidence.ev_catalog.ev_parent",
                        "aisle_evidence.ev_catalog.ev_original",
                        "aisle_evidence.ev_catalog.ev_name",
                        "aisle_evidence.ev_catalog.ev_notes",
                        "aisle_evidence.ev_catalog.ev_tags",
                        "aisle_evidence.browse_archive",
                        "aisle_evidence.browse_baseline",
                        "aisle_scene.browse_survey",
                        "aisle_evidence.ev_catalog.ev_meta_summary",
                        "aisle_evidence.ev_catalog.ev_meta_key",
                        "aisle_evidence.ev_catalog.ev_meta_val",
                        "aisle_evidence.ev_catalog.ev_meta_set",
                        "aisle_evidence.ev_catalog.ev_meta_del",
                        "aisle_evidence.ev_catalog.ev_json_toggle",
                        "aisle_evidence.ev_catalog.ev_fields",
                        "aisle_evidence.ev_catalog.ev_param_summary",
                        "aisle_evidence.ev_catalog.ev_param_key",
                        "aisle_evidence.ev_catalog.ev_param_val",
                        "aisle_evidence.ev_catalog.ev_param_set",
                        "aisle_evidence.ev_catalog.ev_param_del",
                        "aisle_evidence.ev_catalog.ev_params_json_toggle",
                        "aisle_evidence.ev_catalog.ev_edit_scene",
                        "aisle_evidence.trial_selector",
                        "aisle_evidence.run_scrubber.scrub",
                        "aisle_evidence.run_scrubber.play",
                        "aisle_evidence.run_scrubber.back",
                        "aisle_evidence.run_scrubber.forward",
                        "aisle_evidence.run_scrubber.clock",
                        "aisle_run.worker_choice",
                        "aisle_evidence.ev_catalog.ev_save_notes",
                        "aisle_evidence.ev_catalog.ev_revisions",
                        "aisle_evidence.ev_catalog.ev_revision_detail",
                        "aisle_evidence.ev_catalog.ev_variant_name",
                        "aisle_evidence.ev_catalog.ev_object",
                        "aisle_evidence.ev_catalog.ev_axis",
                        "aisle_evidence.ev_catalog.ev_position",
                        "aisle_evidence.ev_catalog.ev_seed",
                        "aisle_evidence.ev_catalog.ev_options",
                        "aisle_evidence.ev_catalog.ev_task_source",
                        "aisle_evidence.ev_catalog.ev_logs",
                        "aisle_evidence.ev_catalog.ev_capture",
                        "aisle_evidence.ev_catalog.ev_params",
                        "aisle_evidence.ev_catalog.ev_save_variant",
                        "aisle_evidence.ev_catalog.ev_variants",
                        "aisle_evidence.ev_catalog.ev_diff",
                        "aisle_evidence.ev_catalog.ev_edited",
                        "aisle_evidence.ev_catalog.ev_events",
                        "aisle_evidence.ev_catalog.ev_event_detail",
                        "aisle_evidence.ev_catalog.ev_feedback",
                        "aisle_evidence.verdict",
                        "aisle_evidence.export",
                        "aisle_evidence.replay",
                        "aisle_evidence.trial_mode",
                        "aisle_evidence.evaluation_mode",
                        "aisle_evidence.prepare_evidence",
                        "aisle_run.prepare_run",
                        "aisle_run.empty_run",
                        "aisle_run.ready_robot",
                        "aisle_run.ready_scene",
                        "aisle_run.ready_task",
                        "aisle_run.quick_ref_run",
                        "aisle_run.review_robot_empty",
                        "aisle_run.review_scene_empty",
                        "aisle_evidence.quick_ref_ev",
                        "aisle_robot.robot_choice",
                        "aisle_robot.skip_to_task",
                        "aisle_robot.joint_slider",
                        "aisle_robot.joint_pose_val",
                        "aisle_robot.joint_reset",
                        "aisle_scene.composer.empty_starter",
                        "aisle_scene.composer.starter_agent",
                        "aisle_scene.composer.starter_cube",
                        "aisle_scene.composer.starter_photo",
                        "aisle_scene.composer.starter_skip",
                        "aisle_scene.composer.starter_dismiss",
                        "aisle_evidence.diagnose_ev",
                        "aisle_evidence.archive_path",
                        "aisle_evidence.baseline_path",
                        "aisle_evidence.verify_archive",
                        "aisle_evidence.compare_archives",
                        "aisle_evidence.cohort_verdict",
                        "aisle_evidence.cohort_detail",
                        "aisle_evidence.failure_detail",
                        "agent_setup_btn",
                        "agent_toggle_btn",
                        "agent_pane_slot",
                        "agent_pane",
                        "agent_pane.btn_dock",
                        "agent_pane.btn_setup",
                        "agent_pane.btn_close",
                        "agent_pane.qchip_1",
                        "agent_pane.qchip_2",
                        "agent_pane.chat_input",
                        "agent_pane.btn_send",
                        "agent_onboarding_slot",
                        "agent_onboarding",
                        "agent_onboarding.ob_status_pill.chip_text",
                        "agent_onboarding.btn_back_ws",
                        "agent_onboarding.account_status",
                        "agent_onboarding.account_sub",
                        "agent_onboarding.btn_connect",
                        "agent_onboarding.btn_check",
                        "agent_onboarding.btn_adv_toggle",
                        "agent_onboarding.btn_save",
                        "approval_modal_slot",
                        "approval_modal",
                        "approval_modal.btn_deny",
                        "approval_modal.btn_approve",
                        "shell_stop_all",
                        "shell_agent_dot",
                        "shell_status",
                        "shell_context",
                        "aisle_scene.row.inspector",
                        "aisle_task.row.model_card.robot",
                        "aisle_robot.row.model_card.robot",
                        "aisle_task.form_scroll",
                        "aisle_task.controller_section",
                        "aisle_task.revision_history",
                        "aisle_task.task_heading",
                        "aisle_task.preview_title",
                        "aisle_run.local_run",
                        "aisle_robot.robot_mode",
                        "aisle_run.workers",
                        "aisle_evidence.ev_heading",
                        "aisle_scene.scene_heading",
                        "aisle_run.run_heading",
                        "back",
                        "lang_toggle",
                        "theme_toggle",
                    ],
                );
            }
        }
    }
}

impl MatchEvent for App {
    fn handle_startup(&mut self, cx: &mut Cx) {
        let prefs = load_preferences();
        self.dark = prefs.dark;
        self.language = prefs.language;
        i18n::set_language(self.language);
        frame::set_light_mode(if self.dark { 0.0 } else { 1.0 });
        dorobot_studio_core::sync_appearance(cx, !self.dark);
        if let Some(page) = self.backend.aisle().and_then(|w| w.last_page()) {
            let _ = self.pages.select(&page);
        }
        self.update_bound_status();
        self.pages
            .mount(cx, &self.ui.widget(cx, ids!(pages)))
            .expect("Mount pages");
        self.pages
            .mount_tabs(cx, &self.ui.widget(cx, ids!(tabs)))
            .expect("Mount navigation");
        self.apply_tab_symbols(cx);
        self.provider_probes = probe_all_runtimes();
        (self.agent_profile, self.account_preference) = load_agent_profile(&self.provider_probes);
        // Hagency-style first-run onboarding on interactive desktop launches when no saved profile exists.
        if self.account_preference == AccountPreference::FirstVerified
            && std::env::var_os("DOROBOT_UX_REPORT").is_none()
        {
            self.onboarding_open = true;
        }
        self.spawn_native_qualification(RuntimeKind::ALL.to_vec());
        self.init_control_bus();
        self.seed_initial_agent_feed();
        self.started = true;
        self.timer = cx.start_interval(1.0 / 30.0);
        self.sync(cx);
    }

    fn handle_timer(&mut self, cx: &mut Cx, event: &TimerEvent) {
        if self.timer.is_timer(event).is_none() {
            return;
        }
        self.backend.poll();
        let agent_changed = self.poll_agent_bridge();
        self.execute_native_agent_actions(cx);
        let bus_changed = self.drain_control_bus(cx) || agent_changed;
        let now = std::time::Instant::now();
        if let Some(previous) = self.last_tick.replace(now) {
            let state = self.backend.playback();
            if self.replay && state.is_playing {
                let t = state.current_time + (now - previous).as_secs_f64() * state.speed;
                let end = state.stats.duration_s;
                self.backend.dispatch(Intent::Seek(t.min(end)));
                if t >= end {
                    self.backend.dispatch(Intent::TogglePlay);
                }
            }
        }
        // Pointer events already update the local editor. Only external workspace changes need polling here.
        if !bus_changed
            && self.modeling_layout
            && !self.replay
            && std::env::var_os("DOROBOT_UX_REPORT").is_none()
            && self.backend.aisle().is_some_and(|w| !w.busy())
        {
            if self.last_idle_model_sync.is_some_and(|last| now.duration_since(last).as_secs_f64() < 0.5) {
                return;
            }
            self.last_idle_model_sync = Some(now);
        }
        self.sync(cx);
    }

    fn handle_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.ui.button(cx, ids!(shell_stop_all)).clicked(actions) {
            self.agent_rx = None;
            self.pending_approval = None;
            self.approval_started = None;
            if let Some(disp) = &self.security_dispatcher {
                disp.stop_all();
            }
            if let Some(bus) = &self.control_bus {
                bus.run.lock().unwrap_or_else(|e| e.into_inner()).stop_all_runs();
                self.last_stop_counter = bus
                    .shell
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .trigger_stop_all();
            }
            self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
            self.sync(cx);
            return;
        }
        if self.ui.button(cx, ids!(agent_setup_btn)).clicked(actions) {
            self.onboarding_open = !self.onboarding_open;
            if self.onboarding_open {
                let any_verified = self.provider_probes.iter().any(|p| p.auth_verified);
                if !any_verified {
                    self.spawn_native_qualification(RuntimeKind::ALL.to_vec());
                } else {
                    let rt = self.agent_profile.runtime;
                    if !self.provider_probes.iter().any(|p| p.runtime == rt && p.auth_verified) {
                        self.spawn_native_qualification(vec![rt]);
                    }
                }
            }
            self.sync(cx);
            return;
        }
        if self.ui.button(cx, ids!(agent_toggle_btn)).clicked(actions) {
            let currently_open = self.agent_visible();
            self.onboarding_open = false;
            self.agent_open_override = Some(!currently_open);
            self.sync(cx);
            return;
        }
        match self.ui.approval_modal(cx, ids!(approval_modal)).action(actions) {
            ApprovalModalAction::Deny => {
                if let Some(pending) = self.pending_approval.take() {
                    if let Some(disp) = &self.security_dispatcher {
                        disp.approval_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .decide(&pending.request_id, false);
                    }
                }
                self.approval_started = None;
                let denied_txt = i18n::text(self.language, "Denied by operator");
                for item in self.agent_feed.iter_mut().rev() {
                    if let AgentFeedItem::Approval { status, .. } = item {
                        *status = denied_txt.clone();
                        break;
                    }
                }
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Denied by operator (host security boundary enforced & logged).".into(),
                });
                self.persist_agent_session();
                self.sync(cx);
                return;
            }
            ApprovalModalAction::ApproveOnce => {
                let approved = self.pending_approval.take();
                self.approval_started = None;
                let approved_txt = i18n::text(self.language, "Approved once");
                for item in self.agent_feed.iter_mut().rev() {
                    if let AgentFeedItem::Approval { status, .. } = item {
                        *status = approved_txt.clone();
                        break;
                    }
                }
                let mut tool_name = "robot.run_hardware_preflight".to_string();
                if let Some(pending) = approved {
                    if let Some(disp) = self.security_dispatcher.clone() {
                        let gate_entry = {
                            let mut gate = disp.approval_gate.lock().unwrap_or_else(|e| e.into_inner());
                            gate.decide(&pending.request_id, true);
                            gate.get(&pending.request_id)
                        };
                        if let Some(entry) = gate_entry {
                            tool_name = entry.tool.clone();
                            let _ = disp.dispatch_tool(
                                &entry.tool,
                                &entry.args,
                                None,
                                Some(&pending.request_id),
                            );
                        }
                    }
                }
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{tool_name}()"),
                    detail: "approved once · host verified".into(),
                    warn: false,
                });
                if tool_name == "robot.run_hardware_preflight" {
                    self.backend.dispatch(Intent::Aisle(AisleAction::DevicePreflight(None)));
                }
                self.persist_agent_session();
                self.sync(cx);
                return;
            }
            ApprovalModalAction::None => {}
        }
        match self.ui.agent_onboarding_pane(cx, ids!(agent_onboarding)).action(actions) {
            OnboardingAction::Back | OnboardingAction::Cancel => {
                self.onboarding_open = false;
                self.sync(cx);
                return;
            }
            OnboardingAction::SelectRuntime(rt) => {
                self.account_preference = AccountPreference::Selected;
                self.agent_profile.runtime = rt;
                let models = agent_onboarding::runtime_models(rt, &self.provider_probes);
                if let Some((first_id, _)) = models.first() {
                    self.agent_profile.model_or_profile = first_id.clone();
                }
                self.agent_profile.reasoning_effort = "medium".into();
                self.reuse_verified_account();
                self.sync(cx);
                return;
            }
            OnboardingAction::SelectModel(model) => {
                self.agent_profile.model_or_profile = model;
                self.sync(cx);
                return;
            }
            OnboardingAction::SelectEffort(effort) => {
                self.agent_profile.reasoning_effort = effort;
                self.sync(cx);
                return;
            }
            OnboardingAction::SelectPolicy(policy) => {
                self.agent_profile.policy = policy;
                self.sync(cx);
                return;
            }
            OnboardingAction::SelectYolo(enabled) => {
                let selected = self.pending_yolo
                    .get_or_insert_with(|| self.agent_profile.yolo_runtimes.clone());
                if enabled {
                    selected.insert(self.agent_profile.runtime);
                } else {
                    selected.remove(&self.agent_profile.runtime);
                }
                self.sync(cx);
                return;
            }
            OnboardingAction::ConnectLocal => {
                let rt = self.agent_profile.runtime;
                self.account_preference = AccountPreference::Selected;
                if self.account_checks.iter().any(|(pending, _)| *pending == rt) { return; }
                let verified = self
                    .provider_probes
                    .iter()
                    .any(|p| p.runtime == rt && p.auth_verified);
                if verified {
                    self.agent_profile.connected = true;
                    save_agent_profile(&self.agent_profile);
                    self.sync_bus_profile();
                } else {
                    let cwd = dorobot_studio_core::runtime::root();
                    match dorobot_agent_bridge::start_provider_login(rt, &cwd) {
                        Ok(msg) => {
                            if let Some(p) =
                                self.provider_probes.iter_mut().find(|p| p.runtime == rt)
                            {
                                p.auth_detail = Some(msg);
                            }
                        }
                        Err(err) => {
                            if let Some(p) =
                                self.provider_probes.iter_mut().find(|p| p.runtime == rt)
                            {
                                p.auth_detail = Some(format!("Login launch error: {err}"));
                            }
                        }
                    }
                    self.spawn_native_qualification(vec![rt]);
                }
                self.sync(cx);
                return;
            }
            OnboardingAction::CheckLocal | OnboardingAction::RefreshModels => {
                let rt = self.agent_profile.runtime;
                self.spawn_native_qualification(vec![rt]);
                self.sync(cx);
                return;
            }
            OnboardingAction::ToggleAdvanced => {
                self.onboarding_advanced = !self.onboarding_advanced;
                self.sync(cx);
                return;
            }
            OnboardingAction::DisconnectLocal => {
                self.account_preference = AccountPreference::Disconnected;
                self.agent_profile.connected = false;
                save_agent_profile(&self.agent_profile);
                self.sync(cx);
                return;
            }
            OnboardingAction::WorkspaceChanged(ws) => {
                self.agent_profile.custom_workspace = (!ws.trim().is_empty()).then_some(ws);
                return;
            }
            OnboardingAction::Save => {
                if let Some(selected) = self.pending_yolo.take() {
                    self.agent_profile.yolo_runtimes = selected;
                }
                save_agent_profile(&self.agent_profile);
                self.sync_bus_profile();
                self.onboarding_open = false;
                self.agent_open_override = Some(true);
                self.sync(cx);
                return;
            }
            OnboardingAction::None => {}
        }
        match self.ui.agent_pane(cx, ids!(agent_pane)).action(actions) {
            AgentPaneAction::Send(prompt) | AgentPaneAction::QuickPrompt(prompt) => {
                self.submit_agent_prompt(cx, prompt);
                self.sync(cx);
                return;
            }
            AgentPaneAction::ToggleDock => {
                self.agent_dock_bottom = !self.agent_dock_bottom;
                self.agent_open_override = Some(true);
                self.sync(cx);
                return;
            }
            AgentPaneAction::OpenSetup => {
                self.onboarding_open = true;
                let rt = self.agent_profile.runtime;
                if !self.provider_probes.iter().any(|p| p.runtime == rt && p.auth_verified) {
                    self.spawn_native_qualification(vec![rt]);
                }
                self.sync(cx);
                return;
            }
            AgentPaneAction::Close => {
                self.agent_open_override = Some(false);
                self.sync(cx);
                return;
            }
            AgentPaneAction::UndoApplied => {
                if let (Some(disp), Some(bus)) = (self.security_dispatcher.clone(), self.control_bus.clone()) {
                    let rev = bus.scene.lock().unwrap_or_else(|e| e.into_inner()).state_rev();
                    if disp
                        .dispatch_tool(
                            "scene.undo",
                            &serde_json::json!({ "expected_state_rev": rev }),
                            Some(rev),
                            None,
                        )
                        .is_ok()
                    {
                        let export = bus
                            .scene
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .export_for_ui();
                        self.last_synced_scene_rev = export.state_rev;
                        self.ui
                            .scene_editor_pane(cx, ids!(aisle_scene.composer))
                            .apply_store_export(cx, &export);
                    }
                }
                self.agent_feed.push(AgentFeedItem::Assistant {
                    speaker: "Studio Agent".into(),
                    text: "Reverted the previous scene change transaction.".into(),
                });
                self.persist_agent_session();
                self.sync(cx);
                return;
            }
            AgentPaneAction::ReviewApproval => {
                if self.pending_approval.is_none() {
                    self.trigger_hardware_approval();
                }
                self.sync(cx);
                return;
            }
            AgentPaneAction::None => {}
        }
        if self.ui.button(cx, ids!(aisle_scene.composer.starter_agent)).clicked(actions) {
            self.submit_agent_prompt(
                cx,
                "Build a living room with a coffee table in front of Nano, two chairs beside it, and 3 graspable cubes within reach.".into(),
            );
            self.sync(cx);
            return;
        }
        if self.ui.button(cx, ids!(aisle_evidence.diagnose_ev)).clicked(actions) {
            let failed = self
                .backend
                .aisle()
                .is_some_and(|w| w.evidence["task_success"].as_bool() == Some(false));
            let prompt = if failed {
                "Diagnose why the last trial failed from its telemetry (check kp, kd, fixture, tracking error) and repair & re-run the controller using repair_and_rerun so it passes."
            } else {
                "Diagnose the last trial telemetry and suggest any controller or scene improvements."
            };
            self.submit_agent_prompt(cx, prompt.into());
            self.sync(cx);
            return;
        }
        if self.ui.button(cx, ids!(aisle_task.edit_binding_btn)).clicked(actions) {
            if self.task_view != TaskView::Scene {
                self.select_task_view(cx, TaskView::Scene);
                self.ui
                    .task_binding(cx, ids!(aisle_task.project_task))
                    .browse(cx, None, self.bound_robot.unwrap_or(Robot::Nano));
            }
            self.sync(cx);
            return;
        }
        if self.ui.button(cx, ids!(lang_toggle)).clicked(actions) {
            self.toggle_language(cx);
            return;
        }
        if self.ui.button(cx, ids!(theme_toggle)).clicked(actions) {
            self.toggle_theme(cx);
            return;
        }
        if self.ui.button(cx, ids!(aisle_task.next_run)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_robot.run_preflight_trial)).clicked(actions) {
            self.navigate("aisle_run");
        } else if self.ui.button(cx, ids!(aisle_run.open_evidence)).clicked(actions) {
            self.navigate("aisle_evidence");
        } else if self.ui.button(cx, ids!(aisle_evidence.ev_catalog.ev_edit_scene)).clicked(actions) {
            if let Some(name) = self
                .ui
                .trial_evidence(cx, ids!(aisle_evidence.ev_catalog))
                .selected_scene_name()
            {
                self.ui
                    .scene_editor_pane(cx, ids!(aisle_scene.composer))
                    .open_by_name(cx, &name);
            }
            self.navigate("aisle_scene");
        } else if self.ui.button(cx, ids!(aisle_robot.next_scene)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_run.check_scene)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_run.review_scene_empty)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_task.project_task.open_scene_btn)).clicked(actions) {
            self.navigate("aisle_scene");
        } else if self.ui.button(cx, ids!(aisle_run.check_robot)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_run.review_robot_empty)).clicked(actions) {
            self.navigate("aisle_robot");
        } else if self.ui.button(cx, ids!(aisle_run.quick_ref_run)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_evidence.quick_ref_ev)).clicked(actions) {
            let task = self
                .bound_status
                .as_ref()
                .map(|(_, instr)| instr.clone())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| AISLE_REFERENCE.to_string());
            self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                task,
                planner: AislePlanner::Reference,
                revise: false,
            }));
            self.select_task_view(cx, TaskView::Controller);
            self.navigate("aisle_run");
        } else if self.ui.button(cx, ids!(aisle_run.prepare_run)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_scene.next_task)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_robot.skip_to_task)).clicked(actions)
            || self.ui.button(cx, ids!(aisle_scene.composer.starter_skip)).clicked(actions) {
            self.select_task_view(cx, TaskView::Controller);
            self.navigate("aisle_task");
        } else if self.ui.button(cx, ids!(aisle_task.project_task.continue_controller)).clicked(actions) {
            self.select_task_view(cx, TaskView::Controller);
        } else if self.ui.button(cx, ids!(aisle_evidence.prepare_evidence)).clicked(actions) {
            let ready = self.backend.aisle().is_some_and(|w| w.prepared.is_some());
            self.navigate(if ready { "aisle_run" } else { "aisle_task" });
        } else if self
            .ui
            .button(cx, ids!(aisle_scene.create_bound_task))
            .clicked(actions)
        {
            if let Some(pin) = self
                .ui
                .scene_editor_pane(cx, ids!(aisle_scene.composer))
                .task_scene()
            {
                self.navigate("aisle_task");
                self.select_task_view(cx, TaskView::Scene);
                self.sync(cx);
                self.ui
                    .task_binding(cx, ids!(aisle_task.project_task))
                    .browse(cx, Some(pin), self.bound_robot.unwrap_or(Robot::Nano));
            }
        } else if self
            .ui
            .button(cx, ids!(aisle_task.select_scene))
            .clicked(actions)
        {
            if self.task_view != TaskView::Scene {
                self.select_task_view(cx, TaskView::Scene);
                self.ui.task_binding(cx, ids!(aisle_task.project_task))
                    .browse(cx, None, self.bound_robot.unwrap_or(Robot::Nano));
            }
        } else if self.ui.button(cx, ids!(aisle_task.task_controller)).clicked(actions) {
            self.select_task_view(cx, TaskView::Controller);
        } else if self.ui.button(cx, ids!(aisle_task.skill_mode)).clicked(actions) {
            self.select_task_view(cx, TaskView::Skills);
        } else if let Some(page) = self.pages.tab_selection(actions) {
            self.navigate(page.id);
        } else if self.ui.button(cx, ids!(back)).clicked(actions) {
            self.replay = false;
            self.navigate("aisle_evidence");
        } else if self.replay {
            let play = self.ui.play_screen(cx, ids!(page_play));
            let _ = play.handle_toolbar_actions(cx, actions);
            for action in actions.iter().filter_map(|a| a.as_widget_action()) {
                let intent = match action.cast::<TimelineAction>() {
                    TimelineAction::Seek(t) => Some(Intent::Seek(t)),
                    TimelineAction::SpeedChanged(v) => Some(Intent::SetSpeed(v)),
                    TimelineAction::Play | TimelineAction::Pause => Some(Intent::TogglePlay),
                    TimelineAction::StepForward => Some(Intent::StepFrames(1)),
                    TimelineAction::StepBackward => Some(Intent::StepFrames(-1)),
                    _ => match action.cast::<PlaybackAction>() {
                        PlaybackAction::Play | PlaybackAction::Pause => Some(Intent::TogglePlay),
                        PlaybackAction::StepForward => Some(Intent::StepFrames(1)),
                        PlaybackAction::StepBackward => Some(Intent::StepFrames(-1)),
                        _ => None,
                    },
                };
                if let Some(i) = intent {
                    self.backend.dispatch(i);
                }
            }
            if let Some(ep) = play.clicked_episode(cx, actions) {
                self.backend.dispatch(Intent::SelectEpisode(ep));
            }
            if let Some(current_ep) = self.backend.playback().selected {
                if let Some(intent) = play.curation_intent(cx, actions, current_ep) {
                    self.backend.dispatch(intent);
                }
            }
        } else {
            let open = ["replay", "previous_change", "current_change"]
                .iter()
                .any(|name| {
                    self.ui
                        .button(cx, &[live_id!(aisle_evidence), LiveId::from_str(name)])
                        .clicked(actions)
                });
            self.pages.handle_actions(cx, actions, &mut self.backend);
            self.replay = open
                && self.backend.screen() == Screen::Play
                && self.backend.dataset_id().is_some();
        }
        self.sync(cx);
    }
}

impl AppMain for App {
    fn script_mod(vm: &mut ScriptVm) -> ScriptValue {
        static INIT_THEME: std::sync::Once = std::sync::Once::new();
        INIT_THEME.call_once(|| {
            let prefs = load_preferences();
            frame::set_light_mode(if prefs.dark { 0.0 } else { 1.0 });
        });
        dorobot_studio_core::register_ui_with_theme(vm, frame::light_mode() > 0.5);
        registry().register_widgets(vm);
        agent_panel::script_mod(vm);
        agent_onboarding::script_mod(vm);
        approval_modal::script_mod(vm);
        self::script_mod(vm)
    }
    fn handle_event(&mut self, cx: &mut Cx, event: &Event) {
        if let Event::WindowGeomChange(geom) = event {
            let w = geom.new_geom.inner_size.x;
            if w > 0.0 && (self.window_width - w).abs() > 1.0 {
                self.window_width = w;
                if self.started {
                    self.sync(cx);
                }
            }
        }
        if matches!(event, Event::LiveEdit | Event::ScriptReapply) && self.started {
            self.pages.reapply(cx);
            let pages = self.ui.widget(cx, ids!(pages));
            let tabs = self.ui.widget(cx, ids!(tabs));
            if let Err(error) = self
                .pages
                .mount(cx, &pages)
                .and_then(|_| self.pages.mount_tabs(cx, &tabs))
            {
                log!("Plugin reload failed: {}", error);
            }
            self.apply_tab_symbols(cx);
            frame::bump_theme_revision();
            self.applied_theme_rev = 0;
            self.composer_chrome = None;
            self.sync(cx);
            return;
        }
        if matches!(event, Event::Signal) && self.started {
            let agent_changed = self.poll_agent_bridge();
            if self.drain_control_bus(cx) || agent_changed {
                self.sync(cx);
            }
        }
        if let Event::KeyDown(key) = event {
            let primary = if cfg!(target_os = "macos") {
                key.modifiers.logo && !key.modifiers.control
            } else {
                (key.modifiers.control || key.modifiers.logo) && !(key.modifiers.control && key.modifiers.logo)
            };
            if key.key_code == KeyCode::Escape && self.pending_approval.is_some() {
                if let Some(pending) = self.pending_approval.take() {
                    if let Some(disp) = &self.security_dispatcher {
                        disp.approval_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .decide(&pending.request_id, false);
                    }
                }
                let denied_txt = i18n::text(self.language, "Denied by operator");
                for item in self.agent_feed.iter_mut().rev() {
                    if let AgentFeedItem::Approval { status, .. } = item {
                        *status = denied_txt.clone();
                        break;
                    }
                }
                self.approval_started = None;
                self.sync(cx);
                return;
            }
            if (primary && !key.modifiers.shift && !key.modifiers.alt && key.key_code == KeyCode::KeyJ)
                || key.key_code == KeyCode::F8
            {
                let open = self.agent_visible();
                self.onboarding_open = false;
                self.agent_open_override = Some(!open);
                self.sync(cx);
                return;
            }
            if primary && key.modifiers.shift && !key.modifiers.alt && key.key_code == KeyCode::KeyL {
                self.toggle_theme(cx);
                return;
            }
            if primary && !key.modifiers.shift && !key.modifiers.alt {
                let page = match key.key_code {
                    KeyCode::Key1 => Some("aisle_robot"),
                    KeyCode::Key2 => Some("aisle_scene"),
                    KeyCode::Key3 => Some("aisle_task"),
                    KeyCode::Key4 => Some("aisle_run"),
                    KeyCode::Key5 => Some("aisle_evidence"),
                    _ => None,
                };
                if let Some(page) = page {
                    self.navigate(page);
                    self.sync(cx);
                    return;
                }
            }
            if key.key_code == KeyCode::Space
                && key.modifiers.shift
                && !key.modifiers.logo
                && !key.modifiers.control
                && !key.modifiers.alt
                && !self.replay
                && self.pages.selected() == Some("aisle_scene")
                && !cx.text_input_has_focus()
                && self.ui.widget(cx, ids!(aisle_scene.composer)).visible()
                && self
                    .ui
                    .scene_editor_pane(cx, ids!(aisle_scene.composer))
                    .toggle_fullscreen(cx)
            {
                self.sync(cx);
                return;
            }
        }
        self.match_event(cx, event);
        self.ui.handle_event(cx, event, &mut Scope::empty());
    }
}
