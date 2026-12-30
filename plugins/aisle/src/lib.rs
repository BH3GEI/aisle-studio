use dorobot_studio_core::{
    api::{
        aisle::{
            Action, LiveCadenceBasis, LiveViewMode, Planner, RevisionSide, Robot, SimViewWindow,
            Workbench, WorkerAction, REFERENCE,
        },
        Backend, Intent,
    },
    data::robot_model::RobotModelLoader,
    ui::frame::{self, Themed},
    widgets::{
        time_series_plot::{TimeSeriesPlotAction, TimeSeriesPlotWidgetRefExt},
        video_player::VideoPlayerWidgetRefExt,
    },
};
use dorobot_studio_plugin::*;
use dorobot_studio_plugin::makepad_platform::file_dialogs::{FileDialog, FileDialogAction};
use dorobot_ux::kit::SparkWidgetRefExt;
use makepad_urdf_player::robot_view::RobotViewWidgetRefExt;
use std::path::PathBuf;
/// Apply a requested pose once the matching URDF has finished loading. Manual
/// slider changes then become the authoritative pose for the next control call.
pub fn sync_robot_preview(
    cx: &mut Cx,
    root: &WidgetRef,
    store: &mut dorobot_studio_core::studio_state::RobotStore,
) {
    let robot = root.robot_view(cx, ids!(aisle_robot.robot));
    let Some(mut view) = robot.borrow_mut() else {
        return;
    };
    let names = view.movable_joint_names();
    if names.is_empty()
        || names.len() != store.joint_limits.len()
        || names
            .iter()
            .any(|name| !store.joint_limits.contains_key(name))
    {
        return;
    }
    let prior = view.control_highlights();
    let pose_changed = store.pending_pose;
    if store.pending_pose {
        let angles: Vec<f32> = names
            .iter()
            .map(|name| store.joint_positions_rad[name] as f32)
            .collect();
        view.set_joint_angles(cx, &angles);
        store.pending_pose = false;
    } else {
        store.sync_preview(&names, &view.joint_angles());
    }
    if prior.len() != store.highlighted_joints.len()
        || prior
            .iter()
            .any(|(name, _)| !store.highlighted_joints.contains(name))
        || (pose_changed && !prior.is_empty())
    {
        view.set_joint_highlights(cx, &store.highlighted_joints, &[]);
    }
}

mod capabilities;
mod controls;
mod device_panel;
mod dora_factory;
mod evidence_panel;
mod experiment;
mod joint_inspector;
pub mod metal_replay_view;
pub mod project_tree_view;
mod qualification;
pub mod replay_scrubber;
pub mod run_history_list;
mod rsi_worker_pool;
mod run_gpu;
mod run_panel;
pub mod scene_editor;
pub mod scene_task_browser;
mod skills;
mod survey;
pub mod task_binding;
pub mod trial_evidence;
mod workspace_panels;
use capabilities::{registered_worker_aliases, RobotCapabilities};
use metal_replay_view::{MetalReplayAction, MetalReplayViewWidgetRefExt};
use replay_scrubber::{ReplayCursor, ReplayScrubberAction, ReplayScrubberWidgetRefExt};
use run_history_list::{RunHistoryAction, RunHistoryListWidgetRefExt};
use scene_task_browser::{SceneTaskBrowserAction, SceneTaskBrowserWidgetRefExt};
use trial_evidence::TrialEvidenceWidgetRefExt;
pub use dora_factory::DoraFactoryPaneWidgetRefExt;
use experiment::ExperimentPaneWidgetRefExt;
use scene_editor::SceneEditorPaneWidgetRefExt;
use task_binding::TaskBindingWidgetRefExt;

pub struct AislePlugin;
const PAGES: &[PanelDescriptor] = &[
    PanelDescriptor {
        id: "aisle_robot",
        title: "Robot",
        legacy_screen: None,
    },
    PanelDescriptor {
        id: "aisle_scene",
        title: "Scene",
        legacy_screen: None,
    },
    PanelDescriptor {
        id: "aisle_task",
        title: "Task",
        legacy_screen: None,
    },
    PanelDescriptor {
        id: "aisle_run",
        title: "Run",
        legacy_screen: None,
    },
    PanelDescriptor {
        id: "aisle_evidence",
        title: "Evidence",
        legacy_screen: None,
    },
];
impl StudioPlugin for AislePlugin {
    fn descriptor(&self) -> PluginDescriptor {
        PluginDescriptor {
            id: "dorobot.aisle",
            title: "AISLE Studio",
            api_version: API_VERSION,
            panels: PAGES,
        }
    }
    fn register(&self, vm: &mut ScriptVm) {
        controls::script_mod(vm);
        replay_scrubber::script_mod(vm);
        run_history_list::script_mod(vm);
        metal_replay_view::script_mod(vm);
        project_tree_view::script_mod(vm);
        scene_task_browser::script_mod(vm);
        survey::script_mod(vm);
        scene_editor::gpu::script_mod(vm);
        scene_editor::script_mod(vm);
        task_binding::script_mod(vm);
        dora_factory::script_mod(vm);
        experiment::script_mod(vm);
        trial_evidence::script_mod(vm);
        script_mod(vm);
    }
    fn create(&self, panel: &str, vm: &mut ScriptVm) -> Result<Box<dyn PluginPanel>, String> {
        let value = match panel {
            "aisle_robot" => script_eval!(vm,{use mod.widgets.* AisleRobot{}}),
            "aisle_task" => script_eval!(vm,{use mod.widgets.* AisleTask{}}),
            "aisle_scene" => script_eval!(vm,{use mod.widgets.* AisleScene{}}),
            "aisle_run" => script_eval!(vm,{use mod.widgets.* AisleRun{}}),
            "aisle_evidence" => script_eval!(vm,{use mod.widgets.* AisleEvidence{}}),
            _ => return Err(format!("Unknown workbench page {panel}")),
        };
        Ok(Box::new(Panel {
            root: WidgetRef::script_from_value(vm, value),
            page: panel.into(),
            model: Default::default(),
            model_aux: Default::default(),
            theme_rev: 0,
            frame: None,
            draft: None,
            room_preview: None,
            decision_preview: None,
            detailed_trial: None,
            joint_robot: None,
            joint_index: 0,
            last_inspector_highlight: None,
            survey_open: false,
            composer_open: panel == "aisle_scene",
            providers_checked: false,
            worker_aliases: Vec::new(),
            workers_loaded: false,
            history_labels_key: (0, None, 0),
            robot_mode: RobotMode::Model,
            experiment_open:false,
            dora_factory_open:false,
            trial_catalog_open:false,
            task_full_text_open:false,
            run_replay: ReplayCursor::default(),
            run_replay_key: None,
            ev_view_mode: EvidenceViewMode::Both,
            ev_history_open: true,
            ev_aux_cam_inited: false,
            ev_lanes_upload_key: None,
            run_video_dir: None,
            run_video_frames: Vec::new(),
            run_video_shown: None,
            run_video_scan_at: None,
            live_labels_lang_rev: u64::MAX,
            live_gpu_state: Default::default(),
            live_gpu_aux_state: Default::default(),
            arena_bridge: Default::default(),
            project_tree: Default::default(),
            project_tree_key: (usize::MAX, None, u64::MAX),
            run_live_mode: true,
            run_quad_mode: false,
            run_aux_cam_head: false,
            live_settings_open: false,
            live_telemetry_trace: Vec::new(),
            live_telemetry_last_tick: None,
            user_pinned_replay: false,
            was_on_air: false,
            live_session_result_dir: None,
            was_running_local: false,
            run_stage_replay_cursor: ReplayCursor::default(),
            run_stage_replay_key: None,
            run_stage_video_dir: None,
            run_stage_video_frames: Vec::new(),
            run_stage_video_shown: None,
            run_stage_recording: None,
            run_stage_plots_key: None,
            run_preview_key: None,
            run_preview_frame: None,
            user_selected_browser_scenario: false,
            prepared_run: false,
            seen_prepared: None,
            pending_dora_job_finished: false,
            scene_task_count_cache: None,
            ribbon_menu_lang_rev: u64::MAX,
            sim_engine: run_gpu::SimPhysicsEngine::from_env(),
            skills:Default::default(),
            qualification:Default::default(),
        }))
    }
    fn reapply(&self, panel: &str, root: &mut WidgetRef, vm: &mut ScriptVm) {
        let value = match panel {
            "aisle_robot" => script_eval!(vm, { use mod.widgets.* AisleRobot{} }),
            "aisle_task" => script_eval!(vm, { use mod.widgets.* AisleTask{} }),
            "aisle_scene" => script_eval!(vm, { use mod.widgets.* AisleScene{} }),
            "aisle_run" => script_eval!(vm, { use mod.widgets.* AisleRun{} }),
            "aisle_evidence" => script_eval!(vm, { use mod.widgets.* AisleEvidence{} }),
            _ => return,
        };
        root.script_apply(vm, &Apply::ScriptReapply, &mut Scope::empty(), value);
    }
    fn can_disable(&self, b: &dyn Backend) -> Result<(), String> {
        if b.aisle().is_some_and(|w| w.busy()) {
            Err("Stop the active AISLE job first".into())
        } else {
            Ok(())
        }
    }
}
script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*
    let Title=Label{width:Fill text:"" draw_text +:{text_style:mod.widgets.ux.TEXT_H1{}}}
    let Section=Label{width:Fill text:"" draw_text +:{text_style:mod.widgets.ux.TEXT_META{}}}
    let Body=Label{width:Fill max_lines:12 text:""}
    let Card=mod.widgets.ux.Card{padding:16.0 spacing:10.0 flow:Down draw_bg +:{light:mod.widgets.ux.LIGHT border_radius:6.0}}
    let Bar=View{width:Fill height:Fit flow:Right spacing:8.0 align:Align{y:0.5}}
    let Page=View{width:Fill height:Fill flow:Down padding:0 spacing:0}
    let PageBody=View{width:Fill height:Fill flow:Down padding:Inset{left:14 right:14 top:8 bottom:10} spacing:8.0}
    let FormTitle=Label{width:Fill draw_text +:{text_style:mod.widgets.ux.TEXT_TITLE{}}}
    let InlineHeading=Label{
        width:Fill max_lines:1 text_overflow:Ellipsis
        align:Align{x:1.0 y:0.5} margin:Inset{left:8 right:4}
        draw_text +:{
            light:instance(0.0)
            text_style:mod.widgets.ux.FONT_REGULAR{font_size:10.5}
            get_color:fn(){return mix(#x6E7482,#x868D99,self.light)}
        }
    }
    let SubPrimary=mod.widgets.ux.PrimaryButton{
        height:44 min_height:44 padding:Inset{left:14 right:14 top:0 bottom:0}
        draw_bg +:{
            pixel:fn(){
                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                sdf.box(0.5,6.0,self.rect_size.x-1.0,self.rect_size.y-12.0,4.0)
                let base=mix(#x0A84FF,#x007AFF,self.light)
                let press=mix(#x0066CC,#x0055B8,self.light)
                let fill=mix(mix(base,press,self.hover*0.35),press,self.down)
                sdf.fill_keep(mix(fill,mix(#x2A2D34,#xD1D1D6,self.light),self.disabled))
                sdf.stroke(mix(#x64B5FF,#x0055CC,self.light),self.focus*1.4)
                return sdf.result
            }
        }
    }
    let SubTool=mod.widgets.ux.ToolButton{
        height:44 min_height:44 padding:Inset{left:12 right:12 top:0 bottom:0}
        draw_bg +:{
            on:instance(0.0)
            pixel:fn(){
                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                sdf.box(0.5,6.0,self.rect_size.x-1.0,self.rect_size.y-12.0,4.0)
                let base=mix(#x2B2E35,#xFFFFFF,self.light)
                let hov=mix(#x19334D,#xE5F0FF,self.light)
                let dn=mix(#x234263,#xD5E5F9,self.light)
                let active=mix(#x19334D,#xDCEBFF,self.light)
                let idle=mix(mix(base,hov,self.hover),active,self.on)
                let fill=mix(idle,dn,self.down)
                let edge0=mix(mix(#x3E424B,#xD1D1D6,self.light),mix(#x0A84FF,#x007AFF,self.light),self.on)
                let edge=mix(edge0,mix(#x0A84FF,#x007AFF,self.light),self.focus)
                sdf.fill_keep(mix(fill,mix(#x23252A,#xECEEF2,self.light),self.disabled))
                sdf.stroke(edge,1.0)
                return sdf.result
            }
        }
        draw_text +:{
            on:instance(0.0)
            get_color:fn(){
                let idle=mix(#xE5E7EC,#x232933,self.light)
                let active=mix(#x64B5FF,#x0066CC,self.light)
                let c=mix(idle,active,self.on)
                return mix(c,mix(#x7E8490,#x636366,self.light),self.disabled)
            }
        }
    }
    let FormButton=mod.widgets.ux.ToolButton{
        height:44 draw_text +:{text_style:mod.widgets.ux.TEXT_NAV{}}
    }
    let ModeBar=View{width:Fit height:36 flow:Right spacing:2 align:Align{y:0.5}}
    let Mode=FormButton{width:Fit height:44 padding:Inset{left:12 right:12}
        draw_text +:{get_color:fn(){
            let idle=mix(#xAEB5C2,#x4B525E,self.light)
            let active=mix(#x0A84FF,#x007AFF,self.light)
            return mix(idle,active,self.on)
        }}
        draw_bg +:{pixel:fn(){
            let sdf=Sdf2d.viewport(self.pos*self.rect_size)
            sdf.box(0.5,6.0,self.rect_size.x-1.0,self.rect_size.y-12.0,6.0)
            let hov=mix(#x2B2E35,#xE9EFF7,self.light)
            let act=mix(#x19334D,#xDCEBFF,self.light)
            let dn=mix(#x234263,#xD0E3FA,self.light)
            let clear=vec4(hov.xyz,0.0)
            let idle=mix(mix(clear,hov,self.hover),act,self.on)
            sdf.fill_keep(mix(idle,dn,self.down))
            let acc=mix(#x0A84FF,#x007AFF,self.light)
            sdf.stroke(mix(vec4(acc.xyz,0.0),acc,self.focus*(1.0-self.on)),1.0)
            return sdf.result
        }}}
    let ReadyRow=View{
        width:Fill height:Fit flow:Right align:Align{y:0.5} spacing:10
        padding:Inset{left:13 right:13 top:10 bottom:10}
        show_bg:true
        draw_bg +:{
            light:instance(0.0)
            tone:instance(1.0)
            pixel:fn(){
                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,7.0)
                if self.tone > 1.5 {
                    sdf.fill_keep(mix(#x182C42,#xE7F1FF,self.light))
                    sdf.stroke(mix(#x2A5B8E,#x8DBBF8,self.light),1.0)
                } else {
                    sdf.fill_keep(mix(#x2B2E35,#xEEF1F6,self.light))
                    sdf.stroke(mix(#x286640,#x8CD2A3,self.light),1.0)
                }
                return sdf.result
            }
        }
    }
    let FkBox=View{
        width:Fill height:Fit flow:Down spacing:5
        padding:Inset{left:10 right:10 top:8 bottom:8}
        show_bg:true
        draw_bg +:{
            light:instance(0.0)
            near_limit:instance(0.0)
            pixel:fn(){
                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,6.0)
                let bg0=mix(#x2B2E35,#xEEF1F6,self.light)
                let ed0=mix(#x30343D,#xD9DDE5,self.light)
                let bg_w=mix(#x362814,#xFEF3E0,self.light)
                let ed_w=mix(#xB87314,#xD98B1E,self.light)
                sdf.fill_keep(mix(bg0,bg_w,self.near_limit))
                sdf.stroke(mix(ed0,ed_w,self.near_limit),1.0)
                return sdf.result
            }
        }
    }
    let SwitchRow=FormButton{
        width:Fill align:Align{x:0.0 y:0.5} padding:Inset{left:12 right:68}
        draw_bg +:{pixel:fn(){
            let sdf=Sdf2d.viewport(self.pos*self.rect_size)
            sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,4.0)
            let base=mix(#x2B2E35,#xF4F5F8,self.light)
            let hov=mix(#x333740,#xEDF0F5,self.light)
            let edge0=mix(#x3E424B,#x00000000,self.light)
            let focus_c=mix(#x0A84FF,#x007AFF,self.light)
            sdf.fill_keep(mix(base,hov,self.hover))
            sdf.stroke(mix(edge0,focus_c,self.focus),1.2)
            let sx=self.rect_size.x-53.0
            sdf.box(sx,10.0,42.0,24.0,12.0)
            let track_off=mix(#x4C515C,#x939AA5,self.light)
            let track_on=mix(#x30D158,#x13774B,self.light)
            sdf.fill(mix(track_off,track_on,self.on))
            sdf.circle(sx+12.0+18.0*self.on,22.0,9.5)
            sdf.fill(#xFFFFFF)
            return sdf.result
        }}
        draw_text +:{get_color:fn(){return mix(#xF5F5F7,#x28303D,self.light)}}
    }
    let PreviewRobot=RobotView{
        width:Fill height:Fill keyboard_controls:false
        sky_zenith:#(if frame::light_mode() > 0.5 { vec4(0.882, 0.910, 0.949, 1.0) } else { vec4(0.102, 0.114, 0.141, 1.0) })
        sky_horizon:#(if frame::light_mode() > 0.5 { vec4(0.961, 0.969, 0.980, 1.0) } else { vec4(0.153, 0.173, 0.212, 1.0) })
        ground_color:#(if frame::light_mode() > 0.5 { vec4(0.898, 0.914, 0.937, 1.0) } else { vec4(0.125, 0.137, 0.169, 1.0) })
        ground2_color:#(if frame::light_mode() > 0.5 { vec4(0.898, 0.914, 0.937, 1.0) } else { vec4(0.125, 0.137, 0.169, 1.0) })
        grid_color:#(if frame::light_mode() > 0.5 { vec4(0.624, 0.667, 0.741, 1.0) } else { vec4(0.243, 0.271, 0.325, 1.0) })
    }
    let InstructionInputBase=TextInput{
        width:Fill height:Fit is_multiline:true
        padding:Inset{left:10 right:10 top:8 bottom:8} draw_text.text_style.font_size:13.0
        draw_bg +:{
            light:instance(0.0)
            pixel:fn(){
                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                sdf.box(1.0,1.0,self.rect_size.x-2.0,self.rect_size.y-2.0,6.0)
                let fill=mix(#x1A1C21,#xF9FAFC,self.light)
                let edge0=mix(#x3A3E48,#xC7CCD4,self.light)
                let accent=mix(#x0A84FF,#x007AFF,self.light)
                sdf.fill_keep(fill) sdf.stroke(mix(edge0,accent,self.focus),1.3)
                return sdf.result
            }
        }
    }
    let SubHeaderBar=View{
        width:Fill height:44 flow:Right spacing:8.0 align:Align{y:0.5}
        padding:Inset{left:16 right:16 top:0 bottom:0}
        show_bg:true
        draw_bg +:{
            light:instance(0.0)
            pixel:fn(){
                let base=mix(#x18191D,#xF2F2F7,self.light)
                let edge=mix(#x272A31,#xDFE2E8,self.light)
                let t=step(self.rect_size.y-1.0,self.pos.y*self.rect_size.y)
                return mix(base,edge,t)
            }
        }
    }
    mod.widgets.AisleTask=Page{
        sub_bar := RibbonBar{
            task_menu := RibbonMenu{labels:["Task" "Open task file…" "Save task file as…" "Synthesize with Agent" "Generate baseline" "Open Learn & Verify"]}
            RibbonSep{}
            ModeBar{
                select_scene := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/room.svg") text:"Scene binding"}
                task_controller := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/active-tool.svg") text:"Controller"}
                skill_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/assets.svg") text:"Skill library"}
            }
            task_ribbon_sep := RibbonSep{}
            task_ribbon_actions := View{width:Fit height:Fit flow:Right spacing:3 align:Align{y:0.5}
                task_ribbon_ai := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/edit-mode.svg") text:"AI Policy"}
                task_ribbon_base := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/gear.svg") text:"Quick baseline"}
                task_ribbon_rsi := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/loop.svg") text:"Auto-RSI"}
            }
            task_heading := InlineHeading{text:"Robot task"}
            next_run := RibbonPrimary{visible:true draw_icon.svg:crate_resource("self:resources/modeling/play.svg") text:"Open Run"}
        }
        context_label := Section{visible:false}
        PageBody{
        binding_banner := Card{visible:false width:Fill height:Fit flow:Right align:Align{y:0.5} padding:Inset{left:14 right:14 top:9 bottom:9} spacing:10
            binding_status := Body{width:Fill max_lines:2}
            edit_binding_btn := mod.widgets.ux.ToolButton{height:30 min_height:30 text:"Edit binding…"}
        }
        binding_stale := mod.widgets.ux.Card{visible:false width:Fill height:Fit padding:10 spacing:4 flow:Down draw_bg +:{light:mod.widgets.ux.LIGHT border_radius:8.0}
            Label{width:Fill max_lines:2 text:"Scene binding changed — prepare a matching controller before opening Run." draw_text +:{color:#(if frame::light_mode() > 0.5 { vec4(0.600, 0.388, 0.0, 1.0) } else { vec4(1.0, 0.702, 0.251, 1.0) }) text_style:mod.widgets.ux.FONT_MEDIUM{font_size:12}}}
        }
        skill_panel := View{visible:false width:Fill height:Fit flow:Down spacing:6
            Bar{spacing:5
                skill_filter_all := mod.widgets.ux.ToolButton{height:28 min_height:28 text:"All"}
                skill_filter_dora := mod.widgets.ux.ToolButton{height:28 min_height:28 text:"Dora Frozen"}
                skill_filter_spec := mod.widgets.ux.ToolButton{height:28 min_height:28 text:"SPEC"}
                skill_filter_baseline := mod.widgets.ux.ToolButton{height:28 min_height:28 text:"Baselines"}
                View{width:Fill height:1}
                skill_evolve_rsi := mod.widgets.ux.PrimaryButton{height:28 min_height:28 text:"Evolve in Auto-RSI →"}
            }
            Bar{skill_sources := AisleChoice{width:Fill draw_text +:{max_lines:1 text_overflow:Ellipsis}} skill_use := mod.widgets.ux.PrimaryButton{height:32 min_height:32 text:"Pin & Prepare"} skill_clear := mod.widgets.ux.ToolButton{height:32 min_height:32 text:"Use direct AISLE"} skill_refresh := mod.widgets.ux.ToolButton{height:32 min_height:32 text:"Refresh"}}
            skill_contract := Body{max_lines:4} skill_status := Body{max_lines:3}}
        skill_applied := Body{visible:false max_lines:1}
        project_task := TaskBinding{visible:false}
        row := View{width:Fill height:Fill flow:Right spacing:12.0
            editor := Card{width:394 height:Fill padding:0
                form_scroll := ScrollYView{width:Fill height:Fill flow:Down padding:12 spacing:5
                    scroll_bars +:{scroll_bar_y +:{bar_size:8.0 bar_side_margin:2.0}}
                    Bar{spacing:5
                        FormTitle{width:Fill text:"Controller prompt" margin:Inset{top:0}}
                        task_open_file_btn := mod.widgets.ux.IconButton{visible:false width:28 height:24 min_height:24 a11y_name:"Open task file" draw_icon.svg:crate_resource("self:resources/modeling/folder.svg")}
                        task_save_file_btn := mod.widgets.ux.IconButton{visible:false width:28 height:24 min_height:24 a11y_name:"Save task as" draw_icon.svg:crate_resource("self:resources/modeling/save-as.svg")}
                        expand_instruction_btn := mod.widgets.ux.IconButton{width:28 height:24 min_height:24 a11y_name:"Expand full task text" draw_icon.svg:crate_resource("self:resources/modeling/expand.svg")}
                    }
                    instruction := InstructionInputBase{
                        draw_bg +:{light:mod.widgets.ux.LIGHT}
                        empty_text:"Describe the robot task"}
                    onboard := SwitchRow{height:32 text:"Onboard RGB off"}
                    task_video_bar := Bar{visible:false
                        task_record_toggle := SwitchRow{width:Fill height:32 text:"Video trace · On"}
                        task_video_fps_btn := FormButton{width:Fit height:32 text:"20 fps"}
                    }
                    task_file_note := Body{visible:false max_lines:4}
                    author_hint := Section{visible:false text:""}
                    codex := FormButton{width:Fill height:36 text:"Ask Codex"
                        draw_bg +:{promote:instance(1.0) pixel:fn(){
                            let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                            sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,4.0)
                            let base=mix(#x2B2E35,#xFFFFFF,self.light)
                            let hov=mix(#x19334D,#xE5F0FF,self.light)
                            let dn=mix(#x234263,#xD5E5F9,self.light)
                            let normal=mix(mix(base,hov,self.hover*0.5),dn,self.down)
                            let accent_base=mix(#x0A84FF,#x007AFF,self.light)
                            let accent_press=mix(#x0066CC,#x0055B8,self.light)
                            let accent=mix(mix(accent_base,accent_press,self.hover*0.35),accent_press,self.down)
                            let fill=mix(normal,accent,self.promote)
                            sdf.fill_keep(mix(fill,mix(#x25272D,#xE5E5EA,self.light),self.disabled))
                            let edge0=mix(#x3E424B,#xD1D1D6,self.light)
                            sdf.stroke(mix(mix(edge0,accent_base,self.promote),mix(#x64B5FF,#x0060CC,self.light),self.focus),1.0)
                            return sdf.result
                        }}
                        draw_text +:{promote:instance(1.0) text_style:mod.widgets.ux.FONT_MEDIUM{font_size:14} get_color:fn(){
                            let idle=mix(mix(#xE5E7EC,#x232933,self.light),#xFFFFFF,self.promote)
                            return mix(idle,mix(#x7E8490,#x636366,self.light),self.disabled)
                        }}
                    }
                    reference := FormButton{width:Fill height:36 text:"Generate baseline"
                        draw_bg +:{promote:instance(0.0) pixel:fn(){
                            let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                            sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,4.0)
                            let base=mix(#x2B2E35,#xFFFFFF,self.light)
                            let hov=mix(#x19334D,#xE5F0FF,self.light)
                            let dn=mix(#x234263,#xD5E5F9,self.light)
                            let normal=mix(mix(base,hov,self.hover*0.5),dn,self.down)
                            let accent_base=mix(#x0A84FF,#x007AFF,self.light)
                            let accent_press=mix(#x0066CC,#x0055B8,self.light)
                            let accent=mix(mix(accent_base,accent_press,self.hover*0.35),accent_press,self.down)
                            let fill=mix(normal,accent,self.promote)
                            sdf.fill_keep(mix(fill,mix(#x25272D,#xE5E5EA,self.light),self.disabled))
                            let edge0=mix(#x3E424B,#xD1D1D6,self.light)
                            sdf.stroke(mix(mix(edge0,accent_base,self.promote),mix(#x64B5FF,#x0060CC,self.light),self.focus),1.0)
                            return sdf.result
                        }}
                        draw_text +:{promote:instance(0.0) get_color:fn(){
                            let idle=mix(mix(#xE5E7EC,#x232933,self.light),#xFFFFFF,self.promote)
                            return mix(idle,mix(#x7E8490,#x636366,self.light),self.disabled)
                        }}
                    }
                    Bar{spacing:6
                        open_skill_library := mod.widgets.ux.ToolButton{width:Fill height:30 min_height:30 text:"Choose skill…"}
                        open_skill_factory := mod.widgets.ux.ToolButton{width:Fill height:30 min_height:30 text:"Auto-RSI Evolve →"}
                    }
                    controller_section := View{width:Fill height:Fit flow:Down spacing:5
                        Bar{spacing:5
                            FormTitle{width:Fill text:"Prepared controller"}
                            revision_history := Bar{width:Fit spacing:4
                                older := mod.widgets.ux.IconButton{width:28 height:26 min_height:26 a11y_name:"Earlier controller revision" draw_icon.svg:crate_resource("self:resources/modeling/chevron-left.svg")}
                                newer := mod.widgets.ux.IconButton{width:28 height:26 min_height:26 a11y_name:"Later controller revision" draw_icon.svg:crate_resource("self:resources/modeling/chevron-right.svg")}
                            }
                        }
                        detail := Body{max_lines:0}
                        revision_actions := Bar{revise_codex := mod.widgets.ux.ToolButton{width:Fill height:30 min_height:30 text:"Revise · Codex"}}
                    }
                }
            }
            model_card := Card{width:Fill height:Fill Bar{preview_title := FormTitle{} review_controller := FormButton{text:"Review changes"}}
                author_inputs := Body{max_lines:2}
                diff_scroll := ScrollYView{width:Fill height:Fill flow:Down controller_changes := Body{max_lines:0}}
                model_loading := Body{visible:false}
                robot := PreviewRobot{} onboard_photo := VideoPlayer{width:Fill height:Fill}}
        }
        status := Body{visible:false}
        }
    }
    mod.widgets.AisleRobot=Page{
        sub_bar := RibbonBar{
            robot_menu := RibbonMenu{labels:["Robot" "Adora Nano · Dual-Arm (17 DOF)" "Unitree G1 · Humanoid (29 DOF)" "Inspect URDF model" "Clear camera override"]}
            RibbonSep{}
            ModeBar{
                robot_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/object.svg") text:"Model"}
                joint_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/rotate.svg") text:"Joint limits"}
                cameras_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/eye.svg") text:"Cameras"}
                hardware_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/pulse.svg") text:"Hardware"}
            }
            RibbonSep{}
            robot_ribbon_inspect := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/search.svg") text:"Inspect"}
            robot_heading := InlineHeading{text:"Robot setup"}
            next_scene := RibbonPrimary{draw_icon.svg:crate_resource("self:resources/modeling/room.svg") text:"Open Scene"}
        }
        context_label := Section{visible:false}
        PageBody{
        row := View{width:Fill height:Fill flow:Right spacing:12
            model_card := Card{width:Fill height:Fill
                Bar{
                    FormTitle{width:Fill max_lines:1 text_overflow:Ellipsis text:"URDF 3D Preview"}
                    Section{width:Fit max_lines:1 text:"Drag to orbit · Scroll to zoom"}
                }
                model_loading := Body{visible:false}
                robot := PreviewRobot{tint_selected_links:true}
            }
            inspector := Card{width:340 height:Fill padding:0
                fixture_scroll := ScrollYView{width:Fill height:Fill flow:Down padding:16 spacing:10
                    FormTitle{text:"Robot setup"}
                    robot_choice := AisleChoice{width:Fill height:44 draw_text +:{max_lines:1 text_overflow:Ellipsis} labels:["Adora Nano · Dual-Arm (17 DOF)" "Unitree G1 · Humanoid (29 DOF)"]}
                    fixture_controls := View{width:Fill height:Fit flow:Down spacing:8
                        Section{text:"Kinematics summary"}
                        detail := Body{max_lines:4}
                        Bar{
                            urdf_ok_chip := mod.widgets.ux.MockupChip{draw_bg +:{tone:1.0} chip_text +:{text:"✓ URDF verified" draw_text +:{tone:1.0}}}
                            inspect := FormButton{height:34 text:"Inspect model"}
                        }
                    }
                    joint_card := View{visible:false width:Fill height:Fit flow:Down spacing:10
                        Bar{
                            FormTitle{width:Fill text:"Interactive FK Joint Sliders"}
                            urdf_fk_chip := mod.widgets.ux.MockupChip{draw_bg +:{tone:4.0} chip_text +:{text:"URDF" draw_text +:{tone:4.0}}}
                        }
                        joint_query := TextInput{width:Fill height:36 empty_text:"Filter by joint name"}
                        joint_count := Body{}
                        Bar{joint_previous := mod.widgets.ux.ToolButton{text:"Previous"} joint_next := mod.widgets.ux.ToolButton{text:"Next"}}
                        fk_box := FkBox{
                            Bar{
                                joint_name := Section{width:Fill}
                                joint_pose_val := Label{width:Fit max_lines:1 text:"" draw_text +:{light:instance(0.0) text_style:mod.widgets.ux.FONT_MEDIUM{font_size:11.0} get_color:fn(){return mix(#x32D5C8,#x0F9D92,self.light)}}}
                            }
                            joint_slider := Slider{
                                width:Fill height:28 min:0 max:1 default:0.5
                                text_input +:{visible:false}
                                draw_bg +:{
                                    color:#(if frame::light_mode() > 0.5 { vec4(0.847, 0.882, 0.922, 1.0) } else { vec4(0.204, 0.220, 0.259, 1.0) })
                                    color_hover:#(if frame::light_mode() > 0.5 { vec4(0.800, 0.847, 0.902, 1.0) } else { vec4(0.247, 0.267, 0.314, 1.0) })
                                    color_focus:#(if frame::light_mode() > 0.5 { vec4(0.800, 0.847, 0.902, 1.0) } else { vec4(0.247, 0.267, 0.314, 1.0) })
                                    color_drag:#(if frame::light_mode() > 0.5 { vec4(0.761, 0.820, 0.886, 1.0) } else { vec4(0.278, 0.302, 0.357, 1.0) })
                                    val_color:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.478, 1.0, 1.0) } else { vec4(0.039, 0.518, 1.0, 1.0) })
                                    val_color_hover:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.400, 0.850, 1.0) } else { vec4(0.250, 0.620, 1.0, 1.0) })
                                    val_color_focus:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.478, 1.0, 1.0) } else { vec4(0.039, 0.518, 1.0, 1.0) })
                                    val_color_drag:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.400, 0.850, 1.0) } else { vec4(0.250, 0.620, 1.0, 1.0) })
                                    handle_color:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.478, 1.0, 1.0) } else { vec4(0.392, 0.710, 1.0, 1.0) })
                                    handle_color_hover:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.360, 0.800, 1.0) } else { vec4(0.550, 0.800, 1.0, 1.0) })
                                    handle_color_focus:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.478, 1.0, 1.0) } else { vec4(0.392, 0.710, 1.0, 1.0) })
                                    handle_color_drag:#(if frame::light_mode() > 0.5 { vec4(0.0, 0.360, 0.800, 1.0) } else { vec4(0.550, 0.800, 1.0, 1.0) })
                                    border_color:#(if frame::light_mode() > 0.5 { vec4(0.796, 0.835, 0.882, 1.0) } else { vec4(0.243, 0.259, 0.294, 1.0) })
                                    border_color_2:#(if frame::light_mode() > 0.5 { vec4(0.796, 0.835, 0.882, 1.0) } else { vec4(0.243, 0.259, 0.294, 1.0) })
                                }
                            }
                            Bar{
                                joint_bounds_lo := Section{width:Fill text:""}
                                joint_bounds_hi := Section{width:Fit text:""}
                            }
                        }
                        joint_reset := mod.widgets.ux.ToolButton{width:Fill height:34 text:"↺ Reset pose"}
                        joint_detail := Body{max_lines:0}
                    }
                    calibration := View{visible:false width:Fill height:Fit flow:Down spacing:10
                        FormTitle{text:"Onboard Camera Mounts"} calibration_detail := Body{max_lines:0}
                        Bar{calibration_path := TextInput{width:Fill height:44 empty_text:"Camera survey JSON"} browse_calibration := mod.widgets.ux.ToolButton{height:44 text:"Browse…"}}
                        import_calibration := FormButton{text:"Import camera survey"}
                        clear_calibration := FormButton{text:"Clear robot override"}
                    }
                }
            }
        }
        device := Card{width:Fill height:Fill
            device_title := Title{}
            device_info := Body{}
            device_endpoint := TextInput{width:Fill height:34 empty_text:"Network interface and DDS domain, e.g. en0@0"}
            Bar{device_replay := mod.widgets.ux.PrimaryButton{text:"Replay through DDS"} device_listen := mod.widgets.ux.ToolButton{text:"Observe device"} device_stop := mod.widgets.ux.StopButton{text:"Stop"}}
            run_preflight_trial := FormButton{text:"Open Run"}
            device_result := Body{}
            device_folder := mod.widgets.ux.ToolButton{text:"Open preflight folder"}
        }
        status := Body{visible:false}
        }
    }
    mod.widgets.AisleScene=Page{
        scene_modes := RibbonBar{
            ModeBar{
                composer_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/room.svg") text:"Layout"}
                asset_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/assets.svg") text:"Photos & assets"}
                conditions_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/gear.svg") text:"Physics"}
            }
            scene_heading := InlineHeading{text:"Scene editor"}
            next_task := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/edit-mode.svg") text:"Open Task"}
            create_bound_task := RibbonPrimary{visible:false draw_icon.svg:crate_resource("self:resources/modeling/plus.svg") text:"Create task"}
        }
        context_label := Section{visible:false}
        project_survey := SurveyPane{visible:false padding:Inset{left:16 right:16 top:10 bottom:10}}
        composer := SceneEditorPane{visible:false}
        row := View{width:Fill height:Fill flow:Right spacing:12.0 padding:Inset{left:16 right:16 top:12 bottom:12}
            inspector := Card{width:Fill height:Fill padding:0.0
                fixture_scroll := ScrollYView{width:Fill height:Fill flow:Down padding:16.0 spacing:12.0
                FormTitle{text:"Simulation conditions"}
                fixture_kind := Body{}
                physics_fixture_bar := Bar{
                    standard := SubTool{text:"Standard"}
                    compliant := SubTool{text:"Compliant"}
                }
                fixture := Body{max_lines:16}
                room_env_section := View{visible:false width:Fill height:Fit flow:Down spacing:6.0
                    Section{text:"Room environment"}
                    Bar{Section{width:140 text:"Ambient R G B (0–1)"} room_ambient := TextInput{width:Fill height:34 empty_text:"Use scene default"}}
                    Bar{Section{width:140 text:"Floor friction (0–2)"} room_friction := TextInput{width:Fill height:34 empty_text:"Use scene default"}}
                    save_environment := mod.widgets.ux.ToolButton{text:"Save environment"}
                }
                }
            }
        }
        status := Body{visible:false}
    }
    mod.widgets.AisleRun=Page{
        sub_bar := RibbonBar{
            ModeBar{
                local_run := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/play.svg") text:"Sim Manager"}
                dora_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/loop.svg") text:"RSI Experiments"}
                experiment_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/filter.svg") text:"Experiments"}
            }
            run_heading := InlineHeading{text:"Simulation Manager"}
            workers := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/globe.svg") text:"Remote worker"}
            dora_open_evidence := RibbonBtn{visible:false draw_icon.svg:crate_resource("self:resources/modeling/export.svg") text:"Export & Sign-off →"}
        }
        context_label := Section{visible:false}
        PageBody{
        run_shell := View{width:Fill height:Fill flow:Right spacing:0
        scene_browser := SceneTaskBrowser{}
        run_workspace := View{width:Fill height:Fill flow:Down spacing:0
        experiment_pane := ExperimentPane{visible:false}
        dora_factory_pane := DoraFactoryPane{visible:false}
        normal_run := View{width:Fill height:Fill flow:Down spacing:8
        empty_run := Card{visible:false width:Fill height:Fit spacing:10 padding:18
            FormTitle{text:"Pre-Flight Readiness Checklist"}
            ready_row_robot := ReadyRow{
                ready_robot := Body{width:Fill max_lines:2}
                review_robot_empty := mod.widgets.ux.ToolButton{height:34 min_height:34 text:"Review"}
            }
            ready_row_scene := ReadyRow{
                ready_scene := Body{width:Fill max_lines:2}
                review_scene_empty := mod.widgets.ux.ToolButton{height:34 min_height:34 text:"Edit"}
            }
            ready_row_task := ReadyRow{
                draw_bg +:{tone:2.0}
                ready_task := Body{width:Fill max_lines:2}
                prepare_run := mod.widgets.ux.PrimaryButton{height:44 min_height:44 text:"Open Task"}
            }
        }
        sim_control_bar := Card{width:Fill height:Fit padding:Inset{left:10 right:12 top:7 bottom:7} spacing:8 flow:Right align:Align{y:0.5}
            stage_sidebar_toggle := mod.widgets.ux.IconButton{
                visible: false
                width: 26 height: 26 min_height: 26
                padding: 0.0 spacing: 0.0
                a11y_name: "Show Scene & Task Navigator (Cmd+\\)"
                icon_walk: Walk{width: 14.5 height: 14.5}
                draw_icon.svg: crate_resource("self:resources/modeling/sidebar-left.svg")
                draw_bg +: {
                    light: mod.widgets.ux.LIGHT
                    pixel: fn() {
                        let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                        sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 5.5)
                        let hov = mix(#x2B303B, #xE8ECF4, self.light)
                        let dn = mix(#x1F3550, #xD7E6FA, self.light)
                        let base = vec4(hov.rgb, self.hover * 0.9)
                        sdf.fill(mix(base, dn, self.down))
                        return sdf.result
                    }
                }
            }
            sim_state_chip := mod.widgets.ux.MockupChip{
                draw_bg +:{tone:0.0}
                chip_text +:{text:"Ready" draw_text +:{tone:0.0}}
            }
            run_context_label := Label{
                width:Fill height:Fit max_lines:1 text_overflow:Ellipsis
                draw_text +:{
                    light:mod.widgets.ux.LIGHT
                    text_style:mod.widgets.ux.FONT_MEDIUM{font_size:12.5}
                    get_color:fn(){return mix(#xEEF1F6,#x1E2530,self.light)}
                }
                text:""
            }
            live_transport := Bar{width:Fit spacing:6
            start_run := mod.widgets.ux.IconButton{width:34 height:34 min_height:34 a11y_name:"Start or re-run simulation"
                draw_icon.svg:crate_resource("self:resources/modeling/play.svg")
                draw_bg +:{promote:instance(1.0) pixel:fn(){
                    let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                    sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,4.0)
                    let base=mix(#x2B2E35,#xFFFFFF,self.light)
                    let hov=mix(#x19334D,#xE5F0FF,self.light)
                    let dn=mix(#x234263,#xD5E5F9,self.light)
                    let normal=mix(mix(base,hov,self.hover*0.5),dn,self.down)
                    let accent_base=mix(#x0A84FF,#x007AFF,self.light)
                    let accent_press=mix(#x0066CC,#x0055B8,self.light)
                    let accent=mix(mix(accent_base,accent_press,self.hover*0.35),accent_press,self.down)
                    let fill=mix(normal,accent,self.promote)
                    sdf.fill_keep(mix(fill,mix(#x25272D,#xE5E5EA,self.light),self.disabled))
                    let edge0=mix(#x3E424B,#xD1D1D6,self.light)
                    sdf.stroke(mix(mix(edge0,accent_base,self.promote),mix(#x64B5FF,#x0060CC,self.light),self.focus),1.0)
                    return sdf.result
                }}
            }
            pause_run := mod.widgets.ux.IconButton{width:34 height:34 min_height:34 a11y_name:"Pause or resume simulation" draw_icon.svg:crate_resource("self:resources/modeling/pause.svg")}
            restart_run := mod.widgets.ux.IconButton{width:34 height:34 min_height:34 a11y_name:"Restart simulation from beginning" draw_icon.svg:crate_resource("self:resources/modeling/refresh.svg")}
            stop_run := mod.widgets.ux.StopIconButton{width:34 height:34 min_height:34 a11y_name:"Stop simulation" draw_icon.svg:crate_resource("self:resources/modeling/stop.svg")}
            run_record_video := mod.widgets.ux.ToolButton{width:Fit height:30 min_height:30 padding:Inset{left:8 right:8 top:0 bottom:0} text:"● Trace On"}
            run_record_fps := mod.widgets.ux.ToolButton{width:Fit height:30 min_height:30 padding:Inset{left:7 right:7 top:0 bottom:0} text:"20 fps"}
            }
            live_skill_bar := Bar{visible:false width:Fit spacing:6
                run_live_skill_btn := mod.widgets.ux.PrimaryButton{height:30 min_height:30 padding:Inset{left:11 right:11 top:0 bottom:0} text:"▶ Run skill live"}
                goto_learn_btn := mod.widgets.ux.ToolButton{height:30 min_height:30 padding:Inset{left:10 right:10 top:0 bottom:0} text:"✦ RSI Experiments →"}
                stop_live_skill_btn := mod.widgets.ux.StopIconButton{visible:false width:30 height:30 min_height:30 a11y_name:"Stop live skill run" draw_icon.svg:crate_resource("self:resources/modeling/stop.svg")}
            }
            engine_switch_bar := Bar{width:Fit spacing:4 align:Align{y:0.5}
                engine_choice := AisleChoice{width:132 height:28 draw_text +:{max_lines:1 text_overflow:Ellipsis}
                    labels:["Nexus 3D" "MuJoCo 3.11"]}
            }
            switch_to_live_btn := RibbonPrimary{visible:false draw_icon.svg:crate_resource("self:resources/modeling/play.svg") text:"● Watch Live · ON AIR"}
            run_rerun_btn := mod.widgets.ux.PrimaryButton{visible:false height:28 min_height:28 padding:Inset{left:11 right:11 top:0 bottom:0} text:"▶ Re-run"}
            readiness := Bar{width:Fit check_robot := FormButton{height:30 min_height:30 text:"Review robot"} check_scene := FormButton{height:30 min_height:30 text:"Review scene"}}
            open_evidence := RibbonBtn{visible:false draw_icon.svg:crate_resource("self:resources/modeling/export.svg") text:"Export & Sign-off →"}
        }
        run_replay_wrap := View{visible:false width:Fill height:Fill flow:Down spacing:8
            run_replay_top := View{width:Fill height:Fill flow:Right spacing:8
                run_replay_card := Card{width:Fill height:Fill spacing:6 padding:10
                    Bar{spacing:6
                        run_replay_heading := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:"3D Replay"}
                        replay_layout_single := mod.widgets.ux.ToolButton{height:26 min_height:26 padding:Inset{left:8 right:8 top:0 bottom:0} text:"3D"}
                        replay_layout_quad := mod.widgets.ux.ToolButton{height:26 min_height:26 padding:Inset{left:8 right:8 top:0 bottom:0} text:"⊞ 2×2"}
                    }
                    run_replay_view := MetalReplayView{width:Fill height:Fill show_scrubber:true compact_cam_labels:true}
                }
                run_replay_curve_card := Card{visible:false width:Fill height:Fill spacing:4 padding:10
                    Bar{spacing:6
                        run_replay_curve_title := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:"Synchronized Telemetry Timeline"}
                        run_replay_scale_end := Section{width:Fit text:""}
                    }
                    replay_lanes_box := View{width:Fill height:Fill flow:Down spacing:4
                        replay_lane_0 := View{width:Fill height:Fill flow:Down spacing:1
                            Bar{spacing:6
                                replay_lbl_0 := Section{width:Fit text:"Left Arm"}
                                replay_val_0 := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                            }
                            replay_plot_0 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                        }
                        replay_lane_1 := View{width:Fill height:Fill flow:Down spacing:1
                            Bar{spacing:6
                                replay_lbl_1 := Section{width:Fit text:"Right Arm"}
                                replay_val_1 := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                            }
                            replay_plot_1 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                        }
                        replay_lane_2 := View{width:Fill height:Fill flow:Down spacing:1
                            Bar{spacing:6
                                replay_lbl_2 := Section{width:Fit text:"Grippers"}
                                replay_val_2 := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                            }
                            replay_plot_2 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                        }
                        replay_lane_3 := View{width:Fill height:Fill flow:Down spacing:1
                            Bar{spacing:6
                                replay_lbl_3 := Section{width:Fit text:"Base & Head"}
                                replay_val_3 := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                            }
                            replay_plot_3 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                        }
                        replay_lane_4 := View{width:Fill height:Fill flow:Down spacing:1
                            Bar{spacing:6
                                replay_lbl_4 := Section{width:Fit text:"Tracking Error"}
                                replay_val_4 := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                            }
                            replay_plot_4 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                        }
                    }
                    run_replay_scale_start := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                }
            }
            run_report_card := Card{width:Fill height:Fit padding:Inset{left:12 right:12 top:8 bottom:8} spacing:6
                Bar{
                    run_report_title := FormTitle{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                    run_diagnose_btn := mod.widgets.ux.ToolButton{visible:false height:28 min_height:28 text:"✦ Diagnose & Fix"}
                    run_open_folder_btn := mod.widgets.ux.IconButton{width:30 height:28 min_height:28 a11y_name:"Open run folder" draw_icon.svg:crate_resource("self:resources/modeling/folder.svg")}
                }
                run_report_scroll := ScrollYView{width:Fill height:96 flow:Down
                    scroll_bars +:{scroll_bar_y +:{bar_size:8.0 bar_side_margin:2.0}}
                    run_report_detail := Body{max_lines:0 text:""}
                }
            }
        }
        row := View{width:Fill height:Fill flow:Right spacing:10.0
            live_stage_col := View{width:Fill height:Fill flow:Down spacing:8
                live_top_row := View{width:Fill height:Fill flow:Right spacing:8
                    viewport := Card{width:Fill height:Fill spacing:6 padding:10
                        live_view_bar := Bar{spacing:6
                            camera_label := Section{width:Fill max_lines:1 text_overflow:Ellipsis}
                            live_layout_single := mod.widgets.ux.ToolButton{height:26 min_height:26 padding:Inset{left:8 right:8 top:0 bottom:0} text:"3D"}
                            live_layout_quad := mod.widgets.ux.ToolButton{height:26 min_height:26 padding:Inset{left:8 right:8 top:0 bottom:0} text:"⊞ 2×2"}
                            live_window_choice := AisleChoice{width:118 height:26 draw_text +:{max_lines:1 text_overflow:Ellipsis}
                                labels:["Operator 3/4" "Top-down" "Side profile" "Robot head"]}
                            live_settings_btn := mod.widgets.ux.ToolButton{height:26 min_height:26 padding:Inset{left:8 right:8 top:0 bottom:0} text:"⚙"}
                            sneak_btn := mod.widgets.ux.ToolButton{visible:false height:26 min_height:26 text:"Sneak peek"}
                        }
                        live_settings_bar := Bar{visible:false spacing:6
                            live_settings_lbl := Section{width:Fit text:"Refresh:"}
                            live_mode_choice := AisleChoice{width:136 height:26 draw_text +:{max_lines:1 text_overflow:Ellipsis}
                                labels:["Live view" "Sneak view" "Headless (Off)"]}
                            live_cadence_basis := mod.widgets.ux.ToolButton{width:Fit height:26 min_height:26 text:"By FPS"}
                            live_cadence_rate := mod.widgets.ux.ToolButton{width:Fit height:26 min_height:26 text:"20 fps"}
                            View{width:Fill height:1}
                        }
                        live_off_hint := Body{visible:false max_lines:3 text:""}
                        live_gpu := PreviewRobot{
                            width:Fill height:Fill
                            // Warm neutral indoor studio IBL so room walls and furniture have realistic bounce lighting.
                            sky_zenith: #xC2CCD9
                            sky_horizon: #xE0E6EE
                            ground_color: #x8A8F99
                            ground2_color: #x8A8F99
                        }
                        camera := VideoPlayer{visible:false width:Fill height:Fill}
                        live_compact_telemetry := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                    }
                    live_quad_aux_card := Card{visible:false width:Fill height:Fill spacing:6 padding:10
                        Bar{spacing:6
                            live_aux_title := Section{width:Fill max_lines:1 text:"Secondary View"}
                            live_aux_cam_top := mod.widgets.ux.ToolButton{height:24 min_height:24 padding:Inset{left:7 right:7 top:0 bottom:0} text:"Top-down"}
                            live_aux_cam_head := mod.widgets.ux.ToolButton{height:24 min_height:24 padding:Inset{left:7 right:7 top:0 bottom:0} text:"Head"}
                        }
                        live_gpu_aux := PreviewRobot{
                            width:Fill height:Fill
                            sky_zenith: #xC2CCD9
                            sky_horizon: #xE0E6EE
                            ground_color: #x8A8F99
                            ground2_color: #x8A8F99
                        }
                    }
                }
                live_quad_bottom := View{visible:false width:Fill height:210 flow:Right spacing:8
                    live_quad_curve_card := Card{width:Fill height:Fill spacing:4 padding:10
                        Bar{spacing:6
                            live_curve_title := Section{width:Fill max_lines:1 text:"Live Telemetry Curve"}
                            live_curve_stat := Section{width:Fit max_lines:1 text:""}
                        }
                        run_live_spark := Spark{width:Fill height:Fill}
                        live_curve_foot := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                    }
                    live_quad_diag_card := Card{width:Fill height:Fill spacing:4 padding:10
                        Bar{spacing:6
                            measure_label := Section{width:Fill max_lines:1 text:""}
                            quad_open_rsi_btn := mod.widgets.ux.ToolButton{height:24 min_height:24 padding:Inset{left:8 right:8 top:0 bottom:0} text:"✦ RSI →"}
                        }
                        ScrollYView{width:Fill height:Fill flow:Down
                            scroll_bars +:{scroll_bar_y +:{bar_size:6.0 bar_side_margin:2.0}}
                            detail := Body{width:Fill max_lines:0 text:""}
                        }
                    }
                }
            }
            fleet_controls := Card{width:310 height:Fill padding:0
                fleet_scroll := ScrollYView{width:Fill height:Fill flow:Down padding:12 spacing:6
                    Section{text:"Registered worker"}
                    worker_choice := AisleChoice{width:Fill}
                    Section{text:"Worker connection"}
                    node := TextInput{width:Fill height:34 empty_text:"local or configured SSH worker"}
                    Bar{connect := mod.widgets.ux.ToolButton{text:"Connect"} refresh := mod.widgets.ux.ToolButton{text:"Refresh"}}
                    capacity := Body{}
                    Bar{clock := mod.widgets.ux.ToolButton{text:"Sim time"} period := mod.widgets.ux.ToolButton{text:"RGB / 1 s"}}
                    Bar{queue_stream := mod.widgets.ux.PrimaryButton{text:"Stream run"} queue_background := mod.widgets.ux.ToolButton{text:"Background run"}}
                    Section{text:"Selected job"} job_detail := Body{}
                    Bar{older_job := mod.widgets.ux.ToolButton{text:"Previous"} newer_job := mod.widgets.ux.ToolButton{text:"Next"} sample_job := mod.widgets.ux.ToolButton{text:"Snapshot"}}
                    Bar{cancel_job := mod.widgets.ux.StopButton{text:"Cancel job"} fetch_job := mod.widgets.ux.ToolButton{text:"Fetch evidence"}}
                }
            }
        }
        status := Body{visible:false}
        }
        }
        }
        }
    }
    mod.widgets.AisleEvidence=Page{
        sub_bar := RibbonBar{
            ev_menu := RibbonMenu{visible:false labels:["Evidence" "Export LeRobot episode" "Open run folder" "Batch archives" "Release sign-off (Adv)" "Batch evaluation (Adv)" "Robot preflight (Adv)"]}
            ev_history_toggle := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/sidebar-left.svg") text:"Runs"}
            RibbonSep{}
            ModeBar{
                trial_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/play.svg") text:"Run Replay"}
                ev_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/collection.svg") text:"Batch Archives"}
                qa_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/pulse.svg") text:"Sign-off"}
            }
            ev_ribbon_sep := RibbonSep{}
            ev_ribbon_actions := View{width:Fit height:Fit flow:Right spacing:3 align:Align{y:0.5}
                ev_ribbon_folder := RibbonBtn{visible:false draw_icon.svg:crate_resource("self:resources/modeling/folder.svg") text:"Folder"}
                ev_ribbon_export := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/export.svg") text:"Export Dataset"}
            }
            ev_heading := InlineHeading{visible:false text:"Run Replay"}
        }
        PageBody{
        ev_release_header := Card{visible:false width:Fill height:Fit padding:Inset{left:14 right:14 top:8 bottom:8} spacing:6 flow:Down
            ev_release_bar := Bar{spacing:6
                qa_signoff_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/pulse.svg") text:"Release sign-off"}
                evaluation_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/filter.svg") text:"Batch evaluation"}
                device_mode := RibbonBtn{draw_icon.svg:crate_resource("self:resources/modeling/gear.svg") text:"Robot preflight"}
            }
            ev_release_hint := Section{width:Fill max_lines:2 text:"For formal robot release sign-off, multi-layout batch evaluation, and hardware preflight only. Use Run history for everyday results and 3D replay."}
        }
        ev_catalog_bar := Card{visible:false width:Fill height:Fit padding:Inset{left:14 right:14 top:8 bottom:8} spacing:10 flow:Right align:Align{y:0.5}
            ev_back_history := mod.widgets.ux.ToolButton{height:28 min_height:28 text:"← Back to Run history"}
            ev_catalog_hint := Section{width:Fill max_lines:2 text:"Browse multi-trial archives, 3D replays, and parameter variants from Run → Experiments."}
        }
        qa_panel := ScrollYView{width:Fill height:Fill flow:Down spacing:10 visible:false
            qa_cohort_card := Card{width:Fill height:Fit spacing:7
                Bar{Title{width:Fill text:"Registered simulation cohort"} qa_refresh := mod.widgets.ux.ToolButton{text:"Refresh"}}
                qa_scope := Body{}
                Bar{Section{width:100 text:"Registration"} qa_selector := AisleChoice{width:Fill draw_text +:{max_lines:1 text_overflow:Ellipsis} labels:["No registrations"]}}
                qa_identity := Body{}
                Bar{qa_register := mod.widgets.ux.ToolButton{text:"Register current controller"} qa_run := mod.widgets.ux.PrimaryButton{text:"Run remaining cases"} qa_verify := mod.widgets.ux.ToolButton{text:"Verify measurements"}}
            }
            qa_review_card := Card{width:Fill height:Fit spacing:7
                Bar{qa_result := Title{width:Fill} qa_inspect := mod.widgets.ux.ToolButton{text:"Inspect case evidence" visible:false}}
                qa_inspector := View{width:Fill height:Fit flow:Down spacing:5 visible:false
                    qa_case_picker := Bar{Section{width:55 text:"Case"} qa_case_selector := AisleChoice{width:Fill draw_text +:{max_lines:1 text_overflow:Ellipsis} labels:["Choose a case"]}}
                    qa_case_coverage := Body{}
                    qa_case_summary := Body{max_lines:12}
                    qa_exposures := Bar{visible:false
                        qa_previous_exposure := mod.widgets.ux.ToolButton{text:"Previous exposure"}
                        qa_exposure_count := Section{width:Fill}
                        qa_next_exposure := mod.widgets.ux.ToolButton{text:"Next exposure"}
                    }
                    qa_exposure_caption := Body{}
                    qa_exposure_rgb := VideoPlayer{width:Fill height:160 visible:false}
                }
                qa_failure_scroll := ScrollYView{width:Fill height:72 flow:Down qa_failures := Body{max_lines:180}}
                qa_development := View{width:Fill height:Fit flow:Down spacing:3 visible:false
                    Bar{qa_cases := AisleChoice{width:Fill draw_text +:{max_lines:1 text_overflow:Ellipsis} labels:["Choose failed layout"]} qa_replay_case := mod.widgets.ux.ToolButton{text:"Test current controller on layout"}}
                    qa_comparison := Body{visible:false}
                    qa_inspect_retry := mod.widgets.ux.ToolButton{text:"Inspect retry observations" visible:false}
                }
                Section{text:"Reviewer decision"} qa_decision := Body{}
                Bar{Section{width:100 text:"Reviewer"} qa_reviewer := TextInput{width:Fill height:36 empty_text:"Trusted signer identity"} Section{width:62 text:"Reason"} qa_reason := TextInput{width:Fill height:36 empty_text:"Reason for this decision"}}
                Bar{qa_approve := mod.widgets.ux.ToolButton{text:"Approve simulation"} qa_reject := mod.widgets.ux.ToolButton{text:"Reject simulation"} qa_export := mod.widgets.ux.ToolButton{text:"Export signed handoff"}}
                qa_status := Body{}
            }
        }
        ev_catalog := TrialEvidence{visible:false}
        standard_evidence := View{width:Fill height:Fill flow:Right spacing:8
        ev_history_list := RunHistoryList{width:272 height:Fill}
        standard_evidence_main := View{width:Fill height:Fill flow:Down spacing:6
        context_label := Section{visible:false}
        room_actions := Bar{room_baseline := mod.widgets.ux.ToolButton{text:"Use as room baseline"} room_details := mod.widgets.ux.ToolButton{text:"Trial details"}}
        device := Card{width:Fill height:Fill
            device_title := Title{}
            device_info := Body{}
            device_endpoint := TextInput{width:Fill height:34 empty_text:"Network interface and DDS domain, e.g. en0@0"}
            Bar{device_replay := mod.widgets.ux.PrimaryButton{text:"Replay through DDS"} device_listen := mod.widgets.ux.ToolButton{text:"Observe device"} device_stop := mod.widgets.ux.StopButton{text:"Stop"}}
            device_result := Body{}
            device_folder := mod.widgets.ux.ToolButton{text:"Open preflight folder"}
        }
        cohort := Card{width:Fill height:Fill
            Bar{Section{width:90 text:"Evaluation"} archive_path := TextInput{width:Fill height:36 empty_text:"Candidate batch folder or its batch.json"} browse_archive := mod.widgets.ux.ToolButton{height:36 text:"Browse…"}}
            Bar{Section{width:90 text:"Baseline"} baseline_path := TextInput{width:Fill height:36 empty_text:"Optional baseline batch folder or its batch.json"} browse_baseline := mod.widgets.ux.ToolButton{height:36 text:"Browse…"}}
            Bar{verify_archive := mod.widgets.ux.PrimaryButton{text:"Verify evaluation"} compare_archives := mod.widgets.ux.ToolButton{text:"Compare with baseline"}}
            cohort_verdict := Title{} cohort_detail := Body{}
            failure_bar := Bar{earlier_failure := mod.widgets.ux.ToolButton{text:"Previous failure"} later_failure := mod.widgets.ux.ToolButton{text:"Next failure"}}
            ScrollYView{width:Fill height:Fill flow:Down failure_detail := Body{max_lines:64}}
        }
        plot := View{width:Fill height:Fill flow:Down spacing:6
            ev_toolbar_card := Card{width:Fill height:Fit padding:Inset{left:10 right:10 top:6 bottom:6} spacing:6
                ev_view_bar := Bar{spacing:6
                    ev_view_both := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9 top:0 bottom:0} text:"⊞ 2×2"}
                    ev_view_video := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9 top:0 bottom:0} text:"3D"}
                    ev_view_curve := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9 top:0 bottom:0} text:"Telemetry"}
                    ev_video_status := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""}
                    trial_bar := View{width:Fit height:Fit flow:Right spacing:6 align:Align{y:0.5}
                        trial_selector := AisleChoice{visible:false width:248 draw_text +:{max_lines:1 text_overflow:Ellipsis}}
                        previous := mod.widgets.ux.IconButton{width:28 height:28 min_height:28 a11y_name:"Previous run" draw_icon.svg:crate_resource("self:resources/modeling/chevron-left.svg")}
                        next := mod.widgets.ux.IconButton{width:28 height:28 min_height:28 a11y_name:"Next run" draw_icon.svg:crate_resource("self:resources/modeling/chevron-right.svg")}
                        diagnose_ev := mod.widgets.ux.ToolButton{height:28 min_height:28 padding:Inset{left:9 right:9 top:0 bottom:0} text:"✦ Diagnose & Fix"
                            draw_bg +:{promote:instance(0.0) pixel:fn(){
                                let sdf=Sdf2d.viewport(self.pos*self.rect_size)
                                sdf.box(0.5,0.5,self.rect_size.x-1.0,self.rect_size.y-1.0,4.0)
                                let base=mix(#x2B2E35,#xFFFFFF,self.light)
                                let hov=mix(#x19334D,#xE5F0FF,self.light)
                                let dn=mix(#x234263,#xD5E5F9,self.light)
                                let normal=mix(mix(base,hov,self.hover*0.5),dn,self.down)
                                let accent_base=mix(#x0A84FF,#x007AFF,self.light)
                                let accent_press=mix(#x0066CC,#x0055B8,self.light)
                                let accent=mix(mix(accent_base,accent_press,self.hover*0.35),accent_press,self.down)
                                let fill=mix(normal,accent,self.promote)
                                sdf.fill_keep(mix(fill,mix(#x25272D,#xE5E5EA,self.light),self.disabled))
                                let edge0=mix(#x3E424B,#xD1D1D6,self.light)
                                sdf.stroke(mix(mix(edge0,accent_base,self.promote),mix(#x64B5FF,#x0060CC,self.light),self.focus),1.0)
                                return sdf.result
                            }}
                            draw_text +:{promote:instance(0.0) get_color:fn(){
                                let idle=mix(mix(#xE5E7EC,#x232933,self.light),#xFFFFFF,self.promote)
                                return mix(idle,mix(#x7E8490,#x636366,self.light),self.disabled)
                            }}
                        }
                        folder := mod.widgets.ux.IconButton{width:28 height:28 min_height:28 a11y_name:"Open run folder" draw_icon.svg:crate_resource("self:resources/modeling/folder.svg")}
                        export := mod.widgets.ux.PrimaryButton{visible:false text:"Export episode"}
                        replay := mod.widgets.ux.ToolButton{visible:false text:"Dataset view"}
                    }
                }
            }
            ev_quad_grid := View{width:Fill height:Fill flow:Down spacing:8
                ev_quad_top := View{width:Fill height:Fill flow:Right spacing:8
                    ev_video_box := Card{width:Fill height:Fill padding:8 spacing:4
                        ev_video_label := Section{width:Fill visible:false text:"Legacy recorded frames"}
                        ev_replay := MetalReplayView{width:Fill height:Fill show_scrubber:false compact_cam_labels:true}
                    }
                    ev_aux_card := Card{visible:false width:Fill height:Fill padding:8 spacing:4
                        ev_replay_aux := MetalReplayView{width:Fill height:Fill show_scrubber:false compact_cam_labels:true}
                    }
                }
                ev_quad_bottom := View{width:Fill height:Fill flow:Right spacing:8
                    ev_curve_box := Card{width:Fill height:Fill padding:8 spacing:4
                        Bar{spacing:6 align:Align{y:0.5}
                            trace_label := Section{width:Fill max_lines:1 text_overflow:Ellipsis}
                            ev_lanes_time := Section{width:Fit text:""}
                        }
                        ev_lanes_box := View{visible:false width:Fill height:Fill flow:Down spacing:3
                            ev_lane_0 := View{width:Fill height:Fill flow:Right spacing:6 align:Align{y:0.5}
                                View{width:106 height:Fill flow:Down spacing:1 align:Align{y:0.5}
                                    ev_lbl_0 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:"Left Arm"
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_MEDIUM{font_size:10.5} get_color:fn(){return mix(#xE5E7EB,#x1F2937,self.light)}}}
                                    ev_val_0 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:""
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_REGULAR{font_size:9.5} get_color:fn(){return mix(#x9CA3AF,#x6B7280,self.light)}}}
                                }
                                ev_plot_0 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                            }
                            ev_lane_1 := View{width:Fill height:Fill flow:Right spacing:6 align:Align{y:0.5}
                                View{width:106 height:Fill flow:Down spacing:1 align:Align{y:0.5}
                                    ev_lbl_1 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:"Right Arm"
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_MEDIUM{font_size:10.5} get_color:fn(){return mix(#xE5E7EB,#x1F2937,self.light)}}}
                                    ev_val_1 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:""
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_REGULAR{font_size:9.5} get_color:fn(){return mix(#x9CA3AF,#x6B7280,self.light)}}}
                                }
                                ev_plot_1 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                            }
                            ev_lane_2 := View{width:Fill height:Fill flow:Right spacing:6 align:Align{y:0.5}
                                View{width:106 height:Fill flow:Down spacing:1 align:Align{y:0.5}
                                    ev_lbl_2 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:"Grippers"
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_MEDIUM{font_size:10.5} get_color:fn(){return mix(#xE5E7EB,#x1F2937,self.light)}}}
                                    ev_val_2 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:""
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_REGULAR{font_size:9.5} get_color:fn(){return mix(#x9CA3AF,#x6B7280,self.light)}}}
                                }
                                ev_plot_2 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                            }
                            ev_lane_3 := View{width:Fill height:Fill flow:Right spacing:6 align:Align{y:0.5}
                                View{width:106 height:Fill flow:Down spacing:1 align:Align{y:0.5}
                                    ev_lbl_3 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:"Base & Head"
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_MEDIUM{font_size:10.5} get_color:fn(){return mix(#xE5E7EB,#x1F2937,self.light)}}}
                                    ev_val_3 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:""
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_REGULAR{font_size:9.5} get_color:fn(){return mix(#x9CA3AF,#x6B7280,self.light)}}}
                                }
                                ev_plot_3 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                            }
                            ev_lane_4 := View{width:Fill height:Fill flow:Right spacing:6 align:Align{y:0.5}
                                View{width:106 height:Fill flow:Down spacing:1 align:Align{y:0.5}
                                    ev_lbl_4 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:"Tracking Error"
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_MEDIUM{font_size:10.5} get_color:fn(){return mix(#xE5E7EB,#x1F2937,self.light)}}}
                                    ev_val_4 := Label{width:Fill padding:0 max_lines:1 text_overflow:Ellipsis text:""
                                        draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_REGULAR{font_size:9.5} get_color:fn(){return mix(#x9CA3AF,#x6B7280,self.light)}}}
                                }
                                ev_plot_4 := TimeSeriesPlot{width:Fill height:Fill header +:{visible:false}}
                            }
                        }
                        trace := Spark{width:Fill height:Fill}
                        ev_scale_bar := Bar{scale_start := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:""} scale_end := Section{width:Fit text:""}}
                    }
                    summary := Card{width:Fill height:Fill padding:Inset{left:12 right:12 top:8 bottom:8} spacing:5
                        Bar{spacing:8 align:Align{y:0.5}
                            summary_title := Section{width:Fill max_lines:1 text_overflow:Ellipsis text:"Task outcome"}
                            verdict := Label{width:Fit max_lines:1 text:"" draw_text +:{text_style:mod.widgets.ux.FONT_BOLD{font_size:15.0}}}
                        }
                        detail_scroll := ScrollYView{width:Fill height:Fill flow:Down
                            scroll_bars +:{scroll_bar_y +:{bar_size:8.0 bar_side_margin:2.0}}
                            detail := Body{max_lines:0}
                        }
                        prepare_evidence_bar := Bar{visible:false prepare_evidence := mod.widgets.ux.PrimaryButton{visible:false height:36 text:"Open Task"}}
                    }
                }
            }
            ev_scrubber_card := Card{visible:false width:Fill height:Fit padding:Inset{left:12 right:12 top:6 bottom:6} spacing:0
                run_scrubber := ReplayScrubber{visible:false}
            }
        }
        decision_card := Card{width:Fill height:Fill
            decision_title := Title{}
            Body{text:"Camera order from left to right · Head, left wrist, right wrist"}
            prev_label := Section{} prev_rgb := VideoPlayer{width:Fill height:Fill}
            curr_label := Section{} curr_rgb := VideoPlayer{width:Fill height:Fill}
        }
        change_bar := Bar{
            decision_rgb := mod.widgets.ux.ToolButton{text:"Inspect decision RGB"}
            previous_change := mod.widgets.ux.ToolButton{text:"Previous revision"}
            current_change := mod.widgets.ux.ToolButton{text:"Current revision"}
        }
        status := Body{visible:false}
        }
        }
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
enum RobotMode { Model, Joints, Cameras, Hardware }

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvidenceViewMode {
    Both,
    Video,
    Curve,
}

struct Panel {
    root: WidgetRef,
    page: String,
    model: RobotModelLoader,
    model_aux: RobotModelLoader,
    theme_rev: u64,
    frame: Option<(PathBuf, u64)>,
    draft: Option<(Robot, Option<PathBuf>)>,
    room_preview: Option<PathBuf>,
    decision_preview: Option<PathBuf>,
    detailed_trial: Option<PathBuf>,
    joint_robot: Option<Robot>,
    joint_index: usize,
    last_inspector_highlight: Option<String>,
    robot_mode: RobotMode,
    survey_open: bool,
    composer_open: bool,
    providers_checked: bool,
    worker_aliases: Vec<String>,
    workers_loaded: bool,
    history_labels_key: (usize, Option<PathBuf>, u64),
    experiment_open:bool,
    dora_factory_open:bool,
    trial_catalog_open:bool,
    task_full_text_open:bool,
    run_replay: ReplayCursor,
    run_replay_key: Option<(Option<PathBuf>, usize)>,
    ev_view_mode: EvidenceViewMode,
    ev_history_open: bool,
    ev_aux_cam_inited: bool,
    ev_lanes_upload_key: Option<PathBuf>,
    run_video_dir: Option<PathBuf>,
    run_video_frames: Vec<PathBuf>,
    run_video_shown: Option<(PathBuf, usize)>,
    run_video_scan_at: Option<std::time::Instant>,
    live_labels_lang_rev: u64,
    live_gpu_state: run_gpu::LiveGpuState,
    live_gpu_aux_state: run_gpu::LiveGpuState,
    arena_bridge: run_gpu::ArenaLiveBridge,
    project_tree: dorobot_studio_core::api::project_tree::ProjectTree,
    project_tree_key: (usize, Option<PathBuf>, u64),
    run_live_mode: bool,
    run_quad_mode: bool,
    run_aux_cam_head: bool,
    live_settings_open: bool,
    live_telemetry_trace: Vec<f64>,
    live_telemetry_last_tick: Option<(u64, u64)>,
    user_pinned_replay: bool,
    was_on_air: bool,
    live_session_result_dir: Option<PathBuf>,
    was_running_local: bool,
    run_stage_replay_cursor: ReplayCursor,
    run_stage_replay_key: Option<(Option<PathBuf>, usize)>,
    run_stage_video_dir: Option<PathBuf>,
    run_stage_video_frames: Vec<PathBuf>,
    run_stage_video_shown: Option<(PathBuf, usize)>,
    run_stage_recording: Option<std::sync::Arc<dorobot_studio_core::api::aisle::RecordingChannels>>,
    run_stage_plots_key: Option<PathBuf>,
    run_preview_key: Option<PathBuf>,
    run_preview_frame: Option<std::sync::Arc<dorobot_nexus_native::LiveSceneFrame>>,
    user_selected_browser_scenario: bool,
    prepared_run: bool,
    seen_prepared: Option<PathBuf>,
    pending_dora_job_finished: bool,
    scene_task_count_cache: Option<(String, u64, usize, std::time::Instant)>,
    ribbon_menu_lang_rev: u64,
    sim_engine: run_gpu::SimPhysicsEngine,
    skills:skills::Skills,
    qualification:qualification::Qualification,
}
fn has_cli(name: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else { return false };
    std::env::split_paths(&paths).any(|dir| {
        let candidate = dir.join(name);
        candidate.is_file()
    })
}

const DIALOG_CALIBRATION: LiveId = live_id!(aisle_pick_calibration);
const DIALOG_ARCHIVE: LiveId = live_id!(aisle_pick_archive);
const DIALOG_BASELINE: LiveId = live_id!(aisle_pick_baseline);
const DIALOG_TASK_OPEN: LiveId = live_id!(aisle_task_ctrl_open);
const DIALOG_TASK_SAVE_AS: LiveId = live_id!(aisle_task_ctrl_save_as);
const DIALOG_DORA_IMPORT: LiveId = live_id!(aisle_dora_import_scenario);

impl Panel {
    fn label(&self, cx: &mut Cx, id: &[LiveId], s: &str) {
        self.root.label(cx, id).set_text(cx, s);
    }
    /// What the last "Open task…" / "Save task as…" on the Controller view did, shown under those
    /// buttons (English source; the shell localizes it from the catalog). Empty hides the line:
    /// a dialog was just opened, so a cancelled one leaves nothing behind.
    fn task_file_note(&self, cx: &mut Cx, s: &str) {
        self.label(cx, ids!(task_file_note), s);
        self.root.widget(cx, ids!(task_file_note)).set_visible(cx, !s.is_empty());
    }
    fn show_camera(&mut self, cx: &mut Cx, dir: Option<&PathBuf>, buffered: bool) {
        use std::io::Read;
        let camera = self.root.video_player(cx, ids!(camera));
        if self.frame.as_ref().is_some_and(|(old, _)| Some(old) != dir) {
            camera.clear(cx);
            self.frame = None;
        }
        let Some(dir) = dir else { return };
        let last = self.frame.as_ref().map(|(_, tick)| *tick);
        if buffered && last.is_some() && camera.borrow().is_some_and(|v| v.measured_frame_pending()) {
            return;
        }
        let open = |name: &str, recent: bool| {
            let mut file = std::fs::File::open(dir.join(name)).ok()?;
            let mut stamp = [0; 4];
            file.read_exact(&mut stamp).ok()?;
            let tick = u32::from_be_bytes(stamp) as u64;
            if last.is_some_and(|previous| tick <= previous) {
                return None;
            }
            if recent && file.metadata().ok()?.modified().ok()?.elapsed().ok()? > std::time::Duration::from_millis(80) {
                return None;
            }
            Some((tick, file))
        };
        let next = if buffered && last.is_some() {
            open("preview-previous.rgb", true)
        } else {
            None
        };
        let Some((tick, mut file)) = next.or_else(|| open("preview.rgb", false)) else { return };
        // The producer atomically replaces this file. Its header and pixels belong to the same exposure.
        let Ok(meta) = file.metadata() else { return };
        const SMALL: u64 = 4 + 480 * 320 * 3;
        const LARGE: u64 = 4 + 480 * 360 * 3;
        const HD: u64 = 4 + 640 * 400 * 3;
        let (width, height) = match meta.len() {
            SMALL => (480, 320),
            LARGE => (480, 360),
            HD => (640, 400),
            _ => return,
        };
        let mut rgb = vec![0; width * height * 3];
        if file.read_exact(&mut rgb).is_ok() {
            if let Some(mut view) = camera.borrow_mut() {
                view.set_measured_frame(cx, (width, height), &rgb, tick, dir);
                self.frame = Some((dir.clone(), tick));
            }
        }
    }
    fn camera_title(&self, cx: &mut Cx, title: &str, streaming: bool) {
        if streaming {
            let cadence = self.root.video_player(cx, ids!(camera)).live_cadence();
            self.label(cx, ids!(camera_label), &format!("{title} · {cadence}"));
        } else {
            self.label(cx, ids!(camera_label), title);
        }
    }
    fn model(&mut self, cx: &mut Cx, w: &Workbench) {
        let p = w.robot.model();
        let viewer = self.root.robot_view(cx, ids!(robot));
        if self
            .model
            .request(Some((p.clone(), p.parent().unwrap().into())))
        {
            viewer.clear_robot(cx);
            self.label(cx, ids!(model_loading), "Loading robot model…");
            self.root.widget(cx, ids!(model_loading)).set_visible(cx, true);
        }
        if let Some(result) = self.model.take_ready() {
            match result {
                Ok(robot) => {
                    self.root.widget(cx, ids!(model_loading)).set_visible(cx, false);
                    if let Some(mut v) = viewer.borrow_mut() {
                        v.set_robot(cx, robot);
                        if matches!(self.page.as_str(), "aisle_task" | "aisle_robot")
                            && RobotCapabilities::for_robot(w.robot).supports_onboard_rgb
                        {
                            let distance = v.view_distance() * 0.77;
                            v.set_view_distance(cx, distance);
                        }
                    }
                }
                Err(error) => self.label(cx, ids!(model_loading), &error),
            }
        }
    }
}
impl PluginPanel for Panel {
    fn sub_mode(&self, backend: &dyn Backend) -> Option<&'static str> {
        Some(match self.page.as_str() {
            "aisle_robot" => match self.robot_mode {
                RobotMode::Model => "robot_mode",
                RobotMode::Joints => "joint_mode",
                RobotMode::Cameras => "cameras_mode",
                RobotMode::Hardware => "hardware_mode",
            },
            "aisle_scene" if self.composer_open => "composer_mode",
            "aisle_scene" if self.survey_open => "asset_mode",
            "aisle_scene" => "conditions_mode",
            "aisle_run" if self.dora_factory_open => "dora_factory",
            "aisle_run" if self.experiment_open => "batch",
            "aisle_run" => "live",
            "aisle_evidence" if self.qualification.open => "qa_signoff_mode",
            "aisle_evidence" if backend.aisle()?.show_evaluation => "evaluation_mode",
            "aisle_evidence" if backend.aisle()?.show_device => "device_mode",
            "aisle_evidence" if self.trial_catalog_open => "ev_mode",
            "aisle_evidence" => "trial_mode",
            _ => return None,
        })
    }
    fn select_sub_mode(&mut self, mode: &str, backend: &mut dyn Backend) {
        match self.page.as_str() {
            "aisle_robot" => {
                self.robot_mode = match mode {
                    "robot_mode" => RobotMode::Model,
                    "joint_mode" => RobotMode::Joints,
                    "cameras_mode" => RobotMode::Cameras,
                    "hardware_mode" => RobotMode::Hardware,
                    _ => return,
                }
            }
            "aisle_scene" => {
                self.composer_open = mode == "composer_mode";
                self.survey_open = mode == "asset_mode";
                if mode == "conditions_mode" {
                    backend.dispatch(Intent::Aisle(Action::EditRoom(false)));
                }
            }
            "aisle_evidence" => {
                if mode == "qa_signoff_mode" {
                    self.qualification.open_signoff();
                } else {
                    self.qualification.open = false;
                }
                self.trial_catalog_open = mode == "ev_mode";
                backend.dispatch(Intent::Aisle(if mode == "device_mode" {
                    Action::ShowDevice
                } else {
                    Action::ShowEvaluation(mode == "evaluation_mode")
                }));
            }
            _ => {}
        }
    }

    fn root(&self) -> WidgetRef {
        self.root.clone()
    }
    fn sync(&mut self, cx: &mut Cx, context: &PanelContext<'_>) {
        let Some(w) = context.backend.aisle() else {
            self.label(
                cx,
                ids!(status),
                "Open a local Studio workspace to run AISLE",
            );
            return;
        };
        let light = frame::light_mode();
        let theme_rev = frame::theme_revision();
        if self.theme_rev != theme_rev {
            frame::apply_light(
                cx,
                &self.root,
                &[
                    (ids!(editor), Themed::Bg),
                    (ids!(binding_banner), Themed::Bg),
                    (ids!(edit_binding_btn), Themed::Both),
                    (ids!(binding_stale), Themed::Bg),
                    (ids!(instruction), Themed::Bg),
                    (ids!(robot_choice), Themed::Bg),
                    (ids!(urdf_ok_chip), Themed::Bg),
                    (ids!(urdf_ok_chip.chip_text), Themed::Text),
                    (ids!(urdf_fk_chip), Themed::Bg),
                    (ids!(urdf_fk_chip.chip_text), Themed::Text),
                    (ids!(fk_box), Themed::Bg),
                    (ids!(joint_pose_val), Themed::Text),
                    (ids!(joint_reset), Themed::Both),
                    (ids!(ready_row_robot), Themed::Bg),
                    (ids!(ready_row_scene), Themed::Bg),
                    (ids!(ready_row_task), Themed::Bg),
                    (ids!(review_robot_empty), Themed::Both),
                    (ids!(review_scene_empty), Themed::Both),
                    (ids!(diagnose_ev), Themed::Both),
                    (ids!(open_evidence), Themed::Both),
                    (ids!(sim_control_bar), Themed::Bg),
                    (ids!(live_quad_aux_card), Themed::Bg),
                    (ids!(live_quad_curve_card), Themed::Bg),
                    (ids!(live_quad_diag_card), Themed::Bg),
                    (ids!(run_replay_curve_card), Themed::Bg),
                    (ids!(live_layout_single), Themed::Both),
                    (ids!(live_layout_quad), Themed::Both),
                    (ids!(replay_layout_single), Themed::Both),
                    (ids!(replay_layout_quad), Themed::Both),
                    (ids!(live_settings_btn), Themed::Both),
                    (ids!(live_aux_cam_top), Themed::Both),
                    (ids!(live_aux_cam_head), Themed::Both),
                    (ids!(quad_open_rsi_btn), Themed::Both),
                    (ids!(engine_choice), Themed::Bg),
                    (ids!(run_rerun_btn), Themed::Both),
                    (ids!(replay_lbl_0), Themed::Text),
                    (ids!(replay_lbl_1), Themed::Text),
                    (ids!(replay_lbl_2), Themed::Text),
                    (ids!(replay_lbl_3), Themed::Text),
                    (ids!(replay_lbl_4), Themed::Text),
                    (ids!(replay_val_0), Themed::Text),
                    (ids!(replay_val_1), Themed::Text),
                    (ids!(replay_val_2), Themed::Text),
                    (ids!(replay_val_3), Themed::Text),
                    (ids!(replay_val_4), Themed::Text),
                    (ids!(live_compact_telemetry), Themed::Text),
                    (ids!(live_aux_title), Themed::Text),
                    (ids!(live_curve_title), Themed::Text),
                    (ids!(live_curve_stat), Themed::Text),
                    (ids!(live_curve_foot), Themed::Text),
                    (ids!(run_replay_heading), Themed::Text),
                    (ids!(run_replay_curve_title), Themed::Text),
                    (ids!(run_replay_scale_start), Themed::Text),
                    (ids!(run_replay_scale_end), Themed::Text),
                    (ids!(goto_learn_btn), Themed::Both),
                    (ids!(run_context_label), Themed::Text),
                    (ids!(run_replay_card), Themed::Bg),
                    (ids!(run_report_card), Themed::Bg),
                    (ids!(run_diagnose_btn), Themed::Both),
                    (ids!(run_open_folder_btn), Themed::Both),
                    (ids!(switch_to_live_btn), Themed::Both),
                    (ids!(sim_state_chip), Themed::Bg),
                    (ids!(sim_state_chip.chip_text), Themed::Text),
                    (ids!(pause_run), Themed::Both),
                    (ids!(restart_run), Themed::Both),
                    (ids!(stop_run), Themed::Both),
                    (ids!(check_robot), Themed::Both),
                    (ids!(check_scene), Themed::Both),
                    (ids!(standard), Themed::Both),
                    (ids!(compliant), Themed::Both),
                    (ids!(sub_bar), Themed::Bg),
                    (ids!(scene_modes), Themed::Bg),
                    (ids!(robot_heading), Themed::Text),
                    (ids!(scene_heading), Themed::Text),
                    (ids!(task_heading), Themed::Text),
                    (ids!(run_heading), Themed::Text),
                    (ids!(ev_heading), Themed::Text),
                    (ids!(next_scene), Themed::Both),
                    (ids!(next_run), Themed::Both),
                    (ids!(next_task), Themed::Both),
                    (ids!(create_bound_task), Themed::Both),
                    (ids!(workers), Themed::Both),
                    (ids!(device_mode), Themed::Both),
                    (ids!(reference), Themed::Both),
                    (ids!(codex), Themed::Both),
                    (ids!(onboard), Themed::Both),
                    (ids!(task_record_toggle), Themed::Both),
                    (ids!(task_video_fps_btn), Themed::Both),
                    (ids!(task_open_file_btn), Themed::Both),
                    (ids!(task_save_file_btn), Themed::Both),
                    (ids!(skill_filter_all), Themed::Both),
                    (ids!(skill_filter_dora), Themed::Both),
                    (ids!(skill_filter_spec), Themed::Both),
                    (ids!(skill_filter_baseline), Themed::Both),
                    (ids!(open_skill_library), Themed::Both),
                    (ids!(open_skill_factory), Themed::Both),
                    (ids!(live_mode_choice), Themed::Bg),
                    (ids!(live_window_choice), Themed::Bg),
                    (ids!(sneak_btn), Themed::Both),
                    (ids!(live_cadence_basis), Themed::Both),
                    (ids!(live_cadence_rate), Themed::Both),
                    (ids!(run_record_video), Themed::Both),
                    (ids!(run_record_fps), Themed::Both),
                    (ids!(ev_view_both), Themed::Both),
                    (ids!(ev_view_video), Themed::Both),
                    (ids!(ev_view_curve), Themed::Both),
                    (ids!(replay), Themed::Both),
                    (ids!(inspector), Themed::Bg),
                    (ids!(model_card), Themed::Bg),
                    (ids!(viewport), Themed::Bg),
                    (ids!(empty_run), Themed::Bg),
                    (ids!(fleet_controls), Themed::Bg),
                    (ids!(cohort), Themed::Bg),
                    (ids!(device), Themed::Bg),
                    (ids!(qa_cohort_card), Themed::Bg),
                    (ids!(qa_review_card), Themed::Bg),
                    (ids!(qa_register), Themed::Both),
                    (ids!(qa_run), Themed::Both),
                    (ids!(qa_verify), Themed::Both),
                    (ids!(qa_replay_case), Themed::Both),
                    (ids!(qa_approve), Themed::Both),
                    (ids!(qa_reject), Themed::Both),
                    (ids!(qa_export), Themed::Both),
                    (ids!(qa_refresh), Themed::Both),
                    (ids!(qa_mode), Themed::Both),
                    (ids!(qa_signoff_mode), Themed::Both),
                    (ids!(evaluation_mode), Themed::Both),
                    (ids!(ev_mode), Themed::Both),
                    (ids!(ev_back_history), Themed::Both),
                    (ids!(ev_release_header), Themed::Bg),
                    (ids!(ev_catalog_bar), Themed::Bg),
                    (ids!(decision_card), Themed::Bg),
                    (ids!(joint_card), Themed::Bg),
                    (ids!(ev_toolbar_card), Themed::Bg),
                    (ids!(ev_video_box), Themed::Bg),
                    (ids!(ev_aux_card), Themed::Bg),
                    (ids!(ev_curve_box), Themed::Bg),
                    (ids!(ev_scrubber_card), Themed::Bg),
                    (ids!(ev_quad_bottom.summary), Themed::Bg),
                    (ids!(ev_lbl_0), Themed::Text),
                    (ids!(ev_lbl_1), Themed::Text),
                    (ids!(ev_lbl_2), Themed::Text),
                    (ids!(ev_lbl_3), Themed::Text),
                    (ids!(ev_lbl_4), Themed::Text),
                    (ids!(ev_val_0), Themed::Text),
                    (ids!(ev_val_1), Themed::Text),
                    (ids!(ev_val_2), Themed::Text),
                    (ids!(ev_val_3), Themed::Text),
                    (ids!(ev_val_4), Themed::Text),
                    (ids!(ev_lanes_time), Themed::Text),
                ],
                light,
            );
            self.providers_checked = false;
            self.theme_rev = theme_rev;
        }
        if self.page == "aisle_evidence" {
            let zh_ev = dorobot_studio_core::i18n::language()
                == dorobot_studio_core::i18n::Language::Chinese;
            let lang_rev = dorobot_studio_core::i18n::language_revision();
            if self.ribbon_menu_lang_rev != lang_rev {
                self.ribbon_menu_lang_rev = lang_rev;
                let items = if zh_ev {
                    vec![
                        "证据".into(),
                        "导出 LeRobot 数据集".into(),
                        "打开运行目录".into(),
                        "浏览批量实验档案".into(),
                        "发布签核（高级）".into(),
                        "多布局批量评估（高级）".into(),
                        "真机硬件预检（高级）".into(),
                    ]
                } else {
                    vec![
                        "Evidence".into(),
                        "Export LeRobot episode".into(),
                        "Open run folder".into(),
                        "Batch archives".into(),
                        "Release sign-off (Adv)".into(),
                        "Batch evaluation (Adv)".into(),
                        "Robot preflight (Adv)".into(),
                    ]
                };
                let dd = self.root.drop_down(cx, ids!(ev_menu));
                dd.set_labels(cx, items);
                dd.set_selected_item(cx, 0);
            }
            controls::sync_ribbon_menu(cx, &self.root.widget(cx, ids!(ev_menu)), light);
            let in_release = self.qualification.open || w.show_evaluation || w.show_device;
            let in_signoff = self.qualification.open;
            let in_evaluation = !self.qualification.open && w.show_evaluation;
            let in_device = !self.qualification.open && !w.show_evaluation && w.show_device;
            let in_catalog = !in_release && self.trial_catalog_open;
            let show_hist_toggle = !in_release && !in_catalog;
            self.root
                .widget(cx, ids!(ev_history_toggle))
                .set_visible(cx, show_hist_toggle);
            self.root
                .button(cx, ids!(ev_history_toggle))
                .set_text(cx, if zh_ev { "运行列表" } else { "Runs" });
            controls::sync_ribbon_btn(
                cx,
                &self.root.widget(cx, ids!(ev_history_toggle)),
                self.ev_history_open,
                light,
            );
            self.root
                .button(cx, ids!(trial_mode))
                .set_text(cx, if zh_ev { "运行回放" } else { "Run Replay" });
            self.root
                .button(cx, ids!(ev_mode))
                .set_text(cx, if zh_ev { "批量档案" } else { "Batch Archives" });
            self.root
                .button(cx, ids!(qa_mode))
                .set_text(cx, if zh_ev { "上机签核" } else { "Sign-off" });
            for (id, selected) in [
                (ids!(trial_mode) as &[LiveId], !in_release && !in_catalog),
                (ids!(qa_mode), in_release),
                (ids!(qa_signoff_mode), in_signoff),
                (ids!(evaluation_mode), in_evaluation),
                (ids!(device_mode), in_device),
                (ids!(ev_mode), in_catalog),
            ] {
                controls::sync_ribbon_btn(cx, &self.root.widget(cx, id), selected, light);
            }
            let can_export = w.dataset.is_some() || w.evidence["recording"] == true;
            let show_export = !in_release && !in_catalog && can_export;
            self.root.button(cx, ids!(ev_ribbon_export)).set_text(
                cx,
                if w.dataset.is_some() {
                    if zh_ev { "查看数据集" } else { "View Dataset" }
                } else if zh_ev {
                    "导出数据集"
                } else {
                    "Export Dataset"
                },
            );
            controls::sync_ribbon_btn(cx, &self.root.widget(cx, ids!(ev_ribbon_export)), false, light);
            self.root.widget(cx, ids!(ev_ribbon_sep)).set_visible(cx, show_export);
            self.root.widget(cx, ids!(ev_ribbon_actions)).set_visible(cx, show_export);
            self.root.widget(cx, ids!(ev_ribbon_export)).set_visible(cx, show_export);
            self.root.button(cx, ids!(ev_ribbon_export)).set_enabled(cx, !w.busy() && can_export);
            for id in [ids!(trial_mode) as &[LiveId], ids!(evaluation_mode), ids!(device_mode)] {
                self.root.button(cx, id).set_enabled(cx, !w.busy());
            }
            self.root
                .widget(cx, ids!(ev_release_header))
                .set_visible(cx, in_release);
            self.root
                .widget(cx, ids!(ev_catalog_bar))
                .set_visible(cx, in_catalog);
            self.root.widget(cx, ids!(qa_panel)).set_visible(cx, in_signoff);
            self.root
                .widget(cx, ids!(ev_catalog))
                .set_visible(cx, in_catalog);
            self.root
                .widget(cx, ids!(standard_evidence))
                .set_visible(cx, !in_signoff && !in_catalog);
            self.label(
                cx,
                ids!(ev_heading),
                if in_signoff {
                    "Release · Sign-off"
                } else if in_evaluation {
                    "Release · Batch eval"
                } else if in_device {
                    "Release · Hardware preflight"
                } else if in_catalog {
                    "Export & Metrics · Batch archives"
                } else {
                    "Export & Metrics"
                },
            );
            if in_signoff {
                self.qualification_sync(cx, w);
                return;
            }
            if in_catalog {
                let catalog = self.root.trial_evidence(cx, ids!(ev_catalog));
                catalog.update(cx, w);
                if let Some(dir) = context.control_bus.and_then(|b| {
                    b.evidence
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take_catalog_selection()
                }) {
                    catalog.select_dir(cx, &dir);
                }
                return;
            }
        }
        let kind = match self.page.as_str() {
            "aisle_evidence" => &w.evidence["kind"],
            "aisle_run" if !w.progress.is_null() => &w.progress["kind"],
            _ => &w.plan["kind"],
        };
        let standing = kind == "standing-inspection";
        let transfer = kind == "table-transfer";
        let mobile = transfer || kind == "visual-approach";
        self.label(
            cx,
            ids!(context_label),
            &format!(
                "{}   ·   {}",
                if self.page == "aisle_evidence" {
                    w.evidence["robot"].as_str().unwrap_or("Run history")
                } else {
                    w.robot.name()
                },
                "Nexus simulation"
            ),
        );
        let hide_stale_status = w.status == "Ready"
            || (!w.busy()
                && w.error.is_none()
                && w.status.ends_with(" · scene"));
        self.label(cx, ids!(status), if hide_stale_status { "" } else { &w.status });
        let robot_caps = RobotCapabilities::for_robot(w.robot);
        match self.page.as_str() {
            "aisle_task" => self.sync_task(cx, w, robot_caps, light, transfer, mobile),
            "aisle_robot" => self.sync_robot(cx, w, robot_caps, light, standing, transfer, mobile),
            "aisle_scene" => self.sync_scene(cx, w, robot_caps, light, standing, transfer, mobile),
            "aisle_run" => self.run(cx, w, context.control_bus),
            _ => self.sync_evidence(
                cx,
                w,
                robot_caps,
                light,
                standing,
                transfer,
                mobile,
                context.control_bus,
            ),
        }
    }
    fn handle_actions(&mut self, cx: &mut Cx, actions: &Actions, b: &mut dyn Backend) -> bool {
        if self.page == "aisle_task" {
            if let Some((record_video, video_fps)) = self
                .root
                .task_binding(cx, ids!(project_task))
                .take_video_sync()
            {
                b.dispatch(Intent::Aisle(Action::SetRecordVideo(record_video)));
                b.dispatch(Intent::Aisle(Action::SetRecordVideoFps(video_fps)));
            }
        }
        for action in actions {
            match action.downcast_ref::<FileDialogAction>() {
                Some(FileDialogAction::FileSelected { id, paths }) => {
                    let Some(path) = paths.first() else { continue };
                    let text = path.to_string_lossy().into_owned();
                    if *id == DIALOG_CALIBRATION && self.page == "aisle_robot" {
                        self.root.text_input(cx, ids!(calibration_path)).set_text(cx, &text);
                        b.dispatch(Intent::Aisle(Action::ImportCalibration(path.clone())));
                        return true;
                    } else if *id == DIALOG_ARCHIVE && self.page == "aisle_evidence" {
                        self.root.text_input(cx, ids!(archive_path)).set_text(cx, &text);
                        return true;
                    } else if *id == DIALOG_BASELINE && self.page == "aisle_evidence" {
                        self.root.text_input(cx, ids!(baseline_path)).set_text(cx, &text);
                        return true;
                    } else if *id == DIALOG_DORA_IMPORT && self.page == "aisle_run" {
                        let zh = dorobot_studio_core::i18n::language()
                            == dorobot_studio_core::i18n::Language::Chinese;
                        let note = match self
                            .root
                            .scene_task_browser(cx, ids!(scene_browser))
                            .import_scenario_file(cx, path)
                        {
                            Ok(imported_id) => {
                                self.prepared_run = false;
                                self.user_selected_browser_scenario = true;
                                self.run_live_mode = true;
                                self.user_pinned_replay = false;
                                if zh {
                                    format!("✓ 已加载并选中：{imported_id}")
                                } else {
                                    format!("✓ Loaded & selected: {imported_id}")
                                }
                            }
                            Err(e) => {
                                if zh {
                                    format!("✕ 导入失败：{e}")
                                } else {
                                    format!("✕ Import failed: {e}")
                                }
                            }
                        };
                        self.root
                            .dora_factory_pane(cx, ids!(dora_factory_pane))
                            .set_status_note(cx, note);
                        return true;
                    } else if *id == DIALOG_TASK_OPEN && self.page == "aisle_task" {
                        let store = dorobot_studio_core::survey::Survey::new(
                            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
                        );
                        match store.import_task_file(path) {
                            Ok(imported) => {
                                self.root
                                    .text_input(cx, ids!(instruction))
                                    .set_text(cx, &imported.instruction);
                                b.dispatch(Intent::Aisle(Action::SetRecordVideo(
                                    imported.record_video,
                                )));
                                b.dispatch(Intent::Aisle(Action::SetRecordVideoFps(
                                    imported.video_fps,
                                )));
                                // The opened task does not become the one in the Scene-binding
                                // form, so that form must not take these settings as its own.
                                if let Some((on, fps)) =
                                    b.aisle().map(|w| (w.record_video, w.record_video_fps))
                                {
                                    self.root
                                        .task_binding(cx, ids!(project_task))
                                        .acknowledge_video_trace(on, fps);
                                }
                                self.task_file_note(
                                    cx,
                                    &format!("Opened task '{}' from {}", imported.name, path.display()),
                                );
                            }
                            Err(e) => self.task_file_note(cx, &format!("{e:#}")),
                        }
                        return true;
                    }
                }
                Some(FileDialogAction::SaveFileSelected { id, path })
                    if *id == DIALOG_TASK_SAVE_AS && self.page == "aisle_task" =>
                {
                    let store = dorobot_studio_core::survey::Survey::new(
                        dorobot_studio_core::runtime::user_data().join("aisle/survey"),
                    );
                    let instruction = self
                        .root
                        .text_input(cx, ids!(instruction))
                        .text()
                        .trim()
                        .to_owned();
                    let instruction = if instruction.is_empty() {
                        REFERENCE.to_owned()
                    } else {
                        instruction
                    };
                    let (robot_name, record_video, video_fps) = b
                        .aisle()
                        .map(|w| (w.robot.name().to_owned(), w.record_video, w.record_video_fps))
                        .unwrap_or_else(|| ("Nano".into(), true, 20));
                    let mut draft = dorobot_studio_core::survey::task::SavedTask {
                        name: dorobot_studio_core::survey::task::task_name_from_path(path),
                        robot: robot_name,
                        instruction,
                        record_video,
                        video_fps,
                        ..Default::default()
                    };
                    if let Ok(existing) = store.saved_tasks() {
                        if existing
                            .iter()
                            .any(|t| t.name.eq_ignore_ascii_case(&draft.name))
                        {
                            draft.name = store.unique_task_name(&draft.name);
                        }
                    }
                    match store
                        .save_task_doc(&draft, false)
                        .and_then(|saved| {
                            store.export_task_file(&saved, path)?;
                            Ok(saved)
                        }) {
                        Ok(saved) => {
                            if let Ok(Some(active_bound)) =
                                store.active_bound_task_for(&saved.robot)
                            {
                                if active_bound.instruction.trim() == saved.instruction.trim() {
                                    let _ = store.activate_task_from(&active_bound, &saved.id);
                                }
                            }
                            self.task_file_note(
                                cx,
                                &format!("Saved task '{}' to {}", saved.name, path.display()),
                            );
                        }
                        Err(e) => self.task_file_note(cx, &format!("{e:#}")),
                    }
                    return true;
                }
                _ => {}
            }
        }
        if self.page == "aisle_task" {
            if let Some(idx) = self.root.drop_down(cx, ids!(task_menu)).selected(actions) {
                self.root.drop_down(cx, ids!(task_menu)).set_selected_item(cx, 0);
                match idx {
                    1 => {
                        self.task_file_note(cx, "");
                        cx.open_select_file_dialog(
                            FileDialog::new()
                                .set_id(DIALOG_TASK_OPEN)
                                .set_title("Open task file".into())
                                .add_filter("AISLE Task".into(), vec!["json".into()]),
                        );
                        return true;
                    }
                    2 => {
                        self.task_file_note(cx, "");
                        cx.open_save_file_dialog(
                            FileDialog::new()
                                .set_id(DIALOG_TASK_SAVE_AS)
                                .set_title("Save task as".into())
                                .set_filename("robot-task.task.json".into())
                                .add_filter("AISLE Task".into(), vec!["json".into()]),
                        );
                        return true;
                    }
                    3 | 4 => {
                        let input = self.root.text_input(cx, ids!(instruction));
                        let existing = input.text().trim().to_owned();
                        let task = if !existing.is_empty() {
                            existing
                        } else {
                            let fallback = active_scene_instruction(b).unwrap_or_else(|| REFERENCE.to_string());
                            input.set_text(cx, &fallback);
                            fallback
                        };
                        b.dispatch(Intent::Aisle(Action::Prepare {
                            onboard_rgb: None,
                            task,
                            planner: if idx == 4 { Planner::Reference } else { Planner::Codex },
                            revise: false,
                        }));
                        return true;
                    }
                    _ => {}
                }
            }
            if self
                .root
                .button(cx, ids!(task_open_file_btn))
                .clicked(actions)
            {
                self.task_file_note(cx, "");
                cx.open_select_file_dialog(
                    FileDialog::new()
                        .set_id(DIALOG_TASK_OPEN)
                        .set_title("Open task file".into())
                        .add_filter("AISLE Task".into(), vec!["json".into()]),
                );
                return true;
            }
            if self
                .root
                .button(cx, ids!(task_save_file_btn))
                .clicked(actions)
            {
                self.task_file_note(cx, "");
                cx.open_save_file_dialog(
                    FileDialog::new()
                        .set_id(DIALOG_TASK_SAVE_AS)
                        .set_title("Save task as".into())
                        .set_filename("robot-task.task.json".into())
                        .add_filter("AISLE Task".into(), vec!["json".into()]),
                );
                return true;
            }
            if self
                .root
                .button(cx, ids!(task_record_toggle))
                .clicked(actions)
            {
                let next = b.aisle().is_some_and(|w| !w.record_video);
                b.dispatch(Intent::Aisle(Action::SetRecordVideo(next)));
                return true;
            }
            if self
                .root
                .button(cx, ids!(expand_instruction_btn))
                .clicked(actions)
            {
                self.task_full_text_open = !self.task_full_text_open;
                self.root.redraw(cx);
                return true;
            }
            if self
                .root
                .button(cx, ids!(task_video_fps_btn))
                .clicked(actions)
            {
                b.dispatch(Intent::Aisle(Action::CycleRecordVideoFps));
                return true;
            }
        }
        if self.page == "aisle_robot" && self.root.button(cx, ids!(browse_calibration)).clicked(actions) {
            cx.open_select_file_dialog(
                FileDialog::new()
                    .set_id(DIALOG_CALIBRATION)
                    .set_title("Choose camera survey JSON".into())
                    .add_filter("Camera survey".into(), vec!["json".into(), "zip".into()]),
            );
            return true;
        }
        if self.page == "aisle_evidence" {
            for (btn, dialog, title) in [
                (ids!(browse_archive) as &[LiveId], DIALOG_ARCHIVE, "Choose candidate evaluation archive"),
                (ids!(browse_baseline), DIALOG_BASELINE, "Choose baseline evaluation archive"),
            ] {
                if self.root.button(cx, btn).clicked(actions) {
                    // Offer what Verify can read: the local evaluation reads a batch through its
                    // batch.json; only the Python worker reads ZIP archives.
                    let (kind, extension) = if std::env::var_os("DOROBOT_USE_PYTHON_WORKER").is_some() {
                        ("Evaluation ZIP", "zip")
                    } else {
                        ("Experiment batch (batch.json)", "json")
                    };
                    cx.open_select_file_dialog(
                        FileDialog::new()
                            .set_id(dialog)
                            .set_title(title.into())
                            .add_filter(kind.into(), vec![extension.into()]),
                    );
                    return true;
                }
            }
        }
        if self.page=="aisle_task" && self.skill_actions(cx,actions,b){return true;}
        if self.page == "aisle_evidence" {
            if let Some(idx) = self.root.drop_down(cx, ids!(ev_menu)).selected(actions) {
                self.root.drop_down(cx, ids!(ev_menu)).set_selected_item(cx, 0);
                match idx {
                    1 => {
                        if let Some(path) = b.aisle().and_then(|w| w.dataset.clone()) {
                            b.dispatch(Intent::OpenFolder(path));
                        } else {
                            b.dispatch(Intent::Aisle(Action::Export));
                        }
                        return true;
                    }
                    2 => {
                        b.dispatch(Intent::Aisle(Action::Open));
                        return true;
                    }
                    3 => {
                        self.qualification.open = false;
                        self.trial_catalog_open = true;
                        b.dispatch(Intent::Aisle(Action::ShowEvaluation(false)));
                        return true;
                    }
                    4 => {
                        self.qualification.open_signoff();
                        self.trial_catalog_open = false;
                        b.dispatch(Intent::Aisle(Action::ShowEvaluation(false)));
                        return true;
                    }
                    5 => {
                        self.qualification.open = false;
                        self.trial_catalog_open = false;
                        b.dispatch(Intent::Aisle(Action::ShowEvaluation(true)));
                        return true;
                    }
                    6 => {
                        self.qualification.open = false;
                        self.trial_catalog_open = false;
                        b.dispatch(Intent::Aisle(Action::ShowDevice));
                        return true;
                    }
                    _ => {}
                }
            }
            if self.root.button(cx, ids!(ev_ribbon_folder)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::Open));
                return true;
            }
            if self.root.button(cx, ids!(ev_ribbon_export)).clicked(actions) {
                if let Some(path) = b.aisle().and_then(|w| w.dataset.clone()) {
                    b.dispatch(Intent::OpenFolder(path));
                } else {
                    b.dispatch(Intent::Aisle(Action::Export));
                }
                return true;
            }
            if self.root.button(cx, ids!(ev_mode)).clicked(actions) {
                self.qualification.open = false;
                self.trial_catalog_open = true;
                b.dispatch(Intent::Aisle(Action::ShowEvaluation(false)));
                return true;
            }
            if self.root.button(cx, ids!(ev_back_history)).clicked(actions) {
                self.qualification.open = false;
                self.trial_catalog_open = false;
                b.dispatch(Intent::Aisle(Action::ShowEvaluation(false)));
                return true;
            }
            let open_release = self.root.button(cx, ids!(qa_mode)).clicked(actions);
            let open_signoff = self.root.button(cx, ids!(qa_signoff_mode)).clicked(actions);
            if open_release || open_signoff {
                let already_release = self.qualification.open
                    || b.aisle().is_some_and(|w| w.show_evaluation || w.show_device);
                if open_signoff || !already_release {
                    self.qualification.open_signoff();
                    self.trial_catalog_open = false;
                    b.dispatch(Intent::Aisle(Action::ShowEvaluation(false)));
                }
                return true;
            }
            if [ids!(trial_mode) as &[LiveId], ids!(evaluation_mode), ids!(device_mode)]
                .iter()
                .any(|id| self.root.button(cx, id).clicked(actions))
            {
                self.qualification.open = false;
                self.trial_catalog_open = false;
            }
        }
        if self.page == "aisle_evidence"
            && b.aisle()
                .is_some_and(|w| self.qualification_actions(cx, actions, w))
        {
            return true;
        }
        if self.page == "aisle_run" {
            let arena = self
                .root
                .scene_task_browser(cx, ids!(scene_browser))
                .arena_url(cx);
            if b.aisle()
                .is_some_and(|w| w.nexus_arena != arena && !w.busy())
            {
                b.dispatch(Intent::Aisle(Action::SetNexusArena(arena)));
            }
            if self.pending_dora_job_finished {
                self.pending_dora_job_finished = false;
                self.root
                    .scene_task_browser(cx, ids!(scene_browser))
                    .refresh_catalog(cx, None);
                b.dispatch(Intent::Aisle(Action::RefreshHistory {
                    select_newest: true,
                }));
            }
            if self.root.button(cx, ids!(stage_sidebar_toggle)).clicked(actions) {
                self.root
                    .scene_task_browser(cx, ids!(scene_browser))
                    .toggle_collapsed(cx);
                self.root.redraw(cx);
                return true;
            }
            match self
                .root
                .scene_task_browser(cx, ids!(scene_browser))
                .action(actions)
            {
                SceneTaskBrowserAction::SelectedScenario(_sc_id)
                | SceneTaskBrowserAction::SelectedLiveStage(_sc_id) => {
                    let is_mujoco_sc = self
                        .root
                        .scene_task_browser(cx, ids!(scene_browser))
                        .selected_scenario()
                        .is_some_and(|s| s.is_mujoco());
                    let want_engine = if is_mujoco_sc {
                        run_gpu::SimPhysicsEngine::MuJoCo
                    } else {
                        run_gpu::SimPhysicsEngine::Nexus
                    };
                    if self.sim_engine != want_engine {
                        self.sim_engine = want_engine;
                        let url = self.sim_engine.arena_url();
                        if want_engine == run_gpu::SimPhysicsEngine::MuJoCo {
                            run_gpu::ensure_mujoco_server_running(&url);
                        }
                        self.arena_bridge.set_arena_url(&url);
                        self.live_gpu_state.reset_pose_cache();
                        self.live_gpu_aux_state.reset_pose_cache();
                    }
                    self.prepared_run = false;
                    self.user_selected_browser_scenario = true;
                    self.run_live_mode = true;
                    self.user_pinned_replay = false;
                    self.root.redraw(cx);
                    return true;
                }
                SceneTaskBrowserAction::SelectedFrozenSkill(sc_id) => {
                    let matched_exp = self
                        .root
                        .dora_factory_pane(cx, ids!(dora_factory_pane))
                        .select_scenario_experiment(cx, &sc_id);
                    if matched_exp {
                        self.dora_factory_open = true;
                        self.experiment_open = false;
                    } else {
                        // Scenario has a verified frozen skill / replay run without a separate RSI
                        // experiment record (e.g. MuJoCo bimanual T-shirt fold): open its newest
                        // 3D Metal replay directly instead of showing an unrelated old experiment!
                        let sc_opt = self
                            .root
                            .scene_task_browser(cx, ids!(scene_browser))
                            .selected_scenario();
                        let replay_idx = sc_opt.as_ref().and_then(|sc| {
                            self.project_tree
                                .matching_runs_for_scenario(sc, None)
                                .first()
                                .map(|(_, _, run)| run.history_idx)
                        });
                        self.dora_factory_open = false;
                        self.experiment_open = false;
                        if let Some(hidx) = replay_idx {
                            self.run_live_mode = false;
                            self.user_pinned_replay = true;
                            self.prepared_run = false;
                            self.user_selected_browser_scenario = true;
                            b.dispatch(Intent::Aisle(Action::SelectTrial(hidx)));
                        } else {
                            self.run_live_mode = true;
                            self.user_pinned_replay = false;
                        }
                    }
                    self.root.redraw(cx);
                    return true;
                }
                SceneTaskBrowserAction::SelectedHistoryRun { history_idx, .. } => {
                    self.dora_factory_open = false;
                    self.experiment_open = false;
                    self.run_live_mode = false;
                    self.user_pinned_replay = true;
                    self.prepared_run = false;
                    self.user_selected_browser_scenario = true;
                    b.dispatch(Intent::Aisle(Action::SelectTrial(history_idx)));
                    self.root.redraw(cx);
                    return true;
                }
                SceneTaskBrowserAction::ClickOnAir => {
                    self.experiment_open = false;
                    self.dora_factory_open = false;
                    self.run_live_mode = true;
                    self.user_pinned_replay = false;
                    self.user_selected_browser_scenario = false;
                    self.root.redraw(cx);
                    return true;
                }
                SceneTaskBrowserAction::RequestImportDialog => {
                    cx.open_select_file_dialog(
                        FileDialog::new()
                            .set_id(DIALOG_DORA_IMPORT)
                            .set_title("Open Saved Scene, Task, or Scenario JSON".into())
                            .add_filter(
                                "AISLE Scene / Task / Scenario JSON".into(),
                                vec!["json".into()],
                            ),
                    );
                    return true;
                }
                SceneTaskBrowserAction::ToggledCollapse(_) => {
                    self.root.redraw(cx);
                    return true;
                }
                SceneTaskBrowserAction::None => {}
            }
            if self.root.button(cx, ids!(run_live_skill_btn)).clicked(actions)
                || self.root.button(cx, ids!(run_rerun_btn)).clicked(actions)
            {
                let browser = self.root.scene_task_browser(cx, ids!(scene_browser));
                if let Some(sc) = browser.selected_scenario() {
                    if sc.frozen.as_ref().is_some_and(|f| f.passed) {
                        let is_mujoco_skill = sc.is_mujoco();
                        let url = if is_mujoco_skill {
                            self.sim_engine = run_gpu::SimPhysicsEngine::MuJoCo;
                            let u = self.sim_engine.arena_url();
                            run_gpu::ensure_mujoco_server_running(&u);
                            self.arena_bridge.set_arena_url(&u);
                            self.live_gpu_state.reset_pose_cache();
                            self.live_gpu_aux_state.reset_pose_cache();
                            u
                        } else {
                            browser.arena_url(cx)
                        };
                        self.user_selected_browser_scenario = false;
                        self.run_live_mode = true;
                        self.user_pinned_replay = false;
                        self.root
                            .dora_factory_pane(cx, ids!(dora_factory_pane))
                            .start_live_skill_run(cx, &sc, &url);
                        self.root.redraw(cx);
                        return true;
                    }
                }
                self.run_live_mode = true;
                self.user_pinned_replay = false;
                self.live_session_result_dir = None;
                b.dispatch(Intent::Aisle(Action::Run));
                return true;
            }
            if self.root.button(cx, ids!(stop_live_skill_btn)).clicked(actions) {
                let pane = self.root.dora_factory_pane(cx, ids!(dora_factory_pane));
                let url = pane.running_arena_url().unwrap_or_else(|| {
                    self.root
                        .scene_task_browser(cx, ids!(scene_browser))
                        .arena_url(cx)
                });
                pane.stop_active_or_external(&url);
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(goto_learn_btn)).clicked(actions)
                || self.root.button(cx, ids!(quad_open_rsi_btn)).clicked(actions)
            {
                self.dora_factory_open = true;
                self.experiment_open = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(live_layout_single)).clicked(actions)
                || self.root.button(cx, ids!(replay_layout_single)).clicked(actions)
            {
                self.run_quad_mode = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(live_layout_quad)).clicked(actions)
                || self.root.button(cx, ids!(replay_layout_quad)).clicked(actions)
            {
                self.run_quad_mode = true;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(live_settings_btn)).clicked(actions) {
                self.live_settings_open = !self.live_settings_open;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(live_aux_cam_top)).clicked(actions) {
                self.run_aux_cam_head = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(live_aux_cam_head)).clicked(actions) {
                self.run_aux_cam_head = true;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(switch_to_live_btn)).clicked(actions) {
                self.run_live_mode = true;
                self.user_pinned_replay = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(run_open_folder_btn)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::Open));
                return true;
            }
            // Clicking/dragging ANY stacked TimeSeriesPlot lane scrubs the 3D replay & all lanes in sync.
            let total_dur_s = self
                .run_stage_recording
                .as_ref()
                .map(|r| r.duration_s)
                .unwrap_or_else(|| {
                    b.aisle()
                        .and_then(|w| w.evidence["sim_time_s"].as_f64())
                        .unwrap_or(1.0)
                })
                .max(0.01);
            for plot_id in [
                ids!(replay_plot_0) as &[LiveId],
                ids!(replay_plot_1),
                ids!(replay_plot_2),
                ids!(replay_plot_3),
                ids!(replay_plot_4),
            ] {
                let uid = self.root.time_series_plot(cx, plot_id).widget_uid();
                if let Some(act) = actions.find_widget_action(uid) {
                    if let TimeSeriesPlotAction::CursorMoved(t) = act.cast() {
                        self.run_stage_replay_cursor.pause();
                        let view = self.root.metal_replay_view(cx, ids!(run_replay_view));
                        let n = if view.has_gpu_frames() {
                            view.frame_count()
                        } else {
                            self.run_stage_video_frames.len()
                        };
                        if let Some(idx) = self
                            .run_stage_recording
                            .as_ref()
                            .filter(|r| r.video_steps.len() == n)
                            .and_then(|r| r.frame_at_time(t))
                        {
                            self.run_stage_replay_cursor.seek_index(idx);
                        } else {
                            self.run_stage_replay_cursor
                                .seek_norm((t / total_dur_s).clamp(0.0, 1.0));
                        }
                        self.root.redraw(cx);
                        return true;
                    }
                }
            }
            match self
                .root
                .metal_replay_view(cx, ids!(run_replay_view))
                .action(actions)
            {
                MetalReplayAction::CameraChanged(_) => {
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::Seek(v)) => {
                    self.run_stage_replay_cursor.pause();
                    self.run_stage_replay_cursor.seek_norm(v);
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::TogglePlay) => {
                    self.run_stage_replay_cursor
                        .toggle_play(std::time::Instant::now());
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::StepBack) => {
                    self.run_stage_replay_cursor.step_back();
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::StepForward) => {
                    self.run_stage_replay_cursor.step_forward();
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::CycleSpeed) => {
                    self.run_stage_replay_cursor
                        .cycle_speed(std::time::Instant::now());
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::ToggleLoop) => {
                    self.run_stage_replay_cursor.toggle_loop();
                    return true;
                }
                MetalReplayAction::Scrubber(ReplayScrubberAction::None)
                | MetalReplayAction::None => {}
            }
            if self.root.button(cx, ids!(start_run)).clicked(actions)
                || self.root.button(cx, ids!(restart_run)).clicked(actions)
            {
                self.run_live_mode = true;
                self.live_session_result_dir = None;
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(engine_choice)).selected(actions) {
                let dora_busy = self
                    .root
                    .dora_factory_pane(cx, ids!(dora_factory_pane))
                    .is_running();
                let local_busy = b.aisle().is_some_and(|w| w.busy());
                let arena_busy = self.arena_bridge.latest_snapshot().is_some_and(|s| {
                    s.last_tick_changed
                        .is_some_and(|ts| ts.elapsed() <= std::time::Duration::from_secs(4))
                });
                if dora_busy || local_busy || arena_busy {
                    let cur_idx = if self.sim_engine == run_gpu::SimPhysicsEngine::MuJoCo {
                        1
                    } else {
                        0
                    };
                    self.root
                        .drop_down(cx, ids!(engine_choice))
                        .set_selected_item(cx, cur_idx);
                    self.root.redraw(cx);
                    return true;
                }
                let next_engine = if idx == 1 {
                    run_gpu::SimPhysicsEngine::MuJoCo
                } else {
                    run_gpu::SimPhysicsEngine::Nexus
                };
                self.prepared_run = false;
                self.sim_engine = next_engine;
                self.user_selected_browser_scenario = false;
                self.user_pinned_replay = false;
                self.run_live_mode = true;
                let url = self.sim_engine.arena_url();
                if next_engine == run_gpu::SimPhysicsEngine::MuJoCo {
                    run_gpu::ensure_mujoco_server_running(&url);
                }
                self.arena_bridge.set_arena_url(&url);
                self.live_gpu_state.reset_pose_cache();
                self.live_gpu_aux_state.reset_pose_cache();
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(dora_mode)).clicked(actions) {
                self.dora_factory_open = true;
                self.experiment_open = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(experiment_mode)).clicked(actions) {
                self.experiment_open = true;
                self.dora_factory_open = false;
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(local_run)).clicked(actions) {
                self.experiment_open = false;
                self.dora_factory_open = false;
                self.run_live_mode = true;
                self.user_pinned_replay = false;
                if b.aisle().is_some_and(|w| w.workers_open && !w.busy()) {
                    b.dispatch(Intent::Aisle(Action::Workers(false)));
                }
                self.root.redraw(cx);
                return true;
            }
            if self.root.button(cx, ids!(workers)).clicked(actions) {
                self.experiment_open = false;
                self.dora_factory_open = false;
                let open = b.aisle().is_some_and(|w| !w.workers_open);
                b.dispatch(Intent::Aisle(Action::Workers(open)));
                self.root.redraw(cx);
                return true;
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(worker_choice)).selected(actions) {
                if let Some(alias) = self.worker_aliases.get(idx).cloned() {
                    self.root.text_input(cx, ids!(node)).set_text(cx, &alias);
                    b.dispatch(Intent::Aisle(Action::ConnectWorker(alias)));
                    return true;
                }
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(live_mode_choice)).selected(actions) {
                let mode = match idx {
                    0 => LiveViewMode::Live,
                    1 => LiveViewMode::Sneak,
                    _ => LiveViewMode::Off,
                };
                b.dispatch(Intent::Aisle(Action::SetLiveViewMode(mode)));
                return true;
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(live_window_choice)).selected(actions) {
                let win = SimViewWindow::from_u8(idx as u8);
                b.dispatch(Intent::Aisle(Action::SetLiveViewWindow(win)));
                return true;
            }
            if self.root.button(cx, ids!(sneak_btn)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::SneakViewNow));
                return true;
            }
            if self.root.button(cx, ids!(live_cadence_basis)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::ToggleLiveCadenceBasis));
                return true;
            }
            if self.root.button(cx, ids!(live_cadence_rate)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::CycleLiveCadenceRate));
                return true;
            }
            if self.root.button(cx, ids!(run_record_video)).clicked(actions) {
                let next = b.aisle().is_some_and(|w| !w.record_video);
                b.dispatch(Intent::Aisle(Action::SetRecordVideo(next)));
                return true;
            }
            if self.root.button(cx, ids!(run_record_fps)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::CycleRecordVideoFps));
                return true;
            }
            match self
                .root
                .dora_factory_pane(cx, ids!(dora_factory_pane))
                .action(actions)
            {
                dora_factory::DoraFactoryAction::JobFinished => {
                    self.root
                        .scene_task_browser(cx, ids!(scene_browser))
                        .refresh_catalog(cx, None);
                    b.dispatch(Intent::Aisle(Action::RefreshHistory {
                        select_newest: true,
                    }));
                    return true;
                }
                dora_factory::DoraFactoryAction::OpenLiveSimulation(sid) => {
                    self.prepared_run = false;
                    self.dora_factory_open = false;
                    self.experiment_open = false;
                    self.run_live_mode = true;
                    self.user_pinned_replay = false;
                    if !sid.is_empty() {
                        self.root
                            .scene_task_browser(cx, ids!(scene_browser))
                            .select_by_id(cx, &sid);
                    }
                    self.root.redraw(cx);
                    return true;
                }
                dora_factory::DoraFactoryAction::None => {}
            }
        }
        if self.page == "aisle_evidence" {
            if self.root.button(cx, ids!(ev_history_toggle)).clicked(actions) {
                self.ev_history_open = !self.ev_history_open;
                self.root.redraw(cx);
                return true;
            }
            if let RunHistoryAction::Select(orig_idx) = self
                .root
                .run_history_list(cx, ids!(ev_history_list))
                .action(actions)
            {
                b.dispatch(Intent::Aisle(Action::SelectTrial(orig_idx)));
                return true;
            }
            if self.root.button(cx, ids!(ev_view_both)).clicked(actions) {
                self.ev_view_mode = EvidenceViewMode::Both;
                return true;
            }
            if self.root.button(cx, ids!(ev_view_video)).clicked(actions) {
                self.ev_view_mode = EvidenceViewMode::Video;
                return true;
            }
            if self.root.button(cx, ids!(ev_view_curve)).clicked(actions) {
                self.ev_view_mode = EvidenceViewMode::Curve;
                return true;
            }
            if let MetalReplayAction::CameraChanged(_) =
                self.root.metal_replay_view(cx, ids!(ev_replay)).action(actions)
            {
                return true;
            }
            if let MetalReplayAction::CameraChanged(_) =
                self.root.metal_replay_view(cx, ids!(ev_replay_aux)).action(actions)
            {
                return true;
            }
            for plot_id in [
                ids!(ev_plot_0) as &[LiveId],
                ids!(ev_plot_1),
                ids!(ev_plot_2),
                ids!(ev_plot_3),
                ids!(ev_plot_4),
            ] {
                let uid = self.root.time_series_plot(cx, plot_id).widget_uid();
                if let Some(act) = actions.find_widget_action(uid) {
                    if let TimeSeriesPlotAction::CursorMoved(t) = act.cast() {
                        self.run_replay.pause();
                        let ev_replay = self.root.metal_replay_view(cx, ids!(ev_replay));
                        let video_len = if ev_replay.has_gpu_frames() {
                            ev_replay.frame_count()
                        } else {
                            self.run_video_frames.len()
                        };
                        if let Some(rec) = b.aisle().and_then(|w| w.recording_channels.as_ref()) {
                            let dur = rec.duration_s.max(0.1);
                            if let Some(idx) = rec
                                .frame_at_time(t)
                                .filter(|_| rec.video_steps.len() == video_len && video_len > 0)
                            {
                                self.run_replay.seek_index(idx);
                            } else {
                                self.run_replay.seek_norm((t / dur).clamp(0.0, 1.0));
                            }
                        }
                        self.root.redraw(cx);
                        return true;
                    }
                }
            }
            match self.root.replay_scrubber(cx, ids!(run_scrubber)).action(actions) {
                ReplayScrubberAction::Seek(v) => {
                    self.run_replay.pause();
                    self.run_replay.seek_norm(v);
                    return true;
                }
                ReplayScrubberAction::TogglePlay => {
                    self.run_replay.toggle_play(std::time::Instant::now());
                    return true;
                }
                ReplayScrubberAction::StepBack => {
                    self.run_replay.step_back();
                    return true;
                }
                ReplayScrubberAction::StepForward => {
                    self.run_replay.step_forward();
                    return true;
                }
                ReplayScrubberAction::CycleSpeed => {
                    self.run_replay.cycle_speed(std::time::Instant::now());
                    return true;
                }
                ReplayScrubberAction::ToggleLoop => {
                    self.run_replay.toggle_loop();
                    return true;
                }
                ReplayScrubberAction::None => {}
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(trial_selector)).selected(actions) {
                b.dispatch(Intent::Aisle(Action::SelectTrial(idx)));
                return true;
            }
        }
        if self.page == "aisle_scene" {
            if self.root.button(cx, ids!(composer_mode)).clicked(actions) {
                self.composer_open = true;
                self.survey_open = false;
                return true;
            }
            if self.root.button(cx, ids!(asset_mode)).clicked(actions) {
                self.survey_open = true;
                self.composer_open = false;
                return true;
            }
            if self.root.button(cx, ids!(conditions_mode)).clicked(actions) {
                self.survey_open = false;
                self.composer_open = false;
            }
        }
        if self.page == "aisle_robot" {
            if let Some(idx) = self.root.drop_down(cx, ids!(robot_menu)).selected(actions) {
                self.root.drop_down(cx, ids!(robot_menu)).set_selected_item(cx, 0);
                match idx {
                    1 => {
                        b.dispatch(Intent::Aisle(Action::Select(Robot::Nano)));
                        return true;
                    }
                    2 => {
                        b.dispatch(Intent::Aisle(Action::Select(Robot::G1)));
                        return true;
                    }
                    3 => {
                        b.dispatch(Intent::Aisle(Action::Inspect));
                        return true;
                    }
                    4 => {
                        b.dispatch(Intent::Aisle(Action::ClearCalibration));
                        return true;
                    }
                    _ => {}
                }
            }
            if self.root.button(cx, ids!(robot_ribbon_inspect)).clicked(actions) {
                b.dispatch(Intent::Aisle(Action::Inspect));
                return true;
            }
            if let Some(idx) = self.root.drop_down(cx, ids!(robot_choice)).selected(actions) {
                let robot = if idx == 1 { Robot::G1 } else { Robot::Nano };
                b.dispatch(Intent::Aisle(Action::Select(robot)));
                return true;
            }
            if self.root.button(cx, ids!(import_calibration)).clicked(actions) {
                let path = self.root.text_input(cx, ids!(calibration_path)).text();
                b.dispatch(Intent::Aisle(Action::ImportCalibration(path.into())));
                return true;
            }
            for (id, mode) in [(ids!(robot_mode) as &[LiveId], RobotMode::Model), (ids!(cameras_mode), RobotMode::Cameras), (ids!(hardware_mode), RobotMode::Hardware)] {
                if self.root.button(cx, id).clicked(actions) {
                    self.robot_mode = mode;
                    self.joint_robot = None;
                    return true;
                }
            }
            if self.root.button(cx, ids!(joint_mode)).clicked(actions) { self.robot_mode = RobotMode::Joints; }
            if self.handle_joint_inspector(cx, actions, b) { return true; }
        }
        let Some(_) = b.aisle() else {
            return false;
        };
        if self.root.button(cx, ids!(room_details)).clicked(actions) {
            self.detailed_trial = if self.detailed_trial.is_some() {
                None
            } else {
                b.aisle().and_then(|w| w.selected.clone())
            };
            return true;
        }
        if self.root.button(cx, ids!(connect)).clicked(actions) {
            let alias = self.root.text_input(cx, ids!(node)).text();
            b.dispatch(Intent::Aisle(Action::ConnectWorker(alias)));
            return true;
        }
        for (id, side) in [
            (ids!(previous_change) as &[LiveId], RevisionSide::Previous),
            (ids!(current_change), RevisionSide::Current),
        ] {
            if self.root.button(cx, id).clicked(actions) {
                let target = b.aisle().and_then(|w| {
                    let frame = w.change_frame(side)?;
                    Some((w.dataset_for(&frame.trial)?, frame.time_s))
                });
                if let Some((dataset, time)) = target {
                    b.dispatch(Intent::OpenFolder(dataset));
                    b.dispatch(Intent::Seek(time));
                } else {
                    b.dispatch(Intent::Aisle(Action::ExportChange(side)));
                }
                return true;
            }
        }
        if self.root.button(cx, ids!(replay)).clicked(actions) {
            if let Some(path) = b.aisle().and_then(|w| w.dataset.clone()) {
                b.dispatch(Intent::OpenFolder(path));
            }
            return true;
        }
        if self.root.button(cx, ids!(stop_run)).clicked(actions) {
            if !b.aisle().is_some_and(|w| w.running_local_trial()) {
                let pane = self.root.dora_factory_pane(cx, ids!(dora_factory_pane));
                let url = pane.running_arena_url().unwrap_or_else(|| {
                    self.root
                        .scene_task_browser(cx, ids!(scene_browser))
                        .arena_url(cx)
                });
                pane.stop_active_or_external(&url);
            }
            b.dispatch(Intent::Aisle(Action::Stop));
            self.root.redraw(cx);
            return true;
        }
        for (id, act) in [
            (ids!(inspect) as &[LiveId], Action::Inspect),
            (ids!(standard), Action::Fixture(false)),
            (ids!(compliant), Action::Fixture(true)),
            (ids!(onboard), Action::ToggleOnboardContext),
            (ids!(device_mode), Action::ShowDevice),
            (ids!(room_baseline), Action::ToggleRoomBaseline),
            (ids!(device_replay), Action::DevicePreflight(None)),
            (ids!(device_stop), Action::Stop),
            (ids!(device_folder), Action::OpenPreflight),
            (ids!(trial_mode), Action::ShowEvaluation(false)),
            (ids!(decision_rgb), Action::InspectDecision),
            (ids!(evaluation_mode), Action::ShowEvaluation(true)),
            (ids!(earlier_failure), Action::SelectFailure(false)),
            (ids!(later_failure), Action::SelectFailure(true)),
            (ids!(conditions_mode), Action::EditRoom(false)),
            (ids!(clear_calibration), Action::ClearCalibration),
            (ids!(review_controller), Action::ReviewController),
            (ids!(older), Action::OlderPlan),
            (ids!(newer), Action::NewerPlan),
            (ids!(clock), Action::ToggleObservationClock),
            (ids!(period), Action::CycleBackgroundPeriod),
            (ids!(sample_job), Action::Worker(WorkerAction::Sample)),
            (ids!(refresh), Action::Worker(WorkerAction::Refresh)),
            (ids!(queue_stream), Action::Worker(WorkerAction::Stream)),
            (
                ids!(queue_background),
                Action::Worker(WorkerAction::Observations),
            ),
            (ids!(older_job), Action::Worker(WorkerAction::Previous)),
            (ids!(newer_job), Action::Worker(WorkerAction::Next)),
            (ids!(cancel_job), Action::Worker(WorkerAction::Cancel)),
            (ids!(fetch_job), Action::Worker(WorkerAction::Fetch)),
            (ids!(start_run), Action::Run),
            (ids!(pause_run), Action::TogglePause),
            (ids!(restart_run), Action::Restart),
            (ids!(stop_run), Action::Stop),
            (ids!(previous), Action::Previous),
            (ids!(next), Action::Next),
            (ids!(folder), Action::Open),
            (ids!(export), Action::Export),
        ] {
            if self.root.button(cx, id).clicked(actions) {
                b.dispatch(Intent::Aisle(act));
                return true;
            }
        }
        if self.root.button(cx, ids!(device_listen)).clicked(actions) {
            let endpoint = self.root.text_input(cx, ids!(device_endpoint)).text();
            b.dispatch(Intent::Aisle(Action::DevicePreflight(Some(endpoint))));
            return true;
        }
        let compare = self
            .root
            .button(cx, ids!(compare_archives))
            .clicked(actions);
        if compare || self.root.button(cx, ids!(verify_archive)).clicked(actions) {
            let archive = self
                .root
                .text_input(cx, ids!(archive_path))
                .text()
                .trim()
                .to_owned();
            let baseline = compare.then(|| {
                self.root
                    .text_input(cx, ids!(baseline_path))
                    .text()
                    .trim()
                    .to_owned()
            });
            b.dispatch(Intent::Aisle(Action::Evaluate { archive, baseline }));
            return true;
        }
        if self.root.button(cx, ids!(save_environment)).clicked(actions) {
            let ambient = self.root.text_input(cx, ids!(room_ambient)).text();
            let friction = self.root.text_input(cx, ids!(room_friction)).text();
            b.dispatch(Intent::Aisle(Action::SetRoomEnvironment { ambient, friction }));
            return true;
        }
        let reference = self.root.button(cx, ids!(reference)).clicked(actions)
            || self.root.button(cx, ids!(task_ribbon_base)).clicked(actions);
        let revise = self.root.button(cx, ids!(revise_codex)).clicked(actions);
        if reference
            || revise
            || self.root.button(cx, ids!(codex)).clicked(actions)
            || self.root.button(cx, ids!(task_ribbon_ai)).clicked(actions)
        {
            let input = self.root.text_input(cx, ids!(instruction));
            let existing = input.text().trim().to_owned();
            let task = if !existing.is_empty() {
                existing
            } else {
                let fallback = active_scene_instruction(b).unwrap_or_else(|| REFERENCE.to_string());
                input.set_text(cx, &fallback);
                fallback
            };
            b.dispatch(Intent::Aisle(Action::Prepare {
                onboard_rgb: None,
                task,
                planner: if reference {
                    Planner::Reference
                } else {
                    Planner::Codex
                },
                revise,
            }));
            return true;
        }
        false
    }
}


fn active_scene_instruction(b:&dyn Backend)->Option<String> {
    let w=b.aisle()?;
    let store=dorobot_studio_core::survey::Survey::new(dorobot_studio_core::runtime::user_data().join("aisle/survey"));
    let (_,path)=store.active_task_for(w.robot.name()).ok()??;
    let t:dorobot_studio_core::survey::task::BoundTask=serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    Some(t.instruction)
}
