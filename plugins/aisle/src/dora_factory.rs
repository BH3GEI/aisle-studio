//! Data-First **RSI Experiments (`自进化实验`)** 3-View Dashboard & Concurrent Worker Control.
//!
//! 3 tightly linked views forming a complete closed loop:
//!   1. `Overview` (`总览看板`): 4-slot live concurrent worker strip (`W1 :8766` .. `W4 :8769`),
//!      KPI summary strip, filterable Experiment Fleet table, round-by-round convergence Spark
//!      chart (with Gate threshold line), and global failure-cause Pareto bars.
//!   2. `Builder` (`实验定义`): First-class persisted `experiment_spec.json` editor with built-in
//!      and user templates, clone-from-history, multi-scenario binding, Warm-start / Curriculum /
//!      Gate / Concurrency controls, real preflight estimator, and live JSON / CLI preview.
//!   3. `Detail` (`实验深潜`): 5-stage RSI pipeline bar, clickable `Round × Trial` heatmap matrix
//!      (click any cell to inspect that trial's exact `dora.log`, checks, and `gpu_frames.json`),
//!      L2 `plan.json` structural diff / artifacts / live logs, failure diagnosis, and a compact
//!      collapsible 3D spot-check window with 1-click jump to `Live Simulation`.

use crate::metal_replay_view::{MetalReplayAction, MetalReplayViewWidgetExt};
use crate::replay_scrubber::{ReplayCursor, ReplayScrubberAction};
use crate::rsi_worker_pool::RsiWorkerPool;
use crate::run_gpu;
use dorobot_nexus_native::LiveSceneFrame;
use dorobot_studio_core::{
    api::{
        dora_factory::{self, DoraScenarioSummary},
        rsi_experiments::{
            self, FailureCategory, RsiDashboardSnapshot, RsiExperimentRecord, RsiExperimentSpec,
            RsiExperimentStatus,
        },
        skill_registry::friendly_scenario_title,
    },
    i18n, runtime,
    ui::frame::{self, Themed},
};
use dorobot_studio_plugin::*;
use dorobot_ux::kit::{SparkWidgetExt, SparkWidgetRefExt};
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

const ARCH_CHOICES: [&str; 2] = ["l2", "l1"];
const AGENT_CHOICES: [&str; 4] = ["codex", "agy", "claude", "octos"];
const EFFORT_CHOICES: [&str; 5] = ["auto", "low", "medium", "high", "xhigh"];
const DISTILL_CHOICES: [&str; 3] = ["auto", "agent", "deterministic"];
const PERC_CHOICES: [&str; 3] = ["rust", "vlm-dryrun", "vlm"];
const TARGET_CHOICES: [&str; 3] = ["sim", "real-nano-mock", "real-nano"];
const EVALUATOR_CHOICES: [&str; 3] = ["octos", "codex", "none"];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DoraFactoryAction {
    #[default]
    None,
    JobFinished,
    OpenLiveSimulation(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum RsiViewMode {
    #[default]
    Overview,
    Builder,
    Detail,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum ExpTableFilter {
    #[default]
    All,
    Running,
    Frozen,
    Failed,
    Draft,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum DetailSubTab {
    #[default]
    PlanDiff,
    Artifacts,
    Log,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum SpecPreviewMode {
    #[default]
    Json,
    Cli,
}

fn phase_step_index(phase: &str) -> usize {
    match phase {
        "starting" | "explore" => 0,
        "plan" | "distill" => 1,
        "gate" => 2,
        "repair" | "gate_failed" | "failed" => 3,
        "frozen" | "passed" => 4,
        _ => 0,
    }
}

fn phase_label_short(phase: &str, zh: bool) -> &'static str {
    match (phase, zh) {
        ("starting", true) => "启动中",
        ("starting", false) => "Starting",
        ("explore", true) => "探索中",
        ("explore", false) => "Explore",
        ("plan", true) => "L2 编排",
        ("plan", false) => "Plan",
        ("distill", true) => "蒸馏中",
        ("distill", false) => "Distill",
        ("gate", true) => "扰动门禁",
        ("gate", false) => "Gate",
        ("repair", true) => "归因修复",
        ("repair", false) => "Repair",
        ("frozen", true) => "已冻结",
        ("frozen", false) => "Frozen",
        ("passed", true) => "已通过",
        ("passed", false) => "Passed",
        ("gate_failed" | "failed", true) => "待调参",
        ("gate_failed" | "failed", false) => "Needs Tune",
        ("draft", true) => "草稿",
        ("draft", false) => "Draft",
        _ => "—",
    }
}

script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*
    mod.widgets.DoraFactoryPaneBase = #(DoraFactoryPane::register_widget(vm))

    let Card = mod.widgets.ux.Card{padding:10.0 spacing:6.0 flow:Down draw_bg +:{light:mod.widgets.ux.LIGHT border_radius:7.0}}
    let Bar = View{width:Fill height:Fit flow:Right spacing:6 align:Align{y:0.5}}
    let Section = Label{width:Fit max_lines:1 text:"" draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.TEXT_META{}}}
    let Title = Label{width:Fill max_lines:1 text_overflow:Ellipsis text:"" draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_BOLD{font_size:12.6}}}
    let SubTitle = Label{width:Fit max_lines:1 text:"" draw_text +:{light:mod.widgets.ux.LIGHT text_style:mod.widgets.ux.FONT_BOLD{font_size:11.6}}}
    let Body = Label{width:Fill max_lines:0 text:"" draw_text +:{light:mod.widgets.ux.LIGHT}}
    let Tool = mod.widgets.ux.ToolButton{height:27 min_height:27}
    let Primary = mod.widgets.ux.PrimaryButton{height:28 min_height:28}
    let StopBtn = mod.widgets.ux.StopButton{height:27 min_height:27}
    let Choice = mod.widgets.AisleChoice{height:27 draw_text +:{max_lines:1 text_overflow:Ellipsis}}

    let Field = TextInput{
        width: Fill height: 27 min_height: 0 margin: 0
        padding: Inset{left: 8 right: 8 top: 4 bottom: 4}
        draw_bg +: {
            light: uniform(mod.widgets.ux.LIGHT)
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 4.0)
                let base = mix(#x1A1C21, #xFFFFFF, self.light)
                let hov = mix(#x22252C, #xF7F9FC, self.light)
                let edge = mix(#x3A3E48, #xC7CCD4, self.light)
                let acc = mix(#x0A84FF, #x007AFF, self.light)
                sdf.fill_keep(mix(base, hov, self.hover * 0.65))
                sdf.stroke(mix(edge, acc, self.focus), 1.0)
                return sdf.result
            }
        }
        draw_text +: {
            light: uniform(mod.widgets.ux.LIGHT)
            text_style: mod.widgets.ux.FONT_REGULAR{font_size: 11.2}
            get_color: fn() {
                let normal = mix(#xF3F4F6, #x1C1C1E, self.light)
                let empty = mix(#x717888, #x8E95A2, self.light)
                return mix(normal, empty, self.empty)
            }
        }
    }

    let SegBtn = mod.widgets.nx.NxBtn {
        width: Fit height: 28 min_height: 28
        padding: Inset{left: 11 right: 11 top: 0 bottom: 0}
        align: Align{x: 0.5 y: 0.5}
        draw_text +: {
            light: mod.widgets.ux.LIGHT
            text_style: mod.widgets.ux.FONT_MEDIUM{font_size: 11.4}
            get_color: fn() {
                let idle = mix(#x9CA3AF, #x4B5563, self.light)
                let sel = mix(#x64B5FF, #x1E6DF8, self.light)
                return mix(idle, sel, self.on)
            }
        }
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 5.0)
                let idle = mix(#x20232B, #xF1F3F6, self.light)
                let hov = mix(#x2A2F3A, #xE7ECF3, self.light)
                let sel = mix(#x173250, #xFFFFFF, self.light)
                sdf.fill_keep(mix(mix(idle, hov, self.hover), sel, self.on))
                let edge_i = mix(#x303542, #xE2E6EE, self.light)
                let edge_s = mix(#x0A84FF, #x1E6DF8, self.light)
                sdf.stroke(mix(edge_i, edge_s, self.on), mix(0.8, 1.2, self.on))
                return sdf.result
            }
        }
    }

    let Pill = mod.widgets.nx.NxBtn {
        width: Fit height: 24 min_height: 24
        padding: Inset{left: 8 right: 8 top: 0 bottom: 0}
        align: Align{x: 0.5 y: 0.5}
        draw_text +: {
            light: mod.widgets.ux.LIGHT
            text_style: mod.widgets.ux.FONT_MEDIUM{font_size: 10.6}
            get_color: fn() {
                let idle = mix(#xAEB6C4, #x4B5563, self.light)
                let sel = mix(#x64B5FF, #x0066CC, self.light)
                return mix(idle, sel, self.on)
            }
        }
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 4.0)
                let idle = mix(#x242831, #xEFF2F7, self.light)
                let hov = mix(#x2E333F, #xE2E9F5, self.light)
                let sel = mix(#x19334D, #xDCEBFF, self.light)
                sdf.fill_keep(mix(mix(idle, hov, self.hover), sel, self.on))
                let edge_i = mix(#x343844, #xD6DCE6, self.light)
                let edge_s = mix(#x0A84FF, #x007AFF, self.light)
                sdf.stroke(mix(edge_i, edge_s, self.on), 1.0)
                return sdf.result
            }
        }
    }

    let WorkerSlotBg = mod.widgets.nx.NxBtn {
        width: Fill height: Fill
        align: Align{x: 0.0 y: 0.0}
        draw_text +: { get_color: fn() { return vec4(0.0, 0.0, 0.0, 0.0) } }
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            busy: instance(0.0)
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 6.0)
                let idle_bg = mix(#x1C1F26, #xF8FAFC, self.light)
                let busy_bg = mix(#x192534, #xFFFFFF, self.light)
                let sel_bg = mix(#x18314E, #xEDF5FF, self.light)
                let base = mix(idle_bg, busy_bg, self.busy)
                let hov = mix(#x262B36, #xEEF4FC, self.light)
                sdf.fill_keep(mix(mix(base, hov, self.hover * 0.6), sel_bg, self.on))
                let e_idle = mix(#x303642, #xD8DEE9, self.light)
                let e_busy = mix(#x22C55E, #x16A34A, self.light)
                let e_sel = mix(#x0A84FF, #x1E6DF8, self.light)
                let edge = mix(mix(e_idle, e_busy, self.busy * 0.7), e_sel, self.on)
                sdf.stroke(edge, mix(1.0, 1.5, self.on))
                return sdf.result
            }
        }
    }

    let ProgressBar = View {
        width: Fill height: 6 show_bg: true
        draw_bg +: {
            light: uniform(mod.widgets.ux.LIGHT)
            ratio: instance(0.0)
            tone: instance(0.0)
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.0, 0.0, self.rect_size.x, self.rect_size.y, 3.0)
                sdf.fill(mix(#x2A2F3A, #xE6EAF0, self.light))
                let w = max(0.0, min(1.0, self.ratio)) * self.rect_size.x
                if w > 1.0 {
                    let is_ok = step(0.5, self.tone) * step(self.tone, 1.5)
                    let is_warn = step(1.5, self.tone) * step(self.tone, 2.5)
                    let is_fail = step(2.5, self.tone)
                    let c_blue = mix(#x3B82F6, #x1E6DF8, self.light)
                    let c_ok = mix(#x22C55E, #x16A34A, self.light)
                    let c_warn = mix(#xF59E0B, #xD97706, self.light)
                    let c_fail = mix(#xEF4444, #xDC2626, self.light)
                    let fill_c = mix(mix(mix(c_blue, c_ok, is_ok), c_warn, is_warn), c_fail, is_fail)
                    sdf.box(0.0, 0.0, w, self.rect_size.y, 3.0)
                    sdf.fill(fill_c)
                }
                return sdf.result
            }
        }
    }

    let KpiNum = Label {
        width: Fill height: Fit max_lines: 1 text_overflow: Ellipsis
        draw_text +: {
            light: mod.widgets.ux.LIGHT
            tone: instance(0.0)
            text_style: mod.widgets.ux.FONT_BOLD{font_size: 15.5}
            get_color: fn() {
                let is_ok = step(0.5, self.tone) * step(self.tone, 1.5)
                let is_warn = step(1.5, self.tone) * step(self.tone, 2.5)
                let is_fail = step(2.5, self.tone)
                let c0 = mix(#xF3F4F6, #x111827, self.light)
                let c1 = mix(#x4ADE80, #x15803D, self.light)
                let c2 = mix(#xFBBF24, #xB45309, self.light)
                let c3 = mix(#xF87171, #xDC2626, self.light)
                return mix(mix(mix(c0, c1, is_ok), c2, is_warn), c3, is_fail)
            }
        }
    }

    let ToneLabel = Label {
        width: Fit height: Fit max_lines: 1 text_overflow: Ellipsis
        draw_text +: {
            light: mod.widgets.ux.LIGHT
            tone: instance(0.0)
            text_style: mod.widgets.ux.FONT_BOLD{font_size: 10.4}
            get_color: fn() {
                let is_ok = step(0.5, self.tone) * step(self.tone, 1.5)
                let is_warn = step(1.5, self.tone) * step(self.tone, 2.5)
                let is_fail = step(2.5, self.tone)
                let c0 = mix(#x9CA3AF, #x4B5563, self.light)
                let c1 = mix(#x4ADE80, #x15803D, self.light)
                let c2 = mix(#x60A5FA, #x1E6DF8, self.light)
                let c3 = mix(#xF87171, #xDC2626, self.light)
                return mix(mix(mix(c0, c1, is_ok), c2, is_warn), c3, is_fail)
            }
        }
    }

    let PipeStage = View {
        width: Fill height: 38 flow: Down align: Align{x: 0.5 y: 0.5} spacing: 1 show_bg: true
        draw_bg +: {
            light: uniform(mod.widgets.ux.LIGHT)
            state: instance(0.0) // 0=pending, 1=done, 2=active, 3=failed
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 6.0)
                let is_done = step(0.5, self.state) * step(self.state, 1.5)
                let is_act = step(1.5, self.state) * step(self.state, 2.5)
                let is_fail = step(2.5, self.state)
                let bg0 = mix(#x1E2128, #xF8FAFC, self.light)
                let bg1 = mix(#x152B1E, #xECFDF3, self.light)
                let bg2 = mix(#x163861, #x1E6DF8, self.light)
                let bg3 = mix(#x3B181B, #xFEF2F2, self.light)
                let bg = mix(mix(mix(bg0, bg1, is_done), bg2, is_act), bg3, is_fail)
                let e0 = mix(#x303642, #xE2E6EE, self.light)
                let e1 = mix(#x22C55E, #x86EFAC, self.light)
                let e2 = mix(#x3B82F6, #x1D4ED8, self.light)
                let e3 = mix(#xEF4444, #xFCA5A5, self.light)
                let ed = mix(mix(mix(e0, e1, is_done), e2, is_act), e3, is_fail)
                sdf.fill_keep(bg)
                sdf.stroke(ed, 1.0)
                return sdf.result
            }
        }
        st_lbl := Label {
            width: Fit height: Fit max_lines: 1
            draw_text +: {
                light: mod.widgets.ux.LIGHT
                active: instance(0.0)
                text_style: mod.widgets.ux.FONT_BOLD{font_size: 10.3}
                get_color: fn() {
                    let normal = mix(#xE5E7EB, #x1F2937, self.light)
                    return mix(normal, #xFFFFFF, self.active)
                }
            }
            text: ""
        }
    }

    let MatrixCellBtn = mod.widgets.nx.NxBtn {
        width: Fill height: 30 min_height: 30
        padding: Inset{left: 2 right: 2 top: 0 bottom: 0}
        align: Align{x: 0.5 y: 0.5}
        draw_text +: {
            light: mod.widgets.ux.LIGHT
            tone: instance(0.0) // 0=empty/skip, 1=pass, 2=running, 3=fail
            text_style: mod.widgets.ux.FONT_MEDIUM{font_size: 10.0}
            max_lines: 1 text_overflow: Ellipsis
            get_color: fn() {
                let is_ok = step(0.5, self.tone) * step(self.tone, 1.5)
                let is_run = step(1.5, self.tone) * step(self.tone, 2.5)
                let is_fail = step(2.5, self.tone)
                let c0 = mix(#x717888, #x6B7280, self.light)
                let c1 = mix(#x86EFAC, #x15803D, self.light)
                let c2 = mix(#x93C5FD, #x1D4ED8, self.light)
                let c3 = mix(#xFCA5A5, #xB91C1C, self.light)
                return mix(mix(mix(c0, c1, is_ok), c2, is_run), c3, is_fail)
            }
        }
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            tone: instance(0.0)
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 4.0)
                let is_ok = step(0.5, self.tone) * step(self.tone, 1.5)
                let is_run = step(1.5, self.tone) * step(self.tone, 2.5)
                let is_fail = step(2.5, self.tone)
                let b0 = mix(#x20232B, #xF3F4F6, self.light)
                let b1 = mix(#x152C1F, #xDCFCE7, self.light)
                let b2 = mix(#x173152, #xDBEAFE, self.light)
                let b3 = mix(#x3A191D, #xFEE2E2, self.light)
                let bg = mix(mix(mix(b0, b1, is_ok), b2, is_run), b3, is_fail)
                let e0 = mix(#x303642, #xE5E7EB, self.light)
                let e_sel = mix(#x0A84FF, #x1E6DF8, self.light)
                sdf.fill_keep(bg)
                sdf.stroke(mix(e0, e_sel, self.on), mix(0.8, 1.8, self.on))
                return sdf.result
            }
        }
    }

    let TableRowBg = mod.widgets.nx.NxBtn {
        width: Fill height: 46 min_height: 46
        draw_text +: { get_color: fn() { return vec4(0.0, 0.0, 0.0, 0.0) } }
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 1.0, self.rect_size.x - 1.0, self.rect_size.y - 2.0, 6.5)
                let idle = mix(#x1C1E24, #xFFFFFF, self.light)
                let hov = mix(#x242832, #xF0F5FC, self.light)
                let sel = mix(#x17314D, #xE2EFFF, self.light)
                sdf.fill_keep(mix(mix(idle, hov, self.hover), sel, self.on))
                let e0 = mix(#x292D37, #xE6E9F0, self.light)
                let e1 = mix(#x0A84FF, #x1E6DF8, self.light)
                sdf.stroke(mix(e0, e1, self.on * 0.75), 0.75)
                return sdf.result
            }
        }
    }

    let CodeBox = View {
        width: Fill height: Fill flow: Down show_bg: true
        padding: Inset{left: 10 right: 10 top: 8 bottom: 8}
        draw_bg +: {
            light: uniform(mod.widgets.ux.LIGHT)
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 5.0)
                sdf.fill_keep(mix(#x15181E, #xF8FAFC, self.light))
                sdf.stroke(mix(#x2A2F3A, #xE2E6EE, self.light), 1.0)
                return sdf.result
            }
        }
    }

    let WorkerCard = View {
        width: Fill height: 82 flow: Overlay
        slot_btn := WorkerSlotBg{}
        View {
            width: Fill height: Fill flow: Down padding: Inset{left: 9 right: 8 top: 6 bottom: 6} spacing: 3
            Bar { spacing: 4
                slot_port := ToneLabel{width: Fit text: "● W1 :8766"}
                View{width: Fill height: 1}
                slot_phase := ToneLabel{width: Fit text: "Idle"}
                slot_stop := mod.widgets.ux.ToolButton{visible: false width: 22 height: 20 min_height: 20 padding: 0 text: "■"}
            }
            slot_title := Label{
                width: Fill height: Fit max_lines: 1 text_overflow: Ellipsis
                draw_text +: {
                    light: mod.widgets.ux.LIGHT
                    text_style: mod.widgets.ux.FONT_BOLD{font_size: 11.1}
                    get_color: fn() { return mix(#xF3F4F6, #x111827, self.light) }
                }
                text: ""
            }
            slot_prog := ProgressBar{height: 5}
            slot_meta := Section{width: Fill max_lines: 1 text_overflow: Ellipsis text: ""}
        }
    }

    let FailParetoRow = View {
        width: Fill height: Fit flow: Down spacing: 3
        Bar { spacing: 6
            f_name := Section{width: Fill max_lines: 1 text_overflow: Ellipsis text: ""}
            f_val := ToneLabel{width: Fit text: "0%"}
        }
        f_bar := ProgressBar{height: 7}
    }

    mod.widgets.DoraFactoryPane = set_type_default() do mod.widgets.DoraFactoryPaneBase {
        width: Fill height: Fill flow: Down spacing: 8

        // =====================================================================
        // Top 3-View Sub-Navigation & Global Actions Bar
        // =====================================================================
        rsi_top_bar := Card {
            width: Fill height: Fit flow: Right spacing: 6 align: Align{y: 0.5}
            padding: Inset{left: 10 right: 10 top: 6 bottom: 6}

            nav_overview := SegBtn{text: "总览看板"}
            nav_builder := SegBtn{text: "实验定义"}
            nav_detail := SegBtn{text: "实验深潜"}
            View{width: Fill height: 1}
            rsi_queue_lbl := Section{visible: false width: Fit text: ""}
            rsi_refresh_btn := Tool{width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "↻ 刷新"}
            rsi_stop_all_btn := StopBtn{visible: false width: Fit padding: Inset{left: 9 right: 9 top: 0 bottom: 0} text: "■ 停止全部"}
            rsi_new_btn := Primary{width: Fit padding: Inset{left: 11 right: 11 top: 0 bottom: 0} text: "+ 新建 RSI 实验"}
        }

        // =====================================================================
        // VIEW 1: OVERVIEW DASHBOARD (Workers + KPIs + Fleet Table + Analytics)
        // =====================================================================
        view_overview := View {
            width: Fill height: Fill flow: Down spacing: 8

            // 1. Live 4-Slot Concurrent RSI Workers Strip
            workers_card := Card {
                width: Fill height: Fit padding: Inset{left: 10 right: 10 top: 8 bottom: 8} spacing: 6
                Bar {
                    workers_heading := SubTitle{text: "并发 RSI 运行槽 (4 Worker 池)"}
                    View{width: Fill height: 1}
                    workers_sub := Section{text: ""}
                }
                Bar { spacing: 8
                    w_slot_0 := WorkerCard{}
                    w_slot_1 := WorkerCard{}
                    w_slot_2 := WorkerCard{}
                    w_slot_3 := WorkerCard{}
                }
            }

            // 2. Compact 4-Card KPI Summary Strip
            Bar { spacing: 8
                kpi_card_0 := Card{width: Fill height: Fit padding: Inset{left: 11 right: 10 top: 7 bottom: 7} spacing: 2
                    kpi_lbl_0 := Section{text: "并发进程"}
                    kpi_val_0 := KpiNum{text: "0 / 4"}
                    kpi_sub_0 := Section{width: Fill text_overflow: Ellipsis text: ""}
                }
                kpi_card_1 := Card{width: Fill height: Fit padding: Inset{left: 11 right: 10 top: 7 bottom: 7} spacing: 2
                    kpi_lbl_1 := Section{text: "已冻结技能"}
                    kpi_val_1 := KpiNum{text: "0 / 0"}
                    kpi_sub_1 := Section{width: Fill text_overflow: Ellipsis text: ""}
                }
                kpi_card_2 := Card{width: Fill height: Fit padding: Inset{left: 11 right: 10 top: 7 bottom: 7} spacing: 2
                    kpi_lbl_2 := Section{text: "门禁综合通过率"}
                    kpi_val_2 := KpiNum{text: "--%"}
                    kpi_sub_2 := Section{width: Fill text_overflow: Ellipsis text: ""}
                }
                kpi_card_3 := Card{width: Fill height: Fit padding: Inset{left: 11 right: 10 top: 7 bottom: 7} spacing: 2
                    kpi_lbl_3 := Section{text: "首要失败瓶颈"}
                    kpi_val_3 := KpiNum{text: "—"}
                    kpi_sub_3 := Section{width: Fill text_overflow: Ellipsis text: ""}
                }
            }

            // 3. Main Data Split: Experiment Fleet Table | Convergence & Failure Analytics
            View { width: Fill height: Fill flow: Right spacing: 8
                fleet_table_card := Card {
                    width: Fill height: Fill spacing: 5 padding: 10
                    Bar { spacing: 6
                        fleet_title := SubTitle{text: "RSI 实验队列与历史记录"}
                        View{width: Fill height: 1}
                    }
                    Bar { spacing: 4
                        flt_all := Pill{text: "全部"}
                        flt_run := Pill{text: "进行中"}
                        flt_frozen := Pill{text: "已冻结"}
                        flt_fail := Pill{text: "失败待调"}
                        flt_draft := Pill{text: "草稿"}
                        View{width: Fill height: 1}
                    }
                    // Table column header
                    Bar { padding: Inset{left: 8 right: 8 top: 0 bottom: 2} spacing: 6
                        hdr_name := Section{width: Fill text: "实验 / 策略 / 轮次"}
                        hdr_rate := Section{width: 62 text: "通过率"}
                        hdr_status := Section{width: 62 text: "状态"}
                        hdr_act := Section{width: 80 text: "操作"}
                    }
                    View { width: Fill height: Fill flow: Overlay
                        exp_table_empty := Body{visible: false margin: Inset{top: 24 left: 8 right: 8} text: ""}
                        exp_table_list := PortalList {
                            width: Fill height: Fill
                            ExpRow := View {
                                width: Fill height: 48 flow: Overlay
                                row_bg := TableRowBg{}
                                Bar { width: Fill height: Fill padding: Inset{left: 9 right: 9 top: 2 bottom: 2} spacing: 6 align: Align{y: 0.5}
                                    View { width: Fill height: Fit flow: Down spacing: 2
                                        e_name := Label{
                                            width: Fill height: Fit padding: 0 max_lines: 1 text_overflow: Ellipsis
                                            draw_text +: { light: mod.widgets.ux.LIGHT text_style: mod.widgets.ux.FONT_MEDIUM{font_size: 11.3} get_color: fn(){ return mix(#xF3F4F6, #x111827, self.light) } }
                                            text: ""
                                        }
                                        e_sub := Section{width: Fill height: Fit padding: 0 max_lines: 1 text_overflow: Ellipsis text: ""}
                                    }
                                    View { width: 62 height: Fit flow: Down spacing: 2
                                        e_rate_lbl := ToneLabel{width: Fill text: "0%"}
                                        e_rate_bar := ProgressBar{height: 5}
                                    }
                                    e_status := ToneLabel{width: 62 text: ""}
                                    Bar { width: 80 spacing: 4
                                        e_inspect := Tool{width: 38 height: 24 min_height: 24 padding: 0 text: "深潜"}
                                        e_clone := Tool{width: 38 height: 24 min_height: 24 padding: 0 text: "克隆"}
                                    }
                                }
                            }
                        }
                    }
                }

                View { width: 310 height: Fill flow: Down spacing: 8
                    // Convergence curve card
                    conv_card := Card {
                        width: Fill height: Fill spacing: 5 padding: 10
                        Bar {
                            conv_title := SubTitle{width: Fill text_overflow: Ellipsis text: "选中实验收敛走势"}
                            conv_badge := ToneLabel{width: Fit text: ""}
                        }
                        ov_spark := Spark{width: Fill height: Fill}
                        conv_foot := Section{width: Fill max_lines: 2 text: ""}
                    }
                    // Global failure Pareto card
                    fail_card := Card {
                        width: Fill height: Fit spacing: 6 padding: 10
                        Bar {
                            fail_title := SubTitle{text: "全局失败根因分布"}
                            View{width: Fill height: 1}
                            fail_total := Section{text: ""}
                        }
                        fail_empty := Section{visible: false width: Fill text: ""}
                        fail_row_0 := FailParetoRow{}
                        fail_row_1 := FailParetoRow{}
                        fail_row_2 := FailParetoRow{}
                        fail_row_3 := FailParetoRow{}
                    }
                }
            }
        }

        // =====================================================================
        // VIEW 2: EXPERIMENT DEFINITION BUILDER (`experiment_spec.json`)
        // =====================================================================
        view_builder := View {
            visible: false width: Fill height: Fill flow: Down spacing: 8

            // Templates, Clone & Save/Launch Strip (2 clean rows so actions never clip!)
            bld_tpl_bar := Card {
                width: Fill height: Fit flow: Down spacing: 6
                padding: Inset{left: 10 right: 10 top: 7 bottom: 7}
                Bar { spacing: 5
                    bld_tpl_lbl := Section{text: "模板:"}
                    bld_tpl_0 := Pill{text: "标准稳健 ±2cm"}
                    bld_tpl_1 := Pill{text: "强泛化课程 ±4cm"}
                    bld_tpl_2 := Pill{text: "深度推理 xhigh"}
                    View{width: Fill height: 1}
                    bld_clone_choice := Choice{width: 170 labels: ["克隆历史实验…"]}
                }
                Bar { spacing: 6
                    bld_feedback_lbl := ToneLabel{width: Fill text: ""}
                    bld_save_draft := Tool{width: Fit padding: Inset{left: 9 right: 9 top: 0 bottom: 0} text: "保存草稿"}
                    bld_save_tpl := Tool{width: Fit padding: Inset{left: 9 right: 9 top: 0 bottom: 0} text: "存为模板"}
                    bld_launch_btn := Primary{width: Fit padding: Inset{left: 12 right: 12 top: 0 bottom: 0} text: "✦ 启动 RSI 实验"}
                }
            }

            View { width: Fill height: Fill flow: Right spacing: 8
                // Left: 4 Structured Spec Form Cards (clean 2-col rows so nothing clips even at narrow widths)
                bld_form_scroll := ScrollYView {
                    width: Fill height: Fill flow: Down spacing: 8
                    scroll_bars +: { scroll_bar_y +: { bar_size: 7.0 bar_side_margin: 2.0 } }

                    // Card 1: Scope & Scenarios
                    bld_c1 := Card { width: Fill height: Fit spacing: 7 padding: 10
                        bld_c1_title := SubTitle{text: "① 基本信息与任务范围 (Scope)"}
                        Bar { spacing: 6
                            bld_name_lbl := Section{width: Fit text: "实验名称"}
                            bld_name := Field{width: Fill text: "" empty_text: "EXP-01 TidyBot L2 泛化进化"}
                        }
                        Bar { spacing: 6
                            bld_sc_lbl := Section{width: Fit text: "添加场景"}
                            bld_add_sc_choice := Choice{width: Fill labels: ["选择场景…"]}
                        }
                        Bar { spacing: 6
                            bld_add_sc_btn := Tool{width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "+ 加入所选场景"}
                            bld_clear_sc_btn := Tool{width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "清空"}
                            View{width: Fill height: 1}
                        }
                        bld_selected_scs := Body{max_lines: 3 text: ""}
                        Bar { spacing: 6
                            bld_origin_lbl := Section{width: Fit text: "进化起点"}
                            bld_warm_btn := Pill{text: "✓ 冻结技能增量"}
                            bld_scratch_btn := Pill{text: "从零探索"}
                            View{width: Fill height: 1}
                        }
                    }

                    // Card 2: Outer-Loop Evolution Engine
                    bld_c2 := Card { width: Fill height: Fit spacing: 7 padding: 10
                        bld_c2_title := SubTitle{text: "② 外环进化引擎 (Evolution Strategy)"}
                        Bar { spacing: 6
                            bld_arch_lbl := Section{width: Fit text: "架构"}
                            bld_arch := Choice{width: Fill labels: ["L2 零编译组合 (DAG)" "L1 源码编译 (Rust)"]}
                            bld_agent_lbl := Section{width: Fit text: "代理"}
                            bld_agent := Choice{width: 106 labels: ["Codex" "Antigravity" "Claude" "Octos"]}
                        }
                        Bar { spacing: 6
                            bld_effort_lbl := Section{width: Fit text: "推理"}
                            bld_effort := Choice{width: Fill labels: ["Auto" "Low" "Medium" "High" "XHigh"]}
                            bld_perc_lbl := Section{width: Fit text: "视觉"}
                            bld_perc := Choice{width: 106 labels: ["Rust 视觉" "VLM 干跑" "VLM 实时"]}
                        }
                        Bar { spacing: 6
                            bld_target_lbl := Section{width: Fit text: "载体"}
                            bld_target := Choice{width: Fill labels: ["Nexus 仿真" "实机 Mock" "真机"]}
                            bld_distill_lbl := Section{width: Fit text: "蒸馏"}
                            bld_distill := Choice{width: 106 labels: ["Auto" "Agent" "Deterministic"]}
                        }
                        Bar { spacing: 6
                            bld_rounds_lbl := Section{width: Fit text: "轮次"}
                            bld_max_rounds := Field{width: 48 text: "4"}
                            bld_exp_r_lbl := Section{width: Fit text: "探索"}
                            bld_explore_rounds := Field{width: 48 text: "2"}
                            bld_curriculum_btn := Pill{text: "○ 课程渐进"}
                            View{width: Fill height: 1}
                        }
                    }

                    // Card 3: Verification Gate & Perturbation
                    bld_c3 := Card { width: Fill height: Fit spacing: 7 padding: 10
                        bld_c3_title := SubTitle{text: "③ 验收门禁与扰动标准 (Verification Gate)"}
                        Bar { spacing: 6
                            bld_trials_lbl := Section{width: Fit text: "局数"}
                            bld_gate_trials := Field{width: 50 text: "5"}
                            bld_ratio_lbl := Section{width: Fit text: "阈值%"}
                            bld_gate_ratio := Field{width: 50 text: "80"}
                            bld_xy_lbl := Section{width: Fit text: "±cm"}
                            bld_perturb_xy := Field{width: 48 text: "2.0"}
                            bld_yaw_lbl := Section{width: Fit text: "±°"}
                            bld_perturb_yaw := Field{width: 48 text: "3.0"}
                            View{width: Fill height: 1}
                        }
                        Bar { spacing: 6
                            bld_eval_lbl := Section{width: Fit text: "独立验收官"}
                            bld_evaluator := Choice{width: 146 labels: ["Octos 只读验收" "Codex 只读验收" "关闭验收官"]}
                            bld_arp_probe_btn := Pill{text: "✓ ARP 探针"}
                            bld_substep_btn := Pill{text: "✓ 子步快验"}
                            View{width: Fill height: 1}
                        }
                        Bar { spacing: 6
                            bld_early_stop_btn := Pill{text: "✓ 早停：开"}
                            bld_student_gen_btn := Pill{text: "○ Student 泛化"}
                            bld_hard_const := Section{width: Fill text: "硬约束: 碰撞 = 0 · 倾角 < 5°"}
                        }
                    }

                    // Card 4: Execution & Freeze Policy
                    bld_c4 := Card { width: Fill height: Fit spacing: 7 padding: 10
                        bld_c4_title := SubTitle{text: "④ 并发算力与入库策略 (Execution)"}
                        Bar { spacing: 6
                            bld_workers_lbl := Section{width: Fit text: "并发"}
                            bld_max_workers := Choice{width: 106 labels: ["1 Worker" "2 Workers" "3 Workers" "4 Workers"]}
                            bld_record_btn := Pill{text: "仅 GPU 轨迹"}
                            bld_freeze_btn := Pill{text: "✓ 自动冻结"}
                            View{width: Fill height: 1}
                        }
                    }
                }

                // Right: Live Preflight, Curriculum Schedule & `experiment_spec.json` Preview
                bld_preview_card := Card {
                    width: 315 height: Fill spacing: 7 padding: 10
                    Bar {
                        bld_prev_title := SubTitle{width: Fill text_overflow: Ellipsis text: "实验规格预览"}
                        bld_valid_badge := ToneLabel{width: Fit text: "✓ 校验通过"}
                    }
                    bld_preflight_body := Body{max_lines: 7 text: ""}
                    Bar { spacing: 5
                        bld_prev_json_btn := Pill{text: "Spec JSON"}
                        bld_prev_cli_btn := Pill{text: "CLI 命令"}
                        View{width: Fill height: 1}
                        bld_copy_cli_btn := Tool{height: 24 min_height: 24 padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "复制"}
                    }
                    CodeBox { width: Fill height: Fill
                        bld_code_scroll := ScrollYView {
                            width: Fill height: Fill flow: Down
                            scroll_bars +: { scroll_bar_y +: { bar_size: 7.0 bar_side_margin: 2.0 } }
                            bld_code_text := Label {
                                width: Fill max_lines: 0
                                draw_text +: {
                                    light: mod.widgets.ux.LIGHT
                                    text_style: mod.widgets.nx.FONT_MONO{font_size: 10.0}
                                    get_color: fn() { return mix(#xD1D5DB, #x1F2937, self.light) }
                                }
                                text: ""
                            }
                        }
                    }
                }
            }
        }

        // =====================================================================
        // VIEW 3: EXPERIMENT DEEP-DIVE (Pipeline + Round×Trial Matrix + Diff + Mini 3D)
        // =====================================================================
        view_detail := View {
            visible: false width: Fill height: Fill flow: Down spacing: 8

            // Detail Context Header (2 crisp rows so title & actions never collide)
            det_header := Card {
                width: Fill height: Fit flow: Down spacing: 5
                padding: Inset{left: 11 right: 10 top: 8 bottom: 8}
                Bar { spacing: 8
                    det_title := Title{width: Fill text: "未选中实验"}
                    det_status := ToneLabel{width: Fit text: ""}
                }
                Bar { spacing: 6
                    det_meta := Section{width: Fill max_lines: 1 text_overflow: Ellipsis text: ""}
                    det_clone_btn := Tool{width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "✎ 克隆修改"}
                    det_open_sim_btn := Tool{width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "仿真管理 ↗"}
                    det_run_btn := Primary{width: Fit padding: Inset{left: 10 right: 10 top: 0 bottom: 0} text: "▶ 启动进化"}
                    det_stop_btn := StopBtn{visible: false width: Fit padding: Inset{left: 8 right: 8 top: 0 bottom: 0} text: "■ 停止"}
                }
            }

            View { width: Fill height: Fill flow: Right spacing: 8
                // Left: Pipeline + Round×Trial Matrix + Diff/Artifact/Log
                View { width: Fill height: Fill flow: Down spacing: 8
                    det_matrix_card := Card {
                        width: Fill height: Fit spacing: 6 padding: 10
                        Bar {
                            det_pipe_title := SubTitle{width: Fill text_overflow: Ellipsis text: "进化流水线 & 轮次×扰动矩阵"}
                            det_matrix_hint := Section{width: Fit text: "点击试验格看详情"}
                        }
                        // 5-Stage RSI Pipeline Bar
                        Bar { spacing: 4
                            pipe_0 := PipeStage{st_lbl +: {text: "① 探索"}}
                            pipe_1 := PipeStage{st_lbl +: {text: "② 编排"}}
                            pipe_2 := PipeStage{st_lbl +: {text: "③ 门禁"}}
                            pipe_3 := PipeStage{st_lbl +: {text: "④ 修复"}}
                            pipe_4 := PipeStage{st_lbl +: {text: "⑤ 冻结"}}
                        }
                        // Matrix Header
                        Bar { spacing: 4 padding: Inset{left: 2 right: 2 top: 2 bottom: 0}
                            mh_r := Section{width: 48 text: "轮次"}
                            mh_t1 := Section{width: Fill text: "T1 标称"}
                            mh_t2 := Section{width: Fill text: "T2 扰动"}
                            mh_t3 := Section{width: Fill text: "T3 扰动"}
                            mh_t4 := Section{width: Fill text: "T4 扰动"}
                            mh_t5 := Section{width: Fill text: "T5 扰动"}
                            mh_pr := Section{width: 58 text: "通过率"}
                        }
                        View { width: Fill height: 146 flow: Overlay
                            det_matrix_empty := Body{visible: false margin: Inset{top: 24 left: 6 right: 6} text: ""}
                            det_matrix_list := PortalList {
                                width: Fill height: Fill
                                MatrixRow := View {
                                    width: Fill height: 34 flow: Right spacing: 4 align: Align{y: 0.5}
                                    padding: Inset{left: 2 right: 2 top: 2 bottom: 2}
                                    m_round := Section{width: 48 text: "R1"}
                                    m_t1 := MatrixCellBtn{text: "—"}
                                    m_t2 := MatrixCellBtn{text: "—"}
                                    m_t3 := MatrixCellBtn{text: "—"}
                                    m_t4 := MatrixCellBtn{text: "—"}
                                    m_t5 := MatrixCellBtn{text: "—"}
                                    m_pr := ToneLabel{width: 58 text: "0/0"}
                                }
                            }
                        }
                    }

                    // Bottom-Left: Plan Diff / Artifacts / Live & Trial Logs
                    det_code_card := Card {
                        width: Fill height: Fill spacing: 6 padding: 10
                        Bar { spacing: 5
                            det_tab_diff := Pill{text: "L2 编排 Diff"}
                            det_tab_art := Pill{text: "技能产物"}
                            det_tab_log := Pill{text: "运行日志"}
                            View{width: Fill height: 1}
                            det_code_meta := Section{text: ""}
                        }
                        CodeBox { width: Fill height: Fill
                            det_code_scroll := ScrollYView {
                                width: Fill height: Fill flow: Down
                                scroll_bars +: { scroll_bar_y +: { bar_size: 7.0 bar_side_margin: 2.0 } }
                                det_code_text := Label {
                                    width: Fill max_lines: 0
                                    draw_text +: {
                                        light: mod.widgets.ux.LIGHT
                                        text_style: mod.widgets.nx.FONT_MONO{font_size: 10.2}
                                        get_color: fn() { return mix(#xD1D5DB, #x1F2937, self.light) }
                                    }
                                    text: ""
                                }
                            }
                        }
                    }
                }

                // Right: Failure Diagnosis + Quick Actions + Collapsible Mini 3D Spot-Check
                View { width: 295 height: Fill flow: Down spacing: 8
                    det_diag_card := Card {
                        width: Fill height: Fill spacing: 6 padding: 10
                        Bar {
                            det_diag_title := SubTitle{text: "失败归因与单局诊断"}
                            View{width: Fill height: 1}
                            det_diag_badge := ToneLabel{text: ""}
                        }
                        det_diag_scroll := ScrollYView {
                            width: Fill height: Fill flow: Down
                            scroll_bars +: { scroll_bar_y +: { bar_size: 7.0 bar_side_margin: 2.0 } }
                            det_diag_body := Body{max_lines: 0 text: ""}
                        }
                        Bar { spacing: 5
                            det_tune_clone := Tool{width: Fill text: "✎ 调参克隆"}
                            det_retest_btn := Tool{width: Fill text: "▶ 复测技能"}
                        }
                    }

                    // Compact Collapsible 3D Spot-Check (secondary, NEVER 70% of screen!)
                    det_pip_card := Card {
                        width: Fill height: Fit spacing: 6 padding: 10
                        Bar { spacing: 5
                            det_pip_title := SubTitle{text: "3D 抽检小窗"}
                            View{width: Fill height: 1}
                            det_pip_toggle := Pill{text: "展开 ▾"}
                            det_pip_open_sim := Pill{text: "仿真管理 ↗"}
                        }
                        det_pip_body := View {
                            visible: false width: Fill height: 210 flow: Down spacing: 4
                            det_replay_view := MetalReplayView{width: Fill height: Fill show_scrubber: true compact_cam_labels: true}
                        }
                    }
                }
            }
        }
    }
}

#[derive(Script, ScriptHook, Widget)]
pub struct DoraFactoryPane {
    #[deref]
    view: View,
    #[rust]
    theme_rev: u64,
    #[rust]
    lang_rev: u64,
    #[rust]
    view_mode: RsiViewMode,
    #[rust]
    table_filter: ExpTableFilter,
    #[rust]
    detail_tab: DetailSubTab,
    #[rust]
    spec_preview_mode: SpecPreviewMode,
    #[rust]
    pip_open: bool,

    // Context from unified left browser
    #[rust]
    catalog: Vec<DoraScenarioSummary>,
    #[rust]
    selected_browser_scenario: Option<DoraScenarioSummary>,
    #[rust]
    primary_arena_url: String,

    // Real disk snapshot & worker pool
    #[rust]
    snapshot: RsiDashboardSnapshot,
    #[rust]
    filtered_exp_indices: Vec<usize>,
    #[rust]
    selected_exp_id: Option<String>,
    #[rust]
    selected_matrix_cell: Option<(usize, usize)>,
    #[rust]
    last_snapshot_refresh: Option<Instant>,
    #[rust]
    worker_pool: RsiWorkerPool,

    // Builder draft state
    #[rust]
    draft_spec: Option<RsiExperimentSpec>,
    #[rust]
    builder_feedback: String,
    #[rust]
    builder_dropdowns_key: (usize, u64),
    #[rust]
    builder_form_synced_id: Option<String>,

    // Optional collapsible 3D spot-check replay & live arena frame pump
    #[rust]
    replay_cursor: ReplayCursor,
    #[rust]
    loaded_gpu_path: Option<PathBuf>,
    #[rust]
    live_frame_latest: Arc<Mutex<Option<Arc<LiveSceneFrame>>>>,
    #[rust]
    live_pump_stop: Option<Arc<AtomicBool>>,
    #[rust]
    live_pump_url: Option<String>,

    #[rust]
    pending_action: Option<DoraFactoryAction>,
}

impl Drop for DoraFactoryPane {
    fn drop(&mut self) {
        self.stop_live_pump();
        self.worker_pool.stop_all();
    }
}

impl DoraFactoryPane {
    fn studio_root(&self) -> PathBuf {
        runtime::root()
    }

    fn aisle_root(&self) -> PathBuf {
        runtime::user_data().join("aisle")
    }

    fn stop_live_pump(&mut self) {
        if let Some(stop) = self.live_pump_stop.take() {
            stop.store(true, Ordering::Release);
        }
        self.live_pump_url = None;
    }

    fn ensure_live_pump(&mut self, arena_url: &str) {
        if self.live_pump_url.as_deref() == Some(arena_url) && self.live_pump_stop.is_some() {
            return;
        }
        self.stop_live_pump();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let latest = Arc::clone(&self.live_frame_latest);
        let url = arena_url.to_owned();
        self.live_pump_stop = Some(stop);
        self.live_pump_url = Some(url.clone());
        std::thread::spawn(move || {
            let mut cached_env = None;
            while !stop_bg.load(Ordering::Acquire) {
                if let Some(frame) = run_gpu::fetch_scene_frame_http(&url, &mut cached_env) {
                    if let Ok(mut g) = latest.lock() {
                        *g = Some(Arc::new(frame));
                    }
                    SignalToUI::set_ui_signal();
                }
                std::thread::sleep(Duration::from_millis(120));
            }
        });
    }

    fn reload_snapshot(&mut self) {
        let zh = i18n::language() == i18n::Language::Chinese;
        let running_phases = self.worker_pool.running_experiment_phases();
        self.snapshot = rsi_experiments::load_dashboard_snapshot(
            &self.studio_root(),
            &self.aisle_root(),
            &self.catalog,
            &running_phases,
            zh,
        );
        self.last_snapshot_refresh = Some(Instant::now());
        self.rebuild_filtered_experiments();
        if self.selected_exp_id.is_none()
            || !self
                .snapshot
                .experiments
                .iter()
                .any(|e| Some(&e.id) == self.selected_exp_id.as_ref())
        {
            self.selected_exp_id = self.snapshot.experiments.first().map(|e| e.id.clone());
            self.selected_matrix_cell = None;
        }
    }

    fn rebuild_filtered_experiments(&mut self) {
        self.filtered_exp_indices.clear();
        for (i, e) in self.snapshot.experiments.iter().enumerate() {
            let keep = match self.table_filter {
                ExpTableFilter::All => true,
                ExpTableFilter::Running => e.status == RsiExperimentStatus::Running,
                ExpTableFilter::Frozen => {
                    matches!(e.status, RsiExperimentStatus::Frozen | RsiExperimentStatus::Passed)
                }
                ExpTableFilter::Failed => e.status == RsiExperimentStatus::Failed,
                ExpTableFilter::Draft => e.status == RsiExperimentStatus::Draft,
            };
            if keep {
                self.filtered_exp_indices.push(i);
            }
        }
    }

    fn selected_experiment(&self) -> Option<&RsiExperimentRecord> {
        let id = self.selected_exp_id.as_deref()?;
        self.snapshot.experiments.iter().find(|e| e.id == id)
    }

    fn ensure_draft_spec(&mut self, zh: bool) -> &mut RsiExperimentSpec {
        if self.draft_spec.is_none() {
            let default_sc = self
                .selected_browser_scenario
                .as_ref()
                .map(|s| vec![s.id.clone()])
                .or_else(|| self.catalog.first().map(|s| vec![s.id.clone()]))
                .unwrap_or_default();
            self.draft_spec = Some(RsiExperimentSpec::new_draft(default_sc, zh));
            self.builder_form_synced_id = None;
        }
        self.draft_spec.as_mut().unwrap()
    }

    fn load_spec_into_builder(&mut self, cx: &mut Cx, spec: RsiExperimentSpec) {
        self.draft_spec = Some(spec.normalized());
        self.builder_form_synced_id = None;
        self.builder_feedback.clear();
        self.view_mode = RsiViewMode::Builder;
        self.sync_builder_inputs_from_spec(cx);
        self.view.redraw(cx);
    }

    fn localize_controls(&self, cx: &mut Cx, zh: bool) {
        for (id, cn, en) in [
            (
                ids!(fleet_title) as &[LiveId],
                "RSI 实验队列与历史记录",
                "RSI queue and history",
            ),
            (
                ids!(hdr_name),
                "实验 / 策略 / 轮次",
                "Experiment / strategy / round",
            ),
            (ids!(hdr_rate), "通过率", "Pass rate"),
            (ids!(hdr_status), "状态", "Status"),
            (ids!(hdr_act), "操作", "Actions"),
            (ids!(bld_tpl_lbl), "模板", "Templates"),
            (ids!(bld_tpl_0), "标准稳健 ±2cm", "Standard ±2 cm"),
            (ids!(bld_tpl_1), "强泛化课程 ±4cm", "Curriculum ±4 cm"),
            (ids!(bld_tpl_2), "深度推理 xhigh", "Reasoning · xhigh"),
            (ids!(bld_save_draft), "保存草稿", "Save draft"),
            (ids!(bld_save_tpl), "存为模板", "Save template"),
            (ids!(bld_launch_btn), "✦ 启动 RSI 实验", "✦ Launch RSI"),
            (
                ids!(bld_c1_title),
                "① 基本信息与任务范围",
                "① Experiment and scope",
            ),
            (ids!(bld_name_lbl), "实验名称", "Name"),
            (ids!(bld_sc_lbl), "添加场景", "Scenario"),
            (ids!(bld_add_sc_btn), "+ 加入所选场景", "+ Add scenario"),
            (ids!(bld_clear_sc_btn), "清空", "Clear"),
            (ids!(bld_origin_lbl), "进化起点", "Start from"),
            (ids!(bld_c2_title), "② 外环进化引擎", "② Evolution strategy"),
            (ids!(bld_arch_lbl), "架构", "Architecture"),
            (ids!(bld_agent_lbl), "代理", "Agent"),
            (ids!(bld_effort_lbl), "推理", "Reasoning"),
            (ids!(bld_perc_lbl), "视觉", "Vision"),
            (ids!(bld_target_lbl), "载体", "Target"),
            (ids!(bld_distill_lbl), "蒸馏", "Distill"),
            (ids!(bld_rounds_lbl), "轮次", "Rounds"),
            (ids!(bld_exp_r_lbl), "探索", "Explore"),
            (
                ids!(bld_c3_title),
                "③ 验收门禁与扰动标准",
                "③ Verification gate",
            ),
            (ids!(bld_trials_lbl), "局数", "Trials"),
            (ids!(bld_ratio_lbl), "阈值%", "Pass %"),
            (ids!(bld_eval_lbl), "独立验收官", "Evaluator"),
            (
                ids!(bld_hard_const),
                "硬约束: 碰撞 = 0 · 倾角 < 5°",
                "0 collisions · tilt < 5°",
            ),
            (
                ids!(bld_c4_title),
                "④ 并发算力与入库策略",
                "④ Execution and storage",
            ),
            (ids!(bld_workers_lbl), "并发", "Workers"),
            (ids!(bld_copy_cli_btn), "复制", "Copy"),
            (ids!(det_clone_btn), "✎ 克隆修改", "✎ Clone"),
            (ids!(det_open_sim_btn), "仿真管理 ↗", "Sim Manager ↗"),
            (ids!(det_run_btn), "▶ 启动进化", "▶ Launch evolution"),
            (ids!(det_stop_btn), "■ 停止", "■ Stop"),
            (
                ids!(det_pipe_title),
                "进化流水线 & 轮次×扰动矩阵",
                "Rounds and perturbations",
            ),
            (
                ids!(det_matrix_hint),
                "点击试验格看详情",
                "Select a trial to inspect",
            ),
            (ids!(mh_r), "轮次", "Round"),
            (ids!(mh_t1), "T1 标称", "T1 Base"),
            (ids!(mh_t2), "T2 扰动", "T2 Test"),
            (ids!(mh_t3), "T3 扰动", "T3 Test"),
            (ids!(mh_t4), "T4 扰动", "T4 Test"),
            (ids!(mh_t5), "T5 扰动", "T5 Test"),
            (ids!(mh_pr), "通过率", "Pass %"),
            (
                ids!(det_diag_title),
                "失败归因与单局诊断",
                "Trial diagnosis",
            ),
            (ids!(det_tune_clone), "✎ 调参克隆", "✎ Clone and edit"),
            (ids!(det_retest_btn), "▶ 复测技能", "▶ Retest skill"),
            (ids!(det_pip_title), "3D 抽检小窗", "3D preview"),
            (ids!(det_pip_open_sim), "仿真管理 ↗", "Sim Manager ↗"),
        ] {
            self.view
                .widget(cx, id)
                .set_text(cx, if zh { cn } else { en });
        }
        for (id, cn, en) in [
            (
                ids!(bld_arch) as &[LiveId],
                &["L2 零编译组合 (DAG)", "L1 源码编译 (Rust)"][..],
                &["L2 graph (DAG)", "L1 source (Rust)"][..],
            ),
            (
                ids!(bld_perc),
                &["Rust 视觉", "VLM 干跑", "VLM 实时"],
                &["Rust vision", "VLM dry run", "VLM live"],
            ),
            (
                ids!(bld_target),
                &["Nexus 仿真", "实机 Mock", "真机"],
                &["Nexus simulation", "Mock hardware", "Hardware"],
            ),
            (
                ids!(bld_evaluator),
                &["Octos 只读验收", "Codex 只读验收", "关闭验收官"],
                &["Octos read-only", "Codex read-only", "Disabled"],
            ),
        ] {
            let labels = if zh { cn } else { en };
            self.view
                .drop_down(cx, id)
                .set_labels(cx, labels.iter().map(|s| s.to_string()).collect());
        }
    }

    fn sync_builder_inputs_from_spec(&mut self, cx: &mut Cx) {
        let Some(spec) = self.draft_spec.as_ref() else {
            return;
        };
        self.view
            .text_input(cx, ids!(bld_name))
            .set_text(cx, &spec.name);
        self.view
            .text_input(cx, ids!(bld_max_rounds))
            .set_text(cx, &spec.max_rounds.to_string());
        self.view
            .text_input(cx, ids!(bld_explore_rounds))
            .set_text(cx, &spec.explore_rounds.to_string());
        self.view
            .text_input(cx, ids!(bld_gate_trials))
            .set_text(cx, &spec.gate_trials.to_string());
        self.view
            .text_input(cx, ids!(bld_gate_ratio))
            .set_text(cx, &format!("{:.0}", spec.gate_ratio * 100.0));
        self.view
            .text_input(cx, ids!(bld_perturb_xy))
            .set_text(cx, &format!("{:.1}", spec.perturb_xy_m * 100.0));
        self.view
            .text_input(cx, ids!(bld_perturb_yaw))
            .set_text(cx, &format!("{:.1}", spec.perturb_yaw_deg));

        let set_dd = |cx: &mut Cx, id: &[LiveId], idx: usize| {
            self.view.drop_down(cx, id).set_selected_item(cx, idx);
        };
        set_dd(
            cx,
            ids!(bld_arch),
            ARCH_CHOICES
                .iter()
                .position(|a| *a == spec.architecture)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_agent),
            AGENT_CHOICES
                .iter()
                .position(|a| *a == spec.outer_agent)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_effort),
            EFFORT_CHOICES
                .iter()
                .position(|a| *a == spec.reasoning_effort)
                .unwrap_or(3),
        );
        set_dd(
            cx,
            ids!(bld_distill),
            DISTILL_CHOICES
                .iter()
                .position(|a| *a == spec.distill_mode)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_perc),
            PERC_CHOICES
                .iter()
                .position(|a| *a == spec.perception_mode)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_target),
            TARGET_CHOICES
                .iter()
                .position(|a| *a == spec.execution_target)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_evaluator),
            EVALUATOR_CHOICES
                .iter()
                .position(|a| *a == spec.gate_evaluator)
                .unwrap_or(0),
        );
        set_dd(
            cx,
            ids!(bld_max_workers),
            spec.max_workers.saturating_sub(1).min(3),
        );
        self.builder_form_synced_id = Some(spec.id.clone());
    }

    fn pull_builder_text_inputs(&mut self, cx: &Cx) {
        let Some(spec) = self.draft_spec.as_mut() else {
            return;
        };
        let name = self.view.text_input(cx, ids!(bld_name)).text();
        if !name.trim().is_empty() {
            spec.name = name;
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_max_rounds))
            .text()
            .trim()
            .parse::<usize>()
        {
            spec.max_rounds = v.clamp(1, 12);
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_explore_rounds))
            .text()
            .trim()
            .parse::<usize>()
        {
            spec.explore_rounds = v.clamp(1, 6);
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_gate_trials))
            .text()
            .trim()
            .parse::<usize>()
        {
            spec.gate_trials = v.clamp(1, 20);
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_gate_ratio))
            .text()
            .trim()
            .parse::<f64>()
        {
            let ratio = if v > 1.0 { v / 100.0 } else { v };
            spec.gate_ratio = ratio.clamp(0.50, 1.0);
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_perturb_xy))
            .text()
            .trim()
            .parse::<f64>()
        {
            spec.perturb_xy_m = (v / 100.0).clamp(0.0, 0.15);
        }
        if let Ok(v) = self
            .view
            .text_input(cx, ids!(bld_perturb_yaw))
            .text()
            .trim()
            .parse::<f64>()
        {
            spec.perturb_yaw_deg = v.clamp(0.0, 30.0);
        }
    }

    fn sync_theme(&mut self, cx: &mut Cx) {
        let light = frame::light_mode();
        let theme_rev = frame::theme_revision();
        if self.theme_rev == theme_rev {
            return;
        }
        self.theme_rev = theme_rev;
        let bg_ids: &[&[LiveId]] = &[
            ids!(rsi_top_bar),
            ids!(workers_card),
            ids!(kpi_card_0),
            ids!(kpi_card_1),
            ids!(kpi_card_2),
            ids!(kpi_card_3),
            ids!(fleet_table_card),
            ids!(conv_card),
            ids!(fail_card),
            ids!(bld_tpl_bar),
            ids!(bld_c1),
            ids!(bld_c2),
            ids!(bld_c3),
            ids!(bld_c4),
            ids!(bld_preview_card),
            ids!(det_header),
            ids!(det_matrix_card),
            ids!(det_code_card),
            ids!(det_diag_card),
            ids!(det_pip_card),
        ];
        for id in bg_ids {
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, { draw_bg +: { light: #(light) } });
        }
        let both_ids: &[&[LiveId]] = &[
            ids!(nav_overview),
            ids!(nav_builder),
            ids!(nav_detail),
            ids!(rsi_refresh_btn),
            ids!(rsi_stop_all_btn),
            ids!(rsi_new_btn),
            ids!(flt_all),
            ids!(flt_run),
            ids!(flt_frozen),
            ids!(flt_fail),
            ids!(flt_draft),
            ids!(bld_tpl_0),
            ids!(bld_tpl_1),
            ids!(bld_tpl_2),
            ids!(bld_save_draft),
            ids!(bld_save_tpl),
            ids!(bld_launch_btn),
            ids!(bld_add_sc_btn),
            ids!(bld_clear_sc_btn),
            ids!(bld_warm_btn),
            ids!(bld_scratch_btn),
            ids!(bld_curriculum_btn),
            ids!(bld_early_stop_btn),
            ids!(bld_record_btn),
            ids!(bld_freeze_btn),
            ids!(bld_prev_json_btn),
            ids!(bld_prev_cli_btn),
            ids!(bld_copy_cli_btn),
            ids!(bld_name),
            ids!(bld_max_rounds),
            ids!(bld_explore_rounds),
            ids!(bld_gate_trials),
            ids!(bld_gate_ratio),
            ids!(bld_perturb_xy),
            ids!(bld_perturb_yaw),
            ids!(det_clone_btn),
            ids!(det_open_sim_btn),
            ids!(det_run_btn),
            ids!(det_stop_btn),
            ids!(det_tab_diff),
            ids!(det_tab_art),
            ids!(det_tab_log),
            ids!(det_tune_clone),
            ids!(det_retest_btn),
            ids!(det_pip_toggle),
            ids!(det_pip_open_sim),
        ];
        for id in both_ids {
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, {
                draw_bg +: { light: #(light) }
                draw_text +: { light: #(light) }
            });
        }
        let dd_ids: &[&[LiveId]] = &[
            ids!(bld_clone_choice),
            ids!(bld_add_sc_choice),
            ids!(bld_arch),
            ids!(bld_agent),
            ids!(bld_effort),
            ids!(bld_perc),
            ids!(bld_target),
            ids!(bld_distill),
            ids!(bld_max_workers),
        ];
        for id in dd_ids {
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, { draw_bg +: { light: #(light) } });
        }
        let txt_ids: &[&[LiveId]] = &[
            ids!(workers_heading),
            ids!(workers_sub),
            ids!(kpi_lbl_0),
            ids!(kpi_val_0),
            ids!(kpi_sub_0),
            ids!(kpi_lbl_1),
            ids!(kpi_val_1),
            ids!(kpi_sub_1),
            ids!(kpi_lbl_2),
            ids!(kpi_val_2),
            ids!(kpi_sub_2),
            ids!(kpi_lbl_3),
            ids!(kpi_val_3),
            ids!(kpi_sub_3),
            ids!(fleet_title),
            ids!(hdr_name),
            ids!(hdr_rate),
            ids!(hdr_status),
            ids!(hdr_act),
            ids!(exp_table_empty),
            ids!(conv_title),
            ids!(conv_badge),
            ids!(conv_foot),
            ids!(fail_title),
            ids!(fail_total),
            ids!(fail_empty),
            ids!(bld_c1_title),
            ids!(bld_c2_title),
            ids!(bld_c3_title),
            ids!(bld_c4_title),
            ids!(bld_selected_scs),
            ids!(bld_prev_title),
            ids!(bld_preflight_body),
            ids!(bld_code_text),
            ids!(det_title),
            ids!(det_meta),
            ids!(det_pipe_title),
            ids!(det_matrix_hint),
            ids!(det_matrix_empty),
            ids!(det_code_meta),
            ids!(det_code_text),
            ids!(det_diag_title),
            ids!(det_diag_body),
            ids!(det_pip_title),
        ];
        for id in txt_ids {
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, { draw_text +: { light: #(light) } });
        }
    }

    pub fn sync_with_context_and_catalog(
        &mut self,
        cx: &mut Cx,
        selected_sc: Option<DoraScenarioSummary>,
        catalog: &[DoraScenarioSummary],
        arena_url: &str,
    ) {
        self.selected_browser_scenario = selected_sc;
        if !catalog.is_empty() {
            self.catalog = catalog.to_vec();
        } else if self.catalog.is_empty() {
            self.catalog = dora_factory::list_unified_tasks_and_demos(
                &self.studio_root(),
                &self.aisle_root(),
            )
            .unwrap_or_default();
        }
        if !arena_url.trim().is_empty() {
            self.primary_arena_url = arena_url.trim().to_owned();
        }

        let finished = self
            .worker_pool
            .poll(&self.studio_root(), &self.aisle_root());
        let any_external_running = !self.snapshot.external_active_workers.is_empty();
        if finished {
            self.pending_action = Some(DoraFactoryAction::JobFinished);
            self.reload_snapshot();
        } else if self.last_snapshot_refresh.is_none()
            || ((self.worker_pool.is_any_running() || any_external_running)
                && self
                    .last_snapshot_refresh
                    .is_some_and(|t| t.elapsed() >= Duration::from_secs(2)))
            || self
                .last_snapshot_refresh
                .is_some_and(|t| t.elapsed() >= Duration::from_secs(8))
        {
            self.reload_snapshot();
        }

        self.sync_theme(cx);
        let light = frame::light_mode();
        let zh = i18n::language() == i18n::Language::Chinese;
        let lang_rev = i18n::language_revision();
        if self.lang_rev != lang_rev {
            self.lang_rev = lang_rev;
            self.localize_controls(cx, zh);
            self.reload_snapshot();
        }

        // Top 3-View Navigation
        self.view.button(cx, ids!(nav_overview)).set_text(
            cx,
            if zh { "总览看板" } else { "Overview" },
        );
        self.view.button(cx, ids!(nav_builder)).set_text(
            cx,
            if zh { "实验定义" } else { "Define Spec" },
        );
        self.view.button(cx, ids!(nav_detail)).set_text(
            cx,
            if zh { "实验深潜" } else { "Deep Dive" },
        );
        for (id, active) in [
            (ids!(nav_overview) as &[LiveId], self.view_mode == RsiViewMode::Overview),
            (ids!(nav_builder), self.view_mode == RsiViewMode::Builder),
            (ids!(nav_detail), self.view_mode == RsiViewMode::Detail),
        ] {
            let on = if active { 1.0 } else { 0.0 };
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, {
                draw_bg +: { on: #(on) light: #(light) }
                draw_text +: { on: #(on) light: #(light) }
            });
        }
        let queued_n = self.worker_pool.queue.len();
        self.view
            .widget(cx, ids!(rsi_queue_lbl))
            .set_visible(cx, queued_n > 0);
        if queued_n > 0 {
            self.view.label(cx, ids!(rsi_queue_lbl)).set_text(
                cx,
                &if zh {
                    format!("排队中: {queued_n} 项")
                } else {
                    format!("Queued: {queued_n}")
                },
            );
        }
        let has_any_running = self.worker_pool.is_any_running()
            || !self.snapshot.external_active_workers.is_empty();
        self.view
            .widget(cx, ids!(rsi_stop_all_btn))
            .set_visible(cx, has_any_running);
        self.view.button(cx, ids!(rsi_refresh_btn)).set_text(
            cx,
            if zh { "↻ 刷新" } else { "↻ Refresh" },
        );
        self.view.button(cx, ids!(rsi_stop_all_btn)).set_text(
            cx,
            if zh { "■ 停止全部" } else { "■ Stop All" },
        );
        self.view.button(cx, ids!(rsi_new_btn)).set_text(
            cx,
            if zh { "+ 新建 RSI 实验" } else { "+ New RSI Experiment" },
        );

        self.view
            .widget(cx, ids!(view_overview))
            .set_visible(cx, self.view_mode == RsiViewMode::Overview);
        self.view
            .widget(cx, ids!(view_builder))
            .set_visible(cx, self.view_mode == RsiViewMode::Builder);
        self.view
            .widget(cx, ids!(view_detail))
            .set_visible(cx, self.view_mode == RsiViewMode::Detail);

        match self.view_mode {
            RsiViewMode::Overview => {
                self.stop_live_pump();
                self.sync_overview(cx, light, zh);
            }
            RsiViewMode::Builder => {
                self.stop_live_pump();
                self.sync_builder(cx, light, zh);
            }
            RsiViewMode::Detail => {
                self.sync_detail(cx, light, zh);
            }
        }
    }

    fn external_worker_for_idle_slot(&self, slot_idx: usize) -> Option<&rsi_experiments::ExternalActiveWorker> {
        if self.worker_pool.slots[slot_idx].is_busy() {
            return None;
        }
        // Count how many idle slots precede `slot_idx` and map unmatched external workers in order.
        let idle_rank = (0..slot_idx)
            .filter(|&k| !self.worker_pool.slots[k].is_busy())
            .count();
        self.snapshot
            .external_active_workers
            .iter()
            .filter(|ext| {
                !self.worker_pool.slots.iter().any(|s| {
                    s.active.as_ref().is_some_and(|j| {
                        j.experiment_id == ext.experiment_id && j.scenario_id == ext.scenario_id
                    })
                })
            })
            .nth(idle_rank)
    }

    fn sync_overview(&mut self, cx: &mut Cx, light: f64, zh: bool) {
        let ext_unmatched = (0..4)
            .filter(|&i| self.external_worker_for_idle_slot(i).is_some())
            .count();
        let active_n = (self.worker_pool.active_count() + ext_unmatched).min(4);
        self.view.label(cx, ids!(workers_heading)).set_text(
            cx,
            if zh {
                "并发 RSI 运行槽 (W1–W4 物理引擎池)"
            } else {
                "Live Concurrent RSI Worker Slots (W1–W4)"
            },
        );
        self.view.label(cx, ids!(workers_sub)).set_text(
            cx,
            &if zh {
                format!("{active_n}/4 活跃 · 端口 :8766–:8770 · 点击运行槽下钻，空闲槽新建")
            } else {
                format!("{active_n}/4 active · ports :8766–:8770 · click slot to inspect or launch")
            },
        );

        let slot_ids: [&[LiveId]; 4] = [
            ids!(w_slot_0),
            ids!(w_slot_1),
            ids!(w_slot_2),
            ids!(w_slot_3),
        ];
        for (i, sid) in slot_ids.iter().enumerate() {
            let slot = &self.worker_pool.slots[i];
            let ext_job = self.external_worker_for_idle_slot(i).cloned();
            let card = self.view.view(cx, sid);
            let local_busy = slot.is_busy();
            let busy = local_busy || ext_job.is_some();
            let selected = slot
                .active
                .as_ref()
                .is_some_and(|j| Some(&j.experiment_id) == self.selected_exp_id.as_ref())
                || ext_job
                    .as_ref()
                    .is_some_and(|e| Some(&e.experiment_id) == self.selected_exp_id.as_ref());
            let mut bg = card.widget(cx, ids!(slot_btn));
            let busy_f = if busy { 1.0 } else { 0.0 };
            let on_f = if selected { 1.0 } else { 0.0 };
            script_apply_eval!(cx, bg, {
                draw_bg +: { light: #(light) busy: #(busy_f) on: #(on_f) }
            });
            let port_txt = if local_busy {
                format!("● W{} :{}", i + 1, slot.port)
            } else if ext_job.is_some() {
                let ext_port = [8766u16, 8768, 8769, 8770][i];
                format!("● W{} :{ext_port}", i + 1)
            } else {
                format!("● W{} :{}", i + 1, slot.port)
            };
            let mut pl = card.widget(cx, ids!(slot_port));
            let port_tone = if busy { 1.0 } else { 0.0 };
            script_apply_eval!(cx, pl, { draw_text +: { light: #(light) tone: #(port_tone) } });
            card.label(cx, ids!(slot_port)).set_text(cx, &port_txt);
            card.widget(cx, ids!(slot_stop)).set_visible(cx, busy);

            if let Some(job) = &slot.active {
                let phase_txt = if job.phase == "gate" && job.gate_trials > 0 {
                    format!(
                        "{} T{}/{}",
                        phase_label_short(&job.phase, zh),
                        job.trial.max(1),
                        job.gate_trials
                    )
                } else {
                    format!("{} R{}", phase_label_short(&job.phase, zh), job.round)
                };
                let mut ph = card.widget(cx, ids!(slot_phase));
                script_apply_eval!(cx, ph, { draw_text +: { light: #(light) tone: 2.0 } });
                card.label(cx, ids!(slot_phase)).set_text(cx, &phase_txt);
                card.label(cx, ids!(slot_title))
                    .set_text(cx, &job.scenario_title);
                let prog = slot.progress_ratio();
                let mut pb = card.widget(cx, ids!(slot_prog));
                script_apply_eval!(cx, pb, { draw_bg +: { light: #(light) ratio: #(prog) tone: 0.0 } });
                card.label(cx, ids!(slot_meta)).set_text(
                    cx,
                    &format!(
                        "R{}/{} · {} · {} · {}",
                        job.round,
                        job.max_rounds,
                        job.arch_tag,
                        job.agent_tag,
                        slot.elapsed_mm_ss()
                    ),
                );
            } else if let Some(ext) = &ext_job {
                let phase_txt = if ext.phase == "gate" && ext.gate_trials > 0 {
                    format!(
                        "{} T{}/{}",
                        phase_label_short(&ext.phase, zh),
                        ext.trial.max(1),
                        ext.gate_trials
                    )
                } else {
                    format!("{} R{}", phase_label_short(&ext.phase, zh), ext.round)
                };
                let mut ph = card.widget(cx, ids!(slot_phase));
                script_apply_eval!(cx, ph, { draw_text +: { light: #(light) tone: 2.0 } });
                card.label(cx, ids!(slot_phase)).set_text(cx, &phase_txt);
                card.label(cx, ids!(slot_title))
                    .set_text(cx, &ext.scenario_title);
                let r_max = ext.max_rounds.max(1) as f64;
                let r_done = ext.round.saturating_sub(1) as f64;
                let in_r = if ext.phase == "gate" {
                    0.35 + 0.60 * ((ext.trial.saturating_sub(1) as f64 + 0.4) / ext.gate_trials.max(1) as f64).min(1.0)
                } else {
                    0.25
                };
                let prog = ((r_done + in_r) / r_max).clamp(0.08, 0.96);
                let mut pb = card.widget(cx, ids!(slot_prog));
                script_apply_eval!(cx, pb, { draw_bg +: { light: #(light) ratio: #(prog) tone: 0.0 } });
                card.label(cx, ids!(slot_meta)).set_text(
                    cx,
                    &format!(
                        "R{}/{} · {} · {} · 已过 {}/{}",
                        ext.round,
                        ext.max_rounds,
                        ext.arch_tag,
                        ext.agent_tag,
                        ext.gate_passed_so_far,
                        ext.gate_trials
                    ),
                );
            } else {
                let mut ph = card.widget(cx, ids!(slot_phase));
                script_apply_eval!(cx, ph, { draw_text +: { light: #(light) tone: 0.0 } });
                card.label(cx, ids!(slot_phase))
                    .set_text(cx, if zh { "空闲" } else { "Idle" });
                card.label(cx, ids!(slot_title)).set_text(
                    cx,
                    if zh {
                        "+ 启动新并发 RSI"
                    } else {
                        "+ Launch RSI Job"
                    },
                );
                let mut pb = card.widget(cx, ids!(slot_prog));
                script_apply_eval!(cx, pb, { draw_bg +: { light: #(light) ratio: 0.0 tone: 0.0 } });
                let sub = if !slot.last_summary.is_empty() {
                    slot.last_summary.clone()
                } else if zh {
                    format!("空闲槽 W{} · 点击新建实验", i + 1)
                } else {
                    format!("Available slot W{} · click to define", i + 1)
                };
                card.label(cx, ids!(slot_meta)).set_text(cx, &sub);
            }
        }

        // KPI Cards
        self.view
            .label(cx, ids!(kpi_lbl_0))
            .set_text(cx, if zh { "并发 RSI 进程" } else { "Active RSI Workers" });
        self.view
            .label(cx, ids!(kpi_val_0))
            .set_text(cx, &format!("{active_n} / 4"));
        let mut kv0 = self.view.widget(cx, ids!(kpi_val_0));
        let kv0_tone = if active_n > 0 { 1.0 } else { 0.0 };
        script_apply_eval!(cx, kv0, { draw_text +: { light: #(light) tone: #(kv0_tone) } });
        self.view.label(cx, ids!(kpi_sub_0)).set_text(
            cx,
            &if zh {
                format!("排队 {} 项 · 总实验 {} 个", self.worker_pool.queue.len(), self.snapshot.experiments.len())
            } else {
                format!("{} queued · {} experiments", self.worker_pool.queue.len(), self.snapshot.experiments.len())
            },
        );

        self.view
            .label(cx, ids!(kpi_lbl_1))
            .set_text(cx, if zh { "已冻结技能" } else { "Frozen Skills" });
        self.view.label(cx, ids!(kpi_val_1)).set_text(
            cx,
            &format!(
                "{} / {}",
                self.snapshot.frozen_skill_count, self.snapshot.total_scenario_count
            ),
        );
        let pct_frozen = if self.snapshot.total_scenario_count > 0 {
            self.snapshot.frozen_skill_count as f64 * 100.0
                / self.snapshot.total_scenario_count as f64
        } else {
            0.0
        };
        self.view.label(cx, ids!(kpi_sub_1)).set_text(
            cx,
            &if zh {
                format!("技能覆盖率 {pct_frozen:.1}%")
            } else {
                format!("Library coverage {pct_frozen:.1}%")
            },
        );

        self.view
            .label(cx, ids!(kpi_lbl_2))
            .set_text(cx, if zh { "门禁综合通过率" } else { "Overall Gate Pass Rate" });
        let pr_str = if self.snapshot.total_executed_trials > 0 {
            format!("{:.1}%", self.snapshot.overall_pass_rate * 100.0)
        } else {
            "--".into()
        };
        self.view.label(cx, ids!(kpi_val_2)).set_text(cx, &pr_str);
        let pr_tone = if self.snapshot.overall_pass_rate >= 0.75 {
            1.0
        } else if self.snapshot.total_executed_trials > 0 {
            2.0
        } else {
            0.0
        };
        let mut kv2 = self.view.widget(cx, ids!(kpi_val_2));
        script_apply_eval!(cx, kv2, { draw_text +: { light: #(light) tone: #(pr_tone) } });
        self.view.label(cx, ids!(kpi_sub_2)).set_text(
            cx,
            &if zh {
                format!(
                    "累计 {} 局 · 失败 {} 局",
                    self.snapshot.total_executed_trials, self.snapshot.total_failed_trials
                )
            } else {
                format!(
                    "Trials {} · Failed {}",
                    self.snapshot.total_executed_trials, self.snapshot.total_failed_trials
                )
            },
        );

        self.view
            .label(cx, ids!(kpi_lbl_3))
            .set_text(cx, if zh { "首要失败瓶颈" } else { "Top Failure Bottleneck" });
        if let Some((cat, cnt, ratio)) = self.snapshot.global_failures.first() {
            self.view.label(cx, ids!(kpi_val_3)).set_text(
                cx,
                &format!("{} {:.0}%", cat.short_chip(zh), ratio * 100.0),
            );
            let mut kv3 = self.view.widget(cx, ids!(kpi_val_3));
            script_apply_eval!(cx, kv3, { draw_text +: { light: #(light) tone: 2.0 } });
            self.view.label(cx, ids!(kpi_sub_3)).set_text(
                cx,
                &if zh {
                    format!("占比 {cnt}/{} 次失败试验", self.snapshot.total_failed_trials)
                } else {
                    format!("Failed trials {cnt}/{}", self.snapshot.total_failed_trials)
                },
            );
        } else {
            self.view
                .label(cx, ids!(kpi_val_3))
                .set_text(cx, if zh { "无失败" } else { "None" });
            let mut kv3 = self.view.widget(cx, ids!(kpi_val_3));
            script_apply_eval!(cx, kv3, { draw_text +: { light: #(light) tone: 1.0 } });
            self.view.label(cx, ids!(kpi_sub_3)).set_text(
                cx,
                if zh {
                    "暂无失败门禁记录"
                } else {
                    "No failed gate trials yet"
                },
            );
        }

        // Experiment Table Filter Pills
        let all_n = self.snapshot.experiments.len();
        let run_n = self
            .snapshot
            .experiments
            .iter()
            .filter(|e| e.status == RsiExperimentStatus::Running)
            .count();
        let frz_n = self
            .snapshot
            .experiments
            .iter()
            .filter(|e| matches!(e.status, RsiExperimentStatus::Frozen | RsiExperimentStatus::Passed))
            .count();
        let fail_n = self
            .snapshot
            .experiments
            .iter()
            .filter(|e| e.status == RsiExperimentStatus::Failed)
            .count();
        let drf_n = self
            .snapshot
            .experiments
            .iter()
            .filter(|e| e.status == RsiExperimentStatus::Draft)
            .count();
        let flts: [(&[LiveId], ExpTableFilter, String); 5] = [
            (
                ids!(flt_all),
                ExpTableFilter::All,
                if zh { format!("全部 {all_n}") } else { format!("All {all_n}") },
            ),
            (
                ids!(flt_run),
                ExpTableFilter::Running,
                if zh { format!("进行中 {run_n}") } else { format!("Active {run_n}") },
            ),
            (
                ids!(flt_frozen),
                ExpTableFilter::Frozen,
                if zh { format!("已冻结 {frz_n}") } else { format!("Frozen {frz_n}") },
            ),
            (
                ids!(flt_fail),
                ExpTableFilter::Failed,
                if zh { format!("待调参 {fail_n}") } else { format!("Failed {fail_n}") },
            ),
            (
                ids!(flt_draft),
                ExpTableFilter::Draft,
                if zh { format!("草稿 {drf_n}") } else { format!("Draft {drf_n}") },
            ),
        ];
        for (id, kind, txt) in flts {
            self.view.button(cx, id).set_text(cx, &txt);
            let on = if self.table_filter == kind { 1.0 } else { 0.0 };
            let mut b = self.view.widget(cx, id);
            script_apply_eval!(cx, b, {
                draw_bg +: { on: #(on) light: #(light) }
                draw_text +: { on: #(on) light: #(light) }
            });
        }

        let empty_tbl = self.filtered_exp_indices.is_empty();
        self.view
            .widget(cx, ids!(exp_table_empty))
            .set_visible(cx, empty_tbl);
        self.view
            .widget(cx, ids!(exp_table_list))
            .set_visible(cx, !empty_tbl);
        if empty_tbl {
            self.view.label(cx, ids!(exp_table_empty)).set_text(
                cx,
                if zh {
                    "当前筛选下暂无 RSI 实验。点击右上角「+ 新建 RSI 实验」定义第一个自进化实验。"
                } else {
                    "No RSI experiments match this filter. Click + New RSI Experiment to define one."
                },
            );
        }

        // Right Card A: Selected Experiment Convergence Curve (`ov_spark`)
        if let Some(exp) = self.selected_experiment().cloned() {
            let pts: Vec<f64> = exp.rounds.iter().map(|r| r.pass_rate * 100.0).collect();
            let gate_pct = exp.spec.gate_ratio * 100.0;
            self.view.label(cx, ids!(conv_title)).set_text(
                cx,
                &if zh {
                    format!("收敛曲线 · {}", exp.name)
                } else {
                    format!("Convergence · {}", exp.name)
                },
            );
            self.view.label(cx, ids!(conv_badge)).set_text(
                cx,
                &format!("Gate {gate_pct:.0}% · Best {:.0}%", exp.best_pass_rate * 100.0),
            );
            let spark = self.view.spark(cx, ids!(ov_spark));
            spark.set(cx, &pts, Some(gate_pct), 3, light as f32);
            spark.set_cursor(cx, pts.len().checked_sub(1));
            let diff_hint = exp
                .plan_diff_lines
                .first()
                .cloned()
                .unwrap_or_default();
            self.view.label(cx, ids!(conv_foot)).set_text(
                cx,
                &if pts.is_empty() {
                    if zh {
                        "尚未产生轮次门禁数据，启动实验后实时绘制 R1→RN 收敛曲线".into()
                    } else {
                        "No round gate data yet; launch experiment to plot R1→RN convergence".into()
                    }
                } else {
                    diff_hint
                },
            );
        } else {
            self.view
                .label(cx, ids!(conv_title))
                .set_text(cx, if zh { "收敛走势" } else { "Convergence Curve" });
            self.view
                .spark(cx, ids!(ov_spark))
                .set(cx, &[], Some(80.0), 3, light as f32);
            self.view.label(cx, ids!(conv_foot)).set_text(cx, "");
        }

        // Right Card B: Global Failure Pareto Bars
        self.view.label(cx, ids!(fail_title)).set_text(
            cx,
            if zh {
                "全局失败根因分布"
            } else {
                "Failure Root Causes"
            },
        );
        self.view.label(cx, ids!(fail_total)).set_text(
            cx,
            &if zh {
                format!("共 {} 次失败", self.snapshot.total_failed_trials)
            } else {
                format!("Failed trials {}", self.snapshot.total_failed_trials)
            },
        );
        let no_fails = self.snapshot.global_failures.is_empty();
        self.view
            .widget(cx, ids!(fail_empty))
            .set_visible(cx, no_fails);
        if no_fails {
            self.view.label(cx, ids!(fail_empty)).set_text(
                cx,
                if zh {
                    "当前暂无失败门禁记录。"
                } else {
                    "No failed gate trials recorded."
                },
            );
        }
        let row_ids: [&[LiveId]; 4] = [
            ids!(fail_row_0),
            ids!(fail_row_1),
            ids!(fail_row_2),
            ids!(fail_row_3),
        ];
        for (i, rid) in row_ids.iter().enumerate() {
            if let Some((cat, cnt, ratio)) = self.snapshot.global_failures.get(i) {
                self.view.widget(cx, rid).set_visible(cx, true);
                let row = self.view.view(cx, rid);
                row.label(cx, ids!(f_name))
                    .set_text(cx, &format!("{} ({cnt})", cat.label(zh)));
                row.label(cx, ids!(f_val))
                    .set_text(cx, &format!("{:.0}%", ratio * 100.0));
                let tone = match i {
                    0 => 3.0,
                    1 => 2.0,
                    _ => 0.0,
                };
                let mut fv = row.widget(cx, ids!(f_val));
                script_apply_eval!(cx, fv, { draw_text +: { light: #(light) tone: #(tone) } });
                let mut fb = row.widget(cx, ids!(f_bar));
                script_apply_eval!(cx, fb, { draw_bg +: { light: #(light) ratio: #(*ratio) tone: #(tone) } });
            } else {
                self.view.widget(cx, rid).set_visible(cx, false);
            }
        }
    }

    fn sync_builder(&mut self, cx: &mut Cx, light: f64, zh: bool) {
        self.ensure_draft_spec(zh);
        let need_input_sync = self.builder_form_synced_id.as_deref()
            != self.draft_spec.as_ref().map(|s| s.id.as_str());
        if need_input_sync {
            self.sync_builder_inputs_from_spec(cx);
        } else {
            self.pull_builder_text_inputs(cx);
        }

        // Populate scenario picker & clone-from-history dropdowns on catalog/lang changes
        let dd_key = (
            self.catalog.len() * 1000 + self.snapshot.experiments.len(),
            self.lang_rev,
        );
        if self.builder_dropdowns_key != dd_key {
            self.builder_dropdowns_key = dd_key;
            let mut sc_labels = Vec::with_capacity(self.catalog.len());
            for sc in &self.catalog {
                sc_labels.push(friendly_scenario_title(&sc.id, &sc.title, zh));
            }
            if sc_labels.is_empty() {
                sc_labels.push(if zh { "暂无场景".into() } else { "No scenarios".into() });
            }
            self.view
                .drop_down(cx, ids!(bld_add_sc_choice))
                .set_labels(cx, sc_labels);
            self.view
                .drop_down(cx, ids!(bld_add_sc_choice))
                .set_selected_item(cx, 0);

            let mut clone_labels = vec![if zh {
                "克隆历史实验…".into()
            } else {
                "Clone past experiment…".into()
            }];
            for e in &self.snapshot.experiments {
                clone_labels.push(format!(
                    "{} ({} · {:.0}%)",
                    e.name,
                    e.spec.architecture.to_ascii_uppercase(),
                    e.best_pass_rate * 100.0
                ));
            }
            self.view
                .drop_down(cx, ids!(bld_clone_choice))
                .set_labels(cx, clone_labels);
            self.view
                .drop_down(cx, ids!(bld_clone_choice))
                .set_selected_item(cx, 0);
        }

        let spec = self.draft_spec.as_ref().unwrap().normalized();
        let val = rsi_experiments::validate_spec(&spec, &self.catalog, zh);

        // Selected scenarios readout
        let sc_text = if spec.scenarios.is_empty() {
            if zh {
                "⚠ 尚未选择任何场景 — 请点击「+ 左侧当前」或从下拉框添加场景。".into()
            } else {
                "⚠ No scenarios selected — click + Left Selected or add from picker.".into()
            }
        } else {
            let names: Vec<String> = spec
                .scenarios
                .iter()
                .map(|sid| {
                    if let Some(sc) = self.catalog.iter().find(|c| &c.id == sid) {
                        format!(
                            "✓ {} ({} {})",
                            friendly_scenario_title(&sc.id, &sc.title, zh),
                            sc.object_count,
                            if zh { "物体" } else { "objects" }
                        )
                    } else {
                        format!("? {sid}")
                    }
                })
                .collect();
            if zh {
                format!("已选 {} 项：{}", spec.scenarios.len(), names.join("   "))
            } else {
                format!("Selected ({}): {}", spec.scenarios.len(), names.join("   "))
            }
        };
        self.view
            .label(cx, ids!(bld_selected_scs))
            .set_text(cx, &sc_text);

        // Toggle pills visual states
        let sync_pill = |cx: &mut Cx, id: &[LiveId], active: bool, text: &str| {
            self.view.button(cx, id).set_text(cx, text);
            let on = if active { 1.0 } else { 0.0 };
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, {
                draw_bg +: { on: #(on) light: #(light) }
                draw_text +: { on: #(on) light: #(light) }
            });
        };
        sync_pill(
            cx,
            ids!(bld_warm_btn),
            spec.warm_start,
            if zh {
                "✓ 冻结技能增量 (Warm)"
            } else {
                "✓ Warm-start"
            },
        );
        sync_pill(
            cx,
            ids!(bld_scratch_btn),
            !spec.warm_start,
            if zh { "从零探索" } else { "Scratch" },
        );
        sync_pill(
            cx,
            ids!(bld_curriculum_btn),
            spec.curriculum,
            if spec.curriculum {
                if zh { "✓ 课程渐进" } else { "✓ Curriculum" }
            } else if zh {
                "○ 固定扰动"
            } else {
                "○ Fixed"
            },
        );
        sync_pill(
            cx,
            ids!(bld_arp_probe_btn),
            spec.enable_arp_probe,
            if spec.enable_arp_probe {
                if zh { "✓ ARP 探针" } else { "✓ ARP Probe" }
            } else if zh {
                "○ 关 ARP"
            } else {
                "○ No ARP"
            },
        );
        sync_pill(
            cx,
            ids!(bld_substep_btn),
            spec.substep_fast_verify,
            if spec.substep_fast_verify {
                if zh { "✓ 子步快验" } else { "✓ Substep Fast" }
            } else if zh {
                "○ 全量首跑"
            } else {
                "○ Full Ep"
            },
        );
        sync_pill(
            cx,
            ids!(bld_student_gen_btn),
            spec.student_generalize,
            if spec.student_generalize {
                if zh { "✓ Student 泛化" } else { "✓ Student Gen" }
            } else if zh {
                "○ 跳过泛化"
            } else {
                "○ Skip Gen"
            },
        );
        sync_pill(
            cx,
            ids!(bld_early_stop_btn),
            spec.early_stop,
            if spec.early_stop {
                if zh { "✓ 早停：开" } else { "✓ Early-Stop" }
            } else if zh {
                "○ 早停：关"
            } else {
                "○ No Early-Stop"
            },
        );
        sync_pill(
            cx,
            ids!(bld_record_btn),
            spec.record_mp4,
            if spec.record_mp4 {
                if zh { "✓ GPU+MP4" } else { "✓ GPU+MP4" }
            } else if zh {
                "仅 GPU 轨迹"
            } else {
                "GPU Only"
            },
        );
        sync_pill(
            cx,
            ids!(bld_freeze_btn),
            spec.auto_freeze,
            if spec.auto_freeze {
                if zh { "✓ 自动冻结" } else { "✓ Auto-Freeze" }
            } else if zh {
                "○ 不冻结"
            } else {
                "○ No Freeze"
            },
        );
        sync_pill(
            cx,
            ids!(bld_prev_json_btn),
            self.spec_preview_mode == SpecPreviewMode::Json,
            "Spec JSON",
        );
        sync_pill(
            cx,
            ids!(bld_prev_cli_btn),
            self.spec_preview_mode == SpecPreviewMode::Cli,
            if zh { "CLI 命令" } else { "CLI Args" },
        );

        // Right Preflight Preview
        self.view.label(cx, ids!(bld_prev_title)).set_text(
            cx,
            &if zh {
                format!("实验规格预览 · {}", spec.id)
            } else {
                format!("Spec Preview · {}", spec.id)
            },
        );
        let mut vb = self.view.widget(cx, ids!(bld_valid_badge));
        let v_tone = if val.ok { 1.0 } else { 3.0 };
        script_apply_eval!(cx, vb, { draw_text +: { light: #(light) tone: #(v_tone) } });
        self.view.label(cx, ids!(bld_valid_badge)).set_text(
            cx,
            if val.ok {
                if zh { "✓ 校验通过" } else { "✓ Ready" }
            } else if zh {
                "✕ 需补全"
            } else {
                "✕ Incomplete"
            },
        );

        let free_slots = 4usize.saturating_sub(self.worker_pool.active_count());
        let curr_line = if spec.curriculum {
            format!(
                "R1 ±{:.1}cm → R2 ±{:.1}cm → R3+ ±{:.1}cm (±{:.1}°)",
                spec.perturb_xy_m * 50.0,
                spec.perturb_xy_m * 75.0,
                spec.perturb_xy_m * 100.0,
                spec.perturb_yaw_deg
            )
        } else {
            format!(
                "{} ±{:.1} cm / ±{:.1}°",
                if zh { "每轮固定" } else { "Fixed" },
                spec.perturb_xy_m * 100.0,
                spec.perturb_yaw_deg
            )
        };
        let mut preflight = if zh {
            format!(
                "测试上限：{} 场景 × {} 轮 × {} 局 = {} 局\n早停预估：约 {}–{} 局 · 冻结线 ≥{}/{} ({:.0}%)\n并发调度：上限 {} 槽 · 当前空闲 {}/4 槽 (:8766–:8769)\n验收与边界：Evaluator={} · ARP={} · 子步快验={} · Student泛化={}\n裁判校验：{}/{} 场景已绑定裁判 · 扰动：{}",
                val.scenario_count,
                spec.max_rounds,
                spec.gate_trials,
                val.max_total_trials,
                val.est_trials_min,
                val.est_trials_max,
                spec.min_required_passes(),
                spec.gate_trials,
                spec.gate_ratio * 100.0,
                spec.max_workers,
                free_slots,
                spec.gate_evaluator,
                if spec.enable_arp_probe { "开" } else { "关" },
                if spec.substep_fast_verify { "开" } else { "关" },
                if spec.student_generalize { "开" } else { "关" },
                val.judge_ready_count,
                val.scenario_count,
                curr_line
            )
        } else {
            format!(
                "Scenarios {} × Rounds {} × Trials {} = {}\nEst. with early-stop: {}–{} · Freeze ≥{}/{} ({:.0}%)\nWorkers: up to {} · {}/4 slots idle (:8766–:8769)\nHarness: Evaluator={} · ARP={} · Substep={} · StudentGen={}\nJudge: {}/{} ready · Perturb: {}",
                val.scenario_count,
                spec.max_rounds,
                spec.gate_trials,
                val.max_total_trials,
                val.est_trials_min,
                val.est_trials_max,
                spec.min_required_passes(),
                spec.gate_trials,
                spec.gate_ratio * 100.0,
                spec.max_workers,
                free_slots,
                spec.gate_evaluator,
                if spec.enable_arp_probe { "ON" } else { "OFF" },
                if spec.substep_fast_verify { "ON" } else { "OFF" },
                if spec.student_generalize { "ON" } else { "OFF" },
                val.judge_ready_count,
                val.scenario_count,
                curr_line
            )
        };
        for e in &val.errors {
            preflight.push_str(&format!("\n✕ {e}"));
        }
        for w in &val.warnings {
            preflight.push_str(&format!("\n⚠ {w}"));
        }
        self.view
            .label(cx, ids!(bld_preflight_body))
            .set_text(cx, &preflight);
        self.view
            .label(cx, ids!(bld_feedback_lbl))
            .set_text(cx, &self.builder_feedback);
        frame::set_button_enabled(cx, &self.view.widget(cx, ids!(bld_launch_btn)), val.ok);

        let code_body = match self.spec_preview_mode {
            SpecPreviewMode::Json => {
                serde_json::to_string_pretty(&spec).unwrap_or_else(|_| "{}".into())
            }
            SpecPreviewMode::Cli => val.cli_preview,
        };
        self.view
            .label(cx, ids!(bld_code_text))
            .set_text(cx, &code_body);
    }

    fn sync_detail(&mut self, cx: &mut Cx, light: f64, zh: bool) {
        let Some(exp) = self.selected_experiment().cloned() else {
            self.view.label(cx, ids!(det_title)).set_text(
                cx,
                if zh {
                    "请先在「总览看板」选择一个 RSI 实验，或在「实验定义」中新建"
                } else {
                    "Select an RSI experiment from Overview or create one in Define Spec"
                },
            );
            self.view.label(cx, ids!(det_meta)).set_text(cx, "");
            self.view.label(cx, ids!(det_diag_body)).set_text(cx, "");
            self.view.label(cx, ids!(det_code_text)).set_text(cx, "");
            return;
        };

        let running_slot = self.worker_pool.slot_for_experiment(&exp.id);
        let ext_running_worker = self
            .snapshot
            .external_active_workers
            .iter()
            .find(|w| w.experiment_id == exp.id)
            .cloned();
        let is_running = running_slot.is_some()
            || ext_running_worker.is_some()
            || exp.status == RsiExperimentStatus::Running;

        self.view.label(cx, ids!(det_title)).set_text(cx, &exp.name);
        let (st_txt, st_tone) = match exp.status {
            RsiExperimentStatus::Running => (if zh { "● 进化中" } else { "● Running" }, 2.0),
            RsiExperimentStatus::Frozen => (if zh { "✓ 已冻结" } else { "✓ Frozen" }, 1.0),
            RsiExperimentStatus::Passed => (if zh { "✓ 已通过" } else { "✓ Passed" }, 1.0),
            RsiExperimentStatus::Failed => (if zh { "✕ 待调参" } else { "✕ Needs Tune" }, 3.0),
            RsiExperimentStatus::Draft => (if zh { "✎ 草稿" } else { "✎ Draft" }, 0.0),
        };
        let mut st_w = self.view.widget(cx, ids!(det_status));
        script_apply_eval!(cx, st_w, { draw_text +: { light: #(light) tone: #(st_tone) } });
        self.view.label(cx, ids!(det_status)).set_text(cx, st_txt);
        let eval_badge_inline = exp
            .latest_evaluator
            .as_ref()
            .map(|ev| {
                let sc = ev
                    .score
                    .map(|n| format!(" {n}"))
                    .unwrap_or_default();
                format!(" · Eval[{}]: {}{sc}", ev.evaluator_agent, ev.verdict)
            })
            .unwrap_or_default();
        let student_badge_inline = exp
            .student_generalization
            .as_ref()
            .map(|sg| {
                format!(
                    " · StudentGen {}/{} ({:.0}%)",
                    sg.passed_variants,
                    sg.total_variants,
                    sg.pass_rate * 100.0
                )
            })
            .unwrap_or_default();
        let arp_badge_inline = if exp.total_arp_probe_steps > 0 {
            format!(" · ARP {} steps", exp.total_arp_probe_steps)
        } else {
            String::new()
        };
        self.view.label(cx, ids!(det_meta)).set_text(
            cx,
            &format!(
                "{} · {} ({}) · {} {} {}/{:.0}% · ±{:.1} cm / ±{:.1}° · {} {}{}{}{}",
                exp.spec.architecture.to_ascii_uppercase(),
                exp.spec.outer_agent,
                exp.spec.reasoning_effort,
                if zh { "门禁" } else { "Gate" },
                exp.spec.gate_trials,
                if zh { "局" } else { "trials" },
                exp.spec.gate_ratio * 100.0,
                exp.spec.perturb_xy_m * 100.0,
                exp.spec.perturb_yaw_deg,
                exp.rounds.len(),
                if zh { "轮" } else { "rounds" },
                eval_badge_inline,
                arp_badge_inline,
                student_badge_inline,
            ),
        );
        self.view
            .widget(cx, ids!(det_stop_btn))
            .set_visible(cx, is_running);
        self.view
            .widget(cx, ids!(det_run_btn))
            .set_visible(cx, !is_running);
        self.view
            .button(cx, ids!(det_retest_btn))
            .set_enabled(cx, !is_running);

        // 5-Stage RSI Pipeline Bar
        let cur_step = phase_step_index(&exp.latest_phase);
        let failed = exp.status == RsiExperimentStatus::Failed;
        let frozen = matches!(
            exp.status,
            RsiExperimentStatus::Frozen | RsiExperimentStatus::Passed
        );
        let stage_specs: [(&[LiveId], &str); 5] = [
            (ids!(pipe_0), if zh { "① 探索" } else { "1.Explore" }),
            (ids!(pipe_1), if zh { "② 编排" } else { "2.Plan" }),
            (ids!(pipe_2), if zh { "③ 门禁" } else { "3.Gate" }),
            (ids!(pipe_3), if zh { "④ 修复" } else { "4.Repair" }),
            (ids!(pipe_4), if zh { "⑤ 冻结" } else { "5.Freeze" }),
        ];
        for (i, (id, lbl)) in stage_specs.iter().enumerate() {
            let st_val: f64 = if frozen {
                1.0
            } else if failed && i == cur_step {
                3.0
            } else if is_running && i == cur_step {
                2.0
            } else if i < cur_step {
                1.0
            } else {
                0.0
            };
            let active_txt = if st_val > 1.5 && st_val < 2.5 { 1.0 } else { 0.0 };
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, { draw_bg +: { light: #(light) state: #(st_val) } });
            let mut l = self.view.view(cx, id).widget(cx, ids!(st_lbl));
            l.set_text(cx, lbl);
            script_apply_eval!(cx, l, { draw_text +: { light: #(light) active: #(active_txt) } });
        }

        // Matrix empty state
        let no_rounds = exp.rounds.is_empty();
        self.view
            .widget(cx, ids!(det_matrix_empty))
            .set_visible(cx, no_rounds);
        self.view
            .widget(cx, ids!(det_matrix_list))
            .set_visible(cx, !no_rounds);
        if no_rounds {
            self.view.label(cx, ids!(det_matrix_empty)).set_text(
                cx,
                if zh {
                    "该实验尚未执行任何门禁轮次，点击右上角「▶ 启动进化」开始生成轮次×扰动矩阵。"
                } else {
                    "No Gate rounds executed yet. Click ▶ Launch Evolution to populate the matrix."
                },
            );
        }

        // Sub-tabs: Plan Diff | Artifacts | Log
        for (id, kind, txt) in [
            (
                ids!(det_tab_diff) as &[LiveId],
                DetailSubTab::PlanDiff,
                if zh { "L2 编排演化 Diff" } else { "Plan Lineage Diff" },
            ),
            (
                ids!(det_tab_art),
                DetailSubTab::Artifacts,
                if zh { "技能产物" } else { "Artifacts" },
            ),
            (
                ids!(det_tab_log),
                DetailSubTab::Log,
                if zh { "运行日志" } else { "Run Log" },
            ),
        ] {
            self.view.button(cx, id).set_text(cx, txt);
            let on = if self.detail_tab == kind { 1.0 } else { 0.0 };
            let mut b = self.view.widget(cx, id);
            script_apply_eval!(cx, b, {
                draw_bg +: { on: #(on) light: #(light) }
                draw_text +: { on: #(on) light: #(light) }
            });
        }

        let selected_cell = self
            .selected_matrix_cell
            .and_then(|(ri, ti)| exp.rounds.get(ri).and_then(|r| r.trials.get(ti).map(|t| (r, t))));

        let (code_meta, code_text) = match self.detail_tab {
            DetailSubTab::PlanDiff => (
                format!("{} diff line(s)", exp.plan_diff_lines.len()),
                exp.plan_diff_lines.join("\n"),
            ),
            DetailSubTab::Artifacts => {
                let target_round = self
                    .selected_matrix_cell
                    .and_then(|(ri, _)| exp.rounds.get(ri))
                    .or_else(|| exp.rounds.last());
                if let Some(r) = target_round {
                    let mut buf = String::new();
                    if let Some(p) = &r.plan_path {
                        if let Ok(s) = fs::read_to_string(p) {
                            buf.push_str(&format!("# === R{} plan.json ===\n{s}\n", r.round));
                        }
                    } else if let Some(p) = &r.code_path {
                        if let Ok(s) = fs::read_to_string(p) {
                            buf.push_str(&format!("# === R{} skill_node.rs ===\n{s}\n", r.round));
                        }
                    }
                    if let Some(df) = &r.dataflow_path {
                        if let Ok(s) = fs::read_to_string(df) {
                            buf.push_str(&format!("\n# === dataflow.yml ===\n{s}\n"));
                        }
                    }
                    if let Some(ev) = &r.evaluator {
                        if let Ok(s) = fs::read_to_string(&ev.report_path) {
                            buf.push_str(&format!("\n# === evaluator_report.json ({}) ===\n{s}\n", ev.verdict));
                        }
                    }
                    if buf.is_empty() {
                        buf = format!("No artifact files in {}", r.run_dir.display());
                    }
                    (format!("R{} · {}", r.round, r.arch), buf)
                } else {
                    (
                        "spec".into(),
                        serde_json::to_string_pretty(&exp.spec).unwrap_or_default(),
                    )
                }
            }
            DetailSubTab::Log => {
                if let Some(slot_idx) = running_slot {
                    let slot = &self.worker_pool.slots[slot_idx];
                    (
                        format!("Live W{} :{}", slot_idx + 1, slot.port),
                        slot.log_lines.join("\n"),
                    )
                } else if let Some(ext) = &ext_running_worker {
                    let active_cnt = self
                        .snapshot
                        .external_active_workers
                        .iter()
                        .filter(|w| w.experiment_id == exp.id)
                        .count();
                    let mut live_summary = format!(
                        "● 外部并发 RSI 正在运行（{} 个活跃 Worker）\n当前场景：{} ({})\n阶段：{} · 轮次 R{}/{} · 试验 T{}/{} · 已通过 {}/{}\n架构：{} · Agent：{}\n",
                        active_cnt,
                        ext.scenario_title,
                        ext.scenario_id,
                        ext.phase,
                        ext.round,
                        ext.max_rounds,
                        ext.trial,
                        ext.gate_trials,
                        ext.gate_passed_so_far,
                        ext.gate_trials,
                        ext.arch_tag,
                        ext.agent_tag,
                    );
                    if let Some((r, cell)) = selected_cell {
                        if let Some(tail) = cell
                            .log_path
                            .as_deref()
                            .and_then(|p| fs::read_to_string(p).ok())
                        {
                            let lines: Vec<&str> = tail.lines().collect();
                            let start = lines.len().saturating_sub(140);
                            live_summary.push_str(&format!(
                                "\n--- R{}-T{} dora.log ---\n{}",
                                r.round,
                                cell.trial,
                                lines[start..].join("\n")
                            ));
                        }
                    } else if let Some(r) = exp.rounds.last() {
                        if let Some(t) = r.trials.last() {
                            if let Some(raw) = t
                                .log_path
                                .as_deref()
                                .and_then(|p| fs::read_to_string(p).ok())
                            {
                                let lines: Vec<&str> = raw.lines().collect();
                                let start = lines.len().saturating_sub(140);
                                live_summary.push_str(&format!(
                                    "\n--- R{}-T{} latest log ---\n{}",
                                    r.round,
                                    t.trial,
                                    lines[start..].join("\n")
                                ));
                            }
                        }
                    }
                    (format!("Live External ({active_cnt}w)"), live_summary)
                } else if let Some((r, cell)) = selected_cell {
                    let body = cell
                        .log_path
                        .as_deref()
                        .and_then(|p| fs::read_to_string(p).ok())
                        .map(|raw| {
                            let lines: Vec<&str> = raw.lines().collect();
                            let start = lines.len().saturating_sub(180);
                            lines[start..].join("\n")
                        })
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| {
                            if cell.log_tail.is_empty() {
                                format!("No dora.log recorded for R{}-T{}", r.round, cell.trial)
                            } else {
                                cell.log_tail.clone()
                            }
                        });
                    (format!("R{}-T{} dora.log", r.round, cell.trial), body)
                } else if let Some(r) = exp.rounds.last() {
                    let body = r
                        .trials
                        .first()
                        .and_then(|t| t.log_path.as_deref())
                        .and_then(|p| fs::read_to_string(p).ok())
                        .map(|raw| {
                            let lines: Vec<&str> = raw.lines().collect();
                            let start = lines.len().saturating_sub(160);
                            lines[start..].join("\n")
                        })
                        .unwrap_or_else(|| "Select any matrix cell to view its dora.log".into());
                    (format!("R{} latest log", r.round), body)
                } else {
                    ("—".into(), "No execution logs yet.".into())
                }
            }
        };
        self.view
            .label(cx, ids!(det_code_meta))
            .set_text(cx, &code_meta);
        self.view
            .label(cx, ids!(det_code_text))
            .set_text(cx, &code_text);

        // Right Column: Failure Diagnosis & Single-Trial Inspector
        if let Some((r, cell)) = selected_cell {
            self.view.label(cx, ids!(det_diag_badge)).set_text(
                cx,
                &format!(
                    "R{}-T{} {}",
                    r.round,
                    cell.trial,
                    if cell.passed { "✓ PASS" } else { "✕ FAIL" }
                ),
            );
            let mut db = self.view.widget(cx, ids!(det_diag_badge));
            let dt = if cell.passed { 1.0 } else { 3.0 };
            script_apply_eval!(cx, db, { draw_text +: { light: #(light) tone: #(dt) } });
            let mut body = format!(
                "{} · {} {} ({:.1}s) · {} {:.1}s\n{} {} · {} {:.2}° · {} {}\n",
                cell.perturb_label,
                if zh { "步数" } else { "Steps" },
                cell.ticks,
                cell.sim_time_s,
                if zh { "耗时" } else { "Wall time" },
                cell.wall_time_s,
                if zh { "碰撞" } else { "Contacts" },
                cell.contacts_count,
                if zh { "峰值倾角" } else { "Peak tilt" },
                cell.peak_tilt_deg,
                if zh { "退出码" } else { "Exit code" },
                cell.dora_rc
            );
            if let Some(cat) = cell.failure_category {
                body.push_str(&format!(
                    "\n{} · {}\n",
                    if zh { "失败归因" } else { "Cause" },
                    cat.label(zh)
                ));
            }
            if !cell.failed_checks.is_empty() {
                body.push_str(if zh {
                    "\n未通过项：\n"
                } else {
                    "\nFailed checks\n"
                });
                for fc in &cell.failed_checks {
                    body.push_str(&format!("  ✕ {fc}\n"));
                }
            } else if cell.passed {
                body.push_str(if zh {
                    "\n✓ 该局全部裁判条件通过。\n"
                } else {
                    "\n✓ All checks passed.\n"
                });
            }
            if !cell.log_tail.is_empty() {
                let short_tail: String =
                    cell.log_tail.lines().take(6).collect::<Vec<_>>().join("\n");
                body.push_str(&format!(
                    "\n{}\n{short_tail}",
                    if zh { "日志摘录" } else { "Log excerpt" }
                ));
            }
            if let Some(ev) = r.evaluator.as_ref().or(exp.latest_evaluator.as_ref()) {
                let sc = ev.score.map(|n| format!(" ({n}/100)")).unwrap_or_default();
                body.push_str(&format!(
                    "\n\n{} [{}] · {}{sc}\n{}",
                    if zh { "独立验收官" } else { "Evaluator" },
                    ev.evaluator_agent,
                    ev.verdict,
                    ev.critique.chars().take(360).collect::<String>()
                ));
            }
            self.view.label(cx, ids!(det_diag_body)).set_text(cx, &body);
        } else {
            let diag_badge = format!(
                "{} {} / {} {}",
                exp.total_executed_trials,
                if zh { "局" } else { "trials" },
                exp.total_failed_trials,
                if zh { "失败" } else { "failed" }
            );
            self.view
                .label(cx, ids!(det_diag_badge))
                .set_text(cx, &diag_badge);
            let mut body = String::new();
            if let Some(top) = exp.top_failure {
                body.push_str(&format!(
                    "{} · {}\n",
                    if zh {
                        "首要失败瓶颈"
                    } else {
                        "Main failure"
                    },
                    top.label(zh)
                ));
                let advice = match (top,zh) {
                    (FailureCategory::PathBlocked,false) => "Clone the experiment and try a curriculum or higher reasoning effort to plan around obstacles.",
                    (FailureCategory::GraspOrManip,false) => "Reduce the perturbation or allow another round to refine the grasp and placement.",
                    (FailureCategory::SafetyCollisionOrTilt,false) => "Review the obstacles and allow more clearance.",
                    (FailureCategory::TimeoutOrRuntime,false) => "Check the simulator port, timeout and run log.",
                    (FailureCategory::OtherCheck,false) => "Select a failed trial to see its checks and log.",
                    (FailureCategory::PathBlocked,true) => {
                        "调优建议：在「实验定义」克隆此实验，提高推理深度至 High/XHigh 或开启课程式渐进扰动，引导 L2 编排优先推开阻挡物再放置目标。"
                    }
                    (FailureCategory::GraspOrManip,true) => {
                        "调优建议：降低单步扰动幅度或增加最大进化轮次（4→5），让外环 Agent 校准抓取接近姿态与放桌偏移。"
                    }
                    (FailureCategory::SafetyCollisionOrTilt,true) => {
                        "调优建议：检查场景障碍列表是否遗漏未动地面物体，适当提高推理深度让路径留出更大安全净空。"
                    }
                    (FailureCategory::TimeoutOrRuntime,true) => {
                        "调优建议：检查物理引擎端口状态与场景超时预算，并查看运行日志排查超时步骤。"
                    }
                    (FailureCategory::OtherCheck,true) => {
                        "调优建议：点击左侧矩阵中任意红色失败格，查看具体未通过的裁判谓词与日志。"
                    }
                };
                body.push_str(&format!("\n{advice}\n"));
            } else if matches!(
                exp.status,
                RsiExperimentStatus::Frozen | RsiExperimentStatus::Passed
            ) {
                body.push_str(if zh {
                    "✓ 已通过。可克隆实验并增加扰动强度。\n"
                } else {
                    "✓ Passed. Clone this experiment to try stronger perturbations.\n"
                });
            } else {
                body.push_str(if zh {"点击试验格查看扰动、失败项与日志，或展开 3D 预览。\n"} else {"Select a trial to see its perturbation, failed checks and logs, or expand the 3D preview.\n"});
            }
            if let Some(ev) = &exp.latest_evaluator {
                let sc = ev.score.map(|n| format!(" ({n}/100)")).unwrap_or_default();
                body.push_str(&format!(
                    "\n{} [{}] · {}{sc}\n{}\n",
                    if zh {
                        "独立只读验收官"
                    } else {
                        "Evaluator"
                    },
                    ev.evaluator_agent,
                    ev.verdict,
                    ev.critique.chars().take(360).collect::<String>()
                ));
            }
            if let Some(sg) = &exp.student_generalization {
                body.push_str(&format!(
                    "\n{} [{}] · {}/{} ({:.0}%) · {}\n",
                    if zh {
                        "学生泛化门禁"
                    } else {
                        "Student gate"
                    },
                    sg.student_runtime,
                    sg.passed_variants,
                    sg.total_variants,
                    sg.pass_rate * 100.0,
                    match (sg.offline_ready, zh) {
                        (true, true) => "✓ 脱网就绪",
                        (true, false) => "✓ Offline ready",
                        (false, true) => "⚠ 仍需优化",
                        (false, false) => "⚠ Needs work",
                    }
                ));
            }
            if !exp.plan_diff_lines.is_empty() {
                body.push_str(if zh {
                    "\n最近编排变更：\n"
                } else {
                    "\nLatest plan changes\n"
                });
                for l in exp.plan_diff_lines.iter().take(4) {
                    body.push_str(&format!("  {l}\n"));
                }
            }
            self.view.label(cx, ids!(det_diag_body)).set_text(cx, &body);
        }

        // Collapsible Compact 3D Spot-Check Window (strictly secondary!)
        self.view.button(cx, ids!(det_pip_toggle)).set_text(
            cx,
            match (self.pip_open, zh) {
                (true, true) => "收起 ▴",
                (true, false) => "Hide ▴",
                (false, true) => "展开 ▾",
                (false, false) => "Show ▾",
            },
        );
        self.view
            .widget(cx, ids!(det_pip_body))
            .set_visible(cx, self.pip_open);
        if self.pip_open {
            let rv = self.view.metal_replay_view(cx, ids!(det_replay_view));
            if let Some(slot_idx) = running_slot {
                let url = self.worker_pool.slots[slot_idx].arena_url.clone();
                self.ensure_live_pump(&url);
                let live_frame = self.live_frame_latest.lock().ok().and_then(|g| g.clone());
                if let Some(frame) = live_frame {
                    rv.clear_gpu_frames();
                    self.loaded_gpu_path = None;
                    rv.show_single_frame(cx, &frame, light);
                }
            } else {
                self.stop_live_pump();
                let desired_gpu = selected_cell
                    .and_then(|(_, t)| t.gpu_frames_path.clone())
                    .or_else(|| {
                        exp.rounds
                            .last()
                            .and_then(|r| r.trials.iter().find_map(|t| t.gpu_frames_path.clone()))
                    })
                    .or_else(|| {
                        self.catalog
                            .iter()
                            .find(|c| c.id == exp.primary_scenario_id)
                            .and_then(|c| c.frozen.as_ref())
                            .map(|f| f.skill_dir.join("gpu_frames.json"))
                            .filter(|p| p.is_file())
                    });
                if self.loaded_gpu_path != desired_gpu {
                    self.loaded_gpu_path = desired_gpu.clone();
                    rv.clear_gpu_frames();
                    if let Some(p) = desired_gpu.as_deref() {
                        let n = rv.reload_gpu_frames(p);
                        self.replay_cursor.reset(n);
                        if n > 0 {
                            self.replay_cursor.seek_index(n - 1);
                        }
                    }
                }
                if rv.has_gpu_frames() {
                    let fps = rv.fps().max(1);
                    self.replay_cursor
                        .advance(Instant::now(), (1000 / fps as u64).max(16));
                    let caption = format!(
                        "{} {}/{} · {} fps",
                        if zh { "帧" } else { "Frame" },
                        self.replay_cursor.index + 1,
                        rv.frame_count(),
                        fps
                    );
                    rv.sync_playback(cx, &self.replay_cursor, &caption, light);
                } else if let Some(sc) = self
                    .catalog
                    .iter()
                    .find(|c| c.id == exp.primary_scenario_id)
                {
                    if let Some(pf) =
                        run_gpu::preview_frame_from_scenario_json(&sc.scenario_path, &sc.id)
                    {
                        rv.show_single_frame(cx, &pf, light);
                    }
                }
            }
        } else {
            self.stop_live_pump();
        }
    }

    fn launch_spec(&mut self, cx: &mut Cx, spec: RsiExperimentSpec) {
        let zh = i18n::language() == i18n::Language::Chinese;
        let normalized = spec.normalized();
        let val = rsi_experiments::validate_spec(&normalized, &self.catalog, zh);
        if !val.ok {
            self.builder_feedback = val.errors.join(" · ");
            self.view.redraw(cx);
            return;
        }
        if let Err(e) = rsi_experiments::save_experiment_spec(&self.aisle_root(), &normalized) {
            self.builder_feedback = format!("Save spec failed: {e}");
            self.view.redraw(cx);
            return;
        }
        let arena_url = if self.primary_arena_url.is_empty() {
            "http://127.0.0.1:8766".to_owned()
        } else {
            self.primary_arena_url.clone()
        };
        let n = self.worker_pool.enqueue_experiment(
            &normalized,
            &self.catalog,
            &self.studio_root(),
            &self.aisle_root(),
            &arena_url,
            zh,
        );
        self.selected_exp_id = Some(normalized.id.clone());
        self.selected_matrix_cell = None;
        self.builder_feedback = if zh {
            format!("✓ 已保存并投递 {n} 个场景到并发 Worker 池")
        } else {
            format!("✓ Saved & dispatched {n} scenario(s) to worker pool")
        };
        self.view_mode = RsiViewMode::Detail;
        self.detail_tab = DetailSubTab::Log;
        self.reload_snapshot();
        self.view.redraw(cx);
    }

    /// Stops externally spawned `dora_skill_factory` CLI processes (and their full
    /// `dora run -> nano_dora_node` descendant trees), sends `/act/stop` to the arena,
    /// and marks matching live `*_rsi_status.json` files as `"stopped"` so the UI updates immediately.
    fn stop_external_workers(
        &self,
        exp_id: Option<&str>,
        scenario_id: Option<&str>,
        arena_url: Option<&str>,
    ) {
        let norm_arena = arena_url
            .map(|u| u.trim().trim_end_matches('/').to_owned())
            .filter(|u| !u.is_empty());
        let workspace = self.aisle_root().join("dora_skill_factory");
        let workspace_str = workspace.to_string_lossy().into_owned();
        // Only explicit external-job controls reach this path. Other workspaces
        // and unrelated processes on a shared simulation host are out of scope.
        let mut matched = false;
        if let Ok(out) = std::process::Command::new("ps")
            .args(["-axo", "pid=,command="])
            .output()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let Some((pid, cmd)) = line.trim().split_once(char::is_whitespace) else {
                    continue;
                };
                let Ok(pid) = pid.parse::<u32>() else {
                    continue;
                };
                let tokens: Vec<&str> = cmd.split_whitespace().collect();
                let Some(exe) = tokens.first() else {
                    continue;
                };
                if std::path::Path::new(exe)
                    .file_name()
                    .and_then(|s| s.to_str())
                    != Some("dora_skill_factory")
                {
                    continue;
                }
                let flag_val = |flag: &str| -> Option<&str> {
                    tokens
                        .windows(2)
                        .find(|w| w[0] == flag)
                        .map(|w| w[1])
                };
                let ws_ok = flag_val("--workspace-dir")
                    .is_some_and(|w| w.trim_end_matches('/') == workspace_str.trim_end_matches('/'));
                let arena_ok = norm_arena.as_ref().is_none_or(|url| {
                    flag_val("--arena")
                        .is_some_and(|a| a.trim_end_matches('/') == url.as_str())
                });
                if !ws_ok
                    || !arena_ok
                    || exp_id.is_some_and(|e| !tokens.iter().any(|&v| v == e))
                    || scenario_id.is_some_and(|s| !tokens.iter().any(|&v| v == s))
                {
                    continue;
                }
                crate::rsi_worker_pool::kill_process_tree(pid);
                matched = true;
            }
        }
        if let Some(url) = norm_arena.as_deref() {
            crate::rsi_worker_pool::send_arena_stop(url);
        }
        if !matched {
            return;
        }

        // Mark matching live `*_rsi_status.json` files as stopped so UI immediately clears `● 进化中`.
        let root = self.aisle_root().join("dora_skill_factory");
        let mut status_dirs = vec![root.clone(), root.join("runs")];
        let exps_dir = root.join("experiments");
        if let Ok(rd) = fs::read_dir(&exps_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    if let Some(eid) = exp_id {
                        if p.file_name().and_then(|s| s.to_str()) != Some(eid) {
                            continue;
                        }
                    }
                    status_dirs.push(p);
                }
            }
        }
        for dir in status_dirs {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            for ent in rd.flatten() {
                let p = ent.path();
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if !fname.ends_with("_rsi_status.json") {
                    continue;
                }
                if let Some(sid) = scenario_id {
                    if !fname.starts_with(sid) {
                        continue;
                    }
                }
                let Ok(raw) = fs::read_to_string(&p) else { continue };
                let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) else { continue };
                let ph = val["phase"].as_str().unwrap_or("");
                if !matches!(ph, "done" | "frozen" | "failed" | "stopped" | "error") {
                    val["phase"] = serde_json::Value::String("stopped".to_owned());
                    if let Ok(text) = serde_json::to_string_pretty(&val) {
                        let _ = fs::write(&p, text);
                    }
                }
            }
        }
    }

    fn handle_pane_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        let zh = i18n::language() == i18n::Language::Chinese;

        // Top 3-View Navigation
        if self.view.button(cx, ids!(nav_overview)).clicked(actions) {
            self.view_mode = RsiViewMode::Overview;
            self.view.redraw(cx);
        } else if self.view.button(cx, ids!(nav_builder)).clicked(actions) {
            self.ensure_draft_spec(zh);
            self.view_mode = RsiViewMode::Builder;
            self.view.redraw(cx);
        } else if self.view.button(cx, ids!(nav_detail)).clicked(actions) {
            self.view_mode = RsiViewMode::Detail;
            self.view.redraw(cx);
        } else if self.view.button(cx, ids!(rsi_refresh_btn)).clicked(actions) {
            self.reload_snapshot();
            self.view.redraw(cx);
        } else if self.view.button(cx, ids!(rsi_stop_all_btn)).clicked(actions) {
            self.worker_pool.stop_all();
            self.stop_external_workers(None, None, None);
            self.reload_snapshot();
            self.view.redraw(cx);
        } else if self.view.button(cx, ids!(rsi_new_btn)).clicked(actions) {
            let default_sc = self
                .selected_browser_scenario
                .as_ref()
                .map(|s| vec![s.id.clone()])
                .or_else(|| self.catalog.first().map(|s| vec![s.id.clone()]))
                .unwrap_or_default();
            let draft = RsiExperimentSpec::new_draft(default_sc, zh);
            self.load_spec_into_builder(cx, draft);
        }

        // Overview actions
        if self.view_mode == RsiViewMode::Overview {
            let slot_ids: [&[LiveId]; 4] = [
                ids!(w_slot_0),
                ids!(w_slot_1),
                ids!(w_slot_2),
                ids!(w_slot_3),
            ];
            for (i, sid) in slot_ids.iter().enumerate() {
                let card = self.view.view(cx, sid);
                if card.button(cx, ids!(slot_stop)).clicked(actions) {
                    if self.worker_pool.slots[i].is_busy() {
                        self.worker_pool.stop_slot(i);
                    } else if let Some(ext) = self.external_worker_for_idle_slot(i).cloned() {
                        self.stop_external_workers(
                            Some(&ext.experiment_id),
                            Some(&ext.scenario_id),
                            None,
                        );
                    }
                    self.reload_snapshot();
                    self.view.redraw(cx);
                    return;
                }
                if card.button(cx, ids!(slot_btn)).clicked(actions) {
                    if let Some(job) = self.worker_pool.slots[i].active.as_ref() {
                        self.selected_exp_id = Some(job.experiment_id.clone());
                        self.selected_matrix_cell = None;
                        self.view_mode = RsiViewMode::Detail;
                        self.detail_tab = DetailSubTab::Log;
                        self.view.redraw(cx);
                    } else if let Some(ext) = self.external_worker_for_idle_slot(i).cloned() {
                        self.selected_exp_id = Some(ext.experiment_id);
                        self.selected_matrix_cell = None;
                        self.view_mode = RsiViewMode::Detail;
                        self.detail_tab = DetailSubTab::PlanDiff;
                        self.view.redraw(cx);
                    } else {
                        let default_sc = self
                            .selected_browser_scenario
                            .as_ref()
                            .map(|s| vec![s.id.clone()])
                            .unwrap_or_default();
                        let draft = RsiExperimentSpec::new_draft(default_sc, zh);
                        self.load_spec_into_builder(cx, draft);
                    }
                    return;
                }
            }

            for (id, kind) in [
                (ids!(flt_all) as &[LiveId], ExpTableFilter::All),
                (ids!(flt_run), ExpTableFilter::Running),
                (ids!(flt_frozen), ExpTableFilter::Frozen),
                (ids!(flt_fail), ExpTableFilter::Failed),
                (ids!(flt_draft), ExpTableFilter::Draft),
            ] {
                if self.view.button(cx, id).clicked(actions) {
                    self.table_filter = kind;
                    self.rebuild_filtered_experiments();
                    self.view.redraw(cx);
                }
            }

            let list = self.view.portal_list(cx, ids!(exp_table_list));
            for (item_id, item) in list.items_with_actions(actions) {
                let Some(&exp_idx) = self.filtered_exp_indices.get(item_id) else {
                    continue;
                };
                let Some(exp) = self.snapshot.experiments.get(exp_idx).cloned() else {
                    continue;
                };
                if item.button(cx, ids!(e_clone)).clicked(actions) {
                    let cloned = exp.spec.clone_as_new_draft(zh);
                    self.load_spec_into_builder(cx, cloned);
                    return;
                }
                if item.button(cx, ids!(e_inspect)).clicked(actions) {
                    self.selected_exp_id = Some(exp.id.clone());
                    self.selected_matrix_cell = None;
                    self.view_mode = RsiViewMode::Detail;
                    self.view.redraw(cx);
                    return;
                }
                if item.button(cx, ids!(row_bg)).clicked(actions) {
                    self.selected_exp_id = Some(exp.id.clone());
                    self.selected_matrix_cell = None;
                    self.view.redraw(cx);
                    return;
                }
            }
        }

        // Builder actions
        if self.view_mode == RsiViewMode::Builder {
            self.pull_builder_text_inputs(cx);
            let tpls = rsi_experiments::builtin_templates(zh);
            for (idx, id) in [
                ids!(bld_tpl_0) as &[LiveId],
                ids!(bld_tpl_1),
                ids!(bld_tpl_2),
            ]
            .iter()
            .enumerate()
            {
                if self.view.button(cx, id).clicked(actions) {
                    if let Some(tpl) = tpls.get(idx) {
                        let cur_scs = self
                            .draft_spec
                            .as_ref()
                            .map(|s| s.scenarios.clone())
                            .filter(|v| !v.is_empty())
                            .or_else(|| {
                                self.selected_browser_scenario
                                    .as_ref()
                                    .map(|s| vec![s.id.clone()])
                            })
                            .unwrap_or_default();
                        let mut next = tpl.clone_as_new_draft(zh);
                        next.scenarios = cur_scs;
                        next.name = format!("{} · {}", next.id.to_ascii_uppercase(), tpl.name);
                        self.load_spec_into_builder(cx, next);
                    }
                    return;
                }
            }

            if let Some(idx) = self
                .view
                .drop_down(cx, ids!(bld_clone_choice))
                .selected(actions)
            {
                if idx > 0 {
                    if let Some(exp) = self.snapshot.experiments.get(idx - 1).cloned() {
                        let cloned = exp.spec.clone_as_new_draft(zh);
                        self.load_spec_into_builder(cx, cloned);
                    }
                    self.view
                        .drop_down(cx, ids!(bld_clone_choice))
                        .set_selected_item(cx, 0);
                }
            }

            if self.view.button(cx, ids!(bld_add_sc_btn)).clicked(actions) {
                let idx = self
                    .view
                    .drop_down(cx, ids!(bld_add_sc_choice))
                    .selected_item();
                if let Some(sc) = self.catalog.get(idx).cloned() {
                    let s = self.ensure_draft_spec(zh);
                    if !s.scenarios.contains(&sc.id) {
                        s.scenarios.push(sc.id);
                    }
                    self.view.redraw(cx);
                }
            }
            if self.view.button(cx, ids!(bld_clear_sc_btn)).clicked(actions) {
                self.ensure_draft_spec(zh).scenarios.clear();
                self.view.redraw(cx);
            }

            if self.view.button(cx, ids!(bld_warm_btn)).clicked(actions) {
                self.ensure_draft_spec(zh).warm_start = true;
                self.view.redraw(cx);
            }
            if self.view.button(cx, ids!(bld_scratch_btn)).clicked(actions) {
                self.ensure_draft_spec(zh).warm_start = false;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_curriculum_btn))
                .clicked(actions)
            {
                let s = self.ensure_draft_spec(zh);
                s.curriculum = !s.curriculum;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_arp_probe_btn))
                .clicked(actions)
            {
                let s = self.ensure_draft_spec(zh);
                s.enable_arp_probe = !s.enable_arp_probe;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_substep_btn))
                .clicked(actions)
            {
                let s = self.ensure_draft_spec(zh);
                s.substep_fast_verify = !s.substep_fast_verify;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_student_gen_btn))
                .clicked(actions)
            {
                let s = self.ensure_draft_spec(zh);
                s.student_generalize = !s.student_generalize;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_early_stop_btn))
                .clicked(actions)
            {
                let s = self.ensure_draft_spec(zh);
                s.early_stop = !s.early_stop;
                self.view.redraw(cx);
            }
            if self.view.button(cx, ids!(bld_record_btn)).clicked(actions) {
                let s = self.ensure_draft_spec(zh);
                s.record_mp4 = !s.record_mp4;
                self.view.redraw(cx);
            }
            if self.view.button(cx, ids!(bld_freeze_btn)).clicked(actions) {
                let s = self.ensure_draft_spec(zh);
                s.auto_freeze = !s.auto_freeze;
                self.view.redraw(cx);
            }

            if let Some(i) = self.view.drop_down(cx, ids!(bld_arch)).selected(actions) {
                if let Some(&v) = ARCH_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).architecture = v.to_owned();
                }
            }
            if let Some(i) = self.view.drop_down(cx, ids!(bld_agent)).selected(actions) {
                if let Some(&v) = AGENT_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).outer_agent = v.to_owned();
                }
            }
            if let Some(i) = self.view.drop_down(cx, ids!(bld_effort)).selected(actions) {
                if let Some(&v) = EFFORT_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).reasoning_effort = v.to_owned();
                }
            }
            if let Some(i) = self.view.drop_down(cx, ids!(bld_distill)).selected(actions) {
                if let Some(&v) = DISTILL_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).distill_mode = v.to_owned();
                }
            }
            if let Some(i) = self.view.drop_down(cx, ids!(bld_perc)).selected(actions) {
                if let Some(&v) = PERC_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).perception_mode = v.to_owned();
                }
            }
            if let Some(i) = self.view.drop_down(cx, ids!(bld_target)).selected(actions) {
                if let Some(&v) = TARGET_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).execution_target = v.to_owned();
                }
            }
            if let Some(i) = self
                .view
                .drop_down(cx, ids!(bld_evaluator))
                .selected(actions)
            {
                if let Some(&v) = EVALUATOR_CHOICES.get(i) {
                    self.ensure_draft_spec(zh).gate_evaluator = v.to_owned();
                }
            }
            if let Some(i) = self
                .view
                .drop_down(cx, ids!(bld_max_workers))
                .selected(actions)
            {
                self.ensure_draft_spec(zh).max_workers = (i + 1).clamp(1, 4);
            }

            if self
                .view
                .button(cx, ids!(bld_prev_json_btn))
                .clicked(actions)
            {
                self.spec_preview_mode = SpecPreviewMode::Json;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_prev_cli_btn))
                .clicked(actions)
            {
                self.spec_preview_mode = SpecPreviewMode::Cli;
                self.view.redraw(cx);
            }
            if self
                .view
                .button(cx, ids!(bld_copy_cli_btn))
                .clicked(actions)
            {
                if let Some(spec) = self.draft_spec.as_ref() {
                    let text = match self.spec_preview_mode {
                        SpecPreviewMode::Json => {
                            serde_json::to_string_pretty(&spec.normalized()).unwrap_or_default()
                        }
                        SpecPreviewMode::Cli => spec.format_cli_preview(),
                    };
                    cx.copy_to_clipboard(&text);
                    self.builder_feedback = if zh {
                        "✓ 已复制到剪贴板".into()
                    } else {
                        "✓ Copied to clipboard".into()
                    };
                    self.view.redraw(cx);
                }
            }
            if self.view.button(cx, ids!(bld_save_draft)).clicked(actions) {
                if let Some(spec) = self.draft_spec.clone() {
                    match rsi_experiments::save_experiment_spec(&self.aisle_root(), &spec) {
                        Ok(p) => {
                            self.selected_exp_id = Some(spec.normalized().id);
                            self.builder_feedback = if zh {
                                format!("✓ 草稿已保存到 {}", p.file_name().and_then(|s| s.to_str()).unwrap_or("experiment_spec.json"))
                            } else {
                                format!("✓ Draft saved to {}", p.display())
                            };
                            self.reload_snapshot();
                        }
                        Err(e) => self.builder_feedback = format!("✕ {e}"),
                    }
                    self.view.redraw(cx);
                }
            }
            if self.view.button(cx, ids!(bld_save_tpl)).clicked(actions) {
                if let Some(spec) = self.draft_spec.clone() {
                    match rsi_experiments::save_template_spec(&self.aisle_root(), &spec) {
                        Ok(_) => {
                            self.builder_feedback = if zh {
                                "✓ 已存为可复用实验模板".into()
                            } else {
                                "✓ Saved as reusable template".into()
                            };
                            self.reload_snapshot();
                        }
                        Err(e) => self.builder_feedback = format!("✕ {e}"),
                    }
                    self.view.redraw(cx);
                }
            }
            if self.view.button(cx, ids!(bld_launch_btn)).clicked(actions) {
                if let Some(spec) = self.draft_spec.clone() {
                    self.launch_spec(cx, spec);
                }
            }
        }

        // Detail actions
        if self.view_mode == RsiViewMode::Detail {
            if self.view.button(cx, ids!(det_clone_btn)).clicked(actions)
                || self.view.button(cx, ids!(det_tune_clone)).clicked(actions)
            {
                if let Some(exp) = self.selected_experiment().cloned() {
                    let cloned = exp.spec.clone_as_new_draft(zh);
                    self.load_spec_into_builder(cx, cloned);
                }
                return;
            }
            if self
                .view
                .button(cx, ids!(det_open_sim_btn))
                .clicked(actions)
                || self
                    .view
                    .button(cx, ids!(det_pip_open_sim))
                    .clicked(actions)
            {
                if let Some(exp) = self.selected_experiment() {
                    self.pending_action = Some(DoraFactoryAction::OpenLiveSimulation(
                        exp.primary_scenario_id.clone(),
                    ));
                }
                return;
            }
            if self.view.button(cx, ids!(det_run_btn)).clicked(actions) {
                if let Some(exp) = self.selected_experiment().cloned() {
                    let mut spec = exp.spec;
                    if exp.is_legacy {
                        spec = spec.clone_as_new_draft(zh);
                        spec.name = format!("{} (续跑)", exp.name);
                    }
                    self.launch_spec(cx, spec);
                }
                return;
            }
            if self.view.button(cx, ids!(det_retest_btn)).clicked(actions) {
                if let Some(exp) = self.selected_experiment() {
                    if let Some(sc) = self
                        .catalog
                        .iter()
                        .find(|c| c.id == exp.primary_scenario_id)
                        .cloned()
                    {
                        let is_mujoco_skill = sc.is_mujoco();
                        let url = if is_mujoco_skill {
                            let u = crate::run_gpu::SimPhysicsEngine::MuJoCo.arena_url();
                            crate::run_gpu::ensure_mujoco_server_running(&u);
                            u
                        } else if self.primary_arena_url.is_empty() {
                            "http://127.0.0.1:8766".to_owned()
                        } else {
                            self.primary_arena_url.clone()
                        };
                        self.worker_pool.start_live_skill_on_primary(
                            &sc,
                            &self.studio_root(),
                            &self.aisle_root(),
                            &url,
                            zh,
                        );
                        self.detail_tab = DetailSubTab::Log;
                        self.reload_snapshot();
                        self.view.redraw(cx);
                    }
                }
                return;
            }
            if self.view.button(cx, ids!(det_stop_btn)).clicked(actions) {
                if let Some(exp) = self.selected_experiment().cloned() {
                    if let Some(idx) = self.worker_pool.slot_for_experiment(&exp.id) {
                        self.worker_pool.stop_slot(idx);
                    }
                    self.stop_external_workers(Some(&exp.id), None, None);
                    self.reload_snapshot();
                    self.view.redraw(cx);
                }
                return;
            }
            if self.view.button(cx, ids!(det_pip_toggle)).clicked(actions) {
                self.pip_open = !self.pip_open;
                self.view.redraw(cx);
            }
            for (id, tab) in [
                (ids!(det_tab_diff) as &[LiveId], DetailSubTab::PlanDiff),
                (ids!(det_tab_art), DetailSubTab::Artifacts),
                (ids!(det_tab_log), DetailSubTab::Log),
            ] {
                if self.view.button(cx, id).clicked(actions) {
                    self.detail_tab = tab;
                    self.view.redraw(cx);
                }
            }

            // Clickable Round × Trial Matrix cells
            let mlist = self.view.portal_list(cx, ids!(det_matrix_list));
            let cell_ids: [&[LiveId]; 5] = [
                ids!(m_t1),
                ids!(m_t2),
                ids!(m_t3),
                ids!(m_t4),
                ids!(m_t5),
            ];
            for (item_id, item) in mlist.items_with_actions(actions) {
                for (ti, cid) in cell_ids.iter().enumerate() {
                    if item.button(cx, cid).clicked(actions) {
                        self.selected_matrix_cell = Some((item_id, ti));
                        self.detail_tab = DetailSubTab::Log;
                        self.loaded_gpu_path = None;
                        self.view.redraw(cx);
                        return;
                    }
                }
            }

            if self.pip_open {
                match self
                    .view
                    .metal_replay_view(cx, ids!(det_replay_view))
                    .action(actions)
                {
                    MetalReplayAction::Scrubber(ReplayScrubberAction::Seek(v)) => {
                        self.replay_cursor.pause();
                        self.replay_cursor.seek_norm(v);
                    }
                    MetalReplayAction::Scrubber(ReplayScrubberAction::TogglePlay) => {
                        self.replay_cursor.toggle_play(Instant::now());
                    }
                    MetalReplayAction::Scrubber(ReplayScrubberAction::StepBack) => {
                        self.replay_cursor.step_back();
                    }
                    MetalReplayAction::Scrubber(ReplayScrubberAction::StepForward) => {
                        self.replay_cursor.step_forward();
                    }
                    MetalReplayAction::Scrubber(ReplayScrubberAction::CycleSpeed) => {
                        self.replay_cursor.cycle_speed(Instant::now());
                    }
                    MetalReplayAction::Scrubber(ReplayScrubberAction::ToggleLoop) => {
                        self.replay_cursor.toggle_loop();
                    }
                    _ => {}
                }
            }
        }
    }
}

impl DoraFactoryPaneRef {
    pub fn sync_with_context_and_catalog(
        &self,
        cx: &mut Cx,
        selected_sc: Option<DoraScenarioSummary>,
        catalog: &[DoraScenarioSummary],
        arena_url: &str,
    ) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.sync_with_context_and_catalog(cx, selected_sc, catalog, arena_url);
        }
    }

    pub fn poll_background(&self) -> bool {
        if let Some(mut inner) = self.borrow_mut() {
            let root = inner.studio_root();
            let aisle = inner.aisle_root();
            let fin = inner.worker_pool.poll(&root, &aisle);
            if fin {
                inner.reload_snapshot();
            }
            fin
        } else {
            false
        }
    }

    pub fn is_running(&self) -> bool {
        self.borrow()
            .is_some_and(|i| i.worker_pool.is_any_running())
    }

    pub fn active_worker_count(&self) -> usize {
        self.borrow()
            .map_or(0, |i| i.worker_pool.active_count())
    }

    pub fn running_arena_url(&self) -> Option<String> {
        self.borrow().and_then(|i| {
            i.worker_pool
                .slots
                .iter()
                .find(|s| s.is_busy())
                .map(|s| s.arena_url.clone())
        })
    }

    pub fn running_scenario_id(&self) -> Option<String> {
        self.borrow()
            .and_then(|i| i.worker_pool.primary_running_scenario_id())
    }

    pub fn running_label(&self) -> String {
        self.borrow()
            .map(|i| i.worker_pool.primary_running_label())
            .unwrap_or_default()
    }

    pub fn select_scenario_experiment(&self, cx: &mut Cx, scenario_id: &str) -> bool {
        if let Some(mut inner) = self.borrow_mut() {
            if inner.snapshot.experiments.is_empty() {
                inner.reload_snapshot();
            }
            if let Some(exp) = inner
                .snapshot
                .experiments
                .iter()
                .find(|e| e.primary_scenario_id == scenario_id)
            {
                inner.selected_exp_id = Some(exp.id.clone());
                inner.view.redraw(cx);
                return true;
            }
        }
        false
    }

    pub fn start_live_skill_run(
        &self,
        cx: &mut Cx,
        sc: &DoraScenarioSummary,
        arena_url: &str,
    ) {
        if let Some(mut inner) = self.borrow_mut() {
            let zh = i18n::language() == i18n::Language::Chinese;
            let root = inner.studio_root();
            let aisle = inner.aisle_root();
            inner
                .worker_pool
                .start_live_skill_on_primary(sc, &root, &aisle, arena_url, zh);
            inner.view.redraw(cx);
        }
    }

    pub fn launch_experiment_spec(
        &self,
        cx: &mut Cx,
        spec: RsiExperimentSpec,
        arena_url: &str,
    ) {
        if let Some(mut inner) = self.borrow_mut() {
            if !arena_url.trim().is_empty() {
                inner.primary_arena_url = arena_url.trim().to_owned();
            }
            if inner.catalog.is_empty() {
                let root = inner.studio_root();
                let aisle = inner.aisle_root();
                inner.catalog = dora_factory::list_unified_tasks_and_demos(&root, &aisle)
                    .unwrap_or_default();
            }
            inner.launch_spec(cx, spec);
        }
    }

    pub fn stop_active_job(&self) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.worker_pool.stop_all();
            inner.reload_snapshot();
        }
    }

    pub fn stop_active_or_external(&self, arena_url: &str) {
        if let Some(mut inner) = self.borrow_mut() {
            if inner.worker_pool.slots.iter().any(|s| s.is_busy())
                || !inner.worker_pool.queue.is_empty()
            {
                inner.worker_pool.stop_all();
            } else if !arena_url.trim().is_empty() {
                inner.stop_external_workers(None, None, Some(arena_url));
            }
            inner.reload_snapshot();
        }
    }

    pub fn set_status_note(&self, cx: &mut Cx, msg: String) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.builder_feedback = msg;
            inner.view.redraw(cx);
        }
    }

    pub fn action(&self, actions: &Actions) -> DoraFactoryAction {
        if let Some(item) = actions.find_widget_action(self.widget_uid()) {
            item.cast()
        } else {
            DoraFactoryAction::None
        }
    }
}

impl Widget for DoraFactoryPane {
    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        if !self.view.visible {
            return;
        }
        let uid = self.widget_uid();
        let actions = cx.capture_actions(|cx| self.view.handle_event(cx, event, scope));
        self.handle_pane_actions(cx, &actions);
        if let Some(act) = self.pending_action.take() {
            cx.widget_action(uid, act);
        }
        cx.extend_actions(actions);
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        let light = frame::light_mode();
        let zh = i18n::language() == i18n::Language::Chinese;
        while let Some(item) = self.view.draw_walk(cx, scope, walk).step() {
            if let Some(mut list) = item.as_portal_list().borrow_mut() {
                if item.widget_uid()
                    == self
                        .view
                        .portal_list(cx, ids!(exp_table_list))
                        .widget_uid()
                {
                    list.set_item_range(cx, 0, self.filtered_exp_indices.len());
                    while let Some(item_id) = list.next_visible_item(cx) {
                        let Some(&exp_idx) = self.filtered_exp_indices.get(item_id) else {
                            continue;
                        };
                        let Some(exp) = self.snapshot.experiments.get(exp_idx) else {
                            continue;
                        };
                        let view = list.item(cx, item_id, id!(ExpRow));
                        let sel = Some(&exp.id) == self.selected_exp_id.as_ref();
                        let on = if sel { 1.0 } else { 0.0 };
                        let mut bg = view.widget(cx, ids!(row_bg));
                        script_apply_eval!(cx, bg, { draw_bg +: { on: #(on) light: #(light) } });
                        view.label(cx, ids!(e_name)).set_text(cx, &exp.name);
                        let sub_txt = {
                            let base = format!(
                                "{}·{} · R{}/{} · ±{:.1}cm",
                                exp.spec.architecture.to_ascii_uppercase(),
                                exp.spec.outer_agent,
                                exp.rounds.len(),
                                exp.spec.max_rounds,
                                exp.spec.perturb_xy_m * 100.0
                            );
                            if let Some(top) = exp.top_failure {
                                format!("{base} · {}", top.short_chip(zh))
                            } else {
                                base
                            }
                        };
                        view.label(cx, ids!(e_sub)).set_text(cx, &sub_txt);
                        let pr = exp.best_pass_rate;
                        let pr_tone = if pr >= exp.spec.gate_ratio {
                            1.0
                        } else if exp.rounds.is_empty() {
                            0.0
                        } else {
                            3.0
                        };
                        view.label(cx, ids!(e_rate_lbl))
                            .set_text(cx, &format!("{:.0}%", pr * 100.0));
                        let mut rl = view.widget(cx, ids!(e_rate_lbl));
                        script_apply_eval!(cx, rl, { draw_text +: { light: #(light) tone: #(pr_tone) } });
                        let mut rb = view.widget(cx, ids!(e_rate_bar));
                        script_apply_eval!(cx, rb, { draw_bg +: { light: #(light) ratio: #(pr) tone: #(pr_tone) } });

                        let (st_txt, st_tone) = match exp.status {
                            RsiExperimentStatus::Running => {
                                (if zh { "● 进化中" } else { "● Live" }, 2.0)
                            }
                            RsiExperimentStatus::Frozen => {
                                (if zh { "✓ 冻结" } else { "✓ Frozen" }, 1.0)
                            }
                            RsiExperimentStatus::Passed => {
                                (if zh { "✓ 通过" } else { "✓ Pass" }, 1.0)
                            }
                            RsiExperimentStatus::Failed => {
                                (if zh { "✕ 待调" } else { "✕ Fail" }, 3.0)
                            }
                            RsiExperimentStatus::Draft => {
                                (if zh { "✎ 草稿" } else { "✎ Draft" }, 0.0)
                            }
                        };
                        view.label(cx, ids!(e_status)).set_text(cx, st_txt);
                        let mut stw = view.widget(cx, ids!(e_status));
                        script_apply_eval!(cx, stw, { draw_text +: { light: #(light) tone: #(st_tone) } });
                        view.button(cx, ids!(e_inspect))
                            .set_text(cx, if zh { "深潜" } else { "View" });
                        view.button(cx, ids!(e_clone))
                            .set_text(cx, if zh { "克隆" } else { "Clone" });
                        view.draw_all(cx, scope);
                    }
                } else if item.widget_uid()
                    == self
                        .view
                        .portal_list(cx, ids!(det_matrix_list))
                        .widget_uid()
                {
                    let rounds = self
                        .selected_experiment()
                        .map(|e| e.rounds.clone())
                        .unwrap_or_default();
                    list.set_item_range(cx, 0, rounds.len());
                    let cell_ids: [&[LiveId]; 5] = [
                        ids!(m_t1),
                        ids!(m_t2),
                        ids!(m_t3),
                        ids!(m_t4),
                        ids!(m_t5),
                    ];
                    while let Some(item_id) = list.next_visible_item(cx) {
                        let Some(r) = rounds.get(item_id) else {
                            continue;
                        };
                        let view = list.item(cx, item_id, id!(MatrixRow));
                        view.label(cx, ids!(m_round))
                            .set_text(cx, &format!("R{} {}", r.round, r.arch));
                        for (ti, cid) in cell_ids.iter().enumerate() {
                            let is_sel = self.selected_matrix_cell == Some((item_id, ti));
                            let on = if is_sel { 1.0 } else { 0.0 };
                            let (txt, tone) = if let Some(t) = r.trials.get(ti) {
                                if t.passed {
                                    (format!("✓{:.0}s", t.sim_time_s.max(1.0)), 1.0)
                                } else {
                                    let short = match t.failure_category {
                                        Some(FailureCategory::PathBlocked) => if zh { "路径" } else { "Path" },
                                        Some(FailureCategory::GraspOrManip) => if zh { "抓取" } else { "Manip" },
                                        Some(FailureCategory::SafetyCollisionOrTilt) => if zh { "碰撞" } else { "Safe" },
                                        Some(FailureCategory::TimeoutOrRuntime) => if zh { "超时" } else { "Time" },
                                        _ => if zh { "失败" } else { "Fail" },
                                    };
                                    (format!("✕{short}"), 3.0)
                                }
                            } else if ti < r.trials_requested {
                                (
                                    if r.early_stopped {
                                        if zh { "早停".into() } else { "Skip".into() }
                                    } else {
                                        "—".into()
                                    },
                                    0.0,
                                )
                            } else {
                                ("·".into(), 0.0)
                            };
                            let mut cb = view.widget(cx, cid);
                            cb.set_text(cx, &txt);
                            script_apply_eval!(cx, cb, {
                                draw_bg +: { on: #(on) tone: #(tone) light: #(light) }
                                draw_text +: { tone: #(tone) light: #(light) }
                            });
                        }
                        let pr_txt = format!(
                            "{}/{} {:.0}%",
                            r.passed_count,
                            r.trials_requested,
                            r.pass_rate * 100.0
                        );
                        let pr_tone = if r.gate_passed { 1.0 } else { 3.0 };
                        view.label(cx, ids!(m_pr)).set_text(cx, &pr_txt);
                        let mut prw = view.widget(cx, ids!(m_pr));
                        script_apply_eval!(cx, prw, { draw_text +: { light: #(light) tone: #(pr_tone) } });
                        view.draw_all(cx, scope);
                    }
                }
            }
        }
        DrawStep::done()
    }
}
