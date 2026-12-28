//! Shared native Metal 3D replay viewport widget unifying:
//! 1. `5 证据` main Run replay (`evidence_panel.rs`)
//! 2. `5 证据` Experiment trial replay (`trial_evidence.rs`)
//! 3. `4 运行 → 技能工厂` live Arena + preview + frozen replay (`dora_factory.rs`)
//!
//! Centralizes dynamic G1/Nano URDF loading, neutral studio PBR lighting, 4 camera presets
//! (Operator 3/4, Top-down, Side, Robot Head) with camera-switch pose-cache invalidation,
//! unconditional per-sync `apply_live_scene_frame` so interactive mouse orbit preserves
//! architectural wall auto-culling, legacy RGB PNG fallback, and optional `ReplayScrubber`.

use crate::replay_scrubber::{ReplayCursor, ReplayScrubberAction, ReplayScrubberWidgetExt};
use crate::run_gpu::{self, LiveGpuState};
use dorobot_nexus_native::{LiveSceneFrame, SimViewWindow};
use dorobot_studio_core::{
    api::aisle::Robot,
    data::robot_model::RobotModelLoader,
    i18n,
    ui::frame,
    widgets::video_player::VideoPlayerWidgetExt,
};
use dorobot_studio_plugin::*;
use makepad_urdf_player::robot_view::RobotViewWidgetExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum MetalReplayAction {
    #[default]
    None,
    CameraChanged(SimViewWindow),
    Scrubber(ReplayScrubberAction),
}

/// Clamp a frame index into `0..len` safely (returns `None` when `len == 0`).
pub(crate) fn clamp_frame_index(index: usize, len: usize) -> Option<usize> {
    if len == 0 {
        None
    } else {
        Some(index.min(len - 1))
    }
}

/// Map camera preset button slot (`0..=3`) to `SimViewWindow`.
pub(crate) fn camera_window_for_slot(slot: u8) -> SimViewWindow {
    SimViewWindow::from_u8(slot)
}

/// Map a `SimViewWindow` to its canonical camera dropdown name (`operator`/`topdown`/`side`/`head`).
pub(crate) fn camera_name_for_window(win: SimViewWindow) -> &'static str {
    match win {
        SimViewWindow::Operator => "operator",
        SimViewWindow::TopDown => "topdown",
        SimViewWindow::SideProfile => "side",
        SimViewWindow::RobotHead => "head",
    }
}

/// Map a camera dropdown name (`topdown`/`side`/`head`/other) back to `SimViewWindow`.
pub(crate) fn window_for_camera_name(name: Option<&str>) -> SimViewWindow {
    match name {
        Some("topdown") => SimViewWindow::TopDown,
        Some("side") => SimViewWindow::SideProfile,
        Some("head") => SimViewWindow::RobotHead,
        _ => SimViewWindow::Operator,
    }
}

script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*
    mod.widgets.MetalReplayViewBase = #(MetalReplayView::register_widget(vm))
    mod.widgets.MetalReplayView = set_type_default() do mod.widgets.MetalReplayViewBase {
        width: Fill height: Fill flow: Down spacing: 6
        cam_bar := View {
            visible: false
            width: Fill height: Fit flow: Right spacing: 6 align: Align { y: 0.5 }
            cam_0 := mod.widgets.ux.ToolButton { height: 26 min_height: 26 text: "Operator 3/4" }
            cam_1 := mod.widgets.ux.ToolButton { height: 26 min_height: 26 text: "Top-down" }
            cam_2 := mod.widgets.ux.ToolButton { height: 26 min_height: 26 text: "Side" }
            cam_3 := mod.widgets.ux.ToolButton { height: 26 min_height: 26 text: "Robot head" }
            orbit_hint := Label {
                width: Fill height: Fit max_lines: 1 text_overflow: Ellipsis
                draw_text +: { text_style: mod.widgets.ux.TEXT_META{} }
                text: ""
            }
        }
        viewport_wrap := View {
            width: Fill height: Fill flow: Overlay
            gpu_view := RobotView {
                visible: false
                width: Fill height: Fill
                keyboard_controls: false
                sky_zenith: #xC2CCD9
                sky_horizon: #xE0E6EE
                ground_color: #x8A8F99
                ground2_color: #x8A8F99
            }
            fallback_video := VideoPlayer {
                visible: false
                width: Fill height: Fill
            }
        }
        scrubber := ReplayScrubber { visible: false }
    }
}

#[derive(Script, ScriptHook, Widget)]
pub struct MetalReplayView {
    #[deref]
    view: View,
    /// When `true`, `sync_playback` and `sync_legacy_scrubber` may display the built-in `scrubber`.
    #[live(true)]
    show_scrubber: bool,
    /// When `true`, renders compact camera button labels (`3/4`, `Top`/`俯视`, `Side`/`侧视`, `Head`/`头部`).
    #[live(false)]
    compact_cam_labels: bool,
    /// When `true`, displays the camera preset toolbar in Metal 3D mode.
    #[live(true)]
    show_cam_bar: bool,
    #[rust]
    win_idx: u8,
    #[rust]
    gpu_model: RobotModelLoader,
    #[rust]
    gpu_loaded_robot: Option<Robot>,
    #[rust]
    gpu_state: LiveGpuState,
    #[rust]
    gpu_frames: Arc<Vec<LiveSceneFrame>>,
    #[rust]
    gpu_fps: u32,
    #[rust]
    gpu_source_path: Option<PathBuf>,
    #[rust]
    theme_rev: u64,
}

impl MetalReplayView {
    fn current_window(&self) -> SimViewWindow {
        SimViewWindow::from_u8(self.win_idx)
    }

    fn sync_theme_if_needed(&mut self, cx: &mut Cx, light: f64) {
        let rev = frame::theme_revision();
        if self.theme_rev == rev {
            return;
        }
        self.theme_rev = rev;
        for id in [
            ids!(cam_0) as &[LiveId],
            ids!(cam_1),
            ids!(cam_2),
            ids!(cam_3),
        ] {
            let mut w = self.view.widget(cx, id);
            script_apply_eval!(cx, w, {
                draw_bg +: { light: #(light) }
                draw_text +: { light: #(light) }
            });
        }
        let meta_col = if light > 0.5 {
            vec4(0.357, 0.384, 0.439, 1.0)
        } else {
            vec4(0.659, 0.690, 0.737, 1.0)
        };
        let mut hint_w = self.view.widget(cx, ids!(orbit_hint));
        script_apply_eval!(cx, hint_w, { draw_text +: { color: #(meta_col) } });
    }

    fn sync_cam_bar(&mut self, cx: &mut Cx, visible: bool, light: f64) {
        let bar_visible = visible && self.show_cam_bar;
        self.view.widget(cx, ids!(cam_bar)).set_visible(cx, bar_visible);
        if !bar_visible {
            return;
        }
        self.sync_theme_if_needed(cx, light);
        let zh = i18n::language() == i18n::Language::Chinese;
        let presets: [(&[LiveId], SimViewWindow, &str, &str); 4] = if self.compact_cam_labels {
            [
                (ids!(cam_0), SimViewWindow::Operator, "3/4", "3/4"),
                (ids!(cam_1), SimViewWindow::TopDown, "Top", "俯视"),
                (ids!(cam_2), SimViewWindow::SideProfile, "Side", "侧视"),
                (ids!(cam_3), SimViewWindow::RobotHead, "Head", "头部"),
            ]
        } else {
            [
                (ids!(cam_0), SimViewWindow::Operator, "Operator 3/4", "操作员 3/4"),
                (ids!(cam_1), SimViewWindow::TopDown, "Top-down", "俯视"),
                (ids!(cam_2), SimViewWindow::SideProfile, "Side", "侧视"),
                (ids!(cam_3), SimViewWindow::RobotHead, "Robot head", "头部相机"),
            ]
        };
        let active_win = self.current_window();
        for (id, w, en, cn) in presets {
            self.view.button(cx, id).set_text(cx, if zh { cn } else { en });
            frame::sync_nav_button(cx, &self.view.widget(cx, id), active_win == w, light);
        }
        let hint = if self.compact_cam_labels {
            if zh {
                "拖拽旋转 · 缩放"
            } else {
                "Drag orbit · zoom"
            }
        } else if zh {
            "Metal 3D · 拖拽旋转 / 滚轮缩放"
        } else {
            "Metal 3D · drag to orbit / scroll to zoom"
        };
        self.view.label(cx, ids!(orbit_hint)).set_text(cx, hint);
    }

    fn ensure_robot_model(&mut self, cx: &mut Cx, frame: &LiveSceneFrame) -> bool {
        let wanted = if frame.robot.eq_ignore_ascii_case("G1") {
            Robot::G1
        } else {
            Robot::Nano
        };
        let viewer_ref = self.view.robot_view(cx, ids!(gpu_view));
        if self.gpu_loaded_robot != Some(wanted) {
            let urdf = wanted.model();
            if let Some(dir) = urdf.parent() {
                if self.gpu_model.request(Some((urdf.clone(), dir.to_path_buf()))) {
                    viewer_ref.clear_robot(cx);
                    if let Some(mut viewer) = viewer_ref.borrow_mut() {
                        viewer.clear_external(cx);
                    }
                    self.gpu_loaded_robot = None;
                    self.gpu_state = LiveGpuState::default();
                }
            }
        }
        if let Some(Ok(model)) = self.gpu_model.take_ready() {
            if let Some(mut viewer) = viewer_ref.borrow_mut() {
                viewer.set_robot(cx, model);
                run_gpu::init_studio_light(cx, &mut viewer);
            }
            self.gpu_loaded_robot = Some(wanted);
            self.gpu_state.reset_pose_cache();
        }
        self.gpu_loaded_robot == Some(wanted)
    }

    fn render_gpu_frame(&mut self, cx: &mut Cx, frame: &LiveSceneFrame, light: f64) {
        self.sync_cam_bar(cx, true, light);
        self.view.widget(cx, ids!(fallback_video)).set_visible(cx, false);
        // The chart switches immediately, while a different robot's meshes
        // load asynchronously. Never draw the preceding room during that gap.
        let ready = self.ensure_robot_model(cx, frame);
        self.view.widget(cx, ids!(gpu_view)).set_visible(cx, ready);
        if !ready {
            let zh = i18n::language() == i18n::Language::Chinese;
            let status = match (self.gpu_model.loading(), zh) {
                (true, true) => "正在加载机器人模型…",
                (true, false) => "Loading robot model…",
                (false, true) => "机器人模型不可用",
                (false, false) => "Robot model unavailable",
            };
            self.view.label(cx, ids!(orbit_hint)).set_text(cx, status);
        } else {
            let win = self.current_window();
            let viewer_ref = self.view.robot_view(cx, ids!(gpu_view));
            if let Some(mut viewer) = viewer_ref.borrow_mut() {
                // Always invoke `apply_live_scene_frame` so `LiveGpuState` checks `eye_changed`
                // and updates architectural wall auto-culling when the operator orbits manually.
                run_gpu::apply_live_scene_frame(cx, &mut viewer, &mut self.gpu_state, frame, win);
            };
        }
    }
}

impl Widget for MetalReplayView {
    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        if !self.view.visible {
            return;
        }
        let uid = self.widget_uid();
        let actions = cx.capture_actions(|cx| self.view.handle_event(cx, event, scope));
        for (id, slot) in [
            (ids!(cam_0) as &[LiveId], 0u8),
            (ids!(cam_1), 1u8),
            (ids!(cam_2), 2u8),
            (ids!(cam_3), 3u8),
        ] {
            if self.view.button(cx, id).clicked(&actions) {
                let next_win = camera_window_for_slot(slot);
                self.win_idx = next_win as u8;
                self.gpu_state.reset_pose_cache();
                cx.widget_action(uid, MetalReplayAction::CameraChanged(next_win));
            }
        }
        if self.show_scrubber {
            let scrub_act = self.view.replay_scrubber(cx, ids!(scrubber)).action(&actions);
            if scrub_act != ReplayScrubberAction::None {
                cx.widget_action(uid, MetalReplayAction::Scrubber(scrub_act));
            }
        }
        cx.extend_actions(actions);
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        self.view.draw_walk(cx, scope, walk)
    }
}

impl MetalReplayViewRef {
    /// Replace in-memory GPU frames directly (e.g. from `TrialEvidence` clip loader).
    pub fn load_gpu_frames(&self, frames: Vec<LiveSceneFrame>, fps: u32) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.gpu_source_path = None;
            inner.gpu_frames = Arc::new(frames);
            inner.gpu_fps = fps;
            inner.gpu_state.reset_pose_cache();
        }
    }

    /// Share already-loaded GPU frames with a synchronized secondary viewport (O(1) `Arc::clone`,
    /// zero duplicate JSON parsing or frame buffer copies).
    pub fn share_gpu_frames_to(&self, target: &MetalReplayViewRef) {
        let Some((frames, fps, src)) = self
            .borrow()
            .map(|i| (Arc::clone(&i.gpu_frames), i.gpu_fps, i.gpu_source_path.clone()))
        else {
            return;
        };
        if let Some(mut dst) = target.borrow_mut() {
            dst.gpu_source_path = src;
            dst.gpu_frames = frames;
            dst.gpu_fps = fps;
            dst.gpu_state.reset_pose_cache();
        }
    }

    /// Force-reload `gpu_frames.json` from `path` (re-reads disk even if `path` matches).
    pub fn reload_gpu_frames(&self, path: &Path) -> usize {
        let Some(mut inner) = self.borrow_mut() else {
            return 0;
        };
        inner.gpu_source_path = Some(path.to_path_buf());
        inner.gpu_state.reset_pose_cache();
        match dorobot_nexus_native::load_gpu_replay_frames(path) {
            Ok((frames, fps)) => {
                inner.gpu_frames = Arc::new(frames);
                inner.gpu_fps = fps;
            }
            Err(_) => {
                inner.gpu_frames = Arc::new(Vec::new());
                inner.gpu_fps = 0;
            }
        }
        inner.gpu_frames.len()
    }

    /// Load `gpu_frames.json` from `path`, reusing cached frames when `path` is unchanged.
    pub fn load_gpu_frames_cached(&self, path: &Path) -> usize {
        let Some(mut inner) = self.borrow_mut() else {
            return 0;
        };
        if inner.gpu_source_path.as_deref() != Some(path) {
            inner.gpu_source_path = Some(path.to_path_buf());
            inner.gpu_state.reset_pose_cache();
            match dorobot_nexus_native::load_gpu_replay_frames(path) {
                Ok((frames, fps)) => {
                    inner.gpu_frames = Arc::new(frames);
                    inner.gpu_fps = fps;
                }
                Err(_) => {
                    inner.gpu_frames = Arc::new(Vec::new());
                    inner.gpu_fps = 0;
                }
            }
        }
        inner.gpu_frames.len()
    }

    /// Clear loaded GPU frames without touching legacy RGB texture.
    /// No-op when already empty so repeated sync ticks during single-frame preview
    /// or live ON AIR streaming never wipe the operator's zoom/orbit camera state.
    pub fn clear_gpu_frames(&self) {
        if let Some(mut inner) = self.borrow_mut() {
            if inner.gpu_source_path.is_none()
                && inner.gpu_frames.is_empty()
                && inner.gpu_fps == 0
            {
                return;
            }
            inner.gpu_source_path = None;
            inner.gpu_frames = Arc::new(Vec::new());
            inner.gpu_fps = 0;
            inner.gpu_state.reset_pose_cache();
        }
    }

    /// Explicitly reset cached camera/pose framing (e.g. when switching to a different scenario).
    pub fn reset_camera_cache(&self) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.gpu_state.reset_pose_cache();
        }
    }

    /// Display one live or preview `LiveSceneFrame` (hiding scrubber and legacy RGB player).
    pub fn show_single_frame(&self, cx: &mut Cx, frame: &LiveSceneFrame, light: f64) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.view.widget(cx, ids!(scrubber)).set_visible(cx, false);
            inner.render_gpu_frame(cx, frame, light);
        }
    }

    /// Show the camera toolbar in live mode while waiting for the first GPU frame to arrive.
    pub fn show_live_waiting(&self, cx: &mut Cx, light: f64) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.sync_cam_bar(cx, true, light);
            inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
            inner.view.widget(cx, ids!(fallback_video)).set_visible(cx, false);
            inner.view.widget(cx, ids!(scrubber)).set_visible(cx, false);
        }
    }

    /// Render the frame at `index` from `gpu_frames` when driven by an external scrubber
    /// (such as `AisleEvidence::run_scrubber` or `TrialEvidence::ev_scrub`).
    pub fn sync_external_index(&self, cx: &mut Cx, index: usize, light: f64) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.view.widget(cx, ids!(scrubber)).set_visible(cx, false);
            if let Some(idx) = clamp_frame_index(index, inner.gpu_frames.len()) {
                let frame = inner.gpu_frames[idx].clone();
                inner.render_gpu_frame(cx, &frame, light);
            } else {
                inner.sync_cam_bar(cx, false, light);
                inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
            }
        }
    }

    /// Render `gpu_frames[cursor.index]` and sync the built-in `ReplayScrubber` (used by `DoraFactoryPane`).
    pub fn sync_playback(&self, cx: &mut Cx, cursor: &ReplayCursor, caption: &str, light: f64) {
        if let Some(mut inner) = self.borrow_mut() {
            if let Some(idx) = clamp_frame_index(cursor.index, inner.gpu_frames.len()) {
                let frame = inner.gpu_frames[idx].clone();
                inner.render_gpu_frame(cx, &frame, light);
                let show_scrub = inner.show_scrubber && cursor.len > 0;
                inner.view.widget(cx, ids!(scrubber)).set_visible(cx, show_scrub);
                if show_scrub {
                    inner
                        .view
                        .replay_scrubber(cx, ids!(scrubber))
                        .sync(cx, cursor, caption);
                }
            } else {
                inner.sync_cam_bar(cx, false, light);
                inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
                inner.view.widget(cx, ids!(scrubber)).set_visible(cx, false);
            }
        }
    }

    /// Show legacy RGB fallback pixels (`VideoPlayer`) and hide the Metal 3D viewport & cam bar.
    pub fn set_legacy_rgb(&self, cx: &mut Cx, w: usize, h: usize, rgb: &[u8]) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.sync_cam_bar(cx, false, frame::light_mode());
            inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
            inner.view.widget(cx, ids!(fallback_video)).set_visible(cx, true);
            inner
                .view
                .video_player(cx, ids!(fallback_video))
                .set_frame(cx, w, h, rgb);
        }
    }

    /// Switch viewport into legacy RGB mode (hiding Metal 3D) and sync built-in scrubber.
    pub fn sync_legacy_mode(
        &self,
        cx: &mut Cx,
        cursor: &ReplayCursor,
        caption: &str,
        show_scrubber: bool,
    ) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.sync_cam_bar(cx, false, frame::light_mode());
            inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
            inner.view.widget(cx, ids!(fallback_video)).set_visible(cx, true);
            let vis = inner.show_scrubber && show_scrubber && cursor.len > 0;
            inner.view.widget(cx, ids!(scrubber)).set_visible(cx, vis);
            if vis {
                inner
                    .view
                    .replay_scrubber(cx, ids!(scrubber))
                    .sync(cx, cursor, caption);
            }
        }
    }

    /// Clear legacy RGB texture without changing GPU replay state.
    pub fn clear_legacy_rgb(&self, cx: &mut Cx) {
        if let Some(inner) = self.borrow() {
            inner.view.video_player(cx, ids!(fallback_video)).clear(cx);
        }
    }

    /// Hide both Metal 3D and legacy RGB views plus camera bar and scrubber.
    pub fn clear(&self, cx: &mut Cx) {
        if let Some(mut inner) = self.borrow_mut() {
            inner.sync_cam_bar(cx, false, frame::light_mode());
            inner.view.widget(cx, ids!(gpu_view)).set_visible(cx, false);
            inner.view.widget(cx, ids!(fallback_video)).set_visible(cx, false);
            inner.view.widget(cx, ids!(scrubber)).set_visible(cx, false);
            inner.view.video_player(cx, ids!(fallback_video)).clear(cx);
        }
    }

    pub fn set_window(&self, win: SimViewWindow) {
        if let Some(mut inner) = self.borrow_mut() {
            let idx = win as u8;
            if inner.win_idx != idx {
                inner.win_idx = idx;
                inner.gpu_state.reset_pose_cache();
            }
        }
    }

    pub fn window(&self) -> SimViewWindow {
        self.borrow()
            .map_or(SimViewWindow::Operator, |i| i.current_window())
    }

    pub fn frame_count(&self) -> usize {
        self.borrow().map_or(0, |i| i.gpu_frames.len())
    }

    pub fn fps(&self) -> u32 {
        self.borrow().map_or(0, |i| i.gpu_fps)
    }

    pub fn has_gpu_frames(&self) -> bool {
        self.frame_count() > 0
    }

    pub fn frame_step_at(&self, index: usize) -> Option<u64> {
        self.borrow()
            .and_then(|i| i.gpu_frames.get(index).map(|f| f.step as u64))
    }

    pub fn cadence_label(&self) -> String {
        self.borrow()
            .map(|i| i.gpu_state.cadence_label())
            .unwrap_or_default()
    }

    pub fn action(&self, actions: &Actions) -> MetalReplayAction {
        if let Some(item) = actions.find_widget_action(self.widget_uid()) {
            item.cast()
        } else {
            MetalReplayAction::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_frame_index_handles_empty_and_out_of_bounds() {
        assert_eq!(clamp_frame_index(0, 0), None);
        assert_eq!(clamp_frame_index(5, 0), None);
        assert_eq!(clamp_frame_index(0, 1), Some(0));
        assert_eq!(clamp_frame_index(9, 1), Some(0));
        assert_eq!(clamp_frame_index(3, 10), Some(3));
        assert_eq!(clamp_frame_index(10, 10), Some(9));
    }

    #[test]
    fn camera_window_slot_and_name_round_trip() {
        for (slot, expected, name) in [
            (0, SimViewWindow::Operator, "operator"),
            (1, SimViewWindow::TopDown, "topdown"),
            (2, SimViewWindow::SideProfile, "side"),
            (3, SimViewWindow::RobotHead, "head"),
        ] {
            let win = camera_window_for_slot(slot);
            assert_eq!(win, expected);
            assert_eq!(camera_name_for_window(win), name);
            assert_eq!(window_for_camera_name(Some(name)), win);
        }
        assert_eq!(window_for_camera_name(None), SimViewWindow::Operator);
        assert_eq!(window_for_camera_name(Some("unknown")), SimViewWindow::Operator);
    }
}
