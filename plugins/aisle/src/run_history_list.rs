//! Scrollable, newest-first Run History sidebar for AISLE Evidence (`运行回放`).
//! Replaces the cramped bottom dropdown with an intuitive 2-line card list supporting
//! instant `含 3D / 通过 / 全部` filtering, real task titles, pass/fail badges, and 1-click selection.
use dorobot_studio_core::{
    i18n::{self, Language},
    ui::frame,
};
use dorobot_studio_plugin::*;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunFilter {
    #[default]
    With3D,
    Passed,
    All,
}

#[derive(Clone, Debug)]
pub struct RunHistoryEntry {
    pub orig_idx: usize,
    pub run_num: usize,
    pub path: PathBuf,
    pub title: String,
    pub meta: String,
    pub passed: Option<bool>,
    pub has_3d: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RunHistoryAction {
    #[default]
    None,
    Select(usize),
}

script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*
    mod.widgets.RunHistoryListBase = #(RunHistoryList::register_widget(vm))

    let FilterBtn = mod.widgets.ux.ToolButton {
        width: Fill height: 26 min_height: 26
        padding: Inset { left: 6 right: 6 top: 0 bottom: 0 }
        draw_text +: { text_style: mod.widgets.ux.TEXT_META{} }
    }

    let RunCardBtn = mod.widgets.ux.ToolButton {
        width: Fill height: 48 min_height: 48
        align: Align { x: 0.0 y: 0.5 }
        padding: Inset { left: 9 right: 8 top: 4 bottom: 4 }
        draw_text +: {
            max_lines: 2
            text_overflow: Ellipsis
            text_style: mod.widgets.ux.TEXT_META{}
        }
        draw_bg +: {
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 1.0, self.rect_size.x - 1.0, self.rect_size.y - 2.0, 5.0)
                let idle = mix(#x23252A, #xFFFFFF, self.light)
                let sel = mix(#x19334D, #xE8F1FD, self.light)
                let hov = mix(#x2C2F37, #xF2F6FC, self.light)
                let base = mix(idle, sel, self.on)
                let face = mix(base, hov, self.hover * (1.0 - self.on))
                let edge = mix(
                    mix(#x343842, #xE2E5EC, self.light),
                    mix(#x0A84FF, #x007AFF, self.light),
                    self.on
                )
                sdf.fill_keep(face)
                sdf.stroke(edge, 1.0)
                return sdf.result
            }
        }
    }

    mod.widgets.RunHistoryList = set_type_default() do mod.widgets.RunHistoryListBase {
        width: 268 height: Fill flow: Down spacing: 6
        padding: Inset { left: 10 right: 10 top: 10 bottom: 10 }
        show_bg: true
        draw_bg +: {
            light: mod.widgets.ux.LIGHT
            pixel: fn() {
                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                sdf.box(0.5, 0.5, self.rect_size.x - 1.0, self.rect_size.y - 1.0, 6.0)
                sdf.fill_keep(mix(#x1C1E23, #xFFFFFF, self.light))
                sdf.stroke(mix(#x30343D, #xE3E6EE, self.light), 1.0)
                return sdf.result
            }
        }
        View { width: Fill height: Fit flow: Right spacing: 6 align: Align { y: 0.5 }
            hist_title := Label {
                width: Fill height: Fit max_lines: 1 text_overflow: Ellipsis
                draw_text +: {
                    light: mod.widgets.ux.LIGHT
                    text_style: mod.widgets.ux.FONT_MEDIUM { font_size: 12.5 }
                    get_color: fn() { return mix(#xEEF1F6, #x1B2230, self.light) }
                }
                text: "Run History"
            }
            hist_count := Label {
                width: Fit height: Fit
                draw_text +: {
                    light: mod.widgets.ux.LIGHT
                    text_style: mod.widgets.ux.TEXT_META{}
                    get_color: fn() { return mix(#x9AA3B2, #x667085, self.light) }
                }
                text: ""
            }
        }
        View { width: Fill height: Fit flow: Right spacing: 4 align: Align { y: 0.5 }
            filter_3d := FilterBtn { text: "3D" }
            filter_passed := FilterBtn { text: "Passed" }
            filter_all := FilterBtn { text: "All" }
        }
        View { width: Fill height: Fill flow: Overlay
            hist_empty := Label {
                visible: false width: Fill height: Fit max_lines: 3
                draw_text +: {
                    light: mod.widgets.ux.LIGHT
                    text_style: mod.widgets.ux.TEXT_META{}
                    get_color: fn() { return mix(#x8E96A4, #x6B7280, self.light) }
                }
                text: "No matching runs"
            }
            hist_list := PortalList {
                width: Fill height: Fill
                RunRow := View {
                    width: Fill height: 52 flow: Right spacing: 7 align: Align { y: 0.5 }
                    padding: Inset { left: 2 right: 2 top: 2 bottom: 2 }
                    status_icon := View {
                        width: 18 height: 18
                        show_bg: true
                        draw_bg +: {
                            tone: instance(0.0)
                            light: mod.widgets.ux.LIGHT
                            pixel: fn() {
                                let sdf = Sdf2d.viewport(self.pos * self.rect_size)
                                let cx = self.rect_size.x * 0.5
                                let cy = self.rect_size.y * 0.5
                                let r = min(cx, cy) - 1.0
                                if self.tone > 1.5 {
                                    // FAIL: crisp red circle with white X
                                    sdf.circle(cx, cy, r)
                                    sdf.fill(mix(#xEF4444, #xDC2626, self.light))
                                    let d = r * 0.42
                                    sdf.move_to(cx - d, cy - d)
                                    sdf.line_to(cx + d, cy + d)
                                    sdf.move_to(cx + d, cy - d)
                                    sdf.line_to(cx - d, cy + d)
                                    sdf.stroke(#xFFFFFF, 1.7)
                                } else if self.tone > 0.5 {
                                    // PASS: crisp emerald circle with white checkmark
                                    sdf.circle(cx, cy, r)
                                    sdf.fill(mix(#x22C55E, #x16A34A, self.light))
                                    sdf.move_to(cx - r * 0.44, cy + r * 0.04)
                                    sdf.line_to(cx - r * 0.12, cy + r * 0.36)
                                    sdf.line_to(cx + r * 0.48, cy - r * 0.34)
                                    sdf.stroke(#xFFFFFF, 1.75)
                                } else {
                                    // NEUTRAL / RUN: subtle slate ring + center dot
                                    sdf.circle(cx, cy, r - 0.5)
                                    sdf.stroke(mix(#x6B7280, #x94A3B8, self.light), 1.4)
                                    sdf.circle(cx, cy, 2.3)
                                    sdf.fill(mix(#x9CA3AF, #x64748B, self.light))
                                }
                                return sdf.result
                            }
                        }
                    }
                    row_btn := RunCardBtn { width: Fill text: "" }
                }
            }
        }
    }
}

#[derive(Script, ScriptHook, Widget)]
pub struct RunHistoryList {
    #[deref]
    view: View,
    #[rust]
    entries: Vec<RunHistoryEntry>,
    #[rust]
    filtered: Vec<usize>,
    #[rust]
    filter: RunFilter,
    #[rust]
    selected_orig_idx: Option<usize>,
    #[rust]
    cache_key: (usize, Option<PathBuf>, u64),
}

fn clean_run_slug(dir: &Path) -> String {
    let raw = dir.file_name().and_then(|s| s.to_str()).unwrap_or("run");
    let rest = raw
        .split_once('-')
        .filter(|(head, r)| head.len() >= 10 && head.bytes().all(|b| b.is_ascii_digit()) && !r.is_empty())
        .map_or(raw, |(_, r)| r);
    let trimmed = rest
        .strip_prefix("Nano-dora-")
        .or_else(|| rest.strip_prefix("Nano-"))
        .or_else(|| rest.strip_prefix("G1-dora-"))
        .or_else(|| rest.strip_prefix("G1-"))
        .unwrap_or(rest);
    trimmed
        .strip_suffix("-run")
        .unwrap_or(trimmed)
        .replace('-', " ")
}

fn format_mtime_short(dir: &Path) -> String {
    let Ok(meta) = fs::metadata(dir) else {
        return String::new();
    };
    let Ok(modified) = meta.modified() else {
        return String::new();
    };
    let Ok(dur) = modified.duration_since(UNIX_EPOCH) else {
        return String::new();
    };
    let secs = dur.as_secs() as i64;
    // Simple UTC-free human HH:MM / MM-DD via `chrono`-free calendar math using local offset = 0 fallback?
    // Even simpler: compute relative age or exact calendar date in UTC, or format seconds safely.
    let now_secs = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(secs, |d| d.as_secs() as i64);
    let age = (now_secs - secs).max(0);
    let zh = i18n::language() == Language::Chinese;
    if age < 60 {
        if zh { "刚刚".into() } else { "just now".into() }
    } else if age < 3600 {
        let m = age / 60;
        if zh { format!("{m}分钟前") } else { format!("{m}m ago") }
    } else if age < 86_400 {
        let h = age / 3600;
        if zh { format!("{h}小时前") } else { format!("{h}h ago") }
    } else {
        let d = age / 86_400;
        if zh { format!("{d}天前") } else { format!("{d}d ago") }
    }
}

pub fn build_run_entry(orig_idx: usize, dir: &Path) -> RunHistoryEntry {
    let receipt: Value = fs::read(dir.join("result.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(Value::Null);
    let has_3d = dir.join("gpu_frames.json").is_file();
    let passed = receipt["passed"]
        .as_bool()
        .or_else(|| receipt["task_success"].as_bool());
    let title = receipt["scenario_title"]
        .as_str()
        .or_else(|| receipt["title"].as_str())
        .or_else(|| receipt["scenario_id"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| clean_run_slug(dir));
    let frames = receipt["gpu_frames"]
        .as_u64()
        .or_else(|| receipt["video_frames"].as_u64())
        .unwrap_or(0);
    let age = format_mtime_short(dir);
    let mut parts = vec![format!("#{}", orig_idx + 1)];
    if has_3d {
        if frames > 0 {
            parts.push(format!("3D·{frames}f"));
        } else {
            parts.push("3D".into());
        }
    }
    if !age.is_empty() {
        parts.push(age);
    }
    RunHistoryEntry {
        orig_idx,
        run_num: orig_idx + 1,
        path: dir.to_path_buf(),
        title,
        meta: parts.join(" · "),
        passed,
        has_3d,
    }
}

fn filter_indices(entries: &[RunHistoryEntry], filter: RunFilter) -> Vec<usize> {
    // `entries` is already newest-first.
    let mut out: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| match filter {
            RunFilter::With3D => e.has_3d,
            RunFilter::Passed => e.passed == Some(true),
            RunFilter::All => true,
        })
        .map(|(i, _)| i)
        .collect();
    if out.is_empty() && filter != RunFilter::All && !entries.is_empty() {
        // Never leave the user staring at an empty list if none match the default 3D filter.
        out = (0..entries.len()).collect();
    }
    out
}

impl RunHistoryList {
    fn rebuild_filtered(&mut self) {
        self.filtered = filter_indices(&self.entries, self.filter);
    }
}

impl Widget for RunHistoryList {
    fn handle_event(&mut self, cx: &mut Cx, event: &Event, scope: &mut Scope) {
        if !self.view.visible {
            return;
        }
        let uid = self.widget_uid();
        let actions = cx.capture_actions(|cx| self.view.handle_event(cx, event, scope));
        let mut filter_changed = false;
        if self.view.button(cx, ids!(filter_3d)).clicked(&actions) {
            self.filter = RunFilter::With3D;
            filter_changed = true;
        } else if self.view.button(cx, ids!(filter_passed)).clicked(&actions) {
            self.filter = RunFilter::Passed;
            filter_changed = true;
        } else if self.view.button(cx, ids!(filter_all)).clicked(&actions) {
            self.filter = RunFilter::All;
            filter_changed = true;
        }
        if filter_changed {
            self.rebuild_filtered();
            self.view.redraw(cx);
        }
        let list = self.view.portal_list(cx, ids!(hist_list));
        for (item_id, item) in list.items_with_actions(&actions) {
            if item.button(cx, ids!(row_btn)).clicked(&actions) {
                if let Some(&entry_idx) = self.filtered.get(item_id) {
                    if let Some(entry) = self.entries.get(entry_idx) {
                        self.selected_orig_idx = Some(entry.orig_idx);
                        cx.widget_action(uid, RunHistoryAction::Select(entry.orig_idx));
                        self.view.redraw(cx);
                    }
                }
            }
        }
        cx.extend_actions(actions);
    }

    fn draw_walk(&mut self, cx: &mut Cx2d, scope: &mut Scope, walk: Walk) -> DrawStep {
        let light = frame::light_mode();
        while let Some(item) = self.view.draw_walk(cx, scope, walk).step() {
            if let Some(mut list) = item.as_portal_list().borrow_mut() {
                list.set_item_range(cx, 0, self.filtered.len());
                while let Some(item_id) = list.next_visible_item(cx) {
                    let Some(&entry_idx) = self.filtered.get(item_id) else {
                        continue;
                    };
                    let Some(entry) = self.entries.get(entry_idx) else {
                        continue;
                    };
                    let row = list.item(cx, item_id, id!(RunRow));
                    let on = if self.selected_orig_idx == Some(entry.orig_idx) {
                        1.0
                    } else {
                        0.0
                    };
                    let label = format!("{}\n{}", entry.title, entry.meta);
                    let mut btn = row.widget(cx, ids!(row_btn));
                    btn.set_text(cx, &label);
                    script_apply_eval!(cx, btn, {
                        draw_bg +: { on: #(on) light: #(light) }
                        draw_text +: { on: #(on) light: #(light) }
                    });
                    let tone: f64 = match entry.passed {
                        Some(true) => 1.0,
                        Some(false) => 2.0,
                        None => 0.0,
                    };
                    let mut icon = row.widget(cx, ids!(status_icon));
                    script_apply_eval!(cx, icon, {
                        draw_bg +: { tone: #(tone) light: #(light) }
                    });
                    row.draw_all(cx, scope);
                }
            }
        }
        DrawStep::done()
    }
}

impl RunHistoryListRef {
    pub fn sync(
        &self,
        cx: &mut Cx,
        history: &[PathBuf],
        selected: Option<&PathBuf>,
        light: f64,
    ) {
        let Some(mut inner) = self.borrow_mut() else {
            return;
        };
        let zh = i18n::language() == Language::Chinese;
        let lang_rev = i18n::language_revision();
        let key = (history.len(), history.last().cloned(), lang_rev);
        if inner.cache_key != key {
            inner.cache_key = key;
            // Store newest-first so the most recent runs are immediately at the top!
            inner.entries = history
                .iter()
                .enumerate()
                .rev()
                .map(|(i, p)| build_run_entry(i, p))
                .collect();
            inner.rebuild_filtered();
        }
        inner.selected_orig_idx = selected.and_then(|sel| history.iter().position(|p| p == sel));
        // If user selected a run that isn't visible under current filter (e.g. via < / >), switch to All.
        if let Some(sel_idx) = inner.selected_orig_idx {
            let visible = inner
                .filtered
                .iter()
                .any(|&ei| inner.entries.get(ei).is_some_and(|e| e.orig_idx == sel_idx));
            if !visible && !inner.entries.is_empty() {
                inner.filter = RunFilter::All;
                inner.rebuild_filtered();
            }
        }
        let shown = inner.filtered.len();
        let total = inner.entries.len();
        inner
            .view
            .label(cx, ids!(hist_title))
            .set_text(cx, if zh { "运行记录" } else { "Run History" });
        inner
            .view
            .label(cx, ids!(hist_count))
            .set_text(cx, &format!("{shown} / {total}"));
        inner
            .view
            .button(cx, ids!(filter_3d))
            .set_text(cx, if zh { "含 3D" } else { "3D" });
        inner
            .view
            .button(cx, ids!(filter_passed))
            .set_text(cx, if zh { "通过" } else { "Passed" });
        inner
            .view
            .button(cx, ids!(filter_all))
            .set_text(cx, if zh { "全部" } else { "All" });
        let cur_filter = inner.filter;
        frame::sync_nav_button(cx, &inner.view.widget(cx, ids!(filter_3d)), cur_filter == RunFilter::With3D, light);
        frame::sync_nav_button(cx, &inner.view.widget(cx, ids!(filter_passed)), cur_filter == RunFilter::Passed, light);
        frame::sync_nav_button(cx, &inner.view.widget(cx, ids!(filter_all)), cur_filter == RunFilter::All, light);
        inner
            .view
            .widget(cx, ids!(hist_empty))
            .set_visible(cx, shown == 0);
        inner
            .view
            .label(cx, ids!(hist_empty))
            .set_text(cx, if zh { "暂无符合条件的运行记录" } else { "No matching runs" });
        for id in [ids!(hist_title) as &[LiveId], ids!(hist_count), ids!(hist_empty)] {
            let mut lbl = inner.view.widget(cx, id);
            script_apply_eval!(cx, lbl, { draw_text +: { light: #(light) } });
        }
        drop(inner);
        let mut root = self.0.clone();
        script_apply_eval!(cx, root, { draw_bg +: { light: #(light) } });
    }

    pub fn action(&self, actions: &Actions) -> RunHistoryAction {
        if let Some(item) = actions.find_widget_action(self.widget_uid()) {
            item.cast()
        } else {
            RunHistoryAction::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_3d_passed_and_all_newest_first() {
        let entries = vec![
            RunHistoryEntry {
                orig_idx: 2,
                run_num: 3,
                path: PathBuf::from("/tmp/3"),
                title: "Plastic Drawer".into(),
                meta: "#3 · 3D".into(),
                passed: Some(true),
                has_3d: true,
            },
            RunHistoryEntry {
                orig_idx: 1,
                run_num: 2,
                path: PathBuf::from("/tmp/2"),
                title: "Failed 3D".into(),
                meta: "#2 · 3D".into(),
                passed: Some(false),
                has_3d: true,
            },
            RunHistoryEntry {
                orig_idx: 0,
                run_num: 1,
                path: PathBuf::from("/tmp/1"),
                title: "Legacy Test".into(),
                meta: "#1".into(),
                passed: Some(true),
                has_3d: false,
            },
        ];
        assert_eq!(filter_indices(&entries, RunFilter::With3D), vec![0, 1]);
        assert_eq!(filter_indices(&entries, RunFilter::Passed), vec![0, 2]);
        assert_eq!(filter_indices(&entries, RunFilter::All), vec![0, 1, 2]);
    }

    #[test]
    fn clean_run_slug_strips_timestamp_and_boilerplate() {
        assert_eq!(
            clean_run_slug(Path::new(
                "/tmp/1798424893911196000-Nano-dora-tidybot-open-plastic-drawer-cubes-run"
            )),
            "tidybot open plastic drawer cubes"
        );
    }
}
