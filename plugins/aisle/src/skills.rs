//! Unified Skill Registry UI on the Task page:
//! Browse, filter, pin & prepare frozen Dora 1.1.0 skills, installed SPEC/Octos packages,
//! or compiled-in Nexus3D baselines — or jump directly to Auto-RSI Skill Factory to evolve one.
use super::*;
use dorobot_studio_core::api::skill_registry::{
    self, RegistryCatalog, SkillEntry, SkillExecution, SkillKind,
};
use dorobot_studio_core::i18n;
use dorobot_studio_core::runtime;
use dorobot_studio_core::studio_state;
use dorobot_studio_core::ui::frame;
use serde_json::Value;
use std::sync::mpsc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SkillFilter {
    #[default]
    VerifiedExamples,
    AllExamples,
    DeveloperAssets,
}

impl SkillFilter {
    fn is_developer(self) -> bool {
        self == Self::DeveloperAssets
    }

    fn matches(self, entry: &SkillEntry) -> bool {
        match self {
            Self::VerifiedExamples => entry.is_verified_example(),
            Self::AllExamples => entry.kind == SkillKind::DoraFrozen,
            Self::DeveloperAssets => true,
        }
    }
}

struct CatalogReply {
    catalog: RegistryCatalog,
    prepare_after: bool,
}

#[derive(Default)]
pub(super) struct Skills {
    robot: Option<Robot>,
    catalog: RegistryCatalog,
    filter: SkillFilter,
    selected_id: Option<String>,
    lang_rev: u64,
    pending: Option<mpsc::Receiver<Result<CatalogReply, String>>>,
    error: String,
    dirty_dropdown: bool,
}

fn brief_locked(pkg: &Value, zh: bool) -> String {
    let kind = pkg["kind"].as_str().unwrap_or("");
    let id = pkg["scenario_id"]
        .as_str()
        .or_else(|| pkg["name"].as_str())
        .unwrap_or("");
    let raw_title = pkg["title"]
        .as_str()
        .or_else(|| pkg["name"].as_str())
        .unwrap_or("Local Policy");
    let title = skill_registry::friendly_scenario_title(id, raw_title, zh);
    if kind == "dora-frozen" {
        let gate_str = match (
            pkg["gate"]["passed_count"].as_u64(),
            pkg["gate"]["trials"].as_u64(),
        ) {
            (Some(p), Some(n)) if n > 0 => {
                if zh {
                    format!("✓ 已验证 ({p}/{n}) · ")
                } else {
                    format!("✓ Verified ({p}/{n}) · ")
                }
            }
            _ => String::new(),
        };
        format!("{gate_str}{title}")
    } else if kind == "builtin-baseline" {
        if zh {
            format!("基础模板 · {title}")
        } else {
            format!("Baseline · {title}")
        }
    } else {
        format!(
            "{} v{}",
            pkg["name"].as_str().unwrap_or(&title),
            pkg["version"].as_str().unwrap_or("1.0"),
        )
    }
}

impl Panel {
    fn filtered_skills(&self) -> Vec<&SkillEntry> {
        self.skills
            .catalog
            .entries
            .iter()
            .filter(|e| self.skills.filter.matches(e))
            .collect()
    }

    fn current_skill_entry(&self) -> Option<&SkillEntry> {
        let filtered = self.filtered_skills();
        if let Some(id) = self.skills.selected_id.as_deref() {
            if let Some(found) = filtered.iter().find(|e| e.id == id) {
                return Some(*found);
            }
        }
        None
    }

    fn sync_skill_dropdown(&mut self, cx: &mut Cx, zh: bool) {
        let filtered = self.filtered_skills();
        let dev_mode = self.skills.filter.is_developer();
        let placeholder = match (zh, dev_mode) {
            (true, false) => "选择一个示例项目查看效果或直接体验",
            (false, false) => "Choose an example project to preview or run",
            (true, true) => "开发者资产列表（Dora 冻结包 / SPEC / 基础自检）",
            (false, true) => "Developer assets (Dora / SPEC / Diagnostic baselines)",
        };
        let mut labels = Vec::with_capacity(filtered.len() + 1);
        labels.push(placeholder.to_owned());
        for entry in &filtered {
            labels.push(entry.human_dropdown_label(zh, dev_mode));
        }
        let sel_idx = self
            .skills
            .selected_id
            .as_deref()
            .and_then(|id| filtered.iter().position(|e| e.id == id))
            .map_or(0, |i| i + 1);
        let dd = self.root.drop_down(cx, ids!(skill_sources));
        dd.set_labels(cx, labels);
        dd.set_selected_item(cx, sel_idx);
        self.skills.dirty_dropdown = false;
    }

    fn catalog_operation(
        &mut self,
        robot: Robot,
        operation: &'static str,
        target: Option<(String, String)>,
    ) {
        let studio = runtime::root();
        let aisle_root = runtime::user_data().join("aisle");
        let state = aisle_root.join("spec-skills");
        let (tx, rx) = mpsc::channel();
        self.skills.pending = Some(rx);
        self.skills.error.clear();
        std::thread::spawn(move || {
            let result = match operation {
                "select" => target
                    .ok_or_else(|| "Missing skill selection".to_owned())
                    .and_then(|(id, sha)| {
                        skill_registry::select(
                            &studio,
                            &aisle_root,
                            &state,
                            robot.name(),
                            &id,
                            Some(&sha),
                        )
                        .map(|catalog| CatalogReply {
                            catalog,
                            prepare_after: true,
                        })
                        .map_err(|e| e.to_string())
                    }),
                "clear" => skill_registry::clear(&studio, &aisle_root, &state, robot.name())
                    .map(|catalog| CatalogReply {
                        catalog,
                        prepare_after: false,
                    })
                    .map_err(|e| e.to_string()),
                _ => skill_registry::discover(&studio, &aisle_root, &state, robot.name(), false)
                    .map(|catalog| CatalogReply {
                        catalog,
                        prepare_after: false,
                    })
                    .map_err(|e| e.to_string()),
            };
            let _ = tx.send(result);
            SignalToUI::set_ui_signal();
        });
    }

    pub(super) fn skill_sync(&mut self, cx: &mut Cx, w: &Workbench) {
        let zh = i18n::language() == i18n::Language::Chinese;
        let light = frame::light_mode();
        let open = self.root.widget(cx, ids!(skill_panel)).visible();
        let active = &w.plan["spec_skill"]["package"];
        self.root
            .widget(cx, ids!(skill_applied))
            .set_visible(cx, active.is_object());
        if active.is_object() {
            let prefix = if zh { "当前锁定策略 · " } else { "Active policy · " };
            self.label(
                cx,
                ids!(skill_applied),
                &format!("{prefix}{}", brief_locked(active, zh)),
            );
        }
        // Keep Task Policy page quick shortcuts human-friendly and jargon-free.
        self.root.button(cx, ids!(open_skill_library)).set_text(
            cx,
            if zh { "浏览示例项目…" } else { "Browse examples…" },
        );
        self.root.button(cx, ids!(open_skill_factory)).set_text(
            cx,
            if zh { "一键学习并验收 →" } else { "Learn & Verify →" },
        );
        self.root
            .button(cx, ids!(open_skill_factory))
            .set_enabled(cx, w.robot == Robot::Nano);

        if !open {
            return;
        }
        if self.skills.robot != Some(w.robot) {
            self.skills.robot = Some(w.robot);
            self.skills.selected_id = None;
            self.skills.catalog = RegistryCatalog::default();
            // On G1 (no Nano Dora demos), default to DeveloperAssets so baselines remain visible.
            self.skills.filter = if w.robot == Robot::Nano {
                SkillFilter::VerifiedExamples
            } else {
                SkillFilter::DeveloperAssets
            };
            self.skills.dirty_dropdown = true;
            self.catalog_operation(w.robot, "list", None);
        }
        let lang_rev = i18n::language_revision();
        if self.skills.lang_rev != lang_rev {
            self.skills.lang_rev = lang_rev;
            self.skills.dirty_dropdown = true;
        }

        // Count by user-facing bucket (hide empty SPEC technical pill completely!).
        let verified_n = self
            .skills
            .catalog
            .entries
            .iter()
            .filter(|e| e.is_verified_example())
            .count();
        let all_examples_n = self
            .skills
            .catalog
            .entries
            .iter()
            .filter(|e| e.kind == SkillKind::DoraFrozen)
            .count();
        let dev_n = self.skills.catalog.entries.len();

        self.root.button(cx, ids!(skill_filter_all)).set_text(
            cx,
            &if zh {
                format!("已验证示例 ({verified_n})")
            } else {
                format!("Verified ({verified_n})")
            },
        );
        self.root.button(cx, ids!(skill_filter_dora)).set_text(
            cx,
            &if zh {
                format!("全部示例与草稿 ({all_examples_n})")
            } else {
                format!("All examples ({all_examples_n})")
            },
        );
        self.root
            .widget(cx, ids!(skill_filter_spec))
            .set_visible(cx, false);
        self.root.button(cx, ids!(skill_filter_baseline)).set_text(
            cx,
            &if zh {
                format!("开发者资产 ({dev_n})")
            } else {
                format!("Developer assets ({dev_n})")
            },
        );
        for (id, active_filter) in [
            (
                ids!(skill_filter_all) as &[LiveId],
                self.skills.filter == SkillFilter::VerifiedExamples,
            ),
            (
                ids!(skill_filter_dora),
                self.skills.filter == SkillFilter::AllExamples,
            ),
            (
                ids!(skill_filter_baseline),
                self.skills.filter == SkillFilter::DeveloperAssets,
            ),
        ] {
            frame::sync_nav_button(cx, &self.root.widget(cx, id), active_filter, light);
        }

        let dev_mode = self.skills.filter.is_developer();
        self.root.button(cx, ids!(skill_use)).set_text(
            cx,
            if zh { "锁定并套用（高级）" } else { "Pin to task (Dev)" },
        );
        self.root.button(cx, ids!(skill_clear)).set_text(
            cx,
            if zh { "恢复默认策略" } else { "Restore default" },
        );
        self.root.button(cx, ids!(skill_evolve_rsi)).set_text(
            cx,
            if zh {
                "打开并体验此示例 →"
            } else {
                "Open & Run Example →"
            },
        );
        self.root.button(cx, ids!(skill_refresh)).set_text(
            cx,
            if zh { "刷新" } else { "Refresh" },
        );

        let reply = self
            .skills
            .pending
            .as_ref()
            .and_then(|rx| match rx.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(_) => Some(Err("Skill registry worker stopped".into())),
            });
        let mut trigger_prepare_pinned = false;
        if let Some(reply) = reply {
            self.skills.pending = None;
            match reply {
                Ok(rep) => {
                    self.skills.catalog = rep.catalog;
                    if let Some(sel) = &self.skills.catalog.selected {
                        self.skills.selected_id = Some(sel.id.clone());
                    } else if self
                        .skills
                        .selected_id
                        .as_deref()
                        .is_none_or(|id| !self.filtered_skills().iter().any(|e| e.id == id))
                    {
                        self.skills.selected_id =
                            self.filtered_skills().first().map(|e| e.id.clone());
                    }
                    self.skills.dirty_dropdown = true;
                    trigger_prepare_pinned = rep.prepare_after;
                }
                Err(e) => self.skills.error = e,
            }
        }
        // If current filter excludes `selected_id`, default to first item in active filter.
        if self
            .skills
            .selected_id
            .as_deref()
            .is_none_or(|id| !self.filtered_skills().iter().any(|e| e.id == id))
        {
            if let Some(first_id) = self.filtered_skills().first().map(|e| e.id.clone()) {
                self.skills.selected_id = Some(first_id);
                self.skills.dirty_dropdown = true;
            }
        }
        if self.skills.dirty_dropdown {
            self.sync_skill_dropdown(cx, zh);
        }

        let pending = self.skills.pending.is_some();
        let entry = self.current_skill_entry().cloned();
        let selected = self.skills.catalog.selected.clone();

        // Keep Learn & Verify handoff aligned with the highlighted example.
        studio_state::request_dora_factory_scenario(
            entry.as_ref().and_then(|e| e.dora_scenario_id()),
        );

        // Only show manual Pin/Clear buttons in Developer Mode (or if a pin is already active)
        // so regular users never accidentally apply another room's script to their current room!
        self.root
            .widget(cx, ids!(skill_use))
            .set_visible(cx, dev_mode);
        self.root
            .widget(cx, ids!(skill_clear))
            .set_visible(cx, dev_mode || selected.is_some());

        let info = entry
            .as_ref()
            .map(|e| {
                let mut lines = Vec::new();
                let title = e.friendly_title(zh);
                let summary = e.friendly_summary(zh);
                if dev_mode {
                    let tier_lbl = e.verification_tier.label(zh);
                    lines.push(format!("{title} · {tier_lbl} · {} · {}", e.robot, e.source));
                    if !summary.is_empty() {
                        lines.push(summary);
                    }
                    if let Some(g) = &e.gate {
                        let gate_part = match (g.passed_count, g.trials) {
                            (Some(p), Some(n)) if n > 0 => {
                                let pct = g.pass_rate.unwrap_or(p as f64 / n as f64) * 100.0;
                                if zh {
                                    format!("扰动验收 {p}/{n} ({pct:.0}%) · ")
                                } else {
                                    format!("Gate {p}/{n} ({pct:.0}%) · ")
                                }
                            }
                            _ => String::new(),
                        };
                        let tilt = g
                            .tilt_deg
                            .map(|t| format!("{t:.2}°"))
                            .unwrap_or_else(|| "-".into());
                        if zh {
                            lines.push(format!(
                                "{gate_part}仿真 {:.1}s ({} 步) · 碰撞 {} 次 · 最大倾角 {tilt}",
                                g.sim_time_s, g.ticks, g.contacts_count
                            ));
                        } else {
                            lines.push(format!(
                                "{gate_part}sim {:.1}s ({} ticks) · {} contacts · tilt {tilt}",
                                g.sim_time_s, g.ticks, g.contacts_count
                            ));
                        }
                    }
                    if let SkillExecution::Dora {
                        atomic_services,
                        crystallized_skills,
                        ..
                    } = &e.execution
                    {
                        if !crystallized_skills.is_empty() {
                            if zh {
                                lines.push(format!(
                                    "RSI 沉淀复用技能：{}",
                                    crystallized_skills.join(" · ")
                                ));
                            } else {
                                lines.push(format!(
                                    "Crystallized RSI skills: {}",
                                    crystallized_skills.join(" · ")
                                ));
                            }
                        }
                        if !atomic_services.is_empty() {
                            if zh {
                                lines.push(format!(
                                    "开发者参数：Dora 5 节点 ({}) · SHA-256 {}",
                                    atomic_services.join(" + "),
                                    e.short_sha()
                                ));
                            } else {
                                lines.push(format!(
                                    "Dev: Dora 5-node ({}) · SHA-256 {}",
                                    atomic_services.join(" + "),
                                    e.short_sha()
                                ));
                            }
                        }
                    } else if zh {
                        lines.push(format!(
                            "开发者参数：传感器 {} · 校验码 {}",
                            e.sensors.join(", "),
                            e.short_sha()
                        ));
                    } else {
                        lines.push(format!(
                            "Dev: sensors {} · SHA-256 {}",
                            e.sensors.join(", "),
                            e.short_sha()
                        ));
                    }
                } else {
                    // Clean user-facing card: what it does + real test reliability, zero jargon!
                    let status_badge = match (&e.verification_tier, &e.gate) {
                        (skill_registry::VerificationTier::GateVerified, Some(g))
                            if g.passed_count.is_some() && g.trials.is_some() =>
                        {
                            let p = g.passed_count.unwrap_or(0);
                            let n = g.trials.unwrap_or(0);
                            if zh {
                                format!("已通过 {p}/{n} 扰动验收 · 可直接体验")
                            } else {
                                format!("Verified {p}/{n} with perturbations · Ready")
                            }
                        }
                        (skill_registry::VerificationTier::SceneVerified, _) => {
                            if zh {
                                "单次场景验收通过 · 可查看演示与复测".into()
                            } else {
                                "Single-run verified · Ready to preview".into()
                            }
                        }
                        (skill_registry::VerificationTier::TrialDistilled, _) => {
                            if zh {
                                "待验收草稿 · 建议前往「自动学习与验收」补跑多轮测试".into()
                            } else {
                                "Draft · Run multi-trial verification in Learn & Verify".into()
                            }
                        }
                        _ => e.verification_tier.label(zh).to_owned(),
                    };
                    lines.push(format!("{title} · {status_badge}"));
                    if !summary.is_empty() {
                        lines.push(summary);
                    }
                    if let Some(g) = &e.gate {
                        let tilt = g
                            .tilt_deg
                            .map(|t| format!("{t:.2}°"))
                            .unwrap_or_else(|| "-".into());
                        if zh {
                            lines.push(format!(
                                "实测表现：0 外部依赖离线运行 · 障碍碰撞 {} 次 · 机身最大晃动 {tilt} · 仿真 {:.1} 秒",
                                g.contacts_count, g.sim_time_s
                            ));
                        } else {
                            lines.push(format!(
                                "Measured: offline 0-LLM · {} contacts · peak tilt {tilt} · {:.1}s sim",
                                g.contacts_count, g.sim_time_s
                            ));
                        }
                    }
                    if let SkillExecution::Dora {
                        crystallized_skills,
                        ..
                    } = &e.execution
                    {
                        if !crystallized_skills.is_empty() {
                            let labels: Vec<&str> = crystallized_skills
                                .iter()
                                .map(|id| match (id.as_str(), zh) {
                                    ("tidybot.nav.safe_corridor", true) => "安全绕障导航",
                                    ("tidybot.nav.safe_corridor", false) => "Safe Nav Corridor",
                                    ("tidybot.manip.visual_servo_grasp", true) => "视觉伺服抓取",
                                    ("tidybot.manip.visual_servo_grasp", false) => "Visual Servo Grasp",
                                    ("tidybot.manip.visual_dock_and_place", true) => "视觉对准轻放",
                                    ("tidybot.manip.visual_dock_and_place", false) => "Visual Dock & Place",
                                    ("tidybot.manip.visual_dock_and_toss", true) => "物理抛投入箱",
                                    ("tidybot.manip.visual_dock_and_toss", false) => "Ballistic Dock & Toss",
                                    ("tidybot.manip.visual_align_and_push", true) => "大箱视觉平推",
                                    ("tidybot.manip.visual_align_and_push", false) => "Visual Align & Push",
                                    ("tidybot.policy.personalized_sort_plan", true) => "个性化收纳规则引擎",
                                    ("tidybot.policy.personalized_sort_plan", false) => "Personalized Sort Plan",
                                    (other, _) => other,
                                })
                                .collect();
                            if zh {
                                lines.push(format!("沉淀复用技能：{}", labels.join(" + ")));
                            } else {
                                lines.push(format!("Reused RSI skills: {}", labels.join(" + ")));
                            }
                        }
                    }
                }
                lines.join("\n")
            })
            .unwrap_or_default();
        self.label(cx, ids!(skill_contract), &info);

        let errors = self.skills.catalog.errors.join("\n");
        let mut status = if pending {
            if zh {
                "正在加载示例项目与已验证策略…".into()
            } else {
                "Loading example projects & verified policies…".into()
            }
        } else if !self.skills.error.is_empty() {
            if zh {
                format!("提示：{}", self.skills.error)
            } else {
                format!("Notice: {}", self.skills.error)
            }
        } else if let Some(sel) = &selected {
            if zh {
                format!(
                    "当前任务已手动锁定策略：{}（如需恢复由当前房间自动生成，请点「恢复默认策略」）",
                    sel.human_dropdown_label(true, false)
                )
            } else {
                format!(
                    "Manually pinned policy: {} (click Restore default to synthesize for current room)",
                    sel.human_dropdown_label(false, false)
                )
            }
        } else if dev_mode {
            if zh {
                "开发者资产视图：可查看底层 Dora 节点、SPEC 包、基础自检模板与 SHA-256 校验码，或手动锁定到当前任务。".into()
            } else {
                "Developer view: inspect Dora services, SPEC packages, diagnostic baselines, and SHA-256 digests.".into()
            }
        } else if zh {
            "提示：每个示例都自带专属房间与验收标准，点右上角「打开并体验此示例 →」即可直接看 3D 回放或复测；为自己的房间学习新任务，请回到「任务策略」页。".into()
        } else {
            "Tip: Each example includes its own room & grading rules. Click Open & Run Example to watch 3D replay or re-test; author custom rooms on Task Policy.".into()
        };
        if !errors.is_empty() {
            status.push('\n');
            status.push_str(&errors);
        }
        self.label(cx, ids!(skill_status), &status);
        for (id, enabled) in [
            (
                ids!(skill_use) as &[LiveId],
                entry.as_ref().is_some_and(|e| e.verification_tier.is_pinnable()),
            ),
            (ids!(skill_clear), selected.is_some()),
            (
                ids!(skill_evolve_rsi),
                w.robot == Robot::Nano
                    && entry
                        .as_ref()
                        .is_some_and(|e| e.is_verified_example() && e.dora_scenario_id().is_some()),
            ),
            (ids!(skill_refresh), true),
        ] {
            self.root
                .button(cx, id)
                .set_enabled(cx, enabled && !pending && !w.busy());
        }
        let _ = trigger_prepare_pinned;
    }

    pub(super) fn skill_actions(
        &mut self,
        cx: &mut Cx,
        actions: &Actions,
        b: &mut dyn Backend,
    ) -> bool {
        let Some(w) = b.aisle() else {
            return false;
        };
        let robot = w.robot;
        if !self.root.widget(cx, ids!(skill_panel)).visible() || self.skills.pending.is_some() {
            return false;
        }
        for (id, filter) in [
            (
                ids!(skill_filter_all) as &[LiveId],
                SkillFilter::VerifiedExamples,
            ),
            (ids!(skill_filter_dora), SkillFilter::AllExamples),
            (ids!(skill_filter_baseline), SkillFilter::DeveloperAssets),
        ] {
            if self.root.button(cx, id).clicked(actions) {
                self.skills.filter = filter;
                self.skills.dirty_dropdown = true;
                return true;
            }
        }
        if let Some(i) = self
            .root
            .drop_down(cx, ids!(skill_sources))
            .selected(actions)
        {
            let filtered = self.filtered_skills();
            self.skills.selected_id = i
                .checked_sub(1)
                .and_then(|idx| filtered.get(idx))
                .map(|e| e.id.clone());
            return true;
        }
        if self.root.button(cx, ids!(skill_use)).clicked(actions) {
            if let Some(entry) = self.current_skill_entry().cloned() {
                // Synchronously persist the verified pin so `PreparePinnedSkill` locks it immediately!
                let studio = runtime::root();
                let aisle_root = runtime::user_data().join("aisle");
                let state = aisle_root.join("spec-skills");
                match skill_registry::select(
                    &studio,
                    &aisle_root,
                    &state,
                    robot.name(),
                    &entry.id,
                    Some(&entry.package_sha256),
                ) {
                    Ok(cat) => {
                        self.skills.catalog = cat;
                        self.skills.dirty_dropdown = true;
                        self.skills.error.clear();
                        b.dispatch(Intent::Aisle(Action::PreparePinnedSkill));
                    }
                    Err(e) => {
                        self.skills.error = e.to_string();
                    }
                }
            }
            return true;
        }
        if self.root.button(cx, ids!(skill_clear)).clicked(actions) {
            self.catalog_operation(robot, "clear", None);
            return true;
        }
        if self.root.button(cx, ids!(skill_refresh)).clicked(actions) {
            self.catalog_operation(robot, "list", None);
            return true;
        }
        false
    }
}
