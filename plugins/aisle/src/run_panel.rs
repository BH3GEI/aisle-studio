//! Run tab (local simulation, remote worker fleet, and Experiments mode) synchronization.
use super::*;

impl Panel {
    pub(crate) fn fleet(&mut self, cx: &mut Cx, w: &Workbench) {
        let caps = &w.fleet["capabilities"];
        let jobs = w.fleet["jobs"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let selected = &w.fleet["selected"];
        let observed = &w.worker_observation["job"];
        let job = if observed["id"].is_string() && observed["id"] == selected["id"] {
            observed
        } else {
            selected
        };
        let state = job["state"].as_str().unwrap_or("");
        let active = ["reserved", "running", "stopping"].contains(&state);
        let stream = selected["mode"] == "stream";
        let cap = if let Some(host) = caps["host"].as_str() {
            format!(
                "{} · {} · {}\n{} of {} slots occupied at refresh",
                w.fleet["node"].as_str().unwrap_or("local"),
                host,
                caps["backend"].as_str().unwrap_or("Nexus"),
                caps["active"].as_array().map_or(0, Vec::len),
                caps["slots"]
            )
        } else {
            "Connect to see available simulation slots.".into()
        };
        self.label(cx, ids!(capacity), &cap);
        let pos = jobs.iter().position(|j| j == &selected["id"]);
        let info = if let Some(i) = pos {
            let outcome = match job["result"]["task_success"].as_bool() {
                Some(true) => " · passed",
                Some(false) => " · failed",
                None => "",
            };
            let ticks = job["result"]["physics_ticks"]
                .as_u64()
                .or_else(|| job["result"]["steps"].as_u64())
                .or_else(|| job["progress"]["step"].as_u64())
                .unwrap_or(0);
            let mode = if stream {
                "foreground".to_owned()
            } else {
                let period = selected["observation_period_s"].as_f64().unwrap_or(1.0);
                let clock = if selected["observation_clock"] == "wall" {
                    "wall"
                } else {
                    "sim"
                };
                format!("background\nRGB every {period} s ({clock} time)")
            };
            format!(
                "{} of {} · {} · {}\n{} · {} physics steps{}",
                i + 1,
                jobs.len(),
                selected["robot"].as_str().unwrap_or("Robot"),
                mode,
                state,
                ticks,
                outcome
            )
        } else {
            "No jobs submitted to this worker.".into()
        };
        self.label(cx, ids!(job_detail), &info);
        self.root.button(cx, ids!(clock)).set_text(
            cx,
            if w.observation_clock.name() == "wall" {
                "Wall time"
            } else {
                "Sim time"
            },
        );
        self.root
            .button(cx, ids!(period))
            .set_text(cx, &format!("RGB / {} s", w.background_period_s));
        let frame = if stream {
            &w.worker_observation["frame"]
        } else {
            &w.fleet["sample"]
        };
        let directory = if stream {
            &w.worker_preview
        } else {
            &w.worker_sample
        };
        self.show_camera(cx, directory.as_ref(), true);
        self.camera_title(
            cx,
            if stream {
                "Foreground worker camera"
            } else if frame.is_object() {
                "Background RGB snapshot"
            } else {
                "Connect to a worker to stream live video or run a background job"
            },
            stream && active,
        );
        self.root
            .widget(cx, ids!(sample_job))
            .set_visible(cx, selected["mode"] == "observations");
        let compatible = w.prepared.is_some()
            && caps["robots"][w.robot.name()].is_string()
            && caps["robots"][w.robot.name()] == w.plan["model_hash"];
        for (button, enabled) in [
            (ids!(connect) as &[LiveId], true),
            (ids!(refresh), caps.is_object()),
            (ids!(clock), true),
            (ids!(period), true),
            (
                ids!(sample_job),
                selected["mode"] == "observations" && !state.is_empty(),
            ),
            (ids!(queue_stream), compatible),
            (ids!(queue_background), compatible),
            (ids!(older_job), pos.is_some_and(|i| i > 0)),
            (ids!(newer_job), pos.is_some_and(|i| i + 1 < jobs.len())),
            (ids!(cancel_job), active),
            (
                ids!(fetch_job),
                matches!(state, "completed" | "failed" | "cancelled"),
            ),
        ] {
            frame::set_button_enabled(cx, &self.root.widget(cx, button), enabled && !w.busy());
        }
    }

    pub(crate) fn run(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        bus: Option<&dorobot_studio_core::studio_state::StudioControlBus>,
    ) {
        // Follow a newly prepared controller on direct tab navigation too.
        // An explicit scenario or replay selection then wins until the next revision.
        if self.seen_prepared != w.prepared {
            self.seen_prepared.clone_from(&w.prepared);
            self.live_session_result_dir = None;
            if w.prepared.is_some() {
                self.prepared_run = true;
                self.user_pinned_replay = false;
                self.user_selected_browser_scenario = false;
                self.run_live_mode = true;
                self.sim_engine = run_gpu::SimPhysicsEngine::Nexus;
            }
        }
        if let Some(sub) = dorobot_studio_core::studio_state::take_pending_run_sub_mode() {
            match sub.as_str() {
                "prepared" => {
                    self.prepared_run = true;
                    self.dora_factory_open = false;
                    self.experiment_open = false;
                    self.run_live_mode = true;
                    self.user_pinned_replay = false;
                    self.user_selected_browser_scenario = false;
                    self.run_preview_key = None;
                    self.sim_engine = run_gpu::SimPhysicsEngine::Nexus;
                    self.live_gpu_state.reset_pose_cache();
                    self.live_gpu_aux_state.reset_pose_cache();
                }
                "dora" | "dora_factory" | "dora_mode" | "skill_factory" | "auto_rsi" => {
                    self.dora_factory_open = true;
                    self.experiment_open = false;
                }
                "batch" | "experiment" | "experiments" | "experiment_mode" => {
                    self.experiment_open = true;
                    self.dora_factory_open = false;
                }
                "live" | "sim" | "simulation" | "local" | "local_run" => {
                    self.experiment_open = false;
                    self.dora_factory_open = false;
                }
                _ => {}
            }
        }
        if let Some(dora_act) = dorobot_studio_core::studio_state::take_pending_dora_action() {
            let arena_url = self
                .root
                .scene_task_browser(cx, ids!(scene_browser))
                .arena_url(cx);
            self.prepared_run = false;
            match dora_act {
                dorobot_studio_core::studio_state::PendingDoraAction::RerunLiveSkill {
                    scenario_id,
                } => {
                    self.dora_factory_open = false;
                    self.experiment_open = false;
                    self.run_live_mode = true;
                    self.user_pinned_replay = false;
                    self.user_selected_browser_scenario = false;
                    let browser = self.root.scene_task_browser(cx, ids!(scene_browser));
                    browser.refresh_catalog(cx, Some(&scenario_id));
                    browser.select_by_id(cx, &scenario_id);
                    if let Some(sc) = browser.selected_scenario().filter(|sc| {
                        sc.id == scenario_id && sc.frozen.as_ref().is_some_and(|f| f.passed)
                    }) {
                        let arena_url = if sc.is_mujoco() {
                            self.sim_engine = run_gpu::SimPhysicsEngine::MuJoCo;
                            let u = self.sim_engine.arena_url();
                            run_gpu::ensure_mujoco_server_running(&u);
                            self.arena_bridge.set_arena_url(&u);
                            self.live_gpu_state.reset_pose_cache();
                            self.live_gpu_aux_state.reset_pose_cache();
                            u
                        } else {
                            self.sim_engine = run_gpu::SimPhysicsEngine::Nexus;
                            arena_url
                        };
                        self.root
                            .dora_factory_pane(cx, ids!(dora_factory_pane))
                            .start_live_skill_run(cx, &sc, &arena_url);
                    }
                }
                dorobot_studio_core::studio_state::PendingDoraAction::LaunchRsiExperiment {
                    spec,
                } => {
                    self.dora_factory_open = true;
                    self.experiment_open = false;
                    self.root
                        .dora_factory_pane(cx, ids!(dora_factory_pane))
                        .launch_experiment_spec(cx, spec, &arena_url);
                }
            }
        }
        let normal = !self.experiment_open && !self.dora_factory_open;
        self.root.widget(cx, ids!(normal_run)).set_visible(cx, normal);
        self.root.widget(cx, ids!(experiment_pane)).set_visible(cx, self.experiment_open);
        self.root.widget(cx, ids!(dora_factory_pane)).set_visible(cx, self.dora_factory_open);
        let lang = dorobot_studio_core::i18n::language();
        let zh_nav = lang == dorobot_studio_core::i18n::Language::Chinese;
        let zh = zh_nav;
        let light_nav = frame::light_mode();
        let light = light_nav;
        let lang_rev = dorobot_studio_core::i18n::language_revision();

        // One-shot cached ProjectTree load (scenes -> tasks -> runs), always fresh across all 3
        // Run sub-modes so the unified Scene+Task Browser shows accurate local + Dora run counts.
        let tree_key = (w.history.len(), w.selected.clone(), lang_rev);
        if self.project_tree_key != tree_key {
            let aisle_root = dorobot_studio_core::runtime::user_data().join("aisle");
            self.project_tree =
                dorobot_studio_core::api::project_tree::ProjectTree::load(&aisle_root, &w.history, zh);
            self.project_tree_key = tree_key;
        }

        // Drain background Dora job messages even when watching Live Simulation or Experiments.
        let dora_pane = self.root.dora_factory_pane(cx, ids!(dora_factory_pane));
        if !self.dora_factory_open && dora_pane.poll_background() {
            self.pending_dora_job_finished = true;
            self.root
                .scene_task_browser(cx, ids!(scene_browser))
                .refresh_catalog(cx, None);
        }
        let dora_running = dora_pane.is_running();
        if w.running_local_trial() {
            self.prepared_run = true;
        } else if dora_running || w.prepared.is_none() {
            self.prepared_run = false;
        }

        let arena_url = if self.sim_engine == run_gpu::SimPhysicsEngine::MuJoCo {
            self.sim_engine.arena_url()
        } else {
            self.root
                .scene_task_browser(cx, ids!(scene_browser))
                .arena_url(cx)
        };
        // Follow the same worker used for the LIVE job label. A change drops
        // frames cached for the old simulator, including replies in flight.
        let live_url = dora_pane
            .running_arena_url()
            .unwrap_or_else(|| arena_url.clone());
        self.arena_bridge.set_arena_url(&live_url);

        // Keep live Metal 3D arena polling active whenever not in remote workers, not in an
        // in-process trial, and not using DoraFactoryPane's own live frame pump.
        self.arena_bridge.set_enabled(
            !w.workers_open
                && !w.running_local_trial()
                && !self.prepared_run
                && !self.dora_factory_open
                && w.live_view.mode() != LiveViewMode::Off,
        );
        let arena_live_snap = (!w.workers_open && !w.running_local_trial() && !self.prepared_run)
            .then(|| self.arena_bridge.latest_snapshot())
            .flatten();
        let arena_advancing = arena_live_snap.as_ref().is_some_and(|s| {
            s.last_tick_changed
                .is_some_and(|ts| ts.elapsed() <= std::time::Duration::from_secs(4))
        });
        let is_on_air = w.running_local_trial() || dora_running || arena_advancing;
        let (on_air_scenario_id, on_air_label): (Option<String>, Option<String>) = if w
            .running_local_trial()
        {
            (
                w.plan["scenario_id"].as_str().map(str::to_owned),
                Some(
                    if zh {
                        "本地仿真运行中"
                    } else {
                        "Local Sim Running"
                    }
                    .into(),
                ),
            )
        } else if dora_running {
            let lbl = dora_pane.running_label();
            (
                dora_pane.running_scenario_id(),
                Some(if lbl.is_empty() {
                    if zh {
                        "自动学习 / 技能运行中"
                    } else {
                        "Skill Job Running"
                    }
                    .into()
                } else {
                    lbl
                }),
            )
        } else if arena_advancing {
            if let Some(snap) = arena_live_snap.as_ref() {
                let sid =
                    (!snap.meta.scenario_id.is_empty()).then(|| snap.meta.scenario_id.clone());
                let lbl =
                    if !snap.meta.scenario_id.is_empty() || !snap.meta.scenario_title.is_empty() {
                        dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                            &snap.meta.scenario_id,
                            &snap.meta.scenario_title,
                            zh,
                        )
                    } else if zh {
                        "实时物理仿真".into()
                    } else {
                        "Live Physics Arena".into()
                    };
                    (sid, Some(lbl))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        if is_on_air && (!self.was_on_air || (!self.user_pinned_replay && !self.user_selected_browser_scenario)) {
            if normal {
                self.run_live_mode = true;
                self.user_pinned_replay = false;
            }
        }
        self.was_on_air = is_on_air;

        let (active_live_task_key, live_breadcrumb) =
            self.project_tree
                .live_context_breadcrumb(w.robot.name(), &w.plan, zh);

        let in_replay_mode =
            !self.run_live_mode && !w.running_local_trial() && !w.workers_open && w.selected.is_some();

        // Show the left macOS Scene & Task Navigator ONLY in Simulation Manager (`normal`),
        // never in RSI Experiments, Batch Experiments, or Remote Worker view.
        let show_browser = normal && !w.workers_open;
        self.root
            .widget(cx, ids!(scene_browser))
            .set_visible(cx, show_browser);
        if show_browser {
            let active_workers = dora_pane.active_worker_count();
            self.root.scene_task_browser(cx, ids!(scene_browser)).sync(
                cx,
                &self.project_tree,
                active_live_task_key.as_deref(),
                is_on_air,
                on_air_scenario_id.as_deref(),
                w.selected.as_deref(),
                !in_replay_mode,
                active_workers,
                dora_running,
            );
            self.root
                .scene_task_browser(cx, ids!(scene_browser))
                .follow_prepared(
                    cx,
                    self.prepared_run && !in_replay_mode,
                    w.plan["scenario_id"].as_str(),
                );
        }
        let selected_sc = self
            .root
            .scene_task_browser(cx, ids!(scene_browser))
            .selected_scenario();
        let browser_collapsed = self
            .root
            .scene_task_browser(cx, ids!(scene_browser))
            .is_collapsed();
        let show_stage_toggle = show_browser && browser_collapsed;
        self.root
            .widget(cx, ids!(stage_sidebar_toggle))
            .set_visible(cx, show_stage_toggle);
        if show_stage_toggle {
            frame::sync_icon_button(
                cx,
                &self.root.widget(cx, ids!(stage_sidebar_toggle)),
                light_nav,
            );
        }

        self.root
            .button(cx, ids!(local_run))
            .set_text(cx, if zh_nav { "仿真管理" } else { "Sim Manager" });
        self.root
            .button(cx, ids!(dora_mode))
            .set_text(cx, if zh_nav { "自进化实验" } else { "RSI Experiments" });
        self.root
            .button(cx, ids!(experiment_mode))
            .set_text(cx, if zh_nav { "批量实验" } else { "Batch" });
        for (id, selected) in [
            (ids!(local_run) as &[LiveId], normal),
            (ids!(dora_mode), self.dora_factory_open),
            (ids!(experiment_mode), self.experiment_open),
        ] {
            controls::sync_ribbon_btn(cx, &self.root.widget(cx, id), selected, light_nav);
        }
        self.root.widget(cx, ids!(workers)).set_visible(cx, normal);
        self.root.widget(cx, ids!(dora_open_evidence)).set_visible(
            cx,
            !w.workers_open && (self.dora_factory_open || self.experiment_open || w.selected.is_some()),
        );
        self.root.button(cx, ids!(dora_open_evidence)).set_text(
            cx,
            if zh_nav { "导出与签核 →" } else { "Export & Sign-off →" },
        );
        controls::sync_ribbon_btn(
            cx,
            &self.root.widget(cx, ids!(dora_open_evidence)),
            false,
            light_nav,
        );
        self.root.button(cx, ids!(workers)).set_text(
            cx,
            if w.workers_open {
                if zh_nav { "返回本地仿真" } else { "Local simulation" }
            } else if zh_nav {
                "远程计算节点"
            } else {
                "Remote worker"
            },
        );
        controls::sync_ribbon_btn(cx, &self.root.widget(cx, ids!(workers)), w.workers_open, light_nav);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(workers)), !w.busy());
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(local_run)), true);
        self.label(
            cx,
            ids!(run_heading),
            if w.workers_open {
                if zh_nav { "远程计算节点" } else { "Remote worker" }
            } else {
                ""
            },
        );
        if self.dora_factory_open {
            self.label(
                cx,
                ids!(context_label),
                if zh_nav {
                    "自进化实验 · 并发数据看板"
                } else {
                    "RSI Experiments · Data Dashboard"
                },
            );
            let all_scs = self
                .root
                .scene_task_browser(cx, ids!(scene_browser))
                .all_scenarios();
            dora_pane.sync_with_context_and_catalog(cx, selected_sc, &all_scs, &arena_url);
            return;
        }
        if self.experiment_open {
            self.label(cx, ids!(context_label), "AISLE · Nexus   /   Experiments");
            self.root
                .experiment_pane(cx, ids!(experiment_pane))
                .update_with_scenario(cx, w, selected_sc.as_ref(), bus);
            return;
        }
        if w.workers_open && !self.workers_loaded {
            self.workers_loaded = true;
            self.worker_aliases = registered_worker_aliases().unwrap_or_else(|_| vec!["local".into()]);
            let drop = self.root.drop_down(cx, ids!(worker_choice));
            let active_node = w.fleet["node"].as_str().unwrap_or("local");
            let selected = self
                .worker_aliases
                .iter()
                .position(|a| a == active_node)
                .unwrap_or(0);
            drop.set_labels(cx, self.worker_aliases.clone());
            drop.set_selected_item(cx, selected);
            drop.set_disabled(cx, self.worker_aliases.len() <= 1);
        }

        // Keep live session completion tracking accurate so Live mode never borrows an unrelated
        // historical run's Passed/Failed badge or stale telemetry.
        if w.running_local_trial() {
            self.was_running_local = true;
            self.run_live_mode = true;
        } else if self.was_running_local {
            self.was_running_local = false;
            self.live_session_result_dir = w.selected.clone();
        }

        if in_replay_mode {
            self.root
                .widget(cx, ids!(live_skill_bar))
                .set_visible(cx, false);
            self.sync_run_replay_stage(cx, w, light, zh, is_on_air);
            return;
        }

        self.root
            .widget(cx, ids!(run_replay_wrap))
            .set_visible(cx, false);
        self.root
            .widget(cx, ids!(switch_to_live_btn))
            .set_visible(cx, false);
        self.root
            .widget(cx, ids!(run_rerun_btn))
            .set_visible(cx, false);

        let engine_idx = if self.sim_engine == run_gpu::SimPhysicsEngine::MuJoCo {
            1
        } else {
            0
        };
        let eng_dd = self.root.drop_down(cx, ids!(engine_choice));
        if eng_dd.selected_item() != engine_idx {
            eng_dd.set_selected_item(cx, engine_idx);
        }
        eng_dd.set_disabled(cx, is_on_air || w.busy());

        let selected_sc = selected_sc.filter(|_| !self.prepared_run);
        let is_active_studio_task = selected_sc.as_ref().is_none_or(|s| {
            s.source == dorobot_studio_core::api::dora_factory::ScenarioSource::ActiveStudioTask
        });
        let arena_matches_selected = arena_live_snap.as_ref().is_some_and(|snap| {
            selected_sc.as_ref().is_some_and(|sc| {
                !snap.meta.scenario_id.is_empty() && snap.meta.scenario_id == sc.id
            })
        });
        // Stay on the live external arena whenever it is connected and
        // the user has not explicitly picked a different scenario in the sidebar — never bounce
        // back to a static preview 4 seconds after a motion step pauses or finishes.
        let show_live_arena = arena_live_snap.is_some()
            && (!self.user_selected_browser_scenario || arena_matches_selected);
        let prefer_preview = !w.running_local_trial()
            && !show_live_arena
            && selected_sc.is_some();

        if self.prepared_run {
            if self.run_preview_key != w.prepared {
                self.run_preview_key = w.prepared.clone();
                self.run_preview_frame = run_gpu::prepared_frame(w).map(std::sync::Arc::new);
            }
        } else if let Some(sc) = selected_sc.as_ref() {
            if self.run_preview_key.as_ref() != Some(&sc.scenario_path) {
                self.run_preview_key = Some(sc.scenario_path.clone());
                self.run_preview_frame =
                    run_gpu::preview_frame_from_scenario_json(&sc.scenario_path, &sc.id)
                        .map(std::sync::Arc::new);
            }
        } else {
            self.run_preview_key = None;
            self.run_preview_frame = None;
        }
        let preview_frame = self.run_preview_frame.clone();
        let arena_live_frame = arena_live_snap
            .as_ref()
            .map(|s| std::sync::Arc::clone(&s.frame));

        let pinned = self.prepared_run && w.plan["kind"] == "dora-skill";
        let effective_breadcrumb = if pinned {
            let task = w.plan["title"]
                .as_str()
                .or_else(|| w.plan["task"].as_str())
                .unwrap_or(&w.task);
            format!("{} · {} · {}", w.robot.name(), task, w.nexus_arena)
        } else if self.prepared_run {
            format!(
                "{} · {}",
                w.robot.name(),
                w.plan["task"].as_str().unwrap_or(&w.task)
            )
        } else if !prefer_preview && arena_live_snap.is_some() {
            let snap = arena_live_snap.as_ref().unwrap();
            let meta = &snap.meta;
            let raw_title = if !meta.scenario_title.is_empty() {
                meta.scenario_title.as_str()
            } else {
                ""
            };
            let scene_task = if !meta.scenario_id.is_empty() || !raw_title.is_empty() {
                dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                    &meta.scenario_id,
                    raw_title,
                    zh,
                )
            } else if zh {
                format!("实时外部物理仿真（{live_url}）")
            } else {
                format!("Live External Arena ({live_url})")
            };
            let engine_badge = if meta.engine.to_ascii_lowercase().contains("mujoco") {
                "MuJoCo 3.11"
            } else {
                "Nexus 3D"
            };
            if meta.run_source.is_empty() {
                format!("{engine_badge} · Nano · {scene_task}")
            } else {
                format!("{engine_badge} · Nano · {scene_task} · {}", meta.run_source)
            }
        } else if let Some(sc) = selected_sc.as_ref() {
            let friendly = dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                &sc.id,
                &sc.title,
                zh,
            );
            format!("Nano · {friendly}")
        } else {
            live_breadcrumb.clone()
        };
        self.label(cx, ids!(run_context_label), &effective_breadcrumb);

        let needs_controller = is_active_studio_task
            && !w.workers_open
            && w.prepared.is_none()
            && !w.busy()
            && w.progress.is_null()
            && arena_live_frame.is_none()
            && preview_frame.is_none();
        self.root
            .widget(cx, ids!(fleet_controls))
            .set_visible(cx, w.workers_open);
        let quad_active = self.run_quad_mode && !w.workers_open;
        self.root
            .widget(cx, ids!(live_quad_aux_card))
            .set_visible(cx, quad_active);
        self.root
            .widget(cx, ids!(live_quad_bottom))
            .set_visible(cx, quad_active);
        self.root
            .widget(cx, ids!(live_compact_telemetry))
            .set_visible(cx, !quad_active && !w.workers_open);
        self.root
            .widget(cx, ids!(live_settings_bar))
            .set_visible(cx, self.live_settings_open && !w.workers_open);
        for id in [
            ids!(live_layout_single) as &[LiveId],
            ids!(live_layout_quad),
            ids!(live_window_choice),
            ids!(live_settings_btn),
        ] {
            self.root.widget(cx, id).set_visible(cx, !w.workers_open);
        }
        self.root.button(cx, ids!(live_layout_single)).set_text(
            cx,
            if zh { "单屏 3D" } else { "3D" },
        );
        self.root.button(cx, ids!(live_layout_quad)).set_text(
            cx,
            if zh { "⊞ 2×2" } else { "⊞ 2×2" },
        );
        self.root.button(cx, ids!(live_settings_btn)).set_text(
            cx,
            if zh { "刷新 ⚙" } else { "View ⚙" },
        );
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(live_layout_single)), !self.run_quad_mode, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(live_layout_quad)), self.run_quad_mode, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(live_settings_btn)), self.live_settings_open, light);
        if quad_active {
            self.label(
                cx,
                ids!(live_aux_title),
                if self.run_aux_cam_head {
                    if zh { "第二视角 · 头部相机" } else { "Secondary · Robot Head" }
                } else if zh {
                    "第二视角 · 俯视平面"
                } else {
                    "Secondary · Top-down"
                },
            );
            self.root.button(cx, ids!(live_aux_cam_top)).set_text(cx, if zh { "俯视" } else { "Top-down" });
            self.root.button(cx, ids!(live_aux_cam_head)).set_text(cx, if zh { "头部" } else { "Head" });
            frame::sync_nav_button(cx, &self.root.widget(cx, ids!(live_aux_cam_top)), !self.run_aux_cam_head, light);
            frame::sync_nav_button(cx, &self.root.widget(cx, ids!(live_aux_cam_head)), self.run_aux_cam_head, light);
            self.root.button(cx, ids!(quad_open_rsi_btn)).set_text(
                cx,
                if zh { "✦ 自进化调优 →" } else { "✦ Tune in RSI →" },
            );
        }
        if w.workers_open {
            self.root.widget(cx, ids!(sneak_btn)).set_visible(cx, false);
            self.root.widget(cx, ids!(live_off_hint)).set_visible(cx, false);
            self.root.widget(cx, ids!(live_gpu)).set_visible(cx, false);
            self.root.widget(cx, ids!(camera)).set_visible(cx, true);
        }
        self.root.widget(cx, ids!(row)).set_visible(cx, !needs_controller);
        self.root.widget(cx, ids!(empty_run)).set_visible(cx, needs_controller);
        self.root
            .widget(cx, ids!(sim_control_bar))
            .set_visible(cx, !needs_controller && !w.workers_open);
        // Keep `sim_control_bar` uncluttered so the active Scene+Task title never truncates to `...`.
        self.root.widget(cx, ids!(readiness)).set_visible(cx, false);
        if w.workers_open {
            self.fleet(cx, w);
            return;
        }
        let standing = w.progress["kind"] == "standing-inspection";
        let transfer = w.progress["kind"] == "table-transfer";
        let mobile = transfer || w.progress["kind"] == "visual-approach";

        if self.live_labels_lang_rev != lang_rev {
            self.live_labels_lang_rev = lang_rev;
            let mode_labels = if zh {
                vec!["实时视图".into(), "抽帧偷看".into(), "无头 (关闭)".into()]
            } else {
                vec![
                    "Live view".into(),
                    "Sneak view".into(),
                    "Headless (Off)".into(),
                ]
            };
            let win_labels = if zh {
                vec![
                    "操作员 3/4".into(),
                    "俯视图".into(),
                    "侧视图".into(),
                    "头部相机".into(),
                ]
            } else {
                vec![
                    "Operator 3/4".into(),
                    "Top-down".into(),
                    "Side profile".into(),
                    "Robot head".into(),
                ]
            };
            self.root
                .drop_down(cx, ids!(live_mode_choice))
                .set_labels(cx, mode_labels);
            self.root
                .drop_down(cx, ids!(live_window_choice))
                .set_labels(cx, win_labels);
        }

        let lv = &w.live_view;
        let mode = lv.mode();
        let win = lv.window();
        let basis = lv.cadence_basis();
        let mode_idx = match mode {
            LiveViewMode::Live => 0,
            LiveViewMode::Sneak => 1,
            LiveViewMode::Off => 2,
        };
        let win_idx = win as usize;
        let mode_dd = self.root.drop_down(cx, ids!(live_mode_choice));
        if mode_dd.selected_item() != mode_idx {
            mode_dd.set_selected_item(cx, mode_idx);
        }
        let win_dd = self.root.drop_down(cx, ids!(live_window_choice));
        if win_dd.selected_item() != win_idx {
            win_dd.set_selected_item(cx, win_idx);
        }
        win_dd.set_disabled(cx, mode == LiveViewMode::Off);
        self.root
            .widget(cx, ids!(sneak_btn))
            .set_visible(cx, mode == LiveViewMode::Sneak);
        self.root
            .button(cx, ids!(sneak_btn))
            .set_text(cx, if zh { "偷看一帧" } else { "Sneak peek" });
        self.root
            .button(cx, ids!(sneak_btn))
            .set_enabled(cx, mode == LiveViewMode::Sneak);

        // Cadence controls: choose between wall-clock FPS vs simulation physics-step stride.
        self.root
            .widget(cx, ids!(live_settings_lbl))
            .set_visible(cx, !quad_active);
        let basis_btn = self.root.button(cx, ids!(live_cadence_basis));
        basis_btn.set_text(
            cx,
            match (zh, basis) {
                (_, LiveCadenceBasis::Fps) if quad_active => "FPS",
                (true, LiveCadenceBasis::SimSteps) if quad_active => "步长",
                (false, LiveCadenceBasis::SimSteps) if quad_active => "Steps",
                (true, LiveCadenceBasis::Fps) => "按帧率 (FPS)",
                (true, LiveCadenceBasis::SimSteps) => "按仿真步长",
                (false, LiveCadenceBasis::Fps) => "By FPS",
                (false, LiveCadenceBasis::SimSteps) => "By sim steps",
            },
        );
        frame::set_button_enabled(
            cx,
            &self.root.widget(cx, ids!(live_cadence_basis)),
            mode == LiveViewMode::Live,
        );
        let rate_text = match basis {
            LiveCadenceBasis::Fps => format!("{} fps", lv.target_fps()),
            LiveCadenceBasis::SimSteps => {
                let s = lv.sim_step_stride();
                if zh {
                    format!("每 {s} 步")
                } else if quad_active {
                    if s == 1 {
                        "1 step".into()
                    } else {
                        format!("{s} steps")
                    }
                } else if s == 1 {
                    "Every step".into()
                } else {
                    format!("Every {s} steps")
                }
            }
        };
        self.root
            .button(cx, ids!(live_cadence_rate))
            .set_text(cx, &rate_text);
        frame::set_button_enabled(
            cx,
            &self.root.widget(cx, ids!(live_cadence_rate)),
            mode == LiveViewMode::Live,
        );

        self.label(
            cx,
            ids!(live_settings_lbl),
            if zh { "刷新策略:" } else { "Refresh:" },
        );
        // New-run recording toggle & FPS now sit beside top ▶ transport controls.
        self.root.button(cx, ids!(run_record_video)).set_text(
            cx,
            match (zh, w.record_video) {
                (true, true) => "● 录轨迹",
                (true, false) => "○ 不录轨迹",
                (false, true) => "● Record",
                (false, false) => "○ No trace",
            },
        );
        frame::sync_nav_button(
            cx,
            &self.root.widget(cx, ids!(run_record_video)),
            w.record_video,
            frame::light_mode(),
        );
        frame::set_button_enabled(
            cx,
            &self.root.widget(cx, ids!(run_record_video)),
            !w.busy(),
        );
        self.root
            .button(cx, ids!(run_record_fps))
            .set_text(cx, &format!("{} fps", w.record_video_fps));
        frame::set_button_enabled(
            cx,
            &self.root.widget(cx, ids!(run_record_fps)),
            w.record_video && !w.busy(),
        );

        let is_paused = w.is_run_paused();
        let camera_title_text = if mobile && w.progress["live_window"].is_null() {
            "Onboard head camera · RGB".to_owned()
        } else {
            let win_name = match (zh, win) {
                (true, SimViewWindow::Operator) => "操作员 3/4 视角",
                (true, SimViewWindow::TopDown) => "俯视平面视角",
                (true, SimViewWindow::SideProfile) => "侧面轮廓视角",
                (true, SimViewWindow::RobotHead) => "机器人头部相机",
                (false, _) => win.label(),
            };
            match mode {
                LiveViewMode::Off => {
                    if zh {
                        "无头仿真（实时画面已关闭）".into()
                    } else {
                        "Headless simulation (live view off)".into()
                    }
                }
                LiveViewMode::Sneak => {
                    if zh {
                        format!("抽帧偷看 · {win_name}")
                    } else {
                        format!("Sneak view · {win_name}")
                    }
                }
                LiveViewMode::Live => {
                    if zh {
                        format!("实时窗口 · {win_name} · {rate_text}")
                    } else {
                        format!("Live window · {win_name} · {rate_text}")
                    }
                }
            }
        };
        let camera_title_text = if is_paused {
            if zh {
                format!("已暂停 · {camera_title_text}")
            } else {
                format!("Paused · {camera_title_text}")
            }
        } else {
            camera_title_text
        };

        let mut using_arena_live = false;
        let mut live_frame_drawn: Option<std::sync::Arc<dorobot_nexus_native::LiveSceneFrame>> = None;
        if mode == LiveViewMode::Off {
            if self.frame.is_some() {
                self.root.video_player(cx, ids!(camera)).clear(cx);
                self.frame = None;
            }
            self.root.widget(cx, ids!(live_gpu)).set_visible(cx, false);
            self.root.widget(cx, ids!(camera)).set_visible(cx, false);
            self.root.widget(cx, ids!(live_off_hint)).set_visible(cx, true);
            self.label(
                cx,
                ids!(live_off_hint),
                if zh {
                    "实时视图已关闭 — 物理引擎以最高速度无头运行。可随时点击上方「刷新 ⚙」切换回实时视图。"
                } else {
                    "Live view is off — physics runs headless at maximum speed. Open View ⚙ above to re-enable."
                },
            );
            self.camera_title(cx, &camera_title_text, false);
        } else {
            self.root.widget(cx, ids!(camera)).set_visible(cx, false);
            self.root.widget(cx, ids!(live_gpu)).set_visible(cx, true);
            let aux_win = quad_active.then_some(if self.run_aux_cam_head {
                SimViewWindow::RobotHead
            } else {
                SimViewWindow::TopDown
            });
            let (has_preview, arena_active, drawn_frame) =
                self.sync_live_gpu(cx, w, win, aux_win, preview_frame.clone(), prefer_preview);
            using_arena_live = arena_active;
            live_frame_drawn = drawn_frame;
            let show_sneak_hint = mode == LiveViewMode::Sneak && !has_preview;
            self.root
                .widget(cx, ids!(live_off_hint))
                .set_visible(cx, show_sneak_hint);
            if show_sneak_hint {
                self.label(
                    cx,
                    ids!(live_off_hint),
                    if zh {
                        "抽帧偷看模式 — 仿真全速运行；点击上方“偷看一帧”按需截取当前仿真窗口画面。"
                    } else {
                        "Sneak view — simulation runs unpaced; click Sneak peek anytime to sample a live frame from the chosen window."
                    },
                );
            }
            let streaming = (w.running_local_trial() && !is_paused && mode == LiveViewMode::Live)
                || arena_active;
            if let Some(bus) = bus {
                let fps = if streaming && !arena_active {
                    self.live_gpu_state.measured_fps()
                } else {
                    None
                };
                bus.run
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .observe_viewport(fps);
            }
            let light = frame::light_mode();
            let label_col = if arena_active || streaming {
                if light > 0.5 {
                    vec4(0.082, 0.502, 0.239, 1.0)
                } else {
                    vec4(0.204, 0.827, 0.600, 1.0)
                }
            } else if light > 0.5 {
                vec4(0.431, 0.455, 0.502, 1.0)
            } else {
                vec4(0.659, 0.698, 0.757, 1.0)
            };
            let mut cam_lbl_w = self.root.widget(cx, ids!(camera_label));
            script_apply_eval!(cx, cam_lbl_w, { draw_text +: { color: #(label_col) } });
            if arena_active {
                let cadence = self.live_gpu_state.cadence_label();
                let fps_part = if cadence.contains("FPS") {
                    format!(" · {cadence}")
                } else {
                    String::new()
                };
                let eng_label = if self.sim_engine == run_gpu::SimPhysicsEngine::MuJoCo
                    || arena_live_snap
                        .as_ref()
                        .is_some_and(|s| s.meta.engine.to_ascii_lowercase().contains("mujoco"))
                {
                    if zh { "MuJoCo 3.11 物理引擎" } else { "MuJoCo 3.11 Physics" }
                } else if zh {
                    "Nexus 3D 物理引擎"
                } else {
                    "Nexus 3D Physics"
                };
                let title = if zh {
                    format!("● 实时 3D 视口 · {eng_label}{fps_part} · 可拖拽旋转/缩放")
                } else {
                    format!("● Live 3D Viewport · {eng_label}{fps_part} · drag to orbit")
                };
                self.label(cx, ids!(camera_label), &title);
            } else if streaming {
                let cadence = self.live_gpu_state.cadence_label();
                let hint = if zh { "可拖拽旋转/缩放" } else { "drag to orbit" };
                self.label(
                    cx,
                    ids!(camera_label),
                    &format!("{camera_title_text} · {cadence} · {hint}"),
                );
            } else {
                let hint = if zh { "可拖拽旋转/缩放" } else { "drag to orbit" };
                self.label(cx, ids!(camera_label), &format!("{camera_title_text} · {hint}"));
            }
        }
        // Only show local `w.progress` telemetry when a local run is actively running OR just
        // finished in this live session — never mix an old offline run's telemetry under a live
        // 3D viewport!
        let live_session_matched = self
            .live_session_result_dir
            .as_ref()
            .is_some_and(|d| w.selected.as_ref() == Some(d));
        let active_local_progress = w.running_local_trial() || live_session_matched;

        self.label(
            cx,
            ids!(measure_label),
            if using_arena_live && !active_local_progress {
                if zh {
                    if arena_advancing {
                        "● 实时外部仿真遥测（Dora / ARP 共享考场）"
                    } else {
                        "实时 3D 考场状态"
                    }
                } else if arena_advancing {
                    "● Live External Arena Telemetry (Dora / ARP)"
                } else {
                    "Live 3D Arena Status"
                }
            } else if active_local_progress && (pinned || mobile) {
                if zh { "当前仿真遥测" } else { "Live task telemetry" }
            } else if active_local_progress && standing {
                if zh { "平衡与关节遥测" } else { "Balance & joint telemetry" }
            } else if !is_active_studio_task && selected_sc.is_some() {
                if zh { "已选场景 · 任务预览" } else { "Selected Scene · Task Preview" }
            } else if zh {
                "运行台就绪状态"
            } else {
                "Live run readiness"
            },
        );
        let text = if pinned {
            let completed = live_session_matched
                && !w.running_local_trial()
                && w.evidence["scenario_id"] == w.plan["scenario_id"];
            let address = if completed {
                w.evidence["arena_url"].as_str().unwrap_or(&w.nexus_arena)
            } else {
                &w.nexus_arena
            };
            let detail = if completed {
                let ticks = w.evidence["steps"].as_u64().unwrap_or_default();
                let checks = w.evidence["checks"].as_array().map_or(0, Vec::len);
                if zh {
                    format!("{ticks} 步 · {checks} 项检查")
                } else {
                    format!("{ticks} ticks · {checks} checks")
                }
            } else if w.running_local_trial() {
                match w.progress["step"].as_u64() {
                    Some(tick) if zh => format!("{tick} 步"),
                    Some(tick) => format!("tick {tick}"),
                    None if zh => "正在载入场景…".into(),
                    None => "Loading scenario…".into(),
                }
            } else if preview_frame.is_none() {
                if zh {
                    "请重新准备场景"
                } else {
                    "Prepare the scenario again"
                }
                .into()
            } else {
                if zh {
                    "已固定技能"
                } else {
                    "Pinned skill"
                }
                .into()
            };
            format!("Dora · {address} · {detail}")
        } else if !using_arena_live && !active_local_progress && !is_active_studio_task {
            if let Some(sc) = selected_sc.as_ref() {
                let instr = sc.instruction.trim();
                let short_instr: String = instr.chars().take(90).collect();
                let skill_summary = match &sc.frozen {
                    Some(f) if f.passed => {
                        let arch = if f.architecture.contains("l2") { "L2" } else { "L1" };
                        let gate = match (f.gate_passed_count, f.gate_trials) {
                            (Some(p), Some(n)) => format!("{p}/{n}"),
                            _ => if zh { "通过" } else { "pass" }.into(),
                        };
                        if zh {
                            format!("已冻结 {arch} 技能 ({gate}) · 点上方「▶ 实时运行技能」实时执行")
                        } else {
                            format!("Frozen {arch} ({gate}) · Click ▶ Run skill live above")
                        }
                    }
                    Some(_) => if zh {
                        "存在草稿技能 · 点上方「自动学习与验收 →」完善与复测".into()
                    } else {
                        "Draft skill · Click Learn & Verify → above to refine".into()
                    },
                    None => if zh {
                        "尚未训练 · 点上方「✦ 自动学习此任务 →」自动编排验收".into()
                    } else {
                        "Untrained · Click ✦ Learn Task → above to train & verify".into()
                    },
                };
                if zh {
                    format!(
                        "{} 物体 · {} 目标 · {skill_summary}\n任务：{short_instr}",
                        sc.object_count,
                        sc.dynamic_objects.len(),
                    )
                } else {
                    format!(
                        "{} objs · {} targets · {skill_summary}\nTask: {short_instr}",
                        sc.object_count,
                        sc.dynamic_objects.len(),
                    )
                }
            } else {
                String::new()
            }
        } else if using_arena_live && !active_local_progress {
            if let Some(snap) = arena_live_snap.as_ref() {
                let af = &snap.frame;
                let meta = &snap.meta;
                let q = af.base_quat;
                let yaw_deg = (2.0 * (q[3] * q[2] + q[0] * q[1]))
                    .atan2(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))
                    .to_degrees();
                let sim_s = meta.sim_time_s;
                let title = if !meta.scenario_id.is_empty() || !meta.scenario_title.is_empty() {
                    dorobot_studio_core::api::skill_registry::friendly_scenario_title(
                        &meta.scenario_id,
                        &meta.scenario_title,
                        zh,
                    )
                } else if zh {
                    "共享物理仿真世界".to_owned()
                } else {
                    "Shared Physics Arena".to_owned()
                };
                let src_part = if meta.run_source.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", meta.run_source)
                };
                let tilt_part = meta
                    .peak_tilt_deg
                    .map(|t| {
                        if zh {
                            format!(" · 峰值倾角 {t:.2}°")
                        } else {
                            format!(" · peak tilt {t:.2}°")
                        }
                    })
                    .unwrap_or_default();
                let hud_part = af
                    .hud_note
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        if zh {
                            format!(" · 动作 {s}")
                        } else {
                            format!(" · action {s}")
                        }
                    })
                    .unwrap_or_default();
                let task_line = if !meta.task_summary.is_empty() {
                    if zh {
                        format!("任务：{}", meta.task_summary)
                    } else {
                        format!("Task · {}", meta.task_summary)
                    }
                } else if zh {
                    "点击上方 ▶ 启动本地仿真，或在左侧「场景 · 任务树」任选历史仿真查看 3D 回放与报告。".to_owned()
                } else {
                    "Click ▶ above to start a local run, or pick any historical run in the left tree.".to_owned()
                };
                if zh {
                    format!(
                        "场景：{title}{src_part} · 时刻 {sim_s:.1}s · 物体 {} · 碰撞 {}{tilt_part} · 底盘 ({:+.2}, {:+.2})m {yaw_deg:+.0}°{hud_part}\n{task_line}",
                        af.env.objects.len(),
                        meta.contacts_count,
                        af.base_pos[0],
                        af.base_pos[1],
                    )
                } else {
                    format!(
                        "Scene: {title}{src_part} · t={sim_s:.1}s · {} objs · contacts {}{tilt_part} · base ({:+.2}, {:+.2})m {yaw_deg:+.0}°\n{task_line}",
                        af.env.objects.len(),
                        meta.contacts_count,
                        af.base_pos[0],
                        af.base_pos[1],
                    )
                }
            } else {
                String::new()
            }
        } else if active_local_progress && transfer {
            let lang = dorobot_studio_core::i18n::language();
            let zh = lang == dorobot_studio_core::i18n::Language::Chinese;
            let step = w.progress["step"].as_u64().unwrap_or(1);
            let sim_s = step.saturating_sub(1) as f64 * 0.01;
            let raw_state = w.progress["state"].as_str().unwrap_or("Starting");
            let state = if is_paused {
                if zh { "已暂停" } else { "Paused" }
            } else if zh {
                match raw_state {
                    "COMPLETE" | "Complete" | "complete" => "已完成",
                    "Starting" => "启动中",
                    "FAILED" | "Failed" => "未通过",
                    other => other,
                }
            } else {
                raw_state
            };
            let target = w.progress["color"].as_str().unwrap_or("Target");
            let picked = w.progress["cubes_picked"].as_u64();
            let placed = w.progress["cubes_placed"].as_u64();
            let total = w.progress["cubes_total"].as_u64();
            if let (Some(picked), Some(placed), Some(total)) = (picked, placed, total) {
                let backend = match w.progress["backend"].as_str() {
                    Some("metal") => "Nexus3D · Apple Metal",
                    Some("cpu") => "Nexus3D · CPU",
                    _ => "Nexus3D Native",
                };
                let contacts = w.progress["env_contacts"].as_u64().unwrap_or(0);
                let tilt_suffix = w.progress["peak_tilt_deg"]
                    .as_f64()
                    .map(|t| {
                        if zh {
                            format!(" · 峰值倾角 {t:.2}°")
                        } else {
                            format!(" · Peak tilt {t:.2}°")
                        }
                    })
                    .unwrap_or_default();
                if zh {
                    format!(
                        "{state} · 目标 {target} · 引擎：{backend}\n已抓起：{picked}/{total} · 已放稳：{placed}/{total} · 仿真时间：{sim_s:.1} s · 障碍碰撞：{contacts}{tilt_suffix}"
                    )
                } else {
                    format!(
                        "{state} · {target} · Engine: {backend}\nLifted: {picked}/{total} · Placed: {placed}/{total} · Simulated: {sim_s:.1} s · Obstacle contacts: {contacts}{tilt_suffix}"
                    )
                }
            } else {
                format!("{target} · {state} · {sim_s:.1} s simulated")
            }
        } else if active_local_progress && mobile {
            let distance = w.progress["distance_m"]
                .as_f64()
                .map(|v| format!("{v:.3} m"))
                .unwrap_or_else(|| "Target out of view".into());
            format!(
                "{} · {}\nRGB distance {} · Requested {:.2} m",
                w.progress["color"].as_str().unwrap_or("Target"),
                w.progress["state"].as_str().unwrap_or(""),
                distance,
                w.progress["standoff_m"].as_f64().unwrap_or_default()
            )
        } else if active_local_progress && standing {
            let progress = &w.progress;
            let done = !w.running_local_trial() && live_session_matched;
            let measured = progress["measured_rad"].as_f64().or_else(|| {
                done.then(|| w.evidence["measured_delta"].as_f64())
                    .flatten()
            });
            let angle = measured
                .map(|v| format!("{v:+.4} rad"))
                .unwrap_or_else(|| "—".into());
            let peak = progress["peak_tilt_deg"]
                .as_f64()
                .map(|v| format!("{v:.1}°"))
                .unwrap_or_else(|| "—".into());
            let steps = progress["step"].as_u64().unwrap_or(0);
            let loaded = progress["both_feet_loaded_steps"]
                .as_u64()
                .map(|n| format!("{n}/{steps}"))
                .unwrap_or_else(|| "—".into());
            let secs = steps as f64 * 0.005;
            if zh {
                format!("肩关节 {angle} · 峰值倾角 {peak}\n双脚承重 {loaded} 步 · 仿真 {secs:.1} s")
            } else {
                format!("Shoulder {angle} · peak tilt {peak}\nBoth feet loaded {loaded} steps · simulated {secs:.1} s")
            }
        } else if active_local_progress && w.progress["measured_rad"].as_f64().is_some() {
            let angle = w.progress["measured_rad"].as_f64().unwrap_or_default();
            let lang = dorobot_studio_core::i18n::language();
            let step = w.progress["step"].as_u64().unwrap_or(0);
            let total_steps = w.evidence["steps"].as_u64().unwrap_or(121);
            let target = w.progress["target_rad"]
                .as_f64()
                .or_else(|| w.evidence["requested_delta"].as_f64())
                .or_else(|| w.plan["delta_rad"].as_f64())
                .unwrap_or(0.1);
            let err = angle - target;
            let joint = w.evidence["joint"]
                .as_str()
                .or_else(|| w.plan["joint"].as_str())
                .unwrap_or("left_j2_pitch");
            let backend = match w.evidence["backend"].as_str() {
                Some("metal") => "Nexus3D · Apple Metal",
                Some("cpu") => "Nexus3D · CPU",
                _ => "Nexus3D Native",
            };
            let status_line = match w.evidence["task_success"].as_bool() {
                Some(true) if !w.busy() => dorobot_studio_core::i18n::text(lang, "✓ Passed · within joint limits"),
                Some(false) if !w.busy() => dorobot_studio_core::i18n::text(lang, "✕ Failed · review in Evidence"),
                _ if is_paused => dorobot_studio_core::i18n::text(lang, "Paused"),
                _ => dorobot_studio_core::i18n::text(lang, "● Running live dynamics…"),
            };
            let env_n = w.evidence["environment_objects"]
                .as_array()
                .map(|a| a.len() as u64)
                .or_else(|| w.progress["env_objects"].as_u64())
                .unwrap_or(0);
            let gravity_z = w.evidence["gravity_z"].as_f64().unwrap_or(0.0);
            let contacts_n = w.evidence["environment_contacts"]
                .as_object()
                .map(|m| m.len() as u64)
                .or_else(|| w.progress["env_contacts"].as_u64())
                .unwrap_or(0);
            let env_line = if env_n > 0 || gravity_z.abs() > 0.05 {
                if lang == dorobot_studio_core::i18n::Language::Chinese {
                    format!(" · 环境：{env_n} 物体 · g={gravity_z:.2} · 碰撞 {contacts_n}")
                } else {
                    format!(" · Env: {env_n} object(s) · g={gravity_z:.2} · contacts {contacts_n}")
                }
            } else {
                String::new()
            };
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!(
                    "{status_line} · 引擎：{backend} · 关节：{joint} · 步数：{step}/{total_steps}\n目标：{target:+.4} rad · 实测：{angle:+.5} rad · 误差：{err:+.5} rad{env_line}"
                )
            } else {
                format!(
                    "{status_line} · Engine: {backend} · Joint: {joint} · Steps: {step}/{total_steps}\nTarget: {target:+.4} rad · Measured: {angle:+.5} rad · Error: {err:+.5} rad{env_line}"
                )
            }
        } else if self.prepared_run && w.plan["kind"] == "visual-approach" {
            let color = w.plan["color"].as_str().unwrap_or("—");
            let distance = w.plan["standoff_m"]
                .as_f64()
                .map(|v| format!("{v:.2} m"))
                .unwrap_or_else(|| "—".into());
            if zh {
                format!("就绪 · RGB 视觉接近 · {color} · 目标距离 {distance}")
            } else {
                format!("Ready · RGB approach · {color} · Requested distance {distance}")
            }
        } else if w.plan["kind"] == "table-transfer" {
            let lang = dorobot_studio_core::i18n::language();
            let objs: Vec<&str> = w.plan["target_objects"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            let surfs: Vec<&str> = w.plan["target_surfaces"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            let objs_s = if objs.is_empty() {
                "Auto-detected floor cubes".to_owned()
            } else {
                objs.join(", ")
            };
            let surf_s = if surfs.is_empty() {
                "Target table".to_owned()
            } else {
                surfs.join(", ")
            };
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!(
                    "就绪 · Nexus3D 纯 Rust 浮点基座抓取放桌 · 放置桌面：{surf_s}\n抓取目标：{objs_s} · 点击“开始运行”执行物理底盘导航 + 机械臂抓取仿真。"
                )
            } else {
                format!(
                    "Ready · Nexus3D Native Pick & Place · Surface: {surf_s}\nTargets: {objs_s} · Click Start run to execute full-body navigation and grasp physics."
                )
            }
        } else if using_arena_live {
            if let Some(af) = arena_live_frame.as_ref() {
                let q = af.base_quat;
                let yaw_deg = (2.0 * (q[3] * q[2] + q[0] * q[1]))
                    .atan2(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))
                    .to_degrees();
                let hud = af.hud_note.as_deref().unwrap_or("ARP / Dora Live Arena");
                let sim_s = af.step as f64 * 0.01;
                if zh {
                    format!(
                        "实时联动 · {hud} · 步数 {} ({sim_s:.1}s) · 物体 {}\n底盘位姿 ({:+.2}, {:+.2}) m · 航向 {yaw_deg:+.1}° · 聊天窗口 ARP 与 Dora 技能工厂共享此 3D 世界",
                        af.step,
                        af.env.objects.len(),
                        af.base_pos[0],
                        af.base_pos[1],
                    )
                } else {
                    format!(
                        "Live Arena · {hud} · step {} ({sim_s:.1}s) · {} objects\nBase ({:+.2}, {:+.2}) m · yaw {yaw_deg:+.1}° · shared across Agent ARP chat & Dora Skill Factory",
                        af.step,
                        af.env.objects.len(),
                        af.base_pos[0],
                        af.base_pos[1],
                    )
                }
            } else {
                String::new()
            }
        } else {
            let lang = dorobot_studio_core::i18n::language();
            let joint = w.plan["joint"].as_str().unwrap_or("left_j2_pitch");
            let target = w.plan["delta_rad"].as_f64().unwrap_or(0.1);
            if lang == dorobot_studio_core::i18n::Language::Chinese {
                format!("就绪 · Nexus3D 原生仿真 · 关节：{joint} · 目标角度：{target:+.3} rad\n点击“开始运行”执行闭环物理仿真。")
            } else {
                format!("Ready · Nexus3D Native · Joint: {joint} · Target: {target:+.3} rad\nClick Start run to execute closed-loop physics.")
            }
        };
        self.label(cx, ids!(detail), &text);
        let compact_line = text
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_owned();
        self.label(cx, ids!(live_compact_telemetry), &compact_line);

        // Update real-time telemetry Spark curve for 2×2 quad view.
        if let Some(af) = live_frame_drawn.as_ref() {
            let tick_key = (af.env_id, af.tick);
            if self.live_telemetry_last_tick != Some(tick_key) {
                if self
                    .live_telemetry_last_tick
                    .is_some_and(|(old_env, old_tick)| old_env != af.env_id || af.tick < old_tick)
                {
                    self.live_telemetry_trace.clear();
                }
                self.live_telemetry_last_tick = Some(tick_key);
                let sample = if let Some(snap) = arena_live_snap.as_ref().filter(|_| using_arena_live) {
                    snap.meta
                        .peak_tilt_deg
                        .unwrap_or_else(|| {
                            ((af.base_pos[0] as f64).hypot(af.base_pos[1] as f64)).max(0.0)
                        })
                } else if let Some(placed) = w.progress["cubes_placed"].as_f64() {
                    placed
                } else if let Some(rad) = w.progress["measured_rad"].as_f64() {
                    rad
                } else {
                    (af.base_pos[0] as f64).hypot(af.base_pos[1] as f64)
                };
                self.live_telemetry_trace.push(sample);
                if self.live_telemetry_trace.len() > 240 {
                    let drop_n = self.live_telemetry_trace.len() - 240;
                    self.live_telemetry_trace.drain(0..drop_n);
                }
            }
        }
        if quad_active {
            let (curve_title, goal_line, tone) = if using_arena_live
                && arena_live_snap.as_ref().and_then(|s| s.meta.peak_tilt_deg).is_some()
            {
                (
                    if zh { "实时底盘倾角 (° · 安全线 5°)" } else { "Live Chassis Tilt (deg · limit 5°)" },
                    Some(5.0),
                    2u8,
                )
            } else if active_local_progress && transfer {
                (
                    if zh { "目标表面已放稳物体数" } else { "Objects Placed on Target" },
                    w.progress["cubes_total"].as_f64(),
                    1u8,
                )
            } else {
                (
                    if zh { "底盘位移轨迹范数 (m)" } else { "Base Displacement Norm (m)" },
                    None,
                    3u8,
                )
            };
            self.label(cx, ids!(live_curve_title), curve_title);
            let stat_txt = self
                .live_telemetry_trace
                .last()
                .map(|v| format!("{v:.2} ({} pts)", self.live_telemetry_trace.len()))
                .unwrap_or_else(|| if zh { "等待采样…".into() } else { "Awaiting samples…".into() });
            self.label(cx, ids!(live_curve_stat), &stat_txt);
            self.label(cx, ids!(live_curve_foot), &compact_line);
            let spark = self.root.spark(cx, ids!(run_live_spark));
            spark.set(cx, &self.live_telemetry_trace, goal_line, tone, light as f32);
            spark.set_cursor(cx, self.live_telemetry_trace.len().checked_sub(1));
        }

        let has_live_result =
            !w.busy() && live_session_matched && w.evidence["task_success"].is_boolean();
        let use_skill_bar = dora_running || !is_active_studio_task || w.prepared.is_none();
        self.root
            .widget(cx, ids!(live_transport))
            .set_visible(cx, !use_skill_bar);
        self.root
            .widget(cx, ids!(live_skill_bar))
            .set_visible(cx, use_skill_bar);
        if use_skill_bar {
            let has_frozen_skill = selected_sc
                .as_ref()
                .is_some_and(|s| s.frozen.as_ref().is_some_and(|f| f.passed));
            let external_arena_busy = arena_advancing && !dora_running && !w.busy();
            self.root
                .widget(cx, ids!(run_live_skill_btn))
                .set_visible(cx, has_frozen_skill);
            self.root.button(cx, ids!(run_live_skill_btn)).set_text(
                cx,
                if external_arena_busy {
                    if zh { "考场运行中…" } else { "Arena busy…" }
                } else if zh {
                    "▶ 实时运行技能"
                } else {
                    "▶ Run skill live"
                },
            );
            frame::set_button_enabled(
                cx,
                &self.root.widget(cx, ids!(run_live_skill_btn)),
                has_frozen_skill && !dora_running && !w.busy() && !external_arena_busy,
            );
            self.root.button(cx, ids!(goto_learn_btn)).set_text(
                cx,
                if has_frozen_skill {
                    if zh { "自进化实验 →" } else { "RSI Experiments →" }
                } else if zh {
                    "✦ 创建自进化实验 →"
                } else {
                    "✦ New RSI Experiment →"
                },
            );
            let can_stop_live = dora_running || external_arena_busy;
            self.root
                .widget(cx, ids!(stop_live_skill_btn))
                .set_visible(cx, can_stop_live);
            frame::set_button_enabled(
                cx,
                &self.root.widget(cx, ids!(stop_live_skill_btn)),
                can_stop_live,
            );
        }
        let can_start = !w.busy() && !dora_running && !arena_advancing && w.prepared.is_some();
        let can_pause = w.can_pause_run();
        let can_restart = w.prepared.is_some()
            && !dora_running
            && !arena_advancing
            && (w.running_local_trial() || has_live_result);
        let can_stop = w.busy() || dora_running || arena_advancing;

        let (chip_tone, chip_text): (f64, String) = if is_paused {
            (3.0, if zh { "已暂停" } else { "Paused" }.into())
        } else if w.running_local_trial() {
            (1.0, if zh { "● ON AIR · 运行中" } else { "● ON AIR · Running" }.into())
        } else if dora_running {
            (3.0, if zh { "● ON AIR · 技能运行中" } else { "● ON AIR · Skill Live" }.into())
        } else if w.busy() {
            (2.0, if zh { "执行中" } else { "Busy" }.into())
        } else if using_arena_live && !active_local_progress {
            let is_l2 = arena_live_snap
                .as_ref()
                .is_some_and(|s| s.meta.run_source.contains("L2"));
            if arena_advancing {
                if is_l2 {
                    (1.0, if zh { "● ON AIR · L2 运行中" } else { "● ON AIR · L2 Live" }.into())
                } else {
                    (1.0, if zh { "● ON AIR · 实时考场" } else { "● ON AIR · Live Arena" }.into())
                }
            } else {
                (2.0, if zh { "● 实时考场" } else { "● Live Arena" }.into())
            }
        } else if !is_active_studio_task {
            if let Some(f) = selected_sc.as_ref().and_then(|s| s.frozen.as_ref()) {
                let arch = if f.architecture.contains("l2") { "L2" } else { "L1" };
                if f.passed {
                    (1.0, if zh { format!("✓ 技能就绪 · {arch}") } else { format!("✓ Skill Ready · {arch}") })
                } else {
                    (2.0, if zh { "◐ 草稿技能" } else { "◐ Draft Skill" }.into())
                }
            } else {
                (0.0, if zh { "○ 待训练" } else { "○ Untrained" }.into())
            }
        } else if has_live_result && w.evidence["task_success"] == true {
            (1.0, if zh { "✓ 本次已通过" } else { "✓ Run passed" }.into())
        } else if has_live_result {
            (3.0, if zh { "✕ 本次未通过" } else { "✕ Run failed" }.into())
        } else if w.prepared.is_some() {
            (2.0, if zh { "就绪" } else { "Ready" }.into())
        } else {
            (0.0, if zh { "待准备任务" } else { "Idle" }.into())
        };
        let show_local_btns = !use_skill_bar && (w.prepared.is_some() || w.busy() || has_live_result);
        for id in [
            ids!(start_run) as &[LiveId],
            ids!(pause_run),
            ids!(restart_run),
            ids!(stop_run),
        ] {
            self.root.widget(cx, id).set_visible(cx, show_local_btns);
        }
        let mut chip = self.root.widget(cx, ids!(sim_state_chip));
        script_apply_eval!(cx, chip, { draw_bg +: { light: #(light), tone: #(chip_tone) } });
        let mut chip_lbl = self.root.widget(cx, ids!(sim_state_chip.chip_text));
        script_apply_eval!(cx, chip_lbl, { draw_text +: { light: #(light), tone: #(chip_tone) } });
        self.root
            .label(cx, ids!(sim_state_chip.chip_text))
            .set_text(cx, &chip_text);

        let promote_start: f64 = if can_start && !has_live_result { 1.0 } else { 0.0 };
        let start_icon_col = if promote_start > 0.5 {
            vec4(1.0, 1.0, 1.0, 1.0)
        } else if light > 0.5 {
            vec4(0.137, 0.161, 0.200, 1.0)
        } else {
            vec4(0.898, 0.906, 0.925, 1.0)
        };
        let mut start_w = self.root.widget(cx, ids!(start_run));
        script_apply_eval!(cx, start_w, {
            draw_bg +: { light: #(light), promote: #(promote_start) }
            draw_icon +: { color: #(start_icon_col) }
        });
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(start_run)), can_start);

        frame::sync_icon_button(cx, &self.root.widget(cx, ids!(pause_run)), light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(pause_run)), is_paused, light);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(pause_run)), can_pause);

        frame::sync_icon_button(cx, &self.root.widget(cx, ids!(restart_run)), light);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(restart_run)), can_restart);

        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(stop_run)), can_stop);

        let has_any_selected = w.selected.is_some();
        // `Export & Sign-off →` now lives consistently in the top ribbon (`dora_open_evidence`)
        // so `sim_control_bar` gives maximum width to the selected Scene+Task title and actions.
        self.root.widget(cx, ids!(open_evidence)).set_visible(cx, false);
        frame::set_button_enabled(
            cx,
            &self.root.widget(cx, ids!(dora_open_evidence)),
            has_any_selected && !w.busy(),
        );
    }

    fn sync_run_replay_stage(
        &mut self,
        cx: &mut Cx,
        w: &Workbench,
        light: f64,
        zh: bool,
        on_air: bool,
    ) {
        self.root.widget(cx, ids!(empty_run)).set_visible(cx, false);
        self.root.widget(cx, ids!(row)).set_visible(cx, false);
        self.root.widget(cx, ids!(fleet_controls)).set_visible(cx, false);
        self.root.widget(cx, ids!(sim_control_bar)).set_visible(cx, true);
        self.root.widget(cx, ids!(live_transport)).set_visible(cx, false);
        self.root.widget(cx, ids!(readiness)).set_visible(cx, false);
        // Only show "Watch Live · ON AIR" when a live simulation is actively streaming;
        // otherwise keep the top bar focused on the single primary CTA: "▶ 重新仿真".
        self.root.widget(cx, ids!(switch_to_live_btn)).set_visible(cx, on_air);
        self.root.widget(cx, ids!(run_rerun_btn)).set_visible(cx, true);
        self.root.widget(cx, ids!(open_evidence)).set_visible(cx, false);
        self.root.widget(cx, ids!(run_replay_wrap)).set_visible(cx, true);

        self.label(
            cx,
            ids!(run_replay_heading),
            if zh { "历史 3D 轨迹回放" } else { "Historical 3D Replay" },
        );
        self.root
            .button(cx, ids!(replay_layout_single))
            .set_text(cx, if zh { "单屏 3D" } else { "3D" });
        self.root
            .button(cx, ids!(replay_layout_quad))
            .set_text(cx, "⊞ 2×2");
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(replay_layout_single)), !self.run_quad_mode, light);
        frame::sync_nav_button(cx, &self.root.widget(cx, ids!(replay_layout_quad)), self.run_quad_mode, light);
        self.root
            .widget(cx, ids!(run_replay_curve_card))
            .set_visible(cx, self.run_quad_mode);
        self.root.button(cx, ids!(run_rerun_btn)).set_text(
            cx,
            if zh { "▶ 重新仿真" } else { "▶ Re-run" },
        );

        if on_air {
            self.root.button(cx, ids!(switch_to_live_btn)).set_text(
                cx,
                if zh { "● 观看实时 · ON AIR" } else { "● Watch Live · ON AIR" },
            );
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            let pulse = 0.5 + 0.5 * (secs * std::f64::consts::TAU * 0.9).sin();
            controls::sync_ribbon_on_air(
                cx,
                &self.root.widget(cx, ids!(switch_to_live_btn)),
                true,
                pulse,
                light,
            );
        }
        self.root.button(cx, ids!(open_evidence)).set_text(
            cx,
            if zh { "导出与签核 →" } else { "Export & Sign-off →" },
        );
        controls::sync_ribbon_btn(cx, &self.root.widget(cx, ids!(open_evidence)), false, light);
        frame::set_button_enabled(cx, &self.root.widget(cx, ids!(open_evidence)), !w.busy());

        let selected_dir = w.selected.as_deref();
        let (chip_tone, chip_text, breadcrumb, report_title, report_body) =
            if let Some((sc, tk, run)) = selected_dir.and_then(|d| self.project_tree.find_run(d)) {
                let run_tag = if zh {
                    format!("第 {} 次运行", run.run_number)
                } else {
                    format!("Run #{}", run.run_number)
                };
                (
                    run.outcome.tone(),
                    format!("{} {}", run.outcome.symbol(), run.verdict_badge),
                    format!("{} ▸ {} ▸ {run_tag}", sc.title, tk.title),
                    run.report_title.clone(),
                    run.report_body.clone(),
                )
            } else {
                (
                    0.0,
                    if zh { "已选中记录" } else { "Selected run" }.into(),
                    if zh { "历史仿真记录" } else { "Historical simulation" }.into(),
                    if zh { "运行报告" } else { "Run report" }.into(),
                    if zh {
                        "在上方「历史仿真」下拉框选择任意一次仿真即可查看 3D 回放与结果。"
                    } else {
                        "Select any simulation run in the Runs picker above to inspect its 3D replay and report."
                    }
                    .into(),
                )
            };

        let mut chip = self.root.widget(cx, ids!(sim_state_chip));
        script_apply_eval!(cx, chip, { draw_bg +: { light: #(light), tone: #(chip_tone) } });
        let mut chip_lbl = self.root.widget(cx, ids!(sim_state_chip.chip_text));
        script_apply_eval!(cx, chip_lbl, { draw_text +: { light: #(light), tone: #(chip_tone) } });
        self.root
            .label(cx, ids!(sim_state_chip.chip_text))
            .set_text(cx, &chip_text);
        self.label(cx, ids!(run_context_label), &breadcrumb);
        self.label(cx, ids!(run_report_title), &report_title);
        self.label(cx, ids!(run_report_detail), &report_body);

        let run_failed = w.evidence["task_success"].as_bool() == Some(false)
            || w.evidence["passed"].as_bool() == Some(false);
        self.root
            .widget(cx, ids!(run_diagnose_btn))
            .set_visible(cx, run_failed);
        self.root.button(cx, ids!(run_diagnose_btn)).set_text(
            cx,
            if zh { "✦ 智能体诊断修复" } else { "✦ Diagnose & Fix" },
        );
        frame::sync_icon_button(cx, &self.root.widget(cx, ids!(run_open_folder_btn)), light);

        // Load Metal 3D frames (gpu_frames.json) + real multi-joint telemetry (`recording.json`)
        // or legacy PNG frames for this selected run.
        let replay_view = self.root.metal_replay_view(cx, ids!(run_replay_view));
        let video_disabled = w.evidence["video_trace"].as_bool() == Some(false);
        if self.run_stage_video_dir != w.selected {
            self.run_stage_video_dir = w.selected.clone();
            replay_view.clear_gpu_frames();
            self.run_stage_video_frames.clear();
            self.run_stage_video_shown = None;
            self.run_stage_plots_key = None;
            self.run_stage_recording = w.recording_channels.clone();
            if let Some(dir) = selected_dir {
                let gpu_path = dir.join("gpu_frames.json");
                let loaded = if !video_disabled && gpu_path.is_file() {
                    replay_view.reload_gpu_frames(&gpu_path)
                } else {
                    0
                };
                if loaded == 0 {
                    self.run_stage_video_frames =
                        evidence_panel::collect_run_video_frames(dir, video_disabled);
                }
            }
            if self.run_stage_video_frames.is_empty() {
                replay_view.clear_legacy_rgb(cx);
            }
        }
        let has_gpu = replay_view.has_gpu_frames();
        let frame_count = if has_gpu {
            replay_view.frame_count()
        } else {
            self.run_stage_video_frames.len()
        };
        let video_fps = if has_gpu && replay_view.fps() > 0 {
            replay_view.fps()
        } else {
            w.evidence["video_fps"]
                .as_u64()
                .map(|v| (v as u32).clamp(1, 60))
                .unwrap_or(20)
        };
        let replay_key = (w.selected.clone(), frame_count);
        if self.run_stage_replay_key.as_ref() != Some(&replay_key) {
            self.run_stage_replay_cursor.reset(frame_count);
            if frame_count > 0 {
                self.run_stage_replay_cursor.seek_index(frame_count - 1);
            }
            self.run_stage_replay_key = Some(replay_key);
        } else {
            self.run_stage_replay_cursor.set_len(frame_count);
            let duration = evidence_panel::replay_duration(w, true);
            let step_ms = evidence_panel::replay_step_ms(frame_count, duration, video_fps);
            self.run_stage_replay_cursor
                .advance(std::time::Instant::now(), step_ms);
        }

        let caption = if frame_count > 0 {
            if zh {
                format!(
                    "帧 {} / {} · {} fps",
                    self.run_stage_replay_cursor.index + 1,
                    frame_count,
                    video_fps
                )
            } else {
                format!(
                    "frame {} / {} · {} fps",
                    self.run_stage_replay_cursor.index + 1,
                    frame_count,
                    video_fps
                )
            }
        } else if zh {
            "本次运行未录制 3D 帧".into()
        } else {
            "No 3D frames recorded for this run".into()
        };

        if has_gpu {
            replay_view.sync_playback(cx, &self.run_stage_replay_cursor, &caption, light);
        } else if frame_count > 0 {
            let idx = self
                .run_stage_replay_cursor
                .index
                .min(self.run_stage_video_frames.len() - 1);
            let frame_path = &self.run_stage_video_frames[idx];
            if self
                .run_stage_video_shown
                .as_ref()
                .map(|(p, i)| (p, *i))
                != Some((frame_path, idx))
            {
                if let Ok((fw, fh, rgb)) = dorobot_nexus_native::load_rgb_frame(frame_path) {
                    replay_view.set_legacy_rgb(cx, fw, fh, &rgb);
                    self.run_stage_video_shown = Some((frame_path.clone(), idx));
                }
            }
            replay_view.sync_legacy_mode(cx, &self.run_stage_replay_cursor, &caption, true);
        } else {
            replay_view.clear(cx);
        }

        // Sync stacked multi-joint TimeSeriesPlot lanes (same architecture as Evidence Replay:
        // all 17 joints + tracking error stacked vertically on ONE synchronized time axis).
        if self.run_quad_mode {
            let lane_ids: [(&[LiveId], &[LiveId], &[LiveId], &[LiveId]); 5] = [
                (ids!(replay_lane_0), ids!(replay_lbl_0), ids!(replay_val_0), ids!(replay_plot_0)),
                (ids!(replay_lane_1), ids!(replay_lbl_1), ids!(replay_val_1), ids!(replay_plot_1)),
                (ids!(replay_lane_2), ids!(replay_lbl_2), ids!(replay_val_2), ids!(replay_plot_2)),
                (ids!(replay_lane_3), ids!(replay_lbl_3), ids!(replay_val_3), ids!(replay_plot_3)),
                (ids!(replay_lane_4), ids!(replay_lbl_4), ids!(replay_val_4), ids!(replay_plot_4)),
            ];
            let need_upload = self.run_stage_plots_key != w.selected;
            let index = self.run_stage_replay_cursor.index;
            let frame_step = if has_gpu {
                replay_view.frame_step_at(index)
            } else {
                w.recording_channels
                    .as_ref()
                    .filter(|ch| ch.video_steps.len() == frame_count)
                    .and_then(|ch| ch.video_steps.get(index).copied())
            };

            if let Some(rec) = self.run_stage_recording.clone() {
                let dur = rec.duration_s.max(0.1);
                let cur_t = if let Some(step) = frame_step {
                    step as f64
                        * w.recording_channels
                            .as_ref()
                            .map(|ch| ch.dt_s)
                            .unwrap_or(0.01)
                } else if frame_count > 1 {
                    dur * index as f64 / (frame_count - 1) as f64
                } else {
                    dur
                };
                self.label(
                    cx,
                    ids!(run_replay_curve_title),
                    &if zh {
                        format!(
                            "全关节同步遥测时间轴 · {} 关节 · {} 帧",
                            rec.joint_count, rec.sample_count
                        )
                    } else {
                        format!(
                            "Synchronized Joint Telemetry · {} joints · {} frames",
                            rec.joint_count, rec.sample_count
                        )
                    },
                );
                self.label(
                    cx,
                    ids!(run_replay_scale_end),
                    &format!("t = {cur_t:.1}s / {dur:.1}s"),
                );
                self.label(
                    cx,
                    ids!(run_replay_scale_start),
                    if zh {
                        "提示：在任意波形泳道上点击或拖拽即可同步定位 3D 回放与全部关节时刻"
                    } else {
                        "Tip: Click or drag any lane to scrub the 3D replay and all joints in sync"
                    },
                );

                let err_series: Vec<(String, Vec<(f64, f64)>)> = if rec.tracking_err.is_empty() {
                    Vec::new()
                } else {
                    vec![("err".to_owned(), rec.tracking_err.clone())]
                };
                let lane_data: [(&str, &str, &[(String, Vec<(f64, f64)>)]); 5] = [
                    ("左臂 (L1–L5)", "Left Arm (L1–L5)", &rec.left_arm),
                    ("右臂 (R1–R5)", "Right Arm (R1–R5)", &rec.right_arm),
                    ("双夹爪 (L/R)", "Grippers (L/R)", &rec.grippers),
                    ("底盘轮 & 云台", "Base & Head", &rec.wheels_head),
                    ("上身追踪误差", "Track Error", &err_series),
                ];

                for (i, ((lane_w, lbl_w, val_w, plot_w), (t_zh, t_en, series_list))) in
                    lane_ids.iter().zip(lane_data.iter()).enumerate()
                {
                    let has_series = !series_list.is_empty();
                    self.root.widget(cx, lane_w).set_visible(cx, has_series);
                    if !has_series {
                        continue;
                    }
                    self.label(cx, lbl_w, if zh { t_zh } else { t_en });
                    let plot = self.root.time_series_plot(cx, plot_w);
                    if need_upload {
                        plot.clear();
                        plot.set_auto_scale_y(true);
                        plot.set_window_size(0.0);
                        plot.set_time_range(0.0, dur);
                        for (ci, (name, pts)) in series_list.iter().enumerate() {
                            plot.set_channel_data(ci, name, pts.clone());
                        }
                        plot.recompute_scale(cx);
                    }
                    plot.set_cursor_time(cx, cur_t);

                    let live_vals: Vec<String> = series_list
                        .iter()
                        .take(5)
                        .filter_map(|(name, pts)| {
                            dorobot_studio_core::api::aisle::RecordingChannels::sample_at(pts, cur_t)
                                .map(|v| {
                                    if i == 4 {
                                        format!("{v:.3} rad")
                                    } else {
                                        format!("{name}:{v:+.2}")
                                    }
                                })
                        })
                        .collect();
                    self.label(cx, val_w, &live_vals.join("  "));
                }
                if need_upload {
                    self.run_stage_plots_key = w.selected.clone();
                }
            } else {
                // Fallback for legacy single-channel `trajectory.json` runs without `recording.json`
                let trace: Vec<f64> = w.trace.iter().map(|&x| x as f64).collect();
                let dur = w.evidence["sim_time_s"]
                    .as_f64()
                    .filter(|&d| d > 0.0)
                    .unwrap_or((trace.len().max(1) as f64) * 0.01);
                let cur_t = if let Some(step) = frame_step {
                    step as f64
                        * w.recording_channels
                            .as_ref()
                            .map(|ch| ch.dt_s)
                            .unwrap_or(0.01)
                } else if frame_count > 1 {
                    dur * index as f64 / (frame_count - 1) as f64
                } else {
                    dur
                };
                self.label(
                    cx,
                    ids!(run_replay_curve_title),
                    if zh {
                        "历史运行遥测时间轴"
                    } else {
                        "Recorded Telemetry Timeline"
                    },
                );
                self.label(
                    cx,
                    ids!(run_replay_scale_end),
                    &format!("t = {cur_t:.1}s / {dur:.1}s"),
                );
                for (i, (lane_w, lbl_w, val_w, plot_w)) in lane_ids.iter().enumerate() {
                    let show = i == 0 && !trace.is_empty();
                    self.root.widget(cx, lane_w).set_visible(cx, show);
                    if show {
                        self.label(cx, lbl_w, if zh { "测量曲线" } else { "Measured" });
                        let plot = self.root.time_series_plot(cx, plot_w);
                        if need_upload {
                            plot.clear();
                            plot.set_auto_scale_y(true);
                            plot.set_window_size(0.0);
                            plot.set_time_range(0.0, dur);
                            let n = trace.len().max(1);
                            let pts: Vec<(f64, f64)> = trace
                                .iter()
                                .enumerate()
                                .map(|(k, &v)| {
                                    let t = if let Some(&tick) = w.trace_steps.get(k) {
                                        tick as f64 * 0.01
                                    } else if n > 1 {
                                        dur * (k as f64) / ((n - 1) as f64)
                                    } else {
                                        0.0
                                    };
                                    (t, v)
                                })
                                .collect();
                            plot.set_channel_data(0, "trace", pts);
                            plot.recompute_scale(cx);
                        }
                        plot.set_cursor_time(cx, cur_t);
                        let value = evidence_panel::sample_for_frame(
                            frame_step,
                            &w.trace_steps,
                            trace.len(),
                            index,
                            frame_count,
                        )
                        .map(|idx| format!("{:+.3} rad", trace[idx]))
                        .unwrap_or_else(|| "—".to_owned());
                        self.label(cx, val_w, &value);
                    }
                }
                if need_upload {
                    self.run_stage_plots_key = w.selected.clone();
                }
                self.label(
                    cx,
                    ids!(run_replay_scale_start),
                    if trace.is_empty() {
                        if zh {
                            "该历史运行未录制关节遥测文件（recording.json）"
                        } else {
                            "No recording.json telemetry trace found for this run"
                        }
                    } else if zh {
                        "提示：在曲线上点击或拖拽即可同步定位 3D 回放"
                    } else {
                        "Tip: Click or drag plot to scrub 3D replay"
                    },
                );
            }
        }
    }
}
