//! Native in-app agent scene/task/environment actions and AISLE_ACTION execution queue.

use super::*;

/// How far an action the in-app agent asks for by name reaches, for the operator's safety
/// policy. Scene edits and the hardware preflight are judged again by the host dispatcher.
fn native_action_tier(op: &str) -> SafetyTier {
    match op {
        "highlight_joint" | "diagnose_evidence" => SafetyTier::ReadOnly,
        "prepare_task"
        | "start_simulation"
        | "stop_simulation"
        | "repair_and_rerun"
        | "patch_dora_plan_and_rerun"
        | "launch_rsi_repair"
        | "run_aisle_loop" => SafetyTier::ComputeJob,
        "hardware_preflight" => SafetyTier::RequiresHumanApproval,
        _ => SafetyTier::DraftMutation,
    }
}

/// Pure scene / survey / task metadata mutations that do not need a running local simulation
/// trial to finish before they can execute.
fn is_scene_or_metadata_op(op: &str) -> bool {
    matches!(
        op,
        "add_object"
            | "move_object"
            | "resize_object"
            | "scale_object"
            | "resize_asset"
            | "scale_asset"
            | "remove_object"
            | "clear_scene"
            | "resize_room"
            | "save_scene"
            | "delete_scene"
            | "save_task"
            | "create_task"
            | "select_task"
            | "delete_task"
            | "bind_task"
            | "set_environment"
            | "hardware_preflight"
    )
}

fn is_known_native_op(op: &str) -> bool {
    is_scene_or_metadata_op(op)
        || matches!(
            op,
            "run_aisle_loop"
                | "select_robot"
                | "prepare_task"
                | "start_simulation"
                | "stop_simulation"
                | "highlight_joint"
                | "repair_and_rerun"
                | "patch_dora_plan_and_rerun"
                | "launch_rsi_repair"
                | "diagnose_evidence"
        )
}


impl App {
    pub(super) fn build_nexus_env_json(&self, include_meshes: bool) -> serde_json::Value {
        let friction_default = if self.nexus_friction > 0.01 {
            self.nexus_friction
        } else {
            0.65
        };
        let mut objects = Vec::new();
        let mut meshes = serde_json::Map::new();
        if let Some(bus) = &self.control_bus {
            let export = bus
                .scene
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .export_for_ui();
            for inst in &export.scene.instances {
                let asset = export.pinned.get(&inst.asset);
                let dims = asset
                    .and_then(|a| {
                        if let Some(mesh) = &a.mesh {
                            let mut lo = [f64::INFINITY; 3];
                            let mut hi = [f64::NEG_INFINITY; 3];
                            for v in &mesh.vertices {
                                for k in 0..3 {
                                    lo[k] = lo[k].min(v[k]);
                                    hi[k] = hi[k].max(v[k]);
                                }
                            }
                            if lo.iter().all(|v| v.is_finite()) && hi.iter().all(|v| v.is_finite())
                            {
                                return Some([
                                    (hi[0] - lo[0]).max(0.02),
                                    (hi[1] - lo[1]).max(0.02),
                                    (hi[2] - lo[2]).max(0.02),
                                ]);
                            }
                        }
                        let mut d = [0.25f64; 3];
                        let mut any = false;
                        for k in 0..3 {
                            if let Some(dim) = &a.dimensions[k] {
                                d[k] = dim.metres().max(0.02);
                                any = true;
                            }
                        }
                        any.then_some(d)
                    })
                    .unwrap_or([0.25, 0.25, 0.25]);
                let friction = asset
                    .map(|a| a.physics.friction.value as f32)
                    .unwrap_or(friction_default);
                let movable = asset.is_some_and(|a| a.physics.movable.value);
                let color = asset.and_then(|a| {
                    let app = a.physics.appearance.value.trim().to_lowercase();
                    if !app.is_empty() && app != "neutral" {
                        return Some(app);
                    }
                    let n = a.name.to_lowercase();
                    if n.contains("red") || n.contains("pillar") || n.contains("obstacle") || n.contains("barrier") {
                        Some("red".to_owned())
                    } else if n.contains("blue") {
                        Some("blue".to_owned())
                    } else if n.contains("green") {
                        Some("green".to_owned())
                    } else if n.contains("table") || n.contains("wood") {
                        Some("wood".to_owned())
                    } else {
                        None
                    }
                });
                if include_meshes {
                    if let Some(mesh) = asset.and_then(|a| a.mesh.as_ref()) {
                        if let Ok(tess) = mesh.tessellate() {
                            if !tess.triangles.is_empty() {
                                let verts: Vec<[f32; 3]> = mesh
                                    .vertices
                                    .iter()
                                    .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                                    .collect();
                                let tris: Vec<[u32; 3]> = tess
                                    .triangles
                                    .iter()
                                    .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                                    .collect();
                                let cols: Vec<[u8; 3]> = tess
                                    .faces
                                    .iter()
                                    .map(|&fi| {
                                        mesh.faces.get(fi).map_or([180, 186, 196], |f| f.color)
                                    })
                                    .collect();
                                let key = if !inst.id.is_empty() {
                                    inst.id.clone()
                                } else {
                                    inst.name.clone()
                                };
                                meshes.insert(
                                    key,
                                    serde_json::json!({
                                        "vertices": verts,
                                        "triangles": tris,
                                        "colors": cols,
                                    }),
                                );
                            }
                        }
                    }
                }
                let colliders: Vec<serde_json::Value> = asset
                    .filter(|a| a.geometry.colliders.len() > 1)
                    .map(|a| {
                        a.geometry
                            .colliders
                            .iter()
                            .map(|c| {
                                serde_json::json!({
                                    "name": c.name,
                                    "center_m": c.center_m,
                                    "size_m": c.size_m,
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                objects.push(serde_json::json!({
                    "id": inst.id,
                    "name": inst.name,
                    "position_m": inst.position_m,
                    "dimensions_m": dims,
                    "yaw_deg": inst.yaw_deg,
                    "movable": movable,
                    "friction": friction,
                    "color": color,
                    "colliders": colliders,
                }));
            }
        }
        let mut out = serde_json::json!({
            "gravity_z": self.nexus_gravity_z,
            "friction": friction_default,
            "objects": objects,
        });
        if include_meshes && !meshes.is_empty() {
            out["meshes"] = serde_json::Value::Object(meshes);
        }
        out
    }

    pub(super) fn persist_nexus_environment(&self) {
        let env = self.build_nexus_env_json(true);
        let path = dorobot_studio_core::runtime::user_data()
            .join("aisle")
            .join("nexus-env.json");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("json.tmp");
        if let Ok(bytes) = serde_json::to_vec_pretty(&env) {
            if std::fs::write(&tmp, bytes).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }

    pub(super) fn sync_scene_export_to_ui(&mut self, cx: &mut Cx) -> usize {
        let Some(bus) = self.control_bus.clone() else {
            return 0;
        };
        let export = bus
            .scene
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .export_for_ui();
        let count = export.scene.instances.len();
        if self
            .ui
            .scene_editor_pane(cx, ids!(aisle_scene.composer))
            .apply_store_export(cx, &export)
        {
            self.last_synced_scene_rev = export.state_rev;
        }
        self.persist_nexus_environment();
        count
    }

    fn scene_preview_message(&self) -> Option<String> {
        let bus = self.control_bus.as_ref()?;
        let store = bus.scene.lock().unwrap_or_else(|e| e.into_inner());
        store.preview_id().map(|tx| {
            format!("Scene preview {tx} is ready. Choose Apply proposal or Discard in Scene.")
        })
    }

    fn agent_add_object(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let name = act["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Obstacle")
            .trim()
            .to_owned();
        let dims = act["dimensions_m"]
            .as_array()
            .map(|a| {
                [
                    a.first().and_then(serde_json::Value::as_f64).unwrap_or(0.22).clamp(0.02, 12.0),
                    a.get(1).and_then(serde_json::Value::as_f64).unwrap_or(0.22).clamp(0.02, 12.0),
                    a.get(2).and_then(serde_json::Value::as_f64).unwrap_or(0.65).clamp(0.02, 3.0),
                ]
            })
            .unwrap_or([0.22, 0.22, 0.65]);
        let pos = act["position_m"]
            .as_array()
            .map(|a| {
                [
                    a.first().and_then(serde_json::Value::as_f64).unwrap_or(0.5),
                    a.get(1).and_then(serde_json::Value::as_f64).unwrap_or(0.0),
                    a.get(2).and_then(serde_json::Value::as_f64).unwrap_or(0.0),
                ]
            })
            .unwrap_or([0.5, 0.0, 0.0]);
        let yaw_deg = act["yaw_deg"].as_f64().unwrap_or(0.0);
        let appearance = act["appearance"]
            .as_str()
            .or_else(|| act["color"].as_str())
            .unwrap_or("red");
        let name_lower = name.to_lowercase();
        let is_table_like = name_lower.contains("table")
            || name_lower.contains("desk")
            || name_lower.contains("bench")
            || name_lower.contains("island")
            || name_lower.contains("counter");
        let shape = act["shape"].as_str().unwrap_or(if is_table_like {
            "four_leg_table"
        } else {
            "box"
        });
        let movable = act["movable"]
            .as_bool()
            .unwrap_or(!is_table_like && dims.iter().all(|&d| d <= 0.25));
        let graspable = act["graspable"]
            .as_bool()
            .unwrap_or(movable && dims.iter().all(|&d| d <= 0.25));
        let surface_name = act["surface_name"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| (shape == "four_leg_table" || is_table_like).then(|| "tabletop".to_owned()));
        let friction = act["friction"].as_f64().unwrap_or(0.65).clamp(0.05, 2.0);

        let (state, mut rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let existing_names: Vec<String> = state["catalog"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| a["name"].as_str().map(str::to_owned))
            .collect();
        let asset_name = if existing_names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            format!("{name} ({:.0}x{:.0}x{:.0}cm)", dims[0] * 100.0, dims[1] * 100.0, dims[2] * 100.0)
        } else {
            name.clone()
        };
        if !existing_names.iter().any(|n| n.eq_ignore_ascii_case(&asset_name)) {
            let mut create_args = serde_json::json!({
                "name": asset_name,
                "shape": shape,
                "dimensions_m": dims,
                "appearance": appearance,
                "physics": { "movable": movable, "graspable": graspable, "friction": friction },
                "expected_state_rev": rev,
            });
            if let Some(sname) = &surface_name {
                create_args["surface_name"] = serde_json::json!(sname);
            }
            let (_, next_rev) = disp
                .dispatch_tool("scene.create_asset", &create_args, Some(rev), None)
                .map_err(|e| e.to_string())?;
            rev = next_rev;
        }
        let _ = disp
            .dispatch_tool(
                "scene.patch",
                &serde_json::json!({
                    "instruction": format!("Add {name} at [{:.2}, {:.2}, {:.2}]", pos[0], pos[1], pos[2]),
                    "ops": [{
                        "op": "add",
                        "asset": asset_name,
                        "name": name,
                        "position_m": pos,
                        "yaw_deg": yaw_deg,
                    }],
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let count = self.sync_scene_export_to_ui(cx);
        if let Some(message) = self.scene_preview_message() {
            return Ok(message);
        }
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.add_object()".into(),
            detail: format!("{name} @ ({:.2}, {:.2}, {:.2})m · {count} obj", pos[0], pos[1], pos[2]),
            warn: false,
        });
        Ok(format!("Added {name} ({:.2}×{:.2}×{:.2} m) at ({:.2}, {:.2}, {:.2}) m into Nexus 3D.", dims[0], dims[1], dims[2], pos[0], pos[1], pos[2]))
    }

    fn agent_move_object(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let target = act["target"]
            .as_str()
            .or_else(|| act["name"].as_str())
            .ok_or_else(|| "move_object requires `target`".to_string())?;
        let pos = act["position_m"]
            .as_array()
            .ok_or_else(|| "move_object requires `position_m`".to_string())?;
        let p = [
            pos.first().and_then(serde_json::Value::as_f64).unwrap_or(1.4),
            pos.get(1).and_then(serde_json::Value::as_f64).unwrap_or(0.0),
            pos.get(2).and_then(serde_json::Value::as_f64).unwrap_or(0.0),
        ];
        let (_, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let mut op = serde_json::json!({
            "op": "pose",
            "target": target,
            "position_m": p,
        });
        if let Some(yaw) = act["yaw_deg"].as_f64() {
            op["yaw_deg"] = serde_json::json!(yaw);
        }
        let _ = disp
            .dispatch_tool(
                "scene.patch",
                &serde_json::json!({
                    "instruction": format!("Move {target} to [{:.2}, {:.2}, {:.2}]", p[0], p[1], p[2]),
                    "ops": [op],
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let _ = self.sync_scene_export_to_ui(cx);
        if let Some(message) = self.scene_preview_message() {
            return Ok(message);
        }
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.move_object()".into(),
            detail: format!("{target} → ({:.2}, {:.2}, {:.2})m", p[0], p[1], p[2]),
            warn: false,
        });
        Ok(format!("Moved {target} to ({:.2}, {:.2}, {:.2}) m in Nexus 3D.", p[0], p[1], p[2]))
    }

    fn agent_resize_object(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let mut targets: Vec<String> = Vec::new();
        if let Some(arr) = act.get("targets").and_then(serde_json::Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    targets.push(s.to_owned());
                }
            }
        }
        if targets.is_empty() {
            if let Some(single) = act
                .get("target")
                .or_else(|| act.get("name"))
                .or_else(|| act.get("instance"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                targets.push(single.to_owned());
            }
        }
        if targets.is_empty() {
            return Err("resize_object requires `target` or `targets`".to_string());
        }
        let dims_val = act.get("dimensions_m").or_else(|| act.get("size_m")).cloned();
        let scale_val = act.get("scale").cloned();
        if dims_val.is_none() && scale_val.is_none() {
            return Err("resize_object requires `dimensions_m` ([w,d,h] or scalar) or `scale`".to_string());
        }
        let (_, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let ops: Vec<serde_json::Value> = targets
            .iter()
            .map(|target| {
                let mut op = serde_json::json!({
                    "op": "resize_asset",
                    "target": target,
                });
                if let Some(d) = &dims_val {
                    op["dimensions_m"] = d.clone();
                } else if let Some(s) = &scale_val {
                    op["scale"] = s.clone();
                }
                op
            })
            .collect();
        let desc = if let Some(d) = &dims_val {
            if let Some(arr) = d.as_array().filter(|a| a.len() == 3) {
                let w = arr[0].as_f64().unwrap_or(0.0);
                let dp = arr[1].as_f64().unwrap_or(0.0);
                let h = arr[2].as_f64().unwrap_or(0.0);
                format!("{w:.3}×{dp:.3}×{h:.3} m")
            } else if let Some(s) = d.as_f64() {
                format!("{s:.3}×{s:.3}×{s:.3} m")
            } else {
                d.to_string()
            }
        } else {
            format!("scale {}", scale_val.as_ref().unwrap())
        };
        let _ = disp
            .dispatch_tool(
                "scene.patch",
                &serde_json::json!({
                    "instruction": format!("Resize {} to {desc}", targets.join(", ")),
                    "ops": ops,
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let _ = self.sync_scene_export_to_ui(cx);
        if let Some(message) = self.scene_preview_message() {
            return Ok(message);
        }
        let label = if targets.len() == 1 {
            targets[0].clone()
        } else {
            format!("{} objects ({})", targets.len(), targets.join(", "))
        };
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.resize_object()".into(),
            detail: format!("{label} → {desc}"),
            warn: false,
        });
        Ok(format!("Resized {label} to {desc} in Nexus 3D."))
    }

    fn agent_remove_object(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let target = act["target"]
            .as_str()
            .or_else(|| act["name"].as_str())
            .ok_or_else(|| "remove_object requires `target`".to_string())?;
        let (_, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let _ = disp
            .dispatch_tool(
                "scene.patch",
                &serde_json::json!({
                    "instruction": format!("Remove {target}"),
                    "ops": [{ "op": "remove", "target": target }],
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let count = self.sync_scene_export_to_ui(cx);
        if let Some(message) = self.scene_preview_message() {
            return Ok(message);
        }
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.remove_object()".into(),
            detail: format!("removed {target} · {count} left"),
            warn: false,
        });
        Ok(format!("Removed {target} from Nexus 3D ({count} objects left)."))
    }

    fn agent_clear_scene(&mut self, cx: &mut Cx) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let (state, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let ops: Vec<serde_json::Value> = state["instances"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|i| i["id"].as_str())
            .map(|id| serde_json::json!({ "op": "remove", "target": id }))
            .collect();
        if !ops.is_empty() {
            let _ = disp
                .dispatch_tool(
                    "scene.patch",
                    &serde_json::json!({
                        "instruction": "Clear scene",
                        "ops": ops,
                        "expected_state_rev": rev,
                    }),
                    Some(rev),
                    None,
                )
                .map_err(|e| e.to_string())?;
        }
        let _ = self.sync_scene_export_to_ui(cx);
        if let Some(message) = self.scene_preview_message() {
            return Ok(message);
        }
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.clear_scene()".into(),
            detail: "0 objects".into(),
            warn: false,
        });
        Ok("Cleared Nexus 3D scene.".into())
    }

    fn agent_resize_room(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let (_, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let (room, _) = disp
            .dispatch_tool(
                "scene.resize_room",
                &serde_json::json!({
                    "width_m": act["width_m"],
                    "depth_m": act["depth_m"],
                    "expected_state_rev": rev,
                }),
                Some(rev),
                None,
            )
            .map_err(|e| e.to_string())?;
        let _ = self.sync_scene_export_to_ui(cx);
        let [w, d] = [&room["room_m"][0], &room["room_m"][1]].map(|v| v.as_f64().unwrap_or_default());
        Ok(format!("Resized the room to {w:.2} × {d:.2} m."))
    }

    fn agent_set_environment(&mut self, act: &serde_json::Value) -> String {
        if let Some(g) = act["gravity_z"].as_f64() {
            self.nexus_gravity_z = (g as f32).clamp(-25.0, 25.0);
        }
        if let Some(f) = act["friction"].as_f64() {
            self.nexus_friction = (f as f32).clamp(0.05, 2.0);
        }
        if let Some(fx) = act["fixture"].as_str() {
            let compliant = fx.eq_ignore_ascii_case("compliant");
            self.backend
                .dispatch(Intent::Aisle(AisleAction::Fixture(compliant)));
        }
        self.persist_nexus_environment();
        let summary = format!(
            "g={:.2} m/s² · μ={:.2}",
            self.nexus_gravity_z,
            if self.nexus_friction > 0.01 { self.nexus_friction } else { 0.65 }
        );
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "nexus.set_environment()".into(),
            detail: summary.clone(),
            warn: false,
        });
        summary
    }

    fn agent_save_scene(
        &mut self,
        cx: &mut Cx,
        name: Option<&str>,
    ) -> Result<dorobot_studio_core::survey::scene::Revision, String> {
        let disp = self
            .security_dispatcher
            .clone()
            .ok_or_else(|| "Control bus not initialized".to_string())?;
        let (_, rev) = disp
            .dispatch_tool("scene.get_state", &serde_json::json!({}), None, None)
            .map_err(|e| e.to_string())?;
        let mut args = serde_json::json!({ "expected_state_rev": rev });
        if let Some(n) = name.map(str::trim).filter(|s| !s.is_empty()) {
            args["name"] = serde_json::json!(n);
        }
        let (res, _) = disp
            .dispatch_tool("scene.save_revision", &args, Some(rev), None)
            .map_err(|e| e.to_string())?;
        let _ = self.sync_scene_export_to_ui(cx);
        let pin = dorobot_studio_core::survey::scene::Revision {
            id: res["scene_id"].as_str().unwrap_or("").to_owned(),
            revision: res["revision"].as_u64().unwrap_or(1),
        };
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        self.ui
            .task_binding(cx, ids!(aisle_task.project_task))
            .browse(cx, Some(pin.clone()), robot);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "scene.save_revision()".into(),
            detail: format!("{} · rev {}", res["name"].as_str().unwrap_or("Scene"), pin.revision),
            warn: false,
        });
        Ok(pin)
    }

    fn agent_bind_task(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let instruction = act["instruction"]
            .as_str()
            .or_else(|| act["task"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Task instruction cannot be empty".to_owned())?
            .to_owned();
        let task_name = act["name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let pickup_hint = act["pickup"]
            .as_str()
            .or_else(|| act["object"].as_str())
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let surface_hint = act["surface"]
            .as_str()
            .or_else(|| act["placement"].as_str())
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let criteria: Vec<String> = act["criteria"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let survey = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let _ = survey.ensure_default_scenes();

        // Resolve target scene: explicit scene_name, current live SceneStore (saving revision if edited), or first saved scene.
        let mut candidate_pin: Option<dorobot_studio_core::survey::scene::Revision> = None;
        if let Some(sname) = act["scene_name"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(saved) = survey.scenes() {
                if let Some(found) = saved.iter().find(|s| s.name.eq_ignore_ascii_case(sname)) {
                    candidate_pin = found.reference();
                }
            }
        }
        if candidate_pin.is_none() {
            if let Some(bus) = self.control_bus.clone() {
                let (has_instances, needs_save, current_pin) = {
                    let store = bus.scene.lock().unwrap_or_else(|e| e.into_inner());
                    let exp = store.export_for_ui();
                    let insts = !exp.scene.instances.is_empty();
                    let unsaved = exp.scene.revision == 0 || exp.scene.id.is_empty();
                    let pin = exp.scene.reference();
                    (insts, unsaved, pin)
                };
                if has_instances {
                    if needs_save {
                        let sname = act["scene_name"]
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| survey.unique_scene_name("Workspace scene"));
                        candidate_pin = Some(self.agent_save_scene(cx, Some(&sname))?);
                    } else {
                        candidate_pin = self
                            .agent_save_scene(cx, act["scene_name"].as_str())
                            .ok()
                            .or(current_pin);
                    }
                }
            }
        }

        let pin = if let Some(p) = candidate_pin {
            p
        } else {
            let saved = survey.scenes().map_err(|e| e.to_string())?;
            saved
                .first()
                .and_then(|s| s.reference())
                .ok_or_else(|| {
                    if self.language == Language::Chinese {
                        "当前还没有已保存的场景。请先在「场景」页打开或保存一个场景。".to_owned()
                    } else {
                        "No saved scene available yet. Open or save a scene in Scene first.".to_owned()
                    }
                })?
        };

        let scene = survey.scene_revision(&pin).map_err(|e| e.to_string())?;
        let assets = survey.pinned_assets(&scene).map_err(|e| e.to_string())?;
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);

        let mut target_objects: Vec<String> = Vec::new();
        if let Some(arr) = act["target_objects"].as_array() {
            for v in arr {
                if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    target_objects.push(s.to_owned());
                }
            }
        } else if let Some(kw) = pickup_hint.as_deref() {
            if let Some(inst) = scene
                .instances
                .iter()
                .find(|i| i.name.to_lowercase().contains(kw))
                .or_else(|| {
                    scene.instances.iter().find(|i| {
                        kw.split_whitespace()
                            .any(|w| w.len() >= 3 && i.name.to_lowercase().contains(w))
                    })
                })
            {
                target_objects.push(inst.name.clone());
            }
        }

        let mut target_surfaces: Vec<String> = Vec::new();
        if let Some(arr) = act["target_surfaces"].as_array() {
            for v in arr {
                if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    target_surfaces.push(s.to_owned());
                }
            }
        } else if let Some(kw) = surface_hint.as_deref() {
            for inst in &scene.instances {
                if let Some(asset) = assets.get(&inst.asset) {
                    for surf in &asset.geometry.surfaces {
                        let label = format!("{} / {}", inst.name, surf.name);
                        if label.to_lowercase().contains(kw)
                            || kw
                                .split_whitespace()
                                .any(|w| w.len() >= 3 && label.to_lowercase().contains(w))
                        {
                            target_surfaces.push(label);
                            break;
                        }
                    }
                }
            }
        }

        // Save or update a first-class SavedTask document in the Task Library.
        let existing_tasks = survey.saved_tasks().unwrap_or_default();
        let desired_name = task_name.unwrap_or_else(|| {
            let trimmed: String = instruction.chars().take(36).collect();
            let base = trimmed.trim().trim_end_matches('.');
            if base.is_empty() {
                survey.unique_task_name("Task")
            } else {
                base.to_owned()
            }
        });
        let existing = existing_tasks
            .iter()
            .find(|t| t.name.eq_ignore_ascii_case(&desired_name));
        let task_doc = dorobot_studio_core::survey::task::SavedTask {
            id: existing.map(|t| t.id.clone()).unwrap_or_default(),
            revision: existing.map(|t| t.revision).unwrap_or(0),
            parent: existing.and_then(|t| t.parent.clone()),
            name: desired_name.clone(),
            robot: robot.name().to_owned(),
            scene: Some(pin.clone()),
            instruction: instruction.clone(),
            target_objects: target_objects.clone(),
            target_surfaces: target_surfaces.clone(),
            success_criteria: criteria.clone(),
            judge_predicates: existing
                .map(|t| t.judge_predicates.clone())
                .unwrap_or_default(),
            robot_start: existing.and_then(|t| t.robot_start),
            timeout_s: existing.and_then(|t| t.timeout_s),
            record_video: existing.map(|t| t.record_video).unwrap_or(true),
            video_fps: existing.map(|t| t.video_fps).unwrap_or(20),
        };
        let saved_doc = survey.save_task_doc(&task_doc, false).map_err(|e| e.to_string())?;

        let bound = survey
            .bind_general_task(
                &pin,
                robot.name(),
                &instruction,
                target_objects.clone(),
                target_surfaces.clone(),
                criteria,
            )
            .map_err(|e| e.to_string())?;
        // Bound from the task just saved: deleting that task later also removes this binding.
        let sha = survey.activate_task_from(&bound, &saved_doc.id).map_err(|e| e.to_string())?;
        self.update_bound_status();
        self.ui
            .text_input(cx, ids!(aisle_task.instruction))
            .set_text(cx, &instruction);
        let tb = self.ui.task_binding(cx, ids!(aisle_task.project_task));
        tb.browse(cx, Some(pin.clone()), robot);
        tb.set_instruction(cx, &instruction);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "task.bind_scene()".into(),
            detail: format!("{} · {} v{}", saved_doc.name, scene.name, pin.revision),
            warn: false,
        });
        Ok(if self.language == Language::Chinese {
            format!(
                "已保存并绑定任务「{}」v{}（场景：{} v{} · {}）。",
                saved_doc.name,
                saved_doc.revision,
                scene.name,
                pin.revision,
                &sha[..8]
            )
        } else {
            format!(
                "Saved & bound task '{}' v{} (scene {} v{} · {}).",
                saved_doc.name,
                saved_doc.revision,
                scene.name,
                pin.revision,
                &sha[..8]
            )
        })
    }

    fn agent_save_task(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let survey = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        let name = act["name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| survey.unique_task_name("New task"));
        let instruction = act["instruction"]
            .as_str()
            .or_else(|| act["task"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Task instruction cannot be empty".to_owned())?
            .to_owned();
        let criteria: Vec<String> = act["criteria"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let target_objects: Vec<String> = act["target_objects"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let target_surfaces: Vec<String> = act["target_surfaces"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let scene_pin = act["scene_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|sname| {
                survey
                    .scenes()
                    .ok()?
                    .into_iter()
                    .find(|s| s.name.eq_ignore_ascii_case(sname))
                    .and_then(|s| s.reference())
            })
            .or_else(|| survey.scenes().ok()?.first().and_then(|s| s.reference()));
        let existing_tasks = survey.saved_tasks().unwrap_or_default();
        let existing = existing_tasks
            .iter()
            .find(|t| t.name.eq_ignore_ascii_case(&name));
        let doc = dorobot_studio_core::survey::task::SavedTask {
            id: existing.map(|t| t.id.clone()).unwrap_or_default(),
            revision: existing.map(|t| t.revision).unwrap_or(0),
            parent: existing.and_then(|t| t.parent.clone()),
            name: name.clone(),
            robot: robot.name().to_owned(),
            scene: scene_pin.clone(),
            instruction: instruction.clone(),
            target_objects,
            target_surfaces,
            success_criteria: criteria,
            judge_predicates: existing
                .map(|t| t.judge_predicates.clone())
                .unwrap_or_default(),
            robot_start: existing.and_then(|t| t.robot_start),
            timeout_s: existing.and_then(|t| t.timeout_s),
            record_video: existing.map(|t| t.record_video).unwrap_or(true),
            video_fps: existing.map(|t| t.video_fps).unwrap_or(20),
        };
        let saved = survey.save_task_doc(&doc, false).map_err(|e| e.to_string())?;
        self.ui
            .task_binding(cx, ids!(aisle_task.project_task))
            .browse(cx, scene_pin, robot);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "task.save()".into(),
            detail: format!("{} · v{}", saved.name, saved.revision),
            warn: false,
        });
        Ok(if self.language == Language::Chinese {
            format!("已保存任务「{}」v{}。", saved.name, saved.revision)
        } else {
            format!("Saved task '{}' v{}.", saved.name, saved.revision)
        })
    }

    fn agent_delete_task(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let query = act["name"]
            .as_str()
            .or_else(|| act["id"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Specify a task name or id to delete".to_owned())?;
        let survey = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let tasks = survey.saved_tasks().map_err(|e| e.to_string())?;
        let target = tasks
            .iter()
            .find(|t| t.name.eq_ignore_ascii_case(query) || t.id.eq_ignore_ascii_case(query))
            .ok_or_else(|| format!("Saved task '{query}' not found"))?;
        survey.delete_task_doc(&target.id).map_err(|e| e.to_string())?;
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        self.ui
            .task_binding(cx, ids!(aisle_task.project_task))
            .browse(cx, None, robot);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "task.delete()".into(),
            detail: target.name.clone(),
            warn: false,
        });
        Ok(if self.language == Language::Chinese {
            format!("已删除任务「{}」。", target.name)
        } else {
            format!("Deleted task '{}'.", target.name)
        })
    }

    fn agent_select_task(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let query = act["name"]
            .as_str()
            .or_else(|| act["id"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Specify a task name or id to select".to_owned())?;
        let survey = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let tasks = survey.saved_tasks().map_err(|e| e.to_string())?;
        let target = tasks
            .iter()
            .find(|t| t.name.eq_ignore_ascii_case(query) || t.id.eq_ignore_ascii_case(query))
            .ok_or_else(|| format!("Saved task '{query}' not found"))?;
        let pin = target
            .scene
            .clone()
            .or_else(|| survey.scenes().ok()?.first().and_then(|s| s.reference()))
            .ok_or_else(|| "No saved scene available for this task".to_owned())?;
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        let bound = survey
            .bind_general_task(
                &pin,
                robot.name(),
                &target.instruction,
                target.target_objects.clone(),
                target.target_surfaces.clone(),
                target.success_criteria.clone(),
            )
            .map_err(|e| e.to_string())?;
        let _ = survey.activate_task_from(&bound, &target.id).map_err(|e| e.to_string())?;
        self.update_bound_status();
        self.ui
            .text_input(cx, ids!(aisle_task.instruction))
            .set_text(cx, &target.instruction);
        let tb = self.ui.task_binding(cx, ids!(aisle_task.project_task));
        tb.browse(cx, Some(pin), robot);
        tb.set_instruction(cx, &target.instruction);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "task.select()".into(),
            detail: target.name.clone(),
            warn: false,
        });
        Ok(if self.language == Language::Chinese {
            format!("已切换到任务「{}」。", target.name)
        } else {
            format!("Selected task '{}'.", target.name)
        })
    }

    fn agent_delete_scene(&mut self, cx: &mut Cx, act: &serde_json::Value) -> Result<String, String> {
        let query = act["name"]
            .as_str()
            .or_else(|| act["id"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Specify a scene name or id to delete".to_owned())?;
        let survey = dorobot_studio_core::survey::Survey::new(
            dorobot_studio_core::runtime::user_data().join("aisle/survey"),
        );
        let scenes = survey.scenes().map_err(|e| e.to_string())?;
        let target = scenes
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(query) || s.id.eq_ignore_ascii_case(query))
            .ok_or_else(|| format!("Saved scene '{query}' not found"))?;
        survey.delete_scene(&target.id).map_err(|e| e.to_string())?;
        let robot = self.backend.aisle().map_or(Robot::Nano, |w| w.robot);
        self.ui
            .task_binding(cx, ids!(aisle_task.project_task))
            .browse(cx, None, robot);
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "scene.delete()".into(),
            detail: target.name.clone(),
            warn: false,
        });
        Ok(if self.language == Language::Chinese {
            format!("已删除场景「{}」。", target.name)
        } else {
            format!("Deleted scene '{}'.", target.name)
        })
    }

    fn agent_prepare_task(&mut self, cx: &mut Cx, act: &serde_json::Value) {
        let task = act["task"]
            .as_str()
            .or_else(|| act["instruction"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.bound_status
                    .as_ref()
                    .map(|(_, instr)| instr.clone())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| AISLE_REFERENCE.to_owned());
        self.update_bound_status();
        self.navigate("aisle_task");
        self.task_view = TaskView::Controller;
        self.ui
            .text_input(cx, ids!(aisle_task.instruction))
            .set_text(cx, &task);
        let planner = if !self.agent_profile.connected {
            AislePlanner::Reference
        } else if self.agent_profile.runtime == dorobot_agent_bridge::RuntimeKind::Octos {
            AislePlanner::OctosDeepSeek
        } else {
            AislePlanner::Codex
        };
        let prev_prepared = self.backend.aisle().and_then(|w| w.prepared.clone());
        self.pending_task_ready_notify = Some((prev_prepared, task.clone()));
        self.agent_feed.push(AgentFeedItem::Tool {
            name: "task.prepare_controller()".into(),
            detail: task.chars().take(64).collect(),
            warn: false,
        });
        self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
            onboard_rgb: None,
            task,
            planner,
            revise: false,
        }));
    }


    pub(super) fn next_native_action_ready(&self) -> bool {
        let Some(next) = self.pending_native_actions.first() else {
            return false;
        };
        let op = next.get("op").and_then(|v| v.as_str()).unwrap_or("");
        if op == "stop_simulation" {
            return true;
        }
        if self.aisle_loop_stage != 0 {
            return false;
        }
        if is_scene_or_metadata_op(op) || !is_known_native_op(op) {
            // Scene/metadata edits (and unknown-op warnings) can run immediately even while a
            // local simulation trial is active, while still waiting for an active prepare job.
            !self
                .backend
                .aisle()
                .is_some_and(|w| w.busy() && !w.running_local_trial())
        } else {
            !self.backend.aisle().is_some_and(|w| w.busy())
        }
    }

    pub(super) fn parse_and_enqueue_aisle_actions(
        &mut self,
        text: &str,
    ) -> (String, bool, Vec<AgentFeedItem>) {
        let mut extracted_action = false;
        let mut warnings = Vec::new();
        for line in text.lines() {
            if let Some(json_str) = line.trim().strip_prefix("AISLE_ACTION:") {
                let payload = json_str.trim();
                match serde_json::from_str::<serde_json::Value>(payload) {
                    Ok(v) => {
                        if !self.turn_dispatched_actions.contains(&v) {
                            self.turn_dispatched_actions.push(v.clone());
                            self.pending_native_actions.push(v);
                        }
                        extracted_action = true;
                    }
                    Err(err) => {
                        let snippet: String = payload.chars().take(120).collect();
                        warnings.push(AgentFeedItem::Tool {
                            name: "AISLE_ACTION parse error".into(),
                            detail: format!("{err} · {snippet}"),
                            warn: true,
                        });
                    }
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
        (clean, extracted_action, warnings)
    }

    pub(super) fn execute_native_agent_actions(&mut self, cx: &mut Cx) {
        // First advance or self-heal staged prepare -> run -> evidence loop state so that a
        // manually stopped or failed prepare/run never leaves `aisle_loop_stage` stuck non-zero
        // blocking all subsequent `AISLE_ACTION` commands.
        if let Some((prev_prepared, task_text)) = self.pending_task_ready_notify.clone() {
            if let Some(w) = self.backend.aisle() {
                if !w.busy() {
                    self.pending_task_ready_notify = None;
                    if w.prepared.is_some() && w.prepared != prev_prepared {
                        let joint = w.plan["joint"].as_str().unwrap_or("left_j2_pitch");
                        let delta = w.plan["delta_rad"].as_f64().unwrap_or(0.0);
                        let kp = w.plan["kp"].as_f64().unwrap_or(14.0);
                        let kd = w.plan["kd"].as_f64().unwrap_or(0.45);
                        let bound_note = self
                            .bound_status
                            .as_ref()
                            .map(|(lbl, _)| lbl.clone())
                            .unwrap_or_else(|| i18n::text(self.language, "Active workspace"));
                        let ready_msg = if self.language == Language::Chinese {
                            format!(
                                "✓ 任务已就绪，可运行仿真（Ready to run）· 场景：{bound_note} · 控制器：{joint} ({delta:+.3} rad, Kp {kp:.1}, Kd {kd:.2})。点击「打开运行」或让我「启动仿真」即可开始。"
                            )
                        } else {
                            format!(
                                "✓ Ready to run · Scene: {bound_note} · Controller: {joint} ({delta:+.3} rad, Kp {kp:.1}, Kd {kd:.2}) for '{task_text}'. Click Open Run or ask me to start simulation."
                            )
                        };
                        if let Some(AgentFeedItem::Assistant { text, .. }) = self
                            .agent_feed
                            .iter_mut()
                            .rev()
                            .find(|i| matches!(i, AgentFeedItem::Assistant { text, .. } if text.contains("Running requested") || text.contains("正在执行")))
                        {
                            *text = ready_msg.clone();
                        } else {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: ready_msg,
                            });
                        }
                        self.persist_agent_session();
                    }
                }
            }
        }
        if let Some(w) = self.backend.aisle() {
            if self.aisle_loop_stage == 1 && !w.busy() {
                if w.prepared.is_some() && w.prepared != self.aisle_loop_prev_prepared {
                    self.aisle_loop_prev_selected = w.selected.clone();
                    self.aisle_loop_stage = 2;
                    self.navigate("aisle_run");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                    if !self.backend.aisle().is_some_and(|w| w.busy()) {
                        self.aisle_loop_stage = 0;
                    }
                } else {
                    // Prepare was stopped or failed without producing a new controller revision.
                    self.aisle_loop_stage = 0;
                }
            } else if self.aisle_loop_stage == 2 && !w.busy() {
                if w.selected != self.aisle_loop_prev_selected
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
                    } else {
                        self.agent_feed.push(AgentFeedItem::Assistant {
                            speaker: "Studio Agent".into(),
                            text: summary,
                        });
                    }
                } else {
                    // Simulation was stopped or exited before publishing evidence.
                    self.aisle_loop_stage = 0;
                }
            }
        }

        while self.next_native_action_ready() {
            let act = self.pending_native_actions.remove(0);
            let op = act.get("op").and_then(|v| v.as_str()).unwrap_or("");
            let tier = native_action_tier(op);
            if tier != SafetyTier::RequiresHumanApproval && !self.agent_profile.policy.allows(tier) {
                let detail = self.refusal_text(&AgentError::ReadOnlyPolicyBlocked(op.to_owned()));
                self.agent_feed.push(AgentFeedItem::Tool {
                    name: format!("{op}()"),
                    detail,
                    warn: true,
                });
                if let Some(disp) = &self.security_dispatcher {
                    disp.audit_agent_event(&format!("agent.{op}"), tier, "rejected:read_only_policy");
                }
                continue;
            }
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
                        onboard_rgb: None,
                        task: AISLE_REFERENCE.into(),
                        planner: AislePlanner::Reference,
                        revise: false,
                    }));
                    if !self.backend.aisle().is_some_and(|w| w.busy()) {
                        self.aisle_loop_stage = 0;
                    }
                    return;
                }
                "stop_simulation" => {
                    self.reset_aisle_loop_state();
                    self.backend.dispatch(Intent::Aisle(AisleAction::Stop));
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "run.stop_simulation()".into(),
                        detail: "stopped active simulation".into(),
                        warn: false,
                    });
                }
                "select_robot" => {
                    let req_robot = act["robot"].as_str().unwrap_or("Nano");
                    let target_robot = if req_robot.to_lowercase().contains("g1") {
                        Robot::G1
                    } else {
                        Robot::Nano
                    };
                    self.backend
                        .dispatch(Intent::Aisle(AisleAction::Select(target_robot)));
                    self.update_bound_status();
                    self.navigate("aisle_robot");
                    self.ui
                        .task_binding(cx, ids!(aisle_task.project_task))
                        .browse(cx, None, target_robot);
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "robot.select()".into(),
                        detail: target_robot.name().into(),
                        warn: false,
                    });
                }
                "save_scene" => {
                    match self.agent_save_scene(cx, act["name"].as_str()) {
                        Ok(pin) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: if self.language == Language::Chinese {
                                    format!("已保存场景修订版 v{}。", pin.revision)
                                } else {
                                    format!("Saved scene revision v{}.", pin.revision)
                                },
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "scene.save_revision()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "delete_scene" => {
                    match self.agent_delete_scene(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: summary,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "scene.delete()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "create_task" | "save_task" => {
                    self.navigate("aisle_task");
                    self.task_view = TaskView::Scene;
                    match self.agent_save_task(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: summary,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "task.save()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "select_task" => {
                    self.navigate("aisle_task");
                    self.task_view = TaskView::Scene;
                    match self.agent_select_task(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: summary,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "task.select()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "delete_task" => {
                    self.navigate("aisle_task");
                    self.task_view = TaskView::Scene;
                    match self.agent_delete_task(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: summary,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "task.delete()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "bind_task" => {
                    self.navigate("aisle_task");
                    self.task_view = TaskView::Scene;
                    match self.agent_bind_task(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Assistant {
                                speaker: "Studio Agent".into(),
                                text: summary,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "task.bind_scene()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "prepare_task" => {
                    self.agent_prepare_task(cx, &act);
                    return;
                }
                "hardware_preflight" => {
                    self.trigger_hardware_approval(act["endpoint"].as_str().unwrap_or("en0@0"));
                    return;
                }
                "start_simulation" => {
                    self.persist_nexus_environment();
                    self.update_bound_status();
                    let controller_ready = self.backend.aisle().is_some_and(|w| {
                        w.prepared.is_some()
                            && w.plan["bound_task_sha256"].as_str() == self.bound_digest.as_deref()
                    });
                    if controller_ready {
                        self.navigate("aisle_run");
                        self.backend.dispatch(Intent::Aisle(AisleAction::Run));
                    } else {
                        // Auto-prepare a matching controller first, then run Nexus 3D automatically!
                        let task = self
                            .bound_status
                            .as_ref()
                            .map(|(_, instr)| instr.clone())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(|| AISLE_REFERENCE.to_owned());
                        let planner = if !self.agent_profile.connected {
                            AislePlanner::Reference
                        } else if self.agent_profile.runtime == dorobot_agent_bridge::RuntimeKind::Octos {
                            AislePlanner::OctosDeepSeek
                        } else {
                            AislePlanner::Codex
                        };
                        self.aisle_loop_prev_prepared =
                            self.backend.aisle().and_then(|w| w.prepared.clone());
                        self.aisle_loop_prev_selected =
                            self.backend.aisle().and_then(|w| w.selected.clone());
                        self.aisle_loop_stage = 1;
                        self.navigate("aisle_task");
                        self.task_view = TaskView::Controller;
                        self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                            onboard_rgb: None,
                            task,
                            planner,
                            revise: false,
                        }));
                        if !self.backend.aisle().is_some_and(|w| w.busy()) {
                            self.aisle_loop_stage = 0;
                        }
                    }
                    return;
                }
                "add_object" => {
                    self.navigate("aisle_scene");
                    match self.agent_add_object(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.add_object()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "move_object" => {
                    self.navigate("aisle_scene");
                    match self.agent_move_object(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.move_object()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "resize_object" | "scale_object" | "resize_asset" | "scale_asset" => {
                    self.navigate("aisle_scene");
                    match self.agent_resize_object(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.resize_object()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "remove_object" => {
                    self.navigate("aisle_scene");
                    match self.agent_remove_object(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.remove_object()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "resize_room" => {
                    self.navigate("aisle_scene");
                    match self.agent_resize_room(cx, &act) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.resize_room()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "clear_scene" => {
                    self.navigate("aisle_scene");
                    match self.agent_clear_scene(cx) {
                        Ok(summary) => {
                            self.agent_feed.push(AgentFeedItem::Preview {
                                summary,
                                applied: true,
                            });
                        }
                        Err(err) => {
                            self.agent_feed.push(AgentFeedItem::Tool {
                                name: "nexus.clear_scene()".into(),
                                detail: err,
                                warn: true,
                            });
                        }
                    }
                }
                "set_environment" => {
                    let _ = self.agent_set_environment(&act);
                }
                "highlight_joint" => {
                    self.navigate("aisle_robot");
                    self.backend.dispatch(Intent::Aisle(AisleAction::Inspect));
                    return;
                }
                "patch_dora_plan_and_rerun" => {
                    let sid = act["scenario_id"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .or_else(|| {
                            self.backend
                                .aisle()
                                .and_then(|w| w.evidence["scenario_id"].as_str())
                                .map(str::to_owned)
                        })
                        .unwrap_or_default();
                    if sid.is_empty() {
                        self.agent_feed.push(AgentFeedItem::Tool {
                            name: "aisle.patch_dora_plan_and_rerun()".into(),
                            detail: "missing scenario_id".into(),
                            warn: true,
                        });
                        return;
                    }
                    let summary = act["summary"]
                        .as_str()
                        .unwrap_or("patched L2 plan.json")
                        .to_owned();
                    let aisle_root = dorobot_studio_core::runtime::user_data().join("aisle");
                    let user_skill_dir = aisle_root
                        .join("dora_skill_factory")
                        .join("skills")
                        .join(&sid);
                    // If the frozen skill currently lives only in the workspace repo, clone its
                    // directory into user_data first so patching overrides cleanly without dirtying git.
                    if !user_skill_dir.is_dir() {
                        let repo_skill_dir = dorobot_studio_core::runtime::root()
                            .join("tools")
                            .join("dora_skill_factory")
                            .join("skills")
                            .join(&sid);
                        let _ = std::fs::create_dir_all(&user_skill_dir);
                        if repo_skill_dir.is_dir() {
                            if let Ok(entries) = std::fs::read_dir(&repo_skill_dir) {
                                for e in entries.flatten() {
                                    let p = e.path();
                                    if p.is_file() {
                                        if let Some(name) = p.file_name() {
                                            let _ = std::fs::copy(&p, user_skill_dir.join(name));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let mut wrote_plan = false;
                    let plan_val: Option<serde_json::Value> = if act["plan"].is_object() {
                        Some(act["plan"].clone())
                    } else if let Some(pp) = act["plan_path"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        std::fs::read_to_string(pp)
                            .ok()
                            .and_then(|s| serde_json::from_str(&s).ok())
                    } else {
                        None
                    };
                    if let Some(pv) = plan_val {
                        let _ = std::fs::create_dir_all(&user_skill_dir);
                        let plan_path = user_skill_dir.join("plan.json");
                        if plan_path.is_file() {
                            let _ = std::fs::copy(&plan_path, user_skill_dir.join("plan.before_fix.json"));
                        }
                        if let Ok(pretty) = serde_json::to_string_pretty(&pv) {
                            if std::fs::write(&plan_path, pretty).is_ok() {
                                wrote_plan = true;
                            }
                        }
                    }
                    dorobot_studio_core::studio_state::request_dora_action(
                        dorobot_studio_core::studio_state::PendingDoraAction::RerunLiveSkill {
                            scenario_id: sid.clone(),
                        },
                    );
                    self.navigate("aisle_run");
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "aisle.patch_dora_plan_and_rerun()".into(),
                        detail: if self.language == Language::Chinese {
                            if wrote_plan {
                                format!("{sid} · 已写入修复版 plan.json（{summary}）并启动实时 3D 复测")
                            } else {
                                format!("{sid} · 已启动实时 3D 复测（{summary}）")
                            }
                        } else if wrote_plan {
                            format!("{sid} · patched plan.json ({summary}) and started live 3D re-run")
                        } else {
                            format!("{sid} · started live 3D re-run ({summary})")
                        },
                        warn: false,
                    });
                    return;
                }
                "launch_rsi_repair" => {
                    let sid = act["scenario_id"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .or_else(|| {
                            self.backend
                                .aisle()
                                .and_then(|w| w.evidence["scenario_id"].as_str())
                                .map(str::to_owned)
                        })
                        .unwrap_or_default();
                    if sid.is_empty() {
                        self.agent_feed.push(AgentFeedItem::Tool {
                            name: "aisle.launch_rsi_repair()".into(),
                            detail: "missing scenario_id".into(),
                            warn: true,
                        });
                        return;
                    }
                    let rounds = act["rounds"].as_u64().unwrap_or(2).clamp(1, 8) as usize;
                    let gate_trials = act["gate_trials"].as_u64().unwrap_or(3).clamp(1, 10) as usize;
                    let perturb_xy = act["perturb_xy_m"].as_f64().unwrap_or(0.02).clamp(0.0, 0.08);
                    let warm_start = act["warm_start"].as_bool().unwrap_or(true);
                    let summary = act["summary"]
                        .as_str()
                        .unwrap_or("warm-started RSI repair")
                        .to_owned();
                    let now_ms = dorobot_studio_core::api::rsi_experiments::now_unix_ms();
                    let spec_id = dorobot_studio_core::api::rsi_experiments::sanitize_exp_id(
                        &format!("fix_{sid}_{}", (now_ms / 1000) % 10000),
                    );
                    let spec = dorobot_studio_core::api::rsi_experiments::RsiExperimentSpec {
                        schema: dorobot_studio_core::api::rsi_experiments::EXPERIMENT_SPEC_SCHEMA.to_owned(),
                        id: spec_id.clone(),
                        name: if self.language == Language::Chinese {
                            format!("AI 修复 · {sid}")
                        } else {
                            format!("AI Repair · {sid}")
                        },
                        created_at_ms: now_ms,
                        updated_at_ms: now_ms,
                        is_template: false,
                        scenarios: vec![sid.clone()],
                        architecture: "l2".to_owned(),
                        outer_agent: match self.agent_profile.runtime {
                            RuntimeKind::Antigravity => "agy".to_owned(),
                            RuntimeKind::ClaudeCode => "claude".to_owned(),
                            RuntimeKind::Octos => "octos".to_owned(),
                            RuntimeKind::Codex => "codex".to_owned(),
                        },
                        reasoning_effort: "high".to_owned(),
                        distill_mode: "auto".to_owned(),
                        perception_mode: "rust".to_owned(),
                        execution_target: "sim".to_owned(),
                        max_rounds: rounds,
                        explore_rounds: 1,
                        warm_start,
                        curriculum: true,
                        gate_trials,
                        gate_ratio: 0.67,
                        perturb_xy_m: perturb_xy,
                        perturb_yaw_deg: 3.0,
                        early_stop: true,
                        record_mp4: false,
                        auto_freeze: true,
                        enable_arp_probe: true,
                        gate_evaluator: "octos".to_owned(),
                        substep_fast_verify: true,
                        student_generalize: false,
                        max_workers: 1,
                    };
                    dorobot_studio_core::studio_state::request_dora_action(
                        dorobot_studio_core::studio_state::PendingDoraAction::LaunchRsiExperiment {
                            spec,
                        },
                    );
                    self.navigate("aisle_run");
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: "aisle.launch_rsi_repair()".into(),
                        detail: if self.language == Language::Chinese {
                            format!("{sid} · 已投递自进化修复实验 {spec_id}（R{rounds} × T{gate_trials} · {summary}）")
                        } else {
                            format!("{sid} · dispatched RSI repair {spec_id} (R{rounds} × T{gate_trials} · {summary})")
                        },
                        warn: false,
                    });
                    return;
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
                    let planner = if self.agent_profile.runtime == RuntimeKind::Octos {
                        AislePlanner::OctosDeepSeek
                    } else {
                        AislePlanner::Codex
                    };
                    self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                        onboard_rgb: None,
                        task: repair_task,
                        planner,
                        revise: true,
                    }));
                    if !self.backend.aisle().is_some_and(|w| w.busy()) {
                        self.aisle_loop_stage = 0;
                    }
                    return;
                }
                "diagnose_evidence" => {
                    let failed = self
                        .backend
                        .aisle()
                        .is_some_and(|w| w.evidence["task_success"].as_bool() == Some(false));
                    if failed && self.agent_profile.policy.allows(SafetyTier::ComputeJob) {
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
                        let planner = if self.agent_profile.runtime == RuntimeKind::Octos {
                            AislePlanner::OctosDeepSeek
                        } else {
                            AislePlanner::Codex
                        };
                        self.backend.dispatch(Intent::Aisle(AisleAction::Prepare {
                            onboard_rgb: None,
                            task: repair_task,
                            planner,
                            revise: true,
                        }));
                        if !self.backend.aisle().is_some_and(|w| w.busy()) {
                            self.aisle_loop_stage = 0;
                        }
                        return;
                    } else {
                        self.navigate("aisle_evidence");
                    }
                }
                other => {
                    self.agent_feed.push(AgentFeedItem::Tool {
                        name: format!("Unsupported action: {}", if other.is_empty() { "(missing op)" } else { other }),
                        detail: format!("Ignored unsupported AISLE_ACTION op: {act}"),
                        warn: true,
                    });
                }
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_and_stop_ops_classify_correctly() {
        assert!(is_scene_or_metadata_op("resize_object"));
        assert!(is_scene_or_metadata_op("scale_object"));
        assert!(is_scene_or_metadata_op("save_scene"));
        assert!(!is_scene_or_metadata_op("start_simulation"));
        assert!(!is_scene_or_metadata_op("prepare_task"));
        assert!(is_known_native_op("resize_object"));
        assert!(is_known_native_op("stop_simulation"));
        assert!(!is_known_native_op("nonexistent_op"));
        assert_eq!(native_action_tier("stop_simulation"), SafetyTier::ComputeJob);
        assert_eq!(native_action_tier("resize_object"), SafetyTier::DraftMutation);
    }
}
