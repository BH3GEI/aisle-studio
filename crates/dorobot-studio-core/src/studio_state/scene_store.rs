//! Lifted `SceneStore` and `SurveyStore` (ADR 0003 Phase 2, D4.1–D4.4).
//!
//! Operates purely on `dorobot-studio-core::survey` domain types and disk revisions with zero
//! Makepad `&mut Cx` coupling. Every mutation increments a monotonic `state_rev: u64` for
//! optimistic CAS concurrency and emits `UiInvalidation` so the 3D Makepad viewport redraws on the
//! next frame via `SignalToUI`.

use crate::survey::{
    asset::{Asset, Dimension, Origin, PhysicalAsset, Shape, Unit},
    mesh::{import_mesh, Mesh, Mode, Tool as MeshTool},
    scene::{
        agent_edit::{changed_ids, EditSource},
        validation::Support,
        viewport::{self, Camera, Viewport},
        Instance, Revision, RuleProperty, Scene, SceneEditor, SceneRule, StartArea,
    },
    Survey,
};
use dorobot_agent_bridge::{
    AgentCommand, AgentControllable, AgentError, ApplyMode, CommandResult, SafetyTier, ToolSpec,
    UiInvalidation,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// Lightweight 3D viewport overlay flags shared between UI toggles and `scene.set_viewport_overlays`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportOverlays {
    pub axes: bool,
    pub colliders: bool,
    pub camera_fov: bool,
}

impl Default for ViewportOverlays {
    fn default() -> Self {
        Self {
            axes: true,
            colliders: false,
            camera_fov: false,
        }
    }
}

/// A staged preview transaction held before `resolve_tx(commit = true | false)`.
#[derive(Clone, Debug)]
pub struct StagedSceneTx {
    pub tx_id: String,
    pub base_rev: u64,
    pub summary: String,
    pub candidate: Scene,
    pub affected_ids: Vec<String>,
    pub edit_source: EditSource,
    pending_assets: Vec<Asset>,
}

/// Snapshot exported to `SceneEditorPane` whenever `SceneStore` mutates.
#[derive(Clone, Debug)]
pub struct SceneUiExport {
    pub scene: Scene,
    pub pinned: HashMap<Revision, Asset>,
    pub catalog: Vec<Asset>,
    pub selected_id: Option<String>,
    pub candidate: Option<Scene>,
    pub preview_id: Option<String>,
    pub overlays: ViewportOverlays,
    pub state_rev: u64,
}

/// What the Scene page has open and selected, in a few values. Unlike [`SceneUiExport`] it
/// copies neither the scene nor its assets, so it can be read on every frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelectionBrief {
    pub scene_name: String,
    pub object_count: usize,
    pub selected: Option<SelectedObject>,
}

/// The selected object as the operator sees it in the properties panel.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedObject {
    pub name: String,
    pub position_m: [f64; 3],
    pub yaw_deg: f64,
    /// `None` when the asset the object uses is not loaded.
    pub asset_name: Option<String>,
    /// Current asset bounding dimensions in metres `[width, depth, height]`.
    pub dimensions_m: Option<[f64; 3]>,
}

/// UI-decoupled lifted store for the `Scene` stage (ADR 0003 D4.1).
pub struct SceneStore {
    aisle_root: PathBuf,
    survey: Survey,
    editor: SceneEditor,
    pinned: HashMap<Revision, Asset>,
    catalog: Vec<Asset>,
    selected_id: Option<String>,
    overlays: ViewportOverlays,
    staged: BTreeMap<String, StagedSceneTx>,
    robot_reach_m: f64,
    head_pose: Option<[f64; 6]>,
    state_rev: u64,
}

impl SceneStore {
    pub fn new(aisle_root: PathBuf) -> Self {
        let survey = Survey::new(aisle_root.join("survey"));
        let catalog = survey.assets().unwrap_or_default();
        let mut pinned = HashMap::new();
        for asset in &catalog {
            pinned.insert(
                Revision {
                    id: asset.id.clone(),
                    revision: asset.revision,
                },
                asset.clone(),
            );
        }
        Self {
            aisle_root,
            survey,
            editor: SceneEditor::default(),
            pinned,
            catalog,
            selected_id: None,
            overlays: ViewportOverlays::default(),
            staged: BTreeMap::new(),
            robot_reach_m: 0.95,
            head_pose: None,
            state_rev: 1,
        }
    }

    pub fn set_robot_reach_m(&mut self, reach_m: f64) {
        if reach_m.is_finite() && reach_m > 0.1 {
            self.robot_reach_m = reach_m;
        }
    }

    pub fn survey(&self) -> &Survey {
        &self.survey
    }

    pub fn scene(&self) -> &Scene {
        &self.editor.scene
    }

    pub fn pinned(&self) -> &HashMap<Revision, Asset> {
        &self.pinned
    }

    pub fn overlays(&self) -> ViewportOverlays {
        self.overlays
    }

    /// Synchronize a manual edit performed directly in Makepad `SceneEditorPane` into `SceneStore`,
    /// bumping `state_rev` so any in-flight stale agent command fails fast with `ConflictStaleRevision`.
    /// Guarded by `expected_base_rev`: returns `None` without modifying state if a concurrent socket
    /// mutation already advanced `state_rev`, signaling the caller to pull from `SceneStore` instead.
    pub fn sync_from_ui(
        &mut self,
        expected_base_rev: Option<u64>,
        scene: Scene,
        pinned: HashMap<Revision, Asset>,
        catalog: Vec<Asset>,
        selected_id: Option<String>,
    ) -> Option<u64> {
        if let Some(base) = expected_base_rev {
            if self.state_rev != base {
                return None;
            }
        }
        let scene_changed = self.editor.scene != scene;
        if scene_changed {
            if self.editor.scene.id != scene.id {
                self.editor.open(scene);
            } else {
                self.editor.change(scene);
            }
            self.pinned.extend(pinned);
            self.catalog = catalog;
            self.selected_id = selected_id;
            self.staged.clear();
            self.state_rev += 1;
        } else if self.selected_id != selected_id {
            // Viewport selection changes (including SceneEditorPane::sync's default first-object
            // selection after applying an MCP store export) do not mutate scene geometry: update
            // selected_id without pushing a duplicate undo frame, dropping staged previews, or
            // bumping state_rev behind external MCP clients' optimistic CAS.
            self.selected_id = selected_id;
        }
        Some(self.state_rev)
    }

    /// Export current canonical scene state for the Makepad `SceneEditorPane` to display.
    pub fn selection_brief(&self) -> SelectionBrief {
        let scene = &self.editor.scene;
        let selected = self
            .selected_id
            .as_ref()
            .and_then(|id| scene.instances.iter().find(|i| &i.id == id))
            .map(|inst| {
                let asset = self.pinned.get(&inst.asset);
                SelectedObject {
                    name: inst.name.clone(),
                    position_m: inst.position_m,
                    yaw_deg: inst.yaw_deg,
                    asset_name: asset.map(|a| a.name.clone()),
                    dimensions_m: asset.and_then(asset_dimensions_m),
                }
            });
        SelectionBrief { scene_name: scene.name.clone(), object_count: scene.instances.len(), selected }
    }

    pub fn preview_id(&self) -> Option<&str> {
        self.staged.values().next_back().map(|s| s.tx_id.as_str())
    }

    pub fn export_for_ui(&self) -> SceneUiExport {
        let preview = self.staged.values().next_back();
        let mut pinned = self.pinned.clone();
        if let Some(tx) = preview {
            for asset in &tx.pending_assets {
                pinned.insert(
                    Revision {
                        id: asset.id.clone(),
                        revision: asset.revision,
                    },
                    asset.clone(),
                );
            }
        }
        SceneUiExport {
            scene: self.editor.scene.clone(),
            pinned,
            catalog: self.catalog.clone(),
            selected_id: self.selected_id.clone(),
            candidate: preview.map(|tx| tx.candidate.clone()),
            preview_id: preview.map(|tx| tx.tx_id.clone()),
            overlays: self.overlays,
            state_rev: self.state_rev,
        }
    }

    /// Open a saved scene revision (or default empty scene) directly into `SceneStore`.
    /// The Scene pane lets the operator adjust instance poses during review.
    /// Keep asset pins and provenance from the staged command authoritative.
    pub fn resolve_editor_preview(
        &mut self,
        tx_id: &str,
        rev: u64,
        commit: bool,
        scene: &Scene,
    ) -> Result<CommandResult, AgentError> {
        if !commit && self.staged.contains_key(tx_id) {
            let cur = self.state_rev;
            return self.resolve_tx(tx_id, cur, false);
        }
        if commit && self.state_rev == rev {
            if let Some(tx) = self.staged.get_mut(tx_id).filter(|tx| tx.base_rev == rev) {
                let mut candidate = tx.candidate.clone();
                let mut edits = Vec::new();
                for inst in &mut candidate.instances {
                    let Some(changed) = scene
                        .instances
                        .iter()
                        .find(|i| i.id == inst.id && i.asset == inst.asset)
                    else {
                        return Err(AgentError::InvalidArgs("Preview selection changed".into()));
                    };
                    if !changed.position_m.iter().all(|v| v.is_finite())
                        || !changed.yaw_deg.is_finite()
                    {
                        return Err(AgentError::InvalidArgs("Preview pose must be finite".into()));
                    }
                    if changed.position_m != inst.position_m || changed.yaw_deg != inst.yaw_deg {
                        inst.position_m = changed.position_m;
                        inst.yaw_deg = changed.yaw_deg;
                        edits.push(inst.id.clone());
                    }
                }
                let affected = changed_ids(&self.editor.scene, &candidate);
                if let Some(source) = candidate.edit_history.last_mut() {
                    source.operator_adjusted = edits;
                    source.affected.clone_from(&affected);
                }
                tx.candidate = candidate;
                tx.affected_ids = affected;
            }
        }
        self.resolve_tx(tx_id, rev, commit)
    }

    pub fn open_scene_revision(&mut self, pin: &Revision) -> Result<u64, AgentError> {
        let scene = self
            .survey
            .scene_revision(pin)
            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
        let pinned = self
            .survey
            .pinned_assets(&scene)
            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
        self.pinned.extend(pinned);
        self.reload_catalog();
        self.editor.open(scene);
        self.selected_id = self.editor.scene.instances.first().map(|i| i.id.clone());
        self.staged.clear();
        self.state_rev += 1;
        Ok(self.state_rev)
    }

    /// Reload saved asset catalog from disk without resetting the working scene.
    pub fn reload_catalog(&mut self) {
        if let Ok(assets) = self.survey.assets() {
            for asset in &assets {
                self.pinned.insert(
                    Revision {
                        id: asset.id.clone(),
                        revision: asset.revision,
                    },
                    asset.clone(),
                );
            }
            self.catalog = assets;
        }
    }

    fn resolve_asset(&self, selector: &str) -> Result<Asset, AgentError> {
        let needle = selector.trim();
        if needle.is_empty() {
            return Err(AgentError::InvalidArgs("asset selector is empty".into()));
        }
        if let Some(a) = self.catalog.iter().find(|a| a.id == needle) {
            return Ok(a.clone());
        }
        let matches: Vec<_> = self
            .catalog
            .iter()
            .filter(|a| a.name.eq_ignore_ascii_case(needle))
            .collect();
        match matches.as_slice() {
            [only] => Ok((*only).clone()),
            [] => Err(AgentError::InvalidArgs(format!(
                "no asset found matching `{needle}`"
            ))),
            many => Err(AgentError::InvalidArgs(format!(
                "ambiguous asset name `{needle}`; matching IDs: {}",
                many.iter()
                    .map(|a| a.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    fn resolve_instance_idx(scene: &Scene, selector: &str) -> Result<usize, AgentError> {
        let needle = selector.trim();
        if needle.is_empty() {
            return Err(AgentError::InvalidArgs("instance selector is empty".into()));
        }
        if let Some(idx) = scene.instances.iter().position(|i| i.id == needle) {
            return Ok(idx);
        }
        let exact: Vec<usize> = scene
            .instances
            .iter()
            .enumerate()
            .filter(|(_, i)| i.name.eq_ignore_ascii_case(needle))
            .map(|(idx, _)| idx)
            .collect();
        match exact.as_slice() {
            [idx] => Ok(*idx),
            [] => Err(AgentError::InvalidArgs(format!(
                "no scene object matching `{needle}`"
            ))),
            many => {
                let ids: Vec<_> = many
                    .iter()
                    .map(|&idx| format!("{} ({})", scene.instances[idx].name, scene.instances[idx].id))
                    .collect();
                Err(AgentError::InvalidArgs(format!(
                    "ambiguous object `{needle}`; disambiguate with one of: {}",
                    ids.join(", ")
                )))
            }
        }
    }

    fn world_aabb(inst: &Instance, asset: Option<&Asset>) -> Option<([f64; 3], [f64; 3])> {
        let asset = asset?;
        if asset.geometry.colliders.is_empty() {
            return None;
        }
        let (sin, cos) = inst.yaw_deg.to_radians().sin_cos();
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in &asset.geometry.colliders {
            let cx = inst.position_m[0] + cos * c.center_m[0] - sin * c.center_m[1];
            let cy = inst.position_m[1] + sin * c.center_m[0] + cos * c.center_m[1];
            let cz = inst.position_m[2] + c.center_m[2];
            let hx = 0.5 * (cos.abs() * c.size_m[0] + sin.abs() * c.size_m[1]);
            let hy = 0.5 * (sin.abs() * c.size_m[0] + cos.abs() * c.size_m[1]);
            let hz = 0.5 * c.size_m[2];
            lo[0] = lo[0].min(cx - hx);
            lo[1] = lo[1].min(cy - hy);
            lo[2] = lo[2].min(cz - hz);
            hi[0] = hi[0].max(cx + hx);
            hi[1] = hi[1].max(cy + hy);
            hi[2] = hi[2].max(cz + hz);
        }
        Some((lo, hi))
    }

    fn validation_issues_json(scene: &Scene, pinned: &HashMap<Revision, Asset>) -> Vec<Value> {
        scene
            .issues(pinned)
            .into_iter()
            .map(|issue| {
                let name = scene
                    .instances
                    .iter()
                    .find(|i| i.id == issue.instance)
                    .map(|i| i.name.clone())
                    .unwrap_or_default();
                json!({
                    "instance_id": issue.instance,
                    "instance_name": name,
                    "message": issue.message,
                })
            })
            .collect()
    }

    fn build_snapshot(&self) -> Value {
        let scene = &self.editor.scene;
        let [rx, ry, _] = scene.registration.robot_xy_yaw;
        let instances: Vec<Value> = scene
            .instances
            .iter()
            .map(|inst| {
                let asset = self.pinned.get(&inst.asset);
                let aabb = Self::world_aabb(inst, asset).map(|(lo, hi)| json!({"min": lo, "max": hi}));
                let dist_robot = (inst.position_m[0] - rx).hypot(inst.position_m[1] - ry);
                let physics = asset.map(|a| {
                    json!({
                        "material": a.physics.material.value,
                        "appearance": a.physics.appearance.value,
                        "mass_kg": a.physics.mass_kg.value,
                        "friction": a.physics.friction.value,
                        "restitution": a.physics.restitution.value,
                        "movable": a.physics.movable.value,
                        "graspable": a.physics.graspable.value,
                        "shape": a.physics.shape,
                    })
                });
                let surfaces: Vec<Value> = asset
                    .map(|a| {
                        a.geometry
                            .surfaces
                            .iter()
                            .map(|s| {
                                json!({
                                    "name": s.name,
                                    "center_m": s.center_m,
                                    "size_m": s.size_m,
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({
                    "id": inst.id,
                    "name": inst.name,
                    "asset": inst.asset,
                    "position_m": inst.position_m,
                    "rotation_deg": [0.0, 0.0, inst.yaw_deg],
                    "yaw_deg": inst.yaw_deg,
                    "dimensions_m": asset.and_then(asset_dimensions_m),
                    "aabb_world_m": aabb,
                    "physics": physics,
                    "collider_count": asset.map_or(0, |a| a.geometry.colliders.len()),
                    "surfaces": surfaces,
                    "support": inst.support,
                    "collection": inst.collection,
                    "start_area": inst.start_area,
                    "distance_from_robot_m": (dist_robot * 1000.0).round() / 1000.0,
                    "within_robot_reach": dist_robot <= self.robot_reach_m,
                })
            })
            .collect();
        let catalog: Vec<Value> = self
            .catalog
            .iter()
            .map(|a| {
                json!({
                    "id": a.id,
                    "revision": a.revision,
                    "name": a.name,
                    "category": a.category,
                    "shape": a.physics.shape,
                    "dimensions_m": asset_dimensions_m(a),
                    "appearance": a.physics.appearance.value,
                    "movable": a.physics.movable.value,
                    "graspable": a.physics.graspable.value,
                    "surfaces": a.geometry.surfaces.iter().map(|s| s.name.clone()).collect::<Vec<_>>(),
                })
            })
            .collect();
        let issues = Self::validation_issues_json(scene, &self.pinned);
        let staged: Vec<Value> = self
            .staged
            .values()
            .map(|tx| {
                json!({
                    "tx_id": tx.tx_id,
                    "summary": tx.summary,
                    "affected_ids": tx.affected_ids,
                })
            })
            .collect();
        json!({
            "state_rev": self.state_rev,
            "scene_id": scene.id,
            "revision": scene.revision,
            "name": scene.name,
            "room_m": scene.room_m,
            "registration": scene.registration,
            "robot_reach_m": self.robot_reach_m,
            "selected_id": self.selected_id,
            "instances": instances,
            "instance_count": scene.instances.len(),
            "catalog": catalog,
            "rules": scene.rules,
            "viewport_overlays": self.overlays,
            "staged_previews": staged,
            "validation_issues": issues,
            "issue_count": issues.len(),
        })
    }

    fn op_create_asset(&mut self, args: &Value) -> Result<Value, AgentError> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AgentError::InvalidArgs("missing non-empty `name`".into()))?;
        let dims = parse_vec3(args.get("dimensions_m"), [0.5, 0.5, 0.5])?;
        if dims.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(AgentError::InvalidArgs(
                "`dimensions_m` values must be positive finite metres".into(),
            ));
        }
        let shape = match args
            .get("shape")
            .and_then(Value::as_str)
            .unwrap_or("box")
            .to_ascii_lowercase()
            .as_str()
        {
            "four_leg_table" | "table" => Shape::FourLegTable,
            "cylinder" | "can" | "bottle" | "mug" => Shape::Cylinder,
            "sphere" | "ball" | "apple" => Shape::Sphere,
            "capsule" | "sock" | "pill" => Shape::Capsule,
            "hollow_bin" | "bin" | "basket" | "crate" => Shape::HollowBin,
            "soft_cloth" | "cloth" | "garment" | "towel" | "shirt" => Shape::SoftCloth,
            _ => Shape::Box,
        };
        let phys_v = args.get("physics").unwrap_or(&Value::Null);
        let mut physics = PhysicalAsset::default();
        physics.shape = shape;
        if let Some(m) = phys_v.get("material").and_then(Value::as_str) {
            physics.material.edit(m.to_owned());
        }
        let appearance = args
            .get("appearance")
            .and_then(Value::as_str)
            .or_else(|| phys_v.get("appearance").and_then(Value::as_str));
        if let Some(app) = appearance {
            physics.appearance.edit(app.to_owned());
        }
        if let Some(f) = phys_v.get("friction").and_then(Value::as_f64) {
            physics.friction.edit(f);
        }
        if let Some(r) = phys_v.get("restitution").and_then(Value::as_f64) {
            physics.restitution.edit(r);
        }
        if let Some(m) = phys_v.get("movable").and_then(Value::as_bool) {
            physics.movable.edit(m);
        }
        if let Some(g) = phys_v.get("graspable").and_then(Value::as_bool) {
            physics.graspable.edit(g);
            if g {
                physics.movable.edit(true);
            }
        }
        if let Some(mass) = phys_v.get("mass_kg").and_then(Value::as_f64) {
            physics.mass_kg.edit(Some(mass));
        } else if physics.movable.value {
            physics.mass_kg.edit(Some(0.25));
        }
        if let Some(sname) = args
            .get("surface_name")
            .and_then(Value::as_str)
            .or_else(|| {
                args.get("surfaces")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
            })
        {
            physics.surface_name.edit(sname.to_owned());
        }

        let category = args
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or(if shape == Shape::FourLegTable {
                "Furniture"
            } else if physics.graspable.value {
                "Manipulable"
            } else {
                "Object"
            })
            .to_owned();

        let draft = Asset {
            name: name.to_owned(),
            category,
            dimensions: dims.map(|value| {
                Some(Dimension {
                    value,
                    unit: Unit::M,
                    provenance: Origin::Operator,
                })
            }),
            physics,
            ..Default::default()
        };
        let saved = self
            .survey
            .save_asset(&draft)
            .map_err(|e| AgentError::InvalidArgs(format!("save_asset failed: {e}")))?;
        let pin = Revision {
            id: saved.id.clone(),
            revision: saved.revision,
        };
        self.pinned.insert(pin.clone(), saved.clone());
        self.reload_catalog();
        self.state_rev += 1;
        Ok(json!({
            "asset": {
                "id": saved.id,
                "revision": saved.revision,
                "name": saved.name,
                "shape": saved.physics.shape,
                "surfaces": saved.geometry.surfaces.iter().map(|s| s.name.clone()).collect::<Vec<_>>(),
                "collider_count": saved.geometry.colliders.len(),
            },
            "state_rev": self.state_rev,
        }))
    }

    fn op_import_mesh(&mut self, args: &Value) -> Result<Value, AgentError> {
        let path_str = args
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| AgentError::InvalidArgs("missing `path`".into()))?;
        let path = Path::new(path_str);
        let parts = import_mesh(path)
            .map_err(|e| AgentError::InvalidArgs(format!("mesh import failed: {e}")))?;
        let (part_name, mesh) = parts
            .into_iter()
            .next()
            .ok_or_else(|| AgentError::InvalidArgs("imported mesh file contained no geometry".into()))?;
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or(part_name);
        let mut physics = PhysicalAsset::default();
        if let Some(p) = args.get("physics") {
            if let Some(m) = p.get("movable").and_then(Value::as_bool) {
                physics.movable.edit(m);
            }
            if let Some(g) = p.get("graspable").and_then(Value::as_bool) {
                physics.graspable.edit(g);
            }
            if let Some(f) = p.get("friction").and_then(Value::as_f64) {
                physics.friction.edit(f);
            }
            if let Some(mass) = p.get("mass_kg").and_then(Value::as_f64) {
                physics.mass_kg.edit(Some(mass));
            }
        }
        let draft = Asset {
            name,
            category: "Imported mesh".into(),
            physics,
            mesh: Some(mesh),
            ..Default::default()
        };
        let saved = self
            .survey
            .import_mesh_asset(&draft)
            .map_err(|e| AgentError::InvalidArgs(format!("import_mesh_asset failed: {e}")))?;
        let pin = Revision {
            id: saved.id.clone(),
            revision: saved.revision,
        };
        self.pinned.insert(pin, saved.clone());
        self.reload_catalog();
        self.state_rev += 1;
        Ok(json!({
            "asset_id": saved.id,
            "revision": saved.revision,
            "name": saved.name,
            "collider_count": saved.geometry.colliders.len(),
            "state_rev": self.state_rev,
        }))
    }

    fn op_patch(&mut self, cmd: &AgentCommand) -> Result<Value, AgentError> {
        let ops = cmd
            .args
            .get("ops")
            .and_then(Value::as_array)
            .ok_or_else(|| AgentError::InvalidArgs("missing `ops` array".into()))?;
        if ops.is_empty() {
            return Err(AgentError::InvalidArgs("`ops` must contain at least one operation".into()));
        }
        let before = self.editor.scene.clone();
        let mut next = before.clone();
        let mut pinned = self.pinned.clone();
        let mut pending_assets = Vec::new();
        let mut created_ids: Vec<String> = Vec::new();
        let mut op_notes: Vec<String> = Vec::new();

        for op_v in ops {
            let kind = op_v
                .get("op")
                .or_else(|| op_v.get("action"))
                .and_then(Value::as_str)
                .ok_or_else(|| AgentError::InvalidArgs("each op requires `op` string".into()))?;
            match kind {
                "add" => {
                    let asset_sel = op_v
                        .get("asset")
                        .or_else(|| op_v.get("asset_id"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`add` requires `asset`".into()))?;
                    let asset = self.resolve_asset(asset_sel)?;
                    let pos = parse_vec3(op_v.get("position_m").or_else(|| op_v.get("xyz_m")), [0.0, 0.0, 0.0])?;
                    let id = next
                        .place(&asset, pos)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    let inst = next.instances.last_mut().unwrap();
                    if let Some(yaw) = op_v.get("yaw_deg").and_then(Value::as_f64) {
                        inst.yaw_deg = yaw;
                    }
                    if let Some(name) = op_v.get("name").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                        inst.name = name.trim().to_owned();
                    }
                    if let Some(col) = op_v.get("collection").and_then(Value::as_str) {
                        inst.collection = Some(col.trim().to_owned());
                    }
                    pinned.insert(
                        Revision {
                            id: asset.id.clone(),
                            revision: asset.revision,
                        },
                        asset,
                    );
                    created_ids.push(id.clone());
                    op_notes.push(format!("add {}", inst.name));
                }
                "translate" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`translate` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let delta = parse_vec3(op_v.get("delta_m").or_else(|| op_v.get("xyz_m")), [0.0, 0.0, 0.0])?;
                    for (p, d) in next.instances[idx].position_m.iter_mut().zip(delta) {
                        *p += d;
                    }
                    op_notes.push(format!("translate {}", next.instances[idx].name));
                }
                "rotate" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`rotate` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let dyaw = op_v
                        .get("yaw_deg")
                        .or_else(|| op_v.get("delta_deg"))
                        .and_then(Value::as_f64)
                        .ok_or_else(|| AgentError::InvalidArgs("`rotate` requires `yaw_deg`".into()))?;
                    next.instances[idx].yaw_deg += dyaw;
                    op_notes.push(format!("rotate {}", next.instances[idx].name));
                }
                "pose" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`pose` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    if let Some(pos_v) = op_v.get("position_m").or_else(|| op_v.get("xyz_m")) {
                        next.instances[idx].position_m = parse_vec3(Some(pos_v), next.instances[idx].position_m)?;
                    }
                    if let Some(yaw) = op_v.get("yaw_deg").and_then(Value::as_f64) {
                        next.instances[idx].yaw_deg = yaw;
                    }
                    op_notes.push(format!("pose {}", next.instances[idx].name));
                }
                "relative" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`relative` requires `target`".into()))?;
                    let anchor_sel = op_v
                        .get("anchor")
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`relative` requires `anchor`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let anchor_idx = Self::resolve_instance_idx(&next, anchor_sel)?;
                    let offset = parse_vec3(op_v.get("offset_m").or_else(|| op_v.get("xyz_m")), [0.0, 0.0, 0.0])?;
                    let base = next.instances[anchor_idx].position_m;
                    next.instances[idx].position_m = [base[0] + offset[0], base[1] + offset[1], base[2] + offset[2]];
                    op_notes.push(format!("relative {}", next.instances[idx].name));
                }
                "snap" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`snap` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let target_id = next.instances[idx].id.clone();
                    let support = if let Some(anchor_sel) = op_v.get("anchor").and_then(Value::as_str) {
                        let anchor_idx = Self::resolve_instance_idx(&next, anchor_sel)?;
                        let surface = op_v
                            .get("surface")
                            .and_then(Value::as_str)
                            .unwrap_or("tabletop")
                            .to_owned();
                        Some(Support {
                            instance: next.instances[anchor_idx].id.clone(),
                            surface,
                        })
                    } else {
                        None
                    };
                    next.snap_to(&target_id, support, &pinned)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    op_notes.push(format!("snap {}", next.instances[idx].name));
                }
                "remove" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`remove` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let removed = next.instances.remove(idx);
                    next.rules.retain(|r| r.instance.as_ref() != Some(&removed.id));
                    op_notes.push(format!("remove {}", removed.name));
                }
                "rename" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`rename` requires `target`".into()))?;
                    let new_name = op_v
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| AgentError::InvalidArgs("`rename` requires non-empty `name`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    next.instances[idx].name = new_name.to_owned();
                    op_notes.push(format!("rename -> {new_name}"));
                }
                "set_collection" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`set_collection` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let id = next.instances[idx].id.clone();
                    let col = op_v.get("collection").and_then(Value::as_str);
                    next.move_to_collection(&id, col)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    op_notes.push(format!("set_collection {}", next.instances[idx].name));
                }
                "scale_asset" | "resize_asset" | "resize" | "resize_object" | "scale_object" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .or_else(|| op_v.get("name"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs(format!("`{kind}` requires `target`")))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let pin = &next.instances[idx].asset;
                    let mut asset = match pinned.get(pin) {
                        Some(a) => a.clone(),
                        None => self
                            .survey
                            .asset_revision(pin)
                            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?,
                    };
                    let cur_m = asset_dimensions_m(&asset).unwrap_or([0.1, 0.1, 0.1]);
                    let target_dims = parse_positive_vec3_or_scalar(
                        op_v.get("dimensions_m").or_else(|| op_v.get("size_m")),
                        "dimensions_m",
                    )?;
                    let scale_factor = parse_positive_vec3_or_scalar(op_v.get("scale"), "scale")?;
                    let (new_dims_m, factor) = if let Some(raw_dims) = target_dims {
                        let clamped = [
                            raw_dims[0].clamp(0.005, 20.0),
                            raw_dims[1].clamp(0.005, 20.0),
                            raw_dims[2].clamp(0.005, 20.0),
                        ];
                        let f = [
                            if cur_m[0] > 1e-6 { clamped[0] / cur_m[0] } else { 1.0 },
                            if cur_m[1] > 1e-6 { clamped[1] / cur_m[1] } else { 1.0 },
                            if cur_m[2] > 1e-6 { clamped[2] / cur_m[2] } else { 1.0 },
                        ];
                        (clamped, f)
                    } else if let Some(f) = scale_factor {
                        let clamped = [
                            (cur_m[0] * f[0]).clamp(0.005, 20.0),
                            (cur_m[1] * f[1]).clamp(0.005, 20.0),
                            (cur_m[2] * f[2]).clamp(0.005, 20.0),
                        ];
                        let eff_f = [
                            if cur_m[0] > 1e-6 { clamped[0] / cur_m[0] } else { f[0] },
                            if cur_m[1] > 1e-6 { clamped[1] / cur_m[1] } else { f[1] },
                            if cur_m[2] > 1e-6 { clamped[2] / cur_m[2] } else { f[2] },
                        ];
                        (clamped, eff_f)
                    } else {
                        return Err(AgentError::InvalidArgs(format!(
                            "`{kind}` requires `dimensions_m` ([w,d,h] or scalar) or `scale` ([sx,sy,sz] or scalar)"
                        )));
                    };
                    for axis in 0..3 {
                        asset.dimensions[axis] = Some(Dimension {
                            value: new_dims_m[axis],
                            unit: Unit::M,
                            provenance: Origin::Operator,
                        });
                    }
                    if let Some(mesh) = &mut asset.mesh {
                        for v in &mut mesh.vertices {
                            v[0] *= factor[0];
                            v[1] *= factor[1];
                            v[2] *= factor[2];
                        }
                    }
                    let saved = self
                        .survey
                        .plan_revision(&asset, &pending_assets)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    let new_pin = Revision {
                        id: saved.id.clone(),
                        revision: saved.revision,
                    };
                    pinned.insert(new_pin.clone(), saved.clone());
                    pending_assets.push(saved);
                    next.instances[idx].asset = new_pin;
                    op_notes.push(format!(
                        "{kind} {} ({:.3}x{:.3}x{:.3}m)",
                        next.instances[idx].name, new_dims_m[0], new_dims_m[1], new_dims_m[2]
                    ));
                }
                "set_asset_physics" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`set_asset_physics` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let pin = &next.instances[idx].asset;
                    let mut asset = match pinned.get(pin) {
                        Some(a) => a.clone(),
                        None => self
                            .survey
                            .asset_revision(pin)
                            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?,
                    };
                    if let Some(mass) = op_v.get("mass_kg").and_then(Value::as_f64) {
                        asset.physics.mass_kg.edit(Some(mass));
                    }
                    if let Some(f) = op_v.get("friction").and_then(Value::as_f64) {
                        asset.physics.friction.edit(f);
                    }
                    if let Some(r) = op_v.get("restitution").and_then(Value::as_f64) {
                        asset.physics.restitution.edit(r);
                    }
                    if let Some(m) = op_v.get("movable").and_then(Value::as_bool) {
                        asset.physics.movable.edit(m);
                    }
                    if let Some(g) = op_v.get("graspable").and_then(Value::as_bool) {
                        asset.physics.graspable.edit(g);
                    }
                    let saved = self
                        .survey
                        .plan_revision(&asset, &pending_assets)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    let new_pin = Revision {
                        id: saved.id.clone(),
                        revision: saved.revision,
                    };
                    pinned.insert(new_pin.clone(), saved.clone());
                    pending_assets.push(saved);
                    next.instances[idx].asset = new_pin;
                    op_notes.push(format!("set_asset_physics {}", next.instances[idx].name));
                }
                "edit_mesh" => {
                    let sel = op_v
                        .get("target")
                        .or_else(|| op_v.get("instance"))
                        .and_then(Value::as_str)
                        .ok_or_else(|| AgentError::InvalidArgs("`edit_mesh` requires `target`".into()))?;
                    let idx = Self::resolve_instance_idx(&next, sel)?;
                    let pin = &next.instances[idx].asset;
                    let mut asset = match pinned.get(pin) {
                        Some(a) => a.clone(),
                        None => self
                            .survey
                            .asset_revision(pin)
                            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?,
                    };
                    let mut mesh = asset
                        .mesh
                        .clone()
                        .unwrap_or_else(|| Mesh::from_boxes(&asset.geometry.colliders));
                    let tool = match op_v.get("tool").and_then(Value::as_str).unwrap_or("scale") {
                        "move" => MeshTool::Move,
                        "rotate" => MeshTool::Rotate,
                        "extrude" => MeshTool::Extrude,
                        "inset" => MeshTool::Inset,
                        "bevel" => MeshTool::Bevel,
                        _ => MeshTool::Scale,
                    };
                    let axis = op_v.get("axis").and_then(Value::as_u64).unwrap_or(2) as usize;
                    let amount = op_v.get("amount").and_then(Value::as_f64).unwrap_or(1.0);
                    let mut selection = mesh.all(Mode::Face);
                    mesh.edit(&mut selection, tool, axis.min(3), amount)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    asset.mesh = Some(mesh);
                    let saved = self
                        .survey
                        .plan_revision(&asset, &pending_assets)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    let new_pin = Revision {
                        id: saved.id.clone(),
                        revision: saved.revision,
                    };
                    pinned.insert(new_pin.clone(), saved.clone());
                    pending_assets.push(saved);
                    next.instances[idx].asset = new_pin;
                    op_notes.push(format!("edit_mesh {}", next.instances[idx].name));
                }
                other => {
                    return Err(AgentError::InvalidArgs(format!(
                        "unsupported scene.patch op `{other}`"
                    )));
                }
            }
        }

        let affected = changed_ids(&before, &next);
        let instruction = cmd
            .args
            .get("instruction")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| op_notes.join(", "));
        let edit_source = EditSource {
            tx_id: Some(cmd.tx_id.clone()),
            provider: cmd.provenance.runtime.display_name().to_owned(),
            model: Some(cmd.provenance.model.clone()),
            instruction: instruction.clone(),
            request_sha256: (!cmd.provenance.prompt_sha256.is_empty())
                .then(|| cmd.provenance.prompt_sha256.clone()),
            reply_sha256: None,
            bindings: Vec::new(),
            proposed_operations: Vec::new(),
            affected: affected.clone(),
            operator_adjusted: Vec::new(),
        };
        next.edit_history.push(edit_source.clone());

        let issues = Self::validation_issues_json(&next, &pinned);
        let preview = cmd.mode == ApplyMode::PreviewOnly
            || matches!(
                cmd.args["apply_mode"].as_str(),
                Some("preview" | "preview_only")
            );
        if preview {
            self.state_rev += 1;
            self.staged.clear();
            self.staged.insert(
                cmd.tx_id.clone(),
                StagedSceneTx {
                    tx_id: cmd.tx_id.clone(),
                    base_rev: self.state_rev,
                    summary: instruction,
                    candidate: next,
                    affected_ids: affected.clone(),
                    edit_source,
                    pending_assets,
                },
            );
            Ok(json!({
                "status": "preview_staged",
                "tx_id": cmd.tx_id,
                "created_ids": created_ids,
                "affected_ids": affected,
                "validation_issues": issues,
                "issue_count": issues.len(),
                "state_rev": self.state_rev,
            }))
        } else {
            self.survey
                .publish_revisions(&pending_assets)
                .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
            self.pinned = pinned;
            if !pending_assets.is_empty() {
                self.reload_catalog();
            }
            self.editor.change(next);
            if let Some(last_id) = created_ids.last() {
                self.selected_id = Some(last_id.clone());
            }
            self.staged.clear();
            self.state_rev += 1;
            Ok(json!({
                "status": "committed",
                "tx_id": cmd.tx_id,
                "created_ids": created_ids,
                "affected_ids": affected,
                "validation_issues": issues,
                "issue_count": issues.len(),
                "state_rev": self.state_rev,
            }))
        }
    }

    pub(super) fn update_head_pose(
        &mut self,
        robot: &str,
        joints: &BTreeMap<String, f64>,
    ) -> Result<(), AgentError> {
        use dorobot_nexus_native::{
            kinematics::{NanoKinematics, Transform3},
            vision::OnboardCameraId,
        };
        self.head_pose = None;
        if robot != "Nano" {
            return Err(AgentError::InvalidArgs(
                "No registered head camera for this robot".into(),
            ));
        }
        let kin = NanoKinematics::from_urdf_path(&crate::api::aisle::Robot::Nano.model())
            .map_err(|e| AgentError::Protocol(e.to_string()))?;
        let q =
            kin.names
                .iter()
                .map(|name| {
                    joints.get(name).copied().ok_or_else(|| {
                        AgentError::InvalidArgs(format!("Missing preview joint {name}"))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
        let head = OnboardCameraId::Head
            .base_from_camera_gl(&kin, &q)
            .map_err(|e| AgentError::Protocol(e.to_string()))?;
        let [x, y, yaw] = self.editor.scene.registration.robot_xy_yaw;
        let world = Transform3::from_xyz_rpy([x, y, 0.], [0., 0., yaw.to_radians()]).mul(&head);
        // OpenGL eye coordinates are +X right, +Y up, -Z forward.
        let r = world.rot;
        self.head_pose = Some([
            world.pos[0],
            world.pos[1],
            world.pos[2],
            (-r[2][0]).atan2(r[2][1]).to_degrees(),
            r[2][2].clamp(-1., 1.).asin().to_degrees(),
            (-r[1][2]).atan2(-r[0][2]).to_degrees(),
        ]);
        Ok(())
    }

    fn op_render_view(&self, args: &Value) -> Result<Value, AgentError> {
        let view = args.get("view").and_then(Value::as_str).unwrap_or("top");
        let scene = &self.editor.scene;
        let (camera, pose) = match view {
            "top" => (Camera::new(scene.room_m, true), None),
            "iso" | "perspective" => (Camera::architectural(scene.room_m, 2.4), None),
            name => {
                let pose = if name == "robot_head" {
                    self.head_pose
                } else {
                    scene.registration.fixed_cameras.get(name).copied()
                }
                .ok_or_else(|| AgentError::InvalidArgs(format!("Unknown camera {name}")))?;
                (Camera::registered(pose), Some(pose))
            }
        };
        let mut flags = self.overlays;
        if let Some(values) = args.get("overlays") {
            flags = ViewportOverlays {
                axes: false,
                colliders: false,
                camera_fov: false,
            };
            for value in values
                .as_array()
                .ok_or_else(|| AgentError::InvalidArgs("Expected an array of overlays".into()))?
            {
                match value.as_str() {
                    Some("axes") => flags.axes = true,
                    Some("colliders") => flags.colliders = true,
                    Some("camera_fov") => flags.camera_fov = true,
                    _ => return Err(AgentError::InvalidArgs(format!("Unknown overlay {value}"))),
                }
            }
        }
        let mut frame = Viewport::render(scene, &self.pinned, camera, self.selected_id.as_deref());
        let mut overlays = Vec::new();
        if flags.axes {
            overlays.push("axes");
            if camera.homogeneous([0.; 3])[3] >= viewport::NEAR_W {
                frame.gizmo(camera, [0.; 3]);
            }
        }
        if flags.colliders {
            overlays.push("colliders");
            frame.collider_outlines(scene, &self.pinned, camera);
        }
        if flags.camera_fov {
            overlays.push("camera_fov");
            for (name, &eye) in &scene.registration.fixed_cameras {
                if name != view {
                    frame.camera_frustum(camera, eye);
                }
            }
        }
        let dir = self.aisle_root.join("agent-renders");
        fs::create_dir_all(&dir)
            .map_err(|e| AgentError::Protocol(format!("create render dir: {e}")))?;
        let safe_view: String = view
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let digest = dorobot_nexus_native::sha256_bytes(frame.image.as_raw());
        let path = dir.join(format!(
            "scene-{safe_view}-r{}-{}.png",
            self.state_rev,
            &digest[..16]
        ));
        frame
            .image
            .save(&path)
            .map_err(|e| AgentError::Protocol(format!("write render PNG: {e}")))?;
        let bytes_len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Ok(json!({
            "path": path.to_string_lossy(),
            "view": view,
            "camera_pose6":pose,
            "projection": if view == "robot_head" { "nominal_urdf_head" } else if pose.is_some() { "registered" } else { "editor" },
            "width": viewport::WIDTH,
            "height": viewport::HEIGHT,
            "bytes_len": bytes_len,
            "overlays": overlays,
            "state_rev": self.state_rev,
        }))
    }
}

impl AgentControllable for SceneStore {
    fn snapshot(&self) -> Value {
        self.build_snapshot()
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("scene.get_state", "scene", "Return full metric scene state, instances, world AABBs, physics, catalog, registration, overlays, validation_issues, and state_rev.", json!({"type":"object","properties":{}})),
            spec_ro("scene.validate", "scene", "Run collision, support, room-bounds, and robot reach validation on the active scene.", json!({"type":"object","properties":{}})),
            spec_ro("scene.render_view", "scene", "Render a PNG viewport snapshot (`top`, `iso`, `robot_head`, or fixed camera name) for multimodal visual inspection.", json!({"type":"object","properties":{"view":{"type":"string"},"overlays":{"type":"array","items":{"type":"string"}}}})),
            spec_mut("scene.create_asset", "scene", "Create and persist a parametric Box or FourLegTable asset revision in the survey library.", json!({"type":"object","properties":{"name":{"type":"string"},"shape":{"type":"string"},"dimensions_m":{"type":"array"},"physics":{"type":"object"},"surface_name":{"type":"string"},"appearance":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["name","expected_state_rev"]})),
            spec_mut("scene.import_mesh", "scene", "Import a local OBJ/STL/GLB mesh into the survey asset library.", json!({"type":"object","properties":{"path":{"type":"string"},"name":{"type":"string"},"physics":{"type":"object"},"expected_state_rev":{"type":"integer"}},"required":["path","expected_state_rev"]})),
            spec_mut("scene.patch", "scene", "Apply typed scene mutations (add, translate, rotate, pose, relative, snap, remove, rename, set_collection, resize_asset, scale_asset, set_asset_physics, edit_mesh) with automatic validation. `resize_asset`/`scale_asset` accept `target` and either `dimensions_m` ([w,d,h] or scalar) or `scale` ([sx,sy,sz] or scalar).", json!({"type":"object","properties":{"ops":{"type":"array"},"instruction":{"type":"string"},"apply_mode":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["ops","expected_state_rev"]})),
            spec_mut("scene.resolve_preview", "scene", "Commit or discard a staged scene preview transaction by tx_id.", json!({"type":"object","properties":{"tx_id":{"type":"string"},"commit":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["tx_id","commit","expected_state_rev"]})),
            spec_mut("scene.set_viewport_overlays", "scene", "Toggle XYZ Axes, Colliders, and Camera FOV 3D viewport overlays.", json!({"type":"object","properties":{"axes":{"type":"boolean"},"colliders":{"type":"boolean"},"camera_fov":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_mut("scene.resize_room", "scene", "Resize room floor dimensions in metres.", json!({"type":"object","properties":{"width_m":{"type":"number"},"depth_m":{"type":"number"},"expected_state_rev":{"type":"integer"}},"required":["width_m","depth_m","expected_state_rev"]})),
            spec_mut("scene.set_robot_start", "scene", "Set the robot start floor pose (x_m, y_m, yaw_deg) inside the room.", json!({"type":"object","properties":{"x_m":{"type":"number"},"y_m":{"type":"number"},"yaw_deg":{"type":"number"},"expected_state_rev":{"type":"integer"}},"required":["x_m","y_m","yaw_deg","expected_state_rev"]})),
            spec_mut("scene.set_fixed_camera", "scene", "Upsert or remove a room-registered fixed camera pose [x,y,z,r,p,y].", json!({"type":"object","properties":{"name":{"type":"string"},"pose6":{"type":"array"},"remove":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["name","expected_state_rev"]})),
            spec_mut("scene.set_start_area", "scene", "Configure or clear a randomized start area on an object.", json!({"type":"object","properties":{"target":{"type":"string"},"support":{"type":"object"},"bounds_m":{"type":"array"},"clear":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["target","expected_state_rev"]})),
            spec_mut("scene.upsert_rule", "scene", "Add, update, or remove a SceneRule domain randomization range.", json!({"type":"object","properties":{"name":{"type":"string"},"property":{"type":"string"},"instance":{"type":"string"},"range":{"type":"array"},"remove":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["name","expected_state_rev"]})),
            spec_mut("scene.select_and_frame", "scene", "Select an instance by ID or name and frame it in the 3D viewport.", json!({"type":"object","properties":{"target":{"type":"string"},"expected_state_rev":{"type":"integer"}},"required":["target","expected_state_rev"]})),
            spec_mut("scene.save_revision", "scene", "Persist an immutable scene revision to disk (`scenes/<id>/<rev>.json`). A `name` that differs from the open scene's name saves a new scene and leaves the original unchanged; pass `save_as: false` to rename the open scene instead.", json!({"type":"object","properties":{"name":{"type":"string"},"save_as":{"type":"boolean"},"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_mut("scene.undo", "scene", "Undo the last scene edit transaction.", json!({"type":"object","properties":{"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
            spec_mut("scene.redo", "scene", "Redo the previously undone scene edit transaction.", json!({"type":"object","properties":{"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_scene".into()],
            refresh_pipeline_badges: true,
            refresh_viewport: true,
        };
        let payload = match cmd.op.as_str() {
            "scene.get_state" => {
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = false;
                self.build_snapshot()
            }
            "scene.validate" => {
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = false;
                let issues = Self::validation_issues_json(&self.editor.scene, &self.pinned);
                json!({
                    "valid": issues.is_empty(),
                    "issue_count": issues.len(),
                    "validation_issues": issues,
                    "state_rev": self.state_rev,
                })
            }
            "scene.render_view" => {
                inv.refresh_pipeline_badges = false;
                inv.refresh_viewport = false;
                self.op_render_view(&cmd.args)?
            }
            "scene.create_asset" => self.op_create_asset(&cmd.args)?,
            "scene.import_mesh" => self.op_import_mesh(&cmd.args)?,
            "scene.patch" => self.op_patch(cmd)?,
            "scene.resolve_preview" => {
                let tx_id = cmd
                    .args
                    .get("tx_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `tx_id`".into()))?;
                let commit = cmd
                    .args
                    .get("commit")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let expected = cmd.expected_state_rev.unwrap_or(self.state_rev);
                return self.resolve_tx(tx_id, expected, commit);
            }
            "scene.set_viewport_overlays" => {
                if let Some(v) = cmd.args.get("axes").and_then(Value::as_bool) {
                    self.overlays.axes = v;
                }
                if let Some(v) = cmd.args.get("colliders").and_then(Value::as_bool) {
                    self.overlays.colliders = v;
                }
                if let Some(v) = cmd.args.get("camera_fov").and_then(Value::as_bool) {
                    self.overlays.camera_fov = v;
                }
                let prev_rev = self.state_rev;
                self.state_rev += 1;
                // Viewport overlays do not modify scene geometry; keep staged proposals
                // resolvable (Apply or Discard) across overlay toggles.
                for tx in self.staged.values_mut() {
                    if tx.base_rev == prev_rev {
                        tx.base_rev = self.state_rev;
                    }
                }
                json!({ "viewport_overlays": self.overlays, "state_rev": self.state_rev })
            }
            "scene.resize_room" => {
                let w = cmd
                    .args
                    .get("width_m")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `width_m`".into()))?;
                let d = cmd
                    .args
                    .get("depth_m")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `depth_m`".into()))?;
                if !w.is_finite() || !d.is_finite() || w <= 0.5 || d <= 0.5 {
                    return Err(AgentError::InvalidArgs("room dimensions must be > 0.5 m".into()));
                }
                let mut next = self.editor.scene.clone();
                next.room_m = [w, d];
                next.registration
                    .check(next.room_m)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.editor.change(next);
                self.state_rev += 1;
                json!({ "room_m": self.editor.scene.room_m, "state_rev": self.state_rev })
            }
            "scene.set_robot_start" => {
                let x = cmd
                    .args
                    .get("x_m")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `x_m`".into()))?;
                let y = cmd
                    .args
                    .get("y_m")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `y_m`".into()))?;
                let yaw = cmd
                    .args
                    .get("yaw_deg")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `yaw_deg`".into()))?;
                let mut next = self.editor.scene.clone();
                next.registration.robot_xy_yaw = [x, y, yaw];
                next.registration
                    .check(next.room_m)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.editor.change(next);
                self.state_rev += 1;
                json!({
                    "robot_xy_yaw": self.editor.scene.registration.robot_xy_yaw,
                    "state_rev": self.state_rev,
                })
            }
            "scene.set_fixed_camera" => {
                let name = cmd
                    .args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `name`".into()))?;
                if matches!(name, "top" | "iso" | "perspective" | "robot_head") {
                    return Err(AgentError::InvalidArgs(
                        "Camera name is reserved for a built-in view".into(),
                    ));
                }
                let mut next = self.editor.scene.clone();
                if cmd.args.get("remove").and_then(Value::as_bool) == Some(true) {
                    next.registration.fixed_cameras.remove(name);
                } else {
                    let arr = cmd
                        .args
                        .get("pose6")
                        .and_then(Value::as_array)
                        .filter(|a| a.len() == 6)
                        .ok_or_else(|| AgentError::InvalidArgs("missing 6-element `pose6`".into()))?;
                    let mut pose = [0.0; 6];
                    for (i, v) in arr.iter().enumerate() {
                        pose[i] = v
                            .as_f64()
                            .ok_or_else(|| AgentError::InvalidArgs("non-numeric `pose6` entry".into()))?;
                    }
                    next.registration.fixed_cameras.insert(name.to_owned(), pose);
                }
                next.registration
                    .check(next.room_m)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.editor.change(next);
                self.state_rev += 1;
                json!({
                    "fixed_cameras": self.editor.scene.registration.fixed_cameras,
                    "state_rev": self.state_rev,
                })
            }
            "scene.set_start_area" => {
                let target = cmd
                    .args
                    .get("target")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `target`".into()))?;
                let mut next = self.editor.scene.clone();
                let idx = Self::resolve_instance_idx(&next, target)?;
                if cmd.args.get("clear").and_then(Value::as_bool) == Some(true) {
                    next.instances[idx].start_area = None;
                } else {
                    let support = cmd
                        .args
                        .get("support")
                        .and_then(|v| serde_json::from_value::<Support>(v.clone()).ok());
                    let bounds_m = cmd
                        .args
                        .get("bounds_m")
                        .and_then(|v| serde_json::from_value::<[[f64; 2]; 2]>(v.clone()).ok());
                    let area = StartArea { support, bounds_m };
                    next.start_area_outline(&next.instances[idx], &area, &self.pinned)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    next.instances[idx].start_area = Some(area);
                }
                self.editor.change(next);
                self.state_rev += 1;
                json!({ "target": target, "state_rev": self.state_rev })
            }
            "scene.upsert_rule" => {
                let name = cmd
                    .args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| AgentError::InvalidArgs("missing `name`".into()))?;
                let mut next = self.editor.scene.clone();
                next.rules.retain(|r| r.name != name);
                if cmd.args.get("remove").and_then(Value::as_bool) != Some(true) {
                    let prop = match cmd.args.get("property").and_then(Value::as_str).unwrap_or("x") {
                        "x" => RuleProperty::X,
                        "y" => RuleProperty::Y,
                        "z" => RuleProperty::Z,
                        "yaw" => RuleProperty::Yaw,
                        "friction" => RuleProperty::Friction,
                        "ambient" => RuleProperty::Ambient,
                        other => return Err(AgentError::InvalidArgs(format!("unknown rule property `{other}`"))),
                    };
                    let range_arr = cmd
                        .args
                        .get("range")
                        .and_then(Value::as_array)
                        .filter(|a| a.len() == 2)
                        .ok_or_else(|| AgentError::InvalidArgs("missing 2-element `range`".into()))?;
                    let range = [
                        range_arr[0].as_f64().ok_or_else(|| AgentError::InvalidArgs("invalid range[0]".into()))?,
                        range_arr[1].as_f64().ok_or_else(|| AgentError::InvalidArgs("invalid range[1]".into()))?,
                    ];
                    let instance = if prop == RuleProperty::Ambient {
                        None
                    } else {
                        let sel = cmd
                            .args
                            .get("instance")
                            .and_then(Value::as_str)
                            .ok_or_else(|| AgentError::InvalidArgs("non-ambient rule requires `instance`".into()))?;
                        let idx = Self::resolve_instance_idx(&next, sel)?;
                        Some(next.instances[idx].id.clone())
                    };
                    let rule = SceneRule {
                        name: name.to_owned(),
                        property: prop,
                        instance,
                        range,
                    };
                    rule.check(&next)
                        .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                    next.rules.push(rule);
                }
                self.editor.change(next);
                self.state_rev += 1;
                json!({ "rules": self.editor.scene.rules, "state_rev": self.state_rev })
            }
            "scene.select_and_frame" => {
                let target = cmd
                    .args
                    .get("target")
                    .and_then(Value::as_str)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `target`".into()))?;
                let idx = Self::resolve_instance_idx(&self.editor.scene, target)?;
                let id = self.editor.scene.instances[idx].id.clone();
                let name = self.editor.scene.instances[idx].name.clone();
                self.selected_id = Some(id.clone());
                self.state_rev += 1;
                json!({ "selected_id": id, "selected_name": name, "state_rev": self.state_rev })
            }
            "scene.save_revision" => {
                let mut draft = self.editor.scene.clone();
                let mut new_name = false;
                if let Some(name) = cmd
                    .args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    new_name = draft.reference().is_some() && name != draft.name.trim();
                    draft.name = name.to_owned();
                }
                // A new name for a scene that is already in the library saves a new scene and
                // leaves the original (its name and its revisions) as it was. Renaming the open
                // scene has to be asked for in so many words: `save_as: false`.
                let save_as = cmd.args.get("save_as").and_then(Value::as_bool).unwrap_or(new_name);
                let saved = self
                    .survey
                    .save_scene(&draft, save_as)
                    .map_err(|e| AgentError::InvalidArgs(format!("save_scene failed: {e}")))?;
                let issues = Self::validation_issues_json(&saved, &self.pinned);
                self.editor.scene = saved.clone();
                self.staged.clear();
                self.state_rev += 1;
                inv.pages.push("aisle_task".into());
                json!({
                    "scene_id": saved.id,
                    "revision": saved.revision,
                    "name": saved.name,
                    "instance_count": saved.instances.len(),
                    "issue_count": issues.len(),
                    "state_rev": self.state_rev,
                })
            }
            "scene.undo" => {
                let before_count = self.editor.scene.instances.len();
                self.editor.undo();
                self.staged.clear();
                self.state_rev += 1;
                json!({
                    "undone": true,
                    "before_instance_count": before_count,
                    "instance_count": self.editor.scene.instances.len(),
                    "state_rev": self.state_rev,
                })
            }
            "scene.redo" => {
                self.editor.redo();
                self.staged.clear();
                self.state_rev += 1;
                json!({
                    "redone": true,
                    "instance_count": self.editor.scene.instances.len(),
                    "state_rev": self.state_rev,
                })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        tx_id: &str,
        expected_state_rev: u64,
        commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        let tx = self
            .staged
            .get(tx_id)
            .cloned()
            .ok_or_else(|| AgentError::InvalidArgs(format!("unknown staged tx `{tx_id}`")))?;
        if commit && tx.base_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(tx.base_rev),
                current: self.state_rev,
            });
        }
        if commit {
            self.survey
                .publish_revisions(&tx.pending_assets)
                .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
            for a in &tx.pending_assets {
                self.pinned.insert(
                    Revision {
                        id: a.id.clone(),
                        revision: a.revision,
                    },
                    a.clone(),
                );
            }
            if !tx.pending_assets.is_empty() {
                self.reload_catalog();
            }
            self.editor.change(tx.candidate);
        }
        self.staged.clear();
        self.state_rev += 1;
        let issues = Self::validation_issues_json(&self.editor.scene, &self.pinned);
        Ok(CommandResult {
            payload: json!({
                "tx_id": tx_id,
                "status": if commit { "applied" } else { "discarded" },
                "affected_ids": tx.affected_ids,
                "issue_count": issues.len(),
                "state_rev": self.state_rev,
            }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation {
                pages: vec!["aisle_scene".into()],
                refresh_pipeline_badges: true,
                refresh_viewport: true,
            },
        })
    }
}

/// UI-decoupled lifted store for `Scene -> Photos & Assets` (`SurveyPane`, ADR 0003 D4.1).
pub struct SurveyStore {
    survey: Survey,
    active_photo_id: Option<String>,
    draft: Asset,
    proposals: Vec<Value>,
    state_rev: u64,
}

impl SurveyStore {
    pub fn new(aisle_root: PathBuf) -> Self {
        let survey = Survey::new(aisle_root.join("survey"));
        let active_photo_id = survey
            .list()
            .ok()
            .and_then(|list| list.first().map(|p| p.id.clone()));
        Self {
            survey,
            active_photo_id,
            draft: Asset::default(),
            proposals: Vec::new(),
            state_rev: 1,
        }
    }
}

impl AgentControllable for SurveyStore {
    fn snapshot(&self) -> Value {
        let photos = self.survey.list().unwrap_or_default();
        json!({
            "state_rev": self.state_rev,
            "photo_count": photos.len(),
            "photos": photos,
            "active_photo_id": self.active_photo_id,
            "draft": {
                "name": self.draft.name,
                "category": self.draft.category,
                "shape": self.draft.physics.shape,
                "dimensions": self.draft.dimensions,
                "physics": self.draft.physics,
            },
            "pending_proposals": self.proposals,
        })
    }

    fn state_rev(&self) -> u64 {
        self.state_rev
    }

    fn tool_specs(&self) -> Vec<ToolSpec> {
        vec![
            spec_ro("survey.get_state", "survey", "List imported room photos, active photo, current AssetEditor draft, and pending proposals.", json!({"type":"object","properties":{}})),
            spec_mut("survey.propose_asset_from_photos", "survey", "Propose a template linked to verified photos. For coplanar estimates mark a reference line and object axes in pixels on the first photo. Unmeasured dimensions remain null.", json!({"type":"object","properties":{"photo_ids":{"type":"array","items":{"type":"string"}},"instruction":{"type":"string"},"ruler_m":{"type":"number"},"reference_px":{"type":"array"},"axis_lines_px":{"type":"object","properties":{"width":{"type":"array"},"depth":{"type":"array"},"height":{"type":"array"}}},"expected_state_rev":{"type":"integer"}},"required":["photo_ids","instruction","expected_state_rev"]})),
            spec_mut("survey.update_asset_draft", "survey", "Update fields on the active AssetEditor draft (name, shape, dimensions_m, physics).", json!({"type":"object","properties":{"fields":{"type":"object"},"expected_state_rev":{"type":"integer"}},"required":["fields","expected_state_rev"]})),
            spec_mut("survey.commit_asset_revision", "survey", "Commit the current AssetEditor draft as an immutable asset revision in the catalog.", json!({"type":"object","properties":{"expected_state_rev":{"type":"integer"}},"required":["expected_state_rev"]})),
        ]
    }

    fn execute_command(&mut self, cmd: &AgentCommand) -> Result<CommandResult, AgentError> {
        let mut inv = UiInvalidation {
            pages: vec!["aisle_scene".into()],
            refresh_pipeline_badges: false,
            refresh_viewport: false,
        };
        let payload = match cmd.op.as_str() {
            "survey.get_state" => self.snapshot(),
            "survey.propose_asset_from_photos" => {
                let instruction = cmd
                    .args
                    .get("instruction")
                    .and_then(Value::as_str)
                    .unwrap_or("Surveyed object");
                let ids = cmd.args["photo_ids"]
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| {
                        AgentError::InvalidArgs("Supply at least one imported photo ID".into())
                    })?;
                let photos = self
                    .survey
                    .list()
                    .map_err(|e| AgentError::Protocol(e.to_string()))?;
                let sources = ids
                    .iter()
                    .map(|id| {
                        let photo = photos
                            .iter()
                            .find(|p| id.as_str() == Some(p.id.as_str()))
                            .ok_or_else(|| {
                                AgentError::InvalidArgs(format!("Unknown survey photo {id}"))
                            })?;
                        self.survey
                            .verify_source(photo)
                            .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                        Ok(photo)
                    })
                    .collect::<Result<Vec<_>, AgentError>>()?;
                let first = sources[0];
                let ruler_m = cmd
                    .args
                    .get("ruler_m")
                    .map(|v| {
                        v.as_f64()
                            .filter(|&m| m.is_finite() && m > 0.)
                            .ok_or_else(|| {
                                AgentError::InvalidArgs("Ruler length must be positive".into())
                            })
                    })
                    .transpose()?;
                let mut dimensions = [None; 3];
                if cmd.args.get("axis_lines_px").is_some() || cmd.args.get("reference_px").is_some()
                {
                    let length = |line: &Value| -> Result<f64, AgentError> {
                        let [a, b]: [[f64; 2]; 2] =
                            serde_json::from_value(line.clone()).map_err(|_| {
                                AgentError::InvalidArgs(
                                    "Each line needs two pixel coordinates".into(),
                                )
                            })?;
                        let pixels = (a[0] - b[0]).hypot(a[1] - b[1]);
                        if pixels < 1.
                            || [a, b].iter().any(|p| {
                                !(0.0..first.width as f64).contains(&p[0])
                                    || !(0.0..first.height as f64).contains(&p[1])
                            })
                        {
                            return Err(AgentError::InvalidArgs(
                                "Mark distinct points inside the first photo".into(),
                            ));
                        }
                        Ok(pixels)
                    };
                    let scale = ruler_m.ok_or_else(|| {
                        AgentError::InvalidArgs("Provide ruler_m for the reference".into())
                    })? / length(&cmd.args["reference_px"])?;
                    let lines = cmd.args["axis_lines_px"]
                        .as_object()
                        .filter(|l| !l.is_empty())
                        .ok_or_else(|| {
                            AgentError::InvalidArgs("Mark at least one object axis".into())
                        })?;
                    for (axis, line) in lines {
                        let i = ["width", "depth", "height"]
                            .iter()
                            .position(|s| s == axis)
                            .ok_or_else(|| {
                                AgentError::InvalidArgs(format!("Unknown dimension {axis}"))
                            })?;
                        let val = scale * length(line)?;
                        if !val.is_finite() || val <= 0.0 {
                            return Err(AgentError::InvalidArgs(
                                "Measured dimension must be positive and finite".into(),
                            ));
                        }
                        dimensions[i] = Some(val);
                    }
                }
                let is_table = instruction.to_ascii_lowercase().contains("table")
                    || instruction.contains('桌');
                let proposal = json!({
                    "name": instruction.trim(),
                    "shape": if is_table { "four_leg_table" } else { "box" },
                    "dimensions_m": dimensions,
                    "dimension_source": if dimensions.iter().any(Option::is_some) { "coplanar_pixel_estimate" } else { "unmeasured_template" },
                    "needs_review": true,
                    "ruler_m": ruler_m,
                    "reference_px": cmd.args["reference_px"],
                    "axis_lines_px": cmd.args["axis_lines_px"],
                    "photo_ids": ids,
                    "sources": sources,
                });
                self.proposals.push(proposal.clone());
                self.state_rev += 1;
                json!({ "proposal": proposal, "state_rev": self.state_rev })
            }
            "survey.update_asset_draft" => {
                let fields = cmd
                    .args
                    .get("fields")
                    .and_then(Value::as_object)
                    .ok_or_else(|| AgentError::InvalidArgs("missing `fields` object".into()))?;
                if let Some(name) = fields.get("name").and_then(Value::as_str) {
                    self.draft.name = name.trim().to_owned();
                }
                if let Some(cat) = fields.get("category").and_then(Value::as_str) {
                    self.draft.category = cat.trim().to_owned();
                }
                if let Some(shape) = fields.get("shape").and_then(Value::as_str) {
                    self.draft.physics.shape = match shape.to_ascii_lowercase().as_str() {
                        "four_leg_table" | "table" => Shape::FourLegTable,
                        "cylinder" | "can" | "bottle" | "mug" => Shape::Cylinder,
                        "sphere" | "ball" | "apple" => Shape::Sphere,
                        "capsule" | "sock" | "pill" => Shape::Capsule,
                        "hollow_bin" | "bin" | "basket" | "crate" => Shape::HollowBin,
                        "soft_cloth" | "cloth" | "garment" | "towel" | "shirt" => Shape::SoftCloth,
                        _ => Shape::Box,
                    };
                }
                if let Some(dims) = fields.get("dimensions_m") {
                    let v = parse_vec3(Some(dims), [0.5, 0.5, 0.5])?;
                    self.draft.dimensions = v.map(|value| {
                        Some(Dimension {
                            value,
                            unit: Unit::M,
                            provenance: Origin::Operator,
                        })
                    });
                }
                if let Some(app) = fields.get("appearance").and_then(Value::as_str) {
                    self.draft.physics.appearance.edit(app.to_owned());
                }
                if let Some(g) = fields.get("graspable").and_then(Value::as_bool) {
                    self.draft.physics.graspable.edit(g);
                }
                if let Some(m) = fields.get("movable").and_then(Value::as_bool) {
                    self.draft.physics.movable.edit(m);
                }
                self.state_rev += 1;
                json!({ "draft_name": self.draft.name, "state_rev": self.state_rev })
            }
            "survey.commit_asset_revision" => {
                if self.draft.name.trim().is_empty() {
                    return Err(AgentError::InvalidArgs(
                        "set asset draft `name` before committing".into(),
                    ));
                }
                let saved = self
                    .survey
                    .save_asset(&self.draft)
                    .map_err(|e| AgentError::InvalidArgs(e.to_string()))?;
                self.draft = saved.clone();
                self.state_rev += 1;
                inv.refresh_viewport = true;
                json!({
                    "asset_id": saved.id,
                    "revision": saved.revision,
                    "name": saved.name,
                    "state_rev": self.state_rev,
                })
            }
            other => return Err(AgentError::UnknownTool(other.to_owned())),
        };
        Ok(CommandResult {
            payload,
            state_rev: self.state_rev,
            invalidation: inv,
        })
    }

    fn resolve_tx(
        &mut self,
        _tx_id: &str,
        expected_state_rev: u64,
        _commit: bool,
    ) -> Result<CommandResult, AgentError> {
        if expected_state_rev != self.state_rev {
            return Err(AgentError::ConflictStaleRevision {
                expected: Some(expected_state_rev),
                current: self.state_rev,
            });
        }
        Ok(CommandResult {
            payload: json!({ "state_rev": self.state_rev }),
            state_rev: self.state_rev,
            invalidation: UiInvalidation::default(),
        })
    }
}

pub(super) fn asset_dimensions_m(asset: &Asset) -> Option<[f64; 3]> {
    if let [Some(dx), Some(dy), Some(dz)] = &asset.dimensions {
        return Some([dx.metres(), dy.metres(), dz.metres()]);
    }
    asset.geometry.colliders.first().map(|c| c.size_m)
}

pub(super) fn parse_positive_vec3_or_scalar(
    value: Option<&Value>,
    field: &str,
) -> Result<Option<[f64; 3]>, AgentError> {
    let Some(v) = value else {
        return Ok(None);
    };
    if let Some(s) = v.as_f64() {
        if !s.is_finite() || s <= 0.0 {
            return Err(AgentError::InvalidArgs(format!(
                "`{field}` must be a positive finite number"
            )));
        }
        return Ok(Some([s, s, s]));
    }
    let arr = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| {
            AgentError::InvalidArgs(format!(
                "`{field}` must be a positive number or 3-element numeric array"
            ))
        })?;
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        let n = item.as_f64().filter(|n| n.is_finite() && *n > 0.0).ok_or_else(|| {
            AgentError::InvalidArgs(format!("`{field}` elements must be positive finite numbers"))
        })?;
        out[i] = n;
    }
    Ok(Some(out))
}

pub(super) fn parse_vec3(value: Option<&Value>, default: [f64; 3]) -> Result<[f64; 3], AgentError> {
    let Some(v) = value else {
        return Ok(default);
    };
    let arr = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| AgentError::InvalidArgs("expected 3-element numeric array".into()))?;
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| AgentError::InvalidArgs("expected finite numeric coordinate".into()))?;
        out[i] = n;
    }
    Ok(out)
}

pub(super) fn spec_ro(name: &str, page: &str, desc: &str, schema: Value) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        target_page: page.into(),
        description: desc.into(),
        input_schema: schema,
        safety_tier: SafetyTier::ReadOnly,
        impact_summary: None,
    }
}

pub(super) fn spec_mut(name: &str, page: &str, desc: &str, schema: Value) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        target_page: page.into(),
        description: desc.into(),
        input_schema: schema,
        safety_tier: SafetyTier::DraftMutation,
        impact_summary: None,
    }
}

pub(super) fn spec_compute(
    name: &str,
    page: &str,
    desc: &str,
    schema: Value,
    impact: &str,
) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        target_page: page.into(),
        description: desc.into(),
        input_schema: schema,
        safety_tier: SafetyTier::ComputeJob,
        impact_summary: Some(impact.into()),
    }
}

pub(super) fn spec_approval(
    name: &str,
    page: &str,
    desc: &str,
    schema: Value,
    impact: &str,
) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        target_page: page.into(),
        description: desc.into(),
        input_schema: schema,
        safety_tier: SafetyTier::RequiresHumanApproval,
        impact_summary: Some(impact.into()),
    }
}
