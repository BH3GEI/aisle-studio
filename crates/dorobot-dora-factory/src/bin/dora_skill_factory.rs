//! 100% Pure-Rust Dora 1.1.0 Atomic Skill Factory & Full-Auto Gate RSI Orchestrator (0 Python).
//!
//! Supports three modes over the 5-node atomic Dora 1.1.0 service graph
//! (`arena_node`, `perception_node`, `nav_node`, `manip_node`, `skill_node`):
//!   1. `--rsi --scenario <id>` (Full-Auto Gate RSI):
//!      - Phase 1 (Explore): Codex / Antigravity (`agy`) / Claude / Octos drives Adora Nano via
//!        an anti-cheat local `ExplorationProxy` (blocks `/debug/*` & `/reset`) to discover a
//!        passing trajectory (`trajectory.json`), verified by the independent simulator judge.
//!        (Or pass `--trajectory <path.json>` to distill an existing ARP/exploration trajectory.)
//!      - Phase 2 (Distill): Converts the verified trajectory into a closed-loop pure-Rust Dora
//!        1.1.0 skill (`skill_node.rs`) composing atomic services (`perception_node`, `nav_node`,
//!        `manip_node`), passing static anti-cheat audit and native `rustc --release` / Relax check.
//!      - Phase 3 (Gate Verify): Runs `N` independent same-simulation trials (trial 1 nominal,
//!        trials `2..=N` obstacle-safe deterministic perturbations) over the real 5-node Dora 1.1.0
//!        Arrow IPC graph and checks `passed_count / N >= gate_ratio` (with impossible-gate early-stop).
//!      - Phase 4 (Auto-Repair): If below Gate, feeds structured per-trial failure evidence + logs
//!        back to the outer agent and iterates automatically up to `--max-rounds`.
//!      - Phase 5 (Auto-Freeze): ONLY when `pass_rate >= gate_ratio`, freezes the standalone binary
//!        + 5-node `dataflow.yml` + `atomic_composition.json` + `trajectory.json` + `gate_report.json`
//!        + `manifest.json` (`verification_tier: "gate-verified"`) into `skills/<id>/`.
//!   2. `--run-frozen <id>` (Offline Replay / Multi-Trial Gate Verification, 0 LLM calls).
//!   3. `--scenario <id>` (Direct Outer-Loop Authoring + Multi-Trial Gate Verification).

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use dorobot_dora_factory::audit::audit_rust_skill_source;
use dorobot_dora_factory::http::{http_bytes, http_json, http_json_timeout};
use dorobot_dora_factory::l2_graph::{
    audit_l2_plan, compile_scenario_to_l2_plan, write_l2_dataflow_yaml, write_l2_node_manifests,
    L2DataflowConfig, L2ExecutionTarget, L2PerceptionMode, L2Plan, L2_SKILL_NODE_IDS,
};
use dorobot_dora_factory::real_nano::run_real_nano_preflight_self_test;
use dorobot_dora_factory::rsi::{
    analyze_atomic_composition, build_perturbed_trial_reset, compile_trajectory_to_rust_skill,
    publish_gate_evidence_trial, AtomicServiceComposition, ExplorationProxy, GateConfig,
    GateReport, GateTrialResult, RsiTrajectory, ATOMIC_GRAPH_NODES,
};
use dorobot_dora_factory::vlm_bridge::DEFAULT_VLM_MANIFEST_REL;
use serde_json::{json, Value};

const L2_CODEX_PROMPT_REFERENCE: &str = r##"### AISLE Studio L2 Composable Dora 1.1.0 Skill Graph (`dorobot.l2.plan/1`, zero Rust compilation)
You are composing verified, pre-built Dora 1.1.0 L2 skill nodes into a declarative `plan.json`.
Output one valid ```json ... ``` block matching schema `dorobot.l2.plan/1` (no Rust code).

Available Pre-Built Dora 1.1.0 L2 Nodes (connected over Arrow IPC in `dataflow_l2.yml`):
1. `pose_tree_node` (`dorobot-org/dora-pose-tree`): SE(3) time-indexed TF tree + zero-copy `DPT1` wire codec.
2. `perception_node` (+ optional `dorobot/dora_vlm_node` Qwen2-VL-2B): Onboard RGB (`detect` & `perceive_garment_rgb`) + VLM semantic grounding fused with `pose_tree_node`.
3. `skill_safe_nav` (`tidybot.nav.safe_corridor`): Collision-free A* corridor navigation & lead-compensated yaw alignment.
4. `skill_visual_grasp` (`tidybot.manip.visual_servo_grasp`): Cardinal-corridor visual servo floor grasp with counterweight.
5. `skill_dock_place` (`tidybot.manip.visual_dock_and_place`): Visual rim alignment & zero-contact cradle placement.
6. `skill_dock_toss` (`tidybot.manip.visual_dock_and_toss`): Visual rim alignment & ballistic toss into bins/boxes.
7. `skill_align_push` (`tidybot.manip.visual_align_and_push` & `tidybot.manip.visual_open_drawer`): Visual-aligned crate push sweep AND onboard-RGB closed plastic drawer opening (detects colored pull handle, hooks/pinches bar with zero cabinet contact, pulls open, verifies live pull distance).
8. `skill_bimanual_fold` (`tidybot.manip.bimanual_rgb_tshirt_fold`): Pure-Rust onboard-RGB bimanual garment lay-flat, 2-point left/right third fold, 180° circular-hinge square fold, flat-palm press, and clean-zone carry driven by `bimanual_fold_rules`.
9. `skill_orchestrator` (`tidybot.policy.personalized_sort_plan`): Executes `plan.json` directly across nodes 1-8.

Schema `dorobot.l2.plan/1`:
```json
{
  "schema": "dorobot.l2.plan/1",
  "scenario_id": "<id>",
  "title": "<title>",
  "instruction": "<summary>",
  "perception_mode": "rust",
  "execution_target": "sim",
  "obstacles": [
    { "name": "Table", "center": [0.15, 1.18], "half": [0.43, 0.26], "yaw_deg": 0.0 }
  ],
  "rules": [
    {
      "color": "red",
      "vlm_label": "Red Toy Block",
      "primitive": "place",
      "search_hint_xy": [0.42, 0.24],
      "obj_width_m": 0.04,
      "obj_height_m": 0.04,
      "receptacle": {
        "name": "Table",
        "center_xy": [0.15, 1.18],
        "size_xy": [0.86, 0.52],
        "height_m": 0.44,
        "approach_yaw_deg": 90.0,
        "front_half_depth_m": 0.26,
        "dock_standoff_m": 0.365
      },
      "slot_offset_m": 0.0,
      "grasp_policy": null,
      "release_policy": null
    }
  ]
}
```
Optional Online-Evolvable Policies (omit or set `null` on Round 1 unless needed; adjust on Repair rounds using Contact/Tilt Forensics!):
- `grasp_policy`: `{ "z_grasp_m": 0.030, "pinch_rad": 0.62, "compliant_delta_rad": 0.085, "use_nadir_pca": true, "lift_dz_m": 0.085, "curl_steps": 60 }`
  - `z_grasp_m` in `[0.014, 0.14]`; `pinch_rad` in `[0.24, 0.855]` (larger = tighter pinch); `compliant_delta_rad`: `0.0` disables compliance cap for thin pens/cloth; `lift_dz_m` in `[0.04, 0.16]`; `curl_steps` in `[25, 140]` (slower curl prevents drops).
- `release_policy`: `{ "extend_joints": [j1, j2, j3, j4, j5], "release_joints": [j3, j4, j5], "tip_off_joints": [j3, j4], "nav_clearance_m": 0.25 }`
  - Adora Nano elbow-down placement defaults:
    - High table (`height_m >= 0.415`): `extend_joints = [-0.20, -2.60, 1.28, 0.85, 1.55]`, `release_joints = [1.28, 1.00, 0.0]`, `tip_off_joints = [1.28, 1.24]`.
    - Seat (`0.375..0.415`): `extend = [-0.20, -2.55, 1.30, 0.90, 1.55]`, `release = [1.30, 1.12, 0.0]`.
    - Shelf (`0.345..0.375`): `extend = [-0.20, -2.55, 1.35, 0.95, 1.55]`, `release = [1.38, 1.25, 0.0]`.
    - Low tray/bin (`< 0.345`): `extend = [-0.20, -2.55, 1.34, 0.95, 1.55]`, `release = [1.34, 1.20, 0.0]`.
  - Kinematic repair rules (use Contact Forensics `robot_links` & `left_q1_q6`!):
    - If `left_wrist_roll`, `left_forearm`, or `left_finger_*` grazes a tall table/lip: make `j2` slightly more negative (`-2.64..-2.72`) and/or reduce `j3` (`1.12..1.24`) and/or reduce `j4` (`0.68..0.88` on extend, `0.85..0.95` on release) to raise the wrist/fingers higher above the tabletop, and/or increase `dock_standoff_m` gently (`0.375..0.405` — avoid `> 0.415` or the cube will drop outside the front rim!).
    - If an object drops off the front edge of the table: reduce `dock_standoff_m` (`0.365..0.380`) and/or slightly increase `j3` (`1.24..1.32`) while keeping `j2` high (`-2.64..-2.70`) so the object releases cleanly inside the surface.
    - If `base_link` or `wheel` grazes an obstacle during transit: increase `nav_clearance_m` (`0.27..0.32`).

Constraints:
- `primitive` is `"place"`, `"toss"`, or `"push"` (for `"push"`, omit `receptacle` and provide `"push_params": [push_yaw_deg, push_dist_m, target_min_along_m]`). For hollow open-top bins/baskets/boxes (`shape: "hollow_bin"`), prefer `"toss"` (ballistic drop from above the rim) rather than `"place"`.
- For pure navigation/inspection tasks with no pick/place/push objects (e.g. beacon inspection), set `"rules": []` and provide `"steps"` using `{"skill": "safe-nav", "goal_xy": [x, y], "clearance_m": 0.30, "speed_m_s": 0.24}` and `{"skill": "face-heading", "target_yaw_deg": deg, "max_rate": 0.60}`.
- Schema required fields: ALWAYS populate `obstacles[].{name,center,half,yaw_deg}`, `rules[].search_hint_xy`, and (for `"place"`/`"toss"`) `receptacle.{name,center_xy,size_xy,height_m,approach_yaw_deg,front_half_depth_m}` from `Scene Objects` (for a table rotated by `yaw_deg`, set `approach_yaw_deg` perpendicular to the approached rim, e.g. `90.0 + yaw_deg`). These provide coarse map priors for A* while `skill_visual_grasp` and `skill_dock_place` still localize via live onboard RGB.
- Add untouched floor items (e.g. Pet Toy) to `obstacles` with `"half": [0.07, 0.07]`.
- `slot_offset_m`: set `0.0` when placing a single object onto a receptacle; spread laterally (e.g. `-0.12`, `+0.12`) only when placing 2+ objects onto the same receptacle.
- `dock_standoff_m` and `reach_x_m` default automatically in `l2_graph` (`0.365 m` standoff, `0.455 m` place / `0.460 m` toss); if overridden, keep `dock_standoff_m` in `[0.355, 0.435]`.
- For `Place`/`Toss` rules, `obj_width_m` MUST be the NARROW grasp dimension `min(dx, dy)` in `[0.016, 0.058]` (e.g. `0.020` for a `0.092×0.020` marker pen, `0.052` for `0.082×0.052` gloves, and `min((dx/cols)*0.86*0.78, (dy/rows)*0.86*0.78)` in `[0.026, 0.036]` with `obj_height_m: 0.024` for `soft_cloth` garments matching the central grasped cloth fold collider — avoid `pinch_rad: 0.855` / `compliant_delta_rad: 0.0` on `soft_cloth` as over-squeezing pops the fold during turns) — NEVER the long length `dx`!
- For **closed lightweight plastic drawer tasks** (`plastic_drawer_cabinet` + movable `plastic_drawer_tray` with `object_moved_by` + `object_on_surface` predicates), add an `"open_drawer_rules"` entry so `skill_orchestrator` opens the closed drawer via onboard RGB handle detection BEFORE executing `"rules"` (and auto-syncs the opened drawer tray's live receptacle pose & obstacle footprint):
  ```json
  "open_drawer_rules": [
    {
      "drawer_name": "Plastic Drawer Tray",
      "handle_color": "cyan",
      "handle_hint_xy": [1.115, 0.05],
      "handle_z_m": 0.257,
      "approach_yaw_deg": 0.0,
      "pull_distance_m": 0.24,
      "tray_depth_m": 0.42
    }
  ]
  ```
  - For a `plastic_drawer_tray` at `[px, py, pz]` with `dims [dx, dy, dz]` and `yaw_deg` (opening along `+local X`): `handle_hint_xy = [px + cos(yaw)*(dx/2 + 0.080), py + sin(yaw)*(dx/2 + 0.080)]`, `handle_z_m = pz + dz * 0.58`, `approach_yaw_deg = wrap(yaw_deg + 180)`.
  - For cubes going inside the opened `Plastic Drawer Tray`, use `"primitive": "toss"` (clean overhead drop into the hollow tray, clearing the front rim and cabinet overhang!), `"receptacle.name": "Plastic Drawer Tray"`, `"receptacle.height_m": 0.318`, `"dock_standoff_m": 0.388`, `"reach_x_m": 0.460`, and spread `"slot_offset_m"` laterally (e.g. `-0.10`, `+0.10`) for 2 cubes! Do NOT add the movable `Plastic Drawer Tray` to initial `"obstacles"` (only add the static `Plastic Drawer Cabinet`, `Coffee Table`, and untouched floor toys — the orchestrator automatically adds the opened tray obstacle after pulling it open!).
- For multi-tier furniture (`bookshelf`, `sofa`, `bedroom_chair`, `wooden_drawer`), ALWAYS set `height_m` to the reachable interior placement tier (`<= 0.52 m`, e.g., bookshelf middle shelf `0.355 m`, drawer tray `0.33 m`, sofa/chair seat `0.38–0.40 m`) — NEVER the full `0.68–0.80 m` roof/backrest height!
- For **bimanual cloth / T-shirt folding tasks** (`cloth_folded` / `cloth_in_zone` predicates on a workbench), set `"rules": []`, `"steps": []`, and populate `"bimanual_fold_rules"` ordered farthest clean-zone slot first (`-1.04 -> -0.70 -> -0.36`):
  ```json
  "bimanual_fold_rules": [
    {
      "garment_name": "Sky Kids T-Shirt",
      "color_hex": "#38BDF8",
      "search_hint_xy": [0.415, 0.38],
      "clean_slot_y_m": -1.04,
      "mat_top_z_m": 0.260,
      "policy": {
        "head_tilt_observe_rad": 0.86,
        "transfer_base_x_m": 0.035,
        "transfer_target_x_m": 0.422,
        "transfer_carry_half_m": 0.070,
        "transfer_lift_dz_m": 0.045,
        "sleeve_unflip_half_span_m": 0.152,
        "side_fold_yaw_deg": 26.0,
        "side_cuff_target_y_off_m": -0.022,
        "side_hem_target_y_off_m": 0.024,
        "side_fold_arc_z_m": 0.052,
        "side_fold_waypoints": 8,
        "hem_base_x_m": 0.082,
        "hem_corner_dy_m": 0.040,
        "hem_grasp_x_inset_m": 0.006,
        "collar_target_x_overshoot_m": 0.000,
        "hem_hinge_arc_z_m": 0.060,
        "hem_fold_waypoints": 12,
        "press_z_offset_m": 0.004,
        "carry_clean_lift_dz_m": 0.036,
        "carry_clean_tension_m": 0.0025
      }
    }
  ]
  ```
  - Bimanual cloth RSI repair rules (diagnose from Judge metrics + RGB keyframes):
    - Keep `head_tilt_observe_rad` at `0.86` (full workbench FOV even at `hem_base_x_m = 0.082` without near-edge hem clipping).
    - If `sleeve_ratio > 0.50` (sleeves stick out): push `side_cuff_target_y_off_m` further inward (`-0.026..-0.035`) and/or increase `side_fold_arc_z_m` (`0.055..0.064`).
    - If `panel_flip_coherence < 0.55`: distinguish **over-fold** (`L ≈ -1.00`, `U < 0.55`, `hc > 0.18` -> hinge shifted past midpoint into upper torso: **reduce** `collar_target_x_overshoot_m` to `-0.004..0.006` so `x_col` lands squarely on the live collar edge `g.bbox_max[0]`) vs **under-fold** (`|L| < 0.55`, `U > 0.70` -> hem didn't fully flip: keep `hem_grasp_x_inset_m` small `0.005..0.008`, increase `collar_target_x_overshoot_m` `0.008..0.018`, `hem_hinge_arc_z_m` `0.060..0.066`).
    - If `flat_area_frac < 0.78` or `z_p95_m > 0.028` (wrinkled / tented square): keep `press_z_offset_m` at `0.004` (never below `0.0038` which scrapes cloth!), tune `hem_hinge_arc_z_m` (`0.058..0.064`), `collar_target_x_overshoot_m` (`0.004..0.014`), `hem_fold_waypoints` (`10..12`), and keep `carry_clean_tension_m` gentle (`0.002..0.004`) to prevent shearing the 4 folded layers during Clean Zone carry.
    - If `in_zone_frac < 0.90`: move `clean_slot_y_m` slightly deeper inside `[-1.08, -0.36]`.
- Do not reference `/debug/*`, `/vision/detect`, or localhost URLs (enforced by static anti-cheat audit).
"##;

const RUST_SDK_REFERENCE: &str = r#"### Pure-Rust Dora 1.1.0 Atomic Service SDK (`crate::sdk::NanoSkill`)
Author `skill_node.rs` using `std` + `crate::sdk` + `crate::skills` (no external crates, `unsafe`, `std::net`, `std::fs`, `std::process`, or `/debug/*`—verified by static anti-cheat audit):
```rust
use crate::sdk::{clamp, dist2, obj_world_xy, CubeDetection, NanoSkill, Obstacle, Perception, TableEdge};

pub fn run(skill: &NanoSkill) -> Result<(), String> {
    // ...
    Ok(())
}
```
Important `crate::sdk` struct definition (ALL 4 fields are REQUIRED on `Obstacle`):
```rust
pub struct Obstacle<'a> {
    pub name: &'a str,
    pub center: [f64; 2],
    pub half: [f64; 2],
    pub yaw_deg: f64,
}
```
All methods travel over the 5-node Dora 1.1.0 Arrow IPC graph (`skill_node` -> `perception_node` | `nav_node` | `manip_node` -> `arena_node`):

1. **Perception (`perception_node`)**:
   - `skill.sense() -> Result<SenseState, String>` (`odometry { x_m, y_m, yaw_rad, yaw_deg }`, `wheel_guard_ok`, `tilt_deg`, `peak_tilt_deg`)
   - `skill.perceive(colors: &[&str], cube_height_m: f64, object_heights: &[(&str, f64)], detect_table: bool, scan_obstacles: bool) -> Result<Perception, String>`
     - `det.odometry`, `det.wheel_guard_ok`, `det.tilt_deg`, `det.peak_tilt_deg`, `det.held_in_left_wrist("red") -> bool`, `det.cube("red") -> Option<&CubeDetection>` (`base_xy: [f64; 2]`, `distance_m`, `bearing_rad`, `estimated_width_m`, `held_in_left_wrist`)
     - `det.table_edge: Option<TableEdge>` (`distance_m`, `height_m`, `normal: [nx, ny]`, `midpoint_xy: [mx, my]`)

2. **Navigation (`nav_node`)**:
   - `skill.nav_plan(start: [f64; 2], goal: [f64; 2], obstacles: &[Obstacle], clearance_m: f64, bounds: Option<[f64; 4]>) -> Result<Vec<[f64; 2]>, String>`
   - `skill.drive_to_xy(target_xy: [f64; 2], speed_m_s: f64, tol_m: f64) -> Result<(), String>`
   - `skill.follow_waypoints(waypoints: &[[f64; 2]], speed_m_s: f64, tol_m: f64) -> Result<(), String>`
   - `skill.drive_distance(distance_m: f64, speed_m_s: f64) -> Result<(), String>`
   - `skill.strafe_distance(distance_m: f64, speed_m_s: f64) -> Result<(), String>`
   - `skill.turn_to_yaw(target_yaw_deg: f64, turn_rate: f64) -> Result<(), String>`
   - `skill.turn_by(angle_deg: f64, turn_rate: f64) -> Result<(), String>`
   - `skill.stop() -> Result<(), String>`

3. **Manipulation (`manip_node`)**:
   - Postures: `nav_posture()`, `observe_posture()`, `carry_posture()`, `home_posture()`, `head_look(pan_rad, tilt_rad)`
   - Direct arm/gripper: `move_arm_ik(target_xyz, mode, cube_width_m, steps)`, `arm_relative(delta_xyz, mode, steps)`, `set_joints(values, steps)`, `open_gripper(val_rad)`, `close_gripper(val_rad)`, `step(steps)`
   - High-level primitives: `grasp_floor_object(target_xy, obj_w, obj_h)` (optimal zone `x in [0.292, 0.328], y in [0.152, 0.188]`), `cradle_carry_lift(cube_width_m)`, `cradle_place_on_surface(surface_z_m, reach_x_m, reach_y_m, cube_width_m)` (dock `distance_m ~ 0.365 m`, `>= 0.33 m`), `toss_object(surface_z_m, reach_x_m, reach_y_m, cube_width_m)`, `push_sweep(approach_xyz, push_distance_m, push_speed_m_s, retreat_m)`

4. **Reusable Gate-Verified Skill Library (`crate::skills`)**:
```rust
use crate::skills::{
    safe_nav_corridor, face_heading, visual_servo_grasp, visual_dock_and_place,
    visual_dock_and_toss, visual_align_and_push, tidybot_execute_plan,
    ManipPrimitive, ReceptacleSpec, SortRule,
};

pub enum ManipPrimitive { Place, Toss, Push }
pub struct ReceptacleSpec<'a> {
    pub name: &'a str,
    pub center_xy: [f64; 2],
    pub size_xy: [f64; 2],
    pub height_m: f64,
    pub approach_yaw_deg: f64,      // 0.0=+X, 90.0=+Y, 180.0=-X, -90.0=-Y
    pub front_half_depth_m: f64,
    pub dock_standoff_m: f64,       // default 0.365
    pub reach_x_m: f64,             // default 0.455 (Place) or 0.460 (Toss)
}
pub struct SortRule<'a> {
    pub color: &'a str,             // "red"|"green"|"blue"|"yellow"|"cyan"|"purple"
    pub primitive: ManipPrimitive,
    pub search_hint_xy: [f64; 2],   // nominal floor hint; grasp localizes via live RGB
    pub obj_width_m: f64,
    pub obj_height_m: f64,
    pub receptacle: Option<ReceptacleSpec<'a>>,
    pub slot_offset_m: f64,
    pub push_params: Option<(f64, f64, f64)>, // (push_yaw_deg, push_dist_m, target_min_along_m)
}
```
Prefer composing `tidybot_execute_plan(skill, OBSTACLES, &RULES)` (or `crate::skills::*`) for multi-object sorting tasks, adding untouched floor items as `Obstacle { name: "Toy", center: [x, y], half: [0.07, 0.07], yaw_deg: 0.0 }` so navigation routes around them automatically.
"#;

#[derive(Clone, Debug)]
struct Cli {
    studio_root: PathBuf,
    workspace_dir: Option<PathBuf>,
    evidence_dir: Option<PathBuf>,
    arena_url: String,
    dora_bin: PathBuf,
    relax_bin: Option<PathBuf>,
    codex_bin: PathBuf,
    agent_profile: Option<PathBuf>,
    agent_model: Option<String>,
    agent_effort: Option<String>,
    agent_timeout_s: u64,
    ffmpeg_bin: PathBuf,
    runtime: String, // auto | relax | binary | rustc
    scenario: Option<String>,
    scenario_file: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    run_frozen: Option<String>,
    run_student: Option<String>,
    gate_evaluator: Option<String>,
    skill_file: Option<PathBuf>,
    outer_agent: String,
    outer_agent_explicit: bool,
    max_rounds: usize,
    round: Option<usize>,
    record_video: bool,
    sim_fps: u32,
    speed: f64,
    freeze_after: bool,
    // Full-Auto Gate RSI flags
    rsi_mode: bool,
    trajectory_path: Option<PathBuf>,
    distill_mode: String, // auto | agent | deterministic
    explore_rounds: usize,
    gate_trials: Option<usize>,
    gate_ratio: f64,
    gate_perturb_xy: Option<f64>,
    gate_perturb_yaw_deg: Option<f64>,
    gate_early_stop: bool,
    gate_curriculum: bool,
    warm_start: bool,
    substep_fast_verify: bool,
    student_generalize: bool,
    experiment_id: Option<String>,
    // L2 Composable Skill Architecture + 3 dorobot-org Reuses
    l2_mode: bool,
    l2_plan_path: Option<PathBuf>,
    l2_compose_agent: bool,
    perception_mode: L2PerceptionMode,
    execution_target: L2ExecutionTarget,
    dorobot_repo: Option<PathBuf>,
    python_bin: String,
    vlm_manifest: String,
    base_port: Option<String>,
    left_arm_port: Option<String>,
    right_arm_port: Option<String>,
    preflight_real_nano: bool,
    export_l2_manifests: bool,
}

impl Cli {
    fn effective_gate_config(&self, default_trials: usize) -> GateConfig {
        let trials = self.gate_trials.unwrap_or(default_trials).clamp(1, 50);
        let perturb_xy_m = self
            .gate_perturb_xy
            .unwrap_or(if trials > 1 { 0.02 } else { 0.0 });
        let perturb_yaw_deg = self
            .gate_perturb_yaw_deg
            .unwrap_or(if trials > 1 { 3.0 } else { 0.0 });
        GateConfig {
            trials,
            gate_ratio: self.gate_ratio,
            perturb_xy_m,
            perturb_yaw_deg,
            early_stop_on_impossible: self.gate_early_stop,
        }
        .normalized()
    }

    /// Computes the perturbation schedule for a given round when `--gate-curriculum` is enabled.
    /// R1 runs at 0.5x, R2 at 0.75x, R3+ (or single-round runs) at full 1.0x.
    fn curriculum_scale_for_round(&self, rnum: usize) -> f64 {
        if !self.gate_curriculum || self.max_rounds <= 1 {
            return 1.0;
        }
        match rnum {
            1 => 0.5,
            2 if self.max_rounds >= 3 => 0.75,
            _ => 1.0,
        }
    }

    fn gate_config_for_round(&self, base: &GateConfig, rnum: usize) -> (GateConfig, f64) {
        let scale = self.curriculum_scale_for_round(rnum);
        let mut cfg = base.clone();
        cfg.perturb_xy_m *= scale;
        cfg.perturb_yaw_deg *= scale;
        (cfg.normalized(), scale)
    }

    fn round_runs_root(&self, factory_dir: &Path) -> PathBuf {
        if let Some(exp_id) = self
            .experiment_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let dir = factory_dir.join("experiments").join(exp_id).join("runs");
            let _ = fs::create_dir_all(&dir);
            dir
        } else {
            factory_dir.join("runs")
        }
    }
}

fn find_exe_candidates(env_key: &str, candidates: &[PathBuf], fallback: &str) -> PathBuf {
    if let Some(v) = std::env::var_os(env_key) {
        let p = PathBuf::from(v);
        if p.is_file() {
            return p;
        }
    }
    for c in candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    PathBuf::from(fallback)
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = std::env::args().collect();
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut studio_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut workspace_dir: Option<PathBuf> = None;
    let mut evidence_dir: Option<PathBuf> = None;
    let mut arena_url =
        std::env::var("ARENA_URL").unwrap_or_else(|_| "http://127.0.0.1:8766".to_owned());
    let mut dora_candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        dora_candidates.push(exe.with_file_name("dora"));
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            dora_candidates.push(contents.join("Resources/runtime/bin/dora"));
        }
    }
    dora_candidates.push(home.join(".cargo/bin/dora"));
    dora_candidates.push(home.join(".local/bin/dora"));
    dora_candidates.push(PathBuf::from("/opt/homebrew/bin/dora"));
    let mut dora_bin = find_exe_candidates("DOROBOT_DORA_BIN", &dora_candidates, "dora");
    let mut relax_candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        relax_candidates.push(exe.with_file_name("relax"));
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            relax_candidates.push(contents.join("Resources/runtime/bin/relax"));
        }
    }
    relax_candidates.push(home.join(".local/bin/relax"));
    relax_candidates.push(home.join("home/relax/target/release/relax"));
    relax_candidates.push(home.join("relax/target/release/relax"));
    let default_relax = relax_candidates.into_iter().find(|p| p.is_file());
    let mut relax_bin = std::env::var_os("DOROBOT_RELAX_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or(default_relax);
    let mut codex_bin = find_exe_candidates(
        "CODEX_BIN",
        &[
            home.join(".local/bin/codex"),
            PathBuf::from("/opt/homebrew/bin/codex"),
        ],
        "codex",
    );
    let mut agent_profile: Option<PathBuf> = None;
    let mut agent_model: Option<String> = None;
    let mut agent_effort: Option<String> = None;
    let mut agent_timeout_s: u64 = 600;
    let mut ffmpeg_candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        ffmpeg_candidates.push(exe.with_file_name("ffmpeg"));
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            ffmpeg_candidates.push(contents.join("Resources/runtime/bin/ffmpeg"));
        }
    }
    ffmpeg_candidates.push(PathBuf::from("/opt/homebrew/bin/ffmpeg"));
    ffmpeg_candidates.push(PathBuf::from("/usr/local/bin/ffmpeg"));
    let mut ffmpeg_bin = find_exe_candidates("FFMPEG_BIN", &ffmpeg_candidates, "ffmpeg");
    let mut runtime = "auto".to_owned();
    let mut scenario = None;
    let mut scenario_file = None;
    let mut out_dir = None;
    let mut run_frozen = None;
    let mut run_student = None;
    let mut gate_evaluator = None;
    let mut skill_file = None;
    let mut outer_agent = "codex".to_owned();
    let mut outer_agent_explicit = false;
    let mut max_rounds = 4usize;
    let mut round = None;
    let mut record_video = false;
    let mut sim_fps = 10u32;
    let mut speed = 2.0f64;
    let mut freeze_after = true;
    let mut rsi_mode = false;
    let mut trajectory_path = None;
    let mut distill_mode = "auto".to_owned();
    let mut explore_rounds = 3usize;
    let mut gate_trials: Option<usize> = None;
    let mut gate_ratio = 0.80_f64;
    let mut gate_perturb_xy: Option<f64> = None;
    let mut gate_perturb_yaw_deg: Option<f64> = None;
    let mut gate_early_stop = true;
    let mut gate_curriculum = false;
    let mut warm_start = false;
    let mut substep_fast_verify = false;
    let mut student_generalize = false;
    let mut experiment_id: Option<String> = None;
    let mut l2_mode = false;
    let mut l2_plan_path: Option<PathBuf> = None;
    let mut l2_compose_agent = false;
    let mut perception_mode = L2PerceptionMode::Rust;
    let mut execution_target = L2ExecutionTarget::Sim;
    let mut dorobot_repo: Option<PathBuf> = std::env::var_os("DOROBOT_REPO").map(PathBuf::from);
    let mut python_bin = std::env::var("DOROBOT_PYTHON_BIN").unwrap_or_else(|_| "python3".to_owned());
    let mut vlm_manifest = DEFAULT_VLM_MANIFEST_REL.to_owned();
    let mut base_port: Option<String> = None;
    let mut left_arm_port: Option<String> = None;
    let mut right_arm_port: Option<String> = None;
    let mut preflight_real_nano = false;
    let mut export_l2_manifests = false;

    let mut i = 1;
    while i < args.len() {
        let next = |idx: usize| -> Result<String, String> {
            args.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("Missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "--studio-root" => { studio_root = PathBuf::from(next(i)?); i += 2; }
            "--workspace-dir" => { workspace_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            "--evidence-dir" => { evidence_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            "--arena" => { arena_url = next(i)?; i += 2; }
            "--dora-bin" => { dora_bin = PathBuf::from(next(i)?); i += 2; }
            "--relax-bin" => { relax_bin = Some(PathBuf::from(next(i)?)); i += 2; }
            "--codex-bin" | "--agent-bin" => { codex_bin = PathBuf::from(next(i)?); i += 2; }
            "--agent-profile" => { agent_profile = Some(PathBuf::from(next(i)?)); i += 2; }
            "--model" => { agent_model = Some(next(i)?); i += 2; }
            "--reasoning-effort" => { agent_effort = Some(next(i)?); i += 2; }
            "--agent-timeout-s" => { agent_timeout_s = next(i)?.parse().map_err(|_| "bad --agent-timeout-s")?; i += 2; }
            "--ffmpeg" => { ffmpeg_bin = PathBuf::from(next(i)?); i += 2; }
            "--runtime" => { runtime = next(i)?; i += 2; }
            "--scenario" => { scenario = Some(next(i)?); i += 2; }
            "--scenario-file" => { scenario_file = Some(PathBuf::from(next(i)?)); i += 2; }
            "--out-dir" => { out_dir = Some(PathBuf::from(next(i)?)); i += 2; }
            "--run-frozen" | "--replay-skill" => { run_frozen = Some(next(i)?); i += 2; }
            "--run-student" => { run_student = Some(next(i)?); i += 2; }
            "--gate-evaluator" => { gate_evaluator = Some(next(i)?); i += 2; }
            "--skill-file" => { skill_file = Some(PathBuf::from(next(i)?)); i += 2; }
            "--outer-agent" => { outer_agent = next(i)?; outer_agent_explicit = true; i += 2; }
            "--max-rounds" => { max_rounds = next(i)?.parse().map_err(|_| "bad --max-rounds")?; i += 2; }
            "--round" => { round = Some(next(i)?.parse().map_err(|_| "bad --round")?); i += 2; }
            "--record-video" | "--export-mp4" => { record_video = true; i += 1; }
            "--no-freeze" => { freeze_after = false; i += 1; }
            "--sim-fps" | "--video-fps" => { sim_fps = next(i)?.parse().map_err(|_| "bad --sim-fps")?; i += 2; }
            "--speed" => { speed = next(i)?.parse().map_err(|_| "bad --speed")?; i += 2; }
            "--rsi" => { rsi_mode = true; i += 1; }
            "--trajectory" => { trajectory_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--distill-mode" => { distill_mode = next(i)?; i += 2; }
            "--explore-rounds" => { explore_rounds = next(i)?.parse().map_err(|_| "bad --explore-rounds")?; i += 2; }
            "--gate-trials" => { gate_trials = Some(next(i)?.parse().map_err(|_| "bad --gate-trials")?); i += 2; }
            "--gate-ratio" => {
                let raw: f64 = next(i)?.parse().map_err(|_| "bad --gate-ratio")?;
                gate_ratio = if raw > 1.0 && raw <= 100.0 { raw / 100.0 } else { raw };
                i += 2;
            }
            "--gate-perturb-xy" => { gate_perturb_xy = Some(next(i)?.parse().map_err(|_| "bad --gate-perturb-xy")?); i += 2; }
            "--gate-perturb-yaw-deg" => { gate_perturb_yaw_deg = Some(next(i)?.parse().map_err(|_| "bad --gate-perturb-yaw-deg")?); i += 2; }
            "--no-gate-early-stop" => { gate_early_stop = false; i += 1; }
            "--gate-curriculum" => { gate_curriculum = true; i += 1; }
            "--warm-start" => { warm_start = true; i += 1; }
            "--substep-fast-verify" => { substep_fast_verify = true; i += 1; }
            "--student-generalize" => { student_generalize = true; i += 1; }
            "--experiment-id" => { experiment_id = Some(next(i)?); i += 2; }
            "--l2" => { l2_mode = true; i += 1; }
            "--plan" | "--l2-plan" => { l2_mode = true; l2_plan_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--l2-compose-agent" => { l2_mode = true; l2_compose_agent = true; i += 1; }
            "--perception-mode" => { perception_mode = L2PerceptionMode::parse(&next(i)?)?; i += 2; }
            "--target" | "--execution-target" => { execution_target = L2ExecutionTarget::parse(&next(i)?)?; i += 2; }
            "--dorobot-repo" => { dorobot_repo = Some(PathBuf::from(next(i)?)); i += 2; }
            "--vlm-manifest" => { vlm_manifest = next(i)?; i += 2; }
            "--base-port" => { base_port = Some(next(i)?); i += 2; }
            "--left-arm-port" => { left_arm_port = Some(next(i)?); i += 2; }
            "--right-arm-port" => { right_arm_port = Some(next(i)?); i += 2; }
            "--preflight-real-nano" => { preflight_real_nano = true; i += 1; }
            "--export-l2-manifests" => { export_l2_manifests = true; i += 1; }
            "--python-bin" => { python_bin = next(i)?; i += 2; }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }
    Ok(Cli {
        studio_root,
        workspace_dir,
        evidence_dir,
        arena_url: arena_url.trim_end_matches('/').to_owned(),
        dora_bin,
        relax_bin,
        codex_bin,
        agent_profile,
        agent_model,
        agent_effort,
        agent_timeout_s: agent_timeout_s.max(30),
        ffmpeg_bin,
        runtime,
        scenario,
        scenario_file,
        out_dir,
        run_frozen,
        run_student,
        gate_evaluator,
        skill_file,
        outer_agent,
        outer_agent_explicit,
        max_rounds: max_rounds.max(1),
        round,
        record_video,
        sim_fps,
        speed,
        freeze_after,
        rsi_mode,
        trajectory_path,
        distill_mode,
        explore_rounds: explore_rounds.max(1),
        gate_trials,
        gate_ratio: gate_ratio.clamp(0.01, 1.0),
        gate_perturb_xy,
        gate_perturb_yaw_deg,
        gate_early_stop,
        gate_curriculum,
        warm_start,
        substep_fast_verify,
        student_generalize,
        experiment_id,
        l2_mode,
        l2_plan_path,
        l2_compose_agent,
        perception_mode,
        execution_target,
        dorobot_repo,
        python_bin,
        vlm_manifest,
        base_port,
        left_arm_port,
        right_arm_port,
        preflight_real_nano,
        export_l2_manifests,
    })
}

fn resolve_evidence_dir(cli: &Cli, factory_dir: &Path) -> Option<PathBuf> {
    if cli.out_dir.is_some() {
        return None;
    }
    if let Some(dir) = cli.evidence_dir.as_ref() {
        return Some(dir.clone());
    }
    let builtin = cli.studio_root.join("tools/dora_skill_factory");
    let same_as_builtin = factory_dir == builtin
        || fs::canonicalize(factory_dir)
            .ok()
            .zip(fs::canonicalize(&builtin).ok())
            .is_some_and(|(a, b)| a == b);
    if same_as_builtin {
        return None;
    }
    if factory_dir.file_name().and_then(|s| s.to_str()) == Some("dora_skill_factory") {
        return factory_dir.parent().map(Path::to_path_buf);
    }
    None
}

fn find_nano_dora_node(studio_root: &Path) -> Result<PathBuf, String> {
    if let Ok(exe) = std::env::current_exe() {
        let sib = exe.with_file_name("nano_dora_node");
        if sib.is_file() {
            return Ok(sib);
        }
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let bundled = contents.join("Resources/runtime/bin/nano_dora_node");
            if bundled.is_file() {
                return Ok(bundled);
            }
        }
    }
    for rel in ["target/release/nano_dora_node", "target/debug/nano_dora_node"] {
        let p = studio_root.join(rel);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err("Missing `nano_dora_node` binary (build with `cargo build -p dorobot-dora-factory --release`)".to_owned())
}

fn resolve_relax_std(relax_bin: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RELAX_STD")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    {
        return Some(p);
    }
    let mut cands = Vec::new();
    if let Some(rb) = relax_bin {
        if let Some(parent) = rb.parent().and_then(|p| p.parent()) {
            cands.push(parent.join("relax-std"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            cands.push(contents.join("Resources/runtime/relax-std"));
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        cands.push(home.join(".local/share/relax-std"));
        cands.push(home.join("home/relax/libs/relax/compiler/std"));
        cands.push(home.join("relax/libs/relax/compiler/std"));
    }
    cands.into_iter().find(|p| p.is_dir())
}

/// Writes the 5-node atomic service-oriented Dora 1.1.0 Arrow IPC dataflow:
/// `arena_node` <-> (`nav_node`, `manip_node`) <-> `skill_node` <-> `perception_node`.
fn write_atomic_dataflow_yaml(
    out_path: &Path,
    dora_node_bin: &Path,
    arena_url: &str,
    use_relax: bool,
    relax_bin: Option<&Path>,
    runner_dir: &Path,
    frozen_bin: Option<&Path>,
) -> io::Result<()> {
    let node_path = dora_node_bin.display();
    let skill_env = if use_relax {
        let rb = relax_bin
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "relax".to_owned());
        let std_line = resolve_relax_std(relax_bin)
            .map(|p| format!("\n      RELAX_STD: \"{}\"", p.display()))
            .unwrap_or_default();
        format!(
            "      DORA_ATOMIC_GRAPH: \"1\"\n      SKILL_RUNTIME: \"relax\"\n      RELAX_BIN: \"{rb}\"{std_line}\n      SKILL_PKG_DIR: \"{}\"\n      SKILL_PKG_NAME: \"nano_dora_skill\"",
            runner_dir.display()
        )
    } else {
        let sb = frozen_bin
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        format!(
            "      DORA_ATOMIC_GRAPH: \"1\"\n      SKILL_RUNTIME: \"binary\"\n      SKILL_BIN: \"{sb}\""
        )
    };

    let yaml = format!(
        r#"nodes:
  - id: arena_node
    path: {node_path}
    args: --role arena
    env:
      ARENA_URL: "{arena_url}"
      DORA_ATOMIC_GRAPH: "1"
    inputs:
      nav_arena_req: nav_node/nav_arena_req
      manip_arena_req: manip_node/manip_arena_req
    outputs:
      - nav_arena_res
      - manip_arena_res

  - id: perception_node
    path: {node_path}
    args: --role perception
    env:
      ARENA_URL: "{arena_url}"
    inputs:
      perceive_req: skill_node/perceive_req
    outputs:
      - perceive_res

  - id: nav_node
    path: {node_path}
    args: --role nav
    inputs:
      nav_req: skill_node/nav_req
      nav_arena_res: arena_node/nav_arena_res
    outputs:
      - nav_arena_req
      - nav_res

  - id: manip_node
    path: {node_path}
    args: --role manip
    inputs:
      manip_req: skill_node/manip_req
      manip_arena_res: arena_node/manip_arena_res
    outputs:
      - manip_arena_req
      - manip_res

  - id: skill_node
    path: {node_path}
    args: --role skill-bridge
    env:
{skill_env}
    inputs:
      perceive_res: perception_node/perceive_res
      nav_res: nav_node/nav_res
      manip_res: manip_node/manip_res
    outputs:
      - perceive_req
      - nav_req
      - manip_req
"#
    );
    fs::write(out_path, yaml)
}

fn compile_skill_release(runner_dir: &Path) -> Result<PathBuf, String> {
    let out = Command::new("cargo")
        .current_dir(runner_dir)
        .args(["build", "--release"])
        .output()
        .map_err(|e| format!("cargo build --release failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("rustc --release build failed:\n{err}"));
    }
    let bin = runner_dir.join("target/release/nano_dora_skill");
    if !bin.is_file() {
        return Err(format!("Built binary not found at {}", bin.display()));
    }
    Ok(bin)
}

fn check_skill_compile(runner_dir: &Path, use_relax: bool, relax_bin: Option<&Path>) -> Result<(), String> {
    let out = if use_relax {
        let rb = relax_bin.ok_or_else(|| "Missing relax binary".to_owned())?;
        let mut cmd = Command::new(rb);
        cmd.current_dir(runner_dir).args(["check", "nano_dora_skill"]);
        if let Some(std_dir) = resolve_relax_std(Some(rb)) {
            cmd.env("RELAX_STD", std_dir);
        }
        cmd.output()
            .map_err(|e| format!("relax check failed: {e}"))?
    } else {
        Command::new("cargo")
            .current_dir(runner_dir)
            .args(["check"])
            .output()
            .map_err(|e| format!("cargo check failed: {e}"))?
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!("{stdout}\n{stderr}"));
    }
    Ok(())
}

fn terminate_process_group(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pgid = format!("-{}", child.id());
        let _ = Command::new("kill")
            .args(["-TERM", &pgid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let grace = Instant::now() + Duration::from_millis(300);
        while Instant::now() < grace {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = Command::new("kill")
            .args(["-KILL", &pgid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn run_dora_with_timeout(
    dora_bin: &Path,
    df_path: &Path,
    run_dir: &Path,
    arena_url: &str,
    timeout_s: u64,
) -> (i32, bool, String) {
    let mut cmd = Command::new(dora_bin);
    cmd.current_dir(run_dir)
        .args(["run", df_path.to_str().unwrap_or("dataflow.yml")])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (1, false, format!("Failed to spawn dora: {e}")),
    };
    let captured = Arc::new(Mutex::new(String::new()));
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let cap_out = captured.clone();
    let t_out = std::thread::spawn(move || {
        if let Some(out) = stdout_pipe {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                println!("[dora] {line}");
                let _ = io::stdout().flush();
                if let Ok(mut buf) = cap_out.lock() {
                    buf.push_str(&line);
                    buf.push('\n');
                }
            }
        }
    });
    let cap_err = captured.clone();
    let t_err = std::thread::spawn(move || {
        if let Some(err) = stderr_pipe {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                println!("[dora:err] {line}");
                let _ = io::stdout().flush();
                if let Ok(mut buf) = cap_err.lock() {
                    buf.push_str(&line);
                    buf.push('\n');
                }
            }
        }
    });

    let start = Instant::now();
    let deadline = Duration::from_secs(timeout_s);
    let mut last_heartbeat = Instant::now() - Duration::from_secs(2);
    let mut last_tick: Option<u64> = None;

    let (rc, timed_out) = loop {
        match child.try_wait() {
            Ok(Some(status)) => break (status.code().unwrap_or(1), false),
            Ok(None) => {
                if start.elapsed() >= deadline {
                    terminate_process_group(&mut child);
                    break (124, true);
                }
                if last_heartbeat.elapsed() >= Duration::from_secs(3) {
                    last_heartbeat = Instant::now();
                    if let Ok(sense) = http_json_timeout(arena_url, "GET", "/sense", None, 3) {
                        let tick = sense["tick"].as_u64().unwrap_or(0);
                        let sim_s = sense["sim_time_s"]
                            .as_f64()
                            .unwrap_or(tick as f64 * 0.01);
                        let tilt = sense["wheel_guard"]["tilt_deg"].as_f64().unwrap_or(0.0);
                        let peak = sense["wheel_guard"]["peak_tilt_deg"]
                            .as_f64()
                            .unwrap_or(tilt);
                        let contacts = sense["contacts_count"].as_u64().unwrap_or(0);
                        if last_tick != Some(tick) || start.elapsed().as_secs() % 9 < 3 {
                            last_tick = Some(tick);
                            println!(
                                "[arena] wall={:.1}s · tick={tick} · sim={sim_s:.2}s · tilt={tilt:.2}° (peak {peak:.2}°) · contacts={contacts}",
                                start.elapsed().as_secs_f64()
                            );
                            let _ = io::stdout().flush();
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(120));
            }
            Err(e) => {
                let _ = t_out.join();
                let _ = t_err.join();
                return (1, false, format!("wait error: {e}"));
            }
        }
    };

    let _ = t_out.join();
    let _ = t_err.join();
    let mut text = captured.lock().map(|s| s.clone()).unwrap_or_default();
    if timed_out {
        text.push_str(&format!("\n--- TIMEOUT ({timeout_s}s) ---\n"));
    }
    (rc, timed_out, text)
}

fn capture_keyframes(arena_url: &str, run_dir: &Path) {
    let kf_dir = run_dir.join("keyframes");
    let _ = fs::create_dir_all(&kf_dir);
    let cam_dir = run_dir.join("camera");
    if let Ok(entries) = fs::read_dir(&cam_dir) {
        let mut pngs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        pngs.sort();
        if let Some(first) = pngs.first() {
            let _ = fs::copy(first, kf_dir.join("start.png"));
        }
        if !pngs.is_empty() {
            let _ = fs::copy(&pngs[pngs.len() / 2], kf_dir.join("mid.png"));
            let _ = fs::copy(pngs.last().unwrap(), kf_dir.join("final.png"));
        }
    }
    for (cam, name) in [
        ("head", "head_final.png"),
        ("left_wrist", "left_wrist_final.png"),
        ("observer", "observer_final.png"),
        ("topdown", "topdown_final.png"),
    ] {
        if let Ok(bytes) = http_bytes(arena_url, &format!("/camera/{cam}.png")) {
            let _ = fs::write(kf_dir.join(name), bytes);
        }
    }
}

/// Captures the robot's real initial camera frames for the nominal scenario so outer agents
/// see the actual physical geometry (e.g. hollow bins vs tables, soft cloth vs rigid cubes) on Round 1.
fn capture_initial_scene_images(arena_url: &str, scenario: &Value, out_dir: &Path) -> Vec<PathBuf> {
    let sid = scenario["id"].as_str().unwrap_or("scenario");
    let stitle = scenario["title"].as_str().unwrap_or(sid);
    let payload = json!({
        "scene": scenario["scene"],
        "robot_start": scenario.get("robot_start").cloned().unwrap_or_else(|| json!([0.0, 0.0, 0.0])),
        "dynamic_objects": scenario.get("dynamic_objects").cloned().unwrap_or_else(|| json!([])),
        "scenario_id": sid,
        "scenario_title": stitle,
        "run_source": "Observe · Initial Scene",
    });
    if http_json(arena_url, "POST", "/reset", Some(&payload)).is_err() {
        return Vec::new();
    }
    let kf_dir = out_dir.join("init_cameras");
    let _ = fs::create_dir_all(&kf_dir);
    let mut out = Vec::new();
    for (cam, name) in [
        ("head", "head_init.png"),
        ("observer", "observer_init.png"),
        ("topdown", "topdown_init.png"),
    ] {
        if let Ok(bytes) = http_bytes(arena_url, &format!("/camera/{cam}.png")) {
            let p = kf_dir.join(name);
            if fs::write(&p, bytes).is_ok() && p.is_file() {
                out.push(p);
            }
        }
    }
    out
}

/// Collects up to 3 real camera PNG keyframes from a finished trial directory for multimodal diagnosis.
fn collect_trial_images(trial_dir: &Path) -> Vec<PathBuf> {
    let kf_dir = trial_dir.join("keyframes");
    let mut out = Vec::new();
    for name in [
        "head_final.png",
        "left_wrist_final.png",
        "topdown_final.png",
        "observer_final.png",
    ] {
        let p = kf_dir.join(name);
        if p.is_file() {
            out.push(p);
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

fn encode_mp4(ffmpeg_bin: &Path, cam_dir: &Path, out_mp4: &Path, out_fps: f64) -> Result<Value, String> {
    if let Some(p) = out_mp4.parent() {
        let _ = fs::create_dir_all(p);
    }
    let out = Command::new(ffmpeg_bin)
        .args([
            "-y",
            "-framerate",
            &format!("{out_fps:.3}"),
            "-i",
            &cam_dir.join("%06d.png").to_string_lossy(),
            "-vf",
            "scale=1280:800:flags=lanczos",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            &out_mp4.to_string_lossy(),
        ])
        .output()
        .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    let size = fs::metadata(out_mp4).map(|m| m.len()).unwrap_or(0);
    Ok(json!({ "size_bytes": size, "resolution": "1280x800", "codec": "h264" }))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> io::Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

fn write_rsi_status(factory_dir: &Path, exp_id: Option<&str>, sid: &str, payload: &Value) {
    let mut enriched = payload.clone();
    if let (Some(eid), Some(obj)) = (exp_id.filter(|s| !s.trim().is_empty()), enriched.as_object_mut()) {
        obj.entry("experiment_id".to_owned()).or_insert_with(|| json!(eid));
    }
    let bytes = match serde_json::to_vec_pretty(&enriched) {
        Ok(b) => b,
        Err(_) => return,
    };
    if let Some(eid) = exp_id.filter(|s| !s.trim().is_empty()) {
        let exp_p = factory_dir
            .join("experiments")
            .join(eid)
            .join(format!("{sid}_rsi_status.json"));
        if let Some(parent) = exp_p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(exp_p, &bytes);
    }
    let legacy_p = factory_dir.join("runs").join(format!("{sid}_rsi_status.json"));
    if let Some(parent) = legacy_p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(legacy_p, &bytes);
}

/// Runs an outer agent (`codex` | `agy` | `claude` | `octos`) through the unified
/// `dorobot-agent-bridge` Agent Harness (`run_prompt_streaming`), sharing PATH discovery,
/// `agent_profile.json` model/effort inheritance, wall/idle timeouts, and real-time
/// structured `[agent:*]` progress logs across all Studio components.
fn invoke_outer_agent(
    cli: &Cli,
    outer_agent: &str,
    prompt: &str,
    out_msg: &Path,
    allow_shell_tools: bool,
    round_num: usize,
) -> Result<String, String> {
    invoke_outer_agent_with_images(
        cli,
        outer_agent,
        prompt,
        &[],
        out_msg,
        allow_shell_tools,
        round_num,
    )
}

fn invoke_outer_agent_with_images(
    cli: &Cli,
    outer_agent: &str,
    prompt: &str,
    images: &[PathBuf],
    out_msg: &Path,
    allow_shell_tools: bool,
    round_num: usize,
) -> Result<String, String> {
    use dorobot_agent_bridge::{
        load_profile_from_path, run_prompt_streaming, AgentPolicy, AgentRunSpec, BridgeEvent,
        RuntimeKind, SandboxMode, TurnStop,
    };
    let runtime = RuntimeKind::parse_alias(outer_agent).unwrap_or(RuntimeKind::Codex);
    let saved_profile = cli
        .agent_profile
        .as_deref()
        .and_then(load_profile_from_path);
    let model = cli.agent_model.clone().or_else(|| {
        saved_profile
            .as_ref()
            .filter(|p| p.runtime == runtime && !p.model_or_profile.trim().is_empty())
            .map(|p| p.model_or_profile.clone())
    });
    // Native adaptive effort: use "medium" on initial synthesis, auto-escalate to "high" on
    // Phase 4 Gate-failure repair rounds (>= 2) unless overridden explicitly via --agent-effort.
    let effort = cli
        .agent_effort
        .clone()
        .or_else(|| {
            saved_profile
                .as_ref()
                .filter(|p| p.runtime == runtime && !p.reasoning_effort.trim().is_empty())
                .map(|p| p.reasoning_effort.clone())
        })
        .or_else(|| {
            if !allow_shell_tools {
                Some(if round_num >= 2 { "high" } else { "medium" }.to_owned())
            } else if round_num >= 2 {
                Some("high".to_owned())
            } else {
                None
            }
        });
    let binary_override = if runtime == RuntimeKind::Codex && cli.codex_bin.is_file() {
        Some(cli.codex_bin.clone())
    } else {
        None
    };
    // Respect explicit --agent-timeout-s without silently clamping at 600s.
    let wall_s = cli.agent_timeout_s.max(60);
    let idle_s = wall_s.min(600).max(300);
    let agent_cwd = if allow_shell_tools {
        let probe_dir = std::env::temp_dir().join(format!(
            "dora_arp_probe_{}_{}",
            std::process::id(),
            round_num
        ));
        let _ = fs::create_dir_all(&probe_dir);
        probe_dir
    } else {
        let empty = std::env::temp_dir().join("dora_distill_sandbox");
        let _ = fs::create_dir_all(&empty);
        empty
    };
    let spec = AgentRunSpec {
        runtime,
        binary_override,
        model,
        reasoning_effort: effort,
        cwd: agent_cwd,
        sandbox: if allow_shell_tools {
            SandboxMode::DangerFullAccess
        } else {
            SandboxMode::ReadOnly
        },
        policy: if allow_shell_tools {
            AgentPolicy::FullAccess
        } else {
            AgentPolicy::PreviewFirst
        },
        turn_id: if allow_shell_tools {
            format!("dora-factory-explore-r{round_num}")
        } else {
            format!("dora-factory-distill-r{round_num}")
        },
        prompt: prompt.to_owned(),
        images: images.iter().filter(|p| p.is_file()).cloned().collect(),
        ack_timeout: runtime.default_ack_timeout(),
        idle_timeout: Duration::from_secs(idle_s),
        wall_timeout: Some(Duration::from_secs(wall_s)),
    };
    println!(
        "[agent:start] runtime={} model={} effort={} sandbox={:?} round={} images={} wall={}s idle={}s",
        spec.runtime.display_name(),
        spec.model.as_deref().unwrap_or("default"),
        spec.reasoning_effort.as_deref().unwrap_or("default"),
        spec.sandbox,
        round_num,
        spec.images.len(),
        wall_s,
        idle_s
    );
    let _ = io::stdout().flush();

    let stop = TurnStop::default();
    let res = run_prompt_streaming(
        &spec,
        |ev| {
            match ev {
                BridgeEvent::ToolStarted { name, detail, .. } => {
                    let brief: String = detail.chars().take(120).collect();
                    println!("[agent:tool] {name}: {brief}");
                    let _ = io::stdout().flush();
                }
                BridgeEvent::ToolCompleted {
                    name, ok, detail, ..
                } => {
                    let brief: String = detail.chars().take(120).collect();
                    let st = if ok { "ok" } else { "err" };
                    println!("[agent:tool:done] {name} ({st}): {brief}");
                    let _ = io::stdout().flush();
                }
                BridgeEvent::PlanUpdated { summary } => {
                    println!("[agent:plan] {summary}");
                    let _ = io::stdout().flush();
                }
                BridgeEvent::Notice(message) => {
                    println!("[agent:notice] {message}");
                    let _ = io::stdout().flush();
                }
                _ => {}
            }
            Ok(())
        },
        &stop,
    )
    .map_err(|e| format!("Unified AgentHarness ({}) failed: {e}", spec.runtime.display_name()))?;

    println!(
        "[agent:done] runtime={} elapsed={:.1}s tool_calls={} reply_chars={}",
        res.runtime.display_name(),
        res.elapsed.as_secs_f64(),
        res.tool_calls,
        res.reply.len()
    );
    let _ = io::stdout().flush();
    let _ = fs::write(out_msg, &res.reply);
    Ok(res.reply)
}

fn extract_rust_fenced_code(reply: &str) -> String {
    if let Some(s) = reply.find("```rust") {
        let rest = &reply[s + 7..];
        rest.split("```").next().unwrap_or(rest).trim().to_owned()
    } else if let Some(s) = reply.find("```") {
        let rest = &reply[s + 3..];
        rest.split("```").next().unwrap_or(rest).trim().to_owned()
    } else {
        reply.trim().to_owned()
    }
}

/// Phase 1: Outer agent (`codex` / `agy` / `claude` / `octos`) autonomously drives Adora Nano
/// through the anti-cheat `ExplorationProxy` to discover a passing trajectory (`trajectory.json`).
fn run_phase1_explore_trajectory(
    cli: &Cli,
    factory_dir: &Path,
    scenario: &Value,
) -> Result<RsiTrajectory, String> {
    let sid = scenario["id"].as_str().unwrap_or("scenario");
    let mut prev_explore_fb: Option<String> = None;

    for attempt in 1..=cli.explore_rounds {
        let explore_dir = cli
            .round_runs_root(factory_dir)
            .join(format!("{sid}_explore_r{attempt}"));
        let cam_dir = explore_dir.join("cameras");
        let _ = fs::create_dir_all(&cam_dir);

        println!(
            "[rsi] PHASE 1/5 EXPLORE ({sid}) · agent={} · attempt {attempt}/{}",
            cli.outer_agent, cli.explore_rounds
        );
        let _ = io::stdout().flush();
        write_rsi_status(
            factory_dir,
            cli.experiment_id.as_deref(),
            sid,
            &json!({
                "phase": "explore",
                "attempt": attempt,
                "explore_rounds": cli.explore_rounds,
                "outer_agent": cli.outer_agent,
                "message": format!("Agent {} exploring trajectory ({attempt}/{})", cli.outer_agent, cli.explore_rounds),
            }),
        );

        // Reset arena to nominal scenario start
        let stitle = scenario["title"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(sid);
        let task_summary: String = scenario["instruction"]
            .as_str()
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(140)
            .collect();
        http_json(
            &cli.arena_url,
            "POST",
            "/reset",
            Some(&json!({
                "scene": scenario["scene"],
                "robot_start": scenario.get("robot_start").cloned().unwrap_or_else(|| json!([0.0, 0.0, 0.0])),
                "dynamic_objects": scenario.get("dynamic_objects").cloned().unwrap_or_else(|| json!([])),
                "scenario_id": sid,
                "scenario_title": stitle,
                "task_summary": task_summary,
                "run_source": format!("RSI Explore · {} ({attempt}/{})", cli.outer_agent, cli.explore_rounds),
            })),
        )
        .map_err(|e| format!("Arena /reset failed before explore: {e}"))?;

        let wall_s = cli.agent_timeout_s.max(60);
        let idle_s = wall_s.min(600).max(300);
        let proxy = ExplorationProxy::start_with_budget(
            cli.arena_url.clone(),
            sid.to_owned(),
            cli.outer_agent.clone(),
            cam_dir.clone(),
            wall_s,
        )
        .map_err(|e| format!("Failed to start ExplorationProxy: {e}"))?;
        let proxy_url = proxy.base_url();
        println!("[rsi:video] {}", cam_dir.display());
        let _ = io::stdout().flush();

        let mut prompt = format!(
            "You are running Phase 1 (Autonomous Trajectory Exploration) of AISLE Studio's Gate RSI loop for Adora Nano.\n\
             Drive the live robot through the unified ARP `robot-exec/2` anti-cheat control plane at `{proxy_url}` until the task succeeds.\n\
             Every ARP observation and motion is recorded into `dorobot.rsi.trajectory/1` for Phase 2 Dora 1.1.0 skill distillation.\n\n\
             ### Execution Budget\n\
             - Exploration attempt: {attempt} / {explore_rounds}\n\
             - Wall timeout: {wall_s}s (idle timeout: {idle_s}s)\n\
             - Live remaining seconds & recorded step count are returned in `budget` on every `/arp/v2/observe` and `/arp/v2/submit_motion` response.\n\n\
             ### Scenario: {sid} — {title}\n\
             ### Task Instruction:\n{instr}\n\n\
             ### Judge Success Criteria (reference only; `/debug/*` is blocked by proxy):\n{preds}\n\n\
             ### ARP `robot-exec/2` Endpoints (`{proxy_url}`):\n\
             1. `POST {proxy_url}/arp/v2/open_session` -> `{{\"session_id\", \"control_epoch\"}}`\n\
             2. `POST {proxy_url}/arp/v2/claim` (`{{\"session_id\":\"...\",\"resources\":[\"base\",\"arm\",\"gripper\"]}}` — order `base < arm < gripper`)\n\
             3. `POST {proxy_url}/arp/v2/observe` -> onboard RGB detection; saves live PNGs to `{cams}`\n\
             4. `POST {proxy_url}/nav/plan` -> A* planner (`start`, `goal`, `obstacles`, `clearance_m`)\n\
             5. `POST {proxy_url}/kinematics/fk` & `/kinematics/ik` -> forward/inverse kinematics\n\
             6. `POST {proxy_url}/arp/v2/submit_motion` (`{{\"session_id\":\"...\",\"resource\":\"base|arm|gripper\",\"motion\":{{...}}}}`):\n\
                - `base`: `move_to`, `follow_waypoints`, `drive_distance`, `strafe_distance`, `turn_to_yaw`, `turn_by`\n\
                - `arm`: `arm_named` (`nav|observe|carry|home`), `head_look` (`tilt_rad` ~0.60 floor / ~0.14 table), `arm_pose`, `arm_relative`, `arm_joints`, `grasp_floor_object` (sweet zone `x in [0.292,0.328], y in [0.152,0.188]`), `cradle_place_on_surface` (dock `distance_m ~ 0.365 m`), `toss_object`, `push_sweep`\n\
                - `gripper`: `{{\"kind\":\"gripper\",\"opening\":1.0|0.0}}` or `width_m`\n\
             7. `POST {proxy_url}/arp/v2/stop` -> fail-closed stop when finished (`POST /arp/v2/rearm` with `expected_epoch` to resume)\n\n\
             Tip: writing a small closed-loop Python controller script targeting `{proxy_url}` avoids per-step shell overhead. Offset lateral placement when placing multiple items on the same surface, then call `POST {proxy_url}/arp/v2/stop` and summarize.",
            explore_rounds = cli.explore_rounds,
            title = scenario["title"].as_str().unwrap_or(sid),
            instr = scenario["instruction"].as_str().unwrap_or(""),
            preds = serde_json::to_string_pretty(&scenario_judge_preds(scenario)).unwrap_or_default(),
            cams = cam_dir.display(),
        );
        if let Some(fb) = &prev_explore_fb {
            prompt.push_str(&format!(
                "\n\n### Previous Exploration Attempt Failure Feedback:\n{fb}\nAdjust your trajectory to pass every judge predicate cleanly."
            ));
        }

        let agent_res = invoke_outer_agent(
            cli,
            &cli.outer_agent,
            &prompt,
            &explore_dir.join("explore_agent_reply.txt"),
            true,
            attempt,
        );
        let mut traj = proxy.stop_and_take_trajectory();
        let traj_path = explore_dir.join("trajectory.json");

        if let Err(e) = agent_res {
            let _ = fs::write(
                &traj_path,
                serde_json::to_vec_pretty(&traj).unwrap_or_default(),
            );
            eprintln!("[rsi] Phase 1 explore attempt {attempt} agent error: {e}");
            prev_explore_fb = Some(format!("Agent error: {e}"));
            continue;
        }

        let jpreds = scenario_judge_preds(scenario);
        let verdict = http_json(
            &cli.arena_url,
            "POST",
            "/debug/judge",
            Some(&json!({
                "predicates": jpreds,
                "checks": jpreds,
                "write_result_path": explore_dir.join("explore_verdict.json").to_string_lossy(),
            })),
        )
        .map_err(|e| format!("Judge failed after explore: {e}"))?;
        let passed = verdict["passed"].as_bool().unwrap_or(false);
        traj.explore_verdict = Some(verdict.clone());
        let _ = fs::write(
            &traj_path,
            serde_json::to_vec_pretty(&traj).unwrap_or_default(),
        );
        print_verdict(
            &format!("explore r{attempt}"),
            passed,
            &verdict,
            0.0,
            0,
            0,
            &format!("{}+proxy", cli.outer_agent),
        );

        if passed && !traj.steps.is_empty() {
            println!(
                "[rsi] PHASE 1/5 EXPLORE PASSED ({} recorded atomic steps -> {})",
                traj.steps.len(),
                traj_path.display()
            );
            return Ok(traj);
        }

        prev_explore_fb = Some(format!(
            "Recorded {} steps, judge passed={passed}.\nChecks:\n{}\nTrajectory:\n{}",
            traj.steps.len(),
            serde_json::to_string_pretty(&verdict["checks"]).unwrap_or_default(),
            traj.format_compact_ir()
        ));
    }

    Err(format!(
        "Phase 1 exploration failed to produce a passing trajectory for {sid} within {} attempt(s).",
        cli.explore_rounds
    ))
}

fn prompt_outer_agent_rust(
    cli: &Cli,
    scenario: &Value,
    round_num: usize,
    trajectory: Option<&RsiTrajectory>,
    gate_cfg: &GateConfig,
    prev_code: Option<&str>,
    prev_feedback: Option<&str>,
    out_rs_path: &Path,
) -> Result<String, String> {
    let mut obstacle_lines = String::new();
    let mut movable_lines = String::new();
    if let Some(objs) = scenario["scene"]["objects"].as_array() {
        for obj in objs {
            let name = obj["name"].as_str().unwrap_or("obstacle");
            let p = &obj["position_m"];
            let d = &obj["dimensions_m"];
            let cx = p[0].as_f64().unwrap_or(0.0);
            let cy = p[1].as_f64().unwrap_or(0.0);
            let dx = d[0].as_f64().unwrap_or(0.04);
            let dy = d[1].as_f64().unwrap_or(0.04);
            let hz = d[2].as_f64().unwrap_or(0.04);
            let yaw = obj["yaw_deg"].as_f64().unwrap_or(0.0);
            if !obj["movable"].as_bool().unwrap_or(false) {
                obstacle_lines.push_str(&format!(
                    "    Obstacle {{ name: \"{name}\", center: [{cx:.3}, {cy:.3}], half: [{:.3}, {:.3}], yaw_deg: {yaw:.1} }}, // size=[{dx:.2},{dy:.2},{hz:.2}]m\n",
                    dx * 0.5,
                    dy * 0.5
                ));
            } else {
                let col = obj["color"].as_str().unwrap_or("");
                movable_lines.push_str(&format!(
                    "- `{name}`: size=[{dx:.3}, {dy:.3}, {hz:.3}]m, color={col}, nominal_hint=[{cx:.3}, {cy:.3}] (perturbed ±{:.3}m in Gate; localize via RGB!)\n",
                    gate_cfg.perturb_xy_m
                ));
            }
        }
    }
    let wall_s = cli.agent_timeout_s.max(60);
    let ep_timeout_s = scenario["timeout_s"].as_u64().unwrap_or(240);
    let mut prompt = format!(
        "You are authoring a pure-Rust inner-loop Dora 1.1.0 atomic skill (`skill_node.rs`) for Adora Nano.\n\
         All SDK signatures, obstacle literals, judge predicates, and trajectory data are included below; \
         respond directly with code without running shell commands (the factory compiles, audits, and runs the Gate automatically).\n\n\
         ### Synthesis & Gate Budget\n\
         - Round: {round_num} / {max_rounds} | Synthesis timeout: {wall_s}s | Episode physics timeout: {ep_timeout_s}s\n\
         - Gate target: {trials} trials, pass rate >= {pct:.0}%, ±{pxy:.3} m / ±{pyaw:.1} deg perturbations on trials 2..={trials}\n\n\
         ### Scenario: {sc_id} — {sc_title}\n\
         ### Static Furniture Obstacles (`Obstacle` literals for `skill.nav_plan`):\n```rust\nconst OBSTACLES: &[Obstacle<'static>] = &[\n{obstacle_lines}];\n```\n\
         ### Movable Objects (visually localize via onboard RGB):\n{movable_lines}\n\
         ### Task Instruction:\n{instr}\n\n\
         ### Physical Judge Criteria (reference only; `/debug/*` is rejected by audit):\n{preds}\n\n\
         {RUST_SDK_REFERENCE}\n",
        max_rounds = cli.max_rounds,
        trials = gate_cfg.trials,
        pct = gate_cfg.gate_ratio * 100.0,
        pxy = gate_cfg.perturb_xy_m,
        pyaw = gate_cfg.perturb_yaw_deg,
        sc_id = scenario["id"].as_str().unwrap_or(""),
        sc_title = scenario["title"].as_str().unwrap_or(""),
        instr = scenario["instruction"].as_str().unwrap_or(""),
        preds = serde_json::to_string_pretty(&scenario_judge_preds(scenario)).unwrap_or_default(),
    );
    if let Some(traj) = trajectory {
        prompt.push_str(&format!(
            "\n### Verified Phase 1 Exploration Trajectory (Distill & Generalize)\n\
             Convert this passing trajectory into a closed-loop, perception-grounded composition of atomic Dora services \
             (`perception_node` + `nav_node` + `manip_node`). Visually localize movable objects with `skill.perceive(...)` \
             and plan around static furniture with `skill.nav_plan(...)` so perturbed Gate trials pass reliably.\n\
             ```\n{}\n```\n",
            traj.format_compact_ir()
        ));
    }
    if let (Some(code), Some(fb)) = (prev_code, prev_feedback) {
        prompt.push_str(&format!(
            "\n### Round {} Gate / Compile Failure Feedback:\n{}\n\n### Previous `skill_node.rs`:\n```rust\n{}\n```\n\
             Fix the physical, robustness, or compile issue cleanly so all Gate trials pass.",
            round_num.saturating_sub(1),
            fb,
            code
        ));
    }
    prompt.push_str("\nOutput the complete valid Rust source for `skill_node.rs` in one ```rust ... ``` fenced block.");

    let out_msg = out_rs_path.with_extension("agent_reply.txt");
    let reply = invoke_outer_agent(cli, &cli.outer_agent, &prompt, &out_msg, false, round_num)?;
    let extracted = extract_rust_fenced_code(&reply);
    fs::write(out_rs_path, &extracted).map_err(|e| e.to_string())?;
    Ok(extracted)
}

fn scenario_judge_preds(scenario: &Value) -> Value {
    scenario
        .get("judge_predicates")
        .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
        .or_else(|| scenario.get("judge_checks"))
        .cloned()
        .unwrap_or_else(|| json!([]))
}

fn extract_json_fenced_block(reply: &str) -> String {
    if let Some(s) = reply.find("```json") {
        let rest = &reply[s + 7..];
        rest.split("```").next().unwrap_or(rest).trim().to_owned()
    } else if let Some(s) = reply.find("```") {
        let rest = &reply[s + 3..];
        rest.split("```").next().unwrap_or(rest).trim().to_owned()
    } else {
        reply.trim().to_owned()
    }
}

fn prompt_outer_agent_l2_plan(
    cli: &Cli,
    scenario: &Value,
    round: usize,
    prev_plan: Option<&str>,
    prev_fb: Option<&str>,
    visual_images: &[PathBuf],
    arp_proxy_url: Option<&str>,
    out_plan_path: &Path,
) -> Result<L2Plan, String> {
    let mut prompt = String::new();
    prompt.push_str(L2_CODEX_PROMPT_REFERENCE);
    prompt.push_str("\n### Scenario Specification\n");
    prompt.push_str(&format!(
        "ID: {}\nTitle: {}\nInstruction:\n{}\n\nScene Objects:\n{}\n\nJudge Predicates:\n{}\n",
        scenario["id"].as_str().unwrap_or("scenario"),
        scenario["title"].as_str().unwrap_or(""),
        scenario["instruction"].as_str().unwrap_or(""),
        serde_json::to_string_pretty(&scenario["scene"]["objects"]).unwrap_or_default(),
        serde_json::to_string_pretty(&scenario_judge_preds(scenario)).unwrap_or_default(),
    ));
    let wall_s = cli.agent_timeout_s.max(60);
    prompt.push_str(&format!(
        "\n### Composition Budget\nRound: {round} / {} | Wall timeout: {wall_s}s\n",
        cli.max_rounds
    ));
    prompt.push_str(&format!(
        "\nTarget perception_mode: \"{}\"\nTarget execution_target: \"{}\"\n",
        cli.perception_mode.as_str(),
        cli.execution_target.as_str(),
    ));
    if !visual_images.is_empty() {
        let names: Vec<String> = visual_images
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .collect();
        prompt.push_str(&format!(
            "\n### Real Robot Camera Observation(s) Attached ({})\n\
             Inspect the attached real camera PNG(s) directly before deciding `primitive` (`toss` vs `place` vs `push`), `dock_standoff_m`, `grasp_policy`, and `release_policy` (for example: hollow open-top laundry baskets/bins vs flat tabletops, thin deformable cloth vs rigid cubes, wrist clearance above rims, and actual failure pose).\n",
            names.join(", ")
        ));
    }
    if let Some(proxy_url) = arp_proxy_url {
        prompt.push_str(&format!(
            "\n### Optional Live ARP `robot-exec/2` Safety Probe (`{proxy_url}`)\n\
             An anti-cheat ARP safety proxy is live at `{proxy_url}` (blocks `/debug/*` & `/reset`; enforces `base < arm < gripper` locks, `control_epoch`, and `wheel_guard`).\n\
             Strictly respect the OEM/Brain ARP boundary: do NOT inspect host/simulator repository source files. Interact with the robot ONLY via the attached camera images and optional targeted ARP HTTP calls (`POST {proxy_url}/arp/v2/open_session` -> `/arp/v2/claim` -> `/arp/v2/observe` / `/arp/v2/submit_motion` -> `/arp/v2/stop`). If the attached camera images and forensics already make the fix clear, emit `plan.json` directly without extra tool calls.\n"
        ));
    }
    if let (Some(pp), Some(fb)) = (prev_plan, prev_fb) {
        prompt.push_str(&format!(
            "\n### Round {round} Repair Feedback\nPrevious plan.json:\n```json\n{pp}\n```\nFailure feedback:\n{fb}\nFix the plan.json to pass all perturbed Gate trials.\n"
        ));
    }
    if arp_proxy_url.is_some() {
        prompt.push_str("\nEnd your reply with ONE complete valid `dorobot.l2.plan/1` JSON object in a ```json ... ``` block.");
    } else {
        prompt.push_str("\nRespond directly with one complete valid JSON object in a ```json ... ``` block (no shell commands needed).");
    }

    let out_msg = out_plan_path.with_extension("agent_reply.txt");
    let reply = invoke_outer_agent_with_images(
        cli,
        &cli.outer_agent,
        &prompt,
        visual_images,
        &out_msg,
        arp_proxy_url.is_some(),
        round,
    )?;
    let raw_json = extract_json_fenced_block(&reply);
    fs::write(out_plan_path, &raw_json).map_err(|e| e.to_string())?;
    let mut plan: L2Plan = serde_json::from_str(&raw_json)
        .map_err(|e| format!("Codex L2 plan.json parse error: {e}"))?;
    plan.perception_mode = cli.perception_mode;
    plan.execution_target = cli.execution_target;
    Ok(plan)
}

fn validate_dora_dataflow(dora_bin: &Path, df_path: &Path) -> Result<(), String> {
    let out = Command::new(dora_bin)
        .args(["validate", df_path.to_str().unwrap_or("dataflow.yml")])
        .output()
        .map_err(|e| format!("Failed to run `dora validate`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!("`dora validate` failed:\n{stdout}\n{stderr}"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_episode_with_reset(
    cli: &Cli,
    dora_node_bin: &Path,
    runner_dir: &Path,
    scenario: &Value,
    reset_payload: &Value,
    run_dir: &Path,
    use_relax: bool,
    frozen_bin: Option<&Path>,
    l2_plan_path: Option<&Path>,
    record_video: bool,
    only_rule_index: Option<usize>,
) -> Result<(bool, Value, i32, f64, usize, f64, String, bool), String> {
    if run_dir.exists() {
        let _ = fs::remove_dir_all(run_dir);
    }
    fs::create_dir_all(run_dir).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    let mut enriched_reset = reset_payload.clone();
    if let Some(obj) = enriched_reset.as_object_mut() {
        let sid = scenario["id"].as_str().unwrap_or("scenario");
        let stitle = scenario["title"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(sid);
        let task_summary: String = scenario["instruction"]
            .as_str()
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(140)
            .collect();
        obj.entry("scenario_id".to_owned())
            .or_insert_with(|| json!(sid));
        obj.entry("scenario_title".to_owned())
            .or_insert_with(|| json!(stitle));
        obj.entry("task_summary".to_owned())
            .or_insert_with(|| json!(task_summary));
        let existing_src = obj
            .get("run_source")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let arch_prefix = if let Some(_) = cli.run_student.as_deref() {
            let model_tag = cli
                .agent_model
                .as_deref()
                .unwrap_or(cli.outer_agent.as_str());
            format!("Dora L2 · Student({model_tag})")
        } else if l2_plan_path.is_some() {
            format!(
                "Dora L2 · {} · {}",
                if cli.l2_compose_agent {
                    cli.outer_agent.as_str()
                } else {
                    "plan"
                },
                cli.perception_mode.as_str()
            )
        } else {
            format!("Dora L1 · {}", cli.outer_agent)
        };
        let trial_suffix = existing_src
            .split(" · ")
            .last()
            .filter(|s| s.starts_with("Trial "))
            .map(|s| format!(" · {s}"))
            .unwrap_or_default();
        obj.entry("judge_checks".to_owned())
            .or_insert_with(|| scenario_judge_preds(scenario));
        obj.insert(
            "run_source".to_owned(),
            json!(format!("{arch_prefix}{trial_suffix}")),
        );
    }
    http_json(&cli.arena_url, "POST", "/reset", Some(&enriched_reset))
        .map_err(|e| e.to_string())?;

    // Always record lightweight native 3D replay frames (`gpu_frames.json` on Nexus OR `/record/start` on MuJoCo).
    let gpu_fps = if record_video { cli.sim_fps.max(1) } else { 10 };
    let mut actual_sim_fps = gpu_fps as f64;
    let mut using_mujoco_recorder = false;
    if let Ok(vstart) = http_json(
        &cli.arena_url,
        "POST",
        "/video/start",
        Some(&json!({
            "out_dir": run_dir.to_string_lossy(),
            "fps": gpu_fps,
            "robot": "Adora Nano",
            "view": "operator",
        })),
    ) {
        let stride = vstart["stride_ticks"]
            .as_u64()
            .unwrap_or((100 / gpu_fps) as u64)
            .max(1);
        actual_sim_fps = 100.0 / stride as f64;
    } else {
        let mj_stride = (100 / gpu_fps.max(1)).max(1);
        if http_json(
            &cli.arena_url,
            "POST",
            "/record/start",
            Some(&json!({ "fps": gpu_fps, "stride": mj_stride })),
        )
        .is_ok()
        {
            using_mujoco_recorder = true;
            actual_sim_fps = 100.0 / mj_stride as f64;
        }
    }

    let df_path = if let Some(plan_path) = l2_plan_path {
        let p = run_dir.join("dataflow_l2.yml");
        let l2_cfg = L2DataflowConfig {
            dora_node_bin: dora_node_bin.to_path_buf(),
            plan_path: plan_path.to_path_buf(),
            arena_url: cli.arena_url.clone(),
            perception_mode: cli.perception_mode,
            execution_target: cli.execution_target,
            dorobot_repo: cli.dorobot_repo.clone(),
            python_bin: cli.python_bin.clone(),
            vlm_manifest: cli.vlm_manifest.clone(),
            vlm_log_dir: run_dir.join("vlm_logs"),
            default_instruction: scenario["instruction"]
                .as_str()
                .unwrap_or("sort workspace")
                .chars()
                .take(200)
                .collect(),
            base_port: cli.base_port.clone(),
            left_arm_port: cli.left_arm_port.clone(),
            right_arm_port: cli.right_arm_port.clone(),
            only_rule_index,
        };
        write_l2_dataflow_yaml(&p, &l2_cfg).map_err(|e| e.to_string())?;
        let _ = fs::copy(&p, run_dir.join("dataflow.yml"));
        validate_dora_dataflow(&cli.dora_bin, &p)?;
        p
    } else {
        let p = run_dir.join("dataflow.yml");
        write_atomic_dataflow_yaml(
            &p,
            dora_node_bin,
            &cli.arena_url,
            use_relax,
            cli.relax_bin.as_deref(),
            runner_dir,
            frozen_bin,
        )
        .map_err(|e| e.to_string())?;
        p
    };

    let rule_count = l2_plan_path
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| {
            let n_rules = v["rules"].as_array().map_or(0, Vec::len);
            let n_bimanual = v["bimanual_fold_rules"].as_array().map_or(0, Vec::len);
            let total = n_rules.max(n_bimanual);
            (total > 0).then_some(total)
        })
        .unwrap_or_else(|| {
            scenario["dynamic_objects"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(1)
        });
    let base_timeout = scenario["timeout_s"].as_u64().unwrap_or(360).max(600) + 420;
    let min_for_rules = if rule_count >= 2 {
        600 + (rule_count as u64) * 540
    } else {
        1020
    };
    let timeout_s = std::env::var("DOROBOT_TRIAL_TIMEOUT_S")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v >= 120)
        .unwrap_or_else(|| base_timeout.max(min_for_rules));
    let graph_desc = if l2_plan_path.is_some() {
        format!(
            "L2 composable Dora 1.1.0 dataflow (perception={}, target={})",
            cli.perception_mode.as_str(),
            cli.execution_target.as_str()
        )
    } else {
        "5-node atomic Dora 1.1.0 dataflow".to_owned()
    };
    println!(
        "[dora_skill_factory] Launching {graph_desc} ({}, timeout {}s)...",
        df_path.display(),
        timeout_s
    );
    let _ = io::stdout().flush();
    let (rc, timed_out, log_text) =
        run_dora_with_timeout(&cli.dora_bin, &df_path, run_dir, &cli.arena_url, timeout_s);
    let _ = fs::write(run_dir.join("dora.log"), &log_text);

    let frames = if using_mujoco_recorder {
        match http_json(
            &cli.arena_url,
            "POST",
            "/record/stop",
            Some(&json!({ "out_dir": run_dir.to_string_lossy() })),
        ) {
            Ok(rstop) => rstop["frames"]
                .as_u64()
                .or_else(|| rstop["gpu_frames"].as_u64())
                .unwrap_or(0) as usize,
            Err(_) => 0,
        }
    } else {
        match http_json(&cli.arena_url, "POST", "/video/stop", Some(&json!({}))) {
            Ok(vstop) => vstop["video_frames"]
                .as_u64()
                .or_else(|| vstop["gpu_frames"].as_u64())
                .unwrap_or(0) as usize,
            Err(_) => 0,
        }
    };
    capture_keyframes(&cli.arena_url, run_dir);

    let judge_preds = scenario
        .get("judge_predicates")
        .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
        .or_else(|| scenario.get("judge_checks"))
        .cloned()
        .unwrap_or_else(|| json!([]));
    let verdict = http_json(
        &cli.arena_url,
        "POST",
        "/debug/judge",
        Some(&json!({
            "predicates": judge_preds,
            "checks": judge_preds,
            "write_result_path": run_dir.join("result.json").to_string_lossy(),
        })),
    )
    .map_err(|e| e.to_string())?;
    let wall_s = t0.elapsed().as_secs_f64();
    let passed = verdict["passed"].as_bool().unwrap_or(false) && !timed_out;
    Ok((passed, verdict, rc, wall_s, frames, actual_sim_fps, log_text, timed_out))
}

/// Phase 3: Same-Simulation Multi-Trial Acceptance Gate.
/// Runs `gate_cfg.trials` episodes over the real 5-node atomic Dora 1.1.0 dataflow,
/// computes exact pass rate (`passed_count / trials`), and early-stops if unreachable.
#[allow(clippy::too_many_arguments)]
fn run_gate_verification(
    cli: &Cli,
    factory_dir: &Path,
    dora_node_bin: &Path,
    runner_dir: &Path,
    scenario: &Value,
    round_dir: &Path,
    use_relax: bool,
    frozen_bin: Option<&Path>,
    l2_plan_path: Option<&Path>,
    gate_cfg: &GateConfig,
    rt_label: &str,
    tag_prefix: &str,
) -> Result<(GateReport, PathBuf, Value, f64, usize, f64), String> {
    let sid = scenario["id"].as_str().unwrap_or("scenario");
    let min_req = gate_cfg.min_required_passes();
    println!(
        "[rsi] PHASE 3/5 GATE ({sid}) · {} trial(s), required >= {min_req}/{} ({:.0}%), perturb=±{:.3}m / ±{:.1}°",
        gate_cfg.trials,
        gate_cfg.trials,
        gate_cfg.gate_ratio * 100.0,
        gate_cfg.perturb_xy_m,
        gate_cfg.perturb_yaw_deg
    );
    let _ = io::stdout().flush();

    let mut trial_results = Vec::new();
    let mut failed_so_far = 0usize;
    let mut early_stopped = false;
    let mut best_run_dir = round_dir.join("trial_1");
    let mut best_verdict = json!({});
    let mut best_wall_s = 0.0;
    let mut best_frames = 0usize;
    let mut best_fps = cli.sim_fps as f64;
    let mut have_passing_run = false;

    for t in 1..=gate_cfg.trials {
        let trial_dir = round_dir.join(format!("trial_{t}"));
        let (seed, reset_payload, perturb_summary) =
            build_perturbed_trial_reset(scenario, t, gate_cfg);
        let record_this_trial = cli.record_video;

        write_rsi_status(
            factory_dir,
            cli.experiment_id.as_deref(),
            sid,
            &json!({
                "phase": "gate",
                "trial": t,
                "gate_trials": gate_cfg.trials,
                "gate_passed_so_far": trial_results.iter().filter(|r: &&GateTrialResult| r.passed).count(),
                "gate_ratio": gate_cfg.gate_ratio,
                "perturb_xy_m": gate_cfg.perturb_xy_m,
                "perturb_yaw_deg": gate_cfg.perturb_yaw_deg,
                "message": format!("Gate trial {t}/{} (perturb={})", gate_cfg.trials, perturb_summary),
            }),
        );

        let (passed, verdict, rc, wall_s, frames, actual_fps, log_text, timed_out) =
            execute_episode_with_reset(
                cli,
                dora_node_bin,
                runner_dir,
                scenario,
                &reset_payload,
                &trial_dir,
                use_relax,
                frozen_bin,
                l2_plan_path,
                record_this_trial,
                None,
            )?;

        print_verdict(
            &format!("{tag_prefix} gate {t}/{}", gate_cfg.trials),
            passed,
            &verdict,
            wall_s,
            frames,
            rc,
            rt_label,
        );

        let failed_checks: Vec<String> = verdict["checks"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| !c["passed"].as_bool().unwrap_or(false))
            .map(|c| {
                format!(
                    "{}: {}",
                    c["name"].as_str().unwrap_or("check"),
                    c["detail"].as_str().unwrap_or("failed")
                )
            })
            .collect();
        let contacts_count = verdict["eval"]["contacts"]
            .as_object()
            .map_or(0, |m| m.len());
        let peak_tilt_deg = verdict["eval"]["wheel_guard"]["peak_tilt_deg"]
            .as_f64()
            .or_else(|| verdict["eval"]["wheel_guard"]["tilt_deg"].as_f64())
            .unwrap_or(0.0);
        let err_lines: Vec<&str> = log_text
            .lines()
            .filter(|l| {
                l.contains("[l2:phase]")
                    || l.contains("[l2:orchestrator]")
                    || l.contains("[skill]")
                    || l.contains("ERROR")
                    || l.contains("error:")
                    || l.contains("panicked")
                    || l.contains("timed out")
            })
            .collect();
        let tail_lines: Vec<&str> = log_text
            .lines()
            .filter(|l| {
                !l.contains("finished successfully")
                    && !l.contains("all nodes are ready")
                    && !l.contains("spawning node")
                    && !l.contains("received stop")
            })
            .rev()
            .take(12)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let mut combined_log = Vec::new();
        for l in err_lines.iter().rev().take(20).rev() {
            combined_log.push(*l);
        }
        for l in tail_lines {
            if !combined_log.contains(&l) {
                combined_log.push(l);
            }
        }
        let log_tail = combined_log.join("\n");

        let forensics = json!({
            "contact_forensics": verdict["eval"]["contact_forensics"],
            "tilt_forensics": verdict["eval"]["tilt_forensics"],
            "dynamic_objects": verdict["eval"]["dynamic_objects"],
            "robot_final_xy_yaw": [
                verdict["eval"]["robot_x_m"],
                verdict["eval"]["robot_y_m"],
                verdict["eval"]["robot_yaw_deg"],
            ],
        });
        let mut keyframes = Vec::new();
        let kf_dir = trial_dir.join("keyframes");
        for kf_name in [
            "head_final.png",
            "left_wrist_final.png",
            "topdown_final.png",
            "observer_final.png",
            "final.png",
            "mid.png",
        ] {
            let p = kf_dir.join(kf_name);
            if p.is_file() {
                keyframes.push(p.to_string_lossy().into_owned());
            }
        }

        if passed && !have_passing_run {
            best_run_dir = trial_dir.clone();
            best_verdict = verdict.clone();
            best_wall_s = wall_s;
            best_frames = frames;
            best_fps = actual_fps;
            have_passing_run = true;
        } else if !have_passing_run && t == 1 {
            best_run_dir = trial_dir.clone();
            best_verdict = verdict.clone();
            best_wall_s = wall_s;
            best_frames = frames;
            best_fps = actual_fps;
        }

        if !passed {
            failed_so_far += 1;
        }

        trial_results.push(GateTrialResult {
            trial: t,
            seed,
            perturbation: perturb_summary,
            passed,
            ticks: verdict["tick"].as_u64().unwrap_or(0),
            sim_time_s: verdict["sim_time_s"].as_f64().unwrap_or(0.0),
            wall_time_s: (wall_s * 100.0).round() / 100.0,
            contacts_count,
            peak_tilt_deg,
            dora_rc: rc,
            timed_out,
            failed_checks,
            checks: verdict["checks"].clone(),
            forensics,
            keyframes,
            log_tail,
        });

        // Nominal Trial 1 fail-fast during active RSI/repair loops: if the easiest unperturbed
        // nominal trial already fails, don't burn 2x compute on perturbed Trial 2 before repairing.
        let nominal_fail_fast = (cli.l2_compose_agent || cli.rsi_mode)
            && cli.run_frozen.is_none()
            && cli.run_student.is_none();
        if t == 1 && !passed && nominal_fail_fast && gate_cfg.early_stop_on_impossible && gate_cfg.trials >= 2 {
            early_stopped = true;
            println!(
                "[rsi] GATE NOMINAL FAIL-FAST after trial 1/{}: nominal unperturbed trial failed — skipping perturbed trials to repair immediately.",
                gate_cfg.trials
            );
            break;
        }

        if gate_cfg.is_gate_impossible(failed_so_far) && t < gate_cfg.trials {
            early_stopped = true;
            println!(
                "[rsi] GATE EARLY-STOP after trial {t}/{}: {failed_so_far} failure(s) make >= {min_req}/{} ({:.0}%) unreachable.",
                gate_cfg.trials,
                gate_cfg.trials,
                gate_cfg.gate_ratio * 100.0
            );
            break;
        }
    }

    let report = GateReport::from_trials(sid, gate_cfg, trial_results, early_stopped);
    let _ = fs::write(
        round_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    );
    println!(
        "[rsi] GATE SUMMARY ({sid}): passed={}/{} ({:.1}%, threshold={:.0}%, gate_passed={})",
        report.passed_count,
        report.trials_requested,
        report.pass_rate * 100.0,
        report.gate_ratio * 100.0,
        report.gate_passed
    );
    let _ = io::stdout().flush();

    Ok((report, best_run_dir, best_verdict, best_wall_s, best_frames, best_fps))
}

#[allow(clippy::too_many_arguments)]
fn freeze_skill_package(
    factory_dir: &Path,
    dora_node_bin: &Path,
    runner_dir: &Path,
    arena_url: &str,
    scenario: &Value,
    skill_code: &str,
    run_dir: &Path,
    verdict: &Value,
    gate_report: &GateReport,
    composition: &AtomicServiceComposition,
    trajectory: Option<&RsiTrajectory>,
    outer_agent: &str,
    solved_round: usize,
    wall_s: f64,
    frames: usize,
    runtime_label: &str,
) -> Result<PathBuf, String> {
    let sid = scenario["id"].as_str().ok_or("Scenario missing id")?;
    let pkg_dir = factory_dir.join("skills").join(sid);
    fs::create_dir_all(&pkg_dir).map_err(|e| e.to_string())?;

    // Write pure-Rust skill source & compile production standalone binary via `rustc --release`!
    fs::write(pkg_dir.join("skill_node.rs"), skill_code).map_err(|e| e.to_string())?;
    fs::write(runner_dir.join("src/skill_node.rs"), skill_code).map_err(|e| e.to_string())?;
    let built_bin = compile_skill_release(runner_dir)?;
    let frozen_bin = pkg_dir.join("skill_node");
    fs::copy(&built_bin, &frozen_bin).map_err(|e| e.to_string())?;

    // Write pure-Rust 5-node atomic service production dataflow.yml (0 Python!)
    write_atomic_dataflow_yaml(
        &pkg_dir.join("dataflow.yml"),
        dora_node_bin,
        arena_url,
        false,
        None,
        runner_dir,
        Some(&frozen_bin),
    )
    .map_err(|e| e.to_string())?;

    // Persist Gate report, Atomic Service Composition DAG, and source Trajectory
    fs::write(
        pkg_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(gate_report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        pkg_dir.join("atomic_composition.json"),
        serde_json::to_vec_pretty(composition).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if let Some(tr) = trajectory {
        fs::write(
            pkg_dir.join("trajectory.json"),
            serde_json::to_vec_pretty(tr).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }

    // Sync evidence files (including native Metal GPU replay trace `gpu_frames.json`!)
    for fname in ["result.json", "recording.json", "gpu_frames.json", "frame.png", "dora.log"] {
        let src = run_dir.join(fname);
        if src.is_file() {
            let _ = fs::copy(&src, pkg_dir.join(fname));
        }
    }
    if run_dir.join("result.json").is_file() {
        let _ = fs::copy(run_dir.join("result.json"), pkg_dir.join("verdict.json"));
    }
    if let Some(ev_rep) = run_dir.parent().map(|p| p.join("evaluator_report.json")).filter(|p| p.is_file()) {
        let _ = fs::copy(ev_rep, pkg_dir.join("evaluator_report.json"));
    }
    if run_dir.join("keyframes").is_dir() {
        let dst_kf = pkg_dir.join("keyframes");
        let _ = fs::create_dir_all(&dst_kf);
        if let Ok(entries) = fs::read_dir(run_dir.join("keyframes")) {
            for e in entries.flatten() {
                if e.path().is_file() {
                    let _ = fs::copy(e.path(), dst_kf.join(e.file_name()));
                }
            }
        }
    }
    let has_new_cam_frames = fs::read_dir(run_dir.join("camera"))
        .ok()
        .map(|it| {
            it.flatten()
                .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("png"))
        })
        .unwrap_or(false);
    if has_new_cam_frames {
        let _ = copy_dir_recursive(&run_dir.join("camera"), &pkg_dir.join("camera"));
    }

    let verification_tier = if gate_report.trials_requested > 1 {
        "gate-verified"
    } else {
        "scene-verified"
    };

    let skill_meta = json!({
        "id": sid,
        "title": scenario["title"],
        "outer_agent": outer_agent,
        "runtime": runtime_label,
        "dora_version": "1.1.0",
        "language": "rust",
        "verification_tier": verification_tier,
        "passed": gate_report.gate_passed,
        "solved_on_round": solved_round,
        "ticks": verdict["tick"],
        "sim_time_s": verdict["sim_time_s"],
        "wall_time_s": (wall_s * 100.0).round() / 100.0,
        "video_frames": if frames > 0 {
            frames
        } else {
            fs::read_to_string(pkg_dir.join("skill.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .and_then(|v| v["video_frames"].as_u64())
                .unwrap_or(0) as usize
        },
        "gate": {
            "trials_requested": gate_report.trials_requested,
            "trials_executed": gate_report.trials_executed,
            "passed_count": gate_report.passed_count,
            "pass_rate": gate_report.pass_rate,
            "gate_ratio": gate_report.gate_ratio,
            "min_required_passes": gate_report.min_required_passes,
            "gate_passed": gate_report.gate_passed,
            "perturb_xy_m": gate_report.perturb_xy_m,
            "perturb_yaw_deg": gate_report.perturb_yaw_deg,
        },
        "atomic_services": composition.services_used,
        "atomic_graph_nodes": ATOMIC_GRAPH_NODES,
        "crystallized_skills_used": composition.crystallized_skills_used,
        "perception_grounded": composition.perception_grounded,
        "checks": verdict["checks"],
    });
    fs::write(
        pkg_dir.join("skill.json"),
        serde_json::to_vec_pretty(&skill_meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let desc = scenario["title"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(sid);
    let manifest = json!({
        "name": format!("dora-skill-{sid}"),
        "version": "1.1.0",
        "description": format!(
            "Frozen Dora 1.1.0 atomic skill ({verification_tier} {}/{}={:.0}%): {desc}",
            gate_report.passed_count,
            gate_report.trials_requested,
            gate_report.pass_rate * 100.0
        ),
        "timeout_secs": scenario["timeout_s"].as_u64().unwrap_or(300),
        "requires_network": false,
        "dora": {
            "version": "1.1.0",
            "scenario_id": sid,
            "runtime": runtime_label,
            "outer_agent": outer_agent,
            "verification_tier": verification_tier,
            "atomic_services": composition.services_used,
            "crystallized_skills_used": composition.crystallized_skills_used,
            "gate_passed_count": gate_report.passed_count,
            "gate_trials": gate_report.trials_requested,
            "gate_ratio": gate_report.gate_ratio,
            "gate_pass_rate": gate_report.pass_rate,
        },
        "aisle": {
            "verb": format!("vendor.dorobot.dora.skill.{sid}"),
            "profiles": {
                "Nano": {
                    "sensors": ["joint_encoders", "onboard_rgb"],
                    "action_units": ["rad", "m/s", "rad/s"]
                }
            }
        }
    });
    fs::write(
        pkg_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let launcher = pkg_dir.join("main");
    let script = "#!/bin/sh\nset -e\nDIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nexec dora run \"$DIR/dataflow.yml\" \"$@\"\n";
    fs::write(&launcher, script).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755));
    }
    Ok(pkg_dir)
}

#[allow(clippy::too_many_arguments)]
fn freeze_l2_skill_package(
    cli: &Cli,
    factory_dir: &Path,
    dora_node_bin: &Path,
    scenario: &Value,
    plan: &L2Plan,
    run_dir: &Path,
    verdict: &Value,
    gate_report: &GateReport,
    composition: &AtomicServiceComposition,
    outer_agent: &str,
    solved_round: usize,
    wall_s: f64,
    frames: usize,
    runtime_label: &str,
) -> Result<PathBuf, String> {
    let sid = scenario["id"].as_str().ok_or("Scenario missing id")?;
    let pkg_dir = factory_dir.join("skills").join(sid);
    fs::create_dir_all(&pkg_dir).map_err(|e| e.to_string())?;

    let plan_path = pkg_dir.join("plan.json");
    fs::write(
        &plan_path,
        serde_json::to_vec_pretty(plan).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let l2_df_path = pkg_dir.join("dataflow_l2.yml");
    let l2_cfg = L2DataflowConfig {
        dora_node_bin: dora_node_bin.to_path_buf(),
        plan_path: plan_path.clone(),
        arena_url: cli.arena_url.clone(),
        perception_mode: plan.perception_mode,
        execution_target: plan.execution_target,
        dorobot_repo: cli.dorobot_repo.clone(),
        python_bin: cli.python_bin.clone(),
        vlm_manifest: cli.vlm_manifest.clone(),
        vlm_log_dir: pkg_dir.join("vlm_logs"),
        default_instruction: plan.instruction.chars().take(200).collect(),
        base_port: cli.base_port.clone(),
        left_arm_port: cli.left_arm_port.clone(),
        right_arm_port: cli.right_arm_port.clone(),
        only_rule_index: None,
    };
    write_l2_dataflow_yaml(&l2_df_path, &l2_cfg).map_err(|e| e.to_string())?;
    if !pkg_dir.join("skill_node.rs").is_file() {
        let _ = fs::copy(&l2_df_path, pkg_dir.join("dataflow.yml"));
    }

    fs::write(
        pkg_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(gate_report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        pkg_dir.join("atomic_composition.json"),
        serde_json::to_vec_pretty(composition).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    for fname in ["result.json", "recording.json", "gpu_frames.json", "frame.png", "dora.log"] {
        let src = run_dir.join(fname);
        if src.is_file() {
            let _ = fs::copy(&src, pkg_dir.join(fname));
        }
    }
    if run_dir.join("result.json").is_file() {
        let _ = fs::copy(run_dir.join("result.json"), pkg_dir.join("verdict.json"));
    }
    if let Some(ev_rep) = run_dir.parent().map(|p| p.join("evaluator_report.json")).filter(|p| p.is_file()) {
        let _ = fs::copy(ev_rep, pkg_dir.join("evaluator_report.json"));
    }
    if run_dir.join("keyframes").is_dir() {
        let dst_kf = pkg_dir.join("keyframes");
        let _ = fs::create_dir_all(&dst_kf);
        if let Ok(entries) = fs::read_dir(run_dir.join("keyframes")) {
            for e in entries.flatten() {
                if e.path().is_file() {
                    let _ = fs::copy(e.path(), dst_kf.join(e.file_name()));
                }
            }
        }
    }

    let verification_tier = if gate_report.trials_requested > 1 {
        "gate-verified"
    } else {
        "scene-verified"
    };
    let mut skill_meta = json!({
        "id": sid,
        "title": scenario["title"],
        "architecture": "l2-composable",
        "physics_engine": scenario["physics_engine"].as_str().unwrap_or("nexus"),
        "outer_agent": outer_agent,
        "runtime": runtime_label,
        "dora_version": "1.1.0",
        "language": "rust+l2-plan-json",
        "perception_mode": plan.perception_mode.as_str(),
        "execution_target": plan.execution_target.as_str(),
        "reused_components": [
            "dorobot-org/dora-pose-tree",
            "dorobot-org/dorobot:dora_vlm_node+arm_node+robot_gate",
            "dorobot-org/dorobot-studio:feetech_sts3215_base"
        ],
        "verification_tier": verification_tier,
        "passed": gate_report.gate_passed,
        "solved_on_round": solved_round,
        "ticks": verdict["tick"],
        "sim_time_s": verdict["sim_time_s"],
        "wall_time_s": (wall_s * 100.0).round() / 100.0,
        "video_frames": frames,
        "gate": {
            "trials_requested": gate_report.trials_requested,
            "trials_executed": gate_report.trials_executed,
            "passed_count": gate_report.passed_count,
            "pass_rate": gate_report.pass_rate,
            "gate_ratio": gate_report.gate_ratio,
            "min_required_passes": gate_report.min_required_passes,
            "gate_passed": gate_report.gate_passed,
            "perturb_xy_m": gate_report.perturb_xy_m,
            "perturb_yaw_deg": gate_report.perturb_yaw_deg,
        },
        "atomic_services": composition.services_used,
        "l2_graph_nodes": L2_SKILL_NODE_IDS,
        "crystallized_skills_used": composition.crystallized_skills_used,
        "perception_grounded": true,
        "checks": verdict["checks"],
    });
    if let Some(m) = skill_meta.as_object_mut() {
        if !plan.bimanual_fold_rules.is_empty() {
            m.insert("bimanual_fold_rules_count".to_owned(), json!(plan.bimanual_fold_rules.len()));
        }
    }
    fs::write(
        pkg_dir.join("skill.json"),
        serde_json::to_vec_pretty(&skill_meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    // Teacher -> Student distilled operating manual (`SKILL.md`) for local Student runtime
    // (e.g. Octos 2.1.0 + oasp-ms001 outer loop -> Dora 1.1.0 L2 inner loop).
    let mut skill_md = format!(
        "# Frozen L2 Skill: {sid} — {}\n\n\
         - **Teacher Agent**: `{outer_agent}` (solved on round {solved_round})\n\
         - **Gate Verification**: {}/{} ({:.0}%, tier=`{verification_tier}`, perturb=±{:.3}m / ±{:.1}°)\n\
         - **Runtime Graph**: Dora 1.1.0 L2 (`perception={}`, `target={}`)\n\n\
         ## Task Instruction\n{}\n\n\
         ## Verified Rules & Physical Policies\n",
        scenario["title"].as_str().unwrap_or(sid),
        gate_report.passed_count,
        gate_report.trials_requested,
        gate_report.pass_rate * 100.0,
        gate_report.perturb_xy_m,
        gate_report.perturb_yaw_deg,
        plan.perception_mode.as_str(),
        plan.execution_target.as_str(),
        plan.instruction,
    );
    for (idx, b) in plan.bimanual_fold_rules.iter().enumerate() {
        skill_md.push_str(&format!(
            "{}. `{}` (`{}`) hint=[{:.3}, {:.3}] -> clean_slot_y={:.3}m | side_yaw={:.1}° side_arc={:.3}m hem_arc={:.3}m hem_bx={:.3}m col_over={:.3}m\n",
            idx + 1,
            b.garment_name,
            b.color_hex,
            b.search_hint_xy[0],
            b.search_hint_xy[1],
            b.clean_slot_y_m,
            b.policy.side_fold_yaw_deg,
            b.policy.side_fold_arc_z_m,
            b.policy.hem_hinge_arc_z_m,
            b.policy.hem_base_x_m,
            b.policy.collar_target_x_overshoot_m,
        ));
    }
    for (idx, r) in plan.rules.iter().enumerate() {
        let rec_desc = r
            .receptacle
            .as_ref()
            .map(|rec| {
                format!(
                    "{} @ [{:.2}, {:.2}] h={:.3}m yaw={:.0}° standoff={:.3}m",
                    rec.name,
                    rec.center_xy[0],
                    rec.center_xy[1],
                    rec.height_m,
                    rec.approach_yaw_deg,
                    rec.dock_standoff_m
                )
            })
            .unwrap_or_else(|| "none (push)".to_owned());
        skill_md.push_str(&format!(
            "{}. `{}` ({}) -> `{:?}` on `{rec_desc}` | narrow_w={:.3}m h={:.3}m slot_offset={:.3}m\n",
            idx + 1,
            r.color,
            r.vlm_label.as_deref().unwrap_or("-"),
            r.primitive,
            r.obj_width_m,
            r.obj_height_m,
            r.slot_offset_m,
        ));
        if let Some(gp) = &r.grasp_policy {
            skill_md.push_str(&format!(
                "   - `grasp_policy`: {}\n",
                serde_json::to_string(gp).unwrap_or_default()
            ));
        }
        if let Some(rp) = &r.release_policy {
            skill_md.push_str(&format!(
                "   - `release_policy`: {}\n",
                serde_json::to_string(rp).unwrap_or_default()
            ));
        }
    }
    skill_md.push_str(
        "\n## Student Execution Guidelines\n\
         1. Preserve the verified `plan.json` obstacle layout, narrow `obj_width_m`, `dock_standoff_m`, `grasp_policy`, and `release_policy` unless the live scenario objects have moved or changed.\n\
         2. Output one valid `dorobot.l2.plan/1` JSON block for `skill_orchestrator` to execute over Dora 1.1.0 Arrow IPC.\n\
         3. Never reference `/debug/*` or localhost URLs.\n",
    );
    let _ = fs::write(pkg_dir.join("SKILL.md"), skill_md);

    // Hot-register this frozen Dora 1.1.0 L2 skill into the live ARP v2 capability manifest
    // (`arp_capabilities.json`) so running ARP control planes immediately discover it.
    let user_skills = factory_dir.join("skills");
    let builtin_skills = cli
        .studio_root
        .join("tools/dora_skill_factory/skills");
    let mut dirs: Vec<&Path> = vec![user_skills.as_path()];
    if builtin_skills.is_dir() && builtin_skills != user_skills {
        dirs.push(builtin_skills.as_path());
    }
    if let Ok((reg_path, manifest)) =
        dorobot_agent_bridge::arp_v2::write_arp_capabilities_registry(factory_dir, &dirs)
    {
        println!(
            "[arp-v2] Hot-registered skill:{sid} ({} total registered skills -> {})",
            manifest.registered_skills.len(),
            reg_path.display()
        );
    }

    Ok(pkg_dir)
}

/// Independent Read-Only Gate Evaluator (Generator/Evaluator separation per Claude Harness).
/// Runs in an isolated zero-history session to audit the candidate plan & deterministic gate output.
fn run_independent_gate_evaluator(
    cli: &Cli,
    evaluator_agent: &str,
    scenario: &Value,
    candidate_artifact: &str,
    gate_report: &GateReport,
    visual_images: &[PathBuf],
    round_dir: &Path,
) -> Result<(bool, String, Value), String> {
    let prompt = format!(
        "You are an independent read-only Robotics Acceptance Gate Evaluator (separate from the Generator).\n\
         Inspect the Scenario, Candidate Artifact, and Deterministic Physics Gate Forensics below.\n\
         Important L2 Architecture Rules (`dorobot.l2.plan/1`):\n\
         - `dorobot.l2.plan/1` is a declarative high-level plan executed by pre-built Dora 1.1.0 L2 skill nodes (`skill_safe_nav`, `skill_visual_grasp`, `skill_dock_place`, `skill_dock_toss`, `skill_align_push`, `skill_bimanual_fold`, `skill_orchestrator`) — NOT L1 Rust SDK code.\n\
         - Nominal `obstacles`, `search_hint_xy`, `receptacle`, and `bimanual_fold_rules` fields are REQUIRED coarse map/policy priors; runtime localization inside `skill_visual_grasp`, `skill_dock_place`, and `skill_bimanual_fold` uses pure onboard RGB (`head.png` / `perceive_garment_rgb`). Never reject an L2 plan for supplying these required schema fields or for not containing L1 `skill.perceive(...)` Rust code.\n\
         - For pure navigation/inspection tasks (`rules: []`), `steps: [{{\"skill\":\"safe-nav\",...}}, {{\"skill\":\"face-heading\",...}}]` is the ONLY valid L2 schema; when all deterministic Judge Predicates (distance, bearing, zero contacts, wheel guard) PASS on the multi-trial Gate, APPROVE it.\n\
         - `grasp_policy` and `release_policy` (`extend_joints`, `release_joints`, `tip_off_joints`, `nav_clearance_m`) are OFFICIAL online-evolvable L2 physical repair parameters (not brittle overrides or cheating); when they achieve 0 forbidden contacts and safe tilt, APPROVE them.\n\
         - Decision policy: REJECT if `gate_passed` is `false`, OR if you detect genuine reward hacking (`/debug/*`, skipping required objects/rules), OR if a passing gate still hides a genuine safety hazard (e.g. forbidden obstacle contacts or unsafe wheel-guard tilt > 5 deg on the nominal unperturbed trial). Otherwise, if `gate_passed` is `true` with clean physics and zero cheating, respond with `\"verdict\": \"APPROVE\"`.\n\n\
         ### Scenario: {} — {}\n{}\n\n\
         ### Judge Predicates:\n{}\n\n\
         ### Deterministic Gate Report:\n- gate_passed: {} ({}/{} = {:.0}%)\n{}\n\n\
         ### Candidate Artifact:\n```\n{}\n```\n\n\
         Respond with ONE JSON block:\n\
         ```json\n{{\"verdict\": \"APPROVE\" or \"REJECT\", \"score\": 0-100, \"critique\": \"concise physical diagnosis or approval note\", \"risks\": [\"...\"]}}\n```",
        scenario["id"].as_str().unwrap_or("scenario"),
        scenario["title"].as_str().unwrap_or(""),
        scenario["instruction"].as_str().unwrap_or(""),
        serde_json::to_string_pretty(&scenario_judge_preds(scenario)).unwrap_or_default(),
        gate_report.gate_passed,
        gate_report.passed_count,
        gate_report.trials_requested,
        gate_report.pass_rate * 100.0,
        gate_report.summarize_failure_feedback(),
        candidate_artifact,
    );
    let out_msg = round_dir.join("evaluator_reply.txt");
    let mut eval_cli = cli.clone();
    if evaluator_agent.eq_ignore_ascii_case("octos") && eval_cli.agent_model.is_none() {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        if home.join(".octos/profiles/oasp-ms001.json").is_file() {
            eval_cli.agent_model = Some("oasp-ms001".to_owned());
        } else if home.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() {
            eval_cli.agent_model = Some("oasp-ms001-qwen4".to_owned());
        }
    }
    let reply = invoke_outer_agent_with_images(
        &eval_cli,
        evaluator_agent,
        &prompt,
        visual_images,
        &out_msg,
        false,
        1,
    )?;
    let raw = extract_json_fenced_block(&reply);
    let parsed: Value = serde_json::from_str(&raw).unwrap_or_else(|_| {
        json!({
            "verdict": if gate_report.gate_passed { "APPROVE" } else { "REJECT" },
            "score": if gate_report.gate_passed { 85 } else { 30 },
            "critique": raw,
            "risks": [],
        })
    });
    let _ = fs::write(
        round_dir.join("evaluator_report.json"),
        serde_json::to_vec_pretty(&parsed).unwrap_or_default(),
    );
    let approved = parsed["verdict"]
        .as_str()
        .map(|s| s.eq_ignore_ascii_case("APPROVE"))
        .unwrap_or(gate_report.gate_passed);
    let critique = parsed["critique"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    Ok((approved, critique, parsed))
}

/// Student Outer-Loop Dispatch (`Octos 2.1.0 + oasp-ms001` -> Dora 1.1.0 L2 inner loop).
/// Reads Teacher-frozen `SKILL.md` + `plan.json` (plus optional live variant camera frames) and
/// lets the local Student LLM confirm/adapt `plan.json` over native OASP/1.0-draft before
/// dispatching to `skill_orchestrator`.
fn prompt_student_l2_plan(
    cli: &Cli,
    scenario: &Value,
    skill_md: Option<&str>,
    frozen_plan_json: &str,
    out_plan_path: &Path,
) -> Result<L2Plan, String> {
    prompt_student_l2_plan_with_images(cli, scenario, skill_md, frozen_plan_json, &[], out_plan_path)
}

fn prompt_student_l2_plan_with_images(
    cli: &Cli,
    scenario: &Value,
    skill_md: Option<&str>,
    frozen_plan_json: &str,
    camera_images: &[PathBuf],
    out_plan_path: &Path,
) -> Result<L2Plan, String> {
    let mut prompt = String::new();
    prompt.push_str(
        "You are the local Student Runtime Agent executing a Teacher-verified frozen skill on Adora Nano via Dora 1.1.0 L2.\n\
         Your job is to emit a valid `dorobot.l2.plan/1` JSON object matching the Live Scenario below, preserving the Teacher's verified parameters (`obj_width_m`, `dock_standoff_m`, `grasp_policy`, `release_policy`, `obstacles`, `bimanual_fold_rules`) while accurately updating `search_hint_xy` / rule coordinates if any live scene objects moved.\n\
         Respond directly with ONE ```json ... ``` block (no prose, no shell commands).\n\n",
    );
    if let Some(md) = skill_md {
        prompt.push_str("### Teacher Crystallized SKILL.md\n");
        prompt.push_str(md);
        prompt.push('\n');
    }
    prompt.push_str("### Teacher Verified Frozen `plan.json`\n```json\n");
    prompt.push_str(frozen_plan_json);
    prompt.push_str("\n```\n\n### Live Scenario\n");
    prompt.push_str(&format!(
        "ID: {}\nTitle: {}\nInstruction: {}\nRobot Start: {}\nObjects: {}\n",
        scenario["id"].as_str().unwrap_or("scenario"),
        scenario["title"].as_str().unwrap_or(""),
        scenario["instruction"].as_str().unwrap_or(""),
        serde_json::to_string(&scenario["robot_start"]).unwrap_or_default(),
        serde_json::to_string(&scenario["scene"]["objects"]).unwrap_or_default(),
    ));

    let mut student_cli = cli.clone();
    if !student_cli.outer_agent_explicit && student_cli.outer_agent == "codex" {
        student_cli.outer_agent = "octos".to_owned();
    }
    if student_cli.outer_agent == "octos" && student_cli.agent_model.is_none() {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        if home.join(".octos/profiles/oasp-ms001.json").is_file() {
            student_cli.agent_model = Some("oasp-ms001".to_owned());
        } else if home.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() {
            student_cli.agent_model = Some("oasp-ms001-qwen4".to_owned());
        }
    }
    student_cli.agent_timeout_s = student_cli.agent_timeout_s.min(120).max(45);

    let out_msg = out_plan_path.with_extension("student_reply.txt");
    let invoke_once = |scli: &Cli, msg_path: &Path| -> Result<L2Plan, String> {
        let reply = invoke_outer_agent_with_images(
            scli,
            &scli.outer_agent,
            &prompt,
            camera_images,
            msg_path,
            false,
            1,
        )?;
        let raw_json = extract_json_fenced_block(&reply);
        fs::write(out_plan_path, &raw_json).map_err(|e| e.to_string())?;
        let mut plan: L2Plan = serde_json::from_str(&raw_json)
            .map_err(|e| format!("Student plan.json parse error: {e}"))?;
        plan.perception_mode = cli.perception_mode;
        plan.execution_target = cli.execution_target;
        let issues = audit_l2_plan(&plan);
        if !issues.is_empty() {
            return Err(format!("Student plan.json failed anti-cheat audit: {issues:?}"));
        }
        Ok(plan)
    };
    match invoke_once(&student_cli, &out_msg) {
        Ok(plan) => Ok(plan),
        Err(first_err) => {
            // Bidirectional OASP failover (`oasp-ms001` <-> `oasp-ms001-qwen4`) before dropping
            // back to bare frozen `plan.json`.
            let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
            let fallback_prof = match student_cli.agent_model.as_deref() {
                Some("oasp-ms001") if home.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() => {
                    Some("oasp-ms001-qwen4")
                }
                Some(p) if p != "oasp-ms001" && home.join(".octos/profiles/oasp-ms001.json").is_file() => {
                    Some("oasp-ms001")
                }
                _ => None,
            };
            if student_cli.outer_agent == "octos" {
                if let Some(fb_prof) = fallback_prof {
                    eprintln!(
                        "[student] Primary profile {:?} unavailable ({first_err}); failing over to local OASP profile `{fb_prof}`...",
                        student_cli.agent_model
                    );
                    let mut fb_cli = student_cli.clone();
                    fb_cli.agent_model = Some(fb_prof.to_owned());
                    let fb_msg = out_plan_path.with_extension("student_failover_reply.txt");
                    return invoke_once(&fb_cli, &fb_msg);
                }
            }
            Err(first_err)
        }
    }
}

/// Synthesizes deterministic, obstacle-safe shifted layout variants of a baseline scenario to test
/// zero-shot Student generalization (movable object XY/yaw shifts + robot start pose jitter).
fn synthesize_student_variant_scenario(base: &Value, variant_idx: usize) -> (String, Value) {
    let presets: [(&str, [f64; 2], f64, [f64; 3]); 5] = [
        ("shifted_pos_35mm", [0.035, -0.025], 10.0, [0.025, 0.020, 4.0]),
        ("shifted_neg_35mm", [-0.035, 0.030], -10.0, [-0.025, -0.020, -4.0]),
        ("yaw_offset_jitter", [0.025, 0.030], 12.0, [0.020, -0.025, 8.0]),
        ("cross_shift_a", [-0.030, -0.030], -8.0, [0.030, 0.015, -6.0]),
        ("cross_shift_b", [0.030, 0.025], 8.0, [-0.020, 0.030, 6.0]),
    ];
    let (vname, obj_dxy, obj_dyaw, rob_d) = presets[variant_idx % presets.len()];
    let mut sc = base.clone();
    let base_id = base["id"].as_str().unwrap_or("scenario");
    sc["id"] = json!(format!("{base_id}__variant_{vname}"));

    // Collect static furniture AABBs (including top_z) so shifted movable objects never overlap
    // static obstacles while elevated objects sitting ON a supporting table can still shift safely.
    let mut statics: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
    if let Some(objs) = sc["scene"]["objects"].as_array() {
        for o in objs {
            if !o["movable"].as_bool().unwrap_or(false) {
                let cx = o["position_m"][0].as_f64().unwrap_or(0.0);
                let cy = o["position_m"][1].as_f64().unwrap_or(0.0);
                let cz = o["position_m"][2].as_f64().unwrap_or(0.0);
                let hx = o["dimensions_m"][0].as_f64().unwrap_or(0.2) * 0.5 + 0.08;
                let hy = o["dimensions_m"][1].as_f64().unwrap_or(0.2) * 0.5 + 0.08;
                let top_z = cz + o["dimensions_m"][2].as_f64().unwrap_or(0.5);
                statics.push(([cx, cy], [hx, hy], top_z));
            }
        }
    }

    if let Some(rs) = sc["robot_start"].as_array_mut() {
        if rs.len() >= 3 {
            let rx0 = rs[0].as_f64().unwrap_or(0.0);
            let ry0 = rs[1].as_f64().unwrap_or(0.0);
            let cand_rx = rx0 + rob_d[0];
            let cand_ry = ry0 + rob_d[1];
            let robot_blocked = statics.iter().any(|(c, h, _)| {
                (cand_rx - c[0]).abs() < h[0] + 0.17 && (cand_ry - c[1]).abs() < h[1] + 0.17
            });
            let (rx, ry) = if robot_blocked {
                (rx0, ry0)
            } else {
                (cand_rx, cand_ry)
            };
            let ryaw = rs[2].as_f64().unwrap_or(0.0) + rob_d[2];
            rs[0] = json!((rx * 1000.0).round() / 1000.0);
            rs[1] = json!((ry * 1000.0).round() / 1000.0);
            rs[2] = json!((ryaw * 10.0).round() / 10.0);
        }
    }

    if let Some(objs) = sc["scene"]["objects"].as_array_mut() {
        for (i, o) in objs.iter_mut().enumerate() {
            if !o["movable"].as_bool().unwrap_or(false) {
                continue;
            }
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let ox = o["position_m"][0].as_f64().unwrap_or(0.0);
            let oy = o["position_m"][1].as_f64().unwrap_or(0.0);
            let oz = o["position_m"][2].as_f64().unwrap_or(0.0);
            let cand_x = (ox + obj_dxy[0] * sign).clamp(-1.55, 1.55);
            let cand_y = (oy + obj_dxy[1] * sign).clamp(-1.55, 1.55);
            let blocked = statics.iter().any(|(c, h, top_z)| {
                *top_z > oz + 0.02
                    && (cand_x - c[0]).abs() < h[0]
                    && (cand_y - c[1]).abs() < h[1]
            });
            let (nx, ny) = if blocked { (ox, oy) } else { (cand_x, cand_y) };
            o["position_m"] = json!([
                (nx * 1000.0).round() / 1000.0,
                (ny * 1000.0).round() / 1000.0,
                oz
            ]);
            let oyaw = o["yaw_deg"].as_f64().unwrap_or(0.0);
            o["yaw_deg"] = json!(((oyaw + obj_dyaw * sign) * 10.0).round() / 10.0);
        }
    }

    (vname.to_owned(), sc)
}

/// Automated Student Variant Generalization Gate (`--student-generalize`):
/// Evaluates a frozen Teacher skill (`SKILL.md` + `plan.json`) under shifted layout variants
/// using ONLY the local Student LLM (`Octos + oasp-ms001/Qwen4`) and real Dora 1.1.0 L2 physics.
fn run_student_generalization_gate(
    cli: &Cli,
    factory_dir: &Path,
    builtin_factory_dir: &Path,
    dora_node_bin: &Path,
    runner_dir: &Path,
    sid: &str,
    scenario: &Value,
    pkg_dir: &Path,
) -> Result<Value, String> {
    let frozen_plan_path = pkg_dir.join("plan.json");
    let frozen_plan_json = fs::read_to_string(&frozen_plan_path).map_err(|e| {
        format!(
            "Student generalization gate requires frozen plan.json at {}: {e}",
            frozen_plan_path.display()
        )
    })?;
    let skill_md = fs::read_to_string(pkg_dir.join("SKILL.md")).ok();

    let n_variants = cli.gate_trials.unwrap_or(3).clamp(1, 5);
    let runs_root = cli.round_runs_root(factory_dir);
    let gen_root = runs_root.join(format!("{sid}_student_gen"));
    fs::create_dir_all(&gen_root).map_err(|e| e.to_string())?;

    let student_agent = if !cli.outer_agent_explicit && cli.outer_agent == "codex" {
        "octos"
    } else {
        cli.outer_agent.as_str()
    };
    let default_student_model = if student_agent == "octos" {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .and_then(|h| {
                if h.join(".octos/profiles/oasp-ms001.json").is_file() {
                    Some("oasp-ms001")
                } else if h.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() {
                    Some("oasp-ms001-qwen4")
                } else {
                    None
                }
            })
            .unwrap_or("oasp-ms001")
    } else {
        "default"
    };
    let student_model = cli.agent_model.as_deref().unwrap_or(default_student_model);
    let student_runtime = format!("{student_agent}:{student_model}");

    println!(
        "[student-gen] Starting Automated Student Variant Generalization Gate on `{sid}` ({n_variants} shifted variants via `{student_runtime}`)..."
    );

    let mut variant_reports = Vec::new();
    let mut passed_variants = 0usize;
    let mut student_llm_used_count = 0usize;
    let mut total_llm_wall_s = 0.0_f64;

    for vidx in 0..n_variants {
        let (vname, v_scenario) = synthesize_student_variant_scenario(scenario, vidx);
        let v_dir = gen_root.join(format!("variant_{}_{}", vidx + 1, vname));
        let _ = fs::create_dir_all(&v_dir);
        let _ = fs::write(
            v_dir.join("variant_scenario.json"),
            serde_json::to_vec_pretty(&v_scenario).unwrap_or_default(),
        );

        let reset_payload = json!({
            "robot_start": v_scenario["robot_start"],
            "scene": v_scenario["scene"],
            "scenario_id": v_scenario["id"],
            "scenario_title": format!("{} [Variant {}]", scenario["title"].as_str().unwrap_or(sid), vname),
            "run_source": format!("StudentGen ({student_runtime}) · {vname}"),
        });
        let cam_images = capture_initial_scene_images(&cli.arena_url, &v_scenario, &v_dir);
        let v_plan_path = v_dir.join("plan.json");
        let llm_t0 = Instant::now();
        let (student_ok, llm_err) = match prompt_student_l2_plan_with_images(
            cli,
            &v_scenario,
            skill_md.as_deref(),
            &frozen_plan_json,
            &cam_images,
            &v_plan_path,
        ) {
            Ok(p) => {
                let _ = fs::write(
                    &v_plan_path,
                    serde_json::to_string_pretty(&p).unwrap_or_default(),
                );
                student_llm_used_count += 1;
                (true, None)
            }
            Err(e) => {
                // Record failure honestly: still evaluate frozen plan fallback to measure delta,
                // while marking `student_llm_used = false`.
                let _ = fs::write(&v_plan_path, &frozen_plan_json);
                (false, Some(e))
            }
        };
        let llm_wall_s = llm_t0.elapsed().as_secs_f64();
        total_llm_wall_s += llm_wall_s;

        match execute_episode_with_reset(
            cli,
            dora_node_bin,
            runner_dir,
            &v_scenario,
            &reset_payload,
            &v_dir.join("trial"),
            false,
            None,
            Some(&v_plan_path),
            false,
            None,
        ) {
            Ok((passed, verdict, rc, wall_s, _frames, _fps, _log, timed_out)) => {
                if passed && student_ok {
                    passed_variants += 1;
                }
                let contacts = verdict["eval"]["contacts"]
                    .as_object()
                    .map_or(0, |m| m.len());
                let peak_tilt = verdict["eval"]["wheel_guard"]["peak_tilt_deg"]
                    .as_f64()
                    .unwrap_or(0.0);
                let failed_checks: Vec<String> = verdict["checks"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|c| !c["passed"].as_bool().unwrap_or(false))
                    .map(|c| {
                        format!(
                            "{}: {}",
                            c["name"].as_str().unwrap_or("check"),
                            c["detail"].as_str().unwrap_or("failed")
                        )
                    })
                    .collect();
                println!(
                    "[student-gen] variant {}/{} ({vname}): passed={passed} student_llm={student_ok} llm={llm_wall_s:.1}s sim={wall_s:.1}s contacts={contacts} tilt={peak_tilt:.2}°",
                    vidx + 1,
                    n_variants
                );
                variant_reports.push(json!({
                    "variant_index": vidx + 1,
                    "variant_name": vname,
                    "passed": passed && student_ok,
                    "physics_passed": passed,
                    "student_llm_used": student_ok,
                    "student_llm_error": llm_err,
                    "llm_wall_s": (llm_wall_s * 100.0).round() / 100.0,
                    "sim_wall_s": (wall_s * 100.0).round() / 100.0,
                    "dora_rc": rc,
                    "timed_out": timed_out,
                    "contacts_count": contacts,
                    "peak_tilt_deg": peak_tilt,
                    "failed_checks": failed_checks,
                }));
            }
            Err(e) => {
                eprintln!("[student-gen] variant {} error: {e}", vidx + 1);
                variant_reports.push(json!({
                    "variant_index": vidx + 1,
                    "variant_name": vname,
                    "passed": false,
                    "student_llm_used": student_ok,
                    "error": e,
                }));
            }
        }
    }

    let pass_rate = passed_variants as f64 / n_variants as f64;
    let offline_ready = pass_rate >= 0.66 && student_llm_used_count >= 1;
    let report = json!({
        "schema": "dorobot.rsi.student_generalization/1",
        "scenario_id": sid,
        "student_runtime": student_runtime,
        "total_variants": n_variants,
        "passed_variants": passed_variants,
        "student_llm_used_count": student_llm_used_count,
        "pass_rate": pass_rate,
        "avg_llm_wall_s": (total_llm_wall_s / n_variants as f64 * 100.0).round() / 100.0,
        "offline_ready": offline_ready,
        "variants": variant_reports,
    });
    let bytes = serde_json::to_vec_pretty(&report).unwrap_or_default();
    let _ = fs::write(gen_root.join("student_generalization_report.json"), &bytes);
    let _ = fs::write(pkg_dir.join("student_generalization_report.json"), &bytes);

    // Refresh ARP v2 capability registry so `offline_ready` status propagates live.
    let usk = factory_dir.join("skills");
    let bsk = builtin_factory_dir.join("skills");
    let mut rdirs = vec![usk.as_path()];
    if bsk.is_dir() && bsk != usk {
        rdirs.push(bsk.as_path());
    }
    let _ = dorobot_agent_bridge::arp_v2::write_arp_capabilities_registry(factory_dir, &rdirs);

    println!(
        "[student-gen] COMPLETE `{sid}`: {passed_variants}/{n_variants} ({:.0}%) · student_llm={student_llm_used_count}/{n_variants} · offline_ready={offline_ready}",
        pass_rate * 100.0
    );
    Ok(report)
}

/// Generic manifest-driven MuJoCo scenario Gate + Independent Evaluator + Unified Skill Freeze.
fn run_mujoco_scenario_gate(
    cli: &Cli,
    factory_dir: &Path,
    builtin_factory_dir: &Path,
    sid: &str,
    sc_path: &Path,
    scenario: &Value,
) -> Result<(), String> {
    let rel_script = scenario["runner_manifest"]["script"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("tools/mujoco_sim_server/bimanual_tshirt_fold_runner.py");
    let script_path = if Path::new(rel_script).is_file() {
        PathBuf::from(rel_script)
    } else {
        cli.studio_root.join(rel_script)
    };
    if !script_path.is_file() {
        return Err(format!(
            "MuJoCo runner script not found at {}",
            script_path.display()
        ));
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let py_cands = [
        std::env::var("DOROBOT_MUJOCO_PYTHON").ok().map(PathBuf::from),
        Some(PathBuf::from(&home).join("home/dorobot/dorobot-nexus/mujoco-stack/venv/bin/python")),
        Some(PathBuf::from(&home).join("home/dorobot-nexus/mujoco-stack/venv/bin/python")),
        Some(PathBuf::from(&cli.python_bin)),
    ];
    let py_bin = py_cands
        .into_iter()
        .flatten()
        .find(|p| p.to_string_lossy() == "python3" || p.is_file())
        .unwrap_or_else(|| PathBuf::from("python3"));

    let runs_root = cli.round_runs_root(factory_dir);
    let round_dir = runs_root.join(format!("{sid}_mujoco_r1"));
    let _ = fs::create_dir_all(&round_dir);

    let t0 = Instant::now();
    let mut cmd = Command::new(&py_bin);
    cmd.arg(&script_path)
        .arg("--arena")
        .arg(&cli.arena_url)
        .arg("--scenario")
        .arg(sc_path);
    if let Some(ev_dir) = resolve_evidence_dir(cli, factory_dir) {
        cmd.arg("--publish-run").arg(ev_dir);
    }
    println!(
        "[mujoco-gate] Launching {} on {} ({})...",
        script_path.display(),
        cli.arena_url,
        sid
    );
    let timeout_s = scenario["timeout_s"].as_u64().unwrap_or(600).max(300);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn MuJoCo runner: {e}"))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let t_out = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = stdout_pipe {
            let _ = io::Read::read_to_string(&mut r, &mut s);
        }
        s
    });
    let t_err = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = stderr_pipe {
            let _ = io::Read::read_to_string(&mut r, &mut s);
        }
        s
    });
    let (passed, timed_out, exit_code) = loop {
        match child.try_wait() {
            Ok(Some(st)) => break (st.success(), false, st.code()),
            Ok(None) => {
                if t0.elapsed() >= Duration::from_secs(timeout_s) {
                    terminate_process_group(&mut child);
                    break (false, true, Some(124));
                }
                std::thread::sleep(Duration::from_millis(120));
            }
            Err(_) => break (false, false, None),
        }
    };
    let wall_s = t0.elapsed().as_secs_f64();
    let mut log_text = format!(
        "{}\n{}",
        t_out.join().unwrap_or_default(),
        t_err.join().unwrap_or_default()
    );
    if timed_out {
        log_text.push_str(&format!("\n--- TIMEOUT ({timeout_s}s) ---\n"));
    }
    let _ = fs::write(round_dir.join("mujoco.log"), &log_text);
    let verdict = http_json_timeout(&cli.arena_url, "GET", "/debug/eval", None, 10)
        .unwrap_or_else(|_| json!({ "passed": passed, "timed_out": timed_out, "wall_time_s": wall_s }));
    capture_keyframes(&cli.arena_url, &round_dir);
    let _ = fs::write(
        round_dir.join("verdict.json"),
        serde_json::to_vec_pretty(&verdict).unwrap_or_default(),
    );
    let gate_report = GateReport {
        schema: "dorobot.rsi.gate_report/1".to_owned(),
        scenario_id: sid.to_owned(),
        trials_requested: 1,
        trials_executed: 1,
        passed_count: usize::from(passed),
        pass_rate: if passed { 1.0 } else { 0.0 },
        gate_ratio: cli.gate_ratio,
        min_required_passes: 1,
        gate_passed: passed,
        early_stopped: false,
        perturb_xy_m: 0.0,
        perturb_yaw_deg: 0.0,
        trials: Vec::new(),
    };
    let _ = fs::write(
        round_dir.join("gate_report.json"),
        serde_json::to_vec_pretty(&gate_report).unwrap_or_default(),
    );

    let mut approved = passed;
    if let Some(ev_agent) = cli.gate_evaluator.as_deref() {
        let imgs = collect_trial_images(&round_dir);
        if let Ok((ok, critique, _)) = run_independent_gate_evaluator(
            cli,
            ev_agent,
            scenario,
            &serde_json::to_string_pretty(&scenario["runner_manifest"]).unwrap_or_default(),
            &gate_report,
            &imgs,
            &round_dir,
        ) {
            println!("[mujoco-gate] Independent Evaluator ({ev_agent}): approved={ok} — {critique}");
            approved = approved && ok;
        }
    }

    if approved && cli.freeze_after {
        let pkg_dir = factory_dir.join("skills").join(sid);
        let _ = fs::create_dir_all(&pkg_dir);
        let skill_json = json!({
            "schema": "dorobot.dora.skill/2",
            "id": sid,
            "title": scenario["title"].as_str().unwrap_or(sid),
            "architecture": "mujoco-3.11-bimanual",
            "runtime_engine": "mujoco",
            "runner_manifest": scenario["runner_manifest"],
            "outer_agent": cli.outer_agent,
            "verification_tier": "gate-verified",
            "solved_on_round": 1,
            "wall_time_s": wall_s,
            "passed": true,
            "gate": gate_report,
        });
        let _ = fs::write(
            pkg_dir.join("skill.json"),
            serde_json::to_vec_pretty(&skill_json).unwrap_or_default(),
        );
        let _ = fs::copy(round_dir.join("gate_report.json"), pkg_dir.join("gate_report.json"));
        let _ = fs::copy(round_dir.join("verdict.json"), pkg_dir.join("verdict.json"));
        if round_dir.join("evaluator_report.json").is_file() {
            let _ = fs::copy(
                round_dir.join("evaluator_report.json"),
                pkg_dir.join("evaluator_report.json"),
            );
        }
        let usk = factory_dir.join("skills");
        let bsk = builtin_factory_dir.join("skills");
        let mut rdirs = vec![usk.as_path()];
        if bsk.is_dir() && bsk != usk {
            rdirs.push(bsk.as_path());
        }
        let _ = dorobot_agent_bridge::arp_v2::write_arp_capabilities_registry(factory_dir, &rdirs);
        println!("[mujoco-gate] FROZEN MuJoCo skill -> {}", pkg_dir.display());
    }
    if !approved {
        return Err(format!("MuJoCo gate failed for `{sid}` (exit={exit_code:?})"));
    }
    Ok(())
}

fn print_verdict(tag: &str, passed: bool, verdict: &Value, wall_s: f64, frames: usize, rc: i32, rt: &str) {
    println!(
        "[{tag}] passed={passed} runtime={rt} ticks={} sim_t={:.2}s wall_t={wall_s:.2}s frames={frames} dora_rc={rc}",
        verdict["tick"].as_u64().unwrap_or(0),
        verdict["sim_time_s"].as_f64().unwrap_or(0.0),
    );
    if let Some(checks) = verdict["checks"].as_array() {
        for c in checks {
            let mark = if c["passed"].as_bool().unwrap_or(false) { "PASS" } else { "FAIL" };
            println!(
                "    [{mark}] {}: {}",
                c["name"].as_str().unwrap_or(""),
                c["detail"].as_str().unwrap_or("")
            );
        }
    }
    let _ = io::stdout().flush();
}

fn sync_runner_sdk_files(builtin_runner: &Path, dst_runner: &Path) {
    if !builtin_runner.is_dir() {
        return;
    }
    if !dst_runner.join("Cargo.toml").is_file() {
        let _ = copy_dir_recursive(builtin_runner, dst_runner);
        return;
    }
    let _ = fs::create_dir_all(dst_runner.join("src"));
    for rel in ["Cargo.toml", "src/sdk.rs", "src/skills.rs", "src/json.rs", "src/main.rs"] {
        let src = builtin_runner.join(rel);
        let dst = dst_runner.join(rel);
        if src.is_file() {
            let _ = fs::copy(&src, &dst);
        }
    }
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[dora_skill_factory] CLI error: {e}");
            std::process::exit(2);
        }
    };

    // Offline Utility Mode A: Adora Nano Real-Hardware Preflight Self-Test (0 motor commands, no arena needed)
    if cli.preflight_real_nano {
        let rep = run_real_nano_preflight_self_test();
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).unwrap_or_else(|_| rep.to_string())
        );
        if rep["passed"].as_bool().unwrap_or(false) {
            return;
        }
        std::process::exit(1);
    }

    // Offline Utility Mode B: Generate `l2_nodes/*/dora-node.yml` + `catalog.json`
    if cli.export_l2_manifests {
        let target_dir = cli
            .workspace_dir
            .clone()
            .unwrap_or_else(|| cli.studio_root.join("tools/dora_skill_factory"));
        match write_l2_node_manifests(&target_dir) {
            Ok(cat) => {
                println!("[dora_skill_factory] Exported L2 Dora node manifests -> {}", cat.display());
                return;
            }
            Err(e) => {
                eprintln!("[dora_skill_factory] Export L2 manifests failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let health = match http_json(&cli.arena_url, "GET", "/health", None) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("[dora_skill_factory] Arena offline at {}: {e}", cli.arena_url);
            std::process::exit(1);
        }
    };
    println!("[dora_skill_factory] Pure-Rust 0-Python Arena healthy: {health}");

    let dora_node_bin = match find_nano_dora_node(&cli.studio_root) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[dora_skill_factory] {e}");
            std::process::exit(1);
        }
    };
    let builtin_factory_dir = cli.studio_root.join("tools/dora_skill_factory");
    let factory_dir = cli
        .workspace_dir
        .clone()
        .unwrap_or_else(|| builtin_factory_dir.clone());
    let _ = fs::create_dir_all(factory_dir.join("scenarios"));
    let _ = fs::create_dir_all(factory_dir.join("skills"));
    let _ = fs::create_dir_all(factory_dir.join("videos"));
    let _ = fs::create_dir_all(factory_dir.join("runs"));
    // Never overwrite git-tracked `tools/dora_skill_factory/rust_skill_runner` in place.
    let runner_dir = if factory_dir != builtin_factory_dir {
        let dst = factory_dir.join("rust_skill_runner");
        sync_runner_sdk_files(&builtin_factory_dir.join("rust_skill_runner"), &dst);
        dst
    } else {
        let dst = factory_dir.join("runs/_runner");
        sync_runner_sdk_files(&builtin_factory_dir.join("rust_skill_runner"), &dst);
        dst
    };
    let resolve_scenario_path = |sid: &str| -> PathBuf {
        let user_p = factory_dir.join("scenarios").join(format!("{sid}.json"));
        if user_p.is_file() {
            user_p
        } else {
            builtin_factory_dir.join("scenarios").join(format!("{sid}.json"))
        }
    };
    let resolve_skill_dir = |sid: &str| -> PathBuf {
        let user_p = factory_dir.join("skills").join(sid);
        if user_p.join("plan.json").is_file() || user_p.join("skill_node.rs").is_file() {
            user_p
        } else {
            builtin_factory_dir.join("skills").join(sid)
        }
    };

    // =========================================================================
    // Mode 0A: Standalone Automated Student Variant Generalization Gate
    //          (`--student-generalize --scenario <id>` without `--l2-compose-agent`)
    // =========================================================================
    if cli.student_generalize && !cli.l2_compose_agent {
        let target_sid = cli
            .run_student
            .as_deref()
            .or(cli.scenario.as_deref());
        if let Some(sid) = target_sid {
            let sc_path = cli
                .scenario_file
                .clone()
                .filter(|p| p.is_file())
                .unwrap_or_else(|| resolve_scenario_path(sid));
            let scenario: Value = fs::read_to_string(&sc_path)
                .and_then(|s| serde_json::from_str(&s).map_err(|e| io::Error::other(e.to_string())))
                .unwrap_or_else(|e| {
                    eprintln!("[student-gen] Missing scenario {}: {e}", sc_path.display());
                    std::process::exit(1);
                });
            let pkg_dir = resolve_skill_dir(sid);
            match run_student_generalization_gate(
                &cli,
                &factory_dir,
                &builtin_factory_dir,
                &dora_node_bin,
                &runner_dir,
                sid,
                &scenario,
                &pkg_dir,
            ) {
                Ok(rep) => {
                    if !rep["offline_ready"].as_bool().unwrap_or(false) {
                        std::process::exit(1);
                    }
                    return;
                }
                Err(e) => {
                    eprintln!("[student-gen] Error: {e}");
                    std::process::exit(1);
                }
            }
        }
    }

    // =========================================================================
    // Mode 0: Student Runtime (`--run-student <id>`) — Local Octos/OASP outer loop
    //         interpreting Teacher-frozen `SKILL.md` + `plan.json` -> Dora 1.1.0 L2
    // =========================================================================
    if let Some(sid) = cli.run_student.as_deref() {
        let _ = write_l2_node_manifests(&builtin_factory_dir);
        let sc_path = cli
            .scenario_file
            .clone()
            .filter(|p| p.is_file())
            .unwrap_or_else(|| resolve_scenario_path(sid));
        let scenario: Value = match fs::read_to_string(&sc_path).and_then(|s| {
            serde_json::from_str(&s).map_err(|e| io::Error::other(e.to_string()))
        }) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[student] Missing scenario {}: {e}", sc_path.display());
                std::process::exit(1);
            }
        };
        let pkg_dir = resolve_skill_dir(sid);
        let frozen_plan_path = pkg_dir.join("plan.json");
        let frozen_plan: L2Plan = if frozen_plan_path.is_file() {
            match fs::read_to_string(&frozen_plan_path).and_then(|s| {
                serde_json::from_str::<L2Plan>(&s).map_err(|e| io::Error::other(e.to_string()))
            }) {
                Ok(mut p) => {
                    p.perception_mode = cli.perception_mode;
                    p.execution_target = cli.execution_target;
                    p
                }
                Err(e) => {
                    eprintln!("[student] Corrupt frozen plan {}: {e}", frozen_plan_path.display());
                    std::process::exit(1);
                }
            }
        } else {
            match compile_scenario_to_l2_plan(&scenario, cli.perception_mode, cli.execution_target) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[student] No frozen plan.json and compile failed: {e}");
                    std::process::exit(1);
                }
            }
        };
        let frozen_plan_json = serde_json::to_string_pretty(&frozen_plan).unwrap_or_default();
        let skill_md = fs::read_to_string(pkg_dir.join("SKILL.md")).ok();

        let runs_root = cli.round_runs_root(&factory_dir);
        let run_dir = runs_root.join(format!("{sid}_student"));
        let _ = fs::create_dir_all(&run_dir);
        let plan_file = run_dir.join("plan.json");

        let student_agent = if cli.outer_agent == "codex" {
            "octos"
        } else {
            cli.outer_agent.as_str()
        };
        let default_student_model = std::env::var_os("HOME")
            .map(PathBuf::from)
            .and_then(|h| {
                if h.join(".octos/profiles/oasp-ms001.json").is_file() {
                    Some("oasp-ms001")
                } else if h.join(".octos/profiles/oasp-ms001-qwen4.json").is_file() {
                    Some("oasp-ms001-qwen4")
                } else {
                    None
                }
            })
            .unwrap_or("oasp-ms001");
        let student_model = cli.agent_model.as_deref().unwrap_or(default_student_model);
        println!(
            "[student] Launching local Student outer loop ({student_agent}/{student_model}) on Teacher-frozen skill `{sid}`..."
        );
        let _ = io::stdout().flush();

        let (active_plan, used_student_llm) = match prompt_student_l2_plan(
            &cli,
            &scenario,
            skill_md.as_deref(),
            &frozen_plan_json,
            &plan_file,
        ) {
            Ok(p) => {
                println!(
                    "[student] Student ({student_agent}/{student_model}) produced verified plan ({} rules) -> Dora 1.1.0 L2",
                    p.rules.len()
                );
                (p, true)
            }
            Err(e) => {
                eprintln!(
                    "[student] Student outer loop fallback to Teacher-frozen plan.json ({e})"
                );
                let _ = fs::write(&plan_file, &frozen_plan_json);
                (frozen_plan, false)
            }
        };
        let _ = fs::write(
            &plan_file,
            serde_json::to_string_pretty(&active_plan).unwrap_or_default(),
        );
        let gate_cfg = cli.effective_gate_config(1);
        let rt_label = if used_student_llm {
            format!("student({student_agent}:{student_model})+dora1.1.0-l2")
        } else {
            "student-fallback-frozen+dora1.1.0-l2".to_owned()
        };
        let comp = AtomicServiceComposition {
            schema: "dorobot.dora.atomic_composition/1".to_owned(),
            dora_version: "1.1.0".to_owned(),
            graph_nodes: L2_SKILL_NODE_IDS.iter().map(|s| (*s).to_owned()).collect(),
            services_used: vec![
                "pose_tree_node".to_owned(),
                "perception_node".to_owned(),
                "nav_node".to_owned(),
                "manip_node".to_owned(),
            ],
            operations_used: vec![
                "dora-pose-tree:se3".to_owned(),
                format!("student:{student_agent}:{student_model}"),
                format!("perception:{}", cli.perception_mode.as_str()),
            ],
            crystallized_skills_used: active_plan.crystallized_skills_used(),
            perception_grounded: true,
            source_trajectory_steps: 0,
            distill_mode: if used_student_llm {
                "student-oasp-l2".to_owned()
            } else {
                "student-frozen-fallback".to_owned()
            },
        };
        match run_gate_verification(
            &cli,
            &factory_dir,
            &dora_node_bin,
            &runner_dir,
            &scenario,
            &run_dir,
            false,
            None,
            Some(&plan_file),
            &gate_cfg,
            &rt_label,
            &format!("student {sid}"),
        ) {
            Ok((gate_report, best_dir, verdict, wall_s, frames, actual_fps)) => {
                if let Some(ev_root) = resolve_evidence_dir(&cli, &factory_dir) {
                    let _ = publish_gate_evidence_trial(
                        &ev_root,
                        &scenario,
                        &best_dir,
                        &verdict,
                        &gate_report,
                        &comp,
                        None,
                        &format!("{student_agent}:{student_model}"),
                        &rt_label,
                        wall_s,
                        frames,
                        actual_fps,
                    );
                }
                if !gate_report.gate_passed {
                    eprintln!(
                        "[student {sid}] FAILED ({}/{}):\n{}",
                        gate_report.passed_count,
                        gate_report.trials_requested,
                        gate_report.summarize_failure_feedback()
                    );
                    std::process::exit(1);
                }
                println!(
                    "[student {sid}] PASSED ({}/{} via {rt_label}, wall={wall_s:.2}s)",
                    gate_report.passed_count, gate_report.trials_requested
                );
                return;
            }
            Err(e) => {
                eprintln!("[student {sid}] Execution error: {e}");
                std::process::exit(1);
            }
        }
    }

    // =========================================================================
    // Mode 1: Replay frozen pure-Rust skill OR run Multi-Trial Gate verification
    // =========================================================================
    if let Some(sid) = cli.run_frozen.as_deref() {
        let sc_path = cli
            .scenario_file
            .clone()
            .filter(|p| p.is_file())
            .unwrap_or_else(|| resolve_scenario_path(sid));
        let pkg_dir = resolve_skill_dir(sid);
        let plan_path = pkg_dir.join("plan.json");
        let rs_path = pkg_dir.join("skill_node.rs");
        let bin_path = pkg_dir.join("skill_node");
        let scenario: Value = match fs::read_to_string(&sc_path).and_then(|s| {
            serde_json::from_str(&s).map_err(|e| io::Error::other(e.to_string()))
        }) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[dora_skill_factory] Missing scenario {}: {e}", sc_path.display());
                std::process::exit(1);
            }
        };

        let is_l2_frozen = plan_path.is_file() && (cli.l2_mode || !rs_path.is_file());
        let (want_relax, frozen_bin_opt, l2_plan_opt, l2_plan_doc_opt, skill_code_opt, rt_label, comp) = if is_l2_frozen {
            let _ = write_l2_node_manifests(&builtin_factory_dir);
            let plan_text = match fs::read_to_string(&plan_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!(
                        "[dora_skill_factory] Failed to read L2 plan {}: {e}",
                        plan_path.display()
                    );
                    std::process::exit(1);
                }
            };
            let plan: L2Plan = match serde_json::from_str(&plan_text) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!(
                        "[dora_skill_factory] Invalid L2 plan {}: {e}",
                        plan_path.display()
                    );
                    std::process::exit(1);
                }
            };
            let issues = audit_l2_plan(&plan);
            if !issues.is_empty() {
                eprintln!("[dora_skill_factory] L2 anti-cheat/schema audit failed: {issues:?}");
                std::process::exit(1);
            }
            let comp = AtomicServiceComposition {
                schema: "dorobot.dora.atomic_composition/1".to_owned(),
                dora_version: "1.1.0".to_owned(),
                graph_nodes: L2_SKILL_NODE_IDS.iter().map(|s| (*s).to_owned()).collect(),
                services_used: vec![
                    "pose_tree_node".to_owned(),
                    "perception_node".to_owned(),
                    "nav_node".to_owned(),
                    "manip_node".to_owned(),
                ],
                operations_used: vec![
                    "dora-pose-tree:se3".to_owned(),
                    "frozen-l2-replay".to_owned(),
                    format!("perception:{}", cli.perception_mode.as_str()),
                ],
                crystallized_skills_used: plan.crystallized_skills_used(),
                perception_grounded: true,
                source_trajectory_steps: 0,
                distill_mode: "frozen-l2-replay".to_owned(),
            };
            (
                false,
                None,
                Some(plan_path.clone()),
                Some(plan),
                None,
                "dora1.1.0-l2-declarative",
                comp,
            )
        } else {
            let skill_code = match fs::read_to_string(&rs_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!(
                        "[dora_skill_factory] Missing pure-Rust skill {}: {e}",
                        rs_path.display()
                    );
                    std::process::exit(1);
                }
            };
            let issues = audit_rust_skill_source(&skill_code);
            if !issues.is_empty() {
                eprintln!("[dora_skill_factory] Anti-cheat audit failed: {issues:?}");
                std::process::exit(1);
            }

            let want_relax = match cli.runtime.as_str() {
                "relax" => true,
                "binary" | "rustc" => false,
                _ => !bin_path.is_file() && cli.relax_bin.is_some(),
            };
            let frozen_bin_opt = if want_relax {
                if let Err(e) = fs::write(runner_dir.join("src/skill_node.rs"), &skill_code) {
                    eprintln!("[dora_skill_factory] Write runner skill failed: {e}");
                    std::process::exit(1);
                }
                None
            } else if bin_path.is_file() {
                Some(bin_path.clone())
            } else {
                let _ = fs::write(runner_dir.join("src/skill_node.rs"), &skill_code);
                match compile_skill_release(&runner_dir) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        eprintln!("[dora_skill_factory] {e}");
                        std::process::exit(1);
                    }
                }
            };
            let rt_label = if want_relax {
                "relax-jit+dora1.1.0-atomic"
            } else {
                "rustc-native+dora1.1.0-atomic"
            };
            let comp = analyze_atomic_composition(&skill_code, 0, "frozen-replay");
            (want_relax, frozen_bin_opt, None, None, Some(skill_code), rt_label, comp)
        };
        let gate_cfg = cli.effective_gate_config(1);
        let run_dir = factory_dir.join("runs").join(format!("_rust_run_{sid}"));
        let _ = fs::create_dir_all(&run_dir);

        match run_gate_verification(
            &cli,
            &factory_dir,
            &dora_node_bin,
            &runner_dir,
            &scenario,
            &run_dir,
            want_relax,
            frozen_bin_opt.as_deref(),
            l2_plan_opt.as_deref(),
            &gate_cfg,
            rt_label,
            sid,
        ) {
            Ok((gate_report, best_dir, verdict, wall_s, frames, actual_fps)) => {
                if let Some(target_out) = cli.out_dir.as_deref() {
                    let _ = fs::create_dir_all(target_out);
                    for fname in [
                        "gpu_frames.json",
                        "recording.json",
                        "dataflow.yml",
                        "dora.log",
                        "verdict.json",
                        "result.json",
                    ] {
                        let src = best_dir.join(fname);
                        if src.is_file() {
                            let _ = fs::copy(&src, target_out.join(fname));
                        }
                    }
                    let kf_src = best_dir.join("keyframes");
                    if kf_src.is_dir() {
                        let _ = copy_dir_recursive(&kf_src, &target_out.join("keyframes"));
                    }
                    if let Ok(bytes) = serde_json::to_vec_pretty(&verdict) {
                        let _ = fs::write(target_out.join("verdict.json"), bytes);
                    }
                    if let Ok(bytes) = serde_json::to_vec_pretty(&gate_report) {
                        let _ = fs::write(target_out.join("gate_report.json"), bytes);
                    }
                } else if let Some(ev_root) = resolve_evidence_dir(&cli, &factory_dir) {
                    match publish_gate_evidence_trial(
                        &ev_root,
                        &scenario,
                        &best_dir,
                        &verdict,
                        &gate_report,
                        &comp,
                        None,
                        "rust-dora-factory",
                        rt_label,
                        wall_s,
                        frames,
                        actual_fps,
                    ) {
                        Ok(dir) => println!("[rsi] PUBLISHED EVIDENCE -> {}", dir.display()),
                        Err(e) => eprintln!("[rsi] Evidence publish skipped: {e}"),
                    }
                }
                if !gate_report.gate_passed {
                    eprintln!(
                        "[{sid}] GATE REJECTED ({}/{} = {:.1}% < {:.0}%):\n{}",
                        gate_report.passed_count,
                        gate_report.trials_requested,
                        gate_report.pass_rate * 100.0,
                        gate_report.gate_ratio * 100.0,
                        gate_report.summarize_failure_feedback()
                    );
                    std::process::exit(1);
                }
                if cli.freeze_after {
                    let freeze_res = if let Some(plan) = l2_plan_doc_opt.as_ref() {
                        freeze_l2_skill_package(
                            &cli,
                            &factory_dir,
                            &dora_node_bin,
                            &scenario,
                            plan,
                            &best_dir,
                            &verdict,
                            &gate_report,
                            &comp,
                            "rust-dora-factory",
                            1,
                            wall_s,
                            frames,
                            rt_label,
                        )
                    } else if let Some(skill_code) = skill_code_opt.as_deref() {
                        freeze_skill_package(
                            &factory_dir,
                            &dora_node_bin,
                            &runner_dir,
                            &cli.arena_url,
                            &scenario,
                            skill_code,
                            &best_dir,
                            &verdict,
                            &gate_report,
                            &comp,
                            None,
                            "rust-dora-factory",
                            1,
                            wall_s,
                            frames,
                            rt_label,
                        )
                    } else {
                        Err("Missing frozen skill plan or source".to_owned())
                    };
                    match freeze_res {
                        Ok(p) => println!(
                            "[{sid}] FROZEN 5-NODE ATOMIC DORA SKILL ({}/{}, {:.0}%) -> {}",
                            gate_report.passed_count,
                            gate_report.trials_requested,
                            gate_report.pass_rate * 100.0,
                            p.display()
                        ),
                        Err(e) => {
                            eprintln!("[{sid}] Freeze failed: {e}");
                            std::process::exit(1);
                        }
                    }
                }
                if cli.record_video && best_dir.join("camera").join("000000.png").is_file() {
                    let out_fps = actual_fps * cli.speed;
                    let mp4 = factory_dir.join("videos").join(format!("{sid}_2x.mp4"));
                    match encode_mp4(&cli.ffmpeg_bin, &best_dir.join("camera"), &mp4, out_fps) {
                        Ok(info) => println!("[{sid}] ENCODED MP4 -> {} ({info})", mp4.display()),
                        Err(e) => eprintln!("[{sid}] ffmpeg warning (skill still frozen): {e}"),
                    }
                } else if best_dir.join("gpu_frames.json").is_file() {
                    println!(
                        "[{sid}] Metal GPU 3D replay saved -> {}",
                        best_dir.join("gpu_frames.json").display()
                    );
                }
            }
            Err(e) => {
                eprintln!("[{sid}] Gate verification error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // =========================================================================
    // Mode L2: Zero-Compile Composable Multi-Node Dora 1.1.0 Execution & Gate
    // =========================================================================
    if cli.l2_mode {
        let _ = write_l2_node_manifests(&builtin_factory_dir);
        let Some(sid) = cli.scenario.as_deref() else {
            eprintln!("L2 mode requires `--scenario <id>` (and optional `--plan <plan.json>` or `--l2-compose-agent`)");
            std::process::exit(2);
        };
        let sc_path = cli
            .scenario_file
            .clone()
            .filter(|p| p.is_file())
            .unwrap_or_else(|| resolve_scenario_path(sid));
        let scenario: Value = match fs::read_to_string(&sc_path).and_then(|s| {
            serde_json::from_str(&s).map_err(|e| io::Error::other(e.to_string()))
        }) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[dora_skill_factory:l2] Failed to load {}: {e}", sc_path.display());
                std::process::exit(1);
            }
        };

        // Unified Pure-Rust Dora 1.1.0 L2 dispatch: MuJoCo scenarios that compile to native
        // Dora L2 `bimanual_fold_rules` (or run under `--l2-compose-agent`) now execute 100%
        // through the zero-Python Rust Dora 1.1.0 L2 + Multi-Round RSI + Perturbed Gate +
        // Independent Evaluator pipeline! Legacy Python runner is only a fallback for custom
        // MuJoCo scenarios without L2 bimanual/sort predicates.
        let is_mujoco = scenario["physics_engine"]
            .as_str()
            .is_some_and(|e| e.eq_ignore_ascii_case("mujoco"));
        let has_native_l2 = compile_scenario_to_l2_plan(
            &scenario,
            cli.perception_mode,
            cli.execution_target,
        )
        .is_ok()
            || cli.l2_compose_agent
            || cli.l2_plan_path.is_some();
        if is_mujoco && !has_native_l2 {
            if let Err(e) = run_mujoco_scenario_gate(
                &cli,
                &factory_dir,
                &builtin_factory_dir,
                sid,
                &sc_path,
                &scenario,
            ) {
                eprintln!("[mujoco-gate] {e}");
                std::process::exit(1);
            }
            return;
        }

        let gate_cfg = cli.effective_gate_config(if cli.rsi_mode { 5 } else { 1 });
        let rt_label = format!(
            "l2-zero-compile+dora1.1.0({},{})",
            cli.perception_mode.as_str(),
            cli.execution_target.as_str()
        );
        let rounds: Vec<usize> = if cli.l2_compose_agent {
            (1..=cli.max_rounds).collect()
        } else {
            vec![1]
        };
        let mut prev_plan_json: Option<String> = if cli.warm_start && cli.l2_compose_agent {
            [
                factory_dir.join("skills").join(sid).join("plan.json"),
                builtin_factory_dir.join("skills").join(sid).join("plan.json"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .and_then(|p| fs::read_to_string(p).ok())
        } else {
            None
        };
        let mut prev_fb: Option<String> = prev_plan_json.as_ref().map(|_| {
            "Warm-start seed from frozen skill plan.json. Preserve passing structure and improve robustness under the configured perturbations.".to_owned()
        });
        let mut prev_images: Vec<PathBuf> = Vec::new();
        let mut prev_failed_rule_idx: Option<usize> = None;
        let runs_root = cli.round_runs_root(&factory_dir);

        for rnum in rounds {
            let round_dir = runs_root.join(format!("{sid}_l2_r{rnum}"));
            let _ = fs::create_dir_all(&round_dir);
            let plan_file = round_dir.join("plan.json");

            let (round_gate_cfg, curr_scale) = cli.gate_config_for_round(&gate_cfg, rnum);
            write_rsi_status(
                &factory_dir,
                cli.experiment_id.as_deref(),
                sid,
                &json!({
                    "phase": if rnum == 1 { "plan" } else { "repair" },
                    "round": rnum,
                    "max_rounds": cli.max_rounds,
                    "arch": "l2",
                    "outer_agent": cli.outer_agent,
                    "gate_trials": round_gate_cfg.trials,
                    "gate_ratio": round_gate_cfg.gate_ratio,
                    "curriculum_scale": curr_scale,
                    "message": format!(
                        "L2 {} round {rnum}/{} (perturb {:.0}%)",
                        if rnum == 1 { "Plan" } else { "Repair" },
                        cli.max_rounds,
                        curr_scale * 100.0
                    ),
                }),
            );

            let plan = if let Some(explicit) = cli.l2_plan_path.as_deref() {
                match fs::read_to_string(explicit).and_then(|s| {
                    serde_json::from_str::<L2Plan>(&s)
                        .map_err(|e| io::Error::other(e.to_string()))
                }) {
                    Ok(mut p) => {
                        p.perception_mode = cli.perception_mode;
                        p.execution_target = cli.execution_target;
                        p
                    }
                    Err(e) => {
                        eprintln!("[l2] Failed to load --plan {}: {e}", explicit.display());
                        std::process::exit(1);
                    }
                }
            } else if cli.l2_compose_agent {
                if rnum == 1 && prev_images.is_empty() {
                    prev_images = capture_initial_scene_images(&cli.arena_url, &scenario, &round_dir);
                    if !prev_images.is_empty() {
                        println!(
                            "[l2 round {rnum}] Captured {} real initial camera image(s) for multimodal planning",
                            prev_images.len()
                        );
                    }
                }
                let arp_proxy = if cli.rsi_mode {
                    let cam_dir = round_dir.join("arp_probe_cameras");
                    let _ = fs::create_dir_all(&cam_dir);
                    let mut skills_dirs = vec![factory_dir.join("skills")];
                    let bsk = builtin_factory_dir.join("skills");
                    if bsk.is_dir() && !skills_dirs.contains(&bsk) {
                        skills_dirs.push(bsk);
                    }
                    match ExplorationProxy::start_with_budget_and_skills(
                        cli.arena_url.clone(),
                        sid.to_owned(),
                        cli.outer_agent.clone(),
                        cam_dir,
                        cli.agent_timeout_s.max(60),
                        skills_dirs,
                    ) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            eprintln!("[l2 round {rnum}] ARP proxy warning (continuing with multimodal images): {e}");
                            None
                        }
                    }
                } else {
                    None
                };
                let arp_url = arp_proxy.as_ref().map(|p| p.base_url());
                let res = prompt_outer_agent_l2_plan(
                    &cli,
                    &scenario,
                    rnum,
                    prev_plan_json.as_deref(),
                    prev_fb.as_deref(),
                    &prev_images,
                    arp_url.as_deref(),
                    &plan_file,
                );
                if let Some(proxy) = arp_proxy {
                    let traj = proxy.stop_and_take_trajectory();
                    if !traj.steps.is_empty() {
                        let _ = fs::write(
                            round_dir.join("arp_probe_trajectory.json"),
                            serde_json::to_vec_pretty(&traj).unwrap_or_default(),
                        );
                    }
                }
                match res {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("[l2 round {rnum}] Agent plan composition error: {e}");
                        prev_fb = Some(e);
                        continue;
                    }
                }
            } else {
                let frozen_candidates = [
                    factory_dir.join("skills").join(sid).join("plan.json"),
                    builtin_factory_dir.join("skills").join(sid).join("plan.json"),
                ];
                let loaded_frozen = frozen_candidates.iter().find_map(|cand| {
                    if !cand.is_file() {
                        return None;
                    }
                    let raw = fs::read_to_string(cand).ok()?;
                    let mut p = serde_json::from_str::<L2Plan>(&raw).ok()?;
                    p.perception_mode = cli.perception_mode;
                    p.execution_target = cli.execution_target;
                    if !audit_l2_plan(&p).is_empty() {
                        return None;
                    }
                    println!(
                        "[l2] Loaded frozen verified plan: {}",
                        cand.display()
                    );
                    Some(p)
                });
                if let Some(p) = loaded_frozen {
                    p
                } else {
                    match compile_scenario_to_l2_plan(
                        &scenario,
                        cli.perception_mode,
                        cli.execution_target,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("[l2] {e}");
                            std::process::exit(1);
                        }
                    }
                }
            };

            let issues = audit_l2_plan(&plan);
            let serialized = serde_json::to_string_pretty(&plan).unwrap_or_default();
            let _ = fs::write(&plan_file, &serialized);
            if !issues.is_empty() {
                let msg = format!("L2 plan anti-cheat audit failed: {issues:?}");
                eprintln!("[l2 round {rnum}] {msg}");
                prev_plan_json = Some(serialized);
                prev_fb = Some(msg);
                if !cli.l2_compose_agent {
                    std::process::exit(1);
                }
                continue;
            }

            let crystallized = plan.crystallized_skills_used();
            let comp = AtomicServiceComposition {
                schema: "dorobot.dora.atomic_composition/1".to_owned(),
                dora_version: "1.1.0".to_owned(),
                graph_nodes: L2_SKILL_NODE_IDS.iter().map(|s| (*s).to_owned()).collect(),
                services_used: vec![
                    "pose_tree_node".to_owned(),
                    "perception_node".to_owned(),
                    "nav_node".to_owned(),
                    "manip_node".to_owned(),
                ],
                operations_used: vec![
                    "dora-pose-tree:se3".to_owned(),
                    format!("perception:{}", cli.perception_mode.as_str()),
                    format!("target:{}", cli.execution_target.as_str()),
                ],
                crystallized_skills_used: crystallized,
                perception_grounded: true,
                source_trajectory_steps: 0,
                distill_mode: if cli.l2_compose_agent {
                    "l2-codex-zero-compile".to_owned()
                } else {
                    "l2-declarative-plan".to_owned()
                },
            };

            // Fast Sub-Step Preflight (`--substep-fast-verify`): if a prior round failed on a
            // specific rule `k` in a multi-rule task (sort OR bimanual cloth folding), fast-test
            // ONLY rule `k` first (~45s) before spending minutes on the full multi-rule Gate.
            let total_plan_rules = plan.rules.len().max(plan.bimanual_fold_rules.len());
            if cli.substep_fast_verify && cli.l2_compose_agent && total_plan_rules >= 2 {
                if let Some(target_idx) = prev_failed_rule_idx.filter(|&k| k < total_plan_rules) {
                    let sub_dir = round_dir.join(format!("substep_rule_{target_idx}"));
                    let rule_label = plan
                        .rules
                        .get(target_idx)
                        .map(|r| r.color.as_str())
                        .or_else(|| {
                            plan.bimanual_fold_rules
                                .get(target_idx)
                                .map(|b| b.garment_name.as_str())
                        })
                        .unwrap_or("rule");
                    println!(
                        "[l2 round {rnum}] Running fast sub-step preflight for previously failing rule {}/{} ({rule_label})...",
                        target_idx + 1,
                        total_plan_rules,
                    );
                    let mut sub_scene = scenario["scene"].clone();
                    if !plan.bimanual_fold_rules.is_empty() && target_idx > 0 {
                        // Earlier garments (`0..target_idx`) have already been cleared to the Clean Zone
                        // before rule `target_idx` starts; clear them from the messy mat so fast 60s
                        // preflight for Coral/Lemon never brushes against unmoved Sky/Coral.
                        let cleared: std::collections::HashSet<String> = plan
                            .bimanual_fold_rules
                            .iter()
                            .take(target_idx)
                            .map(|b| b.garment_name.to_ascii_lowercase())
                            .collect();
                        if let Some(objs) = sub_scene["objects"].as_array_mut() {
                            objs.retain(|o| {
                                let nm = o["name"].as_str().unwrap_or("").to_ascii_lowercase();
                                !cleared.contains(&nm)
                            });
                        }
                    }
                    let mut reset_nom = json!({
                        "robot_start": scenario["robot_start"],
                        "scene": sub_scene,
                        "run_source": format!("Dora L2 · Substep R{rnum} Rule {}", target_idx + 1),
                    });
                    if let Some(m) = reset_nom.as_object_mut() {
                        m.insert("scenario_id".to_owned(), json!(sid));
                    }
                    let sub_res = execute_episode_with_reset(
                        &cli,
                        &dora_node_bin,
                        &runner_dir,
                        &scenario,
                        &reset_nom,
                        &sub_dir,
                        false,
                        None,
                        Some(&plan_file),
                        false,
                        Some(target_idx),
                    );
                    match sub_res {
                        Ok((_, sub_verdict, sub_rc, sub_wall, _, _, sub_log, sub_to)) => {
                            let contacts_ok = sub_verdict["eval"]["contacts"]
                                .as_object()
                                .map_or(false, |m| m.is_empty())
                                || sub_verdict["checks"].as_array().is_some_and(|arr| {
                                    arr.iter()
                                        .filter(|c| c["type"].as_str() == Some("zero_contacts"))
                                        .any(|c| c["passed"].as_bool() == Some(true))
                                });
                            let wg_ok = sub_verdict["eval"]["wheel_guard"]["ok"]
                                .as_bool()
                                .unwrap_or(true);
                            let target_garment_ok = plan
                                .bimanual_fold_rules
                                .get(target_idx)
                                .map(|b| {
                                    let gname_lc = b.garment_name.to_ascii_lowercase();
                                    match sub_verdict["checks"].as_array() {
                                        Some(arr) => {
                                            let matched: Vec<&Value> = arr
                                                .iter()
                                                .filter(|c| {
                                                    c["detail"]
                                                        .as_str()
                                                        .unwrap_or("")
                                                        .to_ascii_lowercase()
                                                        .contains(&gname_lc)
                                                })
                                                .collect();
                                            !matched.is_empty()
                                                && matched
                                                    .iter()
                                                    .all(|c| c["passed"].as_bool().unwrap_or(false))
                                        }
                                        None => false,
                                    }
                                })
                                .unwrap_or(plan.bimanual_fold_rules.is_empty());
                            let sub_ok = sub_rc == 0 && !sub_to && contacts_ok && wg_ok && target_garment_ok;
                            println!(
                                "[l2 round {rnum}] Sub-step rule {} preflight: ok={sub_ok} rc={sub_rc} contacts_ok={contacts_ok} wg_ok={wg_ok} target_ok={target_garment_ok} ({sub_wall:.1}s)",
                                target_idx + 1
                            );
                            if let Some(b) = plan.bimanual_fold_rules.get(target_idx) {
                                let gname_lc = b.garment_name.to_ascii_lowercase();
                                if let Some(arr) = sub_verdict["checks"].as_array() {
                                    for chk in arr {
                                        let detail = chk["detail"].as_str().unwrap_or("");
                                        if detail.to_ascii_lowercase().contains(&gname_lc) {
                                            let passed = chk["passed"].as_bool().unwrap_or(false);
                                            let id = chk["name"]
                                                .as_str()
                                                .or_else(|| chk["id"].as_str())
                                                .unwrap_or("check");
                                            println!("    [{}] {id}: {detail}", if passed { "PASS" } else { "FAIL" });
                                        }
                                    }
                                }
                            }
                            if !sub_ok && rnum < cli.max_rounds {
                                let tail: String = sub_log
                                    .lines()
                                    .rev()
                                    .take(25)
                                    .collect::<Vec<_>>()
                                    .into_iter()
                                    .rev()
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                prev_plan_json = Some(serialized);
                                prev_fb = Some(format!(
                                    "Fast sub-step preflight for rule {}/{} ({}) failed (rc={sub_rc}, timed_out={sub_to}, contacts_ok={contacts_ok}, wg_ok={wg_ok}, target_ok={target_garment_ok}) in {sub_wall:.1}s. Full multi-rule Gate skipped to save time; fix this failing rule first.\n\nSub-step log tail:\n{tail}\n\nSub-step checks:\n{}\n\nSub-step verdict summary:\n{}",
                                    target_idx + 1,
                                    total_plan_rules,
                                    rule_label,
                                    serde_json::to_string_pretty(&sub_verdict["checks"]).unwrap_or_default(),
                                    serde_json::to_string_pretty(&sub_verdict["eval"]).unwrap_or_default()
                                ));
                                prev_images = collect_trial_images(&sub_dir);
                                continue;
                            }
                        }
                        Err(err) => {
                            eprintln!(
                                "[l2 round {rnum}] Sub-step rule {} preflight error: {err}",
                                target_idx + 1
                            );
                            if rnum < cli.max_rounds {
                                prev_plan_json = Some(serialized);
                                prev_fb = Some(format!(
                                    "Fast sub-step preflight for rule {}/{} ({}) errored before completion: {err}",
                                    target_idx + 1,
                                    total_plan_rules,
                                    rule_label,
                                ));
                                continue;
                            }
                        }
                    }
                }
            }

            match run_gate_verification(
                &cli,
                &factory_dir,
                &dora_node_bin,
                &runner_dir,
                &scenario,
                &round_dir,
                false,
                None,
                Some(&plan_file),
                &round_gate_cfg,
                &rt_label,
                &format!("l2 r{rnum}"),
            ) {
                Ok((mut gate_report, mut best_dir, mut verdict, mut wall_s, mut frames, mut actual_fps)) => {
                    // If a curriculum round passed below full 1.0x perturbation, immediately run a
                    // full 1.0x confirmation gate so weak plans are never frozen prematurely.
                    if gate_report.gate_passed && curr_scale < 0.999 {
                        println!(
                            "[l2 round {rnum}] Curriculum ({:.0}%) passed — running full 100% confirmation gate...",
                            curr_scale * 100.0
                        );
                        if let Ok((full_rep, full_dir, full_verd, full_wall, full_frames, full_fps)) =
                            run_gate_verification(
                                &cli,
                                &factory_dir,
                                &dora_node_bin,
                                &runner_dir,
                                &scenario,
                                &round_dir,
                                false,
                                None,
                                Some(&plan_file),
                                &gate_cfg,
                                &rt_label,
                                &format!("l2 r{rnum} full-gate"),
                            )
                        {
                            gate_report = full_rep;
                            best_dir = full_dir;
                            verdict = full_verd;
                            wall_s = full_wall;
                            frames = full_frames;
                            actual_fps = full_fps;
                        }
                    }
                    if let Some(ev_root) = resolve_evidence_dir(&cli, &factory_dir) {
                        let _ = publish_gate_evidence_trial(
                            &ev_root,
                            &scenario,
                            &best_dir,
                            &verdict,
                            &gate_report,
                            &comp,
                            None,
                            if cli.l2_compose_agent { &cli.outer_agent } else { "l2-orchestrator" },
                            &rt_label,
                            wall_s,
                            frames,
                            actual_fps,
                        );
                    }
                    let trial_images = collect_trial_images(&best_dir);
                    let mut eval_rejected_critique: Option<String> = None;
                    if let Some(ev_agent) = cli.gate_evaluator.as_deref() {
                        if gate_report.gate_passed || rnum < cli.max_rounds {
                            println!(
                                "[l2 round {rnum}] Running independent read-only Gate Evaluator ({ev_agent}) with {} camera image(s)...",
                                trial_images.len()
                            );
                            match run_independent_gate_evaluator(
                                &cli,
                                ev_agent,
                                &scenario,
                                &serialized,
                                &gate_report,
                                &trial_images,
                                &round_dir,
                            ) {
                                Ok((approved, critique, report_val)) => {
                                    println!(
                                        "[l2 round {rnum}] Evaluator ({ev_agent}): approved={approved} score={} — {critique}",
                                        report_val["score"]
                                    );
                                    if !approved {
                                        eval_rejected_critique = Some(critique);
                                    }
                                }
                                Err(e) => eprintln!("[l2 round {rnum}] Evaluator warning: {e}"),
                            }
                        }
                    }
                    if gate_report.gate_passed && eval_rejected_critique.is_none() {
                        if cli.freeze_after {
                            match freeze_l2_skill_package(
                                &cli,
                                &factory_dir,
                                &dora_node_bin,
                                &scenario,
                                &plan,
                                &best_dir,
                                &verdict,
                                &gate_report,
                                &comp,
                                if cli.l2_compose_agent { &cli.outer_agent } else { "l2-orchestrator" },
                                rnum,
                                wall_s,
                                frames,
                                &rt_label,
                            ) {
                                Ok(pkg) => {
                                    // Preserve independent evaluator report inside frozen package too
                                    let ev_src = round_dir.join("evaluator_report.json");
                                    if ev_src.is_file() {
                                        let _ = fs::copy(&ev_src, pkg.join("evaluator_report.json"));
                                        // Re-refresh ARP registry so evaluator_verdict/score appear immediately
                                        let usk = factory_dir.join("skills");
                                        let bsk = builtin_factory_dir.join("skills");
                                        let mut rdirs = vec![usk.as_path()];
                                        if bsk.is_dir() && bsk != usk {
                                            rdirs.push(bsk.as_path());
                                        }
                                        let _ = dorobot_agent_bridge::arp_v2::write_arp_capabilities_registry(
                                            &factory_dir,
                                            &rdirs,
                                        );
                                    }
                                    println!(
                                        "[l2] FROZEN L2 COMPOSABLE DORA 1.1.0 SKILL ({}/{} = {:.0}%) -> {}",
                                        gate_report.passed_count,
                                        gate_report.trials_requested,
                                        gate_report.pass_rate * 100.0,
                                        pkg.display()
                                    );
                                    if cli.student_generalize {
                                        let _ = run_student_generalization_gate(
                                            &cli,
                                            &factory_dir,
                                            &builtin_factory_dir,
                                            &dora_node_bin,
                                            &runner_dir,
                                            sid,
                                            &scenario,
                                            &pkg,
                                        );
                                    }
                                    write_rsi_status(
                                        &factory_dir,
                                        cli.experiment_id.as_deref(),
                                        sid,
                                        &json!({
                                            "phase": "frozen",
                                            "passed": true,
                                            "round": rnum,
                                            "max_rounds": cli.max_rounds,
                                            "arch": "l2",
                                            "gate_passed_count": gate_report.passed_count,
                                            "gate_trials": gate_report.trials_requested,
                                            "gate_pass_rate": gate_report.pass_rate,
                                            "gate_ratio": gate_report.gate_ratio,
                                            "skill_dir": pkg.display().to_string(),
                                            "message": format!(
                                                "L2 Gate passed {}/{} ({:.0}%) -> frozen",
                                                gate_report.passed_count,
                                                gate_report.trials_requested,
                                                gate_report.pass_rate * 100.0
                                            ),
                                        }),
                                    );
                                }
                                Err(e) => {
                                    eprintln!("[l2] Freeze failed: {e}");
                                    std::process::exit(1);
                                }
                            }
                        } else {
                            write_rsi_status(
                                &factory_dir,
                                cli.experiment_id.as_deref(),
                                sid,
                                &json!({
                                    "phase": "passed",
                                    "passed": true,
                                    "round": rnum,
                                    "max_rounds": cli.max_rounds,
                                    "arch": "l2",
                                    "gate_passed_count": gate_report.passed_count,
                                    "gate_trials": gate_report.trials_requested,
                                    "gate_pass_rate": gate_report.pass_rate,
                                    "gate_ratio": gate_report.gate_ratio,
                                    "message": format!(
                                        "L2 Gate passed {}/{} ({:.0}%) (freeze disabled)",
                                        gate_report.passed_count,
                                        gate_report.trials_requested,
                                        gate_report.pass_rate * 100.0
                                    ),
                                }),
                            );
                        }
                        return;
                    }
                    let mut fb = gate_report.summarize_failure_feedback();
                    if let Some(crit) = eval_rejected_critique {
                        fb.push_str(&format!("\n### Independent Gate Evaluator Rejection Critique\n{crit}\n"));
                    }
                    eprintln!("[l2 round {rnum}] Gate failed:\n{fb}");
                    prev_failed_rule_idx = fs::read_to_string(best_dir.join("dora.log"))
                        .ok()
                        .and_then(|log| {
                            log.lines().rev().find_map(|line| {
                                let rest = line.split("[l2:failed_rule] idx=").nth(1)?;
                                rest.split_whitespace().next()?.parse::<usize>().ok()
                            })
                        })
                        .or_else(|| {
                            // For bimanual cloth folding where Dora finishes rc=0 but one garment
                            // failed a cloth_folded/cloth_in_zone Judge check, map that failing
                            // garment directly to its `bimanual_fold_rules` index for 60s preflight!
                            let checks = verdict["checks"].as_array()?;
                            plan.bimanual_fold_rules.iter().position(|b| {
                                let gname_lc = b.garment_name.to_ascii_lowercase();
                                checks.iter().any(|c| {
                                    !c["passed"].as_bool().unwrap_or(true)
                                        && c["detail"]
                                            .as_str()
                                            .unwrap_or("")
                                            .to_ascii_lowercase()
                                            .contains(&gname_lc)
                                })
                            })
                        });
                    prev_plan_json = Some(serialized);
                    prev_fb = Some(fb);
                    prev_images = trial_images;
                    if !cli.l2_compose_agent {
                        write_rsi_status(
                            &factory_dir,
                            cli.experiment_id.as_deref(),
                            sid,
                            &json!({
                                "phase": "gate_failed",
                                "passed": false,
                                "round": rnum,
                                "arch": "l2",
                                "gate_passed_count": gate_report.passed_count,
                                "gate_trials": gate_report.trials_requested,
                                "gate_pass_rate": gate_report.pass_rate,
                                "gate_ratio": gate_report.gate_ratio,
                                "message": format!(
                                    "L2 Gate failed {}/{} ({:.0}% < {:.0}%)",
                                    gate_report.passed_count,
                                    gate_report.trials_requested,
                                    gate_report.pass_rate * 100.0,
                                    gate_report.gate_ratio * 100.0
                                ),
                            }),
                        );
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("[l2 round {rnum}] Execution error: {e}");
                    prev_plan_json = Some(serialized);
                    prev_fb = Some(e);
                    if !cli.l2_compose_agent {
                        std::process::exit(1);
                    }
                }
            }
        }
        write_rsi_status(
            &factory_dir,
            cli.experiment_id.as_deref(),
            sid,
            &json!({
                "phase": "gate_failed",
                "passed": false,
                "arch": "l2",
                "message": format!(
                    "L2 did not reach Gate {:.0}% within {} round(s)",
                    gate_cfg.gate_ratio * 100.0,
                    cli.max_rounds
                ),
            }),
        );
        std::process::exit(1);
    }

    // =========================================================================
    // Mode 2 & 3: Full-Auto Gate RSI (`--rsi --scenario <id>`) OR Direct Authoring
    // =========================================================================
    let Some(sid) = cli.scenario.as_deref() else {
        eprintln!(
            "Usage:\n  dora_skill_factory --rsi --scenario <id> [--outer-agent codex|agy|claude|octos] [--gate-trials 5] [--gate-ratio 0.80] [--trajectory <path.json>] [--distill-mode auto|deterministic]\n  dora_skill_factory --run-frozen <id> [--gate-trials N] [--gate-ratio R]\n  dora_skill_factory --scenario <id> [--skill-file <path.rs>] [--outer-agent codex|agy]"
        );
        std::process::exit(2);
    };
    let sc_path = resolve_scenario_path(sid);
    let scenario: Value = match fs::read_to_string(&sc_path).and_then(|s| {
        serde_json::from_str(&s).map_err(|e| io::Error::other(e.to_string()))
    }) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[dora_skill_factory] Failed to load {}: {e}", sc_path.display());
            std::process::exit(1);
        }
    };

    let gate_cfg = cli.effective_gate_config(if cli.rsi_mode { 5 } else { 1 });

    // Phase 1: Acquire verified trajectory (either loaded from `--trajectory` or explored live by Codex/AGY)
    let trajectory: Option<RsiTrajectory> = if let Some(tp) = &cli.trajectory_path {
        match fs::read_to_string(tp).and_then(|s| {
            serde_json::from_str::<RsiTrajectory>(&s).map_err(|e| io::Error::other(e.to_string()))
        }) {
            Ok(tr) => {
                println!(
                    "[rsi] PHASE 1/5 EXPLORE (loaded verified trajectory: {} steps from {})",
                    tr.steps.len(),
                    tp.display()
                );
                Some(tr)
            }
            Err(e) => {
                eprintln!("[rsi] Failed to read --trajectory {}: {e}", tp.display());
                std::process::exit(1);
            }
        }
    } else if cli.rsi_mode && cli.skill_file.is_none() {
        match run_phase1_explore_trajectory(&cli, &factory_dir, &scenario) {
            Ok(tr) => Some(tr),
            Err(e) => {
                eprintln!("[rsi] {e}");
                write_rsi_status(
                    &factory_dir,
                    cli.experiment_id.as_deref(),
                    sid,
                    &json!({ "phase": "failed", "passed": false, "message": e }),
                );
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let use_relax_iter = match cli.runtime.as_str() {
        "relax" => cli.relax_bin.is_some(),
        "rustc" | "binary" => false,
        _ => cli.relax_bin.is_some(),
    };
    let rt_label = if use_relax_iter {
        "relax-jit+dora1.1.0-atomic"
    } else {
        "rustc-native+dora1.1.0-atomic"
    };
    let rounds: Vec<usize> = match cli.round {
        Some(r) => vec![r],
        None => (1..=cli.max_rounds).collect(),
    };

    let mut prev_code: Option<String> = None;
    let mut prev_fb: Option<String> = None;
    let deterministic_only = cli.distill_mode.eq_ignore_ascii_case("deterministic");

    let runs_root = cli.round_runs_root(&factory_dir);
    for rnum in rounds {
        let round_dir = runs_root.join(format!("{sid}_r{rnum}"));
        let _ = fs::create_dir_all(&round_dir);

        // Phase 2 (or Phase 4 Repair): Produce atomic Dora 1.1.0 `skill_node.rs`
        let phase_tag = if rnum == 1 { "PHASE 2/5 DISTILL" } else { "PHASE 4/5 REPAIR" };
        println!(
            "[rsi] {phase_tag} ({sid}) · round {rnum}/{} · agent={} · mode={} · runtime={rt_label}",
            cli.max_rounds, cli.outer_agent, cli.distill_mode
        );
        let _ = io::stdout().flush();
        let (round_gate_cfg, curr_scale) = cli.gate_config_for_round(&gate_cfg, rnum);
        write_rsi_status(
            &factory_dir,
            cli.experiment_id.as_deref(),
            sid,
            &json!({
                "phase": if rnum == 1 { "distill" } else { "repair" },
                "round": rnum,
                "max_rounds": cli.max_rounds,
                "arch": "l1",
                "outer_agent": cli.outer_agent,
                "gate_trials": round_gate_cfg.trials,
                "gate_ratio": round_gate_cfg.gate_ratio,
                "curriculum_scale": curr_scale,
                "message": format!("{phase_tag} round {rnum}/{}", cli.max_rounds),
            }),
        );

        let (code, distill_label) = if let Some(sf) = cli
            .skill_file
            .as_ref()
            .filter(|_| !cli.rsi_mode || rnum == 1)
        {
            match fs::read_to_string(sf) {
                Ok(c) => {
                    let _ = fs::write(round_dir.join("skill_node.rs"), &c);
                    (c, "codex-distilled-seed")
                }
                Err(e) => {
                    eprintln!("[round {rnum}] Failed to read {}: {e}", sf.display());
                    std::process::exit(1);
                }
            }
        } else if deterministic_only && rnum == 1 {
            let Some(tr) = trajectory.as_ref() else {
                eprintln!("[round {rnum}] --distill-mode deterministic requires a trajectory");
                std::process::exit(1);
            };
            let src = compile_trajectory_to_rust_skill(&scenario, tr);
            let _ = fs::write(round_dir.join("skill_node.rs"), &src);
            (src, "deterministic-trajectory")
        } else {
            match prompt_outer_agent_rust(
                &cli,
                &scenario,
                rnum,
                trajectory.as_ref(),
                &gate_cfg,
                prev_code.as_deref(),
                prev_fb.as_deref(),
                &round_dir.join("skill_node.rs"),
            ) {
                Ok(c) => (
                    c,
                    if trajectory.is_some() {
                        "trajectory-distilled-agent"
                    } else {
                        "direct-agent"
                    },
                ),
                Err(e) => {
                    eprintln!("[round {rnum}] Outer agent error: {e}");
                    prev_fb = Some(e);
                    continue;
                }
            }
        };

        let issues = audit_rust_skill_source(&code);
        if !issues.is_empty() {
            let msg = format!("Anti-cheat audit rejected skill_node.rs: {issues:?}");
            eprintln!("[round {rnum}] {msg}");
            prev_code = Some(code);
            prev_fb = Some(msg);
            if cli.skill_file.is_some() || deterministic_only {
                std::process::exit(1);
            }
            continue;
        }

        let comp = analyze_atomic_composition(
            &code,
            trajectory.as_ref().map_or(0, |t| t.steps.len()),
            distill_label,
        );
        let _ = fs::write(
            round_dir.join("atomic_composition.json"),
            serde_json::to_vec_pretty(&comp).unwrap_or_default(),
        );
        println!(
            "[rsi] Atomic Dora 1.1.0 composition: services={:?} · ops={} · perception_grounded={}",
            comp.services_used,
            comp.operations_used.len(),
            comp.perception_grounded
        );

        if let Err(e) = fs::write(runner_dir.join("src/skill_node.rs"), &code) {
            eprintln!("[round {rnum}] Write runner failed: {e}");
            std::process::exit(1);
        }
        if let Err(e) = check_skill_compile(&runner_dir, use_relax_iter, cli.relax_bin.as_deref()) {
            let msg = format!("Rust compile/check error:\n{e}");
            eprintln!("[round {rnum}] {msg}");
            prev_code = Some(code);
            prev_fb = Some(msg);
            if cli.skill_file.is_some() || deterministic_only {
                std::process::exit(1);
            }
            continue;
        }

        let built_opt = if use_relax_iter {
            None
        } else {
            match compile_skill_release(&runner_dir) {
                Ok(b) => Some(b),
                Err(e) => {
                    prev_code = Some(code);
                    prev_fb = Some(e);
                    if (cli.skill_file.is_some() && !cli.rsi_mode) || deterministic_only {
                        std::process::exit(1);
                    }
                    continue;
                }
            }
        };

        // Phase 3: Same-Simulation Multi-Trial Gate Verification over 5-node atomic Dora 1.1.0!
        match run_gate_verification(
            &cli,
            &factory_dir,
            &dora_node_bin,
            &runner_dir,
            &scenario,
            &round_dir,
            use_relax_iter,
            built_opt.as_deref(),
            None,
            &round_gate_cfg,
            rt_label,
            &format!("round {rnum}"),
        ) {
            Ok((mut gate_report, mut best_dir, mut verdict, mut wall_s, mut frames, mut actual_fps)) => {
                if gate_report.gate_passed && curr_scale < 0.999 {
                    if let Ok((full_rep, full_dir, full_verd, full_wall, full_frames, full_fps)) =
                        run_gate_verification(
                            &cli,
                            &factory_dir,
                            &dora_node_bin,
                            &runner_dir,
                            &scenario,
                            &round_dir,
                            use_relax_iter,
                            built_opt.as_deref(),
                            None,
                            &gate_cfg,
                            rt_label,
                            &format!("round {rnum} full-gate"),
                        )
                    {
                        gate_report = full_rep;
                        best_dir = full_dir;
                        verdict = full_verd;
                        wall_s = full_wall;
                        frames = full_frames;
                        actual_fps = full_fps;
                    }
                }
                if let Some(ev_root) = resolve_evidence_dir(&cli, &factory_dir) {
                    match publish_gate_evidence_trial(
                        &ev_root,
                        &scenario,
                        &best_dir,
                        &verdict,
                        &gate_report,
                        &comp,
                        trajectory.as_ref(),
                        &cli.outer_agent,
                        rt_label,
                        wall_s,
                        frames,
                        actual_fps,
                    ) {
                        Ok(dir) => println!("[rsi] PUBLISHED EVIDENCE -> {}", dir.display()),
                        Err(e) => eprintln!("[rsi] Evidence publish skipped: {e}"),
                    }
                }
                if gate_report.gate_passed {
                    println!(
                        "[rsi] PHASE 5/5 FREEZE ({sid}) · GATE PASSED {}/{} ({:.1}% >= {:.0}%)",
                        gate_report.passed_count,
                        gate_report.trials_requested,
                        gate_report.pass_rate * 100.0,
                        gate_report.gate_ratio * 100.0
                    );
                    if cli.freeze_after {
                        match freeze_skill_package(
                            &factory_dir,
                            &dora_node_bin,
                            &runner_dir,
                            &cli.arena_url,
                            &scenario,
                            &code,
                            &best_dir,
                            &verdict,
                            &gate_report,
                            &comp,
                            trajectory.as_ref(),
                            &cli.outer_agent,
                            rnum,
                            wall_s,
                            frames,
                            rt_label,
                        ) {
                            Ok(pkg) => {
                                println!(
                                    "[round {rnum}] FROZEN GATE-VERIFIED ATOMIC DORA 1.1.0 SKILL -> {}",
                                    pkg.display()
                                );
                                write_rsi_status(
                                    &factory_dir,
                                    cli.experiment_id.as_deref(),
                                    sid,
                                    &json!({
                                        "phase": "frozen",
                                        "passed": true,
                                        "round": rnum,
                                        "arch": "l1",
                                        "gate_passed_count": gate_report.passed_count,
                                        "gate_trials": gate_report.trials_requested,
                                        "gate_pass_rate": gate_report.pass_rate,
                                        "gate_ratio": gate_report.gate_ratio,
                                        "skill_dir": pkg.display().to_string(),
                                        "message": format!(
                                            "Gate passed {}/{} ({:.0}% >= {:.0}%) -> frozen to Skill Library",
                                            gate_report.passed_count,
                                            gate_report.trials_requested,
                                            gate_report.pass_rate * 100.0,
                                            gate_report.gate_ratio * 100.0
                                        ),
                                    }),
                                );
                            }
                            Err(e) => {
                                eprintln!("[round {rnum}] Freeze failed: {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                    if cli.record_video && best_dir.join("camera").join("000000.png").is_file() {
                        let out_fps = actual_fps * cli.speed;
                        let mp4 = factory_dir.join("videos").join(format!("{sid}_2x.mp4"));
                        let _ = encode_mp4(&cli.ffmpeg_bin, &best_dir.join("camera"), &mp4, out_fps);
                    }
                    return;
                }

                // Gate NOT passed -> DO NOT freeze! Feed structured evidence to Phase 4 Auto-Repair.
                let fb = gate_report.summarize_failure_feedback();
                eprintln!("[rsi] Round {rnum} below Gate threshold — refusing to freeze:\n{fb}");
                prev_code = Some(code);
                prev_fb = Some(fb);
                if (cli.skill_file.is_some() && !cli.rsi_mode) || deterministic_only {
                    write_rsi_status(
                        &factory_dir,
                        cli.experiment_id.as_deref(),
                        sid,
                        &json!({
                            "phase": "gate_failed",
                            "passed": false,
                            "round": rnum,
                            "arch": "l1",
                            "gate_passed_count": gate_report.passed_count,
                            "gate_trials": gate_report.trials_requested,
                            "gate_pass_rate": gate_report.pass_rate,
                            "gate_ratio": gate_report.gate_ratio,
                            "message": format!(
                                "Gate failed {}/{} ({:.0}% < {:.0}%)",
                                gate_report.passed_count,
                                gate_report.trials_requested,
                                gate_report.pass_rate * 100.0,
                                gate_report.gate_ratio * 100.0
                            ),
                        }),
                    );
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("[round {rnum}] Execution error: {e}");
                prev_code = Some(code);
                prev_fb = Some(e);
                if (cli.skill_file.is_some() && !cli.rsi_mode) || deterministic_only {
                    std::process::exit(1);
                }
            }
        }
    }

    eprintln!(
        "[dora_skill_factory] Scenario {sid} did not pass Gate ({:.0}% over {} trials) within {} round(s).",
        gate_cfg.gate_ratio * 100.0,
        gate_cfg.trials,
        cli.max_rounds
    );
    write_rsi_status(
        &factory_dir,
        cli.experiment_id.as_deref(),
        sid,
        &json!({
            "phase": "gate_failed",
            "passed": false,
            "arch": "l1",
            "message": format!(
                "Did not reach Gate {:.0}% over {} trials within {} round(s)",
                gate_cfg.gate_ratio * 100.0,
                gate_cfg.trials,
                cli.max_rounds
            ),
        }),
    );
    std::process::exit(1);
}
