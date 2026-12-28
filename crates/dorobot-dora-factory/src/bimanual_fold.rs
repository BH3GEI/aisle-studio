//! Pure-Rust Onboard RGB Garment Perception & Parameterized Bimanual Folding L2 Skill Primitives.
//!
//! Zero Python controllers, zero oracle `/vision/detect` ground-truth vertex access:
//! - Perception (`perceive_garment_from_rgb_png`) decodes raw onboard `head.png` RGB images,
//!   segments any target garment by adaptive HSV color distance, ray-projects every foreground
//!   pixel onto the calibrated workbench plane (`z = mat_top_z`) using URDF camera FK
//!   (`cameras.head.{pos_world, xmat_world, fovy_deg}`), de-biases perspective foreshortening
//!   on a uniform 5 mm world grid, selects the connected component matching `hint_y`, and
//!   extracts all 8 semantic garment keypoints (collar, shoulders, sleeve cuffs, hem corners)
//!   plus silhouette flatness / aspect / area / sleeve-span metrics purely from RGB pixels.
//! - Execution (`exec_bimanual_fold_garment`) runs the 5-stage bimanual T-shirt square-folding
//!   sequence through pure-Rust Dora 1.1.0 Arrow IPC (`L2BimanualClient`), driven entirely by
//!   online-evolvable `L2BimanualFoldPolicy` parameters in `plan.json` so outer RSI agents
//!   (Codex / Octos) can diagnose physical fold failures and evolve parameters across rounds
//!   with zero recompilation.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::Cursor;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const BASE_X_DEFAULT: f64 = 0.015;
pub const MAT_TOP_Z_DEFAULT: f64 = 0.260;
pub const GRIP_OPEN: f64 = -0.29;
pub const GRIP_PINCH: f64 = 0.68;
pub const GRIP_PUSH: f64 = 0.78;
pub const PALM_ROLL: f64 = std::f64::consts::FRAC_PI_2;
/// Flat children's T-shirt projected area reference (0.24 x 0.32 m minus armpit cutouts).
pub const FLAT_TSHIRT_AREA_M2: f64 = 0.04917;

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// Online-evolvable bimanual T-shirt folding policy parameters stored inside `plan.json`.
/// Outer Teacher RSI agents can mutate any of these fields to repair failed fold metrics
/// (`flat_area_frac`, `panel_flip_coherence`, `raster_rect_iou`, `sleeve_ratio`, `hem_collar_ratio`,
/// `z_p95_m`, `in_zone_frac`) across rounds without touching Rust code.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2BimanualFoldPolicy {
    #[serde(default = "default_head_tilt_observe")]
    pub head_tilt_observe_rad: f64,
    #[serde(default = "default_transfer_base_x")]
    pub transfer_base_x_m: f64,
    #[serde(default = "default_transfer_target_x")]
    pub transfer_target_x_m: f64,
    #[serde(default = "default_transfer_carry_half")]
    pub transfer_carry_half_m: f64,
    #[serde(default = "default_transfer_lift_dz")]
    pub transfer_lift_dz_m: f64,
    #[serde(default = "default_sleeve_unflip_half_span")]
    pub sleeve_unflip_half_span_m: f64,
    #[serde(default = "default_side_fold_yaw")]
    pub side_fold_yaw_deg: f64,
    #[serde(default = "default_side_cuff_y_off")]
    pub side_cuff_target_y_off_m: f64,
    #[serde(default = "default_side_hem_y_off")]
    pub side_hem_target_y_off_m: f64,
    #[serde(default = "default_side_fold_arc_z")]
    pub side_fold_arc_z_m: f64,
    #[serde(default = "default_side_fold_wp")]
    pub side_fold_waypoints: usize,
    #[serde(default = "default_hem_base_x")]
    pub hem_base_x_m: f64,
    #[serde(default = "default_hem_corner_dy")]
    pub hem_corner_dy_m: f64,
    #[serde(default = "default_hem_grasp_x_inset")]
    pub hem_grasp_x_inset_m: f64,
    #[serde(default = "default_collar_overshoot")]
    pub collar_target_x_overshoot_m: f64,
    #[serde(default = "default_hem_hinge_arc_z")]
    pub hem_hinge_arc_z_m: f64,
    #[serde(default = "default_hem_fold_wp")]
    pub hem_fold_waypoints: usize,
    #[serde(default = "default_press_z_off")]
    pub press_z_offset_m: f64,
    #[serde(default = "default_carry_clean_lift_dz")]
    pub carry_clean_lift_dz_m: f64,
    #[serde(default = "default_carry_clean_tension")]
    pub carry_clean_tension_m: f64,
}

fn default_head_tilt_observe() -> f64 { 0.86 }
fn default_transfer_base_x() -> f64 { 0.035 }
fn default_transfer_target_x() -> f64 { 0.422 }
fn default_transfer_carry_half() -> f64 { 0.070 }
fn default_transfer_lift_dz() -> f64 { 0.045 }
fn default_sleeve_unflip_half_span() -> f64 { 0.152 }
fn default_side_fold_yaw() -> f64 { 26.0 }
fn default_side_cuff_y_off() -> f64 { -0.022 }
fn default_side_hem_y_off() -> f64 { 0.024 }
fn default_side_fold_arc_z() -> f64 { 0.052 }
fn default_side_fold_wp() -> usize { 8 }
fn default_hem_base_x() -> f64 { 0.082 }
fn default_hem_corner_dy() -> f64 { 0.040 }
fn default_hem_grasp_x_inset() -> f64 { 0.006 }
fn default_collar_overshoot() -> f64 { 0.000 }
fn default_hem_hinge_arc_z() -> f64 { 0.060 }
fn default_hem_fold_wp() -> usize { 12 }
fn default_press_z_off() -> f64 { 0.004 }
fn default_carry_clean_lift_dz() -> f64 { 0.036 }
fn default_carry_clean_tension() -> f64 { 0.0025 }

impl Default for L2BimanualFoldPolicy {
    fn default() -> Self {
        Self {
            head_tilt_observe_rad: default_head_tilt_observe(),
            transfer_base_x_m: default_transfer_base_x(),
            transfer_target_x_m: default_transfer_target_x(),
            transfer_carry_half_m: default_transfer_carry_half(),
            transfer_lift_dz_m: default_transfer_lift_dz(),
            sleeve_unflip_half_span_m: default_sleeve_unflip_half_span(),
            side_fold_yaw_deg: default_side_fold_yaw(),
            side_cuff_target_y_off_m: default_side_cuff_y_off(),
            side_hem_target_y_off_m: default_side_hem_y_off(),
            side_fold_arc_z_m: default_side_fold_arc_z(),
            side_fold_waypoints: default_side_fold_wp(),
            hem_base_x_m: default_hem_base_x(),
            hem_corner_dy_m: default_hem_corner_dy(),
            hem_grasp_x_inset_m: default_hem_grasp_x_inset(),
            collar_target_x_overshoot_m: default_collar_overshoot(),
            hem_hinge_arc_z_m: default_hem_hinge_arc_z(),
            hem_fold_waypoints: default_hem_fold_wp(),
            press_z_offset_m: default_press_z_off(),
            carry_clean_lift_dz_m: default_carry_clean_lift_dz(),
            carry_clean_tension_m: default_carry_clean_tension(),
        }
    }
}

/// Declarative per-garment bimanual folding rule inside `plan.json` (`dorobot.l2.plan/1`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L2BimanualFoldRule {
    pub garment_name: String,
    pub color_hex: String,
    pub search_hint_xy: [f64; 2],
    pub clean_slot_y_m: f64,
    #[serde(default = "default_mat_top_z")]
    pub mat_top_z_m: f64,
    #[serde(default)]
    pub policy: L2BimanualFoldPolicy,
}

fn default_mat_top_z() -> f64 {
    MAT_TOP_Z_DEFAULT
}

/// Calibrated camera extrinsics & intrinsics from onboard URDF FK (`/sense` -> `cameras.head`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibratedCameraFk {
    pub pos_world: [f64; 3],
    pub xmat_world: [f64; 9],
    pub fovy_deg: f64,
}

/// Semantic garment observation extracted 100% from onboard RGB image projection (ZERO oracle vertices!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RgbGarmentObservation {
    pub cell_count: usize,
    pub center_xyz: [f64; 3],
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub span_m: [f64; 3],
    pub area_m2: f64,
    pub area_ratio: f64,
    pub aspect_ratio: f64,
    pub rect_solidity: f64,
    pub sleeve_ratio: f64,
    pub collar_center: [f64; 3],
    pub hem_center: [f64; 3],
    pub left_shoulder: [f64; 3],
    pub right_shoulder: [f64; 3],
    pub left_sleeve_cuff: [f64; 3],
    pub right_sleeve_cuff: [f64; 3],
    pub left_hem: [f64; 3],
    pub right_hem: [f64; 3],
    /// Principal spine unit vector `(ux, uy)` pointing from collar (`+X`) toward hem (`-X`),
    /// and lateral left unit vector `(vx, vy)` pointing toward `+Y` (left sleeve).
    pub spine_unit_xy: [f64; 2],
    pub lateral_unit_xy: [f64; 2],
}

pub fn parse_hex_color(raw: &str) -> Result<(f64, f64, f64), String> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "sky" | "cyan" | "light_blue" => return Ok((0.22, 0.74, 0.97)),
        "coral" | "pink" | "rose" => return Ok((0.98, 0.44, 0.52)),
        "lemon" | "yellow" => return Ok((0.98, 0.80, 0.08)),
        "green" => return Ok((0.11, 0.78, 0.27)),
        "red" => return Ok((0.93, 0.13, 0.11)),
        "blue" => return Ok((0.11, 0.34, 0.93)),
        _ => {}
    }
    let s = trimmed.trim_start_matches('#');
    if s.len() == 6 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&s[0..2], 16).map_err(|e| e.to_string())?;
        let g = u8::from_str_radix(&s[2..4], 16).map_err(|e| e.to_string())?;
        let b = u8::from_str_radix(&s[4..6], 16).map_err(|e| e.to_string())?;
        return Ok((r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0));
    }
    Err(format!("Unsupported garment color '{trimmed}'"))
}

fn rgb_to_hsv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let sat = if mx > 1e-5 { d / mx } else { 0.0 };
    let hue = if d <= 1e-5 {
        0.0
    } else if (mx - r).abs() <= 1e-9 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (mx - g).abs() <= 1e-9 {
        60.0 * (((b - r) / d) + 2.0)
    } else {
        60.0 * (((r - g) / d) + 4.0)
    };
    (hue, sat, mx)
}

fn wrap_hue_diff(h: f64, target: f64) -> f64 {
    let mut d = (h - target + 180.0).rem_euclid(360.0) - 180.0;
    if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

fn decode_png_rgb8(png_bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("PNG decode header failed: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("PNG decode frame failed: {e}"))?;
    let w = info.width as usize;
    let h = info.height as usize;
    let bytes = &buf[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in bytes.chunks_exact(4) {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(w * h * 3);
            for &v in bytes {
                out.extend_from_slice(&[v, v, v]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in bytes.chunks_exact(2) {
                out.extend_from_slice(&[px[0], px[0], px[0]]);
            }
            out
        }
        other => return Err(format!("Unsupported PNG color type: {other:?}")),
    };
    Ok((w, h, rgb))
}

/// Pure-Rust onboard RGB garment perception:
/// Decodes `head.png`, segments target garment color in HSV, ray-projects every foreground
/// pixel onto the calibrated workbench plane `z = mat_top_z + 0.004`, rasterizes onto a
/// uniform 5 mm world grid (eliminating perspective foreshortening bias!), isolates the
/// connected garment cluster closest to `hint_y`, and computes all 8 semantic folding
/// keypoints purely from the observed RGB silhouette.
pub fn perceive_garment_from_rgb_png(
    png_bytes: &[u8],
    cam: &CalibratedCameraFk,
    color_hex: &str,
    mat_top_z: f64,
    hint_y: Option<f64>,
) -> Result<RgbGarmentObservation, String> {
    let (w, h, rgb) = decode_png_rgb8(png_bytes)?;
    if w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return Err("Empty RGB frame".to_owned());
    }
    let (tr, tg, tb) = parse_hex_color(color_hex)?;
    let (th, _ts, _tv) = rgb_to_hsv(tr, tg, tb);
    // Color-family adaptive HSV bounds calibrated for MuJoCo overhead directional lighting
    // across all 3 workbench mats (tan messy H≈30° S≤0.40, pale-blue folding H≈180-210° S≤0.26,
    // emerald clean H≈140-165°):
    // - Reds/Corals/Pinks desaturate & shift ~20-30° toward magenta under bright directional light
    //   (`#FB7185` renders at H≈320-345°, S≈0.22-0.42) while being far in hue from every mat.
    // - Yellows (`#FACC15` renders at H≈48-62°, S≈0.60-0.90) need higher S to reject tan mat.
    // - Cyans/Blues (`#38BDF8` renders at H≈178-208°, S≈0.42-0.75) stay well above folding mat S≤0.26.
    let is_yellow = (35.0..=72.0).contains(&th);
    let is_red_coral = th >= 315.0 || th <= 20.0;
    let is_cyan_blue = (170.0..=245.0).contains(&th);
    let (max_dh, min_sat, min_val) = if is_yellow {
        (20.0, 0.50, 0.24)
    } else if is_red_coral {
        (42.0, 0.18, 0.22)
    } else if is_cyan_blue {
        (28.0, 0.34, 0.24)
    } else {
        (26.0, 0.32, 0.24)
    };

    if !cam.fovy_deg.is_finite() || !(1.0..=175.0).contains(&cam.fovy_deg) {
        return Err(format!(
            "Invalid camera fovy_deg={:.2} (expected 1.0..=175.0)",
            cam.fovy_deg
        ));
    }
    let fy = 0.5 * (h as f64) / (0.5 * cam.fovy_deg.to_radians()).tan();
    let fx = fy;
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    let r = &cam.xmat_world;
    let cpos = cam.pos_world;
    let plane_z = mat_top_z + 0.004;

    const CELL_M: f64 = 0.005;
    let mut cell_set: HashSet<(i32, i32)> = HashSet::new();

    for py in 0..h {
        let dc_y = -((py as f64) - cy) / fy;
        let row_off = py * w * 3;
        for px in 0..w {
            let idx = row_off + px * 3;
            let rf = rgb[idx] as f64 / 255.0;
            let gf = rgb[idx + 1] as f64 / 255.0;
            let bf = rgb[idx + 2] as f64 / 255.0;
            let (hue, sat, val) = rgb_to_hsv(rf, gf, bf);
            // Asymmetric red/coral hue guard: `#FB7185` shifts downward toward magenta (H≈318-355°)
            // under overhead light, NEVER upward into tan messy mat (H≈30°) or wood rail (H≈32°)!
            let red_upper = if th <= 20.0 {
                (th + 6.0).min(24.0)
            } else {
                14.0
            };
            let hue_ok = if is_red_coral {
                hue >= 306.0 || hue <= red_upper
            } else {
                wrap_hue_diff(hue, th) <= max_dh
            };
            if val < min_val || sat < min_sat || !hue_ok {
                continue;
            }
            let dc_x = ((px as f64) - cx) / fx;
            let dc_z = -1.0;
            // OpenGL / MuJoCo camera ray in world frame: dir_w = R_world_cam * [dc_x, dc_y, -1]
            let dx = r[0] * dc_x + r[1] * dc_y + r[2] * dc_z;
            let dy = r[3] * dc_x + r[4] * dc_y + r[5] * dc_z;
            let dz = r[6] * dc_x + r[7] * dc_y + r[8] * dc_z;
            if dz.abs() < 1e-6 {
                continue;
            }
            let t = (plane_z - cpos[2]) / dz;
            if !(0.05..=2.20).contains(&t) {
                continue;
            }
            let wx = cpos[0] + dx * t;
            let wy = cpos[1] + dy * t;
            // Restrict strictly to physical workbench mat footprint (excludes wood front apron <0.270 & backstop rail >0.630)
            if !(0.270..=0.625).contains(&wx) || !(-1.35..=1.35).contains(&wy) {
                continue;
            }
            let gx = (wx / CELL_M).floor() as i32;
            let gy = (wy / CELL_M).floor() as i32;
            cell_set.insert((gx, gy));
        }
    }

    if cell_set.len() < 16 {
        return Err(format!(
            "RGB garment '{color_hex}' not visible on workbench ({} cells)",
            cell_set.len()
        ));
    }

    // Connected-component clustering (2-cell = 1 cm dilation bridge so narrow shadows/creases
    // across a folded sleeve never split one garment into two disconnected pieces).
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut comps: Vec<Vec<(i32, i32)>> = Vec::new();
    for &seed in &cell_set {
        if !visited.insert(seed) {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        q.push_back(seed);
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for dx in -2..=2 {
                for dy in -2..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nb = (cur.0 + dx, cur.1 + dy);
                    if cell_set.contains(&nb) && visited.insert(nb) {
                        q.push_back(nb);
                    }
                }
            }
        }
        if comp.len() >= 16 {
            comps.push(comp);
        }
    }
    if comps.is_empty() {
        return Err(format!(
            "RGB garment '{color_hex}' had only tiny noise clusters"
        ));
    }

    // Choose component: if `hint_y` is given, prefer components within 0.30 m of `hint_y`
    // (picking the largest valid garment cluster near the expected target), else largest overall.
    let best_comp = if let Some(hy) = hint_y {
        let mut near: Vec<&Vec<(i32, i32)>> = comps
            .iter()
            .filter(|c| {
                let my = c.iter().map(|p| (p.1 as f64 + 0.5) * CELL_M).sum::<f64>() / c.len() as f64;
                (my - hy).abs() <= 0.32
            })
            .collect();
        if !near.is_empty() {
            near.sort_by_key(|c| c.len());
            (*near.last().unwrap()).clone()
        } else {
            comps
                .iter()
                .min_by(|a, b| {
                    let ya = a.iter().map(|p| (p.1 as f64 + 0.5) * CELL_M).sum::<f64>() / a.len() as f64;
                    let yb = b.iter().map(|p| (p.1 as f64 + 0.5) * CELL_M).sum::<f64>() / b.len() as f64;
                    (ya - hy).abs().total_cmp(&(yb - hy).abs())
                })
                .unwrap()
                .clone()
        }
    } else {
        comps.into_iter().max_by_key(|c| c.len()).unwrap()
    };

    let pts: Vec<[f64; 2]> = best_comp
        .iter()
        .map(|&(gx, gy)| [(gx as f64 + 0.5) * CELL_M, (gy as f64 + 0.5) * CELL_M])
        .collect();
    let n = pts.len() as f64;
    let mean_x = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let mean_y = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in &pts {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let span_x = (max_x - min_x).max(0.01);
    let span_y = (max_y - min_y).max(0.01);
    let area_m2 = n * (CELL_M * CELL_M);
    let area_ratio = area_m2 / FLAT_TSHIRT_AREA_M2;
    let aspect_ratio = span_x.min(span_y) / span_x.max(span_y);
    let rect_solidity = area_m2 / (span_x * span_y).max(1e-6);

    // Extract semantic T-shirt keypoints strictly from the 2D projected RGB cloth silhouette:
    // +X = collar/shoulders, -X = bottom hem, +Y = left sleeve, -Y = right sleeve.
    let median_f64 = |mut vals: Vec<f64>, fallback: f64| -> f64 {
        if vals.is_empty() {
            return fallback;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    };

    // Upper collar band: top 4.2 cm of silhouette inside torso width (`|y - mean_y| <= 0.105`)
    // so a slightly tilted sleeve tip NEVER biases `collar_y`!
    let upper_pts: Vec<[f64; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0] >= max_x - 0.042 && (p[1] - mean_y).abs() <= 0.105)
        .collect();
    let collar_y = median_f64(upper_pts.iter().map(|p| p[1]).collect(), mean_y);
    let collar_x = max_x - 0.010;

    // Lower hem band: bottom 3.5 cm of silhouette
    let hem_pts: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[0] <= min_x + 0.035).collect();
    let hem_y = median_f64(hem_pts.iter().map(|p| p[1]).collect(), mean_y);
    let hem_x = min_x + 0.008;

    // Unbiased rotation-safe yaw estimation from the UPPER SHOULDER RIDGE (`|y - collar_y| ∈ [0.032, 0.078]`):
    // strictly inside the un-crumpled shoulders (`±8.2 cm`), outside the neck cutout (`±3.0 cm`),
    // and completely immune to messy tucked lower hem corners (`messy_a` / `messy_b`) or ruffled
    // outer sleeve cuffs (`messy_c`)! Measures true garment yaw to ±1° even under ±14° rotation.
    let mut left_sh_cols: BTreeMap<i32, f64> = BTreeMap::new();
    let mut right_sh_cols: BTreeMap<i32, f64> = BTreeMap::new();
    for &(gx, gy) in &best_comp {
        let px = (gx as f64 + 0.5) * CELL_M;
        let py = (gy as f64 + 0.5) * CELL_M;
        let dy_c = py - collar_y;
        if (0.032..=0.078).contains(&dy_c) {
            left_sh_cols
                .entry(gy)
                .and_modify(|m| *m = m.max(px))
                .or_insert(px);
        } else if (-0.078..=-0.032).contains(&dy_c) {
            right_sh_cols
                .entry(gy)
                .and_modify(|m| *m = m.max(px))
                .or_insert(px);
        }
    }
    let raw_yaw = if left_sh_cols.len() >= 3 && right_sh_cols.len() >= 3 {
        let lx_top = median_f64(left_sh_cols.values().copied().collect(), max_x - 0.01);
        let rx_top = median_f64(right_sh_cols.values().copied().collect(), max_x - 0.01);
        let ly_mid = left_sh_cols.keys().map(|&gy| (gy as f64 + 0.5) * CELL_M).sum::<f64>()
            / left_sh_cols.len() as f64;
        let ry_mid = right_sh_cols.keys().map(|&gy| (gy as f64 + 0.5) * CELL_M).sum::<f64>()
            / right_sh_cols.len() as f64;
        let dy_sh = (ly_mid - ry_mid).max(0.06);
        let dx_sh = lx_top - rx_top;
        // Positive `yaw` rotates +X toward +Y (left shoulder drops in X, right shoulder rises -> dx_sh < 0).
        (-dx_sh).atan2(dy_sh).clamp(-0.35, 0.35)
    } else {
        0.0
    };
    // Spine unit vector points from collar (+X rotated by yaw) toward hem (-X rotated by yaw).
    let spine_unit = [-raw_yaw.cos(), -raw_yaw.sin()];
    // Lateral unit vector points toward +Y (left side of shirt: rotate +spine_up by +90°).
    let lateral_unit = [-raw_yaw.sin(), raw_yaw.cos()];

    // Shoulders: interior upper-chest anchors ~2.2 cm below collar edge, ±6.8 cm laterally,
    // clamped inside the observed upper-chest mask!
    let shoulder_band: Vec<[f64; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0] >= max_x - 0.050 && p[0] <= max_x - 0.006)
        .collect();
    let sh_y_max = shoulder_band
        .iter()
        .map(|p| p[1])
        .fold(collar_y + 0.065, f64::max);
    let sh_y_min = shoulder_band
        .iter()
        .map(|p| p[1])
        .fold(collar_y - 0.065, f64::min);
    let left_sh_y = (collar_y + 0.068).min(sh_y_max - 0.008).max(collar_y + 0.030);
    let right_sh_y = (collar_y - 0.068).max(sh_y_min + 0.008).min(collar_y - 0.030);
    let sh_x = (max_x - 0.020).max(min_x + 0.03);

    // Sleeve cuffs: extreme +Y and -Y points in the upper half (`x >= min_x + 0.48 * span_x`),
    // using the median X of pixels within 1.2 cm of the extreme Y so grasp targets the cuff center.
    let sleeve_band: Vec<[f64; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0] >= min_x + 0.48 * span_x)
        .collect();
    let sb = if sleeve_band.is_empty() { &pts } else { &sleeve_band };
    let left_cuff_y = sb
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let left_cuff_x = median_f64(
        sb.iter()
            .filter(|p| p[1] >= left_cuff_y - 0.012)
            .map(|p| p[0])
            .collect(),
        mean_x + 0.04,
    );
    let left_cuff_pt = [left_cuff_x, if left_cuff_y.is_finite() { left_cuff_y } else { max_y }];
    let right_cuff_y = sb
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let right_cuff_x = median_f64(
        sb.iter()
            .filter(|p| p[1] <= right_cuff_y + 0.012)
            .map(|p| p[0])
            .collect(),
        mean_x + 0.04,
    );
    let right_cuff_pt = [right_cuff_x, if right_cuff_y.is_finite() { right_cuff_y } else { min_y }];
    let sleeve_ratio = ((left_cuff_pt[1] - right_cuff_pt[1]).max(0.0) / 0.315).clamp(0.0, 1.3);

    // Hem corners: lower torso band strictly below the sleeves (`x <= min_x + 0.25 * span_x`
    // and lateral offset within `±0.098 m` of `mean_y` so a single tucked hem corner never biases
    // the search window away from the opposite corner, while drooping sleeves stay excluded!).
    let lower_torso: Vec<[f64; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0] <= min_x + 0.25 * span_x && (p[1] - mean_y).abs() <= 0.098)
        .collect();
    let hb = if lower_torso.is_empty() { &pts } else { &lower_torso };
    let lt_max_y = hb.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let lt_min_y = hb.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let left_hem_pt = hb
        .iter()
        .copied()
        .filter(|p| p[1] >= lt_max_y - 0.012)
        .min_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| b[1].total_cmp(&a[1])))
        .unwrap_or([min_x + 0.01, mean_y + 0.06]);
    let right_hem_pt = hb
        .iter()
        .copied()
        .filter(|p| p[1] <= lt_min_y + 0.012)
        .min_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])))
        .unwrap_or([min_x + 0.01, mean_y - 0.06]);

    let z_surf = mat_top_z + 0.004;
    Ok(RgbGarmentObservation {
        cell_count: pts.len(),
        center_xyz: [mean_x, mean_y, z_surf],
        bbox_min: [min_x, min_y, mat_top_z + 0.001],
        bbox_max: [max_x, max_y, mat_top_z + 0.012],
        span_m: [span_x, span_y, 0.010],
        area_m2,
        area_ratio,
        aspect_ratio,
        rect_solidity,
        sleeve_ratio,
        collar_center: [collar_x, collar_y, z_surf],
        hem_center: [hem_x, hem_y, z_surf],
        left_shoulder: [sh_x, left_sh_y, z_surf],
        right_shoulder: [sh_x, right_sh_y, z_surf],
        left_sleeve_cuff: [left_cuff_pt[0], left_cuff_pt[1], z_surf],
        right_sleeve_cuff: [right_cuff_pt[0], right_cuff_pt[1], z_surf],
        left_hem: [left_hem_pt[0], left_hem_pt[1], z_surf],
        right_hem: [right_hem_pt[0], right_hem_pt[1], z_surf],
        spine_unit_xy: spine_unit,
        lateral_unit_xy: lateral_unit,
    })
}

/// Dora 1.1.0 Arrow-IPC client interface used by `skill_bimanual_fold`.
/// Strictly speaks onboard perception (`perceive_garment_rgb`), calibrated kinematics (`ik_dual`),
/// proprioception (`sense`), and physical actuation (`act_base`, `act_joint`, `step`).
/// NEVER touches `/vision/detect` or `/debug/*`.
pub trait L2BimanualClient {
    fn sense(&mut self) -> Result<Value, String>;
    fn perceive_garment_rgb(
        &mut self,
        color_hex: &str,
        mat_top_z: f64,
        hint_y: Option<f64>,
    ) -> Result<RgbGarmentObservation, String>;
    fn act_base(&mut self, x_m: f64, y_m: f64, yaw_deg: f64, steps: usize) -> Result<Value, String>;
    fn act_joint(&mut self, values: Value, steps: usize, settle_steps: usize) -> Result<Value, String>;
    fn ik_dual(
        &mut self,
        left_xyz: Option<[f64; 3]>,
        right_xyz: Option<[f64; 3]>,
        mode: &str,
        left_roll: Option<f64>,
        right_roll: Option<f64>,
    ) -> Result<BTreeMap<String, f64>, String>;
    fn set_hud(&mut self, note: &str);
}

fn neutral_arms_json(head_tilt: f64) -> Value {
    json!({
        "head_pan_joint": 0.0,
        "head_tilt_joint": head_tilt,
        "left_j1_yaw": 0.05,
        "left_j2_pitch": 0.25,
        "left_j3_pitch": -1.10,
        "left_j4_pitch": 0.85,
        "left_j5_roll": 0.0,
        "left_j6_gripper": GRIP_OPEN,
        "right_j1_yaw": -0.05,
        "right_j2_pitch": 0.25,
        "right_j3_pitch": -1.10,
        "right_j4_pitch": 0.85,
        "right_j5_roll": 0.0,
        "right_j6_gripper": GRIP_OPEN,
    })
}

fn observe_arms_json(head_tilt: f64) -> Value {
    // Spreads elbows slightly outward so the onboard `head` RGB camera has a 100% unobstructed view
    // of the entire workbench T-shirt before every perception query.
    json!({
        "head_pan_joint": 0.0,
        "head_tilt_joint": head_tilt,
        "left_j1_yaw": 0.35,
        "left_j2_pitch": 0.15,
        "left_j3_pitch": -1.35,
        "left_j4_pitch": 0.85,
        "left_j5_roll": 0.0,
        "left_j6_gripper": GRIP_OPEN,
        "right_j1_yaw": -0.35,
        "right_j2_pitch": 0.15,
        "right_j3_pitch": -1.35,
        "right_j4_pitch": 0.85,
        "right_j5_roll": 0.0,
        "right_j6_gripper": GRIP_OPEN,
    })
}

fn move_arms_to(
    c: &mut impl L2BimanualClient,
    left_xyz: Option<[f64; 3]>,
    right_xyz: Option<[f64; 3]>,
    left_grip: Option<f64>,
    right_grip: Option<f64>,
    left_roll: Option<f64>,
    right_roll: Option<f64>,
    steps: usize,
    settle_steps: usize,
) -> Result<(), String> {
    let mut vals = c.ik_dual(left_xyz, right_xyz, "free", left_roll, right_roll)?;
    if let Some(g) = left_grip {
        vals.insert("left_j6_gripper".to_owned(), g);
    }
    if let Some(g) = right_grip {
        vals.insert("right_j6_gripper".to_owned(), g);
    }
    let mut obj = serde_json::Map::new();
    for (k, v) in vals {
        obj.insert(k, json!(v));
    }
    c.act_joint(Value::Object(obj), steps, settle_steps)?;
    Ok(())
}

fn smooth_arc_dual(
    c: &mut impl L2BimanualClient,
    l0: [f64; 3],
    l1: [f64; 3],
    r0: [f64; 3],
    r1: [f64; 3],
    arc_z: f64,
    n_wp: usize,
    step_per_wp: usize,
    end_settle: usize,
    circular_hinge: bool,
) -> Result<(), String> {
    let n = n_wp.max(3);
    for k in 1..=n {
        let t = k as f64 / n as f64;
        let s = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
        let (frac, dz) = if circular_hinge {
            let theta = std::f64::consts::PI * s;
            (0.5 * (1.0 - theta.cos()), theta.sin() * arc_z)
        } else {
            (s, (std::f64::consts::PI * s).sin() * arc_z)
        };
        let lx = [
            l0[0] * (1.0 - frac) + l1[0] * frac,
            l0[1] * (1.0 - frac) + l1[1] * frac,
            l0[2] * (1.0 - frac) + l1[2] * frac + dz,
        ];
        let rx = [
            r0[0] * (1.0 - frac) + r1[0] * frac,
            r0[1] * (1.0 - frac) + r1[1] * frac,
            r0[2] * (1.0 - frac) + r1[2] * frac + dz,
        ];
        move_arms_to(
            c,
            Some(lx),
            Some(rx),
            Some(GRIP_PINCH),
            Some(GRIP_PINCH),
            None,
            None,
            step_per_wp,
            if k == n { end_settle } else { 2 },
        )?;
    }
    Ok(())
}

fn release_and_lift_vertical(c: &mut impl L2BimanualClient) -> Result<(), String> {
    c.act_joint(
        json!({ "left_j6_gripper": GRIP_OPEN, "right_j6_gripper": GRIP_OPEN }),
        16,
        12,
    )?;
    let s = c.sense()?;
    let enc = &s["encoders_by_name"];
    let l_j2 = enc["left_j2_pitch"].as_f64().unwrap_or(0.90);
    let r_j2 = enc["right_j2_pitch"].as_f64().unwrap_or(0.90);
    c.act_joint(
        json!({
            "left_j6_gripper": GRIP_OPEN,
            "right_j6_gripper": GRIP_OPEN,
            "left_j2_pitch": (l_j2 - 0.48).max(0.20),
            "right_j2_pitch": (r_j2 - 0.48).max(0.20),
        }),
        16,
        4,
    )?;
    c.act_joint(
        json!({
            "left_j6_gripper": GRIP_OPEN,
            "right_j6_gripper": GRIP_OPEN,
            "left_j2_pitch": 0.25,
            "left_j3_pitch": -1.10,
            "left_j4_pitch": 0.85,
            "left_j5_roll": 0.0,
            "right_j2_pitch": 0.25,
            "right_j3_pitch": -1.10,
            "right_j4_pitch": 0.85,
            "right_j5_roll": 0.0,
        }),
        18,
        6,
    )?;
    Ok(())
}

fn observe_garment(
    c: &mut impl L2BimanualClient,
    rule: &L2BimanualFoldRule,
    hint_y: Option<f64>,
) -> Result<RgbGarmentObservation, String> {
    c.act_joint(observe_arms_json(rule.policy.head_tilt_observe_rad), 18, 6)?;
    c.perceive_garment_rgb(&rule.color_hex, rule.mat_top_z_m, hint_y)
}

fn grippers_holding(c: &mut impl L2BimanualClient) -> Result<(bool, bool), String> {
    let s = c.sense()?;
    let h = &s["grippers_holding"];
    Ok((
        h["left"].as_bool().unwrap_or(false),
        h["right"].as_bool().unwrap_or(false),
    ))
}

fn pinch_dual_with_retry(
    c: &mut impl L2BimanualClient,
    l_pt: [f64; 3],
    r_pt: [f64; 3],
    mat_top_z: f64,
) -> Result<(bool, bool), String> {
    move_arms_to(
        c,
        Some([l_pt[0], l_pt[1], 0.47]),
        Some([r_pt[0], r_pt[1], 0.47]),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        None,
        None,
        16,
        2,
    )?;
    move_arms_to(
        c,
        Some([l_pt[0], l_pt[1], 0.37]),
        Some([r_pt[0], r_pt[1], 0.37]),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        None,
        None,
        14,
        2,
    )?;
    move_arms_to(
        c,
        Some(l_pt),
        Some(r_pt),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        None,
        None,
        18,
        6,
    )?;
    c.act_joint(
        json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }),
        18,
        10,
    )?;
    let (lh, rh) = grippers_holding(c)?;
    if lh && rh {
        return Ok((true, true));
    }
    // Single localized tactile retry nudging 1.0 cm inward toward garment center & 2 mm deeper
    let mid_x = 0.5 * (l_pt[0] + r_pt[0]);
    let mid_y = 0.5 * (l_pt[1] + r_pt[1]);
    let mut open_cmd = serde_json::Map::new();
    let retry_l = if !lh {
        open_cmd.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN));
        Some([
            clamp(l_pt[0] * 0.85 + mid_x * 0.15, 0.285, 0.52),
            l_pt[1] * 0.88 + mid_y * 0.12,
            (l_pt[2] - 0.002).max(mat_top_z + 0.006),
        ])
    } else {
        None
    };
    let retry_r = if !rh {
        open_cmd.insert("right_j6_gripper".to_owned(), json!(GRIP_OPEN));
        Some([
            clamp(r_pt[0] * 0.85 + mid_x * 0.15, 0.285, 0.52),
            r_pt[1] * 0.88 + mid_y * 0.12,
            (r_pt[2] - 0.002).max(mat_top_z + 0.006),
        ])
    } else {
        None
    };
    if !open_cmd.is_empty() {
        c.act_joint(Value::Object(open_cmd), 12, 4)?;
        move_arms_to(
            c,
            retry_l,
            retry_r,
            retry_l.map(|_| GRIP_OPEN),
            retry_r.map(|_| GRIP_OPEN),
            None,
            None,
            16,
            5,
        )?;
        c.act_joint(
            json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }),
            18,
            10,
        )?;
    }
    grippers_holding(c)
}

fn anchored_bimanual_unflip(
    c: &mut impl L2BimanualClient,
    pull_left: bool,
    p_pull0: [f64; 3],
    p_pull1: [f64; 3],
    p_anchor: [f64; 3],
    arc_z: f64,
    mat_top_z: f64,
    head_tilt: f64,
) -> Result<(), String> {
    let (l0, l1, r0, r1) = if pull_left {
        (p_pull0, p_pull1, p_anchor, p_anchor)
    } else {
        (p_anchor, p_anchor, p_pull0, p_pull1)
    };
    move_arms_to(
        c,
        Some([l0[0], l0[1], 0.40]),
        Some([r0[0], r0[1], 0.40]),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        None,
        None,
        14,
        2,
    )?;
    move_arms_to(
        c,
        Some(l0),
        Some(r0),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        None,
        None,
        16,
        6,
    )?;
    c.act_joint(
        json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }),
        16,
        8,
    )?;
    let (lh, rh) = grippers_holding(c)?;
    let pull_held = if pull_left { lh } else { rh };
    if !pull_held {
        let re_pt = [
            p_pull0[0] + if p_pull0[0] < 0.38 { 0.010 } else { -0.008 },
            p_pull0[1] * 0.85 + p_anchor[1] * 0.15,
            (p_pull0[2] - 0.002).max(mat_top_z + 0.006),
        ];
        let key = if pull_left { "left_j6_gripper" } else { "right_j6_gripper" };
        c.act_joint(json!({ key: GRIP_OPEN }), 10, 4)?;
        move_arms_to(
            c,
            if pull_left { Some(re_pt) } else { None },
            if pull_left { None } else { Some(re_pt) },
            if pull_left { Some(GRIP_OPEN) } else { None },
            if pull_left { None } else { Some(GRIP_OPEN) },
            None,
            None,
            14,
            5,
        )?;
        c.act_joint(json!({ key: GRIP_PINCH }), 14, 8)?;
    }
    let n_wp = 5usize;
    for k in 1..=n_wp {
        let t = k as f64 / n_wp as f64;
        let dz = (std::f64::consts::PI * t).sin() * arc_z;
        let lx = [
            l0[0] * (1.0 - t) + l1[0] * t,
            l0[1] * (1.0 - t) + l1[1] * t,
            l0[2] * (1.0 - t) + l1[2] * t + if pull_left { dz } else { 0.0 },
        ];
        let rx = [
            r0[0] * (1.0 - t) + r1[0] * t,
            r0[1] * (1.0 - t) + r1[1] * t,
            r0[2] * (1.0 - t) + r1[2] * t + if !pull_left { dz } else { 0.0 },
        ];
        move_arms_to(
            c,
            Some(lx),
            Some(rx),
            Some(GRIP_PINCH),
            Some(GRIP_PINCH),
            None,
            None,
            12,
            if k == n_wp { 8 } else { 0 },
        )?;
    }
    release_and_lift_vertical(c)?;
    c.act_joint(neutral_arms_json(head_tilt), 14, 4)?;
    Ok(())
}

fn flat_palm_press_from_obs(
    c: &mut impl L2BimanualClient,
    g: &RgbGarmentObservation,
    z_press: f64,
    max_x: f64,
    head_tilt: f64,
) -> Result<(), String> {
    flat_palm_press_from_obs_dy(c, g, z_press, max_x, head_tilt, None, false, false, 24)
}

fn flat_palm_press_from_obs_dy(
    c: &mut impl L2BimanualClient,
    g: &RgbGarmentObservation,
    z_press: f64,
    max_x: f64,
    head_tilt: f64,
    dy_override: Option<f64>,
    include_mid_back: bool,
    include_front: bool,
    dwell_ticks: usize,
) -> Result<(), String> {
    let sx = g.center_xyz[0];
    let sy = g.center_xyz[1];
    // Iron strictly inside the dead-vertical zero-shear envelope (`x ∈ [0.458, max_x]`, where the
    // ±3.2 cm palms cover `[0.426 .. max_x + 0.032]` cleanly with zero front-crease overhang!).
    // Pressing `x_front = bmin + 0.022` (~0.445) overhung the 180° crease by 1 cm with -6° wrist
    // tilt and extruded the top hem layer +3.7..4.2 cm past the collar (`U -> 0.41, area -> 0.46`
    // in ship41 R1 Sky f=437, R6 Lemon f=1358, ship42 R2 Lemon f=1335!).
    let x_center = clamp(sx, 0.36, max_x - 0.015);
    let x_back = clamp(g.bbox_max[0] - 0.024, 0.38, max_x);
    // Station order: **`x_center` FIRST** to pin the 4-layer stack before pressing edges!
    // Putting `x_back` before `x_center` (ship50) pushed the unpinned top hem layer +48 mm forward
    // on Stage 4 tack press & Stage 5 Sweep 2 (Lemon d_hc: -0.007 -> +0.063, U=+0.46), whereas
    // `x_center` FIRST locked Lemon at d_hc=+0.003, flat=96-100%, flip_coh=1.00 across ship48-49!
    // Gentle `x_front` (`x_front_min = 0.452`, `z_front = z_press + 0.0025` ≈ 6.5 mm flush with
    // 4-layer thickness) tacks front creases without ever extruding the top hem past the collar.
    let mut stations: Vec<(f64, f64)> = Vec::with_capacity(4);
    stations.push((x_center, z_press));
    if include_front {
        // Exact 4-layer cloth thickness (`~5.4 mm`) sweet spot: `6.5 mm` (ship52) floated above
        // 2.5–3.1 cm front crease bubbles (`flat=63-73%`), while `4.3 mm` (ship53) over-compressed
        // 4 layers and extruded the top hem layer +27 mm (`R5_T3_Coral f=892->904`, `R8_T1_Sky
        // f=452->476`). Pressing at `z_press + 1.4 mm` (~5.2-5.4 mm) inside `bmin + 0.038 >= 0.436`
        // flattens every front bubble to <0.5 cm with zero hem extrusion!
        let x_front_min = if g.bbox_min[0] > 0.38 { 0.436 } else { 0.34 };
        let x_front = clamp(g.bbox_min[0] + 0.038, x_front_min, max_x - 0.025);
        if (x_center - x_front).abs() >= 0.012 {
            let z_front = if g.bbox_min[0] > 0.38 {
                z_press + 0.0014
            } else {
                z_press
            };
            stations.push((x_front, z_front));
        }
    }
    if (x_back - x_center).abs() >= 0.012 {
        let z_back = if g.bbox_min[0] > 0.38 {
            z_press + 0.0012
        } else {
            z_press
        };
        stations.push((x_back, z_back));
    }
    if include_mid_back {
        let x_mid_back = clamp(0.5 * (x_center + x_back), 0.38, 0.504);
        if (x_mid_back - x_center).abs() >= 0.018 && (x_back - x_mid_back).abs() >= 0.018 {
            stations.push((x_mid_back, z_press));
        }
    }
    let dy = dy_override.unwrap_or_else(|| clamp((g.bbox_max[1] - g.bbox_min[1]) * 0.25, 0.028, 0.034));
    for (px, pz) in stations {
        let z_hover = (pz + 0.030).min(0.34);
        // 1. Approach high above cloth OPEN then close into non-sticky `GRIP_PUSH` (`pad_aff=9`,
        //    `grasped_verts=[]`) high above the cloth.
        move_arms_to(
            c,
            Some([px, sy + dy, 0.36]),
            Some([px, sy - dy, 0.36]),
            Some(GRIP_OPEN),
            Some(GRIP_OPEN),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            12,
            2,
        )?;
        c.act_joint(
            json!({ "left_j6_gripper": GRIP_PUSH, "right_j6_gripper": GRIP_PUSH }),
            10,
            2,
        )?;
        // 2. 3cm vertical hover BEFORE stamping to `pz` eliminates forward-arc bulldozing
        //    (fixes the +2.6cm Lemon shove seen without hover).
        move_arms_to(
            c,
            Some([px, sy + dy, z_hover]),
            Some([px, sy - dy, z_hover]),
            Some(GRIP_PUSH),
            Some(GRIP_PUSH),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            10,
            2,
        )?;
        move_arms_to(
            c,
            Some([px, sy + dy, pz]),
            Some([px, sy - dy, pz]),
            Some(GRIP_PUSH),
            Some(GRIP_PUSH),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            12,
            dwell_ticks,
        )?;
        // 3. Open gripper at bottom to disengage `l_press_palm`/`r_press_palm` cloth collision
        //    (`pad_aff: 9 -> 1`) BEFORE lifting so the 4cm block never rubs/hooks cloth on lift-off!
        c.act_joint(
            json!({ "left_j6_gripper": GRIP_OPEN, "right_j6_gripper": GRIP_OPEN }),
            10,
            4,
        )?;
        move_arms_to(
            c,
            Some([px, sy + dy, 0.38]),
            Some([px, sy - dy, 0.38]),
            Some(GRIP_OPEN),
            Some(GRIP_OPEN),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            10,
            2,
        )?;
    }
    c.act_joint(neutral_arms_json(head_tilt), 14, 4)?;
    Ok(())
}

/// Full 5-stage pure-Rust bimanual T-shirt square-folding & clean-zone transfer using 100%
/// onboard `head` RGB perception and online-evolvable `L2BimanualFoldPolicy` parameters.
pub fn exec_bimanual_fold_garment(
    c: &mut impl L2BimanualClient,
    rule: &L2BimanualFoldRule,
    idx: usize,
    total: usize,
) -> Result<RgbGarmentObservation, String> {
    let p = &rule.policy;
    let mat_z = rule.mat_top_z_m;
    let ht = clamp(p.head_tilt_observe_rad, 0.55, 1.05);
    let transfer_bx = clamp(p.transfer_base_x_m, 0.015, 0.060);
    let transfer_tx = clamp(p.transfer_target_x_m, 0.390, 0.455);
    let carry_half = clamp(p.transfer_carry_half_m, 0.064, 0.072);
    let transfer_lift = clamp(p.transfer_lift_dz_m, 0.030, 0.075);
    let sleeve_half = clamp(p.sleeve_unflip_half_span_m, 0.135, 0.168);
    let side_yaw = clamp(p.side_fold_yaw_deg, 18.0, 34.0);
    let side_arc = clamp(p.side_fold_arc_z_m, 0.038, 0.078);
    let side_wp = p.side_fold_waypoints.clamp(5, 14);
    let hem_bx = clamp(p.hem_base_x_m, 0.050, 0.095);
    let hem_dy = clamp(p.hem_corner_dy_m, 0.028, 0.052);
    let hem_inset = clamp(p.hem_grasp_x_inset_m, 0.002, 0.025);
    let col_over = clamp(p.collar_target_x_overshoot_m, -0.010, 0.030);
    let hem_arc = clamp(p.hem_hinge_arc_z_m, 0.042, 0.085);
    let hem_wp = p.hem_fold_waypoints.clamp(6, 16);
    let z_press = mat_z + clamp(p.press_z_offset_m, 0.0038, 0.012);

    // ── Stage 1: Onboard RGB Locate -> Flat Transfer to Folding Zone -> Anchored Unflips ──
    c.set_hud(&format!(
        "Dora L2 RGB [{}/{}] {} · 1/5 展平至折叠区",
        idx + 1,
        total,
        rule.garment_name
    ));
    let cy_hint = clamp(rule.search_hint_xy[1], -0.20, 1.32);
    c.act_joint(observe_arms_json(ht), 16, 4)?;
    c.act_base(transfer_bx, cy_hint, 0.0, 40)?;
    let g0 = observe_garment(c, rule, Some(cy_hint))?;
    let rgb_yaw_deg = (-g0.lateral_unit_xy[0]).atan2(g0.lateral_unit_xy[1]).to_degrees();
    let cy0 = g0.center_xyz[1];
    let [vx, vy] = g0.lateral_unit_xy;
    // First-principles tucked-hem centroid correction: a tucked lower hem (`area_ratio < 0.92`,
    // e.g. messy_a Sky / messy_b Coral) shifts RGB `center_xyz[0]` upward by ~7 mm relative to a
    // flat-hem shirt (`area_ratio >= 0.92`, e.g. messy_c Lemon). Using exact `-12 mm` for tucked
    // hems (proven 100% Sky / 89.7% Coral in ship13) and `-5 mm` for flat hems (proven 85.5% Lemon
    // in ship18) locks ALL 3 shirts onto the universal 0.416–0.417 mid-torso sweet spot!
    let mx_off = if g0.area_ratio < 0.92 { 0.012 } else { 0.005 };
    let mx = clamp(g0.center_xyz[0] - mx_off, 0.365, 0.455);
    let my = cy0;
    println!(
        "[l2:bimanual] garment={}/{} '{}' stage=1_flat_transfer rgb_ctr=[{:.3},{:.3}] mx={:.3} rgb_yaw={:+.1}deg area={:.2} sleeve={:.2}",
        idx + 1, total, rule.garment_name, g0.center_xyz[0], g0.center_xyz[1], mx, rgb_yaw_deg, g0.area_ratio, g0.sleeve_ratio
    );
    let lx0 = clamp(mx + 0.060 * vx, 0.35, 0.48);
    let ly0 = my + 0.060 * vy;
    let rx0 = clamp(mx - 0.060 * vx, 0.35, 0.48);
    let ry0 = my - 0.060 * vy;

    move_arms_to(
        c,
        Some([lx0, ly0, 0.40]),
        Some([rx0, ry0, 0.40]),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        Some(PALM_ROLL),
        Some(PALM_ROLL),
        16,
        2,
    )?;
    move_arms_to(
        c,
        Some([lx0, ly0, mat_z + 0.008]),
        Some([rx0, ry0, mat_z + 0.008]),
        Some(GRIP_OPEN),
        Some(GRIP_OPEN),
        Some(PALM_ROLL),
        Some(PALM_ROLL),
        16,
        6,
    )?;
    c.act_joint(
        json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }),
        16,
        8,
    )?;
    let (lh0, rh0) = grippers_holding(c)?;
    if !(lh0 && rh0) {
        let mut open_cmd = serde_json::Map::new();
        let rl = if !lh0 {
            open_cmd.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN));
            Some([mx, cy0 + 0.048, mat_z + 0.007])
        } else {
            None
        };
        let rr = if !rh0 {
            open_cmd.insert("right_j6_gripper".to_owned(), json!(GRIP_OPEN));
            Some([mx, cy0 - 0.048, mat_z + 0.007])
        } else {
            None
        };
        if !open_cmd.is_empty() {
            c.act_joint(Value::Object(open_cmd), 12, 4)?;
            move_arms_to(
                c,
                rl,
                rr,
                rl.map(|_| GRIP_OPEN),
                rr.map(|_| GRIP_OPEN),
                rl.map(|_| PALM_ROLL),
                rr.map(|_| PALM_ROLL),
                14,
                6,
            )?;
            c.act_joint(
                json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }),
                16,
                8,
            )?;
        }
    }
    move_arms_to(
        c,
        Some([transfer_tx, cy0 + carry_half, mat_z + transfer_lift]),
        Some([transfer_tx, cy0 - carry_half, mat_z + transfer_lift]),
        Some(GRIP_PINCH),
        Some(GRIP_PINCH),
        Some(PALM_ROLL),
        Some(PALM_ROLL),
        18,
        4,
    )?;
    let n_seg = ((cy0.abs() / 0.09) as usize + 1).max(5);
    for seg in 1..=n_seg {
        let seg_y = cy0 * (1.0 - seg as f64 / n_seg as f64);
        c.act_base(transfer_bx, seg_y, 0.0, 16)?;
    }
    move_arms_to(
        c,
        Some([transfer_tx, carry_half, mat_z + 0.008]),
        Some([transfer_tx, -carry_half, mat_z + 0.008]),
        Some(GRIP_PINCH),
        Some(GRIP_PINCH),
        Some(PALM_ROLL),
        Some(PALM_ROLL),
        16,
        6,
    )?;
    release_and_lift_vertical(c)?;
    c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 18)?;

    let g_1a = observe_garment(c, rule, Some(0.0))?;
    println!(
        "[l2:bimanual] garment={}/{} '{}' stage=1a_done bmin=[{:.3},{:.3}] bmax=[{:.3},{:.3}] area={:.2} slv={:.2} cy={:+.3}",
        idx + 1, total, rule.garment_name,
        g_1a.bbox_min[0], g_1a.bbox_min[1], g_1a.bbox_max[0], g_1a.bbox_max[1],
        g_1a.area_ratio, g_1a.sleeve_ratio, g_1a.center_xyz[1]
    );

    // 1b: Torso-anchored RGB sleeve unflip if either sleeve span is compressed
    for pull_left in [true, false] {
        let g = observe_garment(c, rule, Some(0.0))?;
        let sgn = if pull_left { 1.0 } else { -1.0 };
        let cy = g.center_xyz[1];
        let pt = if pull_left { g.left_sleeve_cuff } else { g.right_sleeve_cuff };
        if sgn * (pt[1] - cy) < sleeve_half - 0.010 {
            // When a sleeve folded tightly across the torso (`lat < 10.5 cm`, e.g. Coral `1a_done`
            // `area=0.60, slv=0.58`), `pt` sits on the empty lower crease rim; target the folded
            // sleeve cuff resting on the upper shoulder (`bmax_x - 0.055, cy + sgn*0.068`) instead!
            let (gx, gy) = if sgn * (pt[1] - cy) < 0.105 {
                (clamp(g.bbox_max[0] - 0.055, 0.455, 0.505), cy + sgn * 0.068)
            } else {
                (clamp(pt[0], 0.36, 0.53), pt[1])
            };
            let tgt_x = clamp(gx, 0.460, 0.515);
            println!(
                "[l2:bimanual] garment={}/{} '{}' stage=1b_sleeve side={} pt=[{:.3},{:.3}] grasp=[{:.3},{:.3}]->[{:.3},{:.3}] area={:.2}",
                idx + 1, total, rule.garment_name, if pull_left { "L" } else { "R" },
                pt[0], pt[1], gx, gy, tgt_x, cy + sgn * sleeve_half, g.area_ratio
            );
            anchored_bimanual_unflip(
                c,
                pull_left,
                [gx, gy, mat_z + 0.007],
                [tgt_x, cy + sgn * sleeve_half, mat_z + 0.007],
                [clamp(tgt_x - 0.025, 0.420, 0.480), cy - sgn * 0.065, mat_z + 0.007],
                0.042,
                mat_z,
                ht,
            )?;
        }
    }
    // 1c: Torso-anchored RGB hem-corner unflip (up to 2 passes per side; pass 2 ONLY fires if the
    // corner is STILL collapsed near the centerline `lat_span < 0.032 && sgn*pt[1] < 0.045 &&
    // area < 0.85` — catches a stubborn tucked right hem at `-0.003` without EVER re-pulling an
    // already-unfolded corner at `-0.068..-0.083` which yanked `bmax_x` backward by -5 cm!).
    for pull_left in [true, false] {
        for pass in 0..2 {
            let g = observe_garment(c, rule, Some(0.0))?;
            if g.area_ratio >= 0.91 {
                break;
            }
            let sgn = if pull_left { 1.0 } else { -1.0 };
            let cy_body = clamp(0.5 * (g.collar_center[1] + g.center_xyz[1]), -0.040, 0.040);
            let pt = if pull_left { g.left_hem } else { g.right_hem };
            let opp_pt = if pull_left { g.right_hem } else { g.left_hem };
            // Target hem line from the flat upper collar (`bbox_max[0] - 0.232`), not the tucked
            // `bbox_min[0]`. Floor `0.305` delivered 100% Coral pre_flat=1.06-1.14 and R1 Coral
            // 95.6%/1.00/hc=0.02 in ship49!
            let hem_line_x = clamp((g.bbox_max[0] - 0.232).min(g.bbox_min[0] + 0.010), 0.305, 0.325);
            let lat_span = sgn * (pt[1] - cy_body);
            let opp_span = -sgn * (opp_pt[1] - cy_body);
            // Fire on genuinely tucked hem corners:
            // 1) narrow collapsed corner (`lat_span < 0.046`, e.g. messy_a Sky),
            // 2) asymmetric tucked corner (`lat_span < 0.056 && pt[0] > bmin_x + 0.028 && opp - lat >= 0.018`,
            //    e.g. messy_b Coral pass 1), or
            // 3) high-rolled corner (`lat_span < 0.095 && pt[0] > bmin_x + 0.038`, catches Lemon's rolled-up
            //    left hem at `l_hem=[0.343, 0.072]` (`lat_span=0.080`) while skipping flat hems at `bmin_x + 0.000..0.025`!).
            let tucked = if pass == 0 {
                lat_span < 0.046
                    || (lat_span < 0.056 && pt[0] > g.bbox_min[0] + 0.028 && opp_span - lat_span >= 0.018)
                    || (lat_span < 0.095 && pt[0] > g.bbox_min[0] + 0.038)
            } else {
                lat_span < 0.032 && (sgn * pt[1]) < 0.045 && g.area_ratio < 0.85
            };
            if !tucked {
                break;
            }
            // Adaptive RGB flap-tip targeting:
            // - If the observed corner `pt[0]` is already folded high (`> bmin_x + 0.030`, e.g. messy_b Coral),
            //   `pt` sits directly on the folded flap edge (`grasp = [pt[0] + 0.005, pt[1] - sgn * 0.005]`).
            // - If `pt[0] <= bmin_x + 0.030` (missing corner on lower edge, e.g. messy_a Sky), reflect
            //   diagonally across the crease onto the folded flap tip (`[bmin_x + 0.045, cy_body + sgn * 0.020]`).
            let (grasp_x, grasp_y) = if pt[0] > g.bbox_min[0] + 0.030 {
                (
                    clamp(pt[0] + 0.005, 0.335, 0.420),
                    clamp(pt[1] - sgn * 0.005, cy_body - 0.075, cy_body + 0.075),
                )
            } else {
                (
                    clamp(g.bbox_min[0] + 0.045, 0.335, 0.420),
                    clamp(cy_body + sgn * 0.020, cy_body - 0.045, cy_body + 0.045),
                )
            };
            let tgt_y = clamp(cy_body + sgn * 0.078, -0.095, 0.095);
            // Cap backward pull to <= 6.5 cm from `grasp_x` (unfolds Coral's high tucked hem even
            // at `grasp_x=0.383 -> 0.318` cleanly!) while pinning the upper chest solidly at `0.478`.
            let hem_tgt_x = hem_line_x.max(grasp_x - 0.065);
            println!(
                "[l2:bimanual] garment={}/{} '{}' stage=1c_hem_unflip side={} pass={} pt=[{:.3},{:.3}] grasp=[{:.3},{:.3}]->[{:.3},{:.3}] cy={:.3}",
                idx + 1, total, rule.garment_name, if pull_left { "L" } else { "R" }, pass + 1,
                pt[0], pt[1], grasp_x, grasp_y, hem_tgt_x, tgt_y, cy_body
            );
            anchored_bimanual_unflip(
                c,
                pull_left,
                [grasp_x, grasp_y, mat_z + 0.008],
                [hem_tgt_x, tgt_y, mat_z + 0.007],
                [0.478, cy_body - sgn * 0.055, mat_z + 0.007],
                0.044,
                mat_z,
                ht,
            )?;
        }
    }
    // 1b2: Closed-loop check: if sleeve span is still compressed (`sleeve_ratio < 0.78`), unroll shorter sleeve once
    let g_sl = observe_garment(c, rule, Some(0.0))?;
    if g_sl.sleeve_ratio < 0.78 {
        let cy = g_sl.center_xyz[1];
        let d_l = g_sl.left_sleeve_cuff[1] - cy;
        let d_r = cy - g_sl.right_sleeve_cuff[1];
        let pull_left = d_l <= d_r;
        let sgn = if pull_left { 1.0 } else { -1.0 };
        let pt = if pull_left { g_sl.left_sleeve_cuff } else { g_sl.right_sleeve_cuff };
        let tgt_x = clamp(pt[0], 0.455, 0.515);
        anchored_bimanual_unflip(
            c,
            pull_left,
            [clamp(pt[0], 0.36, 0.53), pt[1], mat_z + 0.007],
            [tgt_x, cy + sgn * (sleeve_half + 0.003), mat_z + 0.007],
            [clamp(tgt_x - 0.025, 0.420, 0.480), cy - sgn * 0.065, mat_z + 0.007],
            0.042,
            mat_z,
            ht,
        )?;
    }
    // 1d: RGB collar-fold recovery ONLY when the upper collar is severely collapsed (`bmax_x < 0.465`
    // and `span_x < 0.175`); target capped to `0.535` so it never flings the shirt to `bmax=0.593`.
    let g_u = observe_garment(c, rule, Some(0.0))?;
    if g_u.bbox_max[0] < 0.465 && g_u.span_m[0] < 0.175 {
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=1d_collar bmax_x={:.3} span_x={:.3} area={:.2}",
            idx + 1, total, rule.garment_name, g_u.bbox_max[0], g_u.span_m[0], g_u.area_ratio
        );
        let cy = g_u.center_xyz[1];
        let tgt_sx = clamp(g_u.hem_center[0] + 0.225, 0.518, 0.535);
        let l0_u = [clamp(g_u.left_shoulder[0], 0.35, 0.53), clamp(g_u.left_shoulder[1], cy + 0.03, cy + 0.11), mat_z + 0.007];
        let r0_u = [clamp(g_u.right_shoulder[0], 0.35, 0.53), clamp(g_u.right_shoulder[1], cy - 0.11, cy - 0.03), mat_z + 0.007];
        c.act_base(0.080, clamp(cy, -0.15, 0.15), 0.0, 18)?;
        let _ = pinch_dual_with_retry(c, l0_u, r0_u, mat_z)?;
        smooth_arc_dual(c, l0_u, [tgt_sx, cy + 0.078, mat_z + 0.007], r0_u, [tgt_sx, cy - 0.078, mat_z + 0.007], 0.048, 7, 15, 16, true)?;
        release_and_lift_vertical(c)?;
        c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 16)?;
    }
    // 1f: RGB bottom-hem unroll ONLY when lower hem genuinely rolled inward (`bmin_x > 0.355` and `span_x < 0.195`)
    let g_f = observe_garment(c, rule, Some(0.0))?;
    if g_f.bbox_min[0] > 0.355 && g_f.span_m[0] < 0.195 {
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=1f_hem_unroll bmin_x={:.3} span_x={:.3} area={:.2}",
            idx + 1, total, rule.garment_name, g_f.bbox_min[0], g_f.span_m[0], g_f.area_ratio
        );
        let cy = g_f.center_xyz[1];
        let l0_h = [clamp(g_f.left_hem[0], 0.298, 0.44), clamp(g_f.left_hem[1], cy + 0.015, cy + 0.11), mat_z + 0.007];
        let r0_h = [clamp(g_f.right_hem[0], 0.298, 0.44), clamp(g_f.right_hem[1], cy - 0.11, cy - 0.015), mat_z + 0.007];
        c.act_base(0.045, clamp(cy, -0.15, 0.15), 0.0, 18)?;
        let _ = pinch_dual_with_retry(c, l0_h, r0_h, mat_z)?;
        smooth_arc_dual(c, l0_h, [0.326, cy + 0.075, mat_z + 0.006], r0_h, [0.326, cy - 0.075, mat_z + 0.006], 0.038, 6, 14, 14, true)?;
        release_and_lift_vertical(c)?;
        c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 16)?;
    }
    // 1g: Gentle single-layer flat-palm smooth ONLY if severely bunched (`area_ratio < 0.72`);
    // pressing moderately flat single-layer shirts (`0.75..0.85`) before `1e_recenter` shoved
    // Coral's collar backward -4.5cm (`0.542 -> 0.497`, dropping `pre_flat` to 0.86-0.90 in ship38 R2-R5).
    let g_post = observe_garment(c, rule, Some(0.0))?;
    if g_post.area_ratio < 0.72 {
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=1g_press area={:.2}",
            idx + 1, total, rule.garment_name, g_post.area_ratio
        );
        c.act_base(0.088, clamp(g_post.center_xyz[1], -0.15, 0.15), 0.0, 16)?;
        flat_palm_press_from_obs(c, &g_post, z_press.max(mat_z + 0.0055), 0.522, ht)?;
        c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 14)?;
    }
    // 1e (final): Single-pass canonical RGB mat recenter (`bmin_x ∈ [0.286, 0.320]`,
    // `bmax_x ∈ [0.518, 0.565]`, `|cy| <= 0.030`). Strictly single-pass: in ship40 100% (3/3) of
    // single-pass Coral runs passed (86.7–92.3% flat, 0.80–0.96 flip_coh), whereas 100% (4/4) of
    // double-pass recenter runs buckled or over-pushed Coral (`flip_coh=0.23–0.50`). Any slight
    // `-1.2 cm` Perturbed Trial 2 residual offset (`bmin_x=0.273`) is handled directly by Stage 4's
    // `x0 >= 0.280` grasp floor without ever double-lifting the shirt!
    {
        let g_c = observe_garment(c, rule, Some(0.0))?;
        let bx_min = g_c.bbox_min[0];
        let bx_max = g_c.bbox_max[0];
        let cy_cur = g_c.center_xyz[1];
        let needs_recenter = !(bx_min >= 0.286
            && bx_min <= 0.320
            && bx_max >= 0.518
            && bx_max <= 0.565
            && cy_cur.abs() <= 0.030);
        if needs_recenter {
            let dy_shift = if cy_cur.abs() > 0.030 {
                clamp(-cy_cur, -0.045, 0.045)
            } else {
                0.0
            };
            let diag_comp = if dy_shift.abs() > 0.025 { 0.008 } else { 0.0 };
            let dx_shift = if bx_max > 0.565 {
                clamp(0.548 - bx_max, -0.028, -0.008)
            } else if bx_min < 0.286 {
                // Respect upper ceiling (`0.556 - bx_max`) so pass 1 never overshoots; when Coral
                // sits back at `[0.273, 0.497]`, allow up to `+4.4 cm` shift so the hem lifts clear!
                let max_room = (0.556 - bx_max).max(0.0);
                let max_step = if bx_max < 0.515 { 0.044 } else { 0.040 };
                clamp((0.306 + diag_comp - bx_min).min(max_room), 0.0, max_step)
            } else if bx_max < 0.518 && bx_min < 0.305 {
                clamp(0.540 - bx_max, 0.008, 0.036)
            } else if bx_min > 0.320 && bx_max > 0.545 {
                clamp(0.304 - bx_min, -0.022, -0.006)
            } else if bx_min < 0.298 && bx_max < 0.538 {
                let max_room = (0.546 - bx_max).max(0.0);
                clamp((0.302 + diag_comp - bx_min).min(max_room), 0.0, 0.028)
            } else {
                0.0
            };
            println!(
                "[l2:bimanual] garment={}/{} '{}' stage=1e_recenter pass=1 bmin_x={:.3} bmax_x={:.3} cy={:+.3} shift=({:+.3},{:+.3}) area={:.2}",
                idx + 1, total, rule.garment_name, bx_min, bx_max, cy_cur, dx_shift, dy_shift, g_c.area_ratio
            );
            // Allow `cx_cur` down to `0.390` when a shirt sits back at `[0.273, 0.497]` (midpoint
            // `0.385`), so the grippers lift Coral's true center-of-mass instead of dragging the
            // hem at `0.269`! Sky (`0.411`) & Lemon (`0.416`) are completely unaffected.
            let cx_cur = clamp(0.5 * (bx_min + bx_max) + 0.008, 0.390, 0.425);
            let lift_z = if dx_shift.abs() > 0.005 && dy_shift.abs() > 0.020 {
                mat_z + 0.048
            } else {
                mat_z + 0.042
            };
            c.act_base(0.040, clamp(cy_cur, -0.15, 0.15), 0.0, 20)?;
            move_arms_to(c, Some([cx_cur, cy_cur + 0.060, 0.40]), Some([cx_cur, cy_cur - 0.060, 0.40]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 14, 2)?;
            move_arms_to(c, Some([cx_cur, cy_cur + 0.060, mat_z + 0.008]), Some([cx_cur, cy_cur - 0.060, mat_z + 0.008]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 14, 6)?;
            c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 16, 8)?;
            let (lh_c, rh_c) = grippers_holding(c)?;
            if !(lh_c && rh_c) {
                let mut oc = serde_json::Map::new();
                let rl = if !lh_c { oc.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN)); Some([cx_cur, cy_cur + 0.045, mat_z + 0.007]) } else { None };
                let rr = if !rh_c { oc.insert("right_j6_gripper".to_owned(), json!(GRIP_OPEN)); Some([cx_cur, cy_cur - 0.045, mat_z + 0.007]) } else { None };
                if !oc.is_empty() {
                    c.act_joint(Value::Object(oc), 12, 4)?;
                    move_arms_to(c, rl, rr, rl.map(|_| GRIP_OPEN), rr.map(|_| GRIP_OPEN), rl.map(|_| PALM_ROLL), rr.map(|_| PALM_ROLL), 14, 6)?;
                    c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 16, 8)?;
                }
            }
            // Single smooth arc lift (no mid-air vertical dwell that drapes sleeves underneath
            // torso — delivered 100% Coral pre_flat=1.06-1.14 & Lemon 4/5 93.8-100% in ship49!).
            move_arms_to(c, Some([cx_cur + dx_shift, cy_cur + dy_shift + 0.064, lift_z]), Some([cx_cur + dx_shift, cy_cur + dy_shift - 0.064, lift_z]), Some(GRIP_PINCH), Some(GRIP_PINCH), Some(PALM_ROLL), Some(PALM_ROLL), 18, 6)?;
            move_arms_to(c, Some([cx_cur + dx_shift, cy_cur + dy_shift + 0.064, mat_z + 0.008]), Some([cx_cur + dx_shift, cy_cur + dy_shift - 0.064, mat_z + 0.008]), Some(GRIP_PINCH), Some(GRIP_PINCH), Some(PALM_ROLL), Some(PALM_ROLL), 16, 10)?;
            release_and_lift_vertical(c)?;
            c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 16)?;
        }
    }
    let mut g_rdy = observe_garment(c, rule, Some(0.0))?;
    // Safety net: if a long carry or recenter still left any single-layer ripple (`area_ratio < 0.84`),
    // run one gentle single-layer flat-palm settle at `base_x=0.088` before Stage 2.
    if g_rdy.area_ratio < 0.84 {
        c.act_base(0.088, clamp(g_rdy.center_xyz[1], -0.15, 0.15), 0.0, 16)?;
        flat_palm_press_from_obs(c, &g_rdy, z_press.max(mat_z + 0.0055), 0.522, ht)?;
        c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 14)?;
        g_rdy = observe_garment(c, rule, Some(0.0))?;
    }
    // Zero-parallax single-layer RGB collar & hem X anchors (Stages 2 & 3 fold strictly laterally
    // in Y; clamping Stage 4's live 3-layer RGB reading within ±8 mm of these single-layer anchors
    // rejects +2–3 cm monocular ray-plane parallax spikes from folded sleeve thickness!).
    let hem_x_flat = g_rdy.bbox_min[0];
    let collar_x_flat = g_rdy.bbox_max[0];
    println!(
        "[l2:bimanual] garment={}/{} '{}' stage=1_ready bmin=[{:.3},{:.3}] bmax=[{:.3},{:.3}] area={:.2} slv={:.2} l_hem=[{:.3},{:.3}] r_hem=[{:.3},{:.3}]",
        idx + 1, total, rule.garment_name,
        g_rdy.bbox_min[0], g_rdy.bbox_min[1], g_rdy.bbox_max[0], g_rdy.bbox_max[1],
        g_rdy.area_ratio, g_rdy.sleeve_ratio,
        g_rdy.left_hem[0], g_rdy.left_hem[1], g_rdy.right_hem[0], g_rdy.right_hem[1]
    );

    // ── Stages 2 & 3: 2-Point Bimanual Left & Right 1/3 Vertical Folds (from Live RGB) ──
    // Always face straight (`yaw = 0°`) when observing the garment so neither sleeve ever clips
    // out of the head camera's horizontal FOV; rotate to `±side_yaw` strictly AFTER observation.
    let mut torso_cy_ref = 0.0_f64;
    for is_left in [true, false] {
        let sgn = if is_left { 1.0 } else { -1.0 };
        let stage_label = if is_left { "2_left_third_fold" } else { "3_right_third_fold" };
        c.set_hud(&format!(
            "Dora L2 RGB [{}/{}] {} · {}/5 {}侧三分之一折袖",
            idx + 1, total, rule.garment_name, if is_left { 2 } else { 3 }, if is_left { "左" } else { "右" }
        ));
        c.act_base(BASE_X_DEFAULT, 0.0, 0.0, 22)?;
        let g = observe_garment(c, rule, Some(0.0))?;
        let cuff = if is_left { g.left_sleeve_cuff } else { g.right_sleeve_cuff };
        let hem = if is_left { g.left_hem } else { g.right_hem };
        let cuff_pt = [clamp(cuff[0], 0.35, 0.525), cuff[1] - sgn * 0.005, mat_z + 0.007];
        let hem_pt = [clamp(hem[0] + 0.005, 0.295, 0.42), hem[1] - sgn * 0.005, mat_z + 0.007];
        let torso_cy = if is_left {
            // Use `collar_center[1]` blended with centroid Y (unbiased by any slight hem curl!)
            let cy_sym = clamp(0.5 * (g.collar_center[1] + g.center_xyz[1]), -0.035, 0.035);
            torso_cy_ref = cy_sym;
            cy_sym
        } else {
            // After left third is folded, `g.bbox_max[1]` marks the crisp left crease (`torso_cy + 0.058`);
            // blend with symmetric Stage-2 `torso_cy_ref` so the unfolded right sleeve never biases center Y!
            let crease_est = g.bbox_max[1] - 0.058;
            clamp(0.5 * (torso_cy_ref + crease_est), -0.05, 0.05)
        };
        let z_dst = mat_z + if is_left { 0.008 } else { 0.010 };
        let side_cuff_y_off = clamp(p.side_cuff_target_y_off_m, -0.08, 0.08);
        let side_hem_y_off = clamp(p.side_hem_target_y_off_m, -0.08, 0.08);
        let cuff_dst = [
            clamp(cuff_pt[0], 0.40, 0.525),
            torso_cy + sgn * side_cuff_y_off,
            z_dst,
        ];
        let hem_dst = [
            clamp(hem_pt[0] + 0.005, 0.302, 0.365),
            torso_cy + sgn * side_hem_y_off,
            z_dst,
        ];
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage={} cuff=[{:.3},{:.3}]->[{:.3},{:.3}] hem=[{:.3},{:.3}]->[{:.3},{:.3}] torso_cy={:.3}",
            idx + 1, total, rule.garment_name, stage_label,
            cuff_pt[0], cuff_pt[1], cuff_dst[0], cuff_dst[1],
            hem_pt[0], hem_pt[1], hem_dst[0], hem_dst[1], torso_cy
        );
        c.act_base(BASE_X_DEFAULT, clamp(cuff[1] - sgn * 0.08, -0.24, 0.24), -side_yaw * sgn, 30)?;
        if is_left {
            let _ = pinch_dual_with_retry(c, cuff_pt, hem_pt, mat_z)?;
            smooth_arc_dual(c, cuff_pt, cuff_dst, hem_pt, hem_dst, side_arc, side_wp, 16, 18, false)?;
        } else {
            let _ = pinch_dual_with_retry(c, hem_pt, cuff_pt, mat_z)?;
            smooth_arc_dual(c, hem_pt, hem_dst, cuff_pt, cuff_dst, side_arc + 0.004, side_wp, 16, 18, false)?;
        }
        release_and_lift_vertical(c)?;
        c.act_joint(neutral_arms_json(ht), 14, 6)?;
    }

    // ── Stage 4: Closed-Loop Bimanual Hem-to-Collar 180° Circular-Hinge Square Fold ──
    c.set_hud(&format!(
        "Dora L2 RGB [{}/{}] {} · 4/5 下摆对折成方+平掌压折痕",
        idx + 1, total, rule.garment_name
    ));
    c.act_base(hem_bx, 0.0, 0.0, 28)?;
    for sq_try in 0..2 {
        let g = observe_garment(c, rule, Some(0.0))?;
        if sq_try > 0 && (g.span_m[0] < 0.195 || g.bbox_min[0] > 0.365) {
            break;
        }
        let cy = g.center_xyz[1];
        c.act_base(hem_bx, clamp(cy, -0.18, 0.18), 0.0, 22)?;
        let g = observe_garment(c, rule, Some(cy))?;
        let cy = g.center_xyz[1];
        let half_w = 0.5 * (g.bbox_max[1] - g.bbox_min[1]);
        // Keep `dy <= half_w - 0.018` so even a narrow `12.5 cm` folded torso (ship43 R6 Lemon)
        // clamps solid 3-layer hem cloth instead of grazing the outer rim (`L=-0.53`).
        let dy = clamp(hem_dy, 0.028, (half_w - 0.018).max(0.028));
        // CRITICAL FOV-clip guard: at `hem_base_x = 0.082`, the bottom edge of the 640×400 head
        // camera FOV physically clips at `wx ≈ 0.288`. When `hem_x_flat < 0.285` (e.g. Coral or
        // `-1.2 cm` perturbed Sky sitting at `0.268..0.278` measured cleanly from `base_x=0.025`),
        // a live reading `g.bbox_min[0] <= 0.293` is camera-frame clipping — NOT a forward slide!
        // Trusting `hem_x_flat` prevents grasping +2.6..3.1 cm above the real hem (`L=-0.37..-0.50`
        // in ship46 R6 T2 Sky & ship48 R5/R8 Coral!).
        let near_fov_clipped = sq_try == 0 && hem_x_flat < 0.285 && g.bbox_min[0] <= 0.293;
        let dx_slide = if sq_try == 0 && !near_fov_clipped && g.bbox_min[0] > hem_x_flat + 0.010 {
            clamp(g.bbox_min[0] - hem_x_flat - 0.006, 0.0, 0.025)
        } else {
            0.0
        };
        let hem_x_est = if near_fov_clipped {
            hem_x_flat
        } else if sq_try == 0 {
            clamp(g.bbox_min[0], hem_x_flat + dx_slide - 0.008, hem_x_flat + dx_slide + 0.008)
        } else {
            g.bbox_min[0]
        };
        // Allow live `g.bbox_max[0]` to track collar uncurling up to `hem_x_est + 0.252` when the
        // collar was curled at `1_ready`, while keeping a tight `-2 mm` lower bound against the
        // single-layer `collar_x_flat`.
        let col_hi = (collar_x_flat + dx_slide + 0.002)
            .max((hem_x_est + 0.252).min(collar_x_flat + dx_slide + 0.014));
        let collar_x_est = if sq_try == 0 {
            clamp(g.bbox_max[0], collar_x_flat + dx_slide - 0.002, col_hi)
        } else {
            g.bbox_max[0]
        };
        // Symmetric hem grasp `x0` prevents diagonal twist; floor `0.274` catches shirts sitting
        // at `0.268..0.278` right on their actual lower hem edge!
        let x0 = clamp(hem_x_est + hem_inset, 0.274, 0.410);
        let lx0 = x0;
        let rx0 = x0;
        // Exact 3D collar alignment: `nodes[65..77]` (true collar row) sits universally `20 mm`
        // behind `g.bbox_max[0]` (`collar_x_est`). With gentle `z_front = z_press + 4.5 mm`
        // preventing crease extrusion, targeting `collar_x_est + 0.001 + col_over` (min travel
        // `hem_x_est + 0.246`, cap `0.558`) lands BOTH nominal and ±1.2cm perturbed Sky/Coral/Lemon
        // cleanly at `U/L ≈ ±0.95–1.00` without ever over-folding or leaving `L = -0.52` short!
        let cap_hi = (collar_x_est + 0.010).min(hem_x_est + 0.256).clamp(0.528, 0.558);
        let min_col = (collar_x_est - 0.004).max(hem_x_est + 0.246).clamp(0.526, cap_hi);
        let x_col = clamp(collar_x_est + 0.001 + col_over, min_col, cap_hi);
        let mut l0 = [lx0, cy + dy, mat_z + 0.007];
        let mut r0 = [rx0, cy - dy, mat_z + 0.007];
        let l1 = [x_col, cy + dy, mat_z + 0.009];
        let r1 = [x_col, cy - dy, mat_z + 0.009];
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=4_hem_square try={} bmin_x={:.3}(est={:.3}) bmax_x={:.3}(est={:.3}) lx0={:.3} rx0={:.3}->x_col={:.3} dy={:.3}",
            idx + 1, total, rule.garment_name, sq_try + 1, g.bbox_min[0], hem_x_est, g.bbox_max[0], collar_x_est, lx0, rx0, x_col, dy
        );
        move_arms_to(c, Some([l0[0], l0[1], 0.40]), Some([r0[0], r0[1], 0.40]), Some(GRIP_OPEN), Some(GRIP_OPEN), None, None, 16, 2)?;
        move_arms_to(c, Some(l0), Some(r0), Some(GRIP_OPEN), Some(GRIP_OPEN), None, None, 18, 6)?;
        c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 16, 8)?;
        for retry_k in 0..2 {
            let (lh, rh) = grippers_holding(c)?;
            if lh && rh {
                break;
            }
            let step_x = 0.024 * (retry_k as f64 + 1.0);
            let mut open_cmd = serde_json::Map::new();
            let rl = if !lh {
                open_cmd.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN));
                l0 = [(lx0 + step_x).min(0.42), cy + (dy - 0.006 * (retry_k as f64 + 1.0)).max(0.026), mat_z + 0.007];
                Some(l0)
            } else {
                None
            };
            let rr = if !rh {
                open_cmd.insert("right_j6_gripper".to_owned(), json!(GRIP_OPEN));
                r0 = [(rx0 + step_x).min(0.42), cy - (dy - 0.006 * (retry_k as f64 + 1.0)).max(0.026), mat_z + 0.007];
                Some(r0)
            } else {
                None
            };
            if !open_cmd.is_empty() {
                c.act_joint(Value::Object(open_cmd), 12, 4)?;
                move_arms_to(c, rl, rr, rl.map(|_| GRIP_OPEN), rr.map(|_| GRIP_OPEN), None, None, 16, 6)?;
                c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 16, 8)?;
            }
        }
        let (lh_fin, rh_fin) = grippers_holding(c)?;
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=4_hem_hold lh={} rh={} l0=[{:.3},{:.3}] r0=[{:.3},{:.3}]",
            idx + 1, total, rule.garment_name, lh_fin, rh_fin, l0[0], l0[1], r0[0], r0[1]
        );
        smooth_arc_dual(c, l0, l1, r0, r1, hem_arc, hem_wp, 18, 26, true)?;
        release_and_lift_vertical(c)?;
        let g_sq = observe_garment(c, rule, Some(cy))?;
        // Gentle 4-layer-flush (`>= +5.5 mm`) vertical-core (`max_x=0.506`) tack press: locks the
        // fresh Stage 4 fold for Stage 5 carry WITHOUT squeezing the top hem layer +35 mm forward
        // (cured ship53 R5_T3_Lemon f=1268->1292 & ship49 R8_Coral f=760->778 extrusion!).
        flat_palm_press_from_obs(c, &g_sq, z_press.max(mat_z + 0.0055), 0.506, ht)?;
    }

    // ── Stage 5: Bimanual Tray-Tension Lift-Carry into Assigned Clean Zone Slot ──
    c.set_hud(&format!(
        "Dora L2 RGB [{}/{}] {} · 5/5 双臂托运至干净区",
        idx + 1, total, rule.garment_name
    ));
    let target_y = clamp(rule.clean_slot_y_m, -1.12, -0.30);
    let carry_lift = clamp(p.carry_clean_lift_dz_m, 0.024, 0.055);
    let tension = clamp(p.carry_clean_tension_m, 0.0, 0.004);

    for attempt in 0..2 {
        let g_pre = observe_garment(c, rule, Some(if attempt == 0 { 0.0 } else { target_y }))?;
        if g_pre.center_xyz[1] <= target_y + 0.115 && g_pre.bbox_max[1] <= -0.232 {
            break;
        }
        if attempt > 0 && g_pre.center_xyz[1] <= -0.305 {
            break;
        }
        let carry_by = clamp(g_pre.center_xyz[1], -1.04, 0.24);
        c.act_base(0.065, carry_by, 0.0, 28)?;
        let g = observe_garment(c, rule, Some(carry_by))?;
        let gx = clamp(g.center_xyz[0], 0.38, 0.525);
        let cy = g.center_xyz[1];
        // Symmetric 4-layer core grasp (`half_w - 2.2cm`, clamped to `[3.6cm, 4.4cm]`): ensures both
        // palms clamp ALL 4 folded layers instead of grazing a single protruding edge/sleeve tip,
        // eliminating 35° mid-air spin during long Sky/Coral carries.
        let half_w_sq = 0.5 * (g.bbox_max[1] - g.bbox_min[1]);
        let carry_dy = clamp(half_w_sq - 0.022, 0.036, 0.044);
        let ly = cy + carry_dy;
        let ry = cy - carry_dy;
        println!(
            "[l2:bimanual] garment={}/{} '{}' stage=5_carry_clean try={} gx={:.3} cy={:.3}->{:.3} dy={:.3} span=[{:.3},{:.3}]",
            idx + 1, total, rule.garment_name, attempt + 1, gx, cy, target_y, carry_dy, g.span_m[0], g.span_m[1]
        );
        move_arms_to(c, Some([gx, ly, 0.40]), Some([gx, ry, 0.40]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 16, 2)?;
        move_arms_to(c, Some([gx, ly, mat_z + 0.009]), Some([gx, ry, mat_z + 0.009]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 18, 6)?;
        c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 18, 10)?;
        let (lh, rh) = grippers_holding(c)?;
        if !(lh && rh) {
            let mut open_cmd = serde_json::Map::new();
            let rl = if !lh {
                open_cmd.insert("left_j6_gripper".to_owned(), json!(GRIP_OPEN));
                Some([gx, cy + 0.036, mat_z + 0.009])
            } else {
                None
            };
            let rr = if !rh {
                open_cmd.insert("right_j6_gripper".to_owned(), json!(GRIP_OPEN));
                Some([gx, cy - 0.036, mat_z + 0.009])
            } else {
                None
            };
            if !open_cmd.is_empty() {
                c.act_joint(Value::Object(open_cmd), 12, 4)?;
                move_arms_to(
                    c,
                    rl,
                    rr,
                    rl.map(|_| GRIP_OPEN),
                    rr.map(|_| GRIP_OPEN),
                    rl.map(|_| PALM_ROLL),
                    rr.map(|_| PALM_ROLL),
                    16,
                    6,
                )?;
                c.act_joint(json!({ "left_j6_gripper": GRIP_PINCH, "right_j6_gripper": GRIP_PINCH }), 18, 10)?;
            }
        }
        move_arms_to(
            c,
            Some([gx, ly + tension, mat_z + carry_lift]),
            Some([gx, ry - tension, mat_z + carry_lift]),
            Some(GRIP_PINCH),
            Some(GRIP_PINCH),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            18,
            4,
        )?;
        let dy_total = carry_by - target_y;
        let n_seg = ((dy_total.abs() / 0.065) as usize + 1).max(6);
        for seg in 1..=n_seg {
            let frac = seg as f64 / n_seg as f64;
            let seg_y = clamp(carry_by - dy_total * frac, -1.12, 0.24);
            c.act_base(0.065, seg_y, 0.0, 24)?;
        }
        let s = c.sense()?;
        let lx_now = s["grippers_world_xyz"]["left"][0].as_f64().unwrap_or(gx);
        let ly_now = s["grippers_world_xyz"]["left"][1].as_f64().unwrap_or(target_y + 0.05);
        let rx_now = s["grippers_world_xyz"]["right"][0].as_f64().unwrap_or(gx);
        let ry_now = s["grippers_world_xyz"]["right"][1].as_f64().unwrap_or(target_y - 0.05);
        // Pure vertical touchdown keeping exact live gripper X/Y (zero horizontal layer shear!)
        move_arms_to(
            c,
            Some([lx_now, ly_now, mat_z + 0.009]),
            Some([rx_now, ry_now, mat_z + 0.009]),
            Some(GRIP_PINCH),
            Some(GRIP_PINCH),
            Some(PALM_ROLL),
            Some(PALM_ROLL),
            18,
            10,
        )?;
        release_and_lift_vertical(c)?;
        c.act_joint(neutral_arms_json(ht), 16, 6)?;

        let g_set = observe_garment(c, rule, Some(target_y))?;
        // Step to workbench-edge `base_x = 0.095` (physically clamped at `0.082`) and run a 2-width
        // zero-gap vertical-stamp iron sweep strictly within the vertical-wrist reach envelope
        // (`max_x <= 0.522`, where `±3.2cm` palms cover `[0.400..0.554]` with `< 9°` pitch —
        // eliminates the 20–25° wrist-pitch snowplow at `x=0.555..0.568` & `z=+2.8mm` that buckled
        // ship40 R5 Sky at f=468 and R6 Lemon at f=1514..1558!):
        //   Sweep 1 (`dy ∈ [0.036, 0.052]`, `z = z_press (+4.0mm)`, `max_x = 0.522`, `dwell = 26`):
        //   crushes outer corners out to `±7.4cm`;
        //   Sweep 2 (`dy = 0.019`, `z = z_press.min(mat_z + 0.0038)`, `max_x = 0.520`, `dwell = 30`):
        //   overlaps Sweep 1 by 1.1cm AND crosses center seam `Y=sy` by 6mm without gouging 4-layer cloth!
        c.act_base(0.095, clamp(g_set.center_xyz[1], -1.08, 0.20), 0.0, 20)?;
        let dy_outer = clamp((g_set.bbox_max[1] - g_set.bbox_min[1]) * 0.33, 0.036, 0.052);
        flat_palm_press_from_obs_dy(c, &g_set, z_press, 0.522, ht, Some(dy_outer), true, true, 26)?;
        let g_set2 = observe_garment(c, rule, Some(target_y))?;
        let z_press_sweep2 = (z_press - 0.0002).max(mat_z + 0.0038);
        flat_palm_press_from_obs_dy(c, &g_set2, z_press_sweep2, 0.520, ht, Some(0.019), true, true, 30)?;
        c.act_base(BASE_X_DEFAULT, clamp(g_set2.center_xyz[1], -1.08, 0.20), 0.0, 14)?;
    }

    let g_end = observe_garment(c, rule, Some(target_y))?;
    println!(
        "[l2:bimanual] garment={}/{} '{}' stage=delivered rgb_ctr=[{:.3},{:.3}] span=[{:.3},{:.3}] area={:.2} asp={:.2}",
        idx + 1, total, rule.garment_name,
        g_end.center_xyz[0], g_end.center_xyz[1],
        g_end.span_m[0], g_end.span_m[1], g_end.area_ratio, g_end.aspect_ratio
    );
    Ok(g_end)
}

/// Final onboard-RGB Clean-Zone quality-inspection smoothing pat on a previously delivered garment.
/// Eliminates slow 50–100 s elastic spring-back (`dz ≈ 2.1–2.9 cm`) on earlier garments (Sky /
/// Coral) using 100% live onboard `head` RGB perception and TWO dead-vertical, center-only
/// (`px <= 0.498`, `< 6°` wrist pitch, zero `x_back` reach) gentle palm pats so a square sitting
/// back at `cx = 0.517` is NEVER pushed backward or sheared laterally.
pub fn exec_clean_zone_pat_garment(
    c: &mut impl L2BimanualClient,
    rule: &L2BimanualFoldRule,
) -> Result<(), String> {
    let p = &rule.policy;
    let mat_z = rule.mat_top_z_m;
    let ht = clamp(p.head_tilt_observe_rad, 0.55, 1.05);
    let z_pat = mat_z + clamp(p.press_z_offset_m, 0.0038, 0.012) + 0.0005;
    let target_y = clamp(rule.clean_slot_y_m, -1.12, -0.30);

    c.set_hud(&format!(
        "Dora L2 RGB 干净区复检压平 · {}",
        rule.garment_name
    ));
    c.act_joint(neutral_arms_json(ht), 14, 4)?;
    c.act_base(BASE_X_DEFAULT, clamp(target_y, -1.08, -0.25), 0.0, 26)?;
    let g_chk = observe_garment(c, rule, Some(target_y))?;
    let sy = g_chk.center_xyz[1];
    let px = clamp(g_chk.center_xyz[0], 0.420, 0.498);
    let px_front = clamp(g_chk.bbox_min[0] + 0.038, 0.432, 0.472);
    let dy_outer = clamp((g_chk.bbox_max[1] - g_chk.bbox_min[1]) * 0.28, 0.036, 0.044);
    c.act_base(0.095, clamp(sy, -1.08, -0.25), 0.0, 18)?;
    let z_hover = (z_pat + 0.030).min(0.34);
    let mut pat_ops: Vec<(f64, f64)> = vec![(px, dy_outer), (px, 0.020)];
    if px - px_front >= 0.018 {
        pat_ops.push((px_front, 0.024));
    }
    for (st_x, dy) in pat_ops {
        move_arms_to(c, Some([st_x, sy + dy, 0.36]), Some([st_x, sy - dy, 0.36]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 12, 2)?;
        c.act_joint(json!({ "left_j6_gripper": GRIP_PUSH, "right_j6_gripper": GRIP_PUSH }), 10, 2)?;
        move_arms_to(c, Some([st_x, sy + dy, z_hover]), Some([st_x, sy - dy, z_hover]), Some(GRIP_PUSH), Some(GRIP_PUSH), Some(PALM_ROLL), Some(PALM_ROLL), 10, 2)?;
        move_arms_to(c, Some([st_x, sy + dy, z_pat]), Some([st_x, sy - dy, z_pat]), Some(GRIP_PUSH), Some(GRIP_PUSH), Some(PALM_ROLL), Some(PALM_ROLL), 12, 24)?;
        c.act_joint(json!({ "left_j6_gripper": GRIP_OPEN, "right_j6_gripper": GRIP_OPEN }), 10, 4)?;
        move_arms_to(c, Some([st_x, sy + dy, 0.38]), Some([st_x, sy - dy, 0.38]), Some(GRIP_OPEN), Some(GRIP_OPEN), Some(PALM_ROLL), Some(PALM_ROLL), 10, 2)?;
    }
    c.act_joint(neutral_arms_json(ht), 14, 4)?;
    c.act_base(BASE_X_DEFAULT, clamp(sy, -1.08, -0.25), 0.0, 16)?;
    let g_chk2 = observe_garment(c, rule, Some(target_y))?;
    println!(
        "[l2:bimanual] '{}' stage=clean_zone_pat px={:.3} rgb_ctr=[{:.3},{:.3}] span=[{:.3},{:.3}] area={:.2}",
        rule.garment_name, px, g_chk2.center_xyz[0], g_chk2.center_xyz[1], g_chk2.span_m[0], g_chk2.span_m[1], g_chk2.area_ratio
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_test_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(rgb).unwrap();
        drop(writer);
        out
    }

    #[test]
    fn rgb_garment_perception_recovers_tshirt_keypoints_to_millimeters() {
        // Synthetic nadir camera at (0.42, 0.38, 1.00) looking straight down (-Z),
        // +X_cam = -Y_world, +Y_cam = +X_world, fovy = 60 deg.
        let w = 320usize;
        let h = 240usize;
        let cam = CalibratedCameraFk {
            pos_world: [0.42, 0.38, 1.00],
            // R_world_cam columns: X_cam=[0,-1,0], Y_cam=[1,0,0], Z_cam=[0,0,1] (forward -Z_cam = [0,0,-1])
            xmat_world: [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            fovy_deg: 60.0,
        };
        let fy = 0.5 * h as f64 / (0.5 * 60.0_f64.to_radians()).tan();
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        let dz = 1.00 - 0.264;
        // Tan mat background + Sky Kids T-Shirt (#38BDF8) silhouette at x=[0.30,0.54], y=[0.22,0.54]
        let mut rgb = vec![0u8; w * h * 3];
        for py in 0..h {
            for px in 0..w {
                let wx = cam.pos_world[0] + (-(py as f64 - cy) / fy) * dz;
                let wy = cam.pos_world[1] - ((px as f64 - cx) / fy) * dz;
                // T-shirt shape: torso x in [0.30, 0.54], y in [0.30, 0.46]; sleeves x in [0.44, 0.54], y in [0.22, 0.54]
                let in_torso = (0.30..=0.54).contains(&wx) && (0.30..=0.46).contains(&wy);
                let in_sleeves = (0.44..=0.54).contains(&wx) && (0.22..=0.54).contains(&wy);
                let off = (py * w + px) * 3;
                if in_torso || in_sleeves {
                    rgb[off] = 0x38;
                    rgb[off + 1] = 0xBD;
                    rgb[off + 2] = 0xF8;
                } else {
                    // Tan mat background
                    rgb[off] = 0xD4;
                    rgb[off + 1] = 0xA3;
                    rgb[off + 2] = 0x73;
                }
            }
        }
        let png = encode_test_png(w as u32, h as u32, &rgb);
        let obs = perceive_garment_from_rgb_png(&png, &cam, "#38BDF8", 0.260, Some(0.38)).unwrap();
        assert!((obs.bbox_min[0] - 0.30).abs() < 0.012, "min_x={}", obs.bbox_min[0]);
        assert!((obs.bbox_max[0] - 0.54).abs() < 0.012, "max_x={}", obs.bbox_max[0]);
        assert!((obs.left_sleeve_cuff[1] - 0.54).abs() < 0.012, "left_cuff_y={}", obs.left_sleeve_cuff[1]);
        assert!((obs.right_sleeve_cuff[1] - 0.22).abs() < 0.012, "right_cuff_y={}", obs.right_sleeve_cuff[1]);
        assert!((obs.left_hem[1] - 0.46).abs() < 0.012, "left_hem_y={}", obs.left_hem[1]);
        assert!((obs.right_hem[1] - 0.30).abs() < 0.012, "right_hem_y={}", obs.right_hem[1]);
        assert!(obs.area_ratio > 0.90 && obs.area_ratio < 1.20, "area_ratio={}", obs.area_ratio);
    }

    #[test]
    fn rgb_garment_perception_recovers_shoulder_ridge_yaw_even_with_tucked_hem() {
        let w = 320usize;
        let h = 240usize;
        let cam = CalibratedCameraFk {
            pos_world: [0.42, 0.38, 1.00],
            xmat_world: [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            fovy_deg: 60.0,
        };
        let fy = 0.5 * h as f64 / (0.5 * 60.0_f64.to_radians()).tan();
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        let dz = 1.00 - 0.264;
        for true_yaw_deg in [-10.0_f64, 10.0_f64, -14.0_f64] {
            let yaw = true_yaw_deg.to_radians();
            let (sy, cy_r) = yaw.sin_cos();
            let mut rgb = vec![0u8; w * h * 3];
            for py in 0..h {
                for px in 0..w {
                    let wx = cam.pos_world[0] + (-(py as f64 - cy) / fy) * dz;
                    let wy = cam.pos_world[1] - ((px as f64 - cx) / fy) * dz;
                    let dx = wx - 0.42;
                    let dy = wy - 0.38;
                    // World -> shirt local frame (rotate by -yaw)
                    let lx = dx * cy_r + dy * sy;
                    let ly = -dx * sy + dy * cy_r;
                    let in_torso = (-0.12..=0.12).contains(&lx) && (-0.08..=0.08).contains(&ly);
                    let in_sleeves = (0.02..=0.12).contains(&lx) && (-0.16..=0.16).contains(&ly);
                    // Simulate messy_a tucked left hem corner (`lx < -0.04 && ly > 0.01` missing!)
                    let tucked_cutout = lx < -0.04 && ly > 0.01;
                    let off = (py * w + px) * 3;
                    if (in_torso || in_sleeves) && !tucked_cutout {
                        rgb[off] = 0x38;
                        rgb[off + 1] = 0xBD;
                        rgb[off + 2] = 0xF8;
                    } else {
                        rgb[off] = 0xD4;
                        rgb[off + 1] = 0xA3;
                        rgb[off + 2] = 0x73;
                    }
                }
            }
            let png = encode_test_png(w as u32, h as u32, &rgb);
            let obs = perceive_garment_from_rgb_png(&png, &cam, "#38BDF8", 0.260, Some(0.38)).unwrap();
            let est_yaw_deg = (-obs.lateral_unit_xy[0]).atan2(obs.lateral_unit_xy[1]).to_degrees();
            assert!(
                (est_yaw_deg - true_yaw_deg).abs() < 2.0,
                "true_yaw={true_yaw_deg} est_yaw={est_yaw_deg:.2} lateral={:?}",
                obs.lateral_unit_xy
            );
        }
    }

    #[test]
    fn parse_hex_color_handles_named_colors_and_never_panics_on_non_ascii() {
        assert!(parse_hex_color("yellow").is_ok());
        assert!(parse_hex_color("light_blue").is_ok());
        assert!(parse_hex_color("#38BDF8").is_ok());
        assert!(parse_hex_color("FB7185").is_ok());
        assert!(parse_hex_color("浅蓝T恤").is_err());
        assert!(parse_hex_color("invalid_color_name").is_err());
        assert!(parse_hex_color("#12345").is_err());
    }
}
