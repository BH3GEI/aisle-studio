//! Synchronizes all 38 built-in TidyBot rigid, soft-cloth, receptacle, and compound furniture
//! presets from `dorobot_nexus_native::BUILTIN_OBJECT_LIBRARY` into the Survey Asset Library
//! (`survey/assets/tidybot-<slug>/1.json`) so they are immediately reusable in `2 场景`
//! (Palette, Asset Browser, `Shift+A` Find & Place, snapping, saving, and simulating in `4 运行`).

use dorobot_nexus_native::{
    BUILTIN_OBJECT_LIBRARY, LiveClothState, NexusBoxCollider, NexusEnvMesh, NexusObjectShape,
    ObjectLibraryPreset, object_library,
};
use dorobot_studio_core::survey::{
    asset::{Asset, Collider, Dimension, Geometry, Origin, PhysicalAsset, Property, Shape, Surface, Unit},
    mesh::{Face, Mesh, SurfaceFinish},
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

const SYNC_STAMP_FILE: &str = ".tidybot_builtin_v1.stamp";
const SYNC_VERSION: &str = "v1-38-assets-nano-calibrated";

/// Ensures every preset in `BUILTIN_OBJECT_LIBRARY` exists in `survey/assets/` with its full
/// multi-color procedural mesh (or draped cloth silhouette), exact compound physics colliders,
/// placement surfaces, and Adora Nano calibrated dimensions/mass.
pub fn sync_tidybot_builtin_assets(survey_root: &Path) {
    static DONE: OnceLock<()> = OnceLock::new();
    let assets_dir = survey_root.join("assets");
    let stamp_path = assets_dir.join(SYNC_STAMP_FILE);
    let expected_stamp = format!("{SYNC_VERSION}:{}", BUILTIN_OBJECT_LIBRARY.len());

    // Fast path after first check in this process if stamp & sample asset already exist.
    if DONE.get().is_some()
        && fs::read_to_string(&stamp_path).ok().as_deref() == Some(expected_stamp.as_str())
    {
        return;
    }

    if fs::read_to_string(&stamp_path).ok().as_deref() == Some(expected_stamp.as_str())
        && BUILTIN_OBJECT_LIBRARY
            .iter()
            .all(|p| assets_dir.join(survey_id_for_preset(p)).join("1.json").is_file())
    {
        let _ = DONE.set(());
        return;
    }

    if fs::create_dir_all(&assets_dir).is_err() {
        return;
    }

    let mut all_ok = true;
    for preset in BUILTIN_OBJECT_LIBRARY {
        let asset = build_survey_asset(preset);
        let dir = assets_dir.join(&asset.id);
        let target = dir.join("1.json");
        if fs::create_dir_all(&dir).is_err() {
            all_ok = false;
            continue;
        }
        match serde_json::to_vec_pretty(&asset) {
            Ok(bytes) => {
                let tmp = dir.join("1.json.tmp");
                if fs::write(&tmp, &bytes).is_ok() && fs::rename(&tmp, &target).is_ok() {
                    // Written atomically.
                } else {
                    all_ok = false;
                }
            }
            Err(_) => {
                all_ok = false;
            }
        }
    }

    if all_ok {
        let _ = fs::write(&stamp_path, expected_stamp);
        let _ = DONE.set(());
    }
}

pub fn survey_id_for_preset(preset: &ObjectLibraryPreset) -> String {
    format!("tidybot-{}", preset.id.replace('_', "-"))
}

fn map_shape(shape: NexusObjectShape) -> Shape {
    match shape {
        NexusObjectShape::Box | NexusObjectShape::Mesh => Shape::Box,
        NexusObjectShape::Cylinder => Shape::Cylinder,
        NexusObjectShape::Sphere => Shape::Sphere,
        NexusObjectShape::Capsule => Shape::Capsule,
        NexusObjectShape::HollowBin => Shape::HollowBin,
        NexusObjectShape::SoftCloth => Shape::SoftCloth,
    }
}

fn parse_hex_rgb(hex: &str) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    [168, 176, 188]
}

fn finish_for_preset(preset: &ObjectLibraryPreset) -> SurfaceFinish {
    match preset.category {
        "cloth" | "plush" => SurfaceFinish {
            roughness: 0.90,
            metallic: 0.0,
        },
        "drinkware" | "kitchenware" => SurfaceFinish {
            roughness: 0.30,
            metallic: if preset.id == "soda_can" || preset.id == "snack_tin" {
                0.35
            } else {
                0.05
            },
        },
        "tools" => SurfaceFinish {
            roughness: 0.35,
            metallic: 0.45,
        },
        "furniture" => SurfaceFinish {
            roughness: 0.62,
            metallic: 0.0,
        },
        "toys" => SurfaceFinish {
            roughness: 0.38,
            metallic: 0.08,
        },
        _ => SurfaceFinish {
            roughness: 0.58,
            metallic: 0.0,
        },
    }
}

fn convert_colliders(src: &[NexusBoxCollider]) -> Vec<Collider> {
    src.iter()
        .map(|c| Collider {
            name: c.name.clone(),
            center_m: c.center_m,
            size_m: c.size_m,
        })
        .collect()
}

fn build_cloth_preview_mesh(preset: &ObjectLibraryPreset, finish: SurfaceFinish) -> Option<Mesh> {
    let grid = preset.cloth_grid.unwrap_or([3, 3]);
    let cols = grid[0].clamp(2, 5) as usize;
    let rows = grid[1].clamp(2, 5) as usize;
    let dx = preset.default_dims_m[0].max(0.08) as f32;
    let dy = preset.default_dims_m[1].max(0.08) as f32;
    let thickness = (preset.default_dims_m[2] as f32).clamp(0.008, 0.024);

    let mut nodes = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let v = if rows > 1 {
            r as f32 / (rows - 1) as f32 - 0.5
        } else {
            0.0
        };
        for c in 0..cols {
            let u = if cols > 1 {
                c as f32 / (cols - 1) as f32 - 0.5
            } else {
                0.0
            };
            let ripple = ((u * 4.5).sin() * (v * 4.0).cos()) * 0.0018;
            nodes.push([u * dx, v * dy, thickness * 0.5 + ripple]);
        }
    }
    let state = if preset.id == "tshirt_cloth" {
        let (nodes, triangles, vertex_relief_m) =
            object_library::build_conformal_tshirt_pattern(dx.max(0.22), dy.max(0.30));
        LiveClothState {
            name: preset.id.to_owned(),
            grid: [0, 0],
            thickness_m: thickness,
            nodes,
            triangles,
            vertex_relief_m,
        }
    } else {
        LiveClothState {
            name: preset.id.to_owned(),
            grid: [cols as u8, rows as u8],
            thickness_m: thickness,
            nodes,
            triangles: Vec::new(),
            vertex_relief_m: Vec::new(),
        }
    };
    let (positions, _normals, indices) = object_library::skin_draped_cloth_mesh(&state, 3)?;
    if positions.len() < 9 || indices.len() < 3 {
        return None;
    }
    let color = parse_hex_rgb(preset.default_color);
    let mut verts: Vec<[f64; 3]> = positions
        .chunks_exact(3)
        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
        .collect();
    normalize_mesh_z_origin(&mut verts);

    let mut faces = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if is_valid_triangle(&verts, a, b, c) {
            faces.push(Face {
                indices: vec![a, b, c],
                color,
                finish,
            });
        }
    }
    if faces.is_empty() {
        return None;
    }
    Some(Mesh {
        vertices: verts,
        faces,
    })
}

fn nexus_env_mesh_to_survey_mesh(src: &NexusEnvMesh, finish: SurfaceFinish) -> Option<Mesh> {
    if src.vertices.len() < 3 || src.triangles.is_empty() {
        return None;
    }
    let mut verts: Vec<[f64; 3]> = src
        .vertices
        .iter()
        .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
        .collect();
    normalize_mesh_z_origin(&mut verts);

    let mut faces = Vec::with_capacity(src.triangles.len());
    for (ti, &[ia, ib, ic]) in src.triangles.iter().enumerate() {
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if is_valid_triangle(&verts, a, b, c) {
            let color = src.colors.get(ti).copied().unwrap_or([180, 186, 196]);
            faces.push(Face {
                indices: vec![a, b, c],
                color,
                finish,
            });
        }
    }
    if faces.is_empty() {
        return None;
    }
    Some(Mesh {
        vertices: verts,
        faces,
    })
}

fn normalize_mesh_z_origin(verts: &mut [[f64; 3]]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in verts.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
        return;
    }
    let cx = (lo[0] + hi[0]) * 0.5;
    let cy = (lo[1] + hi[1]) * 0.5;
    let min_z = lo[2];
    for v in verts.iter_mut() {
        v[0] -= cx;
        v[1] -= cy;
        v[2] -= min_z;
    }
}

fn is_valid_triangle(verts: &[[f64; 3]], a: usize, b: usize, c: usize) -> bool {
    if a == b || b == c || c == a || a >= verts.len() || b >= verts.len() || c >= verts.len() {
        return false;
    }
    let pa = verts[a];
    let pb = verts[b];
    let pc = verts[c];
    let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let ny = ab[2] * ac[0] - ab[0] * ac[2];
    let nz = ab[0] * ac[1] - ab[1] * ac[0];
    let area2 = nx * nx + ny * ny + nz * nz;
    area2.is_finite() && area2 > 1e-18
}

fn build_surfaces_for_preset(preset: &ObjectLibraryPreset) -> Vec<Surface> {
    let [dx, dy, dz] = preset.default_dims_m;
    if preset.shape == NexusObjectShape::HollowBin {
        let wt = 0.022f64.clamp(0.012, (dx.min(dy) * 0.18).max(0.014));
        let ft = wt.min(dz * 0.28);
        return vec![Surface {
            name: "bin_interior".into(),
            center_m: [0.0, 0.0, ft],
            size_m: [(dx - 2.0 * wt).max(0.04), (dy - 2.0 * wt).max(0.04)],
        }];
    }
    match preset.id {
        "sofa" => vec![Surface {
            name: "seat_cushion".into(),
            center_m: [0.0, dy * 0.08, dz * 0.50],
            size_m: [dx * 0.72, dy * 0.62],
        }],
        "bedroom_chair" => vec![Surface {
            name: "chair_seat".into(),
            center_m: [0.0, dy * 0.05, dz * 0.48],
            size_m: [dx * 0.84, dy * 0.78],
        }],
        "bookshelf" => vec![
            Surface {
                name: "mid_shelf".into(),
                center_m: [0.0, 0.0, dz * 0.50],
                size_m: [dx * 0.88, dy * 0.86],
            },
            Surface {
                name: "top_shelf".into(),
                center_m: [0.0, 0.0, dz],
                size_m: [dx, dy],
            },
        ],
        "wooden_drawer" => vec![
            Surface {
                name: "open_drawer_tray".into(),
                center_m: [0.0, dy * 0.34, dz * 0.62],
                size_m: [dx * 0.82, dy * 0.46],
            },
            Surface {
                name: "dresser_top".into(),
                center_m: [0.0, 0.0, dz],
                size_m: [dx, dy],
            },
        ],
        "coffee_table" => vec![Surface {
            name: "tabletop".into(),
            center_m: [0.0, 0.0, dz],
            size_m: [dx, dy],
        }],
        _ => Vec::new(),
    }
}

fn build_survey_asset(preset: &ObjectLibraryPreset) -> Asset {
    let dims = preset.default_dims_m;
    let finish = finish_for_preset(preset);

    // 1. Exact physics colliders (5-wall HollowBin / multi-part Furniture / body Box)
    let colliders = if preset.shape == NexusObjectShape::HollowBin {
        convert_colliders(&object_library::hollow_bin_colliders(dims, 0.022))
    } else {
        let fc = object_library::furniture_colliders(preset.id, dims);
        if !fc.is_empty() {
            convert_colliders(&fc)
        } else {
            vec![Collider {
                name: "body".into(),
                center_m: [0.0, 0.0, dims[2] * 0.5],
                size_m: dims,
            }]
        }
    };

    // 2. Rich multi-color visual mesh (procedural rigid/furniture mesh OR shaped cloth preview)
    let mesh = if preset.shape == NexusObjectShape::SoftCloth {
        build_cloth_preview_mesh(preset, finish)
    } else {
        object_library::generate_procedural_mesh(
            preset.shape,
            Some(preset.id),
            dims,
            Some(preset.default_color),
        )
        .and_then(|m| nexus_env_mesh_to_survey_mesh(&m, finish))
    }
    .or_else(|| {
        let mut fallback = Mesh::from_boxes(&colliders);
        let c = parse_hex_rgb(preset.default_color);
        for f in &mut fallback.faces {
            f.color = c;
            f.finish = finish;
        }
        Some(fallback)
    });

    let tessellation = mesh.as_ref().and_then(|m| m.tessellate().ok());
    let surfaces = build_surfaces_for_preset(preset);

    let dimensions = dims.map(|value| {
        Some(Dimension {
            value,
            unit: Unit::M,
            provenance: Origin::Default,
        })
    });

    let surface_name = surfaces
        .first()
        .map(|s| s.name.clone())
        .unwrap_or_else(|| "tabletop".into());

    let physics = PhysicalAsset {
        material: Property {
            value: preset.category.to_owned(),
            provenance: Origin::Default,
        },
        appearance: Property {
            value: preset.default_color.to_owned(),
            provenance: Origin::Default,
        },
        friction: Property {
            value: f64::from(preset.friction),
            provenance: Origin::Default,
        },
        restitution: Property {
            value: 0.0,
            provenance: Origin::Default,
        },
        movable: Property {
            value: preset.movable,
            provenance: Origin::Default,
        },
        graspable: Property {
            value: preset.movable && preset.grasp_width_m > 0.0,
            provenance: Origin::Default,
        },
        surface_name: Property {
            value: surface_name,
            provenance: Origin::Default,
        },
        mass_kg: Property {
            value: Some(f64::from(preset.mass_kg)),
            provenance: Origin::Default,
        },
        shape: map_shape(preset.shape),
        top_thickness_m: Property {
            value: 0.035,
            provenance: Origin::Default,
        },
        leg_width_m: Property {
            value: 0.045,
            provenance: Origin::Default,
        },
    };

    Asset {
        id: survey_id_for_preset(preset),
        revision: 1,
        name: format!("{} · {}", preset.label_zh, preset.label),
        category: format!("TidyBot / {}", preset.category),
        photos: BTreeMap::new(),
        dimensions,
        physics,
        geometry: Geometry {
            colliders,
            surfaces,
            tessellation,
        },
        mesh,
        suggestions: Vec::new(),
        name_origin: Some(Origin::Default),
        shape_origin: Some(Origin::Default),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tidybot_presets_build_valid_tessellated_survey_assets() {
        assert_eq!(BUILTIN_OBJECT_LIBRARY.len(), 40);
        for preset in BUILTIN_OBJECT_LIBRARY {
            let asset = build_survey_asset(preset);
            assert!(
                asset.id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'),
                "invalid Survey asset ID {}",
                asset.id
            );
            let mesh = asset
                .mesh
                .as_ref()
                .unwrap_or_else(|| panic!("missing mesh for {}", preset.id));
            let tess = asset
                .geometry
                .tessellation
                .as_ref()
                .unwrap_or_else(|| panic!("tessellation failed for {}", preset.id));
            assert!(!mesh.faces.is_empty(), "{}", preset.id);
            assert!(!tess.triangles.is_empty(), "{}", preset.id);
        }
    }
}
