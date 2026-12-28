//! TidyBot Rigid & Soft Object Library for Nexus 3D (`dorobot-nexus-native`).
//!
//! Provides:
//! 1. First-class multi-shape physics primitives (`Box`, `Cylinder`, `Sphere`, `Capsule`,
//!    `HollowBin`, `Mesh`, and `SoftCloth` articulated deformable garments).
//! 2. Built-in procedural TidyBot household object library (soda cans, water bottles, snack tins,
//!    mugs, bowls, apples/balls, hardcover books, rolled socks, sneakers, hollow laundry baskets,
//!    recycling bins, storage crates, and articulated soft garments: T-shirt, towel, jeans).
//! 3. External `.glb` / `.gltf` / `.obj` rigid-body mesh loader (YCB / GSO / Objaverse compatible)
//!    with automatic bounding-box scaling and vertex color preservation.
//! 4. Real-time smooth cloth mesh skinning from articulated Nexus `SoftCloth` node grids.

use crate::{NexusBoxCollider, NexusEnvMesh, NexusEnvironment};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::fs;
use std::path::Path;

/// Physical & geometric collider kind supported natively by Nexus 3D (`nexus_rbd3d 0.4.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NexusObjectShape {
    #[default]
    Box,
    /// Upright cylinder along +Z (soda cans, snack tins, bottles, mugs).
    Cylinder,
    /// Analytic sphere (apples, pet balls, plush balls).
    Sphere,
    /// Horizontal rounded capsule along +X (rolled socks, bananas, handles).
    Capsule,
    /// Open-top 5-wall hollow container (bottom + 4 thin side walls) so dropped/tossed
    /// objects fall INSIDE the basket and are retained by its walls.
    HollowBin,
    /// Arbitrary `.glb`/`.obj` or procedural mesh (`convex_hull` when dynamic, `trimesh` when static).
    Mesh,
    /// Articulated deformable cloth (`cols x rows` light patches linked by compliant
    /// spherical joints in `nexus_rbd3d`, skinned smoothly into a continuous draping surface).
    SoftCloth,
}

impl NexusObjectShape {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Cylinder => "cylinder",
            Self::Sphere => "sphere",
            Self::Capsule => "capsule",
            Self::HollowBin => "hollow_bin",
            Self::Mesh => "mesh",
            Self::SoftCloth => "soft_cloth",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "box" | "cube" | "cuboid" => Some(Self::Box),
            "cylinder" | "can" | "bottle" | "tin" | "mug" => Some(Self::Cylinder),
            "sphere" | "ball" => Some(Self::Sphere),
            "capsule" | "sock" | "roll" => Some(Self::Capsule),
            "hollow_bin" | "hollow-bin" | "bin" | "basket" | "crate_hollow" => {
                Some(Self::HollowBin)
            }
            "mesh" | "glb" | "obj" | "custom" => Some(Self::Mesh),
            "soft_cloth" | "soft-cloth" | "cloth" | "garment" | "towel" | "fabric" => {
                Some(Self::SoftCloth)
            }
            _ => None,
        }
    }
}

/// Live articulated cloth node grid or explicit conformal triangle mesh snapshot in Z-up meters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveClothState {
    pub name: String,
    pub grid: [u8; 2],
    pub thickness_m: f32,
    pub nodes: Vec<[f32; 3]>,
    /// Optional explicit 2D triangle mesh indices (`[i0, i1, i2]` into `nodes`) for true
    /// garment-shaped continuum meshes (e.g., MuJoCo `<flexcomp type="direct">` children's
    /// T-shirt with real sleeves, curved crew-neck collar, torso & hem).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triangles: Vec<[u32; 3]>,
    /// Optional per-vertex relief offset in meters (e.g., ribbed crew-neck collar & stitched hems).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vertex_relief_m: Vec<f32>,
}

/// Metadata entry for a built-in TidyBot rigid or soft household object.
#[derive(Clone, Debug)]
pub struct ObjectLibraryPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub label_zh: &'static str,
    pub category: &'static str,
    pub shape: NexusObjectShape,
    pub default_dims_m: [f64; 3],
    pub default_color: &'static str,
    pub mass_kg: f32,
    pub friction: f32,
    pub movable: bool,
    pub grasp_width_m: f64,
    pub cloth_grid: Option<[u8; 2]>,
}

/// Built-in TidyBot Household Object Library (zero external binary files required).
pub const BUILTIN_OBJECT_LIBRARY: &[ObjectLibraryPreset] = &[
    ObjectLibraryPreset {
        id: "soda_can",
        label: "Soda Can",
        label_zh: "易拉罐",
        category: "drinkware",
        shape: NexusObjectShape::Cylinder,
        default_dims_m: [0.046, 0.046, 0.082],
        default_color: "#24B852",
        mass_kg: 0.08,
        friction: 0.90,
        movable: true,
        grasp_width_m: 0.046,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "water_bottle",
        label: "Water Bottle",
        label_zh: "矿泉水瓶",
        category: "drinkware",
        shape: NexusObjectShape::Cylinder,
        default_dims_m: [0.048, 0.048, 0.110],
        default_color: "#38BDF8",
        mass_kg: 0.09,
        friction: 0.85,
        movable: true,
        grasp_width_m: 0.048,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "snack_tin",
        label: "Snack Tin",
        label_zh: "零食罐",
        category: "food",
        shape: NexusObjectShape::Cylinder,
        default_dims_m: [0.046, 0.046, 0.074],
        default_color: "#1CC844",
        mass_kg: 0.08,
        friction: 0.92,
        movable: true,
        grasp_width_m: 0.046,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "ceramic_mug",
        label: "Ceramic Mug",
        label_zh: "马克杯",
        category: "drinkware",
        shape: NexusObjectShape::Cylinder,
        default_dims_m: [0.052, 0.050, 0.062],
        default_color: "#E2E8F0",
        mass_kg: 0.09,
        friction: 0.88,
        movable: true,
        grasp_width_m: 0.050,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "bowl",
        label: "Dining Bowl",
        label_zh: "餐碗",
        category: "drinkware",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.054, 0.054, 0.036],
        default_color: "#F8FAFC",
        mass_kg: 0.08,
        friction: 0.85,
        movable: true,
        grasp_width_m: 0.052,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "apple",
        label: "Apple / Fruit",
        label_zh: "苹果",
        category: "food",
        shape: NexusObjectShape::Sphere,
        default_dims_m: [0.048, 0.048, 0.048],
        default_color: "#E12D39",
        mass_kg: 0.07,
        friction: 0.95,
        movable: true,
        grasp_width_m: 0.048,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "pet_ball",
        label: "Pet Toy Ball",
        label_zh: "宠物玩具球",
        category: "toys",
        shape: NexusObjectShape::Sphere,
        default_dims_m: [0.048, 0.048, 0.048],
        default_color: "#9B28E0",
        mass_kg: 0.05,
        friction: 0.95,
        movable: true,
        grasp_width_m: 0.048,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "hardcover_book",
        label: "Hardcover Book",
        label_zh: "精装书",
        category: "household",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.074, 0.052, 0.022],
        default_color: "#2563EB",
        mass_kg: 0.08,
        friction: 0.90,
        movable: true,
        grasp_width_m: 0.052,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "rolled_sock",
        label: "Rolled Sock",
        label_zh: "袜子卷",
        category: "clothing",
        shape: NexusObjectShape::Capsule,
        default_dims_m: [0.074, 0.040, 0.040],
        default_color: "#C822C8",
        mass_kg: 0.04,
        friction: 1.05,
        movable: true,
        grasp_width_m: 0.040,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "sneaker",
        label: "Slipper / Sneaker",
        label_zh: "运动鞋/拖鞋",
        category: "clothing",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.092, 0.046, 0.044],
        default_color: "#F97316",
        mass_kg: 0.08,
        friction: 0.95,
        movable: true,
        grasp_width_m: 0.046,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "toy_block",
        label: "Toy Block",
        label_zh: "玩具积木",
        category: "toys",
        shape: NexusObjectShape::Box,
        default_dims_m: [0.042, 0.042, 0.042],
        default_color: "#EE221C",
        mass_kg: 0.06,
        friction: 0.92,
        movable: true,
        grasp_width_m: 0.042,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "teddy_bear",
        label: "Plush Teddy Bear",
        label_zh: "毛绒泰迪熊",
        category: "toys",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.054, 0.050, 0.074],
        default_color: "#A86B3E",
        mass_kg: 0.06,
        friction: 1.15,
        movable: true,
        grasp_width_m: 0.050,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "plush_dog",
        label: "Plush Puppy Toy",
        label_zh: "毛绒小狗",
        category: "toys",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.076, 0.048, 0.058],
        default_color: "#C4864E",
        mass_kg: 0.06,
        friction: 1.15,
        movable: true,
        grasp_width_m: 0.048,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "tshirt_cloth",
        label: "Soft T-Shirt (Cloth)",
        label_zh: "柔软 T 恤（布料）",
        category: "clothing",
        shape: NexusObjectShape::SoftCloth,
        default_dims_m: [0.16, 0.14, 0.012],
        default_color: "#38BDF8",
        mass_kg: 0.06,
        friction: 1.25,
        movable: true,
        grasp_width_m: 0.042,
        cloth_grid: Some([3, 3]),
    },
    ObjectLibraryPreset {
        id: "towel_cloth",
        label: "Soft Towel (Cloth)",
        label_zh: "柔软毛巾（布料）",
        category: "clothing",
        shape: NexusObjectShape::SoftCloth,
        default_dims_m: [0.15, 0.12, 0.012],
        default_color: "#F5D818",
        mass_kg: 0.05,
        friction: 1.25,
        movable: true,
        grasp_width_m: 0.042,
        cloth_grid: Some([3, 3]),
    },
    ObjectLibraryPreset {
        id: "jeans_cloth",
        label: "Soft Jeans (Cloth)",
        label_zh: "柔软牛仔裤（布料）",
        category: "clothing",
        shape: NexusObjectShape::SoftCloth,
        default_dims_m: [0.15, 0.18, 0.012],
        default_color: "#2563EB",
        mass_kg: 0.07,
        friction: 1.25,
        movable: true,
        grasp_width_m: 0.042,
        cloth_grid: Some([3, 3]),
    },
    ObjectLibraryPreset {
        id: "laundry_basket",
        label: "Hollow Laundry Basket",
        label_zh: "空心洗衣篮",
        category: "receptacle",
        shape: NexusObjectShape::HollowBin,
        default_dims_m: [0.56, 0.44, 0.28],
        default_color: "#CCA370",
        mass_kg: 2.0,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "recycling_bin",
        label: "Hollow Recycling Bin",
        label_zh: "空心回收箱",
        category: "receptacle",
        shape: NexusObjectShape::HollowBin,
        default_dims_m: [0.46, 0.42, 0.26],
        default_color: "#6E8EA8",
        mass_kg: 2.0,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "storage_crate",
        label: "Hollow Storage Crate",
        label_zh: "空心收纳箱",
        category: "receptacle",
        shape: NexusObjectShape::HollowBin,
        default_dims_m: [0.38, 0.34, 0.22],
        default_color: "#E4E6EC",
        mass_kg: 1.5,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "trash_can",
        label: "Cylindrical Trash Can",
        label_zh: "圆柱垃圾桶",
        category: "receptacle",
        shape: NexusObjectShape::HollowBin,
        default_dims_m: [0.34, 0.34, 0.34],
        default_color: "#5E6874",
        mass_kg: 1.8,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "rubiks_cube",
        label: "Rubik's Cube",
        label_zh: "三阶魔方",
        category: "toys",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.044, 0.044, 0.044],
        default_color: "#E02822",
        mass_kg: 0.06,
        friction: 0.92,
        movable: true,
        grasp_width_m: 0.044,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "toy_car",
        label: "Toy Car",
        label_zh: "玩具车",
        category: "toys",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.078, 0.044, 0.036],
        default_color: "#22B84C",
        mass_kg: 0.06,
        friction: 0.90,
        movable: true,
        grasp_width_m: 0.044,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "wrench",
        label: "Combination Wrench",
        label_zh: "扳手",
        category: "tools",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.110, 0.032, 0.016],
        default_color: "#225CE8",
        mass_kg: 0.08,
        friction: 0.88,
        movable: true,
        grasp_width_m: 0.032,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "hammer",
        label: "Claw Hammer",
        label_zh: "羊角锤",
        category: "tools",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.115, 0.048, 0.024],
        default_color: "#24B650",
        mass_kg: 0.09,
        friction: 0.92,
        movable: true,
        grasp_width_m: 0.030,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "marker_pen",
        label: "Marker Pen",
        label_zh: "马克笔",
        category: "stationery",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.092, 0.020, 0.020],
        default_color: "#1C56EE",
        mass_kg: 0.03,
        friction: 0.90,
        movable: true,
        grasp_width_m: 0.020,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "chips_bag",
        label: "Chips Bag",
        label_zh: "薯片袋",
        category: "food",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.072, 0.050, 0.028],
        default_color: "#24B852",
        mass_kg: 0.04,
        friction: 0.95,
        movable: true,
        grasp_width_m: 0.050,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "snack_bar",
        label: "Snack Bar",
        label_zh: "能量棒",
        category: "food",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.078, 0.034, 0.018],
        default_color: "#F2CC24",
        mass_kg: 0.04,
        friction: 0.92,
        movable: true,
        grasp_width_m: 0.034,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "plastic_fork",
        label: "Plastic Fork",
        label_zh: "塑料叉",
        category: "utensils",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.105, 0.024, 0.012],
        default_color: "#E82822",
        mass_kg: 0.02,
        friction: 0.88,
        movable: true,
        grasp_width_m: 0.024,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "paper_napkin",
        label: "Paper Napkin (Soft)",
        label_zh: "餐巾纸（柔体）",
        category: "utensils",
        shape: NexusObjectShape::SoftCloth,
        default_dims_m: [0.12, 0.12, 0.008],
        default_color: "#F5DF4E",
        mass_kg: 0.02,
        friction: 1.10,
        movable: true,
        grasp_width_m: 0.036,
        cloth_grid: Some([3, 3]),
    },
    ObjectLibraryPreset {
        id: "tote_bag",
        label: "Canvas Tote Bag",
        label_zh: "帆布托特包",
        category: "bags",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.076, 0.044, 0.084],
        default_color: "#9E38D6",
        mass_kg: 0.06,
        friction: 1.05,
        movable: true,
        grasp_width_m: 0.044,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "plastic_bag",
        label: "Shopping Plastic Bag",
        label_zh: "塑料购物袋",
        category: "bags",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.072, 0.044, 0.078],
        default_color: "#A846E0",
        mass_kg: 0.03,
        friction: 0.95,
        movable: true,
        grasp_width_m: 0.044,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "baseball_cap",
        label: "Baseball Cap",
        label_zh: "棒球帽",
        category: "clothing",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.074, 0.052, 0.042],
        default_color: "#E02824",
        mass_kg: 0.05,
        friction: 1.02,
        movable: true,
        grasp_width_m: 0.052,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "rubber_gloves",
        label: "Rubber Gloves (Pair)",
        label_zh: "橡胶手套",
        category: "clothing",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.082, 0.052, 0.018],
        default_color: "#F5D818",
        mass_kg: 0.05,
        friction: 1.15,
        movable: true,
        grasp_width_m: 0.052,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "sofa",
        label: "Living Room Sofa",
        label_zh: "客厅沙发",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [1.45, 0.62, 0.74],
        default_color: "#9E8D7C",
        mass_kg: 35.0,
        friction: 0.95,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "bedroom_chair",
        label: "Wooden Bedroom Chair",
        label_zh: "实木靠背椅",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.54, 0.56, 0.80],
        default_color: "#B88B5D",
        mass_kg: 8.0,
        friction: 0.92,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "bookshelf",
        label: "3-Tier Open Bookshelf",
        label_zh: "三层开放式书架",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.54, 0.42, 0.68],
        default_color: "#C49666",
        mass_kg: 16.0,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "wooden_drawer",
        label: "Openable Wooden Drawer",
        label_zh: "可拉开木质抽屉柜",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.58, 0.56, 0.38],
        default_color: "#C49666",
        mass_kg: 14.0,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "plastic_drawer_cabinet",
        label: "Lightweight Plastic Drawer Cabinet",
        label_zh: "轻便塑料抽屉柜体",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.46, 0.58, 0.36],
        default_color: "#DCE6F0",
        mass_kg: 3.5,
        friction: 0.12,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "plastic_drawer_tray",
        label: "Lightweight Sliding Plastic Drawer",
        label_zh: "轻便塑料抽屉盒",
        category: "furniture",
        shape: NexusObjectShape::HollowBin,
        default_dims_m: [0.42, 0.50, 0.146],
        default_color: "#EEF4FA",
        mass_kg: 0.10,
        friction: 0.12,
        movable: true,
        grasp_width_m: 0.024,
        cloth_grid: None,
    },
    ObjectLibraryPreset {
        id: "coffee_table",
        label: "4-Leg Coffee Table",
        label_zh: "四脚木茶几",
        category: "furniture",
        shape: NexusObjectShape::Mesh,
        default_dims_m: [0.84, 0.52, 0.44],
        default_color: "#C69462",
        mass_kg: 12.0,
        friction: 0.90,
        movable: false,
        grasp_width_m: 0.0,
        cloth_grid: None,
    },
];

/// Normalizes an `asset_id` (including Survey IDs like `"tidybot-teddy-bear"` or hyphenated
/// slugs like `"wooden-drawer"`) into the canonical snake_case key in `BUILTIN_OBJECT_LIBRARY`.
pub fn canonical_preset_id(asset_id: &str) -> String {
    let mut s = asset_id.trim().to_ascii_lowercase().replace('-', "_");
    for prefix in ["asset_tidybot_", "tidybot_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_owned();
            break;
        }
    }
    s
}

pub fn lookup_preset(asset_id: &str) -> Option<&'static ObjectLibraryPreset> {
    let key = canonical_preset_id(asset_id);
    if key.is_empty() {
        return None;
    }
    BUILTIN_OBJECT_LIBRARY
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(&key))
}

/// Builds the 5 thin-wall sub-colliders (bottom floor + 4 perimeter walls) for an open-top
/// `HollowBin`, in local object coordinates where `z=0` is the bottom of the bin.
pub fn hollow_bin_colliders(dims_m: [f64; 3], wall_t: f64) -> Vec<NexusBoxCollider> {
    let dx = dims_m[0].max(0.08);
    let dy = dims_m[1].max(0.08);
    let dz = dims_m[2].max(0.06);
    let wt = wall_t.clamp(0.012, (dx.min(dy) * 0.18).max(0.014));
    let ft = wt.min(dz * 0.28);
    let inner_dy = (dy - 2.0 * wt).max(0.02);
    vec![
        NexusBoxCollider {
            name: "bin_floor".into(),
            center_m: [0.0, 0.0, ft * 0.5],
            size_m: [dx, dy, ft],
        },
        NexusBoxCollider {
            name: "wall_north".into(),
            center_m: [0.0, (dy - wt) * 0.5, dz * 0.5],
            size_m: [dx, wt, dz],
        },
        NexusBoxCollider {
            name: "wall_south".into(),
            center_m: [0.0, -(dy - wt) * 0.5, dz * 0.5],
            size_m: [dx, wt, dz],
        },
        NexusBoxCollider {
            name: "wall_east".into(),
            center_m: [(dx - wt) * 0.5, 0.0, dz * 0.5],
            size_m: [wt, inner_dy, dz],
        },
        NexusBoxCollider {
            name: "wall_west".into(),
            center_m: [-(dx - wt) * 0.5, 0.0, dz * 0.5],
            size_m: [wt, inner_dy, dz],
        },
    ]
}

/// Builds accurate compound physics colliders for multi-part TidyBot furniture (`sofa`,
/// `bedroom_chair`, `bookshelf`, `wooden_drawer`, `coffee_table`) in local Z-up coordinates
/// where `z = 0` is the floor contact plane.
pub fn furniture_colliders(asset_id: &str, dims_m: [f64; 3]) -> Vec<NexusBoxCollider> {
    let dx = dims_m[0].max(0.16);
    let dy = dims_m[1].max(0.16);
    let dz = dims_m[2].max(0.16);
    let key = canonical_preset_id(asset_id);
    match key.as_str() {
        "coffee_table" => {
            let top_t = (dz * 0.10).clamp(0.025, 0.05);
            let leg_h = (dz - top_t).max(0.05);
            let leg_w = (dx.min(dy) * 0.095).clamp(0.036, 0.065);
            let lx = (dx * 0.5 - leg_w * 0.85).max(0.04);
            let ly = (dy * 0.5 - leg_w * 0.85).max(0.04);
            vec![
                NexusBoxCollider {
                    name: "top".into(),
                    center_m: [0.0, 0.0, dz - top_t * 0.5],
                    size_m: [dx, dy, top_t],
                },
                NexusBoxCollider {
                    name: "leg_fl".into(),
                    center_m: [lx, ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_fr".into(),
                    center_m: [lx, -ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_bl".into(),
                    center_m: [-lx, ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_br".into(),
                    center_m: [-lx, -ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
            ]
        }
        "sofa" => {
            // Canonical frame: backrest along -Y, open seat facing +Y.
            let seat_h = dz * 0.52;
            let back_t = (dy * 0.24).clamp(0.10, 0.20);
            let arm_w = (dx * 0.10).clamp(0.09, 0.18);
            let arm_h = dz * 0.74;
            let seat_w = (dx - 2.0 * arm_w).max(0.20);
            let seat_d = (dy - back_t).max(0.20);
            vec![
                NexusBoxCollider {
                    name: "sofa_seat".into(),
                    center_m: [0.0, back_t * 0.5, seat_h * 0.5],
                    size_m: [seat_w, seat_d, seat_h],
                },
                NexusBoxCollider {
                    name: "sofa_backrest".into(),
                    center_m: [0.0, -(dy - back_t) * 0.5, dz * 0.5],
                    size_m: [dx, back_t, dz],
                },
                NexusBoxCollider {
                    name: "sofa_arm_left".into(),
                    center_m: [-(dx - arm_w) * 0.5, back_t * 0.5, arm_h * 0.5],
                    size_m: [arm_w, seat_d, arm_h],
                },
                NexusBoxCollider {
                    name: "sofa_arm_right".into(),
                    center_m: [(dx - arm_w) * 0.5, back_t * 0.5, arm_h * 0.5],
                    size_m: [arm_w, seat_d, arm_h],
                },
            ]
        }
        "bedroom_chair" => {
            // Canonical frame: backrest along -X, open seat facing +X.
            let seat_z = dz * 0.50;
            let seat_t = (dz * 0.08).clamp(0.035, 0.07);
            let leg_h = (seat_z - seat_t).max(0.08);
            let leg_w = (dx.min(dy) * 0.09).clamp(0.032, 0.055);
            let back_t = (dx * 0.12).clamp(0.04, 0.08);
            let back_h = (dz - seat_z).max(0.15);
            let lx = (dx * 0.5 - leg_w * 0.7).max(0.05);
            let ly = (dy * 0.5 - leg_w * 0.7).max(0.05);
            vec![
                NexusBoxCollider {
                    name: "chair_seat".into(),
                    center_m: [0.0, 0.0, seat_z - seat_t * 0.5],
                    size_m: [dx, dy, seat_t],
                },
                NexusBoxCollider {
                    name: "chair_backrest".into(),
                    center_m: [-(dx - back_t) * 0.5, 0.0, seat_z + back_h * 0.5],
                    size_m: [back_t, dy, back_h],
                },
                NexusBoxCollider {
                    name: "leg_fl".into(),
                    center_m: [lx, ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_fr".into(),
                    center_m: [lx, -ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_bl".into(),
                    center_m: [-lx, ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
                NexusBoxCollider {
                    name: "leg_br".into(),
                    center_m: [-lx, -ly, leg_h * 0.5],
                    size_m: [leg_w, leg_w, leg_h],
                },
            ]
        }
        "bookshelf" => {
            // Canonical frame: open shelves face +Y, back panel along -Y.
            let pt = (dx.min(dy) * 0.065).clamp(0.020, 0.036);
            let inner_w = (dx - 2.0 * pt).max(0.10);
            let inner_d = (dy - pt).max(0.10);
            vec![
                NexusBoxCollider {
                    name: "shelf_left".into(),
                    center_m: [-(dx - pt) * 0.5, 0.0, dz * 0.5],
                    size_m: [pt, dy, dz],
                },
                NexusBoxCollider {
                    name: "shelf_right".into(),
                    center_m: [(dx - pt) * 0.5, 0.0, dz * 0.5],
                    size_m: [pt, dy, dz],
                },
                NexusBoxCollider {
                    name: "shelf_back".into(),
                    center_m: [0.0, -(dy - pt) * 0.5, dz * 0.5],
                    size_m: [inner_w, pt, dz],
                },
                NexusBoxCollider {
                    name: "shelf_bottom".into(),
                    center_m: [0.0, pt * 0.5, pt * 0.5 + 0.015],
                    size_m: [inner_w, inner_d, pt],
                },
                NexusBoxCollider {
                    name: "shelf_mid".into(),
                    center_m: [0.0, pt * 0.5, dz * 0.50],
                    size_m: [inner_w, inner_d, pt],
                },
                NexusBoxCollider {
                    name: "shelf_top".into(),
                    center_m: [0.0, pt * 0.5, dz - pt * 0.5],
                    size_m: [dx, dy, pt],
                },
            ]
        }
        "wooden_drawer" => {
            // Canonical frame: cabinet occupies x in [-0.50*dx, +0.24*dx], pulled-open hollow
            // upper drawer tray extends to x in [+0.02*dx, +0.50*dx] along +X!
            let cab_x0 = -0.50 * dx;
            let cab_x1 = 0.24 * dx;
            let cab_w = cab_x1 - cab_x0;
            let cab_cx = (cab_x0 + cab_x1) * 0.5;
            let top_t = (dz * 0.08).clamp(0.020, 0.036);
            let lower_h = dz * 0.48;
            let side_t = (dy * 0.055).clamp(0.020, 0.034);
            let tray_x0 = 0.02 * dx;
            let tray_x1 = 0.49 * dx;
            let tray_w = (tray_x1 - tray_x0).max(0.08);
            let tray_cx = (tray_x0 + tray_x1) * 0.5;
            let tray_y = (dy - 2.0 * side_t - 0.016).max(0.10);
            let tray_z0 = lower_h + 0.01;
            let tray_h = (dz - top_t - tray_z0 - 0.01).max(0.07);
            let tw = 0.018;
            vec![
                // Lower closed drawer + cabinet plinth
                NexusBoxCollider {
                    name: "drawer_lower_body".into(),
                    center_m: [cab_cx, 0.0, lower_h * 0.5],
                    size_m: [cab_w, dy, lower_h],
                },
                // Cabinet top surface
                NexusBoxCollider {
                    name: "drawer_top".into(),
                    center_m: [cab_cx, 0.0, dz - top_t * 0.5],
                    size_m: [cab_w, dy, top_t],
                },
                // Cabinet upper back & sides
                NexusBoxCollider {
                    name: "drawer_back".into(),
                    center_m: [cab_x0 + side_t * 0.5, 0.0, dz * 0.5],
                    size_m: [side_t, dy, dz],
                },
                NexusBoxCollider {
                    name: "drawer_side_l".into(),
                    center_m: [cab_cx, (dy - side_t) * 0.5, dz * 0.5],
                    size_m: [cab_w, side_t, dz],
                },
                NexusBoxCollider {
                    name: "drawer_side_r".into(),
                    center_m: [cab_cx, -(dy - side_t) * 0.5, dz * 0.5],
                    size_m: [cab_w, side_t, dz],
                },
                // Pulled-open upper hollow drawer tray (5 walls: bottom + front + 2 sides)
                NexusBoxCollider {
                    name: "tray_floor".into(),
                    center_m: [tray_cx, 0.0, tray_z0 + tw * 0.5],
                    size_m: [tray_w, tray_y, tw],
                },
                NexusBoxCollider {
                    name: "tray_front".into(),
                    center_m: [tray_x1 - tw * 0.5, 0.0, tray_z0 + tray_h * 0.5],
                    size_m: [tw, tray_y, tray_h],
                },
                NexusBoxCollider {
                    name: "tray_side_l".into(),
                    center_m: [tray_cx, (tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5],
                    size_m: [tray_w, tw, tray_h],
                },
                NexusBoxCollider {
                    name: "tray_side_r".into(),
                    center_m: [tray_cx, -(tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5],
                    size_m: [tray_w, tw, tray_h],
                },
            ]
        }
        "plastic_drawer_cabinet" => {
            // Canonical frame: lightweight plastic cabinet shell open along +X.
            // Smooth lower plinth shelf at z=lower_h, side guide rails, back stop, and top roof
            // that covers a closed drawer and acts as an anti-tip upper rail when pulled open.
            let lower_h = (dz * 0.472).clamp(0.12, 0.22);
            let top_t = (dz * 0.068).clamp(0.018, 0.028);
            let wall_t = (dy * 0.038).clamp(0.016, 0.024);
            vec![
                NexusBoxCollider {
                    name: "cabinet_plinth".into(),
                    center_m: [0.0, 0.0, lower_h * 0.5],
                    size_m: [dx, dy, lower_h],
                },
                NexusBoxCollider {
                    name: "cabinet_top".into(),
                    center_m: [0.0, 0.0, dz - top_t * 0.5],
                    size_m: [dx, dy, top_t],
                },
                NexusBoxCollider {
                    name: "cabinet_back".into(),
                    center_m: [-dx * 0.5 + wall_t * 0.5, 0.0, dz * 0.5],
                    size_m: [wall_t, dy, dz],
                },
                NexusBoxCollider {
                    name: "cabinet_side_l".into(),
                    center_m: [0.0, (dy - wall_t) * 0.5, dz * 0.5],
                    size_m: [dx, wall_t, dz],
                },
                NexusBoxCollider {
                    name: "cabinet_side_r".into(),
                    center_m: [0.0, -(dy - wall_t) * 0.5, dz * 0.5],
                    size_m: [dx, wall_t, dz],
                },
            ]
        }
        "plastic_drawer_tray" => {
            // Canonical frame: lightweight molded plastic 5-wall hollow drawer tray with a
            // protruding U-shaped front pull handle along +X (5.6 cm finger pocket behind bar).
            let wt = 0.016f64.min((dx.min(dy) * 0.12).max(0.012));
            let ft = wt.min(dz * 0.25);
            let inner_dy = (dy - 2.0 * wt).max(0.06);
            let strut_len = 0.068;
            let bar_thick = 0.024;
            let bar_h = 0.036;
            let bar_w = (dy * 0.34).clamp(0.12, 0.18);
            let strut_y = bar_w * 0.5 - 0.008;
            let hz = (dz * 0.58).clamp(0.045, dz - 0.024);
            vec![
                NexusBoxCollider {
                    name: "tray_floor".into(),
                    center_m: [0.0, 0.0, ft * 0.5],
                    size_m: [dx, dy, ft],
                },
                NexusBoxCollider {
                    name: "tray_back".into(),
                    center_m: [-dx * 0.5 + wt * 0.5, 0.0, dz * 0.5],
                    size_m: [wt, inner_dy, dz],
                },
                NexusBoxCollider {
                    name: "tray_front".into(),
                    center_m: [dx * 0.5 - wt * 0.5, 0.0, dz * 0.5],
                    size_m: [wt, inner_dy, dz],
                },
                NexusBoxCollider {
                    name: "tray_side_l".into(),
                    center_m: [0.0, (dy - wt) * 0.5, dz * 0.5],
                    size_m: [dx, wt, dz],
                },
                NexusBoxCollider {
                    name: "tray_side_r".into(),
                    center_m: [0.0, -(dy - wt) * 0.5, dz * 0.5],
                    size_m: [dx, wt, dz],
                },
                NexusBoxCollider {
                    name: "handle_strut_l".into(),
                    center_m: [dx * 0.5 + strut_len * 0.5, strut_y, hz],
                    size_m: [strut_len, 0.014, 0.026],
                },
                NexusBoxCollider {
                    name: "handle_strut_r".into(),
                    center_m: [dx * 0.5 + strut_len * 0.5, -strut_y, hz],
                    size_m: [strut_len, 0.014, 0.026],
                },
                NexusBoxCollider {
                    name: "handle_bar".into(),
                    center_m: [dx * 0.5 + strut_len + bar_thick * 0.5, 0.0, hz],
                    size_m: [bar_thick, bar_w, bar_h],
                },
            ]
        }
        _ => Vec::new(),
    }
}

fn parse_rgb_hex(raw: Option<&str>) -> [u8; 3] {
    let Some(s) = raw.map(str::trim) else {
        return [160, 170, 185];
    };
    let h = s.strip_prefix('#').unwrap_or(s);
    if h.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&h[0..2], 16),
            u8::from_str_radix(&h[2..4], 16),
            u8::from_str_radix(&h[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    match s.to_ascii_lowercase().as_str() {
        "red" => [228, 56, 48],
        "blue" => [44, 108, 232],
        "green" => [44, 188, 88],
        "yellow" => [238, 200, 36],
        "purple" => [162, 62, 224],
        "cyan" => [34, 198, 218],
        "orange" => [240, 128, 40],
        "white" => [232, 236, 242],
        _ => [160, 170, 185],
    }
}

fn shade(c: [u8; 3], factor: f32) -> [u8; 3] {
    [
        ((c[0] as f32) * factor).clamp(0.0, 255.0) as u8,
        ((c[1] as f32) * factor).clamp(0.0, 255.0) as u8,
        ((c[2] as f32) * factor).clamp(0.0, 255.0) as u8,
    ]
}

fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let u = 1.0 - t;
    [
        (a[0] as f32 * u + b[0] as f32 * t).clamp(0.0, 255.0) as u8,
        (a[1] as f32 * u + b[1] as f32 * t).clamp(0.0, 255.0) as u8,
        (a[2] as f32 * u + b[2] as f32 * t).clamp(0.0, 255.0) as u8,
    ]
}

fn push_box_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    size: [f32; 3],
    color: [u8; 3],
) {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let [cx, cy, cz] = center;
    let corners = [
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ];
    // Push dedicated per-face vertices so sharp box edges stay crisp even inside smooth meshes.
    let faces = [
        [4, 5, 6, 7], // +Z
        [0, 3, 2, 1], // -Z
        [1, 2, 6, 5], // +X
        [0, 4, 7, 3], // -X
        [3, 7, 6, 2], // +Y
        [0, 1, 5, 4], // -Y
    ];
    for [a, b, c, d] in faces {
        let base = out.vertices.len() as u32;
        out.vertices.push(corners[a]);
        out.vertices.push(corners[b]);
        out.vertices.push(corners[c]);
        out.vertices.push(corners[d]);
        out.triangles.push([base, base + 1, base + 2]);
        out.colors.push(color);
        out.triangles.push([base, base + 2, base + 3]);
        out.colors.push(color);
    }
}

fn push_rot_ellipsoid_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    radii: [f32; 3],
    roll_rad: f32,
    pitch_rad: f32,
    yaw_rad: f32,
    rings: usize,
    sectors: usize,
    col: [u8; 3],
) {
    let rings = rings.max(6);
    let sectors = sectors.max(10);
    let [cx, cy, cz] = center;
    let [rx, ry, rz] = radii;
    let (sr, cr) = roll_rad.sin_cos();
    let (sp_r, cp_r) = pitch_rad.sin_cos();
    let (sy, cy_r) = yaw_rad.sin_cos();
    let base = out.vertices.len() as u32;
    for r in 0..=rings {
        let phi = std::f32::consts::PI * (r as f32) / (rings as f32);
        let (sp, cp) = phi.sin_cos();
        for s in 0..sectors {
            let th = TAU * (s as f32) / (sectors as f32);
            let (st, ct) = th.sin_cos();
            let lx = rx * sp * ct;
            let ly = ry * sp * st;
            let lz = rz * cp;
            // Roll (X) -> Pitch (Y) -> Yaw (Z)
            let y1 = ly * cr - lz * sr;
            let z1 = ly * sr + lz * cr;
            let x2 = lx * cp_r + z1 * sp_r;
            let z2 = -lx * sp_r + z1 * cp_r;
            let x3 = x2 * cy_r - y1 * sy;
            let y3 = x2 * sy + y1 * cy_r;
            out.vertices.push([cx + x3, cy + y3, cz + z2]);
        }
    }
    for r in 0..rings {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = base + (r * sectors + s) as u32;
            let b = base + (r * sectors + s1) as u32;
            let c = base + ((r + 1) * sectors + s) as u32;
            let d = base + ((r + 1) * sectors + s1) as u32;
            if r > 0 {
                out.triangles.push([a, c, b]);
                out.colors.push(col);
            }
            if r + 1 < rings {
                out.triangles.push([b, c, d]);
                out.colors.push(col);
            }
        }
    }
}

fn push_cylinder_y_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    radius: f32,
    length_y: f32,
    segs: usize,
    side_col: [u8; 3],
    cap_col: [u8; 3],
) {
    let segs = segs.max(10);
    let [cx, cy, cz] = center;
    let y0 = cy - length_y * 0.5;
    let y1 = cy + length_y * 0.5;
    let base = out.vertices.len() as u32;
    for i in 0..segs {
        let ang = TAU * (i as f32) / (segs as f32);
        let (s, c) = ang.sin_cos();
        out.vertices.push([cx + radius * c, y0, cz + radius * s]);
        out.vertices.push([cx + radius * c, y1, cz + radius * s]);
    }
    let bot_c = out.vertices.len() as u32;
    out.vertices.push([cx, y0, cz]);
    let top_c = out.vertices.len() as u32;
    out.vertices.push([cx, y1, cz]);
    for i in 0..segs {
        let j = (i + 1) % segs;
        let b0 = base + (2 * i) as u32;
        let t0 = b0 + 1;
        let b1 = base + (2 * j) as u32;
        let t1 = b1 + 1;
        out.triangles.push([b0, t1, b1]);
        out.colors.push(side_col);
        out.triangles.push([b0, t0, t1]);
        out.colors.push(side_col);
        out.triangles.push([top_c, t1, t0]);
        out.colors.push(cap_col);
        out.triangles.push([bot_c, b0, b1]);
        out.colors.push(shade(cap_col, 0.88));
    }
}

fn push_cylinder_x_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    r_neg: f32,
    r_pos: f32,
    length_x: f32,
    segs: usize,
    side_col: [u8; 3],
    cap_col: [u8; 3],
) {
    let segs = segs.max(10);
    let [cx, cy, cz] = center;
    let x0 = cx - length_x * 0.5;
    let x1 = cx + length_x * 0.5;
    let base = out.vertices.len() as u32;
    for i in 0..segs {
        let ang = TAU * (i as f32) / (segs as f32);
        let (s, c) = ang.sin_cos();
        out.vertices.push([x0, cy + r_neg * c, cz + r_neg * s]);
        out.vertices.push([x1, cy + r_pos * c, cz + r_pos * s]);
    }
    let neg_c = out.vertices.len() as u32;
    out.vertices.push([x0, cy, cz]);
    let pos_c = out.vertices.len() as u32;
    out.vertices.push([x1, cy, cz]);
    for i in 0..segs {
        let j = (i + 1) % segs;
        let b0 = base + (2 * i) as u32;
        let t0 = b0 + 1;
        let b1 = base + (2 * j) as u32;
        let t1 = b1 + 1;
        out.triangles.push([b0, t0, t1]);
        out.colors.push(side_col);
        out.triangles.push([b0, t1, b1]);
        out.colors.push(side_col);
        out.triangles.push([pos_c, t0, t1]);
        out.colors.push(cap_col);
        out.triangles.push([neg_c, b1, b0]);
        out.colors.push(shade(cap_col, 0.88));
    }
}

fn push_hollow_cylinder_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    r_bot: f32,
    r_top: f32,
    wall_t: f32,
    height: f32,
    segs: usize,
    outer_col: [u8; 3],
    inner_col: [u8; 3],
    rim_col: [u8; 3],
) {
    let segs = segs.max(12);
    let [cx, cy, cz] = center;
    let z0 = cz - height * 0.5;
    let z1 = cz + height * 0.5;
    let z_in_bot = z0 + wall_t.min(height * 0.22);
    let ri_bot = (r_bot - wall_t).max(0.01);
    let ri_top = (r_top - wall_t).max(0.01);

    let base = out.vertices.len() as u32;
    for i in 0..segs {
        let ang = TAU * (i as f32) / (segs as f32);
        let (s, c) = ang.sin_cos();
        out.vertices.push([cx + r_bot * c, cy + r_bot * s, z0]); // 0: outer bot
        out.vertices.push([cx + r_top * c, cy + r_top * s, z1]); // 1: outer top
        out.vertices.push([cx + ri_top * c, cy + ri_top * s, z1]); // 2: inner top
        out.vertices.push([cx + ri_bot * c, cy + ri_bot * s, z_in_bot]); // 3: inner bot
    }
    let out_bot_c = out.vertices.len() as u32;
    out.vertices.push([cx, cy, z0]);
    let in_bot_c = out.vertices.len() as u32;
    out.vertices.push([cx, cy, z_in_bot]);

    for i in 0..segs {
        let j = (i + 1) % segs;
        let a = base + (4 * i) as u32;
        let b = base + (4 * j) as u32;
        // Outer wall
        out.triangles.push([a, b, b + 1]);
        out.colors.push(outer_col);
        out.triangles.push([a, b + 1, a + 1]);
        out.colors.push(outer_col);
        // Top rim lip
        out.triangles.push([a + 1, b + 1, b + 2]);
        out.colors.push(rim_col);
        out.triangles.push([a + 1, b + 2, a + 2]);
        out.colors.push(rim_col);
        // Inner wall (inward-facing winding)
        out.triangles.push([a + 2, b + 2, b + 3]);
        out.colors.push(inner_col);
        out.triangles.push([a + 2, b + 3, a + 3]);
        out.colors.push(inner_col);
        // Interior floor (+Z)
        out.triangles.push([in_bot_c, a + 3, b + 3]);
        out.colors.push(shade(inner_col, 0.84));
        // Outer bottom (-Z)
        out.triangles.push([out_bot_c, b, a]);
        out.colors.push(shade(outer_col, 0.78));
    }
}

fn push_cylinder_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    r_bot: f32,
    r_top: f32,
    height: f32,
    segs: usize,
    side_col: [u8; 3],
    cap_col: [u8; 3],
) {
    let segs = segs.max(8);
    let [cx, cy, cz] = center;
    let z0 = cz - height * 0.5;
    let z1 = cz + height * 0.5;
    let base = out.vertices.len() as u32;
    for i in 0..segs {
        let ang = TAU * (i as f32) / (segs as f32);
        let (s, c) = ang.sin_cos();
        out.vertices.push([cx + r_bot * c, cy + r_bot * s, z0]);
        out.vertices.push([cx + r_top * c, cy + r_top * s, z1]);
    }
    let bot_c = out.vertices.len() as u32;
    out.vertices.push([cx, cy, z0]);
    let top_c = out.vertices.len() as u32;
    out.vertices.push([cx, cy, z1]);

    for i in 0..segs {
        let j = (i + 1) % segs;
        let b0 = base + (2 * i) as u32;
        let t0 = b0 + 1;
        let b1 = base + (2 * j) as u32;
        let t1 = b1 + 1;
        out.triangles.push([b0, b1, t1]);
        out.colors.push(side_col);
        out.triangles.push([b0, t1, t0]);
        out.colors.push(side_col);

        out.triangles.push([top_c, t0, t1]);
        out.colors.push(cap_col);
        out.triangles.push([bot_c, b1, b0]);
        out.colors.push(shade(cap_col, 0.85));
    }
}

fn push_sphere_to_mesh(
    out: &mut NexusEnvMesh,
    center: [f32; 3],
    rx: f32,
    ry: f32,
    rz: f32,
    rings: usize,
    sectors: usize,
    col: [u8; 3],
) {
    let rings = rings.max(6);
    let sectors = sectors.max(10);
    let [cx, cy, cz] = center;
    let base = out.vertices.len() as u32;
    for r in 0..=rings {
        let phi = std::f32::consts::PI * (r as f32) / (rings as f32);
        let (sp, cp) = phi.sin_cos();
        for s in 0..sectors {
            let th = TAU * (s as f32) / (sectors as f32);
            let (st, ct) = th.sin_cos();
            out.vertices
                .push([cx + rx * sp * ct, cy + ry * sp * st, cz + rz * cp]);
        }
    }
    for r in 0..rings {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = base + (r * sectors + s) as u32;
            let b = base + (r * sectors + s1) as u32;
            let c = base + ((r + 1) * sectors + s) as u32;
            let d = base + ((r + 1) * sectors + s1) as u32;
            if r > 0 {
                out.triangles.push([a, c, b]);
                out.colors.push(col);
            }
            if r + 1 < rings {
                out.triangles.push([b, c, d]);
                out.colors.push(col);
            }
        }
    }
}

fn push_capsule_x_to_mesh(
    out: &mut NexusEnvMesh,
    dims: [f32; 3],
    col: [u8; 3],
    band_col: [u8; 3],
) {
    let r = (dims[1].min(dims[2]) * 0.5).max(0.006);
    let half_seg = ((dims[0] * 0.5) - r).max(0.002);
    let segs = 16usize;
    let base = out.vertices.len() as u32;
    for i in 0..segs {
        let ang = TAU * (i as f32) / (segs as f32);
        let (s, c) = ang.sin_cos();
        out.vertices.push([-half_seg, r * c, r * s]);
        out.vertices.push([half_seg, r * c, r * s]);
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        let a0 = base + (2 * i) as u32;
        let b0 = a0 + 1;
        let a1 = base + (2 * j) as u32;
        let b1 = a1 + 1;
        out.triangles.push([a0, b0, b1]);
        out.colors.push(col);
        out.triangles.push([a0, b1, a1]);
        out.colors.push(col);
    }
    push_sphere_to_mesh(out, [-half_seg, 0.0, 0.0], r, r, r, 6, 14, col);
    push_sphere_to_mesh(out, [half_seg, 0.0, 0.0], r, r, r, 6, 14, band_col);
}

/// Generates a crisp, centered Z-up procedural 3D visual mesh for a TidyBot preset or shape.
pub fn generate_procedural_mesh(
    shape: NexusObjectShape,
    asset_id: Option<&str>,
    dims_m: [f64; 3],
    color_hex: Option<&str>,
) -> Option<NexusEnvMesh> {
    let dx = dims_m[0].max(0.01) as f32;
    let dy = dims_m[1].max(0.01) as f32;
    let dz = dims_m[2].max(0.01) as f32;
    let col = parse_rgb_hex(color_hex);
    let mut mesh = NexusEnvMesh::default();
    let aid = canonical_preset_id(asset_id.unwrap_or(""));

    match aid.as_str() {
        "water_bottle" => {
            let r = dx.min(dy) * 0.5;
            let body_h = dz * 0.66;
            let shoulder_h = dz * 0.16;
            let neck_h = dz * 0.10;
            let cap_h = dz * 0.08;
            let z_bot = -dz * 0.5;
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, z_bot + body_h * 0.5],
                r,
                r,
                body_h,
                20,
                col,
                shade(col, 0.85),
            );
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, z_bot + body_h + shoulder_h * 0.5],
                r,
                r * 0.42,
                shoulder_h,
                20,
                shade(col, 1.08),
                shade(col, 1.08),
            );
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, z_bot + body_h + shoulder_h + neck_h * 0.5],
                r * 0.40,
                r * 0.40,
                neck_h,
                16,
                [215, 226, 236],
                [215, 226, 236],
            );
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, z_bot + dz - cap_h * 0.5],
                r * 0.44,
                r * 0.44,
                cap_h,
                16,
                shade(col, 0.72),
                shade(col, 0.80),
            );
            return Some(mesh);
        }
        "soda_can" | "snack_tin" => {
            let r = dx.min(dy) * 0.5;
            let rim_h = (dz * 0.08).clamp(0.004, 0.010);
            let body_h = (dz - 2.0 * rim_h).max(0.01);
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, 0.0],
                r,
                r,
                body_h,
                22,
                col,
                [208, 214, 222],
            );
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, dz * 0.5 - rim_h * 0.5],
                r * 0.94,
                r * 0.88,
                rim_h,
                22,
                [212, 218, 226],
                [192, 198, 208],
            );
            push_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, -dz * 0.5 + rim_h * 0.5],
                r * 0.88,
                r * 0.94,
                rim_h,
                22,
                [198, 204, 212],
                [175, 182, 192],
            );
            return Some(mesh);
        }
        "ceramic_mug" => {
            let r = dx.min(dy) * 0.44;
            push_cylinder_to_mesh(&mut mesh, [0.0, 0.0, 0.0], r, r * 1.04, dz, 20, col, shade(col, 0.78));
            // Compact D-handle along +X
            let hx = r * 1.15;
            let t = (r * 0.24).max(0.005);
            push_box_to_mesh(&mut mesh, [hx, 0.0, dz * 0.22], [r * 0.45, t, t], shade(col, 0.92));
            push_box_to_mesh(&mut mesh, [hx, 0.0, -dz * 0.22], [r * 0.45, t, t], shade(col, 0.92));
            push_box_to_mesh(&mut mesh, [hx + r * 0.20, 0.0, 0.0], [t, t, dz * 0.52], shade(col, 0.92));
            return Some(mesh);
        }
        "bowl" => {
            let r = dx.min(dy) * 0.5;
            push_cylinder_to_mesh(&mut mesh, [0.0, 0.0, 0.0], r * 0.62, r, dz, 22, col, shade(col, 0.82));
            return Some(mesh);
        }
        "hardcover_book" => {
            let cov = (dz * 0.14).clamp(0.0028, 0.007);
            let page_h = (dz - 2.0 * cov).max(0.005);
            let spine_col = shade(col, 0.76);
            let inset_col = shade(col, 0.88);
            let gold_col = [222, 184, 76];
            let page_col = [245, 238, 220];
            let page_groove = [224, 214, 192];
            let ribbon_col = [198, 36, 48];
            let spine_r = dz * 0.49;
            let body_x = (dx - spine_r).max(dx * 0.65);
            let body_cx = spine_r * 0.5;
            // Bottom & top overhanging hardcover boards
            push_box_to_mesh(&mut mesh, [body_cx, 0.0, -dz * 0.5 + cov * 0.5], [body_x, dy, cov], col);
            push_box_to_mesh(&mut mesh, [body_cx, 0.0, dz * 0.5 - cov * 0.5], [body_x, dy, cov], col);
            // Rounded spine along -X
            push_cylinder_y_to_mesh(
                &mut mesh,
                [-dx * 0.5 + spine_r, 0.0, 0.0],
                spine_r,
                dy,
                16,
                spine_col,
                spine_col,
            );
            // Raised horizontal spine ribs & gold foil spine title bands
            for &ry in &[-0.34f32, 0.0, 0.34] {
                push_cylinder_y_to_mesh(
                    &mut mesh,
                    [-dx * 0.5 + spine_r, ry * dy, 0.0],
                    spine_r * 1.07,
                    dy * 0.032,
                    14,
                    gold_col,
                    gold_col,
                );
            }
            // Recessed warm cream paper page block with subtle horizontal page-edge band
            let page_w = (body_x - cov * 1.1).max(0.01);
            let page_d = dy * 0.93;
            let page_cx = body_cx - cov * 0.25;
            push_box_to_mesh(&mut mesh, [page_cx, 0.0, 0.0], [page_w, page_d, page_h], page_col);
            push_box_to_mesh(
                &mut mesh,
                [page_cx + 0.0005, 0.0, 0.0],
                [page_w + 0.0006, page_d + 0.0006, page_h * 0.14],
                page_groove,
            );
            // Embossed front-cover inset frame & gold foil title badge on +Z
            let top_z = dz * 0.5 + 0.0007;
            push_box_to_mesh(
                &mut mesh,
                [body_cx + dx * 0.02, 0.0, top_z - 0.0002],
                [body_x * 0.78, dy * 0.80, 0.0008],
                inset_col,
            );
            push_box_to_mesh(
                &mut mesh,
                [body_cx + dx * 0.02, dy * 0.16, top_z + 0.0004],
                [body_x * 0.54, dy * 0.16, 0.0012],
                gold_col,
            );
            push_box_to_mesh(
                &mut mesh,
                [body_cx + dx * 0.02, -dy * 0.04, top_z + 0.0004],
                [body_x * 0.36, dy * 0.055, 0.0012],
                gold_col,
            );
            // Crimson silk bookmark ribbon peeking from bottom (-Y) page edge
            push_box_to_mesh(
                &mut mesh,
                [body_cx + dx * 0.06, -dy * 0.515, -dz * 0.04],
                [dx * 0.075, dy * 0.09, dz * 0.10],
                ribbon_col,
            );
            return Some(mesh);
        }
        "teddy_bear" => {
            let fur = col;
            let cream = blend_rgb(col, [244, 224, 196], 0.68);
            let eye_nose = [24, 20, 22];
            let bow_col = [208, 42, 56];
            // Seated plump torso + soft cream belly oval
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [-0.04 * dx, 0.0, -0.15 * dz],
                [0.29 * dx, 0.31 * dy, 0.27 * dz],
                0.0,
                0.08,
                0.0,
                12,
                20,
                fur,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.14 * dx, 0.0, -0.15 * dz],
                [0.14 * dx, 0.20 * dy, 0.19 * dz],
                0.0,
                0.05,
                0.0,
                10,
                16,
                cream,
            );
            // Round teddy head
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.01 * dx, 0.0, 0.22 * dz],
                [0.25 * dx, 0.27 * dy, 0.22 * dz],
                0.0,
                0.0,
                0.0,
                12,
                20,
                fur,
            );
            // Two rounded plush ears + cream inner ear pads
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [-0.01 * dx, side * 0.21 * dy, 0.40 * dz],
                    [0.085 * dx, 0.105 * dy, 0.095 * dz],
                    0.0,
                    0.0,
                    0.0,
                    9,
                    14,
                    fur,
                );
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.045 * dx, side * 0.21 * dy, 0.40 * dz],
                    [0.048 * dx, 0.064 * dy, 0.058 * dz],
                    0.0,
                    0.0,
                    0.0,
                    8,
                    12,
                    cream,
                );
            }
            // Cream muzzle + glossy dark button nose + glossy dark bead eyes
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.22 * dx, 0.0, 0.18 * dz],
                [0.105 * dx, 0.115 * dy, 0.086 * dz],
                0.0,
                0.0,
                0.0,
                10,
                16,
                cream,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.31 * dx, 0.0, 0.21 * dz],
                [0.036 * dx, 0.046 * dy, 0.032 * dz],
                0.0,
                0.0,
                0.0,
                8,
                12,
                eye_nose,
            );
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.21 * dx, side * 0.105 * dy, 0.275 * dz],
                    [0.032 * dx, 0.033 * dy, 0.033 * dz],
                    0.0,
                    0.0,
                    0.0,
                    8,
                    12,
                    eye_nose,
                );
            }
            // Outstretched stubby plush arms
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.05 * dx, side * 0.34 * dy, -0.04 * dz],
                    [0.11 * dx, 0.19 * dy, 0.105 * dz],
                    side * -0.35,
                    0.12,
                    side * -0.28,
                    9,
                    14,
                    fur,
                );
            }
            // Seated forward plush legs + cream paw pads
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.21 * dx, side * 0.21 * dy, -0.36 * dz],
                    [0.22 * dx, 0.13 * dy, 0.125 * dz],
                    0.0,
                    0.0,
                    side * 0.24,
                    10,
                    16,
                    fur,
                );
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.40 * dx, side * 0.25 * dy, -0.36 * dz],
                    [0.048 * dx, 0.095 * dy, 0.095 * dz],
                    0.0,
                    0.0,
                    side * 0.24,
                    8,
                    14,
                    cream,
                );
            }
            // Crimson satin bow tie at neck
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.18 * dx, 0.0, 0.03 * dz],
                [0.042 * dx, 0.044 * dy, 0.036 * dz],
                0.0,
                0.0,
                0.0,
                7,
                10,
                bow_col,
            );
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.17 * dx, side * 0.095 * dy, 0.03 * dz],
                    [0.032 * dx, 0.075 * dy, 0.052 * dz],
                    side * 0.22,
                    0.0,
                    side * -0.25,
                    7,
                    10,
                    bow_col,
                );
            }
            return Some(mesh);
        }
        "plush_dog" => {
            let fur = col;
            // Subtle plush shading keeps the head+neck+torso+paws a single connected RGB blob
            // (eliminating dark collar cuts that split PCA into separate head/body fragments!).
            let cream = blend_rgb(col, [246, 232, 208], 0.16);
            let ear_col = shade(col, 0.92);
            let eye_nose = [24, 20, 22];
            let collar_col = shade(col, 0.95);
            let tag_col = shade(col, 1.08);
            // Elongated lying/sitting plush body + continuous plush neck + lighter chest
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [-0.08 * dx, 0.0, -0.15 * dz],
                [0.30 * dx, 0.29 * dy, 0.24 * dz],
                0.0,
                0.0,
                0.0,
                12,
                20,
                fur,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.08 * dx, 0.0, 0.02 * dz],
                [0.24 * dx, 0.26 * dy, 0.22 * dz],
                0.0,
                0.0,
                0.0,
                10,
                18,
                fur,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.11 * dx, 0.0, -0.18 * dz],
                [0.16 * dx, 0.21 * dy, 0.18 * dz],
                0.0,
                0.0,
                0.0,
                10,
                16,
                cream,
            );
            // Puppy head + cream snout + glossy nose & eyes
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.20 * dx, 0.0, 0.21 * dz],
                [0.20 * dx, 0.27 * dy, 0.24 * dz],
                0.0,
                0.0,
                0.0,
                12,
                20,
                fur,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.37 * dx, 0.0, 0.15 * dz],
                [0.12 * dx, 0.15 * dy, 0.11 * dz],
                0.0,
                0.0,
                0.0,
                10,
                16,
                cream,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.47 * dx, 0.0, 0.19 * dz],
                [0.036 * dx, 0.056 * dy, 0.042 * dz],
                0.0,
                0.0,
                0.0,
                8,
                12,
                eye_nose,
            );
            for &side in &[-1.0f32, 1.0] {
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.34 * dx, side * 0.125 * dy, 0.285 * dz],
                    [0.028 * dx, 0.036 * dy, 0.036 * dz],
                    0.0,
                    0.0,
                    0.0,
                    8,
                    12,
                    eye_nose,
                );
                // Long floppy drooping puppy ears
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.16 * dx, side * 0.29 * dy, 0.14 * dz],
                    [0.088 * dx, 0.078 * dy, 0.22 * dz],
                    side * 0.22,
                    0.18,
                    0.0,
                    10,
                    14,
                    ear_col,
                );
                // Front stretched plush paws + cream tips
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.24 * dx, side * 0.21 * dy, -0.37 * dz],
                    [0.15 * dx, 0.115 * dy, 0.105 * dz],
                    0.0,
                    0.0,
                    side * 0.12,
                    9,
                    14,
                    fur,
                );
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [0.35 * dx, side * 0.22 * dy, -0.39 * dz],
                    [0.065 * dx, 0.092 * dy, 0.085 * dz],
                    0.0,
                    0.0,
                    side * 0.12,
                    8,
                    12,
                    cream,
                );
                // Back tucked haunches
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [-0.27 * dx, side * 0.24 * dy, -0.35 * dz],
                    [0.135 * dx, 0.125 * dy, 0.125 * dz],
                    0.0,
                    0.0,
                    side * -0.15,
                    9,
                    14,
                    fur,
                );
            }
            // Perky upturned plush tail
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [-0.38 * dx, 0.0, 0.03 * dz],
                [0.068 * dx, 0.082 * dy, 0.175 * dz],
                0.0,
                -0.68,
                0.0,
                8,
                12,
                ear_col,
            );
            // Red collar + tiny gold charm tag
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.14 * dx, 0.0, 0.01 * dz],
                [0.105 * dx, 0.22 * dy, 0.055 * dz],
                0.0,
                0.28,
                0.0,
                8,
                16,
                collar_col,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.24 * dx, 0.0, -0.05 * dz],
                [0.025 * dx, 0.045 * dy, 0.045 * dz],
                0.0,
                0.0,
                0.0,
                7,
                10,
                tag_col,
            );
            return Some(mesh);
        }
        "sneaker" => {
            let sole_h = dz * 0.26;
            push_box_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.5 + sole_h * 0.5], [dx, dy, sole_h], [238, 240, 244]);
            push_box_to_mesh(&mut mesh, [-dx * 0.16, 0.0, sole_h * 0.35], [dx * 0.64, dy * 0.92, dz * 0.72], col);
            push_box_to_mesh(&mut mesh, [dx * 0.26, 0.0, -dz * 0.12], [dx * 0.44, dy * 0.86, dz * 0.42], shade(col, 1.06));
            return Some(mesh);
        }
        "apple" => {
            let r = dx.min(dy).min(dz) * 0.48;
            push_sphere_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.04], r, r, r * 0.92, 10, 18, col);
            push_cylinder_to_mesh(&mut mesh, [0.0, 0.0, r * 0.96], r * 0.09, r * 0.07, r * 0.35, 8, [110, 74, 42], [110, 74, 42]);
            // Tiny green apple leaf
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [r * 0.24, 0.0, r * 0.98],
                [r * 0.24, r * 0.11, r * 0.04],
                0.0,
                -0.35,
                0.25,
                6,
                10,
                [56, 168, 66],
            );
            return Some(mesh);
        }
        "rubiks_cube" => {
            let core_col = [24, 26, 30];
            push_box_to_mesh(&mut mesh, [0.0, 0.0, 0.0], [dx * 0.94, dy * 0.94, dz * 0.94], core_col);
            // Keep 7 of 9 tiles per face in the primary target color (`col`) with crisp iconic
            // Rubik's accent tiles at the center & corner so overhead RGB color tracking stays
            // locked regardless of which face lands upright after tumbling or lifting!
            let accent_cols = [
                [244, 246, 250], // +Z accent white
                [244, 212, 36],  // -Z accent yellow
                [244, 246, 250], // +X accent white
                [244, 212, 36],  // -X accent yellow
                [34, 182, 74],   // +Y accent green
                [242, 126, 28],  // -Y accent orange
            ];
            let step_x = dx * 0.295;
            let step_y = dy * 0.295;
            let step_z = dz * 0.295;
            let tw_x = dx * 0.252;
            let tw_y = dy * 0.252;
            let tw_z = dz * 0.252;
            let thick = dx.min(dy).min(dz) * 0.045;
            for i in -1..=1 {
                for j in -1..=1 {
                    let fi = i as f32;
                    let fj = j as f32;
                    let is_accent = i == 0 && j == 0;
                    let tile_col = |face_idx: usize| -> [u8; 3] {
                        if is_accent { accent_cols[face_idx] } else { col }
                    };
                    // +Z / -Z
                    push_box_to_mesh(&mut mesh, [fi * step_x, fj * step_y, dz * 0.48], [tw_x, tw_y, thick], tile_col(0));
                    push_box_to_mesh(&mut mesh, [fi * step_x, fj * step_y, -dz * 0.48], [tw_x, tw_y, thick], tile_col(1));
                    // +X / -X
                    push_box_to_mesh(&mut mesh, [dx * 0.48, fi * step_y, fj * step_z], [thick, tw_y, tw_z], tile_col(2));
                    push_box_to_mesh(&mut mesh, [-dx * 0.48, fi * step_y, fj * step_z], [thick, tw_y, tw_z], tile_col(3));
                    // +Y / -Y
                    push_box_to_mesh(&mut mesh, [fi * step_x, dy * 0.48, fj * step_z], [tw_x, thick, tw_z], tile_col(4));
                    push_box_to_mesh(&mut mesh, [fi * step_x, -dy * 0.48, fj * step_z], [tw_x, thick, tw_z], tile_col(5));
                }
            }
            return Some(mesh);
        }
        "toy_car" => {
            let glass_col = [156, 206, 236];
            let tire_col = [26, 28, 32];
            let hub_col = [208, 214, 224];
            let head_col = [248, 230, 120];
            let tail_col = [218, 42, 46];
            let wheel_r = (dz * 0.28).min(dx * 0.15);
            let wheel_w = dy * 0.16;
            let body_z = -dz * 0.5 + wheel_r * 0.85 + dz * 0.24;
            // Lower sculpted chassis + hood (vivid primary body color)
            push_box_to_mesh(&mut mesh, [0.0, 0.0, body_z], [dx * 0.96, dy * 0.90, dz * 0.38], col);
            // Solid primary-color cabin roof cap so overhead RGB camera always locks cleanly!
            push_box_to_mesh(&mut mesh, [-dx * 0.04, 0.0, body_z + dz * 0.33], [dx * 0.54, dy * 0.80, dz * 0.32], col);
            // Slim recessed side & front/rear window bands below roof cap (never obscuring top roof)
            push_box_to_mesh(&mut mesh, [-dx * 0.04, 0.0, body_z + dz * 0.27], [dx * 0.555, dy * 0.62, dz * 0.14], glass_col);
            push_box_to_mesh(&mut mesh, [-dx * 0.04, 0.0, body_z + dz * 0.27], [dx * 0.38, dy * 0.815, dz * 0.13], glass_col);
            // Bumpers
            push_box_to_mesh(&mut mesh, [dx * 0.48, 0.0, body_z - dz * 0.10], [dx * 0.05, dy * 0.88, dz * 0.12], [60, 64, 72]);
            push_box_to_mesh(&mut mesh, [-dx * 0.48, 0.0, body_z - dz * 0.10], [dx * 0.05, dy * 0.88, dz * 0.12], [60, 64, 72]);
            // Headlights (+X) & Taillights (-X)
            for &side in &[-1.0f32, 1.0] {
                push_box_to_mesh(&mut mesh, [dx * 0.485, side * dy * 0.28, body_z + dz * 0.04], [dx * 0.03, dy * 0.18, dz * 0.10], head_col);
                push_box_to_mesh(&mut mesh, [-dx * 0.485, side * dy * 0.28, body_z + dz * 0.04], [dx * 0.03, dy * 0.18, dz * 0.10], tail_col);
            }
            // 4 rubber wheels + metallic silver hubcaps
            let wz = -dz * 0.5 + wheel_r;
            for &wx in &[-dx * 0.29, dx * 0.29] {
                for &side in &[-1.0f32, 1.0] {
                    let wy = side * (dy * 0.5 - wheel_w * 0.5);
                    push_cylinder_y_to_mesh(&mut mesh, [wx, wy, wz], wheel_r, wheel_w, 16, tire_col, tire_col);
                    push_cylinder_y_to_mesh(&mut mesh, [wx, wy + side * wheel_w * 0.06, wz], wheel_r * 0.52, wheel_w * 0.96, 12, hub_col, hub_col);
                }
            }
            return Some(mesh);
        }
        "wrench" => {
            let steel = [194, 202, 212];
            let steel_dk = [156, 164, 176];
            // Steel beam shaft
            push_box_to_mesh(&mut mesh, [0.0, 0.0, 0.0], [dx * 0.72, dy * 0.30, dz * 0.58], steel);
            // Symmetric colored insulated grip coating across the full central shaft so RGB
            // centroid aligns with CoM and wrist camera retains strong color lock during carry.
            push_box_to_mesh(&mut mesh, [0.0, 0.0, 0.0], [dx * 0.68, dy * 0.48, dz * 0.96], col);
            // Open C-jaw head on +X
            push_box_to_mesh(&mut mesh, [dx * 0.34, 0.0, 0.0], [dx * 0.16, dy * 0.88, dz * 0.72], steel);
            push_box_to_mesh(&mut mesh, [dx * 0.44, dy * 0.30, 0.0], [dx * 0.12, dy * 0.26, dz * 0.70], steel);
            push_box_to_mesh(&mut mesh, [dx * 0.44, -dy * 0.30, 0.0], [dx * 0.12, dy * 0.26, dz * 0.70], steel);
            // Closed box-end ring head on -X
            push_cylinder_to_mesh(&mut mesh, [-dx * 0.40, 0.0, 0.0], dy * 0.42, dy * 0.42, dz * 0.76, 14, steel, steel);
            push_cylinder_to_mesh(&mut mesh, [-dx * 0.40, 0.0, 0.0], dy * 0.21, dy * 0.21, dz * 0.84, 10, steel_dk, [44, 48, 56]);
            return Some(mesh);
        }
        "hammer" => {
            let steel = [184, 192, 204];
            let hr = (dz * 0.40).min(dy * 0.18);
            // Colored fiberglass/rubber handle spanning the main shaft symmetrically around CoM
            // (eliminates -28 mm color centroid offset and keeps strong wrist-camera carry lock!)
            push_cylinder_x_to_mesh(&mut mesh, [-dx * 0.05, 0.0, 0.0], hr * 1.12, hr * 1.06, dx * 0.80, 14, col, shade(col, 0.82));
            push_box_to_mesh(&mut mesh, [dx * 0.28, 0.0, 0.0], [dx * 0.12, dy * 0.32, dz * 0.88], shade(col, 0.90));
            // Steel head collar + striking poll (+Y) + curved claw (-Y)
            let hx = dx * 0.38;
            push_box_to_mesh(&mut mesh, [hx, 0.0, 0.0], [dx * 0.16, dy * 0.36, dz * 0.96], steel);
            push_cylinder_y_to_mesh(&mut mesh, [hx, dy * 0.28, 0.0], dz * 0.46, dy * 0.36, 16, steel, [212, 218, 226]);
            // Split claw prongs toward -Y
            push_box_to_mesh(&mut mesh, [hx - dx * 0.03, -dy * 0.32, dz * 0.18], [dx * 0.12, dy * 0.32, dz * 0.24], shade(steel, 0.88));
            push_box_to_mesh(&mut mesh, [hx - dx * 0.03, -dy * 0.32, -dz * 0.18], [dx * 0.12, dy * 0.32, dz * 0.24], shade(steel, 0.88));
            return Some(mesh);
        }
        "marker_pen" => {
            let r = dy.min(dz) * 0.48;
            let band_col = [242, 244, 248];
            let nib_col = [28, 30, 36];
            // Vivid primary-colored barrel + crisp centered white label band + cap + pocket clip + nib
            // so onboard RGB centroid sits within <2 mm of the physical pen center!
            push_cylinder_x_to_mesh(&mut mesh, [-dx * 0.04, 0.0, 0.0], r * 0.98, r * 1.02, dx * 0.84, 16, col, col);
            push_cylinder_x_to_mesh(&mut mesh, [-dx * 0.06, 0.0, 0.0], r * 1.04, r * 1.04, dx * 0.14, 16, band_col, band_col);
            push_cylinder_x_to_mesh(&mut mesh, [dx * 0.30, 0.0, 0.0], r * 1.08, r * 1.04, dx * 0.26, 16, shade(col, 0.92), shade(col, 0.92));
            push_box_to_mesh(&mut mesh, [dx * 0.24, 0.0, r * 1.15], [dx * 0.26, r * 0.34, r * 0.28], shade(col, 0.80));
            push_cylinder_x_to_mesh(&mut mesh, [dx * 0.46, 0.0, 0.0], r * 0.55, r * 0.18, dx * 0.08, 12, nib_col, nib_col);
            return Some(mesh);
        }
        "chips_bag" => {
            let foil = [218, 224, 232];
            let emblem = [246, 212, 76];
            let stripe = [220, 52, 46];
            // Puffed pillow pouch
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.0, 0.0, 0.0],
                [dx * 0.42, dy * 0.48, dz * 0.48],
                0.0,
                0.0,
                0.0,
                12,
                20,
                col,
            );
            // Crimped metallic foil end seals along ±X
            push_box_to_mesh(&mut mesh, [dx * 0.45, 0.0, 0.0], [dx * 0.10, dy * 0.94, dz * 0.16], foil);
            push_box_to_mesh(&mut mesh, [-dx * 0.45, 0.0, 0.0], [dx * 0.10, dy * 0.94, dz * 0.16], foil);
            // Front label emblem & flavor band on +Z
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [0.0, 0.0, dz * 0.36],
                [dx * 0.22, dy * 0.26, dz * 0.14],
                0.0,
                0.0,
                0.0,
                8,
                14,
                emblem,
            );
            push_box_to_mesh(&mut mesh, [-dx * 0.22, 0.0, dz * 0.34], [dx * 0.10, dy * 0.68, dz * 0.10], stripe);
            return Some(mesh);
        }
        "snack_bar" => {
            let foil = [216, 222, 230];
            let choc = [108, 60, 32];
            let cream = [246, 242, 232];
            push_box_to_mesh(&mut mesh, [0.0, 0.0, 0.0], [dx * 0.78, dy * 0.92, dz * 0.92], col);
            push_box_to_mesh(&mut mesh, [dx * 0.45, 0.0, 0.0], [dx * 0.10, dy * 0.96, dz * 0.26], foil);
            push_box_to_mesh(&mut mesh, [-dx * 0.45, 0.0, 0.0], [dx * 0.10, dy * 0.96, dz * 0.26], foil);
            push_box_to_mesh(&mut mesh, [0.0, 0.0, dz * 0.47], [dx * 0.48, dy * 0.54, dz * 0.08], choc);
            push_box_to_mesh(&mut mesh, [0.0, 0.0, dz * 0.50], [dx * 0.32, dy * 0.18, dz * 0.05], cream);
            return Some(mesh);
        }
        "plastic_fork" => {
            let hi = shade(col, 1.08);
            // Slender handle
            push_box_to_mesh(&mut mesh, [-dx * 0.18, 0.0, 0.0], [dx * 0.62, dy * 0.28, dz * 0.65], col);
            // Tapered shoulder
            push_box_to_mesh(&mut mesh, [dx * 0.16, 0.0, 0.0], [dx * 0.14, dy * 0.88, dz * 0.65], hi);
            // 4 crisp distinct fork tines
            for &ty in &[-0.36f32, -0.12, 0.12, 0.36] {
                push_box_to_mesh(&mut mesh, [dx * 0.36, ty * dy, dz * 0.10], [dx * 0.28, dy * 0.13, dz * 0.50], hi);
            }
            return Some(mesh);
        }
        "tote_bag" | "plastic_bag" => {
            let is_plastic = aid == "plastic_bag";
            let inner_col = shade(col, 0.54);
            let accent = if is_plastic {
                blend_rgb(col, [246, 248, 252], 0.42)
            } else {
                blend_rgb(col, [244, 238, 224], 0.66)
            };
            let handle_col = shade(col, 0.84);
            let body_h = dz * 0.66;
            let body_z = -dz * 0.5 + body_h * 0.5;
            // Main open-top bag body (4 thin walls + recessed dark interior floor)
            let wt = (dy * 0.16).clamp(0.010, 0.022);
            push_box_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.5 + wt * 0.5], [dx, dy, wt], inner_col);
            push_box_to_mesh(&mut mesh, [0.0, (dy - wt) * 0.5, body_z], [dx, wt, body_h], col);
            push_box_to_mesh(&mut mesh, [0.0, -(dy - wt) * 0.5, body_z], [dx, wt, body_h], col);
            push_box_to_mesh(&mut mesh, [(dx - wt) * 0.5, 0.0, body_z], [wt, dy - wt, body_h], shade(col, 0.92));
            push_box_to_mesh(&mut mesh, [-(dx - wt) * 0.5, 0.0, body_z], [wt, dy - wt, body_h], shade(col, 0.92));
            // Front pocket / translucent emblem panel
            push_box_to_mesh(&mut mesh, [0.0, dy * 0.5 + 0.002, body_z - body_h * 0.05], [dx * 0.56, 0.005, body_h * 0.48], accent);
            push_box_to_mesh(&mut mesh, [0.0, -dy * 0.5 - 0.002, body_z - body_h * 0.05], [dx * 0.56, 0.005, body_h * 0.48], accent);
            // Two loop carry handles rising on +Z
            let h_top = dz * 0.5 - wt * 0.5;
            let h_mid = body_z + body_h * 0.5 + dz * 0.16;
            let h_h = dz * 0.34;
            for &side in &[-1.0f32, 1.0] {
                let hy = side * (dy * 0.42);
                push_box_to_mesh(&mut mesh, [-dx * 0.24, hy, h_mid], [dx * 0.075, wt * 0.9, h_h], handle_col);
                push_box_to_mesh(&mut mesh, [dx * 0.24, hy, h_mid], [dx * 0.075, wt * 0.9, h_h], handle_col);
                push_box_to_mesh(&mut mesh, [0.0, hy, h_top], [dx * 0.55, wt * 0.9, dz * 0.06], handle_col);
            }
            return Some(mesh);
        }
        "baseball_cap" => {
            let brim_col = shade(col, 0.84);
            let under_col = [42, 44, 52];
            let patch_col = [244, 240, 228];
            let btn_col = shade(col, 0.62);
            // Rounded crown dome shifted slightly back (-X)
            let crown_r_x = dx * 0.37;
            let crown_r_y = dy * 0.47;
            let crown_r_z = dz * 0.72;
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [-dx * 0.12, 0.0, -dz * 0.18],
                [crown_r_x, crown_r_y, crown_r_z],
                0.0,
                0.0,
                0.0,
                12,
                22,
                col,
            );
            // Top crown button
            push_sphere_to_mesh(&mut mesh, [-dx * 0.12, 0.0, dz * 0.48], dx * 0.04, dy * 0.05, dz * 0.05, 6, 10, btn_col);
            // Curved front visor brim along +X + dark underside
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [dx * 0.23, 0.0, -dz * 0.35],
                [dx * 0.27, dy * 0.41, dz * 0.08],
                0.0,
                0.10,
                0.0,
                8,
                18,
                brim_col,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [dx * 0.23, 0.0, -dz * 0.40],
                [dx * 0.25, dy * 0.38, dz * 0.04],
                0.0,
                0.10,
                0.0,
                6,
                14,
                under_col,
            );
            // Front embroidered logo patch
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [dx * 0.21, 0.0, dz * 0.08],
                [dx * 0.05, dy * 0.14, dz * 0.15],
                0.0,
                -0.28,
                0.0,
                7,
                12,
                patch_col,
            );
            return Some(mesh);
        }
        "rubber_gloves" => {
            let cuff_col = shade(col, 0.85);
            // Pair of household rubber cleaning gloves lying side by side
            for &side in &[-1.0f32, 1.0] {
                let yc = side * dy * 0.25;
                // Wide rolled cuff (-X)
                push_box_to_mesh(&mut mesh, [-dx * 0.32, yc, 0.0], [dx * 0.34, dy * 0.34, dz * 0.82], cuff_col);
                // Palm
                push_box_to_mesh(&mut mesh, [0.0, yc, 0.0], [dx * 0.32, dy * 0.36, dz * 0.86], col);
                // 4 fingers extending along +X
                for (fi, &fy) in [-0.13f32, -0.045, 0.045, 0.13].iter().enumerate() {
                    let fl = if fi == 1 || fi == 2 { dx * 0.34 } else { dx * 0.28 };
                    push_box_to_mesh(&mut mesh, [dx * 0.16 + fl * 0.5, yc + fy * dy, 0.0], [fl, dy * 0.072, dz * 0.72], col);
                }
                // Angled thumb pointing inward
                push_rot_ellipsoid_to_mesh(
                    &mut mesh,
                    [dx * 0.12, yc - side * dy * 0.21, 0.0],
                    [dx * 0.13, dy * 0.052, dz * 0.38],
                    0.0,
                    0.0,
                    -side * 0.65,
                    6,
                    10,
                    col,
                );
            }
            return Some(mesh);
        }
        "trash_can" => {
            let r_top = dx.min(dy) * 0.49;
            let r_bot = r_top * 0.78;
            let wt = (r_top * 0.09).clamp(0.012, 0.024);
            let inner_col = shade(col, 0.58);
            let rim_col = [208, 214, 224];
            push_hollow_cylinder_to_mesh(
                &mut mesh,
                [0.0, 0.0, 0.0],
                r_bot,
                r_top,
                wt,
                dz,
                22,
                col,
                inner_col,
                rim_col,
            );
            return Some(mesh);
        }
        "coffee_table" => {
            let top_t = (dz * 0.10).clamp(0.025, 0.05);
            let apron_h = (dz * 0.11).clamp(0.03, 0.055);
            let leg_h = (dz - top_t).max(0.05);
            let leg_w = (dx.min(dy) * 0.09).clamp(0.036, 0.062);
            let lx = (dx * 0.5 - leg_w * 0.85).max(0.04);
            let ly = (dy * 0.5 - leg_w * 0.85).max(0.04);
            let apron_col = shade(col, 0.84);
            let leg_col = shade(col, 0.88);
            let glide_col = [42, 38, 36];
            // Tabletop
            push_box_to_mesh(&mut mesh, [0.0, 0.0, dz * 0.5 - top_t * 0.5], [dx, dy, top_t], col);
            // Recessed under-apron frame
            push_box_to_mesh(&mut mesh, [0.0, 0.0, dz * 0.5 - top_t - apron_h * 0.5], [dx * 0.90, dy * 0.88, apron_h], apron_col);
            // 4 legs + dark floor glides
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    push_box_to_mesh(&mut mesh, [sx * lx, sy * ly, -dz * 0.5 + leg_h * 0.5], [leg_w, leg_w, leg_h], leg_col);
                    push_box_to_mesh(&mut mesh, [sx * lx, sy * ly, -dz * 0.5 + 0.008], [leg_w * 1.04, leg_w * 1.04, 0.016], glide_col);
                }
            }
            return Some(mesh);
        }
        "sofa" => {
            // Canonical frame: backrest along -Y, open seat facing +Y.
            let leg_h = (dz * 0.11).clamp(0.05, 0.10);
            let seat_top = -dz * 0.5 + dz * 0.52;
            let deck_h = (dz * 0.22).max(0.08);
            let cush_h = (dz * 0.19).max(0.07);
            let back_t = (dy * 0.24).clamp(0.10, 0.20);
            let arm_w = (dx * 0.10).clamp(0.09, 0.18);
            let arm_h = dz * 0.64;
            let inner_w = (dx - 2.0 * arm_w).max(0.20);
            let seat_d = (dy - back_t).max(0.20);
            let wood = [96, 68, 44];
            let deck_col = shade(col, 0.80);
            let arm_col = shade(col, 0.88);
            let back_col = shade(col, 1.06);
            let pillow_a = [172, 144, 122];
            let pillow_b = [138, 148, 158];
            // 4 solid wood sofa feet
            let fx = dx * 0.5 - arm_w * 0.6;
            let fy = dy * 0.5 - 0.07;
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    push_box_to_mesh(&mut mesh, [sx * fx, sy * fy, -dz * 0.5 + leg_h * 0.5], [0.055, 0.055, leg_h], wood);
                }
            }
            // Lower upholstered base deck
            push_box_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.5 + leg_h + deck_h * 0.5], [dx, dy, deck_h], deck_col);
            // 3 plush seat cushions with slight gap creases
            let cw = inner_w / 3.0;
            for ci in 0..3 {
                let cx = -inner_w * 0.5 + (ci as f32 + 0.5) * cw;
                push_box_to_mesh(&mut mesh, [cx, back_t * 0.5, seat_top - cush_h * 0.5], [cw * 0.96, seat_d * 0.96, cush_h], col);
            }
            // Outer backrest frame + 3 plush backrest cushions along -Y
            let back_h = dz - leg_h;
            push_box_to_mesh(&mut mesh, [0.0, -(dy - back_t * 0.55) * 0.5, -dz * 0.5 + leg_h + back_h * 0.5], [dx, back_t * 0.55, back_h], deck_col);
            let bc_h = (dz * 0.46).max(0.16);
            for ci in 0..3 {
                let cx = -inner_w * 0.5 + (ci as f32 + 0.5) * cw;
                push_box_to_mesh(&mut mesh, [cx, -(dy * 0.5 - back_t * 0.85), dz * 0.5 - bc_h * 0.5], [cw * 0.94, back_t * 0.62, bc_h], back_col);
            }
            // Left & right padded armrests
            for &side in &[-1.0f32, 1.0] {
                push_box_to_mesh(&mut mesh, [side * (dx - arm_w) * 0.5, back_t * 0.2, -dz * 0.5 + leg_h + arm_h * 0.5], [arm_w, dy * 0.96, arm_h], arm_col);
            }
            // 2 decorative accent throw pillows tucked into sofa corners
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [-inner_w * 0.36, -(dy * 0.5 - back_t * 1.35), seat_top + dz * 0.14],
                [dx * 0.085, dy * 0.14, dz * 0.14],
                0.0,
                0.0,
                0.35,
                8,
                14,
                pillow_a,
            );
            push_rot_ellipsoid_to_mesh(
                &mut mesh,
                [inner_w * 0.36, -(dy * 0.5 - back_t * 1.35), seat_top + dz * 0.14],
                [dx * 0.085, dy * 0.14, dz * 0.14],
                0.0,
                0.0,
                -0.35,
                8,
                14,
                pillow_b,
            );
            return Some(mesh);
        }
        "bedroom_chair" => {
            // Canonical frame: backrest along -X, open seat facing +X.
            let seat_z = -dz * 0.5 + dz * 0.50;
            let seat_t = (dz * 0.065).clamp(0.032, 0.055);
            let leg_h = (dz * 0.50 - seat_t).max(0.08);
            let leg_w = (dx.min(dy) * 0.085).clamp(0.032, 0.050);
            let lx = (dx * 0.5 - leg_w * 0.7).max(0.05);
            let ly = (dy * 0.5 - leg_w * 0.7).max(0.05);
            let wood = col;
            let wood_dk = shade(col, 0.84);
            let cushion_col = [228, 220, 206];
            // 4 legs + side stretchers
            for &sx in &[-1.0f32, 1.0] {
                for &sy in &[-1.0f32, 1.0] {
                    push_box_to_mesh(&mut mesh, [sx * lx, sy * ly, -dz * 0.5 + leg_h * 0.5], [leg_w, leg_w, leg_h], wood_dk);
                }
            }
            for &sy in &[-1.0f32, 1.0] {
                push_box_to_mesh(&mut mesh, [0.0, sy * ly, -dz * 0.5 + leg_h * 0.35], [lx * 2.0, leg_w * 0.65, leg_w * 0.65], wood_dk);
            }
            // Wooden seat apron + plush upholstered linen cushion
            push_box_to_mesh(&mut mesh, [0.0, 0.0, seat_z - seat_t * 0.72], [dx * 0.96, dy * 0.96, seat_t * 0.65], wood);
            push_box_to_mesh(&mut mesh, [dx * 0.03, 0.0, seat_z - seat_t * 0.18], [dx * 0.88, dy * 0.90, seat_t * 0.75], cushion_col);
            // Slatted wooden backrest along -X
            let back_x = -dx * 0.5 + leg_w * 0.7;
            let back_h = dz * 0.50;
            for &sy in &[-1.0f32, 1.0] {
                push_box_to_mesh(&mut mesh, [back_x, sy * ly, seat_z + back_h * 0.5], [leg_w, leg_w, back_h], wood);
            }
            // Top curved rail + 3 horizontal wood slats
            push_box_to_mesh(&mut mesh, [back_x, 0.0, dz * 0.5 - dz * 0.045], [leg_w * 1.05, dy * 0.96, dz * 0.09], wood);
            for &frac in &[0.24f32, 0.48, 0.72] {
                push_box_to_mesh(&mut mesh, [back_x, 0.0, seat_z + back_h * frac], [leg_w * 0.65, dy * 0.86, dz * 0.055], wood_dk);
            }
            return Some(mesh);
        }
        "bookshelf" => {
            // Canonical frame: open shelves face +Y, back panel along -Y.
            let pt = (dx.min(dy) * 0.065).clamp(0.020, 0.036);
            let inner_w = (dx - 2.0 * pt).max(0.10);
            let inner_d = (dy - pt).max(0.10);
            let back_col = shade(col, 0.76);
            let shelf_col = shade(col, 1.05);
            // Side panels + back panel
            push_box_to_mesh(&mut mesh, [-(dx - pt) * 0.5, 0.0, 0.0], [pt, dy, dz], col);
            push_box_to_mesh(&mut mesh, [(dx - pt) * 0.5, 0.0, 0.0], [pt, dy, dz], col);
            push_box_to_mesh(&mut mesh, [0.0, -(dy - pt) * 0.5, 0.0], [inner_w, pt, dz], back_col);
            // Bottom, middle, and top horizontal shelves
            push_box_to_mesh(&mut mesh, [0.0, pt * 0.5, -dz * 0.5 + pt * 0.5 + 0.015], [inner_w, inner_d, pt], shelf_col);
            push_box_to_mesh(&mut mesh, [0.0, pt * 0.5, 0.0], [inner_w, inner_d, pt], shelf_col);
            push_box_to_mesh(&mut mesh, [0.0, pt * 0.5, dz * 0.5 - pt * 0.5], [dx, dy, pt], shelf_col);
            // Subtle dark plinth kickboard at bottom
            push_box_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.5 + 0.008], [inner_w, inner_d * 0.92, 0.016], shade(col, 0.66));
            return Some(mesh);
        }
        "wooden_drawer" => {
            // Canonical frame: oak cabinet in x in [-0.50*dx, +0.24*dx], pulled-open upper drawer
            // tray extends along +X into [+0.02*dx, +0.49*dx] with brass pull handles!
            let cab_x0 = -0.50 * dx;
            let cab_x1 = 0.24 * dx;
            let cab_w = cab_x1 - cab_x0;
            let cab_cx = (cab_x0 + cab_x1) * 0.5;
            let top_t = (dz * 0.08).clamp(0.020, 0.036);
            let lower_h = dz * 0.48;
            let side_t = (dy * 0.055).clamp(0.020, 0.034);
            let tray_x0 = 0.02 * dx;
            let tray_x1 = 0.48 * dx;
            let tray_w = (tray_x1 - tray_x0).max(0.08);
            let tray_cx = (tray_x0 + tray_x1) * 0.5;
            let tray_y = (dy - 2.0 * side_t - 0.016).max(0.10);
            let tray_z0 = -dz * 0.5 + lower_h + 0.01;
            let tray_h = (dz - top_t - lower_h - 0.02).max(0.07);
            let tw = 0.018;
            let face_col = shade(col, 0.92);
            let birch_in = [226, 200, 162];
            let brass = [148, 124, 98];
            // Cabinet outer shell
            push_box_to_mesh(&mut mesh, [cab_cx, 0.0, -dz * 0.5 + lower_h * 0.5], [cab_w, dy, lower_h], col);
            push_box_to_mesh(&mut mesh, [cab_cx, 0.0, dz * 0.5 - top_t * 0.5], [cab_w, dy, top_t], shade(col, 1.06));
            push_box_to_mesh(&mut mesh, [cab_x0 + side_t * 0.5, 0.0, 0.0], [side_t, dy, dz], shade(col, 0.80));
            push_box_to_mesh(&mut mesh, [cab_cx, (dy - side_t) * 0.5, 0.0], [cab_w, side_t, dz], col);
            push_box_to_mesh(&mut mesh, [cab_cx, -(dy - side_t) * 0.5, 0.0], [cab_w, side_t, dz], col);
            // Lower closed drawer face + brass bar handle
            push_box_to_mesh(&mut mesh, [cab_x1 + 0.004, 0.0, -dz * 0.5 + lower_h * 0.52], [0.012, tray_y, lower_h * 0.84], face_col);
            push_box_to_mesh(&mut mesh, [cab_x1 + 0.018, 0.0, -dz * 0.5 + lower_h * 0.54], [0.014, dy * 0.24, 0.016], brass);
            // Pulled-open upper hollow drawer tray (birch interior + wood front face + brass pull!)
            push_box_to_mesh(&mut mesh, [tray_cx, 0.0, tray_z0 + tw * 0.5], [tray_w, tray_y, tw], birch_in);
            push_box_to_mesh(&mut mesh, [tray_cx, (tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5], [tray_w, tw, tray_h], birch_in);
            push_box_to_mesh(&mut mesh, [tray_cx, -(tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5], [tray_w, tw, tray_h], birch_in);
            push_box_to_mesh(&mut mesh, [tray_x1 - tw * 0.5, 0.0, tray_z0 + tray_h * 0.5], [tw * 1.2, tray_y * 1.02, tray_h * 1.04], face_col);
            push_box_to_mesh(&mut mesh, [tray_x1 + 0.014, 0.0, tray_z0 + tray_h * 0.54], [0.014, dy * 0.24, 0.016], brass);
            return Some(mesh);
        }
        "plastic_drawer_cabinet" => {
            // Frosted lightweight polypropylene cabinet frame (open front along +X) matching colliders.
            let lower_h = (dz * 0.472).clamp(0.12, 0.22);
            let top_t = (dz * 0.068).clamp(0.018, 0.028);
            let wall_t = (dy * 0.038).clamp(0.016, 0.024);
            let trim_col = shade(col, 0.88);
            let rail_col = shade(col, 0.94);
            push_box_to_mesh(&mut mesh, [0.0, 0.0, -dz * 0.5 + lower_h * 0.5], [dx, dy, lower_h], col);
            push_box_to_mesh(&mut mesh, [0.0, 0.0, dz * 0.5 - top_t * 0.5], [dx, dy, top_t], shade(col, 1.05));
            push_box_to_mesh(&mut mesh, [-dx * 0.5 + wall_t * 0.5, 0.0, 0.0], [wall_t, dy, dz], shade(col, 0.84));
            push_box_to_mesh(&mut mesh, [0.0, (dy - wall_t) * 0.5, 0.0], [dx, wall_t, dz], rail_col);
            push_box_to_mesh(&mut mesh, [0.0, -(dy - wall_t) * 0.5, 0.0], [dx, wall_t, dz], rail_col);
            // Recessed lower drawer decorative front panel
            push_box_to_mesh(&mut mesh, [dx * 0.5 + 0.002, 0.0, -dz * 0.5 + lower_h * 0.48], [0.006, dy * 0.86, lower_h * 0.78], trim_col);
            return Some(mesh);
        }
        "plastic_drawer_tray" => {
            // Molded lightweight frosted-white plastic drawer box + vivid cyan ergonomic pull handle.
            let cols = furniture_colliders("plastic_drawer_tray", dims_m);
            let floor_col = shade(col, 0.90);
            let wall_col = col;
            let front_col = shade(col, 1.04);
            let handle_col = [20u8, 200, 216]; // vivid #14C8D8 cyan grip bar for exact onboard RGB localization
            let strut_col = [196u8, 206, 218]; // neutral frosted gray standoffs so RGB centroid lands dead-center on bar
            for sub in &cols {
                let c = [
                    sub.center_m[0] as f32,
                    sub.center_m[1] as f32,
                    sub.center_m[2] as f32 - dz * 0.5,
                ];
                let s = [sub.size_m[0] as f32, sub.size_m[1] as f32, sub.size_m[2] as f32];
                let sc = match sub.name.as_str() {
                    "tray_floor" => floor_col,
                    "tray_front" => front_col,
                    "handle_bar" => handle_col,
                    "handle_strut_l" | "handle_strut_r" => strut_col,
                    _ => wall_col,
                };
                push_box_to_mesh(&mut mesh, c, s, sc);
            }
            return Some(mesh);
        }
        _ => {}
    }

    match shape {
        NexusObjectShape::Cylinder => {
            let r = dx.min(dy) * 0.5;
            push_cylinder_to_mesh(&mut mesh, [0.0, 0.0, 0.0], r, r, dz, 22, col, shade(col, 1.08));
            Some(mesh)
        }
        NexusObjectShape::Sphere => {
            push_sphere_to_mesh(&mut mesh, [0.0, 0.0, 0.0], dx * 0.5, dy * 0.5, dz * 0.5, 10, 18, col);
            Some(mesh)
        }
        NexusObjectShape::Capsule => {
            push_capsule_x_to_mesh(&mut mesh, [dx, dy, dz], col, shade(col, 0.82));
            Some(mesh)
        }
        NexusObjectShape::HollowBin => {
            // Centered Z-up hollow 5-wall basket with shaded interior, rim collar & carry handles.
            let cols = hollow_bin_colliders(dims_m, 0.022);
            let outer_col = col;
            let floor_col = shade(col, 0.68);
            let rim_col = shade(col, 1.12);
            let handle_col = shade(col, 0.78);
            for sub in &cols {
                let c = [
                    sub.center_m[0] as f32,
                    sub.center_m[1] as f32,
                    sub.center_m[2] as f32 - dz * 0.5,
                ];
                let s = [sub.size_m[0] as f32, sub.size_m[1] as f32, sub.size_m[2] as f32];
                let sc = if sub.name == "bin_floor" { floor_col } else { outer_col };
                push_box_to_mesh(&mut mesh, c, s, sc);
            }
            // Contrasting top rim collar + side carry handles
            let rim_h = (dz * 0.08).clamp(0.012, 0.024);
            let rt = 0.028f32.min(dx.min(dy) * 0.16);
            let rz = dz * 0.5 - rim_h * 0.5;
            push_box_to_mesh(&mut mesh, [0.0, (dy - rt) * 0.5, rz], [dx, rt, rim_h], rim_col);
            push_box_to_mesh(&mut mesh, [0.0, -(dy - rt) * 0.5, rz], [dx, rt, rim_h], rim_col);
            push_box_to_mesh(&mut mesh, [(dx - rt) * 0.5, 0.0, rz], [rt, dy, rim_h], rim_col);
            push_box_to_mesh(&mut mesh, [-(dx - rt) * 0.5, 0.0, rz], [rt, dy, rim_h], rim_col);
            for &side in &[-1.0f32, 1.0] {
                push_box_to_mesh(&mut mesh, [side * (dx * 0.5 - rt * 0.3), 0.0, rz - rim_h * 1.4], [rt * 0.9, dy * 0.28, rim_h * 1.1], handle_col);
            }
            if aid == "recycling_bin" {
                // Crisp white recycling emblem badge on front/back
                push_box_to_mesh(&mut mesh, [0.0, -(dy * 0.5) - 0.002, 0.0], [dx * 0.26, 0.005, dz * 0.28], [242, 246, 250]);
                push_box_to_mesh(&mut mesh, [0.0, (dy * 0.5) + 0.002, 0.0], [dx * 0.26, 0.005, dz * 0.28], [242, 246, 250]);
            }
            Some(mesh)
        }
        NexusObjectShape::Box | NexusObjectShape::Mesh | NexusObjectShape::SoftCloth => None,
    }
}

/// Loads an external `.glb`, `.gltf`, or `.obj` rigid-body mesh from disk, normalizes and scales
/// it to `target_dims_m` (centered at origin in Z-up meters), and returns a `NexusEnvMesh`.
pub fn load_external_mesh(
    path: &Path,
    target_dims_m: [f64; 3],
    fallback_color: Option<&str>,
) -> Result<NexusEnvMesh, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fallback = parse_rgb_hex(fallback_color);
    let mut raw = NexusEnvMesh::default();
    match ext.as_str() {
        "glb" | "gltf" => {
            let (doc, buffers, _) =
                gltf::import(path).map_err(|e| format!("glTF import {}: {e}", path.display()))?;
            for mesh in doc.meshes() {
                for prim in mesh.primitives() {
                    let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
                    let Some(pos_iter) = reader.read_positions() else {
                        continue;
                    };
                    let base = raw.vertices.len() as u32;
                    for p in pos_iter {
                        // glTF is Y-up -> convert to AISLE Z-up (x, -z, y)
                        raw.vertices.push([p[0], -p[2], p[1]]);
                    }
                    let rgba = prim.material().pbr_metallic_roughness().base_color_factor();
                    let col = if rgba[0] > 0.01 || rgba[1] > 0.01 || rgba[2] > 0.01 {
                        [
                            (rgba[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (rgba[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (rgba[2].clamp(0.0, 1.0) * 255.0) as u8,
                        ]
                    } else {
                        fallback
                    };
                    if let Some(indices) = reader.read_indices() {
                        let idx: Vec<u32> = indices.into_u32().collect();
                        for tri in idx.chunks_exact(3) {
                            raw.triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
                            raw.colors.push(col);
                        }
                    } else {
                        let n = (raw.vertices.len() as u32).saturating_sub(base);
                        for k in (0..n / 3).map(|i| i * 3) {
                            raw.triangles.push([base + k, base + k + 1, base + k + 2]);
                            raw.colors.push(col);
                        }
                    }
                }
            }
        }
        "obj" => {
            let txt = fs::read_to_string(path)
                .map_err(|e| format!("OBJ read {}: {e}", path.display()))?;
            for line in txt.lines() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("v ") {
                    let mut nums = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
                    if let (Some(x), Some(y), Some(z)) = (nums.next(), nums.next(), nums.next()) {
                        raw.vertices.push([x, y, z]);
                    }
                } else if let Some(rest) = line.strip_prefix("f ") {
                    let v_idx: Vec<u32> = rest
                        .split_whitespace()
                        .filter_map(|tok| tok.split('/').next()?.parse::<i32>().ok())
                        .filter_map(|i| {
                            if i > 0 {
                                Some((i - 1) as u32)
                            } else if i < 0 {
                                (raw.vertices.len() as i32 + i).try_into().ok()
                            } else {
                                None
                            }
                        })
                        .collect();
                    for k in 1..v_idx.len().saturating_sub(1) {
                        raw.triangles.push([v_idx[0], v_idx[k], v_idx[k + 1]]);
                        raw.colors.push(fallback);
                    }
                }
            }
        }
        _ => return Err(format!("Unsupported mesh extension '.{ext}' (use .glb, .gltf, or .obj)")),
    }
    if raw.vertices.is_empty() || raw.triangles.is_empty() {
        return Err(format!("Mesh {} has no geometry", path.display()));
    }
    // Center and uniformly/anisotropically fit to `target_dims_m`
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &raw.vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let span = [
        (hi[0] - lo[0]).max(1e-5),
        (hi[1] - lo[1]).max(1e-5),
        (hi[2] - lo[2]).max(1e-5),
    ];
    let sx = (target_dims_m[0].max(0.01) as f32) / span[0];
    let sy = (target_dims_m[1].max(0.01) as f32) / span[1];
    let sz = (target_dims_m[2].max(0.01) as f32) / span[2];
    for v in &mut raw.vertices {
        v[0] = (v[0] - center[0]) * sx;
        v[1] = (v[1] - center[1]) * sy;
        v[2] = (v[2] - center[2]) * sz;
    }
    Ok(raw)
}

/// Hydrates every object in `env` using `BUILTIN_OBJECT_LIBRARY` presets, `shape`, and external
/// `mesh_path` so physics colliders (`HollowBin` 5-wall sub-colliders) and visual meshes
/// (`env.meshes`) are populated identically across live sim, GPU replay, and software RGB vision.
pub fn hydrate_environment(env: &mut NexusEnvironment, base_dir: Option<&Path>) {
    let mut new_meshes: BTreeMap<String, NexusEnvMesh> = BTreeMap::new();
    for obj in &mut env.objects {
        if let Some(aid) = obj.asset_id.clone() {
            if let Some(preset) = lookup_preset(&aid) {
                if obj.shape == NexusObjectShape::Box && preset.shape != NexusObjectShape::Box {
                    obj.shape = preset.shape;
                }
                if obj.mass_kg.is_none() {
                    obj.mass_kg = Some(preset.mass_kg);
                }
                if obj.cloth_grid.is_none() {
                    obj.cloth_grid = preset.cloth_grid;
                }
                if obj.color.is_none() {
                    obj.color = Some(preset.default_color.to_owned());
                }
            }
        }
        if obj.shape == NexusObjectShape::SoftCloth && obj.cloth_grid.is_none() {
            obj.cloth_grid = Some([3, 3]);
        }
        if obj.colliders.is_empty() {
            if let Some(aid) = obj.asset_id.as_deref() {
                let fc = furniture_colliders(aid, obj.dimensions_m);
                if !fc.is_empty() {
                    obj.colliders = fc;
                }
            }
            if obj.colliders.is_empty() && obj.shape == NexusObjectShape::HollowBin {
                obj.colliders = hollow_bin_colliders(obj.dimensions_m, 0.022);
            }
        }

        let mesh_key = if !obj.id.is_empty() {
            obj.id.clone()
        } else {
            obj.name.clone()
        };
        if env.meshes.contains_key(&mesh_key) || env.meshes.contains_key(&obj.name) {
            continue;
        }
        if let Some(mp) = obj.mesh_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let p = Path::new(mp);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(b) = base_dir {
                b.join(p)
            } else {
                p.to_path_buf()
            };
            if let Ok(m) = load_external_mesh(&resolved, obj.dimensions_m, obj.color.as_deref()) {
                new_meshes.insert(mesh_key, m);
                continue;
            }
        }
        if let Some(m) = generate_procedural_mesh(
            obj.shape,
            obj.asset_id.as_deref(),
            obj.dimensions_m,
            obj.color.as_deref(),
        ) {
            new_meshes.insert(mesh_key, m);
        }
    }
    for (k, v) in new_meshes {
        env.meshes.entry(k).or_insert(v);
    }
}

/// Builds a smooth conformal 2D children's T-shirt triangle mesh in local `(x, y, 0)` meters:
/// `-x` = straight bottom hem, `+x` = shoulders & rounded U-shaped crew-neck collar,
/// `+y` = left short sleeve, `-y` = right short sleeve. All triangles are `+Z` CCW wound.
pub fn build_conformal_tshirt_pattern(
    length_x: f32,
    wingspan_y: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<f32>) {
    let lx = length_x.max(0.14);
    let wy = wingspan_y.max(lx * 1.24);
    let torso_w = (lx * 0.688).min(wy * 0.56);
    let hx = lx * 0.5;
    let ht = torso_w * 0.5;
    let hw = wy * 0.5;

    let xs = [
        -hx,
        -0.75 * hx,
        -0.50 * hx,
        -0.25 * hx,
        0.0,
        0.25 * hx,
        0.50 * hx,
        0.75 * hx,
        hx,
    ];
    let ys = [
        -ht,
        -0.78 * ht,
        -0.56 * ht,
        -0.34 * ht,
        0.0,
        0.34 * ht,
        0.56 * ht,
        0.78 * ht,
        ht,
    ];

    let mut verts: Vec<[f32; 3]> = Vec::with_capacity(112);
    let mut relief: Vec<f32> = Vec::with_capacity(112);
    let mut torso_idx = [[usize::MAX; 9]; 9];

    for (r, &x) in xs.iter().enumerate() {
        for (c, &y) in ys.iter().enumerate() {
            if r == 8 && c == 4 {
                continue;
            }
            let mut vx = x;
            let mut vy = y;
            let mut rel = 0.0f32;
            if r == 8 {
                match c {
                    0 | 8 => vx = x - 0.010 * (lx / 0.25),
                    1 | 7 => vx = x - 0.005 * (lx / 0.25),
                    2 | 6 => vx = x - 0.001 * (lx / 0.25),
                    3 | 5 => {
                        vy = y * 1.15;
                        vx = x - 0.002 * (lx / 0.25);
                        rel = 0.0042;
                    }
                    _ => {}
                }
            } else if r == 7 && c == 4 {
                vx = x + 0.004 * (lx / 0.25);
                rel = 0.0042;
            } else if r == 7 && (c == 3 || c == 5) {
                vx = x + 0.010 * (lx / 0.25);
                vy = y * 0.92;
                rel = 0.0036;
            } else if r == 0 {
                rel = 0.0018;
            }
            torso_idx[r][c] = verts.len();
            verts.push([vx, vy, 0.0]);
            relief.push(rel);
        }
    }

    let mut raw_tris: Vec<[usize; 3]> = Vec::with_capacity(180);
    for r in 0..8 {
        for c in 0..8 {
            let k00 = torso_idx[r][c];
            let k10 = torso_idx[r + 1][c];
            let k01 = torso_idx[r][c + 1];
            let k11 = torso_idx[r + 1][c + 1];
            if k00 != usize::MAX && k10 != usize::MAX && k01 != usize::MAX && k11 != usize::MAX {
                if (r + c) % 2 == 0 {
                    raw_tris.push([k00, k10, k11]);
                    raw_tris.push([k00, k11, k01]);
                } else {
                    raw_tris.push([k00, k10, k01]);
                    raw_tris.push([k10, k11, k01]);
                }
            } else if r == 7 && c == 3 {
                // Smooth rounded right side of crew-neck collar
                raw_tris.push([k00, k10, k01]);
            } else if r == 7 && c == 4 {
                // Smooth rounded left side of crew-neck collar
                raw_tris.push([k00, k11, k01]);
            }
        }
    }

    // Distinct natural angled short sleeves on Left (+Y, col 8) and Right (-Y, col 0)
    let arm_rows = [5usize, 6, 7, 8];
    let scale = lx / 0.25;
    for &(sgn, col) in &[(1.0f32, 8usize), (-1.0f32, 0usize)] {
        let mut rings: Vec<[usize; 4]> = Vec::with_capacity(4);
        rings.push([
            torso_idx[arm_rows[0]][col],
            torso_idx[arm_rows[1]][col],
            torso_idx[arm_rows[2]][col],
            torso_idx[arm_rows[3]][col],
        ]);
        for s in 1..=3 {
            let t = s as f32 / 3.0;
            let y_base = sgn * (ht + t * (hw - ht));
            let x_bot = xs[5] - 0.022 * scale * t;
            let x_top = (xs[8] - 0.010 * scale) - 0.032 * scale * t;
            let mut ring = [0usize; 4];
            for j in 0..4 {
                let u = j as f32 / 3.0;
                let x_pt = x_bot + u * (x_top - x_bot);
                let y_pt = y_base - sgn * (1.0 - u) * 0.018 * scale * t;
                ring[j] = verts.len();
                verts.push([x_pt, y_pt, 0.0]);
                relief.push(if s == 3 { 0.0018 } else { 0.0 });
            }
            rings.push(ring);
        }
        for s in 0..3 {
            for j in 0..3 {
                let a = rings[s][j];
                let b = rings[s][j + 1];
                let c = rings[s + 1][j];
                let d = rings[s + 1][j + 1];
                raw_tris.push([a, b, d]);
                raw_tris.push([a, d, c]);
            }
        }
    }

    // Enforce consistent +Z CCW winding on every triangle
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len());
    for [a, b, c] in raw_tris {
        let pa = verts[a];
        let pb = verts[b];
        let pc = verts[c];
        let cz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        if cz < -1e-10 {
            tris.push([a as u32, c as u32, b as u32]);
        } else if cz > 1e-10 {
            tris.push([a as u32, b as u32, c as u32]);
        }
    }
    (verts, tris, relief)
}

/// Synthesizes gently rumpled initial world-space `LiveClothState` sheets for every `SoftCloth`
/// object in `env`. Used for static scenario previews (before physics starts) and fallback replays.
pub fn synthesize_initial_cloth_states(env: &NexusEnvironment) -> Vec<LiveClothState> {
    let mut out = Vec::new();
    for obj in &env.objects {
        if obj.shape != NexusObjectShape::SoftCloth {
            continue;
        }
        let dx = obj.dimensions_m[0].max(0.08) as f32;
        let dy = obj.dimensions_m[1].max(0.08) as f32;
        let thickness = (obj.dimensions_m[2] as f32).clamp(0.007, 0.025);
        let cx = obj.position_m[0] as f32;
        let cy = obj.position_m[1] as f32;
        let z_base = obj.position_m[2] as f32 + thickness * 0.5;
        let yaw = (obj.yaw_deg as f32).to_radians();
        let (sy, cy_rot) = yaw.sin_cos();

        if infer_garment_silhouette(&obj.name) == GarmentSilhouette::TShirt {
            let (local_verts, triangles, vertex_relief_m) =
                build_conformal_tshirt_pattern(dx, dy);
            let mut nodes = Vec::with_capacity(local_verts.len());
            for [lx, ly, _] in local_verts {
                let fold = ((lx * 22.0 + ly * 15.0).cos() * 0.5 + 0.5) * 0.005;
                let wx = cx + lx * cy_rot - ly * sy;
                let wy = cy + lx * sy + ly * cy_rot;
                nodes.push([wx, wy, z_base + fold]);
            }
            out.push(LiveClothState {
                name: obj.name.clone(),
                grid: [0, 0],
                thickness_m: thickness,
                nodes,
                triangles,
                vertex_relief_m,
            });
            continue;
        }

        let grid = obj.cloth_grid.unwrap_or([3, 3]);
        let cols = grid[0].clamp(2, 5) as usize;
        let rows = grid[1].clamp(2, 5) as usize;

        let mut nodes = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            let v = if rows > 1 {
                (r as f32) / ((rows - 1) as f32) - 0.5
            } else {
                0.0
            };
            for c in 0..cols {
                let u = if cols > 1 {
                    (c as f32) / ((cols - 1) as f32) - 0.5
                } else {
                    0.0
                };
                let lx = u * dx;
                let ly = v * dy;
                let fold = ((u * 5.2 + v * 3.1).cos() * 0.5 + 0.5) * 0.011
                    + if r == rows / 2 && c == cols / 2 {
                        0.008
                    } else {
                        0.0
                    };
                let wx = cx + lx * cy_rot - ly * sy;
                let wy = cy + lx * sy + ly * cy_rot;
                nodes.push([wx, wy, z_base + fold]);
            }
        }
        out.push(LiveClothState {
            name: obj.name.clone(),
            grid: [cols as u8, rows as u8],
            thickness_m: thickness,
            nodes,
            triangles: Vec::new(),
            vertex_relief_m: Vec::new(),
        });
    }
    out
}

/// Evaluates bilinear interpolation of a `cols x rows` world-space cloth node grid at `(u, v) in [0,1]^2`.
fn sample_cloth_grid(
    cols: usize,
    rows: usize,
    nodes: &[[f32; 3]],
    u: f32,
    v: f32,
    smooth_coarse: bool,
) -> [f32; 3] {
    let gx = (u.clamp(0.0, 1.0) * (cols.saturating_sub(1) as f32)).min((cols - 1) as f32);
    let gy = (v.clamp(0.0, 1.0) * (rows.saturating_sub(1) as f32)).min((rows - 1) as f32);
    let c0 = (gx.floor() as usize).min(cols - 1);
    let r0 = (gy.floor() as usize).min(rows - 1);
    let c1 = (c0 + 1).min(cols - 1);
    let r1 = (r0 + 1).min(rows - 1);
    let tx = gx - c0 as f32;
    let ty = gy - r0 as f32;
    // Smoothstep softens coarse 3x3 Nexus grids; dense MuJoCo FEM grids use exact linear
    // interpolation so crisp simulated fabric creases remain faithful.
    let (sx, sy) = if smooth_coarse {
        (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty))
    } else {
        (tx, ty)
    };
    let p00 = nodes[r0 * cols + c0];
    let p10 = nodes[r0 * cols + c1];
    let p01 = nodes[r1 * cols + c0];
    let p11 = nodes[r1 * cols + c1];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let a = p00[k] * (1.0 - sx) + p10[k] * sx;
        let b = p01[k] * (1.0 - sx) + p11[k] * sx;
        out[k] = a * (1.0 - sy) + b * sy;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GarmentSilhouette {
    TShirt,
    Pants,
    Shorts,
    Towel,
}

fn infer_garment_silhouette(name: &str) -> GarmentSilhouette {
    let lower = name.to_ascii_lowercase();
    if lower.contains("short") {
        GarmentSilhouette::Shorts
    } else if lower.contains("pant") || lower.contains("jean") || lower.contains("trouser") {
        GarmentSilhouette::Pants
    } else if lower.contains("shirt")
        || lower.contains("tee")
        || lower.contains("sweater")
        || lower.contains("hoodie")
        || lower.contains("jacket")
        || lower.contains("top")
    {
        GarmentSilhouette::TShirt
    } else {
        GarmentSilhouette::Towel
    }
}

/// Evaluates whether normalized garment UV `(u, v) in [0, 1]^2` lies inside the garment silhouette,
/// plus returns a subtle raised hem/collar/waistband relief offset in meters.
fn garment_uv_mask_and_relief(kind: GarmentSilhouette, u: f32, v: f32) -> (bool, f32) {
    match kind {
        GarmentSilhouette::TShirt => {
            // Curved crew-neck collar cutout at top center (v near 1.0, u near 0.5)
            let du_n = (u - 0.5) / 0.135;
            let dv_n = (1.0 - v) / 0.135;
            let neck_r2 = du_n * du_n + dv_n * dv_n;
            if neck_r2 < 1.0 {
                return (false, 0.0);
            }
            // Angled short sleeves at upper sides (v in [0.56, 0.96]), clean torso below
            let in_torso = (0.21..=0.79).contains(&u) && (0.02..=0.98).contains(&v);
            let dist_x = (u - 0.5).abs();
            // Shoulder slopes slightly down toward sleeve cuff; underarm rises toward sleeve cuff
            let sleeve_top = 0.98 - (dist_x - 0.21).max(0.0) * 0.32;
            let sleeve_bot = 0.58 + (dist_x - 0.21).max(0.0) * 0.20;
            let in_sleeve = dist_x <= 0.49 && v >= sleeve_bot && v <= sleeve_top;
            if !(in_torso || in_sleeve) {
                return (false, 0.0);
            }
            // Ribbed crew-neck collar rim + subtle bottom/cuff hem thickening
            let relief = if neck_r2 < 1.65 {
                0.0042
            } else if v < 0.07 || dist_x > 0.44 {
                0.0020
            } else {
                0.0
            };
            (true, relief)
        }
        GarmentSilhouette::Pants => {
            if !(0.14..=0.86).contains(&u) || !(0.02..=0.98).contains(&v) {
                return (false, 0.0);
            }
            // Waistband at top (v >= 0.72), two distinct trouser legs below with tapered V-crotch
            if v < 0.72 {
                let leg_gap_half = 0.028 + (0.72 - v) * 0.075;
                if (u - 0.5).abs() < leg_gap_half {
                    return (false, 0.0);
                }
            }
            let relief = if v > 0.88 {
                0.0040
            } else if v < 0.07 {
                0.0020
            } else {
                0.0
            };
            (true, relief)
        }
        GarmentSilhouette::Shorts => {
            if !(0.12..=0.88).contains(&u) || !(0.18..=0.96).contains(&v) {
                return (false, 0.0);
            }
            if v < 0.64 {
                let leg_gap_half = 0.032 + (0.64 - v) * 0.085;
                if (u - 0.5).abs() < leg_gap_half {
                    return (false, 0.0);
                }
            }
            let relief = if v > 0.86 { 0.0038 } else { 0.0 };
            (true, relief)
        }
        GarmentSilhouette::Towel => {
            // Full terrycloth rectangle with woven accent border bands near ends
            let band = ((v - 0.14).abs() < 0.025) || ((v - 0.86).abs() < 0.025);
            (true, if band { 0.0026 } else { 0.0 })
        }
    }
}

/// Tailored multi-material garment part for realistic Metal 3D cloth rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClothPartKind {
    /// Outer front woven cotton jersey body & sleeves.
    BodyFront,
    /// Slightly lighter heather-cotton inner/back lining (reveals real fabric layering when folded).
    BodyBack,
    /// Darker tonal ribbed crew-neck collar ring, stitched sleeve cuffs, and bottom hem trim.
    RibbedTrim,
    /// Front-only crisp cream varsity chest stripes (instant T-shirt front/back visual readability).
    ChestAccent,
}

/// Runs `levels` iterations of true Loop Subdivision on a 2D manifold cloth triangle mesh while
/// smoothly interpolating world positions, rest garment `(u, v)` coordinates, and collar/hem relief.
/// Turns coarse `3cm` physics triangles into silky curved cotton drapes (e.g. `162 -> 2,592` tris)
/// and rounds sharp 180° folds so extruded cotton slabs never suffer dark normal-flip pinches.
fn loop_subdivide_cloth(
    mut pos: Vec<[f32; 3]>,
    mut uv: Vec<[f32; 2]>,
    mut relief: Vec<f32>,
    mut tris: Vec<[u32; 3]>,
    levels: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<f32>, Vec<[u32; 3]>) {
    for _ in 0..levels {
        let n_old = pos.len();
        if n_old < 3 || tris.is_empty() {
            break;
        }
        let mut edge_opps: std::collections::HashMap<(u32, u32), [u32; 2]> =
            std::collections::HashMap::with_capacity(tris.len() * 2);
        let mut edge_cnt: std::collections::HashMap<(u32, u32), u8> =
            std::collections::HashMap::with_capacity(tris.len() * 2);
        let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); n_old];

        let mut add_nb = |a: u32, b: u32| {
            let list = &mut neighbors[a as usize];
            if !list.contains(&b) {
                list.push(b);
            }
        };

        for &[a, b, c] in &tris {
            if a as usize >= n_old || b as usize >= n_old || c as usize >= n_old {
                continue;
            }
            add_nb(a, b);
            add_nb(b, a);
            add_nb(b, c);
            add_nb(c, b);
            add_nb(c, a);
            add_nb(a, c);
            for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u < v { (u, v) } else { (v, u) };
                let cnt = edge_cnt.entry(key).or_insert(0);
                if *cnt == 0 {
                    edge_opps.insert(key, [opp, opp]);
                    *cnt = 1;
                } else if *cnt == 1 {
                    if let Some(arr) = edge_opps.get_mut(&key) {
                        arr[1] = opp;
                    }
                    *cnt = 2;
                } else {
                    *cnt = cnt.saturating_add(1);
                }
            }
        }

        let mut bnd_nb: Vec<Vec<u32>> = vec![Vec::new(); n_old];
        for (&(u, v), &cnt) in &edge_cnt {
            if cnt == 1 {
                bnd_nb[u as usize].push(v);
                bnd_nb[v as usize].push(u);
            }
        }

        // 1. Even (updated old) vertices
        let mut new_pos = Vec::with_capacity(n_old + edge_cnt.len());
        let mut new_uv = Vec::with_capacity(n_old + edge_cnt.len());
        let mut new_rel = Vec::with_capacity(n_old + edge_cnt.len());
        for i in 0..n_old {
            let bnd = &bnd_nb[i];
            if bnd.len() == 2 {
                let (b0, b1) = (bnd[0] as usize, bnd[1] as usize);
                let p = pos[i];
                let p0 = pos[b0];
                let p1 = pos[b1];
                new_pos.push([
                    0.75 * p[0] + 0.125 * (p0[0] + p1[0]),
                    0.75 * p[1] + 0.125 * (p0[1] + p1[1]),
                    0.75 * p[2] + 0.125 * (p0[2] + p1[2]),
                ]);
                new_uv.push([
                    0.75 * uv[i][0] + 0.125 * (uv[b0][0] + uv[b1][0]),
                    0.75 * uv[i][1] + 0.125 * (uv[b0][1] + uv[b1][1]),
                ]);
                new_rel.push(0.75 * relief[i] + 0.125 * (relief[b0] + relief[b1]));
            } else if !bnd.is_empty() || neighbors[i].is_empty() {
                new_pos.push(pos[i]);
                new_uv.push(uv[i]);
                new_rel.push(relief[i]);
            } else {
                let nb = &neighbors[i];
                let n = nb.len() as f32;
                let beta = if nb.len() == 3 {
                    3.0 / 16.0
                } else {
                    3.0 / (8.0 * n)
                };
                let w0 = 1.0 - n * beta;
                let mut px = w0 * pos[i][0];
                let mut py = w0 * pos[i][1];
                let mut pz = w0 * pos[i][2];
                let mut u_acc = w0 * uv[i][0];
                let mut v_acc = w0 * uv[i][1];
                let mut r_acc = w0 * relief[i];
                for &j in nb {
                    let ju = j as usize;
                    px += beta * pos[ju][0];
                    py += beta * pos[ju][1];
                    pz += beta * pos[ju][2];
                    u_acc += beta * uv[ju][0];
                    v_acc += beta * uv[ju][1];
                    r_acc += beta * relief[ju];
                }
                new_pos.push([px, py, pz]);
                new_uv.push([u_acc, v_acc]);
                new_rel.push(r_acc);
            }
        }

        // 2. Odd (edge midpoint) vertices
        let mut edge_mid: std::collections::HashMap<(u32, u32), u32> =
            std::collections::HashMap::with_capacity(edge_cnt.len());
        for (&key, &cnt) in &edge_cnt {
            let (u, v) = (key.0 as usize, key.1 as usize);
            let mid_id = new_pos.len() as u32;
            edge_mid.insert(key, mid_id);
            if cnt == 2 {
                let opps = edge_opps[&key];
                let (o0, o1) = (opps[0] as usize, opps[1] as usize);
                new_pos.push([
                    0.375 * (pos[u][0] + pos[v][0]) + 0.125 * (pos[o0][0] + pos[o1][0]),
                    0.375 * (pos[u][1] + pos[v][1]) + 0.125 * (pos[o0][1] + pos[o1][1]),
                    0.375 * (pos[u][2] + pos[v][2]) + 0.125 * (pos[o0][2] + pos[o1][2]),
                ]);
                new_uv.push([
                    0.375 * (uv[u][0] + uv[v][0]) + 0.125 * (uv[o0][0] + uv[o1][0]),
                    0.375 * (uv[u][1] + uv[v][1]) + 0.125 * (uv[o0][1] + uv[o1][1]),
                ]);
                new_rel.push(
                    0.375 * (relief[u] + relief[v]) + 0.125 * (relief[o0] + relief[o1]),
                );
            } else {
                new_pos.push([
                    0.5 * (pos[u][0] + pos[v][0]),
                    0.5 * (pos[u][1] + pos[v][1]),
                    0.5 * (pos[u][2] + pos[v][2]),
                ]);
                new_uv.push([
                    0.5 * (uv[u][0] + uv[v][0]),
                    0.5 * (uv[u][1] + uv[v][1]),
                ]);
                new_rel.push(0.5 * (relief[u] + relief[v]));
            }
        }

        // 3. Emit 4 CCW child triangles per parent triangle
        let mut new_tris = Vec::with_capacity(tris.len() * 4);
        for &[a, b, c] in &tris {
            let k_ab = if a < b { (a, b) } else { (b, a) };
            let k_bc = if b < c { (b, c) } else { (c, b) };
            let k_ca = if c < a { (c, a) } else { (a, c) };
            if let (Some(&mab), Some(&mbc), Some(&mca)) = (
                edge_mid.get(&k_ab),
                edge_mid.get(&k_bc),
                edge_mid.get(&k_ca),
            ) {
                new_tris.push([a, mab, mca]);
                new_tris.push([mab, b, mbc]);
                new_tris.push([mca, mbc, c]);
                new_tris.push([mab, mbc, mca]);
            }
        }

        pos = new_pos;
        uv = new_uv;
        relief = new_rel;
        tris = new_tris;
    }
    (pos, uv, relief, tris)
}

/// Computes canonical rest garment `(u, v)` coordinates (`u in [-1, 1]` hem->collar,
/// `v in [-1, 1]` right-cuff->left-cuff, torso `|v| <= 0.52`) for the 104-vertex conformal
/// children's T-shirt mesh so tailored collar trim, cuff/hem bands & front stripes track folds!
fn canonical_tshirt_rest_uv(n_verts: usize) -> Option<Vec<[f32; 2]>> {
    if n_verts != 104 {
        return None;
    }
    let ys_norm: [f32; 9] = [-0.52, -0.405, -0.29, -0.175, 0.0, 0.175, 0.29, 0.405, 0.52];
    let mut uv = Vec::with_capacity(104);
    for r in 0..9usize {
        let u_base = -1.0 + 2.0 * (r as f32 / 8.0);
        for c in 0..9usize {
            if r == 8 && c == 4 {
                continue;
            }
            let mut u = u_base;
            let mut v = ys_norm[c];
            if r == 8 {
                if c == 0 || c == 8 {
                    u -= 0.08;
                } else if c == 1 || c == 7 {
                    u -= 0.04;
                } else if c == 3 || c == 5 {
                    v *= 1.15;
                    u -= 0.02;
                }
            } else if r == 7 && c == 4 {
                u += 0.03;
            } else if r == 7 && (c == 3 || c == 5) {
                u += 0.08;
                v *= 0.92;
            }
            uv.push([u, v]);
        }
    }
    // Left sleeve (80..92) and right sleeve (92..104)
    for sgn in [1.0f32, -1.0f32] {
        for s in 1..=3usize {
            let t = s as f32 / 3.0;
            let v_base = sgn * (0.52 + 0.48 * t);
            let u_bot = 0.25 - 0.18 * t;
            let u_top = 0.92 - 0.26 * t;
            for j in 0..4usize {
                let frac = j as f32 / 3.0;
                let u = u_bot + frac * (u_top - u_bot);
                let v = v_base - sgn * (1.0 - frac) * 0.10 * t;
                uv.push([u, v]);
            }
        }
    }
    debug_assert_eq!(uv.len(), 104);
    Some(uv)
}

/// Skins an explicit 2D continuum cloth triangle mesh into tailored, 2-level Loop-subdivided
/// multi-part woven cotton garment meshes (`BodyFront`, `BodyBack`, `RibbedTrim`, `ChestAccent`).
fn skin_explicit_cloth_parts_internal(
    nodes: &[[f32; 3]],
    triangles: &[[u32; 3]],
    relief: &[f32],
    thickness_m: f32,
    subdiv_levels: usize,
) -> Vec<(ClothPartKind, Vec<f32>, Vec<f32>, Vec<u32>)> {
    let n_raw = nodes.len();
    if n_raw < 3 || triangles.is_empty() {
        return Vec::new();
    }
    let has_tshirt_uv = n_raw == 104 && triangles.len() == 162;
    let init_uv = canonical_tshirt_rest_uv(n_raw).unwrap_or_else(|| vec![[0.0, 0.0]; n_raw]);
    let init_rel: Vec<f32> = (0..n_raw)
        .map(|i| relief.get(i).copied().unwrap_or(0.0).clamp(0.0, 0.006))
        .collect();

    let (sub_pos, sub_uv, sub_rel, sub_tris) = loop_subdivide_cloth(
        nodes.to_vec(),
        init_uv,
        init_rel,
        triangles.to_vec(),
        subdiv_levels,
    );
    let n_verts = sub_pos.len();
    if n_verts < 3 || sub_tris.is_empty() {
        return Vec::new();
    }

    // Area-weighted smooth per-vertex normals on the subdivided curved surface
    let mut nrm_acc = vec![[0.0f32; 3]; n_verts];
    let mut directed_edges =
        std::collections::HashSet::<(u32, u32)>::with_capacity(sub_tris.len() * 3);
    for &[a, b, c] in &sub_tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n_verts || ib >= n_verts || ic >= n_verts {
            continue;
        }
        directed_edges.insert((a, b));
        directed_edges.insert((b, c));
        directed_edges.insert((c, a));
        let pa = sub_pos[ia];
        let pb = sub_pos[ib];
        let pc = sub_pos[ic];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for idx_v in [ia, ib, ic] {
            nrm_acc[idx_v][0] += cr[0];
            nrm_acc[idx_v][1] += cr[1];
            nrm_acc[idx_v][2] += cr[2];
        }
    }
    let mut smooth_nrm = vec![[0.0f32, 0.0, 1.0]; n_verts];
    for i in 0..n_verts {
        let v = nrm_acc[i];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len > 1e-7 {
            smooth_nrm[i] = [v[0] / len, v[1] / len, v[2] / len];
        }
    }

    // Thin woven-cotton knit half-thickness (~1.7mm full slab) prevents plastic-slab bowtie clipping
    // while keeping 100% of flat cloth cleanly elevated above the 0.4mm painted workbench zones!
    let half_t = (thickness_m * 0.25).clamp(0.0008, 0.0014);
    let mut top_pos = Vec::with_capacity(n_verts);
    let mut bot_pos = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        let p = sub_pos[i];
        let n = smooth_nrm[i];
        let rel = sub_rel[i] * 0.28;
        let ht = half_t + rel;
        top_pos.push([p[0] + n[0] * ht, p[1] + n[1] * ht, p[2] + n[2] * ht]);
        bot_pos.push([p[0] - n[0] * half_t, p[1] - n[1] * half_t, p[2] - n[2] * half_t]);
    }

    struct PartBuf {
        kind: ClothPartKind,
        pos: Vec<f32>,
        nrm: Vec<f32>,
        idx: Vec<u32>,
        vmap: std::collections::HashMap<u32, u32>,
    }
    impl PartBuf {
        fn new(kind: ClothPartKind) -> Self {
            Self {
                kind,
                pos: Vec::new(),
                nrm: Vec::new(),
                idx: Vec::new(),
                vmap: std::collections::HashMap::new(),
            }
        }
        fn push_vert(&mut self, key: u32, p: [f32; 3], n: [f32; 3]) -> u32 {
            if let Some(&id) = self.vmap.get(&key) {
                return id;
            }
            let id = (self.pos.len() / 3) as u32;
            self.pos.extend_from_slice(&p);
            self.nrm.extend_from_slice(&n);
            self.vmap.insert(key, id);
            id
        }
        fn push_tri(&mut self, k0: u32, p0: [f32; 3], n0: [f32; 3], k1: u32, p1: [f32; 3], n1: [f32; 3], k2: u32, p2: [f32; 3], n2: [f32; 3]) {
            let i0 = self.push_vert(k0, p0, n0);
            let i1 = self.push_vert(k1, p1, n1);
            let i2 = self.push_vert(k2, p2, n2);
            self.idx.extend_from_slice(&[i0, i1, i2]);
        }
    }

    let mut b_front = PartBuf::new(ClothPartKind::BodyFront);
    let mut b_back = PartBuf::new(ClothPartKind::BodyBack);
    let mut b_trim = PartBuf::new(ClothPartKind::RibbedTrim);
    let mut b_accent = PartBuf::new(ClothPartKind::ChestAccent);

    let is_trim_uv = |cu: f32, cv: f32| -> bool {
        if !has_tshirt_uv {
            return false;
        }
        // Smooth U-shaped ribbed crew-neck collar ring + stitched sleeve cuffs + bottom hem
        let du = (cu - 1.00) / 0.27;
        let dv = cv / 0.29;
        (du * du + dv * dv <= 1.0) || cv.abs() >= 0.885 || cu <= -0.885
    };
    let is_accent_uv = |cu: f32, cv: f32| -> bool {
        if !has_tshirt_uv {
            return false;
        }
        // Classic Uniqlo/Muji Kids twin horizontal varsity chest stripes on front torso
        cv.abs() <= 0.495 && ((cu >= 0.22 && cu <= 0.34) || (cu >= 0.02 && cu <= 0.13))
    };

    let off = n_verts as u32;
    for &[a, b, c] in &sub_tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n_verts || ib >= n_verts || ic >= n_verts {
            continue;
        }
        let cu = (sub_uv[ia][0] + sub_uv[ib][0] + sub_uv[ic][0]) / 3.0;
        let cv = (sub_uv[ia][1] + sub_uv[ib][1] + sub_uv[ic][1]) / 3.0;
        let trim = is_trim_uv(cu, cv);
        let accent = !trim && is_accent_uv(cu, cv);

        // Front (+CCW)
        let front_buf = if trim {
            &mut b_trim
        } else if accent {
            &mut b_accent
        } else {
            &mut b_front
        };
        front_buf.push_tri(
            a, top_pos[ia], smooth_nrm[ia],
            b, top_pos[ib], smooth_nrm[ib],
            c, top_pos[ic], smooth_nrm[ic],
        );

        // Back (flipped CCW, underside cotton knit)
        let back_buf = if trim { &mut b_trim } else { &mut b_back };
        let na_b = [-smooth_nrm[ia][0], -smooth_nrm[ia][1], -smooth_nrm[ia][2]];
        let nb_b = [-smooth_nrm[ib][0], -smooth_nrm[ib][1], -smooth_nrm[ib][2]];
        let nc_b = [-smooth_nrm[ic][0], -smooth_nrm[ic][1], -smooth_nrm[ic][2]];
        back_buf.push_tri(
            off + a, bot_pos[ia], na_b,
            off + c, bot_pos[ic], nc_b,
            off + b, bot_pos[ib], nb_b,
        );
    }

    // Welded crisp perimeter side walls along cuffs, neckline, armpits & hem
    for &(a, b) in &directed_edges {
        if directed_edges.contains(&(b, a)) {
            continue;
        }
        let (ia, ib) = (a as usize, b as usize);
        let cu = 0.5 * (sub_uv[ia][0] + sub_uv[ib][0]);
        let cv = 0.5 * (sub_uv[ia][1] + sub_uv[ib][1]);
        let buf = if is_trim_uv(cu, cv) { &mut b_trim } else { &mut b_front };
        let p_ta = top_pos[ia];
        let p_tb = top_pos[ib];
        let p_ba = bot_pos[ia];
        let p_bb = bot_pos[ib];
        let e1 = [p_ba[0] - p_ta[0], p_ba[1] - p_ta[1], p_ba[2] - p_ta[2]];
        let e2 = [p_bb[0] - p_ta[0], p_bb[1] - p_ta[1], p_bb[2] - p_ta[2]];
        let mut sn = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let slen = (sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]).sqrt();
        if slen > 1e-7 {
            sn = [sn[0] / slen, sn[1] / slen, sn[2] / slen];
        } else {
            sn = smooth_nrm[ia];
        }
        let base_k = off * 2 + (buf.idx.len() as u32);
        buf.push_tri(base_k, p_ta, sn, base_k + 1, p_ba, sn, base_k + 2, p_bb, sn);
        buf.push_tri(base_k, p_ta, sn, base_k + 2, p_bb, sn, base_k + 3, p_tb, sn);
    }

    [b_front, b_back, b_trim, b_accent]
        .into_iter()
        .filter(|b| !b.idx.is_empty())
        .map(|b| (b.kind, b.pos, b.nrm, b.idx))
        .collect()
}

/// Skins an explicit 2D continuum cloth triangle mesh into a single merged smooth-shaded mesh
/// (used by the software renderer and thumbnail snapshots; benefits from Loop subdivision!).
fn skin_explicit_cloth_mesh(
    nodes: &[[f32; 3]],
    triangles: &[[u32; 3]],
    relief: &[f32],
    thickness_m: f32,
) -> Option<(Vec<f32>, Vec<f32>, Vec<u32>)> {
    let parts = skin_explicit_cloth_parts_internal(nodes, triangles, relief, thickness_m, 1);
    if parts.is_empty() {
        return None;
    }
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut idx = Vec::new();
    for (_kind, p, n, ii) in parts {
        let base = (pos.len() / 3) as u32;
        pos.extend_from_slice(&p);
        nrm.extend_from_slice(&n);
        idx.extend(ii.into_iter().map(|v| v + base));
    }
    if idx.is_empty() {
        None
    } else {
        Some((pos, nrm, idx))
    }
}

/// Skins a live `LiveClothState` into multi-part tailored woven-cotton garment sub-meshes
/// (`BodyFront`, `BodyBack`, `RibbedTrim`, `ChestAccent`) with 2-level Loop Subdivision
/// (`2,592` smooth curved triangles per T-shirt) for native Metal 3D studio rendering.
pub fn skin_draped_cloth_parts(
    cloth: &LiveClothState,
    subdiv: usize,
) -> Vec<(ClothPartKind, Vec<f32>, Vec<f32>, Vec<u32>)> {
    if !cloth.triangles.is_empty() {
        return skin_explicit_cloth_parts_internal(
            &cloth.nodes,
            &cloth.triangles,
            &cloth.vertex_relief_m,
            cloth.thickness_m,
            subdiv.clamp(1, 2),
        );
    }
    match skin_draped_cloth_mesh(cloth, subdiv) {
        Some((pos, nrm, idx)) => vec![(ClothPartKind::BodyFront, pos, nrm, idx)],
        None => Vec::new(),
    }
}

/// Skins a live `LiveClothState` (`3×3` Nexus articulated cloth, dense MuJoCo grid, or explicit
/// conformal garment triangle mesh) into a smooth double-sided garment-shaped world-space triangle
/// mesh `(positions_xyz, normals_xyz, indices)` ready for Metal GPU upload or software rendering.
pub fn skin_draped_cloth_mesh(
    cloth: &LiveClothState,
    subdiv: usize,
) -> Option<(Vec<f32>, Vec<f32>, Vec<u32>)> {
    if !cloth.triangles.is_empty() {
        return skin_explicit_cloth_mesh(
            &cloth.nodes,
            &cloth.triangles,
            &cloth.vertex_relief_m,
            cloth.thickness_m,
        );
    }
    let cols = cloth.grid[0].max(2) as usize;
    let rows = cloth.grid[1].max(2) as usize;
    if cloth.nodes.len() < cols * rows {
        return None;
    }
    let kind = infer_garment_silhouette(&cloth.name);
    let smooth_coarse = cols < 7 && rows < 7;
    // Shaped garments (T-shirt, pants, shorts) sample at 25x25 so sleeves, crew-neck collar,
    // and trouser legs render crisply while following every real MuJoCo/Nexus fabric fold!
    let (nx, ny) = if kind != GarmentSilhouette::Towel {
        (25usize, 25usize)
    } else if cols >= 8 || rows >= 8 {
        (cols, rows)
    } else {
        let sub = subdiv.max(2);
        (((cols - 1) * sub) + 1, ((rows - 1) * sub) + 1)
    };

    let mut grid_pts = vec![[0.0f32; 3]; nx * ny];
    let mut grid_relief = vec![0.0f32; nx * ny];
    if nx == cols && ny == rows && kind == GarmentSilhouette::Towel {
        for j in 0..ny {
            let v = j as f32 / (ny - 1) as f32;
            for i in 0..nx {
                let u = i as f32 / (nx - 1) as f32;
                let k = j * nx + i;
                grid_pts[k] = cloth.nodes[k];
                grid_relief[k] = garment_uv_mask_and_relief(kind, u, v).1;
            }
        }
    } else {
        for j in 0..ny {
            let v = j as f32 / (ny - 1) as f32;
            for i in 0..nx {
                let u = i as f32 / (nx - 1) as f32;
                let k = j * nx + i;
                grid_pts[k] = sample_cloth_grid(cols, rows, &cloth.nodes, u, v, smooth_coarse);
                grid_relief[k] = garment_uv_mask_and_relief(kind, u, v).1;
            }
        }
    }

    // Compute smooth per-vertex normals on the cloth surface
    let mut grid_nrm = vec![[0.0f32, 0.0, 1.0]; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let i0 = i.saturating_sub(1);
            let i1 = (i + 1).min(nx - 1);
            let j0 = j.saturating_sub(1);
            let j1 = (j + 1).min(ny - 1);
            let a = grid_pts[j * nx + i0];
            let b = grid_pts[j * nx + i1];
            let c = grid_pts[j0 * nx + i];
            let d = grid_pts[j1 * nx + i];
            let du = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let dv = [d[0] - c[0], d[1] - c[1], d[2] - c[2]];
            let cr = [
                du[1] * dv[2] - du[2] * dv[1],
                du[2] * dv[0] - du[0] * dv[2],
                du[0] * dv[1] - du[1] * dv[0],
            ];
            let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if len > 1e-6 {
                grid_nrm[j * nx + i] = [cr[0] / len, cr[1] / len, cr[2] / len];
            }
        }
    }

    let half_t = (cloth.thickness_m * 0.5).clamp(0.0025, 0.010);
    let n_verts = nx * ny;
    let mut pos = Vec::with_capacity(n_verts * 2 * 3);
    let mut nrm = Vec::with_capacity(n_verts * 2 * 3);
    // Top sheet (with subtle collar/hem relief)
    for k in 0..n_verts {
        let p = grid_pts[k];
        let n = grid_nrm[k];
        let ht = half_t + grid_relief[k];
        pos.extend_from_slice(&[p[0] + n[0] * ht, p[1] + n[1] * ht, p[2] + n[2] * ht]);
        nrm.extend_from_slice(&n);
    }
    // Bottom sheet (reversed normal so cloth is solid double-sided from any camera angle)
    for k in 0..n_verts {
        let p = grid_pts[k];
        let n = grid_nrm[k];
        pos.extend_from_slice(&[p[0] - n[0] * half_t, p[1] - n[1] * half_t, p[2] - n[2] * half_t]);
        nrm.extend_from_slice(&[-n[0], -n[1], -n[2]]);
    }

    let cx_cells = nx - 1;
    let cy_cells = ny - 1;
    let mut active = vec![false; cx_cells * cy_cells];
    for j in 0..cy_cells {
        let vc = (j as f32 + 0.5) / cy_cells as f32;
        for i in 0..cx_cells {
            let uc = (i as f32 + 0.5) / cx_cells as f32;
            active[j * cx_cells + i] = garment_uv_mask_and_relief(kind, uc, vc).0;
        }
    }

    let off = n_verts as u32;
    let mut idx = Vec::with_capacity(cx_cells * cy_cells * 12);
    for j in 0..cy_cells {
        for i in 0..cx_cells {
            if !active[j * cx_cells + i] {
                continue;
            }
            let a = (j * nx + i) as u32;
            let b = (j * nx + i + 1) as u32;
            let c = ((j + 1) * nx + i) as u32;
            let d = ((j + 1) * nx + i + 1) as u32;
            // Top
            idx.extend_from_slice(&[a, b, d, a, d, c]);
            // Bottom (flipped winding)
            idx.extend_from_slice(&[off + a, off + d, off + b, off + a, off + c, off + d]);
            // Close exposed garment contour edges (hem, sleeves, collar, trouser legs)
            if j == 0 || !active[(j - 1) * cx_cells + i] {
                idx.extend_from_slice(&[a, off + a, off + b, a, off + b, b]);
            }
            if j + 1 == cy_cells || !active[(j + 1) * cx_cells + i] {
                idx.extend_from_slice(&[d, off + d, off + c, d, off + c, c]);
            }
            if i == 0 || !active[j * cx_cells + (i - 1)] {
                idx.extend_from_slice(&[c, off + c, off + a, c, off + a, a]);
            }
            if i + 1 == cx_cells || !active[j * cx_cells + (i + 1)] {
                idx.extend_from_slice(&[b, off + b, off + d, b, off + d, d]);
            }
        }
    }
    if idx.is_empty() {
        return None;
    }
    Some((pos, nrm, idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_library_generates_valid_meshes_for_every_preset() {
        for preset in BUILTIN_OBJECT_LIBRARY {
            let m = generate_procedural_mesh(
                preset.shape,
                Some(preset.id),
                preset.default_dims_m,
                Some(preset.default_color),
            );
            if matches!(
                preset.shape,
                NexusObjectShape::Cylinder
                    | NexusObjectShape::Sphere
                    | NexusObjectShape::Capsule
                    | NexusObjectShape::HollowBin
                    | NexusObjectShape::Mesh
            ) || preset.id == "hardcover_book"
            {
                let mesh = m.unwrap_or_else(|| panic!("preset {} should generate mesh", preset.id));
                assert!(!mesh.vertices.is_empty(), "{}", preset.id);
                assert_eq!(mesh.triangles.len(), mesh.colors.len(), "{}", preset.id);
            }
        }
        for furn in ["sofa", "bedroom_chair", "bookshelf", "wooden_drawer", "coffee_table"] {
            let fc = furniture_colliders(furn, [0.80, 0.55, 0.65]);
            assert!(fc.len() >= 4, "furniture {furn} should build compound colliders");
        }
    }

    #[test]
    fn all_movable_presets_fit_adora_nano_gripper() {
        for preset in BUILTIN_OBJECT_LIBRARY {
            if !preset.movable
                || matches!(
                    preset.shape,
                    NexusObjectShape::SoftCloth | NexusObjectShape::HollowBin
                )
            {
                continue;
            }
            let min_xy = preset.default_dims_m[0].min(preset.default_dims_m[1]);
            assert!(
                min_xy <= 0.055,
                "preset {} narrowest horizontal grasp axis {:.3}m exceeds Adora Nano gripper jaw limit 0.055m",
                preset.id,
                min_xy
            );
            assert!(
                preset.mass_kg <= 0.12,
                "preset {} mass {:.3}kg too heavy for Adora Nano 1Nm gripper",
                preset.id,
                preset.mass_kg
            );
        }
    }

    #[test]
    fn hollow_bin_has_five_walls_with_open_interior() {
        let cols = hollow_bin_colliders([0.50, 0.40, 0.28], 0.022);
        assert_eq!(cols.len(), 5);
        assert_eq!(cols[0].name, "bin_floor");
        assert!(cols[0].size_m[2] < 0.04);
    }

    #[test]
    fn skin_draped_cloth_produces_double_sided_mesh() {
        let mut nodes = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                let x = (c as f32 - 1.0) * 0.05;
                let y = (r as f32 - 1.0) * 0.05;
                // Center lifted 0.12m, edges drape down!
                let z = if r == 1 && c == 1 { 0.14 } else { 0.04 };
                nodes.push([x, y, z]);
            }
        }
        let cloth = LiveClothState {
            name: "T-Shirt".into(),
            grid: [3, 3],
            thickness_m: 0.012,
            nodes,
            triangles: Vec::new(),
            vertex_relief_m: Vec::new(),
        };
        let (pos, nrm, idx) = skin_draped_cloth_mesh(&cloth, 3).expect("skinned cloth");
        assert_eq!(pos.len(), nrm.len());
        assert!(idx.len() >= 36 * 12);

        let (tv, tt, tr) = build_conformal_tshirt_pattern(0.25, 0.34);
        let explicit = LiveClothState {
            name: "Sky Kids T-Shirt".into(),
            grid: [0, 0],
            thickness_m: 0.007,
            nodes: tv,
            triangles: tt,
            vertex_relief_m: tr,
        };
        let (epos, enrm, eidx) = skin_draped_cloth_mesh(&explicit, 2).expect("conformal tshirt");
        assert_eq!(epos.len(), enrm.len());
        assert!(eidx.len() > 600);
    }

    #[test]
    fn survey_prefixed_ids_resolve_presets_and_furniture_colliders() {
        assert_eq!(canonical_preset_id("tidybot-wooden-drawer"), "wooden_drawer");
        assert_eq!(lookup_preset("tidybot-teddy-bear").map(|p| p.id), Some("teddy_bear"));
        assert_eq!(lookup_preset("tidybot-tshirt-cloth").map(|p| p.id), Some("tshirt_cloth"));
        assert!(furniture_colliders("tidybot-wooden-drawer", [0.46, 0.34, 0.38]).len() >= 4);
    }
}
