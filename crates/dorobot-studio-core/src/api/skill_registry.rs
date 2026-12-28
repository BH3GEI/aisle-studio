//! Unified Skill Registry combining all three AISLE Studio skill sources:
//! 1. Frozen / Gate-verified / Trial-distilled Dora 1.1.0 atomic skills (`DoraFrozen`)
//! 2. Installed Octos / SPEC skill packages (`SpecPackage`)
//! 3. Compiled-in deterministic Nexus3D baseline controllers (`BuiltinBaseline`)
//!
//! All entries carry a canonical SHA-256 content digest, robot observation/action-unit
//! contract, and verification tier. Selection pins persist to `<aisle_root>/spec-skills/selected-{robot}.json`
//! with backward compatibility for legacy SPEC pin files, and `lock()` fails closed whenever
//! on-disk content no longer matches the pinned digest.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::dora_factory::{self, FrozenDoraSkill};
use super::spec_catalog;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SkillKind {
    DoraFrozen,
    SpecPackage,
    BuiltinBaseline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VerificationTier {
    GateVerified,
    SceneVerified,
    TrialDistilled,
    PackageVerified,
    BuiltinDeterministic,
    DraftUnverified,
    GateFailed,
}

impl VerificationTier {
    pub fn is_pinnable(self) -> bool {
        !matches!(
            self,
            Self::DraftUnverified | Self::GateFailed | Self::TrialDistilled
        )
    }

    pub fn from_dora_str(raw: &str, passed: bool, gate_trials: Option<usize>) -> Self {
        match raw {
            "gate-verified" if passed => Self::GateVerified,
            "scene-verified" if passed => Self::SceneVerified,
            "trial-distilled" => Self::DraftUnverified,
            "gate-failed" => Self::GateFailed,
            "draft-unverified" => Self::DraftUnverified,
            _ if passed && gate_trials.is_some_and(|n| n > 1) => Self::GateVerified,
            _ if passed => Self::SceneVerified,
            _ => Self::DraftUnverified,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::GateVerified => "gate-verified",
            Self::SceneVerified => "scene-verified",
            Self::TrialDistilled => "trial-distilled",
            Self::PackageVerified => "package-verified",
            Self::BuiltinDeterministic => "builtin-deterministic",
            Self::DraftUnverified => "draft-unverified",
            Self::GateFailed => "gate-failed",
        }
    }

    pub fn label(self, zh: bool) -> &'static str {
        match (self, zh) {
            (Self::GateVerified, true) => "门禁验收已冻结",
            (Self::GateVerified, false) => "Gate Verified",
            (Self::SceneVerified, true) => "场景验收已冻结",
            (Self::SceneVerified, false) => "Scene Verified",
            (Self::TrialDistilled, true) => "试次自动蒸馏",
            (Self::TrialDistilled, false) => "Trial Distilled",
            (Self::PackageVerified, true) => "SPEC 签名校验",
            (Self::PackageVerified, false) => "SPEC Verified",
            (Self::BuiltinDeterministic, true) => "内置确定性基线",
            (Self::BuiltinDeterministic, false) => "Built-in Baseline",
            (Self::DraftUnverified, true) => "草稿（待门禁验收）",
            (Self::DraftUnverified, false) => "Draft (Unverified)",
            (Self::GateFailed, true) => "门禁未通过",
            (Self::GateFailed, false) => "Gate Failed",
        }
    }

    fn sort_rank(self) -> u8 {
        match self {
            Self::GateVerified => 0,
            Self::SceneVerified => 1,
            Self::TrialDistilled => 2,
            Self::PackageVerified => 3,
            Self::BuiltinDeterministic => 4,
            Self::DraftUnverified => 5,
            Self::GateFailed => 6,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateSummary {
    pub passed_count: Option<usize>,
    pub trials: Option<usize>,
    pub pass_rate: Option<f64>,
    pub gate_ratio: Option<f64>,
    pub ticks: u64,
    pub sim_time_s: f64,
    pub contacts_count: usize,
    pub tilt_deg: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "runtime", rename_all = "kebab-case")]
pub enum SkillExecution {
    Dora {
        scenario_id: String,
        skill_dir: PathBuf,
        scenario_path: Option<PathBuf>,
        skill_code_path: PathBuf,
        dataflow_path: PathBuf,
        binary_path: Option<PathBuf>,
        atomic_services: Vec<String>,
        #[serde(default)]
        crystallized_skills: Vec<String>,
    },
    Spec {
        package_root: PathBuf,
        verb: String,
        main_sha256: String,
    },
    Baseline {
        /// "table-transfer" | "visual-approach" | "standing-inspection" | "joint-inspection"
        controller_kind: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkillEntry {
    pub id: String,
    pub kind: SkillKind,
    pub source: String,
    pub name: String,
    pub title: String,
    pub version: String,
    pub description: String,
    pub robot: String,
    pub sensors: Vec<String>,
    pub action_units: Vec<String>,
    pub package_sha256: String,
    pub verification_tier: VerificationTier,
    pub outer_agent: Option<String>,
    pub gate: Option<GateSummary>,
    pub execution: SkillExecution,
    /// Preserves the exact legacy `spec_catalog` package JSON for SPEC qualification compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_spec_package: Option<Value>,
}

/// Map built-in scenario / baseline IDs to concise, user-friendly display titles
/// (keeping user-authored custom task titles intact).
pub fn friendly_scenario_title(id: &str, raw_title: &str, zh: bool) -> String {
    match (id, zh) {
        ("01_slalom_inspect", true) => "多障碍绕行与信标巡检".into(),
        ("01_slalom_inspect", false) => "Multi-Obstacle Slalom & Inspection".into(),
        ("02_push_clear_crate", true) => "推重箱子（12 cm 不可抓取黄箱）".into(),
        ("02_push_clear_crate", false) => "Push Heavy 12 cm Crate".into(),
        ("03_sort_two_zones", true) => "混合整理（抓红块上桌 + 推黄箱到东区）".into(),
        ("03_sort_two_zones", false) => "Hybrid Sort: Pick Red + Push Crate".into(),
        ("04_blind_rotated_table", true) => "纯视觉放置（旋转 12° 木桌）".into(),
        ("04_blind_rotated_table", false) => "Pure-RGB Pick-and-Place (12° Table)".into(),
        ("05_narrow_gate_cyan_beacon", true) => "S 型窄门绕障与信标识别".into(),
        ("05_narrow_gate_cyan_beacon", false) => "Narrow-Gate Slalom & Beacon Check".into(),
        ("06_dual_color_select_to_table", true) => "多色分拣（避开干扰物只抓绿块）".into(),
        ("06_dual_color_select_to_table", false) => "Selective Color Pick (Green Cube)".into(),
        ("07_tidybot_living_room_sort", true) => {
            "客厅多物体整理（TidyBot · 4 项整理 + 避让玩具）".into()
        }
        ("07_tidybot_living_room_sort", false) => {
            "TidyBot Living Room Sort (4 Active + Pet Toy)".into()
        }
        ("08_tidybot_personalized_flip", true) => {
            "客厅个性化整理（TidyBot · 用户 B 偏好）".into()
        }
        ("08_tidybot_personalized_flip", false) => {
            "TidyBot Personalized Flip (User B)".into()
        }
        ("tidybot_01_laundry_sort", true) => {
            "TidyBot 场景 1 · 深浅衣物双篮分类".into()
        }
        ("tidybot_01_laundry_sort", false) => {
            "TidyBot S1 · Laundry Light vs Dark Sort".into()
        }
        ("tidybot_02_toys_table_box", true) => {
            "TidyBot 场景 2 · 魔方放桌 + 玩具抛投进箱".into()
        }
        ("tidybot_02_toys_table_box", false) => {
            "TidyBot S2 · Rubik's Place + Toys Toss".into()
        }
        ("tidybot_03_three_shelves", true) => {
            "TidyBot 场景 3 · 三分格货架精细分类（果/木/工具）".into()
        }
        ("tidybot_03_three_shelves", false) => {
            "TidyBot S3 · Three-Section Shelf Sort".into()
        }
        ("tidybot_04_clothes_bags_snacks", true) => {
            "TidyBot 场景 4 · 衣物/包袋/零食三路放+抛".into()
        }
        ("tidybot_04_clothes_bags_snacks", false) => {
            "TidyBot S4 · Clothes, Bags & Snacks (Place+Toss)".into()
        }
        ("tidybot_05_recycling_trash_utensils", true) => {
            "TidyBot 场景 5 · 回收罐抛投 + 垃圾/餐具/袋四路整理".into()
        }
        ("tidybot_05_recycling_trash_utensils", false) => {
            "TidyBot S5 · Recycling, Trash, Bags & Utensils".into()
        }
        ("tidybot_06_study_bedroom_drawer", true) => {
            "TidyBot 场景 6 · 书房卧室四路收纳（画笔/衣/玩偶/手套）".into()
        }
        ("tidybot_06_study_bedroom_drawer", false) => {
            "TidyBot S6 · Study & Bedroom 4-Way Sort".into()
        }
        ("tidybot_07_wardrobe_5way", true) => {
            "TidyBot 场景 7 · 衣帽间五路全收纳（帽/袜抛/鞋/衣/玩偶）".into()
        }
        ("tidybot_07_wardrobe_5way", false) => {
            "TidyBot S7 · 5-Way Wardrobe & Bedroom Cleanup".into()
        }
        ("tidybot_08_full_5way_sort", true) => {
            "TidyBot 场景 8 · 客厅五路综合基准（3 抛投 + 2 轻放）".into()
        }
        ("tidybot_08_full_5way_sort", false) => {
            "TidyBot S8 · Full 5-Way Benchmark (3x Toss + 2x Place)".into()
        }
        ("tidybot_10_bimanual_tshirt_fold", true) => {
            "双臂叠衣 · 3件儿童T恤整理入干净区（MuJoCo 3.11）".into()
        }
        ("tidybot_10_bimanual_tshirt_fold", false) => {
            "Bimanual Laundry · Fold 3 Kids T-Shirts & Push to Clean Zone (MuJoCo)".into()
        }
        ("collect_cubes_onto_table", true) => "收拾地面方块上桌".into(),
        ("collect_cubes_onto_table", false) => "Collect Cubes onto Table".into(),
        ("table-transfer", true) => "基础桌面抓放模板".into(),
        ("table-transfer", false) => "Table Transfer Baseline".into(),
        ("visual-approach", true) => "纯视觉靠近目标".into(),
        ("visual-approach", false) => "Visual Approach Baseline".into(),
        ("joint-inspection", true) => "单关节自检（PD）".into(),
        ("joint-inspection", false) => "Joint Inspection (PD)".into(),
        ("standing-inspection", true) => "双足站立平衡自检".into(),
        ("standing-inspection", false) => "Standing Balance Inspection".into(),
        _ => {
            let trimmed = raw_title.trim();
            if !trimmed.is_empty() {
                trimmed.to_owned()
            } else if !id.trim().is_empty() {
                id.trim().replace('_', " ")
            } else {
                String::new()
            }
        }
    }
}

/// Plain-language 1-sentence description of what a built-in example or baseline does.
pub fn friendly_scenario_summary(id: &str, zh: bool) -> Option<&'static str> {
    match (id, zh) {
        ("01_slalom_inspect", true) => Some("自主规划无碰撞路径绕过多道墙体障碍，抵达并视觉确认黄色信标。"),
        ("01_slalom_inspect", false) => Some("Plans a collision-free slalom path around barriers to inspect the yellow beacon."),
        ("02_push_clear_crate", true) => Some("识别超出夹爪张口的 12 cm 重黄箱，改用机械臂低位平推到目标区域。"),
        ("02_push_clear_crate", false) => Some("Pushes an oversized 12 cm yellow crate that exceeds gripper width into the target zone."),
        ("03_sort_two_zones", true) => Some("先抓起红色方块放到木桌上，再切换推箱动作把大黄箱推入东侧区域。"),
        ("03_sort_two_zones", false) => Some("Picks the red cube onto the table, then switches to pushing the heavy crate east."),
        ("04_blind_rotated_table", true) => Some("仅凭机载摄像头检测旋转 12° 的桌沿，自适应对准角度并将方块放稳。"),
        ("04_blind_rotated_table", false) => Some("Uses onboard RGB only to align perpendicular to a 12° rotated table and place the cube."),
        ("05_narrow_gate_cyan_beacon", true) => Some("穿过连续 S 型窄门走廊，在青色与紫色信标中精准辨识并巡检目标。"),
        ("05_narrow_gate_cyan_beacon", false) => Some("Navigates a narrow S-chicane corridor and distinguishes cyan vs purple beacons."),
        ("06_dual_color_select_to_table", true) => Some("在红、蓝干扰方块中只挑选绿色方块抓取并放上桌面，不误碰其他方块。"),
        ("06_dual_color_select_to_table", false) => Some("Selectively picks only the green cube onto the table while leaving red/blue distractors."),
        ("07_tidybot_living_room_sort", true) => Some("红、蓝积木分放茶几左右两侧，绿罐放厨房边柜，黄洗衣箱推进洗衣区，全程避开 6 件家具和紫色宠物玩具。"),
        ("07_tidybot_living_room_sort", false) => Some("Sorts red/blue toys to Coffee Table, green tin to Sideboard, pushes yellow crate to Laundry Zone, leaving pet toy untouched."),
        ("08_tidybot_personalized_flip", true) => Some("同一间客厅切换用户 B 的个性化收纳规则（物体归属互换），检验策略泛化能力。"),
        ("08_tidybot_personalized_flip", false) => Some("Same living room with User B flipped sorting preferences to test personalized generalization."),
        ("tidybot_01_laundry_sort", true) => Some("按浅色/深色衣物偏好分放至草编洗衣篮与白色洗衣篮，全程避开沙发。"),
        ("tidybot_01_laundry_sort", false) => Some("Sorts light clothing to Seagrass Laundry Basket and dark clothing to White Laundry Basket."),
        ("tidybot_02_toys_table_box", true) => Some("魔方轻放上茶几，其他玩具采用真实物理抛投（Toss）落入塑料收纳箱。"),
        ("tidybot_02_toys_table_box", false) => Some("Places Rubik's cubes on Coffee Table and tosses other toys into Plastic Storage Box."),
        ("tidybot_03_three_shelves", true) => Some("水果放左格、木块放中格、工具分槽放右格，验证三联货架精细横向定位。"),
        ("tidybot_03_three_shelves", false) => Some("Places fruit on Left Shelf, wooden block on Middle Shelf, and tools on Right Shelf."),
        ("tidybot_04_clothes_bags_snacks", true) => Some("衣物放白篮、包袋放南侧沙发、两份零食抛投入黑收纳箱，三向多高度协同。"),
        ("tidybot_04_clothes_bags_snacks", false) => Some("Places clothes in White Basket, bag on Sofa, and tosses snacks into Black Storage Box."),
        ("tidybot_05_recycling_trash_utensils", true) => Some("餐具放茶几、纸巾入垃圾桶、汽水罐抛投进回收箱、塑料袋入黑箱，四路分拣。"),
        ("tidybot_05_recycling_trash_utensils", false) => Some("Places utensils on Coffee Table, napkin in Trash, bag in Black Box, and tosses can into Recycling Bin."),
        ("tidybot_06_study_bedroom_drawer", true) => Some("画笔抛投塑料箱、橡胶手套放抽屉、衣物放座椅、玩偶放沙发，四面环绕收纳。"),
        ("tidybot_06_study_bedroom_drawer", false) => Some("Tosses marker into Plastic Box and places gloves in Drawer, shirt on Chair, plush on Sofa."),
        ("tidybot_07_wardrobe_5way", true) => Some("帽子入抽屉、袜子抛投白篮、鞋子入黑箱、衣物入草编篮、玩偶放沙发，五容器全闭环。"),
        ("tidybot_07_wardrobe_5way", false) => Some("5-receptacle wardrobe sort: hat->Drawer, sock(toss)->White Basket, shoe->Black Box, shirt->Seagrass Basket, plush->Sofa."),
        ("tidybot_08_full_5way_sort", true) => Some("普林斯顿 TidyBot 最高复杂度五路基准：汽水罐/零食/水果三路抛投 + 木块/短裤两路轻放。"),
        ("tidybot_08_full_5way_sort", false) => Some("Full 5-way TidyBot benchmark: 3x toss (can/snack/fruit) + 2x place (block->Drawer, clothes->Sofa)."),
        ("tidybot_10_bimanual_tshirt_fold", true) => Some("工作台双臂连续织物折叠：依次把 3 件揉乱的儿童 T 恤摊平、双臂对折与收袖叠方，再平推入右侧绿色干净区。"),
        ("tidybot_10_bimanual_tshirt_fold", false) => Some("Bimanual MuJoCo continuum-cloth folding: unfolds 3 crumpled kids T-shirts on the workbench, folds them neatly, and pushes all 3 into the Clean Zone."),
        ("collect_cubes_onto_table", true) => Some("从单次主流程成功轨迹自动提炼的离线草稿策略，尚未经过多轮随机扰动大考。"),
        ("collect_cubes_onto_table", false) => Some("Auto-distilled draft from a single successful run; pending multi-trial perturbation verification."),
        ("table-transfer", true) => Some("系统内置的确定性桌面抓放保底模板（用于基础演示或对照）。"),
        ("table-transfer", false) => Some("Built-in deterministic table pick-and-place reference controller."),
        ("visual-approach", true) => Some("系统内置的纯机载摄像头视觉靠近模板（用于验证摄像头标定与底盘移动）。"),
        ("visual-approach", false) => Some("Built-in pure onboard-RGB visual approach reference controller."),
        ("joint-inspection", true) => Some("系统内置的单关节 PD 阶跃响应自检（用于排查 URDF 关节限位与驱动）。"),
        ("joint-inspection", false) => Some("Built-in single-joint PD step response test for URDF and actuator checks."),
        ("standing-inspection", true) => Some("系统内置的浮基站立平衡与上肢自检（仅用于 Unitree G1）。"),
        ("standing-inspection", false) => Some("Built-in floating-base standing balance & arm check for Unitree G1."),
        _ => None,
    }
}

/// Convert a raw judge predicate (`red_toy_on_coffee_table`, `zero_furniture_contacts`, etc.)
/// into a clean human-readable checklist line without dumping raw snake_case or JSON clutter.
pub fn humanize_judge_check(name: &str, detail: &str, passed: bool, zh: bool) -> String {
    let icon = if passed { "✓" } else { "✗" };
    let lc = name.to_ascii_lowercase();
    let label = if zh {
        match lc.as_str() {
            "red_toy_on_coffee_table" => "红积木已放稳在茶几上",
            "blue_toy_on_coffee_table" => "蓝积木已放稳在茶几上",
            "green_snack_on_sideboard" => "绿零食罐已放稳在厨房边柜上",
            "green_snack_on_coffee_table" => "绿零食罐已放稳在茶几上",
            "purple_pet_toy_on_coffee_table" => "紫宠物玩具已放稳在茶几上",
            "red_toy_on_sideboard" => "红积木已放稳在厨房边柜上",
            "yellow_crate_pushed_east" => "黄洗衣箱已向东平稳推行到位",
            "yellow_crate_in_laundry_zone" => "黄洗衣箱已进入东侧洗衣区",
            "purple_pet_toy_untouched" => "紫色宠物玩具保持原位未触碰",
            "blue_toy_untouched" => "蓝色积木保持原位未触碰",
            "cream_pants_in_seagrass_basket" => "浅色长裤已放入草编洗衣篮",
            "white_shirt_in_seagrass_basket" => "浅色衬衫已放入草编洗衣篮",
            "dark_blue_jeans_in_white_basket" => "深蓝牛仔裤已放入白色洗衣篮",
            "dark_purple_hat_in_white_basket" => "深紫帽子已放入白色洗衣篮",
            "red_rubiks_on_coffee_table" => "红色魔方已放稳在茶几上",
            "blue_rubiks_on_coffee_table" => "蓝色魔方已放稳在茶几上",
            "green_toy_car_tossed_in_box" => "绿色玩具车已抛投入塑料收纳箱",
            "yellow_toy_block_tossed_in_box" => "黄色积木已抛投入塑料收纳箱",
            "red_apple_on_left_shelf" => "红苹果已放稳在左格货架",
            "yellow_block_on_middle_shelf" => "黄木块已放稳在中格货架",
            "blue_wrench_on_right_shelf" => "蓝扳手已放稳在右格货架",
            "green_hammer_on_right_shelf" => "绿铁锤已放稳在右格货架",
            "blue_shirt_in_white_basket" => "蓝衬衫已放入白色洗衣篮",
            "purple_bag_on_sofa" => "紫帆布包已放稳在沙发上",
            "green_chips_tossed_in_black_box" => "绿薯片已抛投入黑色收纳箱",
            "yellow_snack_tossed_in_black_box" => "黄零食棒已抛投入黑色收纳箱",
            "red_fork_on_coffee_table" => "红塑料叉已放稳在茶几上",
            "yellow_napkin_in_trash_can" => "黄纸巾已放入垃圾桶",
            "cyan_can_tossed_in_recycling_bin" => "青汽水罐已抛投入回收箱",
            "purple_bag_in_black_box" => "紫塑料袋已放入黑色收纳箱",
            "blue_marker_tossed_in_plastic_box" => "蓝马克笔已抛投入塑料收纳箱",
            "yellow_gloves_in_drawer" => "黄橡胶手套已放入木抽屉",
            "red_shirt_on_chair" => "红衬衫已放稳在座椅上",
            "purple_teddy_on_sofa" => "紫泰迪熊已放稳在沙发上",
            "red_cap_in_drawer" => "红棒球帽已放入木抽屉",
            "cyan_sock_tossed_in_white_basket" => "青袜子已抛投入白色洗衣篮",
            "blue_shoe_in_black_box" => "蓝运动鞋已放入黑色收纳箱",
            "green_shirt_in_seagrass_basket" => "绿衬衫已放入草编洗衣篮",
            "purple_plush_on_sofa" => "紫玩偶狗已放稳在沙发上",
            "yellow_snack_tossed_in_plastic_box" => "黄零食棒已抛投入塑料收纳箱",
            "green_apple_tossed_in_black_box" => "绿苹果已抛投入黑色收纳箱",
            "red_block_in_drawer" => "红木块已放入木抽屉",
            "blue_shorts_on_sofa" => "蓝短裤已放稳在沙发上",
            "zero_furniture_contacts" | "zero_obstacle_contacts" => "全程 0 次家具/障碍碰撞",
            "upright_supported" => "底盘全程平稳不倾倒",
            _ if lc.contains("contact") || lc.contains("collision") => "障碍碰撞检查",
            _ if lc.contains("upright") || lc.contains("wheel") => "底盘倾角稳定检查",
            _ => name,
        }
    } else {
        match lc.as_str() {
            "red_toy_on_coffee_table" => "Red Toy Block placed on Coffee Table",
            "blue_toy_on_coffee_table" => "Blue Toy Block placed on Coffee Table",
            "green_snack_on_sideboard" => "Green Snack Tin placed on Kitchen Sideboard",
            "yellow_crate_pushed_east" => "Yellow Laundry Crate pushed east",
            "yellow_crate_in_laundry_zone" => "Yellow Laundry Crate inside Laundry Zone",
            "purple_pet_toy_untouched" => "Purple Pet Toy untouched",
            "zero_furniture_contacts" | "zero_obstacle_contacts" => "Zero furniture / obstacle contacts",
            "upright_supported" => "Base upright & stable (< 5.0°)",
            _ => name,
        }
    };
    if passed {
        // Keep passed checks super crisp and scannable; append key metric only when insightful.
        if lc == "upright_supported" {
            if let Some(pos) = detail.find("peak_tilt_deg=") {
                let tail = &detail[pos + "peak_tilt_deg=".len()..];
                let num = tail.split_whitespace().next().unwrap_or("");
                if !num.is_empty() {
                    return if zh {
                        format!("{icon} {label}（最大倾角 {num}°）")
                    } else {
                        format!("{icon} {label} (peak {num}°)")
                    };
                }
            }
        } else if lc == "yellow_crate_pushed_east" {
            if let Some(pos) = detail.find("dist=") {
                let tail = &detail[pos + "dist=".len()..];
                let num = tail.split(|c: char| c.is_whitespace() || c == '(').next().unwrap_or("");
                if !num.is_empty() {
                    return if zh {
                        format!("{icon} {label}（推距 {num}）")
                    } else {
                        format!("{icon} {label} ({num})")
                    };
                }
            }
        }
        format!("{icon} {label}")
    } else if detail.is_empty() {
        format!("{icon} {label}")
    } else {
        format!("{icon} {label} · {detail}")
    }
}

impl SkillEntry {
    pub fn short_sha(&self) -> String {
        self.package_sha256.chars().take(12).collect()
    }

    pub fn dora_scenario_id(&self) -> Option<&str> {
        match &self.execution {
            SkillExecution::Dora { scenario_id, .. } => Some(scenario_id.as_str()),
            _ => None,
        }
    }

    pub fn lookup_key(&self) -> &str {
        self.dora_scenario_id().unwrap_or(self.name.as_str())
    }

    pub fn friendly_title(&self, zh: bool) -> String {
        friendly_scenario_title(self.lookup_key(), &self.title, zh)
    }

    pub fn friendly_summary(&self, zh: bool) -> String {
        friendly_scenario_summary(self.lookup_key(), zh)
            .map(str::to_owned)
            .unwrap_or_else(|| self.description.clone())
    }

    /// True when this entry is a verified multi-trial or single-scene example project.
    pub fn is_verified_example(&self) -> bool {
        self.kind == SkillKind::DoraFrozen
            && matches!(
                self.verification_tier,
                VerificationTier::GateVerified | VerificationTier::SceneVerified
            )
    }

    /// True when this entry is an engineer-facing asset (SPEC package or low-level baseline).
    pub fn is_developer_asset(&self) -> bool {
        matches!(self.kind, SkillKind::SpecPackage | SkillKind::BuiltinBaseline)
    }

    /// Clean user-facing dropdown label without raw hashes or internal runtime jargon
    /// unless `developer_mode` is explicitly enabled.
    pub fn human_dropdown_label(&self, zh: bool, developer_mode: bool) -> String {
        if developer_mode {
            return self.dropdown_label(zh);
        }
        let title = self.friendly_title(zh);
        match self.kind {
            SkillKind::DoraFrozen => match (&self.verification_tier, &self.gate) {
                (VerificationTier::GateVerified, Some(g))
                    if g.passed_count.is_some() && g.trials.is_some() =>
                {
                    let p = g.passed_count.unwrap_or(0);
                    let n = g.trials.unwrap_or(0);
                    if zh {
                        format!("✓ 已验证 ({p}/{n}) · {title}")
                    } else {
                        format!("✓ Verified ({p}/{n}) · {title}")
                    }
                }
                (VerificationTier::GateVerified, _) => {
                    if zh {
                        format!("✓ 已验证 · {title}")
                    } else {
                        format!("✓ Verified · {title}")
                    }
                }
                (VerificationTier::SceneVerified, _) => {
                    if zh {
                        format!("✓ 单次通过 · {title}")
                    } else {
                        format!("✓ Single-run pass · {title}")
                    }
                }
                (VerificationTier::TrialDistilled, _) => {
                    if zh {
                        format!("○ 草稿（待多轮验收） · {title}")
                    } else {
                        format!("○ Draft (unverified) · {title}")
                    }
                }
                _ => format!("○ {title}"),
            },
            SkillKind::BuiltinBaseline => {
                if zh {
                    format!("基础自检 · {title}")
                } else {
                    format!("Diagnostic · {title}")
                }
            }
            SkillKind::SpecPackage => {
                if zh {
                    format!("扩展技能包 · {} v{}", self.name, self.version)
                } else {
                    format!("Skill package · {} v{}", self.name, self.version)
                }
            }
        }
    }

    pub fn dropdown_label(&self, zh: bool) -> String {
        let sha = self.short_sha();
        match self.kind {
            SkillKind::DoraFrozen => {
                let badge = match (&self.verification_tier, &self.gate) {
                    (VerificationTier::GateVerified, Some(g))
                        if g.passed_count.is_some() && g.trials.is_some() =>
                    {
                        if zh {
                            format!(
                                "[Dora ✓ 门禁 {}/{}]",
                                g.passed_count.unwrap_or(0),
                                g.trials.unwrap_or(0)
                            )
                        } else {
                            format!(
                                "[Dora ✓ Gate {}/{}]",
                                g.passed_count.unwrap_or(0),
                                g.trials.unwrap_or(0)
                            )
                        }
                    }
                    (VerificationTier::TrialDistilled, _) => {
                        if zh { "[Dora ◉ 蒸馏]".into() } else { "[Dora ◉ Distilled]".into() }
                    }
                    (VerificationTier::SceneVerified, _) => {
                        if zh { "[Dora ✓ 已冻结]".into() } else { "[Dora ✓ Frozen]".into() }
                    }
                    _ => {
                        if zh { "[Dora ○ 草稿]".into() } else { "[Dora ○ Draft]".into() }
                    }
                };
                format!("{badge} {} · {sha}", self.title)
            }
            SkillKind::SpecPackage => {
                format!("[SPEC] {} {} · {} · {sha}", self.name, self.version, self.source)
            }
            SkillKind::BuiltinBaseline => {
                if zh {
                    format!("[内置基线] {}", self.title)
                } else {
                    format!("[Baseline] {}", self.title)
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RegistryCatalog {
    pub entries: Vec<SkillEntry>,
    pub errors: Vec<String>,
    pub selected: Option<SkillEntry>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn save_atomic<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| io::Error::other(format!("Failed to serialize skill pin: {e}")))?;
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn selected_path(state_dir: &Path, robot: &str) -> PathBuf {
    state_dir.join(format!("selected-{robot}.json"))
}

/// Compute a deterministic SHA-256 digest over the immutable core files of a Dora skill package,
/// intentionally excluding volatile recordings/logs (`dora.log`, `camera/`, `gpu_frames.json`).
pub fn dora_skill_digest(skill_dir: &Path) -> io::Result<String> {
    const CORE_FILES: [&str; 9] = [
        "plan.json",
        "skill_node.rs",
        "skill_node",
        "main",
        "dataflow.yml",
        "skill.json",
        "gate_report.json",
        "atomic_composition.json",
        "manifest.json",
    ];
    let mut map = BTreeMap::<String, String>::new();
    for rel in CORE_FILES {
        let p = skill_dir.join(rel);
        if p.is_file() {
            let bytes = fs::read(&p)?;
            map.insert(rel.to_owned(), sha256_hex(&bytes));
        }
    }
    if map.is_empty() {
        return Err(io::Error::other(format!(
            "Dora skill directory {} has no verifiable skill files",
            skill_dir.display()
        )));
    }
    let canonical = serde_json::to_vec(&map).unwrap_or_default();
    Ok(sha256_hex(&canonical))
}

fn read_json(path: &Path) -> Option<Value> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn scenario_metadata_for(
    studio_root: &Path,
    aisle_root: &Path,
    skill_dir: &Path,
    sid: &str,
) -> (Option<PathBuf>, String, String) {
    let candidates = [
        dora_factory::user_factory_dir_in(aisle_root)
            .join("scenarios")
            .join(format!("{sid}.json")),
        dora_factory::scenarios_dir(studio_root).join(format!("{sid}.json")),
        skill_dir.join("scenario.json"),
    ];
    let scenario_path = candidates.into_iter().find(|p| p.is_file());
    let scenario_json = scenario_path.as_deref().and_then(read_json);
    let skill_json = read_json(&skill_dir.join("skill.json"));

    let title = scenario_json
        .as_ref()
        .and_then(|v| v["title"].as_str())
        .or_else(|| skill_json.as_ref().and_then(|v| v["title"].as_str()))
        .or_else(|| skill_json.as_ref().and_then(|v| v["scenario_title"].as_str()))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(sid)
        .to_owned();
    let description = scenario_json
        .as_ref()
        .and_then(|v| v["instruction"].as_str())
        .or_else(|| skill_json.as_ref().and_then(|v| v["instruction"].as_str()))
        .or_else(|| skill_json.as_ref().and_then(|v| v["description"].as_str()))
        .unwrap_or("Frozen 5-node Dora 1.1.0 atomic skill")
        .to_owned();
    (scenario_path, title, description)
}

fn dora_entry_from_frozen(
    studio_root: &Path,
    aisle_root: &Path,
    sid: &str,
    frozen: FrozenDoraSkill,
    source_label: &str,
) -> io::Result<SkillEntry> {
    let digest = dora_skill_digest(&frozen.skill_dir)?;
    let tier = VerificationTier::from_dora_str(
        &frozen.verification_tier,
        frozen.passed,
        frozen.gate_trials,
    );
    let (scenario_path, title, description) =
        scenario_metadata_for(studio_root, aisle_root, &frozen.skill_dir, sid);
    let binary_path = [
        frozen.skill_dir.join("skill_node"),
        frozen.skill_dir.join("target/release/skill_node"),
    ]
    .into_iter()
    .find(|p| p.is_file());

    Ok(SkillEntry {
        id: format!("dora:{sid}"),
        kind: SkillKind::DoraFrozen,
        source: format!("{source_label} · {sid}"),
        name: sid.to_owned(),
        title,
        version: "1.1.0".to_owned(),
        description,
        robot: "Nano".to_owned(),
        sensors: vec!["joint_encoders".into(), "onboard_rgb".into()],
        action_units: vec!["rad".into(), "m/s".into(), "rad/s".into()],
        package_sha256: digest,
        verification_tier: tier,
        outer_agent: Some(frozen.outer_agent.clone()),
        gate: Some(GateSummary {
            passed_count: frozen.gate_passed_count,
            trials: frozen.gate_trials,
            pass_rate: frozen.gate_pass_rate,
            gate_ratio: frozen.gate_ratio,
            ticks: frozen.ticks,
            sim_time_s: frozen.sim_time_s,
            contacts_count: frozen.contacts_count,
            tilt_deg: frozen.tilt_deg,
        }),
        execution: SkillExecution::Dora {
            scenario_id: sid.to_owned(),
            skill_dir: frozen.skill_dir,
            scenario_path,
            skill_code_path: frozen.skill_code_path,
            dataflow_path: frozen.dataflow_path,
            binary_path,
            atomic_services: frozen.atomic_services,
            crystallized_skills: frozen.crystallized_skills,
        },
        legacy_spec_package: None,
    })
}

fn discover_dora_entries(
    studio_root: &Path,
    aisle_root: &Path,
    robot: &str,
    include_drafts: bool,
) -> (Vec<SkillEntry>, Vec<String>) {
    if !robot.eq_ignore_ascii_case("Nano") {
        return (Vec::new(), Vec::new());
    }
    let mut by_id: BTreeMap<String, SkillEntry> = BTreeMap::new();
    let mut errors = Vec::new();

    // Higher-precedence roots override lower-precedence roots by scenario_id.
    let roots: Vec<(PathBuf, &str, bool)> = vec![
        (dora_factory::factory_dir(studio_root), "Dora Built-in", false),
        (aisle_root.join("dora_skills"), "Dora Local", true),
        (dora_factory::user_factory_dir_in(aisle_root), "Dora Factory", false),
    ];

    for (base, source_label, direct_root) in roots {
        let skills_dir = if direct_root {
            base.clone()
        } else {
            base.join("skills")
        };
        let Ok(read) = fs::read_dir(&skills_dir) else {
            continue;
        };
        for ent in read.flatten() {
            let path = ent.path();
            if !path.is_dir() {
                continue;
            }
            let Some(sid) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if sid.starts_with('.') {
                continue;
            }
            let load_base = if direct_root {
                // `load_frozen_skill_in` expects `<base>/skills/<sid>`; only use direct load if skill.json exists.
                continue;
            } else {
                &base
            };
            let Some(frozen) = dora_factory::load_frozen_skill_in(load_base, sid) else {
                continue;
            };
            if !frozen.skill_code_path.is_file() && !frozen.dataflow_path.is_file() {
                continue;
            }
            match dora_entry_from_frozen(studio_root, aisle_root, sid, frozen, source_label) {
                Ok(entry) => {
                    if !include_drafts && !entry.verification_tier.is_pinnable() {
                        continue;
                    }
                    by_id.insert(sid.to_owned(), entry);
                }
                Err(e) => errors.push(format!("{source_label} · {sid} · {e}")),
            }
        }
    }

    // Also scan direct `<aisle_root>/dora_skills/<sid>/skill.json` layout if present.
    let alt_root = aisle_root.join("dora_skills");
    if let Ok(read) = fs::read_dir(&alt_root) {
        for ent in read.flatten() {
            let path = ent.path();
            if !path.is_dir() || !path.join("skill.json").is_file() {
                continue;
            }
            let Some(sid) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if by_id.contains_key(sid) {
                continue;
            }
            if let Some(parent) = path.parent().and_then(Path::parent) {
                let _ = parent;
            }
            // Synthesize a temporary wrapper view using skill.json metadata directly.
            let Some(sj) = read_json(&path.join("skill.json")) else {
                continue;
            };
            let passed = sj["passed"].as_bool().unwrap_or(false);
            let tier_str = sj["verification_tier"].as_str().unwrap_or("");
            let gate_trials = sj["gate"]["trials_requested"].as_u64().map(|n| n as usize);
            let tier = VerificationTier::from_dora_str(tier_str, passed, gate_trials);
            if !include_drafts && !tier.is_pinnable() {
                continue;
            }
            let Ok(digest) = dora_skill_digest(&path) else {
                continue;
            };
            let (scenario_path, title, description) =
                scenario_metadata_for(studio_root, aisle_root, &path, sid);
            let services = sj["atomic_services"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            let crystallized = sj["crystallized_skills_used"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            by_id.insert(
                sid.to_owned(),
                SkillEntry {
                    id: format!("dora:{sid}"),
                    kind: SkillKind::DoraFrozen,
                    source: format!("Dora Local · {sid}"),
                    name: sid.to_owned(),
                    title,
                    version: "1.1.0".to_owned(),
                    description,
                    robot: "Nano".to_owned(),
                    sensors: vec!["joint_encoders".into(), "onboard_rgb".into()],
                    action_units: vec!["rad".into(), "m/s".into(), "rad/s".into()],
                    package_sha256: digest,
                    verification_tier: tier,
                    outer_agent: sj["outer_agent"].as_str().map(str::to_owned),
                    gate: None,
                    execution: SkillExecution::Dora {
                        scenario_id: sid.to_owned(),
                        skill_code_path: path.join("skill_node.rs"),
                        dataflow_path: path.join("dataflow.yml"),
                        binary_path: path.join("skill_node").is_file().then(|| path.join("skill_node")),
                        skill_dir: path,
                        scenario_path,
                        atomic_services: services,
                        crystallized_skills: crystallized,
                    },
                    legacy_spec_package: None,
                },
            );
        }
    }

    let mut list: Vec<SkillEntry> = by_id.into_values().collect();
    list.sort_by(|a, b| {
        a.verification_tier
            .sort_rank()
            .cmp(&b.verification_tier.sort_rank())
            .then_with(|| a.id.cmp(&b.id))
    });
    (list, errors)
}

fn discover_spec_entries(studio_root: &Path, robot: &str) -> (Vec<SkillEntry>, Vec<String>) {
    let Ok((packages, errors)) = spec_catalog::list_spec_packages(studio_root, robot) else {
        return (Vec::new(), Vec::new());
    };
    let mut entries = Vec::with_capacity(packages.len());
    for (root, raw) in packages {
        let source = raw["source"].as_str().unwrap_or("Studio").to_owned();
        let name = raw["name"].as_str().unwrap_or("spec-skill").to_owned();
        let version = raw["version"].as_str().unwrap_or("1.0.0").to_owned();
        let sha = raw["package_sha256"].as_str().unwrap_or("").to_owned();
        let main_sha = raw["main_sha256"].as_str().unwrap_or("").to_owned();
        let verb = raw["verb"]
            .as_str()
            .unwrap_or("vendor.dorobot.aisle.task.run")
            .to_owned();
        let sensors = raw["sensors"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let action_units = raw["action_units"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        entries.push(SkillEntry {
            id: format!("spec:{source}:{name}"),
            kind: SkillKind::SpecPackage,
            source: source.clone(),
            title: format!("{name} ({source})"),
            name,
            version,
            description: "SHA-256 verified SPEC / Octos AISLE task skill package".to_owned(),
            robot: robot.to_owned(),
            sensors,
            action_units,
            package_sha256: sha,
            verification_tier: VerificationTier::PackageVerified,
            outer_agent: None,
            gate: None,
            execution: SkillExecution::Spec {
                package_root: root,
                verb,
                main_sha256: main_sha,
            },
            legacy_spec_package: Some(raw),
        });
    }
    let filtered_errors = errors
        .into_iter()
        .filter(|e| !e.contains("Missing installed package from Studio"))
        .collect();
    (entries, filtered_errors)
}

fn builtin_baseline_entries(robot: &str) -> Vec<SkillEntry> {
    let ver = env!("CARGO_PKG_VERSION");
    let make = |kind: &str,
                title: &str,
                desc: &str,
                sensors: &[&str],
                units: &[&str]|
     -> SkillEntry {
        let digest = sha256_hex(format!("dorobot-builtin:{ver}:{robot}:{kind}").as_bytes());
        SkillEntry {
            id: format!("builtin:{robot}:{kind}"),
            kind: SkillKind::BuiltinBaseline,
            source: "Built-in Baseline".to_owned(),
            name: kind.to_owned(),
            title: title.to_owned(),
            version: ver.to_owned(),
            description: desc.to_owned(),
            robot: robot.to_owned(),
            sensors: sensors.iter().map(|s| (*s).to_owned()).collect(),
            action_units: units.iter().map(|s| (*s).to_owned()).collect(),
            package_sha256: digest,
            verification_tier: VerificationTier::BuiltinDeterministic,
            outer_agent: None,
            gate: None,
            execution: SkillExecution::Baseline {
                controller_kind: kind.to_owned(),
            },
            legacy_spec_package: None,
        }
    };

    if robot.eq_ignore_ascii_case("G1") {
        vec![
            make(
                "standing-inspection",
                "Standing Inspection Baseline · Balance",
                "Deterministic floating-base G1 standing balance & arm inspection controller (0 LLM).",
                &["joint_encoders", "imu"],
                &["rad"],
            ),
            make(
                "joint-inspection",
                "Joint Inspection Baseline · PD",
                "Deterministic single-joint PD step response baseline for URDF verification (0 LLM).",
                &["joint_encoders", "imu"],
                &["rad"],
            ),
        ]
    } else {
        vec![
            make(
                "table-transfer",
                "Pick & Place Baseline · Table Transfer",
                "Deterministic mobile manipulation baseline for Adora Nano pick-and-place tasks (0 LLM).",
                &["joint_encoders", "onboard_rgb"],
                &["rad", "m/s", "rad/s"],
            ),
            make(
                "visual-approach",
                "Visual Approach Baseline · Onboard RGB",
                "Deterministic pure-RGB target visual approach controller for Adora Nano (0 LLM).",
                &["joint_encoders", "onboard_rgb"],
                &["rad", "m/s", "rad/s"],
            ),
            make(
                "joint-inspection",
                "Joint Inspection Baseline · PD",
                "Deterministic single-joint PD step response baseline for URDF verification (0 LLM).",
                &["joint_encoders"],
                &["rad"],
            ),
        ]
    }
}

fn read_persisted_pin(state_dir: &Path, robot: &str, entries: &[SkillEntry]) -> Option<SkillEntry> {
    let raw = fs::read(selected_path(state_dir, robot)).ok()?;
    let val: Value = serde_json::from_slice(&raw).ok()?;
    if val.get("kind").is_some() {
        if let Ok(entry) = serde_json::from_value::<SkillEntry>(val.clone()) {
            return Some(entry);
        }
    }
    // Backward compatibility with legacy `spec_catalog` pin JSON (`{ source, name, package_sha256, ... }`).
    let src = val["source"].as_str()?.to_owned();
    let sha = val["package_sha256"].as_str()?.to_owned();
    entries
        .iter()
        .find(|e| e.kind == SkillKind::SpecPackage && e.source == src && e.package_sha256 == sha)
        .cloned()
        .or_else(|| {
            // Preserve unmatched legacy pin so `lock()` fails closed with a clear mismatch error.
            let name = val["name"].as_str().unwrap_or("spec-skill").to_owned();
            Some(SkillEntry {
                id: format!("spec:{src}:{name}"),
                kind: SkillKind::SpecPackage,
                source: src.clone(),
                title: format!("{name} ({src})"),
                name,
                version: val["version"].as_str().unwrap_or("1.0.0").to_owned(),
                description: "Legacy pinned SPEC package".to_owned(),
                robot: robot.to_owned(),
                sensors: val["sensors"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect(),
                action_units: val["action_units"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect(),
                package_sha256: sha,
                verification_tier: VerificationTier::PackageVerified,
                outer_agent: None,
                gate: None,
                execution: SkillExecution::Spec {
                    package_root: PathBuf::new(),
                    verb: val["verb"].as_str().unwrap_or("").to_owned(),
                    main_sha256: val["main_sha256"].as_str().unwrap_or("").to_owned(),
                },
                legacy_spec_package: Some(val),
            })
        })
}

/// Discover all skills across Dora Factory, SPEC packages, and Built-in Baselines.
pub fn discover(
    studio_root: &Path,
    aisle_root: &Path,
    state_dir: &Path,
    robot: &str,
    include_drafts: bool,
) -> io::Result<RegistryCatalog> {
    let (mut dora, mut errors) = discover_dora_entries(studio_root, aisle_root, robot, include_drafts);
    let (spec, spec_errors) = discover_spec_entries(studio_root, robot);
    errors.extend(spec_errors);
    let baselines = builtin_baseline_entries(robot);

    let mut entries = Vec::with_capacity(dora.len() + spec.len() + baselines.len());
    entries.append(&mut dora);
    entries.extend(spec);
    entries.extend(baselines);

    let selected = read_persisted_pin(state_dir, robot, &entries);
    Ok(RegistryCatalog {
        entries,
        errors,
        selected,
    })
}

/// Pin a unified skill entry after verifying its SHA-256 and verification tier against disk.
pub fn select(
    studio_root: &Path,
    aisle_root: &Path,
    state_dir: &Path,
    robot: &str,
    skill_id: &str,
    expected_sha256: Option<&str>,
) -> io::Result<RegistryCatalog> {
    let catalog = discover(studio_root, aisle_root, state_dir, robot, false)?;
    let entry = catalog
        .entries
        .iter()
        .find(|e| e.id == skill_id || expected_sha256.is_some_and(|sha| e.package_sha256 == sha))
        .ok_or_else(|| {
            io::Error::other(format!(
                "Skill '{skill_id}' is not available or not yet verified for {robot}."
            ))
        })?
        .clone();
    if !entry.verification_tier.is_pinnable() {
        return Err(io::Error::other(format!(
            "Skill '{}' is {} and cannot be pinned. Run Auto-RSI Gate verification first.",
            entry.title,
            entry.verification_tier.as_str()
        )));
    }
    if let Some(sha) = expected_sha256.filter(|s| !s.trim().is_empty()) {
        if entry.package_sha256 != sha {
            return Err(io::Error::other(
                "The installed skill differs from the selected package. Refresh the Skill Library.",
            ));
        }
    }
    save_atomic(&selected_path(state_dir, robot), &entry)?;
    discover(studio_root, aisle_root, state_dir, robot, false)
}

/// Clear the pinned skill for `robot`, returning to direct AISLE synthesis.
pub fn clear(
    studio_root: &Path,
    aisle_root: &Path,
    state_dir: &Path,
    robot: &str,
) -> io::Result<RegistryCatalog> {
    let _ = fs::remove_file(selected_path(state_dir, robot));
    discover(studio_root, aisle_root, state_dir, robot, false)
}

/// Re-verify the pinned skill against disk and emit the locked `spec_skill` envelope
/// written into `controller.json` and `result.json`. Fails closed on any digest drift.
pub fn lock(studio_root: &Path, aisle_root: &Path, state_dir: &Path, robot: &str) -> Value {
    let catalog = match discover(studio_root, aisle_root, state_dir, robot, false) {
        Ok(c) => c,
        Err(e) => return json!({ "spec_skill": Value::Null, "error": e.to_string() }),
    };
    let Some(pin) = catalog.selected else {
        return json!({ "spec_skill": Value::Null });
    };

    let current = catalog.entries.iter().find(|e| e.id == pin.id);
    let Some(current) = current else {
        return json!({
            "spec_skill": Value::Null,
            "error": format!("Pinned skill '{}' is no longer installed or verified for {robot}. Review it in Task.", pin.title),
        });
    };
    if !current.verification_tier.is_pinnable() {
        return json!({
            "spec_skill": Value::Null,
            "error": format!("Pinned skill '{}' failed verification. Re-verify in Auto-RSI.", pin.title),
        });
    }
    if current.package_sha256 != pin.package_sha256 {
        return json!({
            "spec_skill": Value::Null,
            "error": "The installed skill differs from the selected package. Review it in Task.",
        });
    }

    match &current.execution {
        SkillExecution::Spec { .. } => {
            if let Some(legacy) = &current.legacy_spec_package {
                if let Some(pin_legacy) = &pin.legacy_spec_package {
                    if legacy != pin_legacy {
                        return json!({
                            "spec_skill": Value::Null,
                            "error": "The installed skill differs from the selected package. Review it in Task.",
                        });
                    }
                }
                return json!({
                    "spec_skill": {
                        "package": legacy,
                        "runtime": {
                            "engine": "dorobot-nexus-native",
                            "version": env!("CARGO_PKG_VERSION"),
                            "mode": "pure-rust",
                        }
                    }
                });
            }
            json!({
                "spec_skill": Value::Null,
                "error": "Corrupt SPEC skill metadata. Reselect in Task.",
            })
        }
        SkillExecution::Dora {
            scenario_id,
            skill_dir,
            scenario_path,
            skill_code_path,
            dataflow_path,
            binary_path,
            atomic_services,
            crystallized_skills,
        } => {
            json!({
                "spec_skill": {
                    "kind": "dora-frozen",
                    "package": {
                        "id": current.id,
                        "kind": "dora-frozen",
                        "source": current.source,
                        "name": current.name,
                        "title": current.title,
                        "version": current.version,
                        "package_sha256": current.package_sha256,
                        "robot": current.robot,
                        "sensors": current.sensors,
                        "action_units": current.action_units,
                        "verification_tier": current.verification_tier.as_str(),
                        "outer_agent": current.outer_agent,
                        "scenario_id": scenario_id,
                        "skill_dir": skill_dir.display().to_string(),
                        "scenario_path": scenario_path.as_ref().map(|p| p.display().to_string()),
                        "skill_code_path": skill_code_path.display().to_string(),
                        "dataflow_path": dataflow_path.display().to_string(),
                        "binary_path": binary_path.as_ref().map(|p| p.display().to_string()),
                        "atomic_services": atomic_services,
                        "crystallized_skills": crystallized_skills,
                        "gate": current.gate,
                    },
                    "runtime": {
                        "engine": "dora-1.1.0-atomic",
                        "version": "1.1.0",
                        "mode": "pure-rust",
                    }
                }
            })
        }
        SkillExecution::Baseline { controller_kind } => {
            json!({
                "spec_skill": {
                    "kind": "builtin-baseline",
                    "package": {
                        "id": current.id,
                        "kind": "builtin-baseline",
                        "source": current.source,
                        "name": current.name,
                        "title": current.title,
                        "version": current.version,
                        "package_sha256": current.package_sha256,
                        "robot": current.robot,
                        "sensors": current.sensors,
                        "action_units": current.action_units,
                        "verification_tier": current.verification_tier.as_str(),
                        "controller_kind": controller_kind,
                    },
                    "runtime": {
                        "engine": "dorobot-nexus-native",
                        "version": env!("CARGO_PKG_VERSION"),
                        "mode": "pure-rust",
                    }
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(prefix: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "{prefix}_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_dora_skill(base: &Path, sid: &str, passed: bool, tier: &str, code: &str) {
        let dir = base.join("skills").join(sid);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("skill_node.rs"), code).unwrap();
        fs::write(dir.join("dataflow.yml"), "nodes: []\n").unwrap();
        fs::write(
            dir.join("skill.json"),
            serde_json::to_vec_pretty(&json!({
                "scenario_id": sid,
                "title": format!("Skill {sid}"),
                "outer_agent": "codex",
                "passed": passed,
                "verification_tier": tier,
                "ticks": 250,
                "sim_time_s": 2.5,
                "atomic_services": ["perception_node", "nav_node", "manip_node"]
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn discovers_all_three_sources_filters_drafts_and_fails_closed_on_tamper() {
        let studio = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let aisle = tmp_dir("skill_reg_aisle");
        let state = aisle.join("spec-skills");
        let user_factory = dora_factory::user_factory_dir_in(&aisle);

        write_dora_skill(
            &user_factory,
            "99_custom_gate",
            true,
            "gate-verified",
            "fn main(){}",
        );
        write_dora_skill(
            &user_factory,
            "98_unverified_draft",
            false,
            "draft-unverified",
            "fn main(){}",
        );

        write_dora_skill(
            &user_factory,
            "97_inherited",
            true,
            "trial-distilled",
            "fn main(){}",
        );
        let cat = discover(&studio, &aisle, &state, "Nano", false).expect("discover Nano");
        assert!(!cat.entries.iter().any(|e| e.id == "dora:97_inherited"));
        assert!(select(&studio, &aisle, &state, "Nano", "dora:97_inherited", None).is_err());
        assert!(cat.entries.iter().any(|e| e.id == "dora:99_custom_gate" && e.verification_tier == VerificationTier::GateVerified));
        assert!(!cat.entries.iter().any(|e| e.id == "dora:98_unverified_draft"));
        assert!(cat.entries.iter().any(|e| e.kind == SkillKind::BuiltinBaseline && e.name == "table-transfer"));
        if studio.join("skills/aisle-nexus-task/manifest.json").is_file() {
            assert!(cat.entries.iter().any(|e| e.kind == SkillKind::SpecPackage && e.name == "aisle-nexus-task"));
        }
        if studio.join("tools/dora_skill_factory/skills/01_slalom_inspect/skill.json").is_file() {
            assert!(cat.entries.iter().any(|e| e.id == "dora:01_slalom_inspect"));
        }

        // G1 excludes Nano-only Dora skills and exposes G1 baselines.
        let g1 = discover(&studio, &aisle, &state, "G1", false).expect("discover G1");
        assert!(!g1.entries.iter().any(|e| e.kind == SkillKind::DoraFrozen));
        assert!(g1.entries.iter().any(|e| e.id == "builtin:G1:standing-inspection"));

        // Pin Dora skill and lock cleanly.
        let gate_entry = cat.entries.iter().find(|e| e.id == "dora:99_custom_gate").unwrap();
        let selected_cat = select(
            &studio,
            &aisle,
            &state,
            "Nano",
            &gate_entry.id,
            Some(&gate_entry.package_sha256),
        )
        .expect("select dora skill");
        assert_eq!(selected_cat.selected.as_ref().map(|e| e.id.as_str()), Some("dora:99_custom_gate"));
        let locked = lock(&studio, &aisle, &state, "Nano");
        assert_eq!(locked["spec_skill"]["kind"], "dora-frozen");
        assert_eq!(locked["spec_skill"]["package"]["scenario_id"], "99_custom_gate");
        assert!(locked.get("error").is_none());

        // Tampering with skill_node.rs must fail closed on lock().
        fs::write(user_factory.join("skills/99_custom_gate/skill_node.rs"), "fn main(){ /* tampered */ }").unwrap();
        let tampered = lock(&studio, &aisle, &state, "Nano");
        assert!(tampered["spec_skill"].is_null());
        assert!(tampered["error"].as_str().unwrap_or("").contains("differs"));

        // Clear restores clean state.
        let cleared = clear(&studio, &aisle, &state, "Nano").expect("clear");
        assert!(cleared.selected.is_none());
        let _ = fs::remove_dir_all(&aisle);
    }

    #[test]
    fn legacy_spec_pin_file_remains_backward_compatible() {
        let studio = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !studio.join("skills/aisle-nexus-task/manifest.json").is_file() {
            return;
        }
        let aisle = tmp_dir("skill_reg_legacy");
        let state = aisle.join("spec-skills");
        let listed = spec_catalog::list(&studio, &state, "Nano").expect("legacy list");
        let legacy_pkg = listed["entries"][0].clone();
        spec_catalog::select(&studio, &state, "Nano", &legacy_pkg).expect("legacy select");

        let locked = lock(&studio, &aisle, &state, "Nano");
        assert_eq!(locked["spec_skill"]["package"], legacy_pkg);
        assert_eq!(locked["spec_skill"]["runtime"]["engine"], "dorobot-nexus-native");
        let _ = fs::remove_dir_all(&aisle);
    }

    #[test]
    fn human_labels_hide_jargon_and_hashes_for_regular_users() {
        let entry = SkillEntry {
            id: "dora:07_tidybot_living_room_sort".into(),
            kind: SkillKind::DoraFrozen,
            source: "Dora Factory".into(),
            name: "07_tidybot_living_room_sort".into(),
            title: "Princeton TidyBot Personalized Living Room".into(),
            version: "1.1.0".into(),
            description: String::new(),
            robot: "Nano".into(),
            sensors: vec!["joint_encoders".into(), "onboard_rgb".into()],
            action_units: vec!["rad".into(), "m/s".into()],
            package_sha256: "155f8cda39c7deadbeef".into(),
            verification_tier: VerificationTier::GateVerified,
            outer_agent: Some("codex".into()),
            gate: Some(GateSummary {
                passed_count: Some(4),
                trials: Some(5),
                pass_rate: Some(0.8),
                gate_ratio: Some(0.8),
                ticks: 31454,
                sim_time_s: 314.54,
                contacts_count: 0,
                tilt_deg: Some(0.15),
            }),
            execution: SkillExecution::Dora {
                scenario_id: "07_tidybot_living_room_sort".into(),
                skill_dir: PathBuf::from("/tmp/tidy"),
                scenario_path: None,
                skill_code_path: PathBuf::from("/tmp/tidy/skill_node.rs"),
                dataflow_path: PathBuf::from("/tmp/tidy/dataflow.yml"),
                binary_path: None,
                atomic_services: vec!["manip_node".into()],
                crystallized_skills: vec!["tidybot.policy.personalized_sort_plan".into()],
            },
            legacy_spec_package: None,
        };
        let user_zh = entry.human_dropdown_label(true, false);
        assert!(user_zh.contains("✓ 已验证 (4/5)"));
        assert!(user_zh.contains("客厅多物体整理"));
        assert!(!user_zh.contains("155f8cda39c7"));
        assert!(!user_zh.contains("Dora"));

        let dev_zh = entry.human_dropdown_label(true, true);
        assert!(dev_zh.contains("155f8cda39c7"));
        assert!(dev_zh.contains("Dora"));

        let chk = humanize_judge_check(
            "upright_supported",
            "wheel_guard ok=true, tilt_deg=0.11, peak_tilt_deg=0.15 @tick 13375",
            true,
            true,
        );
        assert_eq!(chk, "✓ 底盘全程平稳不倾倒（最大倾角 0.15°）");
    }
}
