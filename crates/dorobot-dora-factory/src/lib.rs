//! 100% pure-Rust Dora 1.1.0 L2 Composable Skill Factory & Automated Gate RSI Engine.
//!
//! Integrates all three `dorobot-org` reusable components:
//!   1. `pose_tree`: `dorobot-org/dora-pose-tree` SE(3) TF tree + `DPT1` wire codec
//!   2. `vlm_bridge`: `dorobot-org/dorobot` `dora_vlm_node.py` (Qwen2-VL-2B) RGB8/JSON contract
//!   3. `real_nano`: `dorobot-org/dorobot-studio` Feetech STS3215 omni-base driver & guard +
//!      `dorobot-org/dorobot` `arm_node.py` & `robot_gate` contract
pub mod audit;
pub mod bimanual_fold;
pub mod http;
pub mod l2_graph;
pub mod l2_skills;
pub mod pose_tree;
pub mod real_nano;
pub mod rsi;
pub mod vlm_bridge;
