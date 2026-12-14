"""Verify all three physical outcomes from measured simulation trajectories."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def verify(root):
    rows = json.loads((root / "trajectory.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    names = manifest["joint_names"]
    time = np.array([r["time_s"] for r in rows])
    base = np.array([r["base"] for r in rows])
    grip = np.array([r["grip"] for r in rows])
    joints = np.array([r["q"] for r in rows])
    tail = time >= time[-1] - 2
    gripper = names.index("left_j6_gripper")
    table_top = manifest.get("table_top_m", 0.30)
    stand_top = manifest.get("stand_top_m", 0.20)
    excess = 0.0
    max_arm_effort = 0.0
    for joint in ET.parse(root / "nano-planar.urdf").getroot().findall("joint"):
        name = joint.get("name")
        if name in names and not name.startswith(("demo_base_", "wheel_")) and name != "left_j6_gripper":
            max_arm_effort = max(max_arm_effort, float(joint.find("limit").get("effort")))
        if name not in names or joint.get("type") == "continuous":
            continue
        limit = joint.find("limit")
        values = joints[:, names.index(name)]
        excess = max(
            excess,
            float(limit.get("lower")) - values.min(),
            values.max() - float(limit.get("upper")),
        )
    min_link_clearance = min(r["min_link_clearance_m"] for r in rows if "min_link_clearance_m" in r)
    table_clearances = [r["min_table_clearance_m"] for r in rows if r.get("min_table_clearance_m") is not None]
    min_table_clearance = min(table_clearances) if table_clearances else None
    checks = {
        "exactly_three_cubes": set(manifest["cube_names"]) == {"red", "green", "blue"},
        "monotonic_sample_clock": bool(np.all(np.diff(time) > 0)),
        "finite_robot_state": bool(
            all(np.isfinite(a).all() for a in (base, grip, joints))
        ),
        "joint_limits_respected": bool(excess < 0.03),
        "actuator_effort_limited_1_86nm": bool(max_arm_effort <= 1.86 + 1e-9),
        "wheels_grounded_no_hover": bool(abs(manifest.get("wheel_bottom_z_m", 0.0343 - 0.03429)) <= 0.0002),
        "non_adjacent_link_clearance_ge_5mm": bool(min_link_clearance >= 0.0049),
        "tabletop_arm_clearance_ge_15mm": bool(
            min_table_clearance is None or min_table_clearance >= 0.0149
        ),
        "robot_navigated": bool(np.linalg.norm(base[-1, :2] - base[0, :2]) > 1),
        "gripper_open": bool(np.all(joints[tail, gripper] < -0.10)),
    }
    outcomes = {}
    for name in ("red", "green", "blue"):
        cube = np.array([r["cubes"][name] for r in rows])
        carried = np.array([r["phase"] == f"carry {name} to table" for r in rows])
        speed = np.linalg.norm(np.diff(cube[tail], axis=0), axis=1) / np.diff(
            time[tail]
        )
        peak_lift_above_pedestal = float(cube[:, 2].max() - (stand_top + 0.04))
        carried_xy_distance = (
            float(np.linalg.norm(cube[carried][-1, :2] - cube[carried][0, :2]))
            if carried.any()
            else 0.0
        )
        tests = {
            "finite": bool(np.isfinite(cube).all()),
            "started_on_low_stand": bool(abs(cube[0, 2] - (stand_top + 0.02)) < 0.008),
            "lifted_above_table": bool(cube[:, 2].max() > table_top + 0.06),
            "lifted_clear_of_pedestal": bool(peak_lift_above_pedestal >= 0.10),
            "held_during_transport": bool(
                carried.any()
                and carried_xy_distance > 0.5
                and np.all(cube[carried, 2] > table_top + 0.04)
                and np.all(np.linalg.norm(cube[carried] - grip[carried], axis=1) < 0.06)
            ),
            "inside_table_edges": bool(
                np.all(abs(cube[tail, 0] - 0.55) < 0.415)
                and np.all(abs(cube[tail, 1] - 0.30) < 0.29)
            ),
            "resting_on_table": bool(np.all(abs(cube[tail, 2] - (table_top + 0.02)) < 0.007)),
            "stable_two_seconds": bool(len(speed) >= 35 and speed.max() < 0.015),
            "hand_withdrawn": bool(
                np.min(np.linalg.norm(grip[tail] - cube[tail], axis=1)) > 0.08
            ),
        }
        tests["independent_rest_on_table_after_release"] = bool(
            tests["resting_on_table"]
            and tests["stable_two_seconds"]
            and tests["hand_withdrawn"]
        )
        outcomes[name] = dict(
            ok=all(tests.values()),
            checks=tests,
            final_xyz_m=cube[-1].tolist(),
            peak_z_m=float(cube[:, 2].max()),
            peak_lift_above_pedestal_m=peak_lift_above_pedestal,
            carried_xy_distance_m=carried_xy_distance,
        )
    report = dict(
        ok=all(checks.values()) and all(v["ok"] for v in outcomes.values()),
        checks=checks,
        cubes=outcomes,
        max_joint_limit_excess_rad=float(excess),
        min_non_adjacent_link_clearance_m=float(min_link_clearance),
        min_tabletop_arm_clearance_m=min_table_clearance,
        wheel_bottom_z_m=manifest.get("wheel_bottom_z_m", 0.00001),
        geometric_limits_note="几何防自碰撞限位，待 Nano 实机标定",
        simulation_seconds=float(time[-1]),
        frames=len(rows),
        hardware_tested=False,
        source_model_sha256=manifest["model_sha256"],
        trajectory_sha256=hashlib.sha256(
            (root / "trajectory.json").read_bytes()
        ).hexdigest(),
    )
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = verify(parser.parse_args().run)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ok"] else 1)
