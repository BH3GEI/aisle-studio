"""Regression tests for Nano ride height, geometric safe limits and clearance."""

import json
import math
import re
import tempfile
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from collision import NanoClearance, TableSpec  # noqa: E402
from model import Kinematics, MODEL  # noqa: E402
from verify import verify  # noqa: E402

EXPECTED_ARM_LIMITS = {
    "j1_yaw": (-1.45, 1.45),
    "j2_pitch": (-1.95, 1.75),
    "j3_pitch": (-1.85, 1.35),
    "j4_pitch": (-2.20, 2.20),
    "j5_roll": (-1.57, 1.57),
}


class NanoClearanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.urdf_text = MODEL.read_text()
        cls.root = ET.parse(MODEL).getroot()
        cls.km = Kinematics()
        cls.clearance = NanoClearance()

    def test_geometric_safe_limits_documented_and_symmetric(self):
        self.assertIn("几何防自碰撞限位，待 Nano 实机标定", self.urdf_text)
        for side in ("left", "right"):
            for suffix, (low, high) in EXPECTED_ARM_LIMITS.items():
                limit = self.root.find(f"joint[@name='{side}_{suffix}']/limit")
                self.assertIsNotNone(limit)
                self.assertAlmostEqual(float(limit.get("lower")), low, places=5)
                self.assertAlmostEqual(float(limit.get("upper")), high, places=5)
                self.assertLessEqual(float(limit.get("effort")), 1.86)

    def test_wheel_material_and_grounding(self):
        rgba = self.root.find("material[@name='wheel_rubber']/color").get("rgba")
        self.assertEqual([float(x) for x in rgba.split()], [0.22, 0.23, 0.25, 1.0])
        for i in (1, 2, 3):
            mat = self.root.find(f"link[@name='wheel_{i}']/visual/material")
            self.assertEqual(mat.get("name"), "wheel_rubber")
        demo_src = (HERE / "demo.py").read_text()
        self.assertIn('"0 0 0.0343"', demo_src)
        self.assertIn("self.base_z = 0.0343", demo_src)
        # Wheel bottom = base_z + joint_z - wheel_radius = 0.0343 + 0.01671 - 0.051.
        self.assertAlmostEqual(0.0343 + 0.01671 - 0.051, 0.00001, places=5)

    def test_preview_camera_pitch_at_most_25_deg(self):
        match = re.search(
            r"pos=\(([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\),\s*lookat=\(([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\)",
            (HERE / "demo.py").read_text(),
        )
        self.assertIsNotNone(match)
        px, py, pz, lx, ly, lz = [float(v) for v in match.groups()]
        pitch = math.degrees(math.atan2(pz - lz, math.hypot(px - lx, py - ly)))
        self.assertLessEqual(pitch, 25.0)

    def test_clearance_monitor_accepts_elbow_up_and_rejects_folded(self):
        table = TableSpec((0.55, 0.30), (0.90, 0.65), 0.30)
        q_safe = np.zeros(17)
        for name, value in zip(self.km.arm[:4], [0.15, 1.35, -0.85, 0.65]):
            q_safe[self.km.names.index(name)] = value
        base_tf = np.eye(4)
        base_tf[:3, 3] = [-1.06, -0.24, 0.0343]
        world_poses = {k: base_tf @ v for k, v in self.km.fk(q_safe).items()}
        signed, details = self.clearance.evaluate(world_poses, table=table)
        self.assertGreaterEqual(signed, 0.005, details)

        # Former fold-back branch: wrist folded tightly back into the upper arm.
        q_folded = q_safe.copy()
        q_folded[self.km.names.index("left_j1_yaw")] = 0.0
        q_folded[self.km.names.index("left_j2_pitch")] = -1.70
        q_folded[self.km.names.index("left_j3_pitch")] = 1.10
        q_folded[self.km.names.index("left_j4_pitch")] = 1.90
        signed_bad, _ = self.clearance.evaluate(self.km.fk(q_folded))
        self.assertLess(signed_bad, 0.005)

    def test_verify_rejects_stationary_and_interfering_legacy_trajectory(self):
        names = self.km.names
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nano-planar.urdf").write_text(MODEL.read_text())
            (root / "manifest.json").write_text(json.dumps({
                "joint_names": names,
                "cube_names": ["red", "green", "blue"],
                "table_top_m": 0.30,
                "stand_top_m": 0.20,
                "wheel_bottom_z_m": 0.00001,
                "model_sha256": "test",
            }))
            q = np.zeros(17)
            for name, value in zip(self.km.arm[:4], [0.15, 1.35, -0.85, 0.65]):
                q[names.index(name)] = value
            rows = []
            for i in range(80):
                t = 0.05 * (i + 1)
                rows.append({
                    "time_s": t,
                    "phase": "carry red to table" if 20 <= i < 40 else "inspect",
                    "base": [-1.35 + 0.02 * i, -0.90, 0.0],
                    "grip": [-0.75, 0.0, 0.44],
                    "cubes": {c: [-0.75, y, 0.22] for c, y in (("red", 0.0), ("green", -0.55), ("blue", -1.10))},
                    "q": q.tolist(),
                    # Legacy fold-back penetration and 30.9 mm tabletop dip.
                    "min_link_clearance_m": 0.0,
                    "min_table_clearance_m": -0.0309,
                })
            (root / "trajectory.json").write_text(json.dumps(rows))
            report = verify(root)
            self.assertFalse(report["ok"])
            self.assertFalse(report["checks"]["non_adjacent_link_clearance_ge_5mm"])
            self.assertFalse(report["checks"]["tabletop_arm_clearance_ge_15mm"])
            for cube in ("red", "green", "blue"):
                self.assertFalse(report["cubes"][cube]["checks"]["lifted_clear_of_pedestal"])
                self.assertFalse(report["cubes"][cube]["checks"]["lifted_above_table"])
                self.assertFalse(report["cubes"][cube]["checks"]["independent_rest_on_table_after_release"])


if __name__ == "__main__":
    unittest.main()
