"""Convex-hull clearance checks for Nano arm/table/chassis anti-penetration.

几何防自碰撞限位，待 Nano 实机标定
(Geometric anti-self-collision limits; pending Nano hardware calibration).

The demo's scoped `model.apply_geometric_safe_limits` / `nano-planar.urdf` carry
conservative joint bounds that remove large self-collision regions of the +/-150 deg
box without breaking AISLE Studio's shared URDF envelope. This module enforces the
runtime layer: non-adjacent link clearance >= 5 mm and, inside the table footprint,
arm clearance >= tabletop + 15 mm. No mesh attachment or pose writes are involved.
"""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from model import MODEL, vector

GEOMETRIC_LIMIT_NOTE = "几何防自碰撞限位，待 Nano 实机标定"
MIN_LINK_CLEARANCE_M = 0.005
TABLE_CLEARANCE_M = 0.015

# The shoulder bracket wraps around the arm root in the source CAD; its convex
# collision hull inherently overlaps the upper arm / forearm even at rest.
# Rapier likewise filters directly joint-connected parent/child links.
CAD_BRACKET_PAIRS = {
    ("left_shoulder", "left_upper_arm"),
    ("left_shoulder", "left_forearm"),
    ("right_shoulder", "right_upper_arm"),
    ("right_shoulder", "right_forearm"),
}


def _read_stl_vertices(path):
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) < 84 + count * 50:
        raise ValueError(f"Truncated binary STL: {path}")
    dtype = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.unique(np.frombuffer(data, dtype=dtype, offset=84)["v"].reshape(-1, 3), axis=0)


def _convex_features(verts):
    hull = ConvexHull(verts)
    edges = set()
    for tri in hull.simplices:
        for i in range(3):
            a, b = sorted((int(tri[i]), int(tri[(i + 1) % 3])))
            edges.add((a, b))
    edge_vecs = np.array([verts[i] - verts[j] for i, j in sorted(edges)])
    return {
        "verts": verts,
        "normals": hull.equations[:, :3],
        "offsets": -hull.equations[:, 3],
        "edges": edge_vecs,
        "center": verts.mean(axis=0),
        "radius": float(np.linalg.norm(verts - verts.mean(axis=0), axis=1).max()),
    }


def load_link_hulls(urdf_path=MODEL):
    base_dir = Path(urdf_path).parent
    root = ET.parse(urdf_path).getroot()
    features = {}
    for link in root.findall("link"):
        pieces = []
        for col in link.findall("collision"):
            mesh_el = col.find("geometry/mesh")
            if mesh_el is None:
                continue
            origin = col.find("origin")
            t = np.eye(4)
            if origin is not None:
                t[:3, :3] = Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
                t[:3, 3] = vector(origin, "xyz")
            scale = np.fromstring(mesh_el.get("scale", "1 1 1"), sep=" ")
            verts = (_read_stl_vertices(base_dir / mesh_el.get("filename")) * scale) @ t[:3, :3].T + t[:3, 3]
            pieces.append(_convex_features(verts))
        if pieces:
            features[link.get("name")] = pieces
    return features


def convex_gap_and_penetration(feat_a, feat_b):
    """Return (gap_m, penetration_m) between two convex pieces.

    When disjoint, gap_m > 0 and penetration_m == 0. When overlapping,
    gap_m == 0 and penetration_m is the minimum translation distance along all
    candidate separating axes (both face normals and edge cross products).
    """
    if np.linalg.norm(feat_a["center"] - feat_b["center"]) - feat_a["radius"] - feat_b["radius"] > 0.25:
        return 0.25, 0.0
    a1, b1 = feat_a["normals"], feat_a["offsets"]
    a2, b2 = feat_b["normals"], feat_b["offsets"]
    A = np.vstack([np.c_[a1, np.zeros((len(a1), 3))], np.c_[np.zeros((len(a2), 3)), a2]])
    b = np.r_[b1, b2]
    x0 = np.r_[feat_a["center"], feat_b["center"]]
    res = minimize(
        lambda x: 0.5 * float(np.sum((x[:3] - x[3:]) ** 2)),
        x0,
        jac=lambda x: np.r_[x[:3] - x[3:], x[3:] - x[:3]],
        constraints=[{"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A}],
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 40},
    )
    gap = float(np.linalg.norm(res.x[:3] - res.x[3:]))
    if gap > 1e-6:
        return gap, 0.0

    # Overlapping (or touching): exact SAT minimum translation depth.
    va, vb = feat_a["verts"], feat_b["verts"]
    crosses = np.cross(feat_a["edges"][:, None, :], feat_b["edges"][None, :, :]).reshape(-1, 3)
    norms = np.linalg.norm(crosses, axis=1)
    extra = crosses[norms > 1e-7] / norms[norms > 1e-7, None]
    axes = np.vstack([a1, a2, extra]) if len(extra) else np.vstack([a1, a2])
    pa, pb = va @ axes.T, vb @ axes.T
    overlap = np.minimum(pa.max(axis=0), pb.max(axis=0)) - np.maximum(pa.min(axis=0), pb.min(axis=0))
    return 0.0, float(max(0.0, overlap.min()))


@dataclass
class TableSpec:
    center_xy: tuple[float, float]
    size_xy: tuple[float, float]
    top_z: float


class NanoClearance:
    """Non-adjacent link and table-footprint clearance monitor."""

    def __init__(self, urdf_path=MODEL):
        self.hulls = load_link_hulls(urdf_path)
        root = ET.parse(urdf_path).getroot()
        self.adjacent = set()
        for joint in root.findall("joint"):
            p, c = joint.find("parent").get("link"), joint.find("child").get("link")
            self.adjacent.add((p, c))
            self.adjacent.add((c, p))
        arm_prefixes = ("left_upper_arm", "left_forearm", "left_wrist", "left_finger")
        chassis_names = ("base_link", "head_mount", "head_pan", "head_tilt")
        self.arm_links = [n for n in self.hulls if n.startswith(arm_prefixes)]
        self.static_links = [n for n in chassis_names if n in self.hulls]
        self.pairs = []
        for a in self.arm_links:
            for b in self.static_links + [x for x in self.arm_links if x > a]:
                if (a, b) in self.adjacent or (a, b) in CAD_BRACKET_PAIRS:
                    continue
                self.pairs.append((a, b))

    def world_pieces(self, poses, name):
        rot, trans = poses[name][:3, :3], poses[name][:3, 3]
        return [
            _convex_features(p["verts"] @ rot.T + trans)
            for p in self.hulls[name]
        ]

    def evaluate(self, poses, table: TableSpec | None = None, cutoff=0.20):
        """Return (signed_clearance_m, details) for an FK link-pose dictionary."""
        world = {name: self.world_pieces(poses, name) for name in self.arm_links + self.static_links}
        min_link = cutoff
        worst_pair = None
        for a, b in self.pairs:
            for ha in world[a]:
                for hb in world[b]:
                    if np.linalg.norm(ha["center"] - hb["center"]) - ha["radius"] - hb["radius"] > min_link:
                        continue
                    gap, pen = convex_gap_and_penetration(ha, hb)
                    signed = -pen if pen > 0 else gap
                    if signed < min_link:
                        min_link = signed
                        worst_pair = (a, b)
                        if min_link <= -0.05:
                            return min_link, {
                                "min_link_clearance_m": float(min_link),
                                "worst_pair": worst_pair,
                                "min_table_clearance_m": None,
                            }

        min_table = np.inf
        if table is not None:
            cx, cy = table.center_xy
            hx, hy = table.size_xy[0] / 2, table.size_xy[1] / 2
            for name in self.arm_links:
                for piece in self.hulls[name]:
                    w = piece["verts"] @ poses[name][:3, :3].T + poses[name][:3, 3]
                    inside = (np.abs(w[:, 0] - cx) <= hx) & (np.abs(w[:, 1] - cy) <= hy)
                    if inside.any():
                        min_table = min(min_table, float(w[inside, 2].min() - table.top_z))

        signed = min(min_link, min_table if np.isfinite(min_table) else cutoff)
        return signed, {
            "min_link_clearance_m": float(min_link),
            "worst_pair": worst_pair,
            "min_table_clearance_m": float(min_table) if np.isfinite(min_table) else None,
        }
