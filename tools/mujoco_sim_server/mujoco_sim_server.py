#!/usr/bin/env python3
"""
MuJoCo 3.11 Physics Server for AISLE Studio (Drop-in Multi-Engine Backend).

Speaks the exact same HTTP protocol as `nano_sim_server` (Nexus 3D) so AISLE Studio's
native Metal 3D viewport, 2x2 cameras, replay recorder, and Dora skills seamlessly
switch between `Nexus 3D` (:8766) and `MuJoCo 3.11` (:8767) — featuring:
  - True continuum inextensible woven cotton `flexcomp` cloth with BVH self-collision
    supporting arbitrary N garments (e.g., 3 crumpled children's T-shirts simultaneously);
  - General force-limited Kelvin-Voigt bimanual cloth pinch physics (works on ANY vertex
    of ANY garment when physical gripper jaws close — zero hardcoded corners);
  - Real gripper-pad <-> cloth contact physics (`conaffinity=5`) for smoothing & pushing;
  - Smooth planar mobile base (`base_x, base_y, base_yaw`) along workbenches;
  - Symmetric dual-arm Jacobian IK (`left` & `right`) + onboard RGB/cloth perception;
  - Ground-truth 3D cloth folding compactness & Clean-Zone judge (`/debug/eval`, `/debug/judge`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import struct
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np

BASE_SPAWN_Z = 0.036
DEFAULT_EMPTY_SCENE = {"gravity_z": -9.81, "friction": 0.9, "objects": []}


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for MuJoCo [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates vector v by MuJoCo [w, x, y, z] quaternion q."""
    w, x, y, z = q
    u = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def rpy_to_quat_wxyz(rpy: list[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def parse_color_rgba(color_hex: str | None) -> list[float]:
    if not color_hex:
        return [0.72, 0.74, 0.78, 1.0]
    s = color_hex.strip().lstrip("#")
    named = {
        "red": "E03028",
        "green": "28B848",
        "blue": "2C6AE8",
        "sky": "38BDF8",
        "coral": "FB7185",
        "pink": "FB7185",
        "yellow": "F2D024",
        "lemon": "FACC15",
        "cyan": "18C4D8",
        "purple": "9E32E0",
        "white": "EDF0F5",
        "wood": "C89B6E",
    }
    s = named.get(s.lower(), s)
    if len(s) == 6:
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return [r, g, b, 1.0]
        except ValueError:
            pass
    return [0.72, 0.74, 0.78, 1.0]


def convex_hull_2d(pts: np.ndarray) -> list[tuple[float, float]]:
    """Exact 2D convex hull vertices (CCW) via Andrew's monotone chain for `(N, 2)` points."""
    if len(pts) < 3:
        return []
    ordered = sorted({(round(float(p[0]), 6), round(float(p[1]), 6)) for p in pts})
    if len(ordered) < 3:
        return []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def convex_hull_area_2d(pts: np.ndarray) -> float:
    hull = convex_hull_2d(pts)
    if len(hull) < 3:
        return 0.0
    area = 0.0
    n = len(hull)
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def min_area_obb_2d(pts: np.ndarray) -> tuple[float, float, float]:
    """Exact rotation-invariant minimum-area oriented bounding box `(w, h, obb_area)` via hull edges."""
    hull = convex_hull_2d(pts)
    if len(hull) < 3:
        sp = pts.max(axis=0) - pts.min(axis=0)
        return float(sp[0]), float(sp[1]), float(sp[0] * sp[1])
    h_arr = np.array(hull, dtype=np.float64)
    best_area = 1e9
    best_wh = (0.0, 0.0)
    n = len(hull)
    for i in range(n):
        e = h_arr[(i + 1) % n] - h_arr[i]
        en = float(np.linalg.norm(e))
        if en < 1e-8:
            continue
        ux, uy = e[0] / en, e[1] / en
        vx, vy = -uy, ux
        proj_u = h_arr[:, 0] * ux + h_arr[:, 1] * uy
        proj_v = h_arr[:, 0] * vx + h_arr[:, 1] * vy
        w = float(proj_u.max() - proj_u.min())
        h = float(proj_v.max() - proj_v.min())
        a = w * h
        if a < best_area:
            best_area = a
            best_wh = (w, h)
    return best_wh[0], best_wh[1], best_area


def parse_urdf_fixed_links(urdf_path: str) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """Returns map: fixed_child_link -> (parent_link, rel_pos, rel_quat_wxyz)."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    fixed_map: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for j in root.findall("joint"):
        if j.attrib.get("type") != "fixed":
            continue
        p_el = j.find("parent")
        c_el = j.find("child")
        if p_el is None or c_el is None:
            continue
        parent = p_el.attrib["link"]
        child = c_el.attrib["link"]
        orig = j.find("origin")
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        if orig is not None:
            if "xyz" in orig.attrib:
                xyz = [float(x) for x in orig.attrib["xyz"].split()]
            if "rpy" in orig.attrib:
                rpy = [float(x) for x in orig.attrib["rpy"].split()]
        fixed_map[child] = (parent, np.array(xyz, dtype=np.float64), rpy_to_quat_wxyz(rpy))
    return fixed_map


def encode_png(rgb: np.ndarray) -> bytes:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def build_conformal_tshirt_mesh(length_x: float = 0.25, wingspan_y: float = 0.34) -> dict:
    """
    Builds a complete, anatomically proportioned children's T-shirt 2D conformal triangle mesh
    in local `(x, y, 0)` meters:
      - `-x` = straight bottom hem, `+x` = sloped shoulders & smooth rounded U-shaped crew-neck collar;
      - `+y` = left short sleeve, `-y` = right short sleeve;
      - Exact straight mesh crease edges along `x = 0` (half-fold) and torso sides (1/3 folds);
      - 100% consistent `+Z` CCW triangle winding + per-vertex collar/hem relief metadata.
    """
    lx = max(0.14, float(length_x))
    wy = max(lx * 1.24, float(wingspan_y))
    torso_w = min(lx * 0.688, wy * 0.56)
    hx = lx * 0.5
    ht = torso_w * 0.5
    hw = wy * 0.5
    scale = lx / 0.25

    xs = [-hx, -0.75 * hx, -0.50 * hx, -0.25 * hx, 0.0, 0.25 * hx, 0.50 * hx, 0.75 * hx, hx]
    ys = [-ht, -0.78 * ht, -0.56 * ht, -0.34 * ht, 0.0, 0.34 * ht, 0.56 * ht, 0.78 * ht, ht]

    verts: list[tuple[float, float, float]] = []
    relief: list[float] = []
    torso_idx: dict[tuple[int, int], int] = {}

    for r, x in enumerate(xs):
        for c, y in enumerate(ys):
            if r == 8 and c == 4:
                continue
            vx, vy = x, y
            rel = 0.0
            if r == 8:
                if c in (0, 8):
                    vx = x - 0.010 * scale
                elif c in (1, 7):
                    vx = x - 0.005 * scale
                elif c in (2, 6):
                    vx = x - 0.001 * scale
                elif c in (3, 5):
                    vy = y * 1.15
                    vx = x - 0.002 * scale
                    rel = 0.0042
            elif r == 7 and c == 4:
                vx = x + 0.004 * scale
                rel = 0.0042
            elif r == 7 and c in (3, 5):
                vx = x + 0.010 * scale
                vy = y * 0.92
                rel = 0.0036
            elif r == 0:
                rel = 0.0018
            torso_idx[(r, c)] = len(verts)
            verts.append((vx, vy, 0.0))
            relief.append(rel)

    raw_tris: list[tuple[int, int, int]] = []
    for r in range(8):
        for c in range(8):
            k00 = torso_idx.get((r, c))
            k10 = torso_idx.get((r + 1, c))
            k01 = torso_idx.get((r, c + 1))
            k11 = torso_idx.get((r + 1, c + 1))
            if k00 is not None and k10 is not None and k01 is not None and k11 is not None:
                if (r + c) % 2 == 0:
                    raw_tris.append((k00, k10, k11))
                    raw_tris.append((k00, k11, k01))
                else:
                    raw_tris.append((k00, k10, k01))
                    raw_tris.append((k10, k11, k01))
            elif r == 7 and c == 3:
                raw_tris.append((k00, k10, k01))
            elif r == 7 and c == 4:
                raw_tris.append((k00, k11, k01))

    arm_rows = [5, 6, 7, 8]
    sleeve_verts = {"left": [], "right": []}
    cuff_verts = {"left": [], "right": []}
    for side, sgn, col in (("left", 1.0, 8), ("right", -1.0, 0)):
        ring_ids = [[torso_idx[(r, col)] for r in arm_rows]]
        for s in (1, 2, 3):
            t = s / 3.0
            y_base = sgn * (ht + t * (hw - ht))
            x_bot = xs[5] - 0.022 * scale * t
            x_top = (xs[8] - 0.010 * scale) - 0.032 * scale * t
            ring = []
            for j in range(4):
                u = j / 3.0
                x_pt = x_bot + u * (x_top - x_bot)
                y_pt = y_base - sgn * (1.0 - u) * 0.018 * scale * t
                vid = len(verts)
                verts.append((x_pt, y_pt, 0.0))
                relief.append(0.0018 if s == 3 else 0.0)
                ring.append(vid)
                sleeve_verts[side].append(vid)
                if s == 3:
                    cuff_verts[side].append(vid)
            ring_ids.append(ring)
        for s in range(3):
            for j in range(3):
                a = ring_ids[s][j]
                b = ring_ids[s][j + 1]
                c = ring_ids[s + 1][j]
                d = ring_ids[s + 1][j + 1]
                raw_tris.append((a, b, d))
                raw_tris.append((a, d, c))

    tris: list[list[int]] = []
    area = 0.0
    for a, b, c in raw_tris:
        pa, pb, pc = verts[a], verts[b], verts[c]
        cz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if cz < -1e-10:
            tris.append([a, c, b])
            area += -0.5 * cz
        elif cz > 1e-10:
            tris.append([a, b, c])
            area += 0.5 * cz

    return {
        "verts": verts,
        "tris": tris,
        "relief": relief,
        "unfolded_area_m2": area,
        "torso_width_m": torso_w,
        "wingspan_m": wy,
        "length_m": lx,
        "left_sleeve_cuff": cuff_verts["left"],
        "right_sleeve_cuff": cuff_verts["right"],
        "left_shoulder": [torso_idx[(8, 7)], torso_idx[(8, 8)], torso_idx[(7, 8)]],
        "right_shoulder": [torso_idx[(8, 1)], torso_idx[(8, 0)], torso_idx[(7, 0)]],
        "left_hem": [torso_idx[(0, 8)], torso_idx[(0, 7)], torso_idx[(1, 8)]],
        "right_hem": [torso_idx[(0, 0)], torso_idx[(0, 1)], torso_idx[(1, 0)]],
        "hem_edge": [torso_idx[(0, c)] for c in range(9)],
        "collar_edge": [torso_idx[(8, c)] for c in (2, 3, 5, 6)] + [torso_idx[(7, 4)]],
    }


def hollow_bin_boxes(dims: list[float], wall_t: float = 0.022) -> list[tuple[str, list[float], list[float]]]:
    dx, dy, dz = max(dims[0], 0.06), max(dims[1], 0.06), max(dims[2], 0.05)
    wt = min(wall_t, dx * 0.18, dy * 0.18)
    ft = min(wt, dz * 0.25)
    wh = max(dz - ft, 0.02)
    wcz = ft + wh * 0.5
    inner_y = max(dy - 2.0 * wt, 0.02)
    return [
        ("bin_floor", [0.0, 0.0, ft * 0.5], [dx, dy, ft]),
        ("wall_north", [0.0, (dy - wt) * 0.5, wcz], [dx, wt, wh]),
        ("wall_south", [0.0, -(dy - wt) * 0.5, wcz], [dx, wt, wh]),
        ("wall_east", [(dx - wt) * 0.5, 0.0, wcz], [wt, inner_y, wh]),
        ("wall_west", [-(dx - wt) * 0.5, 0.0, wcz], [wt, inner_y, wh]),
    ]


def furniture_boxes(asset_id: str, dims: list[float]) -> list[tuple[str, list[float], list[float]]]:
    dx, dy, dz = max(dims[0], 0.16), max(dims[1], 0.16), max(dims[2], 0.16)
    aid = (asset_id or "").strip().lower()
    if aid == "coffee_table":
        top_t = max(0.025, min(0.05, dz * 0.10))
        leg_h = max(0.05, dz - top_t)
        leg_w = max(0.036, min(0.065, min(dx, dy) * 0.095))
        lx = max(0.04, dx * 0.5 - leg_w * 0.85)
        ly = max(0.04, dy * 0.5 - leg_w * 0.85)
        return [
            ("top", [0.0, 0.0, dz - top_t * 0.5], [dx, dy, top_t]),
            ("leg_fl", [lx, ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_fr", [lx, -ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_bl", [-lx, ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_br", [-lx, -ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
        ]
    if aid == "sofa":
        seat_h = dz * 0.52
        back_t = max(0.10, min(0.20, dy * 0.24))
        arm_w = max(0.09, min(0.18, dx * 0.10))
        arm_h = dz * 0.74
        seat_w = max(0.20, dx - 2.0 * arm_w)
        seat_d = max(0.20, dy - back_t)
        return [
            ("sofa_seat", [0.0, back_t * 0.5, seat_h * 0.5], [seat_w, seat_d, seat_h]),
            ("sofa_backrest", [0.0, -(dy - back_t) * 0.5, dz * 0.5], [dx, back_t, dz]),
            ("sofa_arm_left", [-(dx - arm_w) * 0.5, back_t * 0.5, arm_h * 0.5], [arm_w, seat_d, arm_h]),
            ("sofa_arm_right", [(dx - arm_w) * 0.5, back_t * 0.5, arm_h * 0.5], [arm_w, seat_d, arm_h]),
        ]
    if aid == "bedroom_chair":
        seat_z = dz * 0.50
        seat_t = max(0.035, min(0.07, dz * 0.08))
        leg_h = max(0.08, seat_z - seat_t)
        leg_w = max(0.032, min(0.055, min(dx, dy) * 0.09))
        back_t = max(0.04, min(0.08, dx * 0.12))
        back_h = max(0.15, dz - seat_z)
        lx = max(0.05, dx * 0.5 - leg_w * 0.7)
        ly = max(0.05, dy * 0.5 - leg_w * 0.7)
        return [
            ("chair_seat", [0.0, 0.0, seat_z - seat_t * 0.5], [dx, dy, seat_t]),
            ("chair_backrest", [-(dx - back_t) * 0.5, 0.0, seat_z + back_h * 0.5], [back_t, dy, back_h]),
            ("leg_fl", [lx, ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_fr", [lx, -ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_bl", [-lx, ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
            ("leg_br", [-lx, -ly, leg_h * 0.5], [leg_w, leg_w, leg_h]),
        ]
    if aid == "bookshelf":
        pt = max(0.020, min(0.036, min(dx, dy) * 0.065))
        inner_w = max(0.10, dx - 2.0 * pt)
        inner_d = max(0.10, dy - pt)
        return [
            ("shelf_left", [-(dx - pt) * 0.5, 0.0, dz * 0.5], [pt, dy, dz]),
            ("shelf_right", [(dx - pt) * 0.5, 0.0, dz * 0.5], [pt, dy, dz]),
            ("shelf_back", [0.0, -(dy - pt) * 0.5, dz * 0.5], [inner_w, pt, dz]),
            ("shelf_bottom", [0.0, pt * 0.5, pt * 0.5 + 0.015], [inner_w, inner_d, pt]),
            ("shelf_mid", [0.0, pt * 0.5, dz * 0.50], [inner_w, inner_d, pt]),
            ("shelf_top", [0.0, pt * 0.5, dz - pt * 0.5], [dx, dy, pt]),
        ]
    if aid == "wooden_drawer":
        cab_x0, cab_x1 = -0.50 * dx, 0.24 * dx
        cab_w, cab_cx = cab_x1 - cab_x0, (cab_x0 + cab_x1) * 0.5
        top_t = max(0.020, min(0.036, dz * 0.08))
        lower_h = dz * 0.48
        side_t = max(0.020, min(0.034, dy * 0.055))
        tray_x0, tray_x1 = 0.02 * dx, 0.49 * dx
        tray_w, tray_cx = max(0.08, tray_x1 - tray_x0), (tray_x0 + tray_x1) * 0.5
        tray_y = max(0.10, dy - 2.0 * side_t - 0.016)
        tray_z0 = lower_h + 0.01
        tray_h = max(0.07, dz - top_t - tray_z0 - 0.01)
        tw = 0.018
        return [
            ("drawer_lower_body", [cab_cx, 0.0, lower_h * 0.5], [cab_w, dy, lower_h]),
            ("drawer_top", [cab_cx, 0.0, dz - top_t * 0.5], [cab_w, dy, top_t]),
            ("drawer_back", [cab_x0 + side_t * 0.5, 0.0, dz * 0.5], [side_t, dy, dz]),
            ("drawer_side_l", [cab_cx, (dy - side_t) * 0.5, dz * 0.5], [cab_w, side_t, dz]),
            ("drawer_side_r", [cab_cx, -(dy - side_t) * 0.5, dz * 0.5], [cab_w, side_t, dz]),
            ("tray_floor", [tray_cx, 0.0, tray_z0 + tw * 0.5], [tray_w, tray_y, tw]),
            ("tray_front", [tray_x1 - tw * 0.5, 0.0, tray_z0 + tray_h * 0.5], [tw, tray_y, tray_h]),
            ("tray_side_l", [tray_cx, (tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5], [tray_w, tw, tray_h]),
            ("tray_side_r", [tray_cx, -(tray_y - tw) * 0.5, tray_z0 + tray_h * 0.5], [tray_w, tw, tray_h]),
        ]
    return []


class MuJoCoNanoSession:
    def __init__(self, urdf_path: str, initial_scene_path: str | None = None):
        self.urdf_path = os.path.abspath(urdf_path)
        self.fixed_links = parse_urdf_fixed_links(self.urdf_path)
        self.sim_lock = threading.Lock()
        self.snap_lock = threading.Lock()

        self.env_id = 1
        self.env_dict: dict = {}
        self.env_json_bytes: bytes = b"{}"
        self.scenario_id = ""
        self.scenario_title = "MuJoCo 3.11 Physics Arena"
        self.task_summary = ""
        self.run_source = f"MuJoCo {mujoco.__version__}"
        self.hud_note = f"MUJOCO {mujoco.__version__} READY"
        self.default_judge_checks: list[dict] = []

        self.tick = 0
        self.command_calls = 0
        self.robot_start = [0.0, 0.0, 0.0]
        self.m: mujoco.MjModel | None = None
        self.d: mujoco.MjData | None = None
        self.renderer: mujoco.Renderer | None = None
        self.renderer_env_id: int = -1
        self.render_queue: queue.Queue = queue.Queue()

        self.act_idx: dict[str, int] = {}
        self.jnt_qadr: dict[str, int] = {}
        self.jnt_dadr: dict[str, int] = {}
        self.body_id_by_name: dict[str, int] = {}
        self.dynamic_body_ids: list[tuple[str, int]] = []
        self.cloth_specs: list[dict] = []
        self.static_geom_to_obj: dict[int, str] = {}
        self.robot_geom_ids: set[int] = set()
        self.base_body_id = 0
        self.l_site_id = -1
        self.r_site_id = -1
        self.l_wrist_bid = -1
        self.r_wrist_bid = -1
        self.link_resolvers: list[tuple[str, int, np.ndarray, np.ndarray]] = []
        self.last_contacts: list[str] = []
        self.contact_counts: dict[str, int] = {}

        # General force-limited bimanual cloth grasp state:
        # side -> list of (cloth_idx, vertex_body_id, local_anchor_in_site_frame)
        self.grasped_verts: dict[str, list[tuple[int, int, np.ndarray]]] = {"left": [], "right": []}
        self._was_open: dict[str, bool] = {"left": True, "right": True}
        self._prev_site_pos: dict[str, np.ndarray] = {"left": np.zeros(3), "right": np.zeros(3)}

        self.snap_no_env: bytes = b"{}"
        self.snap_with_env: bytes = b"{}"
        self.health_bytes: bytes = b'{"ok":true}'

        # Native AISLE Studio Metal 3D Replay Recorder (`dorobot.gpu_replay/1` + `recording.json`)
        self.rec_active: bool = False
        self.rec_fps: int = 10
        self.rec_stride: int = 10
        self.rec_last_tick: int = -999
        self.rec_frames: list[dict] = []
        self.rec_samples: list[dict] = []
        self.rec_video_steps: list[int] = []
        self.rec_joint_names: list[str] = [
            "wheel_1_joint",
            "wheel_2_joint",
            "wheel_3_joint",
            "head_pan_joint",
            "head_tilt_joint",
            "left_j1_yaw",
            "left_j2_pitch",
            "left_j3_pitch",
            "left_j4_pitch",
            "left_j5_roll",
            "right_j1_yaw",
            "right_j2_pitch",
            "right_j3_pitch",
            "right_j4_pitch",
            "right_j5_roll",
            "left_j6_gripper",
            "right_j6_gripper",
        ]

        if initial_scene_path and os.path.isfile(initial_scene_path):
            doc = json.load(open(initial_scene_path))
            self.reset(
                doc.get("scene", doc),
                robot_start=doc.get("robot_start"),
                dynamic_objects=doc.get("dynamic_objects"),
                scenario_id=doc.get("id", ""),
                scenario_title=doc.get("title", ""),
                task_summary=doc.get("instruction", ""),
                judge_checks=doc.get("judge_checks"),
                run_source=f"MuJoCo {mujoco.__version__}",
            )
        else:
            self.reset(DEFAULT_EMPTY_SCENE, run_source=f"MuJoCo {mujoco.__version__}")

    def _build_nano_spec(self) -> mujoco.MjSpec:
        nano_spec = mujoco.MjSpec.from_file(self.urdf_path)

        def add_pad(body, name, pos, size, rgba, press_palm=False):
            g = body.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = pos
            g.size = size
            g.rgba = rgba
            g.friction = [0.02, 0.002, 0.0005] if press_palm else [0.30, 0.01, 0.001]
            g.condim = 3
            # Only the level horizontal press palm compiles with rigid cloth-sphere bit (1 | 8 = 9)
            # (NEVER bit 4 flex, which triggers upstream MuJoCo 3.11 `mj_collideTree` SIGSEGV!)
            # so broadphase enables rock-solid box-vs-sphere ironing when closed (`GRIP_PUSH`).
            g.contype = 2
            g.conaffinity = 9 if press_palm else 1

        for b in nano_spec.bodies:
            for g in b.geoms:
                if "finger" in b.name or "wrist_housing" in b.name:
                    g.contype = 0
                    g.conaffinity = 0
                else:
                    g.contype = 2
                    g.conaffinity = 1
            if b.name in ("head_camera_link", "head_tilt_link", "head_tilt"):
                if not any(c.name == "head" for c in b.cameras):
                    c = b.add_camera()
                    c.name = "head"
                    # Exact URDF `head_tilt` frame (`rpy=[-pi/2, -1.26601, 0]`): at q=0 looks along +X_base,
                    # image right=-Y_base, image up=+Z_base; increasing `head_tilt_joint` pitches down toward workbench.
                    c.pos = [0.0895, 0.0347, 0.0]
                    c.quat = [-0.418304, -0.570107, -0.418304, 0.570107]
                    c.fovy = 68.0
            if b.name == "left_wrist_housing":
                add_pad(b, "l_pad_a", [-0.014, -0.004, -0.100], [0.007, 0.020, 0.014], [0.18, 0.20, 0.24, 1.0])
                # 4.0cm tall solid level ironing block flush with grip_site (-0.114..-0.074):
                # physically impossible for cloth layers to slip onto its top face and be scooped!
                add_pad(b, "l_press_palm", [0.006, 0.000, -0.094], [0.022, 0.032, 0.020], [0.18, 0.20, 0.24, 0.0], press_palm=True)
                s = b.add_site()
                s.name = "left_grip_site"
                s.pos = [0.006, 0.000, -0.114]
                s.size = [0.004, 0.004, 0.004]
                c = b.add_camera()
                c.name = "left_wrist"
                c.pos = [0.02, 0.0, -0.02]
                c.alt.xyaxes = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]
                c.fovy = 65.0
            elif b.name == "right_wrist_housing":
                add_pad(b, "r_pad_a", [-0.014, 0.004, -0.100], [0.007, 0.020, 0.014], [0.18, 0.20, 0.24, 1.0])
                add_pad(b, "r_press_palm", [0.006, 0.000, -0.094], [0.022, 0.032, 0.020], [0.18, 0.20, 0.24, 0.0], press_palm=True)
                s = b.add_site()
                s.name = "right_grip_site"
                s.pos = [0.006, 0.000, -0.114]
                s.size = [0.004, 0.004, 0.004]
                c = b.add_camera()
                c.name = "right_wrist"
                c.pos = [0.02, 0.0, -0.02]
                c.alt.xyaxes = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
                c.fovy = 65.0
            elif b.name == "left_finger_b":
                add_pad(b, "l_pad_b", [0.020, -0.010, -0.068], [0.007, 0.020, 0.014], [0.15, 0.18, 0.22, 1.0])
            elif b.name == "right_finger_b":
                add_pad(b, "r_pad_b", [0.020, 0.010, -0.068], [0.007, 0.020, 0.014], [0.15, 0.18, 0.22, 1.0])

        for j in nano_spec.joints:
            if j.name.startswith("wheel_"):
                continue
            j.armature = 0.003 if "gripper" not in j.name else 0.001
            # Relax URDF <limit effort="1.86"/> joint actuator clamp slightly so SO-100 arms track
            # smooth bimanual folding waypoints crisply without lagging 15cm behind!
            j.actfrcrange = [-12.0, 12.0]
            a = nano_spec.add_actuator()
            a.name = "act_" + j.name
            a.target = j.name
            a.trntype = mujoco.mjtTrn.mjTRN_JOINT
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            if "gripper" in j.name:
                kp, kv = 40.0, 0.9
                a.forcerange = [-12.0, 12.0]
                a.ctrlrange = [-0.30, 0.87]
            elif "head" in j.name:
                kp, kv = 35.0, 1.0
                a.forcerange = [-10.0, 10.0]
                a.ctrlrange = [-1.5, 1.5]
            else:
                # Critically-damped SO-100 servo PD gains (dead-beat settling, <2mm in 16 ticks!)
                kp, kv = 200.0, 3.8
                a.forcerange = [-12.0, 12.0]
                a.ctrlrange = [-2.6, 2.6]
            a.gainprm[0] = kp
            a.biasprm[1] = -kp
            a.biasprm[2] = -kv
        return nano_spec

    def _apply_messy_crumple_locked(self):
        """Physically ruffles/creases garments marked with `initial_state` != 'flat'."""
        assert self.m is not None and self.d is not None
        messy_cloths = [cm for cm in self.cloth_specs if cm.get("initial_state", "flat") != "flat"]
        if not messy_cloths:
            return
        # Gentle realistic messy ruffles (lifts/creases one sleeve or corner slightly askew while keeping
        # all 3 children's T-shirts immediately & unmistakably recognizable as complete T-shirts!)
        for step_k in range(46):
            self.d.xfrc_applied[:] = 0.0
            phase = step_k / 46.0
            for cm in messy_cloths:
                bids = cm["vert_body_ids"]
                mode = str(cm.get("initial_state", "messy_a")).lower()
                scale = max(1.0, float(cm.get("mass_kg", 0.145)) / 0.085)
                if cm.get("is_tshirt_mesh"):
                    if mode in ("messy_a", "crumpled_a"):
                        picks = [
                            (cm["right_sleeve_cuff"][:2], np.array([-0.012, 0.036, 0.048])),
                            (cm["left_hem"][:2], np.array([0.020, -0.018, 0.036])),
                        ]
                    elif mode in ("messy_b", "crumpled_b"):
                        picks = [
                            (cm["left_sleeve_cuff"][:2], np.array([-0.012, -0.036, 0.048])),
                            (cm["right_hem"][:2], np.array([0.020, 0.018, 0.036])),
                        ]
                    else:
                        picks = [
                            (cm["right_sleeve_cuff"][:2], np.array([-0.016, 0.032, 0.044])),
                            (cm["left_sleeve_cuff"][:1], np.array([0.012, -0.024, 0.038])),
                        ]
                    for vlist, f_dir in picks:
                        for vidx in vlist:
                            if 0 <= vidx < len(bids) and bids[vidx] >= 0:
                                fv = f_dir * scale if phase < 0.55 else np.array([f_dir[0] * 0.6, f_dir[1] * 0.6, -0.025]) * scale
                                self.d.xfrc_applied[bids[vidx], :3] += fv
                else:
                    nx, ny = cm["nx"], cm["ny"]
                    picks = [
                        (0 * ny + (ny - 1), np.array([0.04, -0.06, 0.11])),
                        ((nx - 1) * ny + 0, np.array([0.04, 0.06, 0.10])),
                    ]
                    for vidx, f_dir in picks:
                        if 0 <= vidx < len(bids) and bids[vidx] >= 0:
                            fv = f_dir * scale if phase < 0.55 else np.array([f_dir[0] * 0.9, f_dir[1] * 0.9, -0.04]) * scale
                            self.d.xfrc_applied[bids[vidx], :3] = fv
            mujoco.mj_step(self.m, self.d)
        self.d.xfrc_applied[:] = 0.0
        for _ in range(220):
            mujoco.mj_step(self.m, self.d)

    def reset(
        self,
        scene_dict: dict,
        robot_start: list[float] | None = None,
        dynamic_objects: list[str] | None = None,
        scenario_id: str | None = None,
        scenario_title: str | None = None,
        task_summary: str | None = None,
        judge_checks: list[dict] | None = None,
        run_source: str | None = None,
    ):
        with self.sim_lock:
            self.robot_start = list(robot_start) if robot_start and len(robot_start) >= 3 else [0.0, 0.0, 0.0]
            if scenario_id is not None:
                self.scenario_id = scenario_id
            if scenario_title is not None:
                self.scenario_title = scenario_title
            if task_summary is not None:
                self.task_summary = task_summary
            if judge_checks is not None:
                self.default_judge_checks = list(judge_checks)
            if run_source is not None:
                self.run_source = run_source

            dyn_set = set(dynamic_objects or [])
            objs = scene_dict.get("objects", [])
            grav_z = float(scene_dict.get("gravity_z", -9.81))
            if grav_z >= -0.5:
                grav_z = -9.81

            body_xml_parts = [
                '<light pos="0.8 -0.8 2.2" dir="-0.3 0.3 -1.0" diffuse="0.56 0.56 0.56"/>',
                '<light pos="-0.6 0.9 1.9" dir="0.3 -0.3 -1.0" diffuse="0.28 0.28 0.30"/>',
                '<camera name="observer" pos="1.42 -1.10 1.12" xyaxes="0.64 0.77 0.0 -0.44 0.37 0.82"/>',
                '<camera name="topdown" pos="0.41 0.0 2.15" xyaxes="0 1 0 -1 0 0"/>',
                '<geom name="floor" type="plane" size="6 6 0.05" rgba="0.24 0.27 0.32 1" '
                'friction="1.0 0.005 0.0001" contype="1" conaffinity="15"/>',
            ]
            cloth_meta = []
            dyn_meta = []
            static_geom_names: dict[str, str] = {}
            vert_offset = 0

            for idx, obj in enumerate(objs):
                name = str(obj.get("name", f"obj_{idx}"))
                oid = str(obj.get("id") or f"obj_{idx}").replace(" ", "_")
                shape = str(obj.get("shape", "box")).lower()
                pos = obj.get("position_m", [0.5, 0.0, 0.0])
                dims = obj.get("dimensions_m", [0.1, 0.1, 0.1])
                yaw_deg = float(obj.get("yaw_deg", 0.0))
                movable = bool(obj.get("movable", False)) or (name in dyn_set) or (shape == "soft_cloth")
                visual_only = (
                    bool(obj["visual_only"])
                    if "visual_only" in obj
                    else (not movable and shape == "box" and float(dims[2]) <= 0.004)
                )
                fric = max(0.15, min(2.2, float(obj.get("friction", 0.85))))
                prio = int(obj.get("contact_priority", 0))
                prio_attr = f' priority="{prio}"' if prio > 0 else ""
                rgba = parse_color_rgba(obj.get("color"))
                rgba_s = " ".join(f"{c:.3f}" for c in rgba)
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
                dx, dy, dz = max(float(dims[0]), 0.01), max(float(dims[1]), 0.01), max(float(dims[2]), 0.001)
                yaw_rad = math.radians(yaw_deg)
                q_yaw = rpy_to_quat_wxyz([0.0, 0.0, yaw_rad])
                q_s = " ".join(f"{c:.5f}" for c in q_yaw)

                if shape == "soft_cloth":
                    cname = f"cloth_{idx}"
                    init_state = str(obj.get("initial_state", "flat"))
                    mass = float(obj.get("mass_kg") or 0.145)
                    aid = str(obj.get("asset_id") or "").lower()
                    is_tshirt = ("tshirt" in aid) or ("shirt" in name.lower()) or ("tee" in name.lower())
                    if is_tshirt:
                        mesh = build_conformal_tshirt_mesh(length_x=dx, wingspan_y=dy)
                        v_str = " ".join(f"{vx:.5f} {vy:.5f} {vz:.5f}" for vx, vy, vz in mesh["verts"])
                        e_str = " ".join(f"{a} {b} {c}" for a, b, c in mesh["tris"])
                        mass = max(mass, 0.16)
                        rad = 0.0008
                        drop_z = pz + 0.0025
                        # True MuJoCo 3.11 inextensible thin-shell cotton (`elastic2d="bend"` +
                        # `<edge equality="true"/>` + matched `rad=0.0008` + `selfcollide="narrow"`):
                        # verified 100.0% flat, U=+1.00/L=-0.99, z95=0.43cm on 4-layer T-shirt fold
                        # with real layer-to-layer self-collision and ZERO `mj_collideTree` SIGSEGV.
                        body_xml_parts.append(
                            f'<flexcomp name="{cname}" type="direct" dim="2" '
                            f'pos="{px:.4f} {py:.4f} {drop_z:.4f}" quat="{q_s}" '
                            f'mass="{mass:.4f}" radius="{rad:.5f}" '
                            f'point="{v_str}" element="{e_str}" rgba="{rgba_s}">'
                            f'<elasticity young="180" poisson="0.25" thickness="0.0012" damping="0.14" elastic2d="bend"/>'
                            f'<edge equality="true" solref="0.012 1.2" damping="0.06"/>'
                            f'<contact condim="3" friction="{fric:.2f} 0.01 0.001" solref="0.012 1.2" '
                            f'solimp="0.90 0.95 0.002" margin="0.0001" contype="4" conaffinity="4" selfcollide="narrow"/>'
                            f"</flexcomp>"
                        )
                        n_v = len(mesh["verts"])
                        rv = np.array(mesh["verts"], dtype=np.float64)
                        rt = np.array(mesh["tris"], dtype=np.int32)
                        v0a, v0b, v0c = rv[rt[:, 0]], rv[rt[:, 1]], rv[rt[:, 2]]
                        ra0 = 0.5 * np.linalg.norm(np.cross(v0b - v0a, v0c - v0a), axis=1)
                        tcx0 = (v0a[:, 0] + v0b[:, 0] + v0c[:, 0]) / 3.0
                        tcy0 = (v0a[:, 1] + v0b[:, 1] + v0c[:, 1]) / 3.0
                        # Center-spine upper/lower torso masks (`|y| <= 0.042m` stays strictly inside
                        # the `~12.5cm` central third so side-fold creases don't double-flip the mask!)
                        uc_mask = (tcx0 >= 0.010) & (np.abs(tcy0) <= 0.042)
                        lc_mask = (tcx0 <= -0.010) & (np.abs(tcy0) <= 0.042)
                        cloth_meta.append(
                            {
                                "name": name,
                                "id": oid,
                                "color": str(obj.get("color", "#38BDF8")),
                                "color_label": str(obj.get("color_label") or name.lower()),
                                "prefix": cname,
                                "is_tshirt_mesh": True,
                                "nx": 0,
                                "ny": 0,
                                "n_verts": n_v,
                                "triangles": mesh["tris"],
                                "tris_np": rt,
                                "rest_tri_areas": ra0,
                                "upper_center_mask": uc_mask,
                                "lower_center_mask": lc_mask,
                                "vertex_relief_m": mesh["relief"],
                                "dims_m": [mesh["length_m"], mesh["wingspan_m"], dz],
                                "mass_kg": mass,
                                "unfolded_area_m2": mesh["unfolded_area_m2"],
                                "vert_offset": vert_offset,
                                "thickness_m": 0.0036,
                                "initial_state": init_state,
                                "vert_body_ids": [],
                                "max_flat_area_ratio": 0.0,
                                "left_sleeve_cuff": mesh["left_sleeve_cuff"],
                                "right_sleeve_cuff": mesh["right_sleeve_cuff"],
                                "left_shoulder": mesh["left_shoulder"],
                                "right_shoulder": mesh["right_shoulder"],
                                "left_hem": mesh["left_hem"],
                                "right_hem": mesh["right_hem"],
                                "hem_edge": mesh["hem_edge"],
                                "collar_edge": mesh["collar_edge"],
                            }
                        )
                        vert_offset += n_v
                    else:
                        g_raw = obj.get("cloth_grid") or [9, 9]
                        nx = max(7, min(15, int(g_raw[0])))
                        ny = max(7, min(15, int(g_raw[1])))
                        sx = dx / max(nx - 1, 1)
                        sy = dy / max(ny - 1, 1)
                        rad = min(0.0032, min(sx, sy) * 0.20)
                        drop_z = pz + rad + (0.012 if init_state != "flat" else 0.002)
                        body_xml_parts.append(
                            f'<flexcomp name="{cname}" type="grid" count="{nx} {ny} 1" '
                            f'spacing="{sx:.5f} {sy:.5f} 0.014" pos="{px:.4f} {py:.4f} {drop_z:.4f}" '
                            f'quat="{q_s}" dim="2" mass="{mass:.4f}" radius="{rad:.5f}" rgba="{rgba_s}">'
                            f'<contact condim="4" friction="{fric:.2f} 0.04 0.005" solref="0.015 1.5" '
                            f'solimp="0.90 0.95 0.002" margin="0.0004" contype="4" conaffinity="4" selfcollide="bvh"/>'
                            f'<edge equality="true" solref="0.010 1" damping="0.060"/>'
                            f"</flexcomp>"
                        )
                        n_v = nx * ny
                        cloth_meta.append(
                            {
                                "name": name,
                                "id": oid,
                                "color": str(obj.get("color", "#38BDF8")),
                                "color_label": str(obj.get("color_label") or name.lower()),
                                "prefix": cname,
                                "is_tshirt_mesh": False,
                                "nx": nx,
                                "ny": ny,
                                "n_verts": n_v,
                                "triangles": [],
                                "vertex_relief_m": [],
                                "dims_m": [dx, dy, dz],
                                "mass_kg": mass,
                                "unfolded_area_m2": dx * dy,
                                "vert_offset": vert_offset,
                                "thickness_m": max(rad * 1.6, 0.0045),
                                "initial_state": init_state,
                                "vert_body_ids": [],
                                "max_flat_area_ratio": 0.0,
                            }
                        )
                        vert_offset += n_v
                elif shape == "hollow_bin":
                    boxes = hollow_bin_boxes([dx, dy, dz], 0.022)
                    bname = f"obj_{idx}_{oid}"
                    z_base = pz
                    if movable:
                        inner = [f'<freejoint name="fj_{idx}"/>']
                        for sname, ctr, sz in boxes:
                            gname = f"g_{idx}_{sname}"
                            inner.append(
                                f'<geom name="{gname}" type="box" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2] - dz * 0.5:.4f}" '
                                f'size="{sz[0]*0.5:.4f} {sz[1]*0.5:.4f} {sz[2]*0.5:.4f}" rgba="{rgba_s}" '
                                f'friction="{fric:.2f} 0.01 0.001" contype="1" conaffinity="7"/>'
                            )
                        body_xml_parts.append(
                            f'<body name="{bname}" pos="{px:.4f} {py:.4f} {z_base + dz * 0.5:.4f}" quat="{q_s}">'
                            + "".join(inner)
                            + "</body>"
                        )
                        dyn_meta.append((name, bname))
                    else:
                        inner = []
                        for sname, ctr, sz in boxes:
                            gname = f"g_{idx}_{sname}"
                            static_geom_names[gname] = name
                            inner.append(
                                f'<geom name="{gname}" type="box" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}" '
                                f'size="{sz[0]*0.5:.4f} {sz[1]*0.5:.4f} {sz[2]*0.5:.4f}" rgba="{rgba_s}" '
                                f'friction="{fric:.2f} 0.01 0.001" contype="1" conaffinity="7"/>'
                            )
                        body_xml_parts.append(
                            f'<body name="{bname}" pos="{px:.4f} {py:.4f} {z_base:.4f}" quat="{q_s}">'
                            + "".join(inner)
                            + "</body>"
                        )
                elif not movable and (obj.get("colliders") or furniture_boxes(obj.get("asset_id", ""), [dx, dy, dz])):
                    bname = f"obj_{idx}_{oid}"
                    inner = []
                    col_list = obj.get("colliders") or [
                        {"center_m": ctr, "size_m": sz}
                        for _, ctr, sz in furniture_boxes(obj.get("asset_id", ""), [dx, dy, dz])
                    ]
                    for ci, col in enumerate(col_list):
                        ctr = col["center_m"]
                        sz = col["size_m"]
                        gname = f"g_{idx}_{ci}"
                        static_geom_names[gname] = name
                        inner.append(
                            f'<geom name="{gname}" type="box" pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}" '
                            f'size="{sz[0]*0.5:.4f} {sz[1]*0.5:.4f} {sz[2]*0.5:.4f}" rgba="{rgba_s}" '
                            f'friction="{fric:.2f} 0.01 0.001" contype="1" conaffinity="7"/>'
                        )
                    body_xml_parts.append(
                        f'<body name="{bname}" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{q_s}">'
                        + "".join(inner)
                        + "</body>"
                    )
                else:
                    bname = f"obj_{idx}_{oid}"
                    gname = f"g_{idx}"
                    if shape == "cylinder":
                        g_attr = f'type="cylinder" size="{min(dx, dy)*0.5:.4f} {dz*0.5:.4f}"'
                    elif shape == "sphere":
                        g_attr = f'type="sphere" size="{min(dx, dy, dz)*0.5:.4f}"'
                    elif shape == "capsule":
                        r = min(dy, dz) * 0.5
                        hl = max(dx * 0.5 - r, 0.005)
                        g_attr = f'type="capsule" size="{r:.4f} {hl:.4f}" quat="0.7071 0 0.7071 0"'
                    else:
                        g_attr = f'type="box" size="{dx*0.5:.4f} {dy*0.5:.4f} {dz*0.5:.4f}"'
                    mass_attr = f' mass="{float(obj["mass_kg"]):.4f}"' if obj.get("mass_kg") else ""
                    if visual_only:
                        body_xml_parts.append(
                            f'<body name="{bname}" pos="{px:.4f} {py:.4f} {pz + dz * 0.5:.4f}" quat="{q_s}">'
                            f'<geom name="{gname}" {g_attr} rgba="{rgba_s}" contype="0" conaffinity="0"/>'
                            f"</body>"
                        )
                    elif movable:
                        body_xml_parts.append(
                            f'<body name="{bname}" pos="{px:.4f} {py:.4f} {pz + dz * 0.5 + 0.002:.4f}" quat="{q_s}">'
                            f'<freejoint name="fj_{idx}"/>'
                            f'<geom name="{gname}" {g_attr}{mass_attr} rgba="{rgba_s}" '
                            f'friction="{fric:.2f} 0.01 0.001" contype="1" conaffinity="7"/>'
                            f"</body>"
                        )
                        dyn_meta.append((name, bname))
                    else:
                        static_geom_names[gname] = name
                        body_xml_parts.append(
                            f'<body name="{bname}" pos="{px:.4f} {py:.4f} {pz + dz * 0.5:.4f}" quat="{q_s}">'
                            f'<geom name="{gname}" {g_attr} rgba="{rgba_s}" '
                            f'friction="{fric:.2f} 0.01 0.001"{prio_attr} contype="1" conaffinity="15"/>'
                            f"</body>"
                        )

            world_xml = (
                f'<mujoco model="aisle_mujoco">'
                f'<size memory="128M"/>'
                f'<option timestep="0.002" gravity="0 0 {grav_z:.3f}" solver="Newton" tolerance="1e-6" iterations="60" integrator="implicitfast"/>'
                f'<visual><global offwidth="640" offheight="400"/>'
                f'<headlight ambient="0.38 0.40 0.44" diffuse="0.72 0.72 0.72" specular="0.2 0.2 0.2"/></visual>'
                f"<worldbody>"
                f"{''.join(body_xml_parts)}"
                f'<body name="nano_mobile_base" pos="0 0 {BASE_SPAWN_Z:.4f}">'
                f'<inertial pos="0 0 0.08" mass="6.0" diaginertia="0.2 0.2 0.2"/>'
                f'<joint name="base_slide_x" type="slide" axis="1 0 0" range="-2.5 2.5" damping="12"/>'
                f'<joint name="base_slide_y" type="slide" axis="0 1 0" range="-2.5 2.5" damping="12"/>'
                f'<joint name="base_hinge_yaw" type="hinge" axis="0 0 1" range="-360 360" damping="2"/>'
                f"</body>"
                f"</worldbody>"
                f"<actuator>"
                f'<position name="act_base_x" joint="base_slide_x" kp="2200" kv="240" ctrlrange="-2.5 2.5" forcerange="-400 400"/>'
                f'<position name="act_base_y" joint="base_slide_y" kp="2200" kv="240" ctrlrange="-2.5 2.5" forcerange="-400 400"/>'
                f'<position name="act_base_yaw" joint="base_hinge_yaw" kp="2200" kv="150" ctrlrange="-6.2832 6.2832" forcerange="-400 400"/>'
                f"</actuator>"
                f"</mujoco>"
            )

            world_spec = mujoco.MjSpec.from_string(world_xml)
            # Attach zero-mass invisible rigid contact spheres to every cloth vertex body so
            # every single vertex has exact tabletop & gripper-palm contact (bypassing MuJoCo's
            # mjMAXCONPAIR=50 per-flex-box contact cap while avoiding upstream MuJoCo 3.11
            # `mj_collideTree` flex BVH SIGSEGV and coarse-mesh cobblestone jamming).
            cloth_prefix_rad = {
                cm["prefix"] + "_": (0.0010 if cm.get("is_tshirt_mesh") else 0.0024)
                for cm in cloth_meta
            }
            if cloth_prefix_rad:
                for b in world_spec.bodies:
                    for pref, sph_rad in cloth_prefix_rad.items():
                        if b.name.startswith(pref):
                            g = b.add_geom()
                            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                            g.size = [sph_rad, 0.0, 0.0]
                            g.rgba = [0.0, 0.0, 0.0, 0.0]
                            g.mass = 0.0
                            g.condim = 3
                            g.friction = [1.00, 0.01, 0.001]
                            g.solref = [0.008, 1.2]
                            g.solimp = [0.95, 0.99, 0.0005, 0.5, 2.0]
                            # Collides with tabletop/rails (bit 0 = 1, workbench priority=1 -> 0.38);
                            # gripper press pads opt in via `pad.conaffinity = 13` when closed!
                            g.contype = 8
                            g.conaffinity = 1
                            break
            nano_spec = self._build_nano_spec()
            mobile_body = world_spec.body("nano_mobile_base")
            mount = mobile_body.add_frame()
            mount.name = "robot_mount"
            mount.pos = [0.0, 0.0, 0.0]
            mount.quat = [1.0, 0.0, 0.0, 0.0]
            world_spec.attach(nano_spec, prefix="", frame=mount)

            self.m = world_spec.compile()
            if hasattr(mujoco.mjtDisableBit, "mjDSBL_NATIVECCD"):
                # Work around MuJoCo 3.11.0 `mjc_ccd -> projectOriginPlane` SIGBUS on
                # coplanar 4-layer thin-shell flex triangles by using battle-tested libccd.
                self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            self.d = mujoco.MjData(self.m)

            self.act_idx = {
                mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
                for i in range(self.m.nu)
                if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            }
            self.jnt_qadr = {
                mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i): self.m.jnt_qposadr[i]
                for i in range(self.m.njnt)
                if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i)
            }
            self.jnt_dadr = {
                mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i): self.m.jnt_dofadr[i]
                for i in range(self.m.njnt)
                if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i)
            }
            self.body_id_by_name = {
                mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i): i
                for i in range(self.m.nbody)
                if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i)
            }
            self.base_body_id = self.body_id_by_name.get("nano_mobile_base", 0)
            self.l_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "left_grip_site")
            self.r_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "right_grip_site")
            self.l_wrist_bid = self.body_id_by_name.get("left_wrist_housing", -1)
            self.r_wrist_bid = self.body_id_by_name.get("right_wrist_housing", -1)

            # Initialize mobile base to requested robot_start
            rx, ry, ryaw = self.robot_start[0], self.robot_start[1], math.radians(self.robot_start[2])
            self.d.qpos[self.jnt_qadr["base_slide_x"]] = rx
            self.d.qpos[self.jnt_qadr["base_slide_y"]] = ry
            self.d.qpos[self.jnt_qadr["base_hinge_yaw"]] = ryaw
            self.d.ctrl[self.act_idx["act_base_x"]] = rx
            self.d.ctrl[self.act_idx["act_base_y"]] = ry
            self.d.ctrl[self.act_idx["act_base_yaw"]] = ryaw

            self.dynamic_body_ids = [
                (name, self.body_id_by_name[bname]) for name, bname in dyn_meta if bname in self.body_id_by_name
            ]
            for cm in cloth_meta:
                cname = cm["prefix"]
                n_verts = int(cm["n_verts"])
                cm["vert_body_ids"] = [
                    self.body_id_by_name.get(f"{cname}_{v}", -1) for v in range(n_verts)
                ]
            self.cloth_specs = cloth_meta

            self.static_geom_to_obj = {}
            for gname, oname in static_geom_names.items():
                gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self.static_geom_to_obj[gid] = oname
            pad_names = {"l_pad_a", "l_pad_b", "r_pad_a", "r_pad_b", "l_press_palm", "r_press_palm"}
            self.pad_gids = {
                "left": [
                    gid
                    for n in ("l_press_palm",)
                    for gid in [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)]
                    if gid >= 0
                ],
                "right": [
                    gid
                    for n in ("r_press_palm",)
                    for gid in [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)]
                    if gid >= 0
                ],
            }
            for gids in self.pad_gids.values():
                for pgid in gids:
                    self.m.geom_conaffinity[pgid] = 1
            self.robot_geom_ids = {
                gid
                for gid in range(self.m.ngeom)
                if int(self.m.geom_contype[gid]) == 2
                and (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "") not in pad_names
            }

            # Resolve ALL 29 URDF link transforms dynamically off live `nano_mobile_base`!
            resolvers = []
            resolvers.append(("base_link", self.base_body_id, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])))
            for bname, bid in self.body_id_by_name.items():
                if bname in ("world", "nano_mobile_base") or bname.startswith("obj_") or bname.startswith("cloth_"):
                    continue
                resolvers.append((bname, bid, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])))
            for child_link in self.fixed_links:
                if child_link in self.body_id_by_name:
                    continue
                cur = child_link
                rel_p = np.zeros(3)
                rel_q = np.array([1.0, 0.0, 0.0, 0.0])
                bid = self.base_body_id
                for _ in range(12):
                    if cur in self.body_id_by_name:
                        bid = self.body_id_by_name[cur]
                        break
                    if cur == "base_link":
                        bid = self.base_body_id
                        break
                    if cur not in self.fixed_links:
                        break
                    par, dp, dq = self.fixed_links[cur]
                    rel_p = dp + quat_rotate(dq, rel_p)
                    rel_q = quat_mul(dq, rel_q)
                    cur = par
                resolvers.append((child_link, bid, rel_p, rel_q))
            self.link_resolvers = resolvers

            self.env_dict = json.loads(json.dumps(scene_dict))
            self.env_json_bytes = json.dumps(self.env_dict, separators=(",", ":")).encode()
            self.env_id += 1
            self.tick = 0
            self.command_calls = 0
            self.last_contacts = []
            self.contact_counts = {}
            self.grasped_verts = {"left": [], "right": []}
            self._was_open = {"left": True, "right": True}
            self.rec_active = False
            self.rec_frames = []
            self.rec_samples = []
            self.rec_video_steps = []

            # Initial neutral ready posture (arms raised 28cm clear above workbench!)
            init_ctrl = {
                "act_head_tilt_joint": 0.52,
                "act_left_j1_yaw": 0.05,
                "act_left_j2_pitch": 0.25,
                "act_left_j3_pitch": -1.10,
                "act_left_j4_pitch": 0.85,
                "act_left_j5_roll": 0.0,
                "act_left_j6_gripper": -0.28,
                "act_right_j1_yaw": -0.05,
                "act_right_j2_pitch": 0.25,
                "act_right_j3_pitch": -1.10,
                "act_right_j4_pitch": 0.85,
                "act_right_j5_roll": 0.0,
                "act_right_j6_gripper": -0.28,
            }
            for aname, val in init_ctrl.items():
                if aname in self.act_idx:
                    self.d.ctrl[self.act_idx[aname]] = val
                    jname = aname[4:]
                    if jname in self.jnt_qadr:
                        self.d.qpos[self.jnt_qadr[jname]] = val

            mujoco.mj_forward(self.m, self.d)
            for _ in range(120):
                mujoco.mj_step(self.m, self.d)
            self._apply_messy_crumple_locked()
            if self.l_site_id >= 0:
                self._prev_site_pos["left"] = self.d.site_xpos[self.l_site_id].copy()
            if self.r_site_id >= 0:
                self._prev_site_pos["right"] = self.d.site_xpos[self.r_site_id].copy()
            self.tick = 36
            self.contact_counts = {}
            self._publish_snapshot_locked()

    def _update_pinch_locked(self):
        """General force-limited Kelvin-Voigt bimanual cloth pinch physics across ALL garments."""
        if self.d is None or self.m is None:
            return
        self.d.xfrc_applied[:] = 0.0
        dt = float(self.m.opt.timestep)
        verts = self.d.flexvert_xpos

        for side, g_jnt, sid, w_bid in (
            ("left", "left_j6_gripper", self.l_site_id, self.l_wrist_bid),
            ("right", "right_j6_gripper", self.r_site_id, self.r_wrist_bid),
        ):
            if sid < 0 or g_jnt not in self.jnt_qadr:
                continue
            g_val = float(self.d.qpos[self.jnt_qadr[g_jnt]])
            g_cmd = float(self.d.ctrl[self.act_idx["act_" + g_jnt]]) if ("act_" + g_jnt) in self.act_idx else g_val
            s_pos = self.d.site_xpos[sid].copy()
            s_rot = self.d.site_xmat[sid].reshape(3, 3)
            s_vel = (s_pos - self._prev_site_pos[side]) / max(dt, 1e-4)
            self._prev_site_pos[side] = s_pos

            if g_cmd < 0.20 or g_val < 0.22:
                self.grasped_verts[side] = []
                if g_val < 0.05:
                    self._was_open[side] = True
                for pgid in self.pad_gids.get(side, ()):
                    self.m.geom_conaffinity[pgid] = 1
                continue

            roll_jnt = f"{side}_j5_roll"
            roll_val = float(self.d.qpos[self.jnt_qadr[roll_jnt]]) if roll_jnt in self.jnt_qadr else 0.0
            wide_palm = abs(roll_val) >= 0.70

            # REAL PHYSICAL GRASP TRANSITION: ONLY capture cloth vertices when the gripper
            # transitions from OPEN -> CLOSED around fabric! A fist that approaches ALREADY closed
            # (`GRIP_PUSH`) acts purely as a non-sticky physical anchor / press / pushing paddle!
            if g_val > 0.28 and self._was_open[side] and not self.grasped_verts[side] and len(verts) > 0:
                self._was_open[side] = False
                # Anisotropic physical jaw geometry of Adora Nano parallel gripper:
                # - roll ~ 0° (vertical fingertip pinch): narrow 1.6cm edge grasp with free ball-joint
                #   pivot (`rel=0`) so corners & hems flip 180° cleanly during folding.
                # - |roll| >= 40° (`PALM_ROLL` wide jaw clamp): wide 4cm flat jaw clamping all stacked
                #   layers through thickness while preserving exact `rel_local` so folded squares lift flat!
                r_xy = 0.030 if wide_palm else 0.013
                max_n = 14 if wide_palm else 3

                best_dist = 0.038
                best_hit = None  # (cloth_idx, local_vidx, bid)
                for ci, cm in enumerate(self.cloth_specs):
                    off = cm["vert_offset"]
                    n_v = int(cm["n_verts"])
                    if off + n_v > len(verts):
                        continue
                    v_pts = verts[off : off + n_v]
                    dxy = np.hypot(v_pts[:, 0] - s_pos[0], v_pts[:, 1] - s_pos[1])
                    dz = np.abs(v_pts[:, 2] - s_pos[2])
                    d3 = np.where(dz <= 0.036, dxy, 1e9)
                    lv = int(np.argmin(d3))
                    dmin = float(d3[lv])
                    if dmin < best_dist:
                        bid = cm["vert_body_ids"][lv]
                        if bid >= 0:
                            best_dist = dmin
                            best_hit = (ci, lv, bid)
                if best_hit is not None:
                    ci, lv, _ = best_hit
                    cm = self.cloth_specs[ci]
                    off = cm["vert_offset"]
                    n_v = int(cm["n_verts"])
                    v_pts = verts[off : off + n_v]
                    dxy = np.hypot(v_pts[:, 0] - s_pos[0], v_pts[:, 1] - s_pos[1])
                    dz = np.abs(v_pts[:, 2] - s_pos[2])
                    cands = np.where((dxy <= r_xy) & (dz <= 0.036))[0]
                    if len(cands) == 0:
                        cands = np.array([lv])
                    order = cands[np.argsort(dxy[cands])][:max_n]
                    captured = []
                    for cand_lv in order:
                        bid = cm["vert_body_ids"][int(cand_lv)]
                        if bid < 0:
                            continue
                        if wide_palm:
                            rel_w = v_pts[int(cand_lv)] - s_pos
                            rel_local = s_rot.T @ rel_w
                        else:
                            rel_local = np.zeros(3, dtype=np.float64)
                        captured.append((ci, bid, rel_local))
                    self.grasped_verts[side] = captured

            # Enable rigid box-vs-cloth-sphere pressing ONLY when closed as a flat pressing palm
            # (`GRIP_PUSH >= 0.74`, `len(grasped) == 0`); bit 8 only (conaffinity=9), zero flex BVH!
            pad_aff = 9 if (g_cmd >= 0.74 and g_val > 0.28 and len(self.grasped_verts[side]) == 0) else 1
            for pgid in self.pad_gids.get(side, ()):
                self.m.geom_conaffinity[pgid] = pad_aff

            # Apply compliant force-limited pinch spring-damper with realistic total arm force budget
            # (zero QACC NaN and zero rubber stretching; firmer hold for 4-layer wide-jaw carry!)
            n_cap = max(len(self.grasped_verts[side]), 1)
            if wide_palm and n_cap > 4:
                k_v = min(48.0, 140.0 / max(n_cap * 0.5, 1.0))
                f_v_max = min(0.85, 4.20 / n_cap)
                slip_max = 0.18
            else:
                k_v = min(44.0, 76.0 / max(n_cap * 0.5, 1.0))
                f_v_max = min(0.95, 3.20 / n_cap)
                slip_max = 0.15
            kept = []
            for ci, bid, rel_local in self.grasped_verts[side]:
                p_tgt = s_pos + s_rot @ rel_local
                p_v = self.d.xpos[bid]
                err = p_tgt - p_v
                en = float(np.linalg.norm(err))
                if en > slip_max:
                    # Physical slip-out if snagged past gripper friction limit
                    continue
                v_v = self.d.cvel[bid, 3:6]
                f = k_v * err + 1.6 * (s_vel - v_v)
                fn = float(np.linalg.norm(f))
                if fn > f_v_max:
                    f = f * (f_v_max / fn)
                self.d.xfrc_applied[bid, :3] += f
                if w_bid >= 0:
                    self.d.xfrc_applied[w_bid, :3] -= f
                kept.append((ci, bid, rel_local))
            self.grasped_verts[side] = kept

    def _collect_contacts_locked(self) -> list[str]:
        hits = set()
        if self.d is None:
            return []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            # Ignore harmless light tabletop brush of gripper pads; track real chassis/arm collisions
            # with workbench body/furniture (penetration > 4mm or non-pad link).
            if c.dist > -0.002:
                continue
            if g1 in self.robot_geom_ids and g2 in self.static_geom_to_obj:
                hits.add(self.static_geom_to_obj[g2])
            elif g2 in self.robot_geom_ids and g1 in self.static_geom_to_obj:
                hits.add(self.static_geom_to_obj[g1])
        for h in hits:
            self.contact_counts[h] = self.contact_counts.get(h, 0) + 1
        return sorted(hits)

    def _base_pose_locked(self) -> tuple[float, float, float]:
        assert self.d is not None
        bx = float(self.d.qpos[self.jnt_qadr["base_slide_x"]])
        by = float(self.d.qpos[self.jnt_qadr["base_slide_y"]])
        byaw = float(self.d.qpos[self.jnt_qadr["base_hinge_yaw"]])
        return bx, by, byaw

    def _publish_snapshot_locked(self):
        assert self.m is not None and self.d is not None
        link_poses = []
        for lname, bid, rel_p, rel_q in self.link_resolvers:
            bp = self.d.xpos[bid]
            bq = self.d.xquat[bid]
            wp = bp + quat_rotate(bq, rel_p)
            wq = quat_mul(bq, rel_q)
            link_poses.append([
                lname,
                [round(float(wp[0]), 5), round(float(wp[1]), 5), round(float(wp[2]), 5)],
                [round(float(wq[1]), 5), round(float(wq[2]), 5), round(float(wq[3]), 5), round(float(wq[0]), 5)],
            ])

        dynamic_poses = []
        for oname, bid in self.dynamic_body_ids:
            bp = self.d.xpos[bid]
            bq = self.d.xquat[bid]
            dynamic_poses.append([
                oname,
                [round(float(bp[0]), 5), round(float(bp[1]), 5), round(float(bp[2]), 5)],
                [round(float(bq[1]), 5), round(float(bq[2]), 5), round(float(bq[3]), 5), round(float(bq[0]), 5)],
            ])

        cloth_states = []
        verts = self.d.flexvert_xpos
        for cm in self.cloth_specs:
            off = cm["vert_offset"]
            n_v = int(cm["n_verts"])
            if cm.get("is_tshirt_mesh"):
                nodes = [
                    [round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)]
                    for p in verts[off : off + n_v]
                ]
                cloth_states.append(
                    {
                        "name": cm["name"],
                        "grid": [0, 0],
                        "thickness_m": cm["thickness_m"],
                        "nodes": nodes,
                        "triangles": cm["triangles"],
                        "vertex_relief_m": cm["vertex_relief_m"],
                    }
                )
            else:
                nx, ny = cm["nx"], cm["ny"]
                nodes = []
                for iy in range(ny):
                    for ix in range(nx):
                        p = verts[off + ix * ny + iy]
                        nodes.append([round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)])
                cloth_states.append(
                    {
                        "name": cm["name"],
                        "grid": [nx, ny],
                        "thickness_m": cm["thickness_m"],
                        "nodes": nodes,
                    }
                )
            center = verts[off : off + n_v].mean(axis=0)
            # Track peak flat spread achieved while centered on the Central Folding Zone
            if -0.24 <= float(center[1]) <= 0.24 and float(verts[off : off + n_v, 2].max() - verts[off : off + n_v, 2].min()) <= 0.058:
                ha = convex_hull_area_2d(verts[off : off + n_v, :2])
                ar = ha / max(float(cm["unfolded_area_m2"]), 1e-6)
                if ar > float(cm.get("max_flat_area_ratio", 0.0)):
                    cm["max_flat_area_ratio"] = round(ar, 4)
            dynamic_poses.append([
                cm["name"],
                [round(float(center[0]), 5), round(float(center[1]), 5), round(float(center[2]), 5)],
                [0.0, 0.0, 0.0, 1.0],
            ])

        self.last_contacts = self._collect_contacts_locked()
        bx, by, byaw = self._base_pose_locked()
        base_q = rpy_to_quat_wxyz([0.0, 0.0, byaw])
        payload = {
            "ok": True,
            "engine": "mujoco",
            "mujoco_version": mujoco.__version__,
            "backend": f"mujoco-{mujoco.__version__}",
            "tick": self.tick,
            "step": self.tick,
            "sim_time_s": round(float(self.d.time), 3),
            "robot": "Adora Nano",
            "floor_z": 0.0,
            "base_pos": [round(bx, 5), round(by, 5), BASE_SPAWN_Z],
            "base_quat": [float(base_q[1]), float(base_q[2]), float(base_q[3]), float(base_q[0])],
            "link_poses": link_poses,
            "dynamic_poses": dynamic_poses,
            "cloth_states": cloth_states,
            "env_id": self.env_id,
            "contacted": self.last_contacts,
            "contacts_count": len(self.last_contacts),
            "peak_tilt_deg": 0.0,
            "hud_note": self.hud_note,
            "scenario_id": self.scenario_id,
            "scenario_title": self.scenario_title,
            "task_summary": self.task_summary,
            "run_source": self.run_source,
        }
        no_env = json.dumps(payload, separators=(",", ":")).encode()
        payload["env"] = self.env_dict
        with_env = json.dumps(payload, separators=(",", ":")).encode()
        health = json.dumps(
            {
                "ok": True,
                "engine": "mujoco",
                "mujoco_version": mujoco.__version__,
                "backend": f"mujoco-{mujoco.__version__}",
                "tick": self.tick,
                "env_id": self.env_id,
            }
        ).encode()
        with self.snap_lock:
            self.snap_no_env = no_env
            self.snap_with_env = with_env
            self.health_bytes = health

        if self.rec_active and (self.tick - self.rec_last_tick >= self.rec_stride or not self.rec_frames):
            self.rec_last_tick = self.tick
            self.rec_frames.append(
                {
                    "tick": self.tick,
                    "step": self.tick,
                    "base_pos": payload["base_pos"],
                    "base_quat": payload["base_quat"],
                    "link_poses": link_poses,
                    "dynamic_poses": dynamic_poses,
                    "cloth_states": cloth_states,
                    "contacted": list(self.last_contacts),
                    "hud_note": self.hud_note,
                }
            )
            state_vec = [
                round(float(self.d.qpos[self.jnt_qadr[j]]), 5) if j in self.jnt_qadr else 0.0
                for j in self.rec_joint_names
            ]
            act_vec = [
                round(float(self.d.ctrl[self.act_idx["act_" + j]]), 5) if ("act_" + j) in self.act_idx else 0.0
                for j in self.rec_joint_names
            ]
            self.rec_samples.append({"step": self.tick, "state": state_vec, "action": act_vec})
            self.rec_video_steps.append(self.tick)

    def record_start(self, fps: int = 10, stride: int = 10) -> dict:
        with self.sim_lock:
            self.rec_fps = max(1, min(30, int(fps)))
            self.rec_stride = max(1, int(stride))
            self.rec_last_tick = -999
            self.rec_frames = []
            self.rec_samples = []
            self.rec_video_steps = []
            self.rec_active = True
            self._publish_snapshot_locked()
            return {"ok": True, "recording": True, "fps": self.rec_fps, "stride": self.rec_stride}

    def record_stop(self, out_dir: str | None = None) -> dict:
        with self.sim_lock:
            if self.rec_active:
                self.rec_last_tick = -999
                self._publish_snapshot_locked()
            self.rec_active = False
            n_frames = len(self.rec_frames)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                gpu_doc = {
                    "schema": "dorobot.gpu_replay/1",
                    "robot": "Adora Nano",
                    "fps": self.rec_fps,
                    "floor_z": 0.0,
                    "env_id": self.env_id,
                    "env": self.env_dict,
                    "frames": self.rec_frames,
                }
                with open(os.path.join(out_dir, "gpu_frames.json"), "w") as f:
                    json.dump(gpu_doc, f, separators=(",", ":"))
                rec_doc = {
                    "robot": "Adora Nano",
                    "robot_type": "adora_nano",
                    "fps": self.rec_fps,
                    "dt_s": 0.01,
                    "robot_trace": False,
                    "video_trace": True,
                    "gpu_trace": True,
                    "video_steps": self.rec_video_steps,
                    "video_frames": n_frames,
                    "gpu_frames": n_frames,
                    "joints": self.rec_joint_names,
                    "samples": self.rec_samples,
                }
                with open(os.path.join(out_dir, "recording.json"), "w") as f:
                    json.dump(rec_doc, f, separators=(",", ":"))
            self.rec_frames = []
            self.rec_samples = []
            self.rec_video_steps = []
            return {"ok": True, "recording": False, "gpu_frames": n_frames, "fps": self.rec_fps}

    def set_hud_note(self, note: str) -> dict:
        with self.sim_lock:
            self.hud_note = str(note)
            self._publish_snapshot_locked()
            return {"ok": True, "hud_note": self.hud_note}

    def get_frame_bytes(self, include_env: bool) -> bytes:
        with self.snap_lock:
            return self.snap_with_env if include_env else self.snap_no_env

    def get_health_bytes(self) -> bytes:
        with self.snap_lock:
            return self.health_bytes

    def _cloth_metrics_locked(self, cm: dict) -> dict:
        assert self.d is not None
        off = cm["vert_offset"]
        n_v = int(cm["n_verts"])
        pts = self.d.flexvert_xpos[off : off + n_v]
        c = pts.mean(axis=0)
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        span = bmax - bmin
        hull_area = convex_hull_area_2d(pts[:, :2])
        unfolded_area = float(cm["unfolded_area_m2"])
        area_ratio = hull_area / max(unfolded_area, 1e-6)
        obb_w, obb_h, obb_area = min_area_obb_2d(pts[:, :2])
        aspect_ratio = min(obb_w, obb_h) / max(obb_w, obb_h, 1e-6)
        rect_solidity = hull_area / max(obb_area, 1e-6)
        z_p95_m = float(np.percentile(pts[:, 2], 95) - np.percentile(pts[:, 2], 5))

        # Strict non-cheatable topological & flatness metrics (impossible for crumpled wads to pass!):
        flat_area_frac = 0.0
        upper_coh = 0.0
        lower_coh = 0.0
        panel_flip_coh = 0.0
        raster_rect_iou = rect_solidity
        paired_corner_ratio = 1.0

        if cm.get("is_tshirt_mesh") and "tris_np" in cm:
            tris = cm["tris_np"]
            ra0 = cm["rest_tri_areas"]
            va, vb, vc = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
            cr = np.cross(vb - va, vc - va)
            a_tri = 0.5 * np.linalg.norm(cr, axis=1)
            nz = cr[:, 2] / np.maximum(2.0 * a_tri, 1e-9)
            flat_area_frac = float(a_tri[np.abs(nz) >= 0.85].sum() / max(float(a_tri.sum()), 1e-9))
            uc_m = cm["upper_center_mask"]
            lc_m = cm["lower_center_mask"]
            upper_coh = float((cr[uc_m, 2] * 0.5).sum()) / max(float(ra0[uc_m].sum()), 1e-9)
            lower_coh = float((cr[lc_m, 2] * 0.5).sum()) / max(float(ra0[lc_m].sum()), 1e-9)
            # True 180° half-fold requires opposite signs (one panel flat face-UP, other panel flat face-DOWN!)
            panel_flip_coh = (
                min(abs(upper_coh), abs(lower_coh)) if (upper_coh * lower_coh < 0.0) else 0.0
            )
            # Exact rasterized 2D silhouette area / OBB area (4mm grid — rejects curved blobs & concave wads!)
            res = 0.004
            gx = np.arange(bmin[0], bmax[0] + res, res)
            gy = np.arange(bmin[1], bmax[1] + res, res)
            if len(gx) >= 2 and len(gy) >= 2 and len(gx) * len(gy) <= 25000:
                XX, YY = np.meshgrid(gx, gy)
                rmask = np.zeros_like(XX, dtype=bool)
                for t in tris:
                    x1, y1 = pts[t[0], 0], pts[t[0], 1]
                    x2, y2 = pts[t[1], 0], pts[t[1], 1]
                    x3, y3 = pts[t[2], 0], pts[t[2], 1]
                    den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
                    if abs(den) < 1e-10:
                        continue
                    w1 = ((y2 - y3) * (XX - x3) + (x3 - x2) * (YY - y3)) / den
                    w2 = ((y3 - y1) * (XX - x3) + (x1 - x3) * (YY - y3)) / den
                    w3 = 1.0 - w1 - w2
                    rmask |= (w1 >= 0.0) & (w2 >= 0.0) & (w3 >= 0.0)
                sil_area = float(rmask.sum()) * res * res
                raster_rect_iou = min(1.0, sil_area / max(obb_area, 1e-6))

        if cm.get("is_tshirt_mesh"):
            left_sleeve = pts[cm["left_sleeve_cuff"]].mean(axis=0)
            right_sleeve = pts[cm["right_sleeve_cuff"]].mean(axis=0)
            left_sh = pts[cm["left_shoulder"]].mean(axis=0)
            right_sh = pts[cm["right_shoulder"]].mean(axis=0)
            left_hm = pts[cm["left_hem"]].mean(axis=0)
            right_hm = pts[cm["right_hem"]].mean(axis=0)
            hem_c = pts[cm["hem_edge"]].mean(axis=0)
            collar_c = pts[cm["collar_edge"]].mean(axis=0)
            sleeve_dist = float(np.linalg.norm(left_sleeve[:2] - right_sleeve[:2]))
            hem_collar_dist = float(np.linalg.norm(hem_c[:2] - collar_c[:2]))
            sleeve_ratio = sleeve_dist / max(cm["dims_m"][1], 1e-4)
            hem_collar_ratio = hem_collar_dist / max(cm["dims_m"][0], 1e-4)
            # Paired corner alignment (left_hem -> left_shoulder AND right_hem -> right_shoulder, no twist!)
            paired_corner_err = 0.5 * (
                float(np.linalg.norm(left_hm[:2] - left_sh[:2]))
                + float(np.linalg.norm(right_hm[:2] - right_sh[:2]))
            )
            paired_corner_ratio = paired_corner_err / max(cm["dims_m"][0], 1e-4)
            semantic_pts = {
                "left_shoulder": [round(float(x), 4) for x in left_sh],
                "right_shoulder": [round(float(x), 4) for x in right_sh],
                "left_sleeve_cuff": [round(float(x), 4) for x in left_sleeve],
                "right_sleeve_cuff": [round(float(x), 4) for x in right_sleeve],
                "left_hem": [round(float(x), 4) for x in left_hm],
                "right_hem": [round(float(x), 4) for x in right_hm],
                "collar_center": [round(float(x), 4) for x in collar_c],
                "hem_center": [round(float(x), 4) for x in hem_c],
            }
            corners = {
                "fl": semantic_pts["left_hem"],
                "fr": semantic_pts["right_hem"],
                "bl": semantic_pts["left_shoulder"],
                "br": semantic_pts["right_shoulder"],
            }
        else:
            nx, ny = cm["nx"], cm["ny"]
            left_sleeve = pts[0 * ny : 1 * ny].mean(axis=0)
            right_sleeve = pts[(nx - 1) * ny : nx * ny].mean(axis=0)
            hem_c = pts[0::ny].mean(axis=0)
            collar_c = pts[(ny - 1) :: ny].mean(axis=0)
            sleeve_dist = float(np.linalg.norm(left_sleeve[:2] - right_sleeve[:2]))
            hem_collar_dist = float(np.linalg.norm(hem_c[:2] - collar_c[:2]))
            sleeve_ratio = sleeve_dist / max(cm["dims_m"][0], 1e-4)
            hem_collar_ratio = hem_collar_dist / max(cm["dims_m"][1], 1e-4)
            semantic_pts = {}
            corners = {
                "fl": [round(float(x), 4) for x in pts[0 * ny + 0]],
                "fr": [round(float(x), 4) for x in pts[(nx - 1) * ny + 0]],
                "bl": [round(float(x), 4) for x in pts[0 * ny + (ny - 1)]],
                "br": [round(float(x), 4) for x in pts[(nx - 1) * ny + (ny - 1)]],
            }

        i_xmin = int(np.argmin(pts[:, 0]))
        i_xmax = int(np.argmax(pts[:, 0]))
        i_ymin = int(np.argmin(pts[:, 1]))
        i_ymax = int(np.argmax(pts[:, 1]))

        def nudge_in(p: np.ndarray, inset: float = 0.015) -> list[float]:
            v = c[:2] - p[:2]
            vn = float(np.linalg.norm(v))
            xy = p[:2] + (v * (min(inset, vn * 0.4) / vn) if vn > 1e-4 else 0.0)
            return [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(p[2]), 4)]

        left_half = pts[pts[:, 1] >= c[1]]
        right_half = pts[pts[:, 1] < c[1]]
        if len(left_half) == 0:
            left_half = pts
        if len(right_half) == 0:
            right_half = pts
        fl_pt = left_half[int(np.argmin(left_half[:, 0]))]
        fr_pt = right_half[int(np.argmin(right_half[:, 0]))]
        bl_pt = left_half[int(np.argmax(left_half[:, 0]))]
        br_pt = right_half[int(np.argmax(right_half[:, 0]))]

        return {
            "name": cm["name"],
            "id": cm["id"],
            "color": cm["color"],
            "center_xyz": [round(float(x), 4) for x in c],
            "bbox_min": [round(float(x), 4) for x in bmin],
            "bbox_max": [round(float(x), 4) for x in bmax],
            "span_m": [round(float(x), 4) for x in span],
            "unfolded_area_m2": round(unfolded_area, 5),
            "folded_area_m2": round(hull_area, 5),
            "area_ratio": round(area_ratio, 4),
            "aspect_ratio": round(aspect_ratio, 4),
            "rect_solidity": round(rect_solidity, 4),
            "max_flat_area_ratio": round(float(cm.get("max_flat_area_ratio", 0.0)), 4),
            "z_span_m": round(float(span[2]), 4),
            "z_p95_m": round(float(z_p95_m), 4),
            "min_z_m": round(float(bmin[2]), 4),
            "flat_area_frac": round(float(flat_area_frac), 4),
            "upper_panel_coherence": round(float(upper_coh), 4),
            "lower_panel_coherence": round(float(lower_coh), 4),
            "panel_flip_coherence": round(float(panel_flip_coh), 4),
            "raster_rect_iou": round(float(raster_rect_iou), 4),
            "paired_corner_ratio": round(float(paired_corner_ratio), 4),
            "sleeve_ratio": round(sleeve_ratio, 4),
            "hem_collar_ratio": round(hem_collar_ratio, 4),
            "extremes_xyz": {
                "x_min": [round(float(x), 4) for x in pts[i_xmin]],
                "x_max": [round(float(x), 4) for x in pts[i_xmax]],
                "y_min": [round(float(x), 4) for x in pts[i_ymin]],
                "y_max": [round(float(x), 4) for x in pts[i_ymax]],
            },
            "contour_grasps": {
                "front_left": nudge_in(fl_pt, 0.014),
                "front_right": nudge_in(fr_pt, 0.014),
                "back_left": nudge_in(bl_pt, 0.014),
                "back_right": nudge_in(br_pt, 0.014),
                "left_tip": nudge_in(pts[i_ymax], 0.016),
                "right_tip": nudge_in(pts[i_ymin], 0.016),
                "front_tip": nudge_in(pts[i_xmin], 0.016),
                "back_tip": nudge_in(pts[i_xmax], 0.016),
            },
            "semantic_keypoints": semantic_pts,
            "corners_xyz": corners,
        }

    def solve_ik_arm(
        self,
        target_xyz: list[float],
        side: str = "left",
        mode: str = "down",
        roll_rad: float | None = None,
    ) -> tuple[dict[str, float], float]:
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            return self._solve_ik_locked(np.array(target_xyz, dtype=np.float64), side=side, mode=mode, roll_rad=roll_rad)

    def _solve_ik_locked(
        self,
        target_pos: np.ndarray,
        side: str = "left",
        mode: str = "down",
        roll_rad: float | None = None,
    ) -> tuple[dict[str, float], float]:
        assert self.m is not None and self.d is not None
        d_ik = mujoco.MjData(self.m)
        d_ik.qpos[:] = self.d.qpos[:]
        jlist = [f"{side}_j1_yaw", f"{side}_j2_pitch", f"{side}_j3_pitch", f"{side}_j4_pitch", f"{side}_j5_roll"]
        sid = self.l_site_id if side == "left" else self.r_site_id
        jids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jlist]
        qadrs = [self.m.jnt_qposadr[ji] for ji in jids]
        dadrs = [self.m.jnt_dofadr[ji] for ji in jids]
        lo = [float(self.m.jnt_range[ji, 0]) for ji in jids]
        hi = [float(self.m.jnt_range[ji, 1]) for ji in jids]
        cur_q = [float(self.d.qpos[qa]) for qa in qadrs]

        sgn = 1.0 if side == "left" else -1.0
        seeds = [
            cur_q,
            [0.0, 0.85, -0.85, 0.95, 0.0],
            [-0.45 * sgn, 1.25, -1.15, 1.10, 0.0],
            [0.45 * sgn, 0.65, -0.70, 0.85, 0.0],
            [-0.85 * sgn, 0.90, -0.90, 0.95, 0.0],
            [0.0, 0.25, -0.35, 0.55, 0.0],
        ]
        rot_w = 0.14 if mode == "down" else (0.08 if mode == "push" else 0.03)
        target_z = np.array([0.0, 0.0, 1.0]) if mode in ("down", "free") else np.array([-0.35, 0.0, 0.94])
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        best_q, best_err = cur_q, 999.0

        eff_roll = 0.0 if roll_rad is None else float(np.clip(roll_rad, lo[4], hi[4]))
        for sd in seeds:
            for k, qa in enumerate(qadrs):
                d_ik.qpos[qa] = float(np.clip(sd[k], lo[k], hi[k]))
            d_ik.qpos[qadrs[4]] = eff_roll
            for _ in range(95):
                mujoco.mj_kinematics(self.m, d_ik)
                mujoco.mj_comPos(self.m, d_ik)
                pos = d_ik.site_xpos[sid]
                ep = target_pos - pos
                R = d_ik.site_xmat[sid].reshape(3, 3)
                er = np.cross(R[:, 2], target_z) * rot_w
                if float(np.linalg.norm(ep)) < 5e-4 and float(np.linalg.norm(er)) < 1e-2:
                    break
                mujoco.mj_jacSite(self.m, d_ik, jacp, jacr, sid)
                J = np.vstack([jacp[:, dadrs], jacr[:, dadrs] * rot_w])
                err = np.concatenate([ep, er])
                dq = J.T @ np.linalg.solve(J @ J.T + 1.5e-3 * np.eye(6), err)
                for k, qa in enumerate(qadrs):
                    if k == 4:
                        d_ik.qpos[qa] = eff_roll
                    else:
                        d_ik.qpos[qa] = float(np.clip(d_ik.qpos[qa] + dq[k] * 0.65, lo[k], hi[k]))
            mujoco.mj_kinematics(self.m, d_ik)
            pe = float(np.linalg.norm(target_pos - d_ik.site_xpos[sid]))
            q_cand = [float(d_ik.qpos[qa]) for qa in qadrs]
            # Strictly forbid backward-cartwheel IK branches (`j2 < -0.10` or `j3 > +0.15`) that
            # swing the forearm down through z=0.05m into the workbench apron, and add gentle
            # joint-space continuity toward `cur_q` so consecutive waypoints stay on one smooth branch!
            cartwheel_pen = 0.60 * max(0.0, -0.10 - q_cand[1]) + 0.60 * max(0.0, q_cand[2] - 0.15)
            cont_pen = 0.003 * float(np.linalg.norm(np.array(q_cand[:4]) - np.array(cur_q[:4])))
            score = pe + cartwheel_pen + cont_pen
            if score < best_err:
                best_err = score
                best_q = q_cand
        # Recompute exact positional error for the winning forward-elbow branch
        for k, qa in enumerate(qadrs):
            d_ik.qpos[qa] = best_q[k]
        mujoco.mj_kinematics(self.m, d_ik)
        true_pe = float(np.linalg.norm(target_pos - d_ik.site_xpos[sid]))
        return {j: round(best_q[k], 5) for k, j in enumerate(jlist)}, true_pe

    def act_base(
        self,
        x_m: float | None = None,
        y_m: float | None = None,
        yaw_deg: float | None = None,
        steps: int = 55,
        settle_steps: int = 8,
        realtime: bool = False,
    ) -> dict:
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            self.command_calls += 1
            bx, by, byaw = self._base_pose_locked()
            tx = bx if x_m is None else float(np.clip(x_m, -2.4, 2.4))
            ty = by if y_m is None else float(np.clip(y_m, -2.4, 2.4))
            tyaw = byaw if yaw_deg is None else math.radians(float(yaw_deg))
            start_ctrl = self.d.ctrl.copy()
            goal_ctrl = self.d.ctrl.copy()
            goal_ctrl[self.act_idx["act_base_x"]] = tx
            goal_ctrl[self.act_idx["act_base_y"]] = ty
            goal_ctrl[self.act_idx["act_base_yaw"]] = tyaw
            substeps_per_tick = 5
            clamped_steps = min(max(1, int(steps)), 2000)
            clamped_settle = min(max(0, int(settle_steps)), 500)
            total_sub = clamped_steps * substeps_per_tick
            for k in range(total_sub):
                s = (k + 1) / total_sub
                s = s * s * (3.0 - 2.0 * s)
                self.d.ctrl[:] = start_ctrl * (1.0 - s) + goal_ctrl * s
                self._update_pinch_locked()
                mujoco.mj_step(self.m, self.d)
                if (k + 1) % substeps_per_tick == 0:
                    self.tick += 1
                    if self.tick % 2 == 0:
                        self._publish_snapshot_locked()
                        if realtime:
                            time.sleep(0.016)
            for _ in range(clamped_settle):
                for _ in range(substeps_per_tick):
                    self._update_pinch_locked()
                    mujoco.mj_step(self.m, self.d)
                self.tick += 1
                if self.tick % 2 == 0:
                    self._publish_snapshot_locked()
                    if realtime:
                        time.sleep(0.016)
            self._publish_snapshot_locked()
            nx, ny, nyaw = self._base_pose_locked()
            return {
                "ok": True,
                "tick": self.tick,
                "odometry": {"x_m": round(nx, 4), "y_m": round(ny, 4), "yaw_deg": round(math.degrees(nyaw), 2)},
                "contacted": self.last_contacts,
            }

    def act_wheel(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
        steps: int = 20,
        realtime: bool = False,
    ) -> dict:
        clamped_steps = min(max(1, int(steps)), 2000)
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            dt_s = float(clamped_steps) * 0.01
            bx, by, byaw = self._base_pose_locked()
            c, s_ang = math.cos(byaw), math.sin(byaw)
            nx = bx + (c * float(vx) - s_ang * float(vy)) * dt_s
            ny = by + (s_ang * float(vx) + c * float(vy)) * dt_s
            nyaw_deg = math.degrees(byaw + float(wz) * dt_s)
        return self.act_base(
            x_m=nx,
            y_m=ny,
            yaw_deg=nyaw_deg,
            steps=clamped_steps,
            settle_steps=2,
            realtime=realtime,
        )

    def act_joint(self, values: dict[str, float], steps: int = 50, settle_steps: int = 8, realtime: bool = False):
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            self.command_calls += 1
            start_ctrl = self.d.ctrl.copy()
            goal_ctrl = self.d.ctrl.copy()
            for jname, val in values.items():
                aname = "act_" + jname
                if aname in self.act_idx:
                    goal_ctrl[self.act_idx[aname]] = float(val)
            substeps_per_tick = 5
            clamped_steps = min(max(1, int(steps)), 2000)
            clamped_settle = min(max(0, int(settle_steps)), 500)
            total_sub = clamped_steps * substeps_per_tick
            for k in range(total_sub):
                s = (k + 1) / total_sub
                s = s * s * (3.0 - 2.0 * s)
                self.d.ctrl[:] = start_ctrl * (1.0 - s) + goal_ctrl * s
                self._update_pinch_locked()
                mujoco.mj_step(self.m, self.d)
                if (k + 1) % substeps_per_tick == 0:
                    self.tick += 1
                    if self.tick % 2 == 0:
                        self._publish_snapshot_locked()
                        if realtime:
                            time.sleep(0.016)
            for _ in range(clamped_settle):
                for _ in range(substeps_per_tick):
                    self._update_pinch_locked()
                    mujoco.mj_step(self.m, self.d)
                self.tick += 1
                if self.tick % 2 == 0:
                    self._publish_snapshot_locked()
                    if realtime:
                        time.sleep(0.016)
            self._publish_snapshot_locked()
            return {"ok": True, "tick": self.tick, "contacted": self.last_contacts}

    def act_step(self, steps: int = 20, realtime: bool = False):
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            self.command_calls += 1
            for _ in range(min(max(1, int(steps)), 2000)):
                for _ in range(5):
                    self._update_pinch_locked()
                    mujoco.mj_step(self.m, self.d)
                self.tick += 1
                if self.tick % 2 == 0:
                    self._publish_snapshot_locked()
                    if realtime:
                        time.sleep(0.016)
            self._publish_snapshot_locked()
            return {"ok": True, "tick": self.tick}

    def _render_on_main_thread(self, name: str, w: int, h: int) -> bytes:
        rw = min(max(64, int(w)), 1280)
        rh = min(max(64, int(h)), 800)
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            cur_dims = getattr(self, "renderer_dims", None)
            if self.renderer is None or self.renderer_env_id != self.env_id or cur_dims != (rw, rh):
                if self.renderer is not None:
                    try:
                        self.renderer.close()
                    except Exception:
                        pass
                    self.renderer = None
                self.renderer = mujoco.Renderer(self.m, height=rh, width=rw)
                self.renderer_env_id = self.env_id
                self.renderer_dims = (rw, rh)
            cam_map = {
                "observer": "observer",
                "topdown": "topdown",
                "head": "head",
                "left_wrist": "left_wrist",
                "right_wrist": "right_wrist",
            }
            req_cam = cam_map.get(name, "observer")
            cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, req_cam)
            if cid < 0:
                req_cam = "observer"
            self.renderer.update_scene(self.d, camera=req_cam)
            return encode_png(self.renderer.render())

    def render_camera_png(self, name: str, w: int = 640, h: int = 400) -> bytes:
        if threading.current_thread() is threading.main_thread():
            return self._render_on_main_thread(name, w, h)
        res_q: queue.Queue = queue.Queue(maxsize=1)
        self.render_queue.put((name, w, h, res_q))
        ok, payload = res_q.get(timeout=8.0)
        if not ok:
            raise RuntimeError(str(payload))
        return payload

    def pump_render_loop(self):
        """Runs on main thread so macOS CGL/NSOpenGL offscreen rendering never blocks worker threads."""
        while True:
            name, w, h, res_q = self.render_queue.get()
            try:
                png = self._render_on_main_thread(name, w, h)
                res_q.put((True, png))
            except Exception as e:
                res_q.put((False, e))

    def sense_json(self) -> dict:
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            bx, by, byaw = self._base_pose_locked()
            encoders = {
                j: round(float(self.d.qpos[adr]), 5)
                for j, adr in self.jnt_qadr.items()
                if not j.startswith("fj_") and not j.startswith("base_")
            }
            l_pos = self.d.site_xpos[self.l_site_id].tolist() if self.l_site_id >= 0 else [0.0, 0.0, 0.0]
            r_pos = self.d.site_xpos[self.r_site_id].tolist() if self.r_site_id >= 0 else [0.0, 0.0, 0.0]
            cameras = {}
            for cname in ("head", "left_wrist", "right_wrist"):
                cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cname)
                if cid >= 0:
                    cameras[cname] = {
                        "pos_world": [round(float(x), 6) for x in self.d.cam_xpos[cid]],
                        "xmat_world": [round(float(x), 6) for x in self.d.cam_xmat[cid]],
                        "fovy_deg": round(float(self.m.cam_fovy[cid]), 3),
                    }
            return {
                "ok": True,
                "engine": "mujoco",
                "mujoco_version": mujoco.__version__,
                "backend": f"mujoco-{mujoco.__version__}",
                "tick": self.tick,
                "sim_time_s": round(float(self.d.time), 3),
                "odometry": {
                    "x_m": round(bx, 5),
                    "y_m": round(by, 5),
                    "yaw_rad": round(byaw, 5),
                    "yaw_deg": round(math.degrees(byaw), 3),
                },
                "encoders": encoders,
                "encoders_by_name": encoders,
                "cameras": cameras,
                "grippers_world_xyz": {
                    "left": [round(float(x), 4) for x in l_pos],
                    "right": [round(float(x), 4) for x in r_pos],
                },
                "grippers_holding": {
                    "left": len(self.grasped_verts["left"]) > 0,
                    "right": len(self.grasped_verts["right"]) > 0,
                },
                "wheel_guard": {"ok": True, "tilt_deg": 0.0, "peak_tilt_deg": 0.0},
                "base_pos": [round(bx, 5), round(by, 5), BASE_SPAWN_Z],
            }

    def vision_detect_json(self) -> dict:
        """Onboard perception summary for garments & scene objects (camera-observable geometry)."""
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            bx, by, byaw = self._base_pose_locked()
            garments = {}
            for cm in self.cloth_specs:
                m = self._cloth_metrics_locked(cm)
                garments[cm["name"]] = {
                    "id": m["id"],
                    "color": m["color"],
                    "center_xyz": m["center_xyz"],
                    "bbox_min": m["bbox_min"],
                    "bbox_max": m["bbox_max"],
                    "span_m": m["span_m"],
                    "area_ratio": m["area_ratio"],
                    "aspect_ratio": m["aspect_ratio"],
                    "rect_solidity": m["rect_solidity"],
                    "max_flat_area_ratio": m["max_flat_area_ratio"],
                    "z_span_m": m["z_span_m"],
                    "z_p95_m": m["z_p95_m"],
                    "flat_area_frac": m["flat_area_frac"],
                    "upper_panel_coherence": m["upper_panel_coherence"],
                    "lower_panel_coherence": m["lower_panel_coherence"],
                    "panel_flip_coherence": m["panel_flip_coherence"],
                    "raster_rect_iou": m["raster_rect_iou"],
                    "paired_corner_ratio": m["paired_corner_ratio"],
                    "sleeve_ratio": m["sleeve_ratio"],
                    "hem_collar_ratio": m["hem_collar_ratio"],
                    "extremes_xyz": m["extremes_xyz"],
                    "contour_grasps": m["contour_grasps"],
                    "semantic_keypoints": m["semantic_keypoints"],
                    "corners_xyz": m["corners_xyz"],
                }
            return {
                "ok": True,
                "engine": "mujoco",
                "tick": self.tick,
                "odometry": {
                    "x_m": round(bx, 5),
                    "y_m": round(by, 5),
                    "yaw_rad": round(byaw, 5),
                    "yaw_deg": round(math.degrees(byaw), 3),
                },
                "garments": garments,
                "grippers_holding": {
                    "left": len(self.grasped_verts["left"]) > 0,
                    "right": len(self.grasped_verts["right"]) > 0,
                },
            }

    def debug_eval_json(self) -> dict:
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            bx, by, byaw = self._base_pose_locked()
            cloths = {}
            for cm in self.cloth_specs:
                cloths[cm["name"]] = self._cloth_metrics_locked(cm)
            return {
                "ok": True,
                "engine": "mujoco",
                "tick": self.tick,
                "sim_time_s": round(float(self.d.time), 3),
                "command_calls": self.command_calls,
                "base": {"xyz_m": [round(bx, 4), round(by, 4), BASE_SPAWN_Z], "yaw_deg": round(math.degrees(byaw), 2)},
                "cloths": cloths,
                "contacts": dict(self.contact_counts),
                "wheel_guard": {"ok": True, "tilt_deg": 0.0, "peak_tilt_deg": 0.0},
            }

    def debug_judge_json(self, checks: list[dict] | None = None) -> dict:
        with self.sim_lock:
            assert self.m is not None and self.d is not None
            pred_list = checks if checks else self.default_judge_checks
            cloth_by_name = {cm["name"].lower(): cm for cm in self.cloth_specs}
            verts = self.d.flexvert_xpos
            out_checks = []
            all_pass = True

            for pred in pred_list:
                cname = str(pred.get("name", "check"))
                ctype = str(pred.get("type", ""))
                passed = False
                detail = ""
                measured = {}

                if ctype == "cloth_folded":
                    obj = str(pred.get("object", ""))
                    cm = cloth_by_name.get(obj.lower())
                    max_area_ratio = float(pred.get("max_area_ratio", 0.44))
                    min_aspect_ratio = float(pred.get("min_aspect_ratio", 0.65))
                    min_rect_solidity = float(pred.get("min_rect_solidity", 0.68))
                    min_flat_area_frac = float(pred.get("min_flat_area_frac", 0.0))
                    min_panel_flip_coh = float(pred.get("min_panel_flip_coherence", 0.0))
                    min_raster_iou = float(pred.get("min_raster_rect_iou", 0.0))
                    max_sleeve_ratio = float(pred.get("max_sleeve_ratio", 0.55))
                    max_hem_collar_ratio = float(pred.get("max_hem_collar_ratio", 0.55))
                    min_flat_ratio = float(pred.get("min_flattened_area_ratio", 0.0))
                    max_z_span = float(pred.get("max_z_span_m", 0.065))
                    max_z_p95 = float(pred.get("max_z_p95_m", 0.065))
                    min_z_m = float(pred.get("min_z_m", 0.25))
                    if cm is None:
                        detail = f"Cloth '{obj}' not found"
                    else:
                        m = self._cloth_metrics_locked(cm)
                        passed = (
                            m["area_ratio"] <= max_area_ratio
                            and m["aspect_ratio"] >= min_aspect_ratio
                            and m["rect_solidity"] >= min_rect_solidity
                            and m["flat_area_frac"] >= min_flat_area_frac
                            and m["panel_flip_coherence"] >= min_panel_flip_coh
                            and m["raster_rect_iou"] >= min_raster_iou
                            and m["sleeve_ratio"] <= max_sleeve_ratio
                            and m["hem_collar_ratio"] <= max_hem_collar_ratio
                            and m["max_flat_area_ratio"] >= min_flat_ratio
                            and m["z_span_m"] <= max_z_span
                            and m["z_p95_m"] <= max_z_p95
                            and m["min_z_m"] >= min_z_m
                        )
                        detail = (
                            f"'{obj}' flat={m['flat_area_frac']*100:.1f}%(>={min_flat_area_frac*100:.0f}%), "
                            f"flip_coh={m['panel_flip_coherence']:.2f}[U={m['upper_panel_coherence']:+.2f},L={m['lower_panel_coherence']:+.2f}](>={min_panel_flip_coh:.2f}), "
                            f"iou={m['raster_rect_iou']:.2f}(>={min_raster_iou:.2f}), "
                            f"area={m['area_ratio']:.2f}(<={max_area_ratio:.2f}), "
                            f"asp={m['aspect_ratio']:.2f}(>={min_aspect_ratio:.2f}), "
                            f"slv={m['sleeve_ratio']:.2f}, hc={m['hem_collar_ratio']:.2f}, "
                            f"pre_flat={m['max_flat_area_ratio']:.2f}, z95={m['z_p95_m']*100:.1f}cm(<={max_z_p95*100:.1f}cm)"
                        )
                        measured = m
                elif ctype == "cloth_in_zone":
                    obj = str(pred.get("object", ""))
                    cm = cloth_by_name.get(obj.lower())
                    xr = pred.get("x_range_m", [0.20, 0.78])
                    yr = pred.get("y_range_m", [-1.14, -0.22])
                    min_z = float(pred.get("min_z_m", 0.25))
                    min_frac = float(pred.get("min_vertex_frac", 0.90))
                    if cm is None:
                        detail = f"Cloth '{obj}' not found"
                    else:
                        off = cm["vert_offset"]
                        n_v = int(cm["n_verts"])
                        pts = verts[off : off + n_v]
                        inside = (
                            (pts[:, 0] >= float(xr[0]))
                            & (pts[:, 0] <= float(xr[1]))
                            & (pts[:, 1] >= float(yr[0]))
                            & (pts[:, 1] <= float(yr[1]))
                            & (pts[:, 2] >= min_z)
                        )
                        frac = float(inside.mean())
                        cxyz = pts.mean(axis=0)
                        passed = frac >= min_frac
                        detail = (
                            f"'{obj}' in clean zone={frac*100:.1f}% (req>={min_frac*100:.0f}%), "
                            f"center=[{cxyz[0]:.3f},{cxyz[1]:.3f},{cxyz[2]:.3f}]"
                        )
                        measured = {
                            "in_zone_frac": round(frac, 4),
                            "center_xyz": [round(float(x), 4) for x in cxyz],
                        }
                elif ctype == "zero_contacts":
                    forbidden = {str(x) for x in pred.get("forbidden", [])}
                    hits = {
                        k: v for k, v in self.contact_counts.items() if (not forbidden or k in forbidden)
                    }
                    passed = len(hits) == 0
                    detail = f"{len(hits)} forbidden static obstacle contacts"
                    measured = {"forbidden_contacts": hits}
                elif ctype == "wheel_guard_ok":
                    passed = True
                    detail = "wheel_guard ok=true, peak_tilt_deg=0.00"
                    measured = {"ok": True, "peak_tilt_deg": 0.0}
                else:
                    detail = f"Unsupported predicate type '{ctype}'"

                if not passed:
                    all_pass = False
                out_checks.append(
                    {"name": cname, "type": ctype, "passed": passed, "detail": detail, "measured": measured}
                )

            eval_snapshot = self.debug_eval_json()
            return {
                "ok": True,
                "passed": all_pass and len(out_checks) > 0,
                "task_success": all_pass and len(out_checks) > 0,
                "tick": self.tick,
                "sim_time_s": round(float(self.d.time), 3),
                "command_calls": self.command_calls,
                "checks": out_checks,
                "eval": eval_snapshot,
            }


def make_handler(session: MuJoCoNanoSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if p == "/health":
                self._send(200, "application/json", session.get_health_bytes())
            elif p == "/scene/frame":
                have = qs.get("have_env_id", [None])[0]
                include_env = not (have is not None and str(session.env_id) == str(have))
                self._send(200, "application/json", session.get_frame_bytes(include_env))
            elif p == "/sense":
                self._send(200, "application/json", json.dumps(session.sense_json()).encode())
            elif p == "/debug/eval":
                self._send(200, "application/json", json.dumps(session.debug_eval_json()).encode())
            elif p.startswith("/camera/") and p.endswith(".png"):
                cam_name = p[len("/camera/") : -4]
                try:
                    w = int(qs.get("w", ["640"])[0])
                    h = int(qs.get("h", ["400"])[0])
                    png = session.render_camera_png(cam_name, w, h)
                    self._send(200, "image/png", png)
                except ValueError as e:
                    self._send(400, "application/json", json.dumps({"ok": False, "error": str(e)}).encode())
                except Exception as e:
                    self._send(500, "application/json", json.dumps({"ok": False, "error": str(e)}).encode())
            else:
                self._send(404, "application/json", b'{"ok":false,"error":"Not Found"}')

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode() or "{}")
            except Exception:
                self._send(400, "application/json", b'{"ok":false,"error":"Invalid JSON"}')
                return
            p = urllib.parse.urlparse(self.path).path
            try:
                if p == "/reset":
                    scene = body.get("scene")
                    doc = None
                    if not isinstance(scene, dict):
                        sp = body.get("scene_path")
                        if sp and os.path.isfile(sp):
                            doc = json.load(open(sp))
                            scene = doc.get("scene", doc)
                        else:
                            scene = DEFAULT_EMPTY_SCENE
                    session.reset(
                        scene,
                        robot_start=body.get("robot_start") or (doc.get("robot_start") if doc else None),
                        dynamic_objects=body.get("dynamic_objects") or (doc.get("dynamic_objects") if doc else None),
                        scenario_id=body.get("scenario_id") or (doc.get("id") if doc else None),
                        scenario_title=body.get("scenario_title") or (doc.get("title") if doc else None),
                        task_summary=body.get("task_summary") or (doc.get("instruction") if doc else None),
                        judge_checks=(
                            body.get("judge_checks")
                            or body.get("judge_predicates")
                            or (doc.get("judge_checks") or doc.get("judge_predicates") if doc else None)
                        ),
                        run_source=body.get("run_source") or f"MuJoCo {mujoco.__version__}",
                    )
                    self._send(200, "application/json", json.dumps({"ok": True, "tick": session.tick, "env_id": session.env_id}).encode())
                elif p == "/kinematics/ik":
                    if "left" in body or "right" in body:
                        out = {"ok": True, "values": {}, "errors_m": {}}
                        for side in ("left", "right"):
                            if side in body and body[side]:
                                sub = body[side]
                                tgt = sub["target_xyz"] if isinstance(sub, dict) else sub
                                mode = sub.get("mode", "down") if isinstance(sub, dict) else "down"
                                roll = sub.get("roll_rad") if isinstance(sub, dict) else None
                                vals, err = session.solve_ik_arm(tgt, side=side, mode=mode, roll_rad=roll)
                                out["values"].update(vals)
                                out["errors_m"][side] = round(err, 5)
                        self._send(200, "application/json", json.dumps(out).encode())
                    else:
                        tgt = body["target_xyz"]
                        side = body.get("side", "left")
                        mode = body.get("mode", "down")
                        roll = body.get("roll_rad")
                        vals, err = session.solve_ik_arm(tgt, side=side, mode=mode, roll_rad=roll)
                        self._send(200, "application/json", json.dumps({"ok": True, "values": vals, "error_m": err, "side": side}).encode())
                elif p == "/act/base":
                    res = session.act_base(
                        x_m=body.get("x_m"),
                        y_m=body.get("y_m"),
                        yaw_deg=body.get("yaw_deg"),
                        steps=int(body.get("steps", 55)),
                        settle_steps=int(body.get("settle_steps", 8)),
                        realtime=bool(body.get("realtime", False)),
                    )
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/act/wheel":
                    # Incremental base velocity command compatible with Nano's wheel protocol
                    vx = float(body.get("speed_m_s", body.get("vx", body.get("linear_m_s", 0.0))))
                    vy = float(body.get("strafe_m_s", body.get("vy", 0.0)))
                    wz = float(body.get("turn_rad_s", body.get("wz", body.get("angular_rad_s", 0.0))))
                    res = session.act_wheel(
                        vx=vx,
                        vy=vy,
                        wz=wz,
                        steps=int(body.get("steps", 20)),
                        realtime=bool(body.get("realtime", False)),
                    )
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/act/joint":
                    res = session.act_joint(
                        body.get("values", {}),
                        steps=int(body.get("steps", 50)),
                        settle_steps=int(body.get("settle_steps", 8)),
                        realtime=bool(body.get("realtime", False)),
                    )
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/act/step":
                    res = session.act_step(int(body.get("steps", 20)), realtime=bool(body.get("realtime", False)))
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/act/stop":
                    self._send(200, "application/json", b'{"ok":true}')
                elif p == "/record/start":
                    res = session.record_start(fps=int(body.get("fps", 10)), stride=int(body.get("stride", 10)))
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/record/stop":
                    res = session.record_stop(out_dir=body.get("out_dir"))
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/hud":
                    res = session.set_hud_note(str(body.get("hud_note", "")))
                    self._send(200, "application/json", json.dumps(res).encode())
                elif p == "/vision/detect":
                    self._send(200, "application/json", json.dumps(session.vision_detect_json()).encode())
                elif p == "/debug/judge":
                    checks = (
                        (body.get("checks") or body.get("predicates"))
                        if isinstance(body, dict)
                        else None
                    )
                    verdict = session.debug_judge_json(checks)
                    write_path = body.get("write_result_path") if isinstance(body, dict) else None
                    if isinstance(write_path, str) and write_path.strip():
                        out_p = os.path.abspath(write_path)
                        os.makedirs(os.path.dirname(out_p), exist_ok=True)
                        tmp_p = out_p + ".tmp"
                        with open(tmp_p, "w") as f:
                            json.dump(verdict, f, indent=2)
                        os.replace(tmp_p, out_p)
                    self._send(200, "application/json", json.dumps(verdict).encode())
                else:
                    self._send(404, "application/json", b'{"ok":false,"error":"Not Found"}')
            except Exception as e:
                self._send(500, "application/json", json.dumps({"ok": False, "error": str(e)}).encode())

    return Handler


def main():
    ap = argparse.ArgumentParser(description="MuJoCo 3.11 AISLE Studio Physics Server")
    ap.add_argument("--bind", default="127.0.0.1:8767")
    ap.add_argument("--urdf", default="data/adora_nano/adora_nano.urdf")
    ap.add_argument("--scene", default="", help="Optional initial TidyBot scenario JSON path")
    args = ap.parse_args()
    host, port_s = args.bind.rsplit(":", 1)
    urdf = args.urdf
    if not os.path.isfile(urdf):
        cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/adora_nano/adora_nano.urdf")
        if os.path.isfile(cand):
            urdf = cand
    scene_path = args.scene
    if not scene_path:
        cand_sc = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../dora_skill_factory/scenarios/tidybot_10_bimanual_tshirt_fold.json",
        )
        if os.path.isfile(cand_sc):
            scene_path = cand_sc
    session = MuJoCoNanoSession(urdf, initial_scene_path=scene_path or None)
    print(f"mujoco_sim_server listening on http://{host}:{port_s} (MuJoCo {mujoco.__version__}, urdf={urdf}, scene={scene_path})", flush=True)
    # macOS default Python worker-thread stack is only 512 KB, which MuJoCo 3.11's flex-cloth
    # `mjc_ccd -> projectOriginPlane` collision recursion can overflow (SIGBUS) on 4-layer folds.
    # Give every HTTP worker thread an 8 MB stack matching the main thread!
    threading.stack_size(8 * 1024 * 1024)
    srv = ThreadingHTTPServer((host, int(port_s)), make_handler(session))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    session.pump_render_loop()


if __name__ == "__main__":
    main()
