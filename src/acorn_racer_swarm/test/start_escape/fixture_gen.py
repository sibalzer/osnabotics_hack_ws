#!/usr/bin/env python3
"""Deterministic GT/log-derived start-window fixtures for the start-escape
regression tests (see ``test/plans/start_escape_ground_gate.md``).

No raw lidar captures exist for the four historical start escapes, so each
manifest in ``test/start_escape/manifest_<case>.json`` describes a compact,
seeded point cloud that reproduces the logged start-frame signatures
(``k0`` escape arc, straight free length, L/R gantry distances, ``lgs``,
obstacle count).  This module is test-only: nothing here is imported by the
controller, and nothing reads ground truth at runtime (the manifest is the
GT record, the generated cloud is a local approximation of the start window).

Cloud layout (base frame, robot at the start line, heading +x):
  * terrain grid over x 0.6..12.5 m, |y| <= 5.0 m, ~0.12 m spacing:
      z = fine undulation + far rise (blocking band, x0..x0+w, with a
        lateral tilt so the two escape sides are not exactly symmetric)
        + local blocking mound (the phantom-wall source under the 9 m
        plane path)
  * maize rows: from ``row_start_m`` (border clear zone + margin) outward,
    one line of stems per side per row, at
    track_half + border_offset + i*border_row_spacing
  * gantry posts: two clusters at +-gantry distance, ~50 deg, z 0.35..1.5 m

Everything is seeded by the manifest so replays are bit-stable.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def extract_node_params(racer_py: Path):
    """Build ``core.ControllerParams`` from the declare_parameter defaults in
    ``scripts/racer.py`` (AST, like the characterization tools) so the tests
    use the node's real parameter values (steering_filter 0.55 etc.).
    """
    import core  # type: ignore  # noqa: F410  (scripts/ on sys.path)

    tree = ast.parse(racer_py.read_text())
    kwargs: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "ControllerParams"):
            continue
        for kw in node.keywords:
            if kw.arg is None or kw.value is None:
                continue
            call = kw.value
            if not (isinstance(call, ast.Call)
                    and call.func is not None
                    and (isinstance(call.func, ast.Name)
                         and call.func.id in ("float", "int", "bool")
                         or isinstance(call.func, ast.Attribute)
                         and call.func.attr in ("float", "int", "bool"))):
                raise ValueError("non declare_parameter default in ControllerParams")
            arg = call.args[0]
            if isinstance(arg, ast.Attribute):
                arg = arg.value  # unwrap the trailing ".value"
            inner = arg
            if not (isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "declare_parameter"
                    and len(inner.args) == 2
                    and isinstance(inner.args[0], ast.Constant)
                    and isinstance(inner.args[1], ast.Constant)):
                raise ValueError("unexpected declare_parameter form")
            kwargs[kw.arg] = type(inner.args[1].value)(inner.args[1].value)
        break
    return core.ControllerParams(**kwargs)


def _terrain_z(x, y, geo, rng_phase):
    a = geo["undulation_amplitude_m"]
    lam = geo["undulation_wavelength_m"]
    d = math.radians(geo["undulation_dir_deg"])
    und = a * np.sin(2.0 * math.pi * (x * math.cos(d) + y * math.sin(d)) / lam
                     + rng_phase)
    z = np.asarray(und, dtype=np.float64)
    r = geo["far_rise"]
    u = (x - r["x0_m"]) / r["width_m"]
    sstep = np.clip(u, 0.0, 1.0)
    sstep = sstep * sstep * (3.0 - 2.0 * sstep)
    eps = r["tilt_y"]
    gap_frac = r.get("gap_frac_m", 0.0)
    if gap_frac:
        gcy = r.get("gap_center_y_m", 0.0)
        gs = max(r.get("gap_sigma_m", 1.0), 1e-3)
        sstep *= 1.0 - gap_frac * np.exp(-((y - gcy) ** 2) / (2.0 * gs * gs))
    z += (r["amplitude_m"] * sstep * (1.0 + eps * y / 5.0))
    b = geo["bump"]
    z += (b["amplitude_m"]
          * np.exp(-((x - b["cx_m"]) ** 2) / (2.0 * b["sx_m"] ** 2)
                   - ((y - b["cy_m"]) ** 2) / (2.0 * b["sy_m"] ** 2)))
    blk = geo.get("side_blocker")
    if blk:
        z += (blk["amplitude_m"]
              * np.exp(-((x - blk["cx_m"]) ** 2) / (2.0 * blk["sx_m"] ** 2)
                       - ((y - blk["cy_m"]) ** 2) / (2.0 * blk["sy_m"] ** 2)))
    return z


def make_cloud(manifest: dict) -> np.ndarray:
    """Return the start-window cloud in the BASE frame, (N, 3) float64."""
    geo = manifest["geometry"]
    cloud = manifest["cloud"]
    label = manifest["label"]
    # The noise key is kept separate from the (neutral) case label so the
    # generated cloud stays bit-identical to the original fixture.
    rng_key = manifest.get("fixture_rng_label", label)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(rng_key.encode("utf-8")).digest()[:8],
                       "big"))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    xs = np.arange(cloud["x_lo_m"], cloud["x_hi_m"] + 1e-9, cloud["spacing_m"])
    ys = np.arange(-cloud["y_lim_m"], cloud["y_lim_m"] + 1e-9, cloud["spacing_m"])
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    z = _terrain_z(gx, gy, geo, phase)
    pts = np.column_stack((gx.ravel(), gy.ravel(), z.ravel()))
    pts += rng.normal(0.0, 0.004, size=pts.shape)

    # Maize rows: lines of stems from row_start_m outward.
    row_pts = []
    track = manifest["track"]
    half = 0.5 * track["width_m"]
    n_rows = int(track["border_rows_per_side"])
    offsets = (half + track["border_offset_m"]
               + np.arange(n_rows) * track["border_row_spacing_m"])
    for s in (+1.0, -1.0):
        for y_r in offsets:
            x0 = geo["row_start_m"]
            stems = np.arange(x0, cloud["x_hi_m"] + 1e-9, geo["row_step_m"])
            for zz in geo["row_z_m"]:
                row_pts.append(np.column_stack(
                    (stems + rng.normal(0.0, 0.04, stems.shape),
                     np.full(stems.shape, s * y_r),
                     np.full(stems.shape, zz)
                     + rng.normal(0.0, 0.03, stems.shape))))
    if row_pts:
        pts = np.concatenate([pts, np.concatenate(row_pts)])

    # Gantry posts.
    g = geo["gantry"]
    for s in (+1.0, -1.0):
        ang = math.radians(g["angle_deg"])
        cx = g["distance_m"] * math.cos(ang)
        cy = s * g["distance_m"] * math.sin(ang)
        zs = np.arange(g["z_lo_m"], g["z_hi_m"] + 1e-9, g["step_m"])
        pts = np.concatenate([pts, np.column_stack(
            (np.full(zs.shape, cx) + rng.normal(0.0, 0.02, zs.shape),
             np.full(zs.shape, cy) + rng.normal(0.0, 0.02, zs.shape),
             zs))])
    return pts


def to_sensor_frame(base_pts: np.ndarray, mount) -> np.ndarray:
    """Base-frame points -> sensor frame (inverse of core.transform_lidar_points
    with the node mount)."""
    import core  # type: ignore

    R = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    pts = np.asarray(base_pts, dtype=np.float64)
    out = (pts - np.array([mount.x, mount.y, mount.z])) @ R
    return out


def world_to_base(world_pts: np.ndarray, pose) -> np.ndarray:
    """World-fixed cloud -> robot base frame for one replay step."""
    x, y, yaw = (float(pose[0]), float(pose[1]), float(pose[2]))
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                  [math.sin(yaw), math.cos(yaw), 0.0],
                  [0.0, 0.0, 1.0]])
    return (np.asarray(world_pts, dtype=np.float64)
            - np.array([x, y, 0.0])) @ R.T


def run_start_replay(manifest: dict, make_core, frames: int = 80, dt: float = 0.05,
                     step_base_cloud=None):
    """Open-loop kinematic replay: feed the (world-fixed) fixture cloud through
    ``make_core()(mount, params)`` frame by frame and integrate (v, w).

    ``step_base_cloud(i, pose)`` may return the base-frame cloud for step i
    (defaults to the manifest's world cloud, which equals the base frame at
    the start line).  Returns a list of dicts per step with pose, command and
    a copy of ``last_debug``.
    """
    import core  # type: ignore

    params = extract_node_params(_HERE.parent.parent / "scripts" / "racer.py")
    mount = core.LidarMount(
        x=0.03839, y=0.0, z=0.49122, roll=0.0, pitch=0.3490658504, yaw=0.0)
    core_obj = make_core(mount, params)
    world = make_cloud(manifest)
    pose = np.array([0.0, 0.0, 0.0])
    dist = 0.0
    out = []
    for i in range(frames):
        now = i * dt
        base = step_base_cloud(i, pose) if step_base_cloud is not None \
            else world
        sensor = to_sensor_frame(base, mount)
        cmd = core_obj.process(sensor, now, pose=pose, path_distance=dist)
        v, w = float(cmd[0]), float(cmd[1])
        out.append({
            "i": i, "t": now,
            "pose": pose.copy(), "cmd": (v, w),
            "dist": dist,
            "debug": dict(core_obj.last_debug),
        })
        mid_yaw = float(pose[2]) + 0.5 * w * dt
        pose = pose + np.array([v * math.cos(mid_yaw) * dt,
                                 v * math.sin(mid_yaw) * dt,
                                 w * dt])
        dist += abs(v) * dt
    return out
