#!/usr/bin/env python3
"""Deterministic synthetic corridor scenes for offline planner comparison.

Each scene exists in two equivalent forms:

* World form -- :class:`CorridorScene`: obstacles and the corridor ground
  truth (centerline, arclength, goal, slip) in the world frame.  This is
  what the offline simulator (:mod:`offline_compare`) consumes: it
  integrates the robot itself and derives robot-frame scans from it.
* Robot form -- :class:`~offline_api.OfflineScene` /
  :class:`~offline_api.SceneFrame` rows produced by
  :meth:`CorridorScene.to_offline`: robot-frame obstacle frames sampled
  along a nominal constant-speed pass, conforming to the shared API in
  ``offline_api.py``.

GROUND TRUTH ISOLATION: ``centerline`` / ``arc_s`` / ``goal`` / ``slip`` and
the ``SceneFrame.pose`` / ``path_gt_xy`` / ``ground_truth`` fields exist ONLY
for offline metrics and scoring.  Runtime planner modules must NEVER read
them; the comparison harness only ever hands planners robot-frame sensor
data plus odometry-derived pose/trail.

All scenes are pure functions of their parameters (no RNG), so repeated
builds are bit-identical.  The recorded-scan loader
(:func:`load_recorded_scene`) is read-only, optional, and never required by
the synthetic tests.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import offline_api  # noqa: E402  (sibling shared API, imported read-only)
from offline_api import (  # noqa: E402
    OfflineScene,
    Obstacles,
    SceneFrame,
)

# Sampling / geometry constants (metres).
CL_STEP = 0.25        # corridor centerline spacing
MAIZE_Z = 1.20        # maize wall height above ground
BALE_Z = 0.60         # hay bale height above ground
ENDWALL_Z = 1.00      # dead-end wall height
WALL_R = 0.10         # per-point collision radius for wall/end-wall points
LIDAR_MIN_RANGE = 0.30
LIDAR_RANGE = 12.0


def _load_core_module():
    """Load ``scripts/core.py`` (read-only) as a module; pure Python only.

    Registered in ``sys.modules`` while executing: CPython >= 3.13 dataclass
    processing resolves ``cls.__module__`` through ``sys.modules``.
    """
    name = "acorn_core_offline"
    if name in sys.modules:
        return sys.modules[name]
    core_path = _HERE.parent / "scripts" / "core.py"
    spec = importlib.util.spec_from_file_location(name, core_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@dataclass
class CorridorScene:
    """World-frame corridor definition (GT fields for offline scoring only).

    Attributes:
        centerline: (M, 2) world-frame corridor centreline, arclength
            ordered from the start (GT).
        arc_s: (M,) arclength at each centreline point (GT).
        goal: (2,) world-frame goal point (end of corridor, GT).
        obstacle_points: (N, 3) world-frame obstacle points (x, y, z).
        obstacle_r: (N,) per-point collision radius in metres.
        start_pose: (3,) robot start pose (x, y, yaw).
        slip: understeer slip factor consumed by the offline simulator
            (kinematics only; never a planner input).
    """

    name: str
    kind: str
    width: float
    length: float
    centerline: np.ndarray
    arc_s: np.ndarray
    goal: np.ndarray
    obstacle_points: np.ndarray
    obstacle_r: np.ndarray
    start_pose: np.ndarray | None = None  # filled in __post_init__
    slip: float = 0.0

    def __post_init__(self) -> None:
        if self.start_pose is None:
            self.start_pose = np.zeros(3, dtype=np.float64)
        self.centerline = np.ascontiguousarray(self.centerline, dtype=np.float64)
        self.arc_s = np.ascontiguousarray(self.arc_s, dtype=np.float64)
        self.goal = np.ascontiguousarray(self.goal, dtype=np.float64).reshape(2)
        self.obstacle_points = np.ascontiguousarray(
            self.obstacle_points, dtype=np.float64).reshape(-1, 3)
        self.obstacle_r = np.ascontiguousarray(
            self.obstacle_r, dtype=np.float64).reshape(-1)
        self.start_pose = np.ascontiguousarray(
            self.start_pose, dtype=np.float64).reshape(3)

    @property
    def half_width(self) -> float:
        return 0.5 * self.width

    @property
    def tangents(self) -> np.ndarray:
        """Unit tangent at each centreline point (central differences)."""
        t = self._tangent_differences()
        if t.size == 0:
            return np.zeros((len(self.centerline), 2), dtype=np.float64)
        return t

    def _tangent_differences(self) -> np.ndarray:
        cl = self.centerline
        m = len(cl)
        if m < 2:
            return np.empty((0, 2), dtype=np.float64)
        t = np.zeros_like(cl)
        t[1:-1] = cl[2:] - cl[:-2]
        t[0] = cl[1] - cl[0]
        t[-1] = cl[-1] - cl[-2]
        n = np.linalg.norm(t, axis=1)
        n[n == 0.0] = 1.0
        return t / n[:, None]

    def to_offline(self, speed: float = 1.0, dt: float = 0.1,
                   min_range: float = LIDAR_MIN_RANGE,
                   max_range: float = LIDAR_RANGE,
                   gt_ahead: float = 12.0) -> OfflineScene:
        """Build the robot-frame API form: nominal pass at constant speed."""
        cl = self.centerline
        m = len(cl)
        tans = self.tangents
        n = int(np.floor(self.length / max(speed * dt, 1e-9)))
        ahead_pts = int(np.round(gt_ahead / CL_STEP))
        frames: list[SceneFrame] = []
        for i in range(n + 1):
            s = min(i * speed * dt, self.length)
            idx = min(int(np.searchsorted(self.arc_s, s)), m - 1)
            pose = np.array([cl[idx, 0], cl[idx, 1],
                             float(np.arctan2(tans[idx, 1], tans[idx, 0]))])
            xy, h = robot_frame_obstacles(self, pose, min_range, max_range)
            gt_slice = cl[idx:idx + ahead_pts + 1]
            frames.append(SceneFrame(
                stamp=s,
                pose=pose,
                obstacles=Obstacles(s, xy, height=h, source="synthetic"),
                path_gt_xy=gt_slice,
            ))
        return OfflineScene(
            name=self.name,
            kind=self.kind,
            width=self.width,
            length=self.length,
            frames=frames,
            ground_truth={
                "centerline": self.centerline,   # GT: offline metrics only
                "arc_s": self.arc_s,             # GT: offline metrics only
                "goal": self.goal,               # GT: offline metrics only
                "start_pose": self.start_pose,
                "slip": self.slip,
                "obstacle_points": self.obstacle_points,
                "obstacle_r": self.obstacle_r,
                "note": ("Ground truth is for offline simulation/scoring ONLY; "
                         "never feed it to a runtime planner."),
            },
        )


# ---------------------------------------------------------------------------
# Scene construction helpers
# ---------------------------------------------------------------------------

def _tangents(cl: np.ndarray) -> np.ndarray:
    m = len(cl)
    t = np.zeros_like(cl)
    if m >= 2:
        t[1:-1] = cl[2:] - cl[:-2]
        t[0] = cl[1] - cl[0]
        t[-1] = cl[-1] - cl[-2]
    n = np.linalg.norm(t, axis=1)
    n[n == 0.0] = 1.0
    return t / n[:, None]


def _wall_bands(cl: np.ndarray, half_width: float) -> np.ndarray:
    """Both maize wall point clouds following the centreline (world frame)."""
    tans = _tangents(cl)
    nrm = np.column_stack((-tans[:, 1], tans[:, 0]))  # left normal
    left = cl + half_width * nrm
    right = cl - half_width * nrm
    walls = np.vstack((left, right))
    return np.column_stack((walls, np.full(len(walls), MAIZE_Z)))


def _finalize(name: str, kind: str, width: float, centerline: np.ndarray,
              obstacle_points: np.ndarray, obstacle_r: np.ndarray,
              slip: float = 0.0) -> CorridorScene:
    centerline = np.asarray(centerline, dtype=np.float64)
    seg = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    arc_s = np.concatenate(([0.0], np.cumsum(seg)))
    pts = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 3)
    return CorridorScene(
        name=name, kind=kind, width=width, length=float(arc_s[-1]),
        centerline=centerline, arc_s=arc_s,
        goal=centerline[-1].copy(),
        obstacle_points=pts,
        obstacle_r=np.asarray(obstacle_r, dtype=np.float64),
        slip=slip,
    )


def _straight_centerline(length: float) -> np.ndarray:
    s = np.arange(0.0, length + 1e-9, CL_STEP)
    return np.column_stack((s, np.zeros_like(s)))


# ---------------------------------------------------------------------------
# Individual scenes
# ---------------------------------------------------------------------------

def straight(name: str = "straight", width: float = 1.0, length: float = 40.0,
             slip: float = 0.0) -> CorridorScene:
    """Axis-aligned straight corridor along world +x from the origin."""
    cl = _straight_centerline(length)
    walls = _wall_bands(cl, 0.5 * width)
    return _finalize(name, "straight", width, cl, walls,
                     np.full(len(walls), WALL_R), slip)


def row_gap(name: str = "row_gap", width: float = 1.0, length: float = 50.0,
            span: tuple[float, float] = (20.0, 24.0),
            side: str = "left") -> CorridorScene:
    """Straight corridor with maize absent from wall span (x0, x1).

    ``side`` is "left", "right" or "both": the corresponding wall points are
    removed inside the gap so the robot-frame scene shows an open row.
    """
    if side not in ("left", "right", "both"):
        raise ValueError("side must be 'left', 'right' or 'both'")
    cl = _straight_centerline(length)
    tans = _tangents(cl)
    nrm = np.column_stack((-tans[:, 1], tans[:, 0]))
    hw = 0.5 * width
    s0, s1 = float(span[0]), float(span[1])
    in_gap = (cl[:, 0] > s0) & (cl[:, 0] < s1)
    left_ok = ~in_gap if side in ("left", "both") else np.ones(len(cl), bool)
    right_ok = ~in_gap if side in ("right", "both") else np.ones(len(cl), bool)
    left = cl[left_ok] + hw * nrm[left_ok]
    right = cl[right_ok] - hw * nrm[right_ok]
    walls = np.vstack((left, right))
    pts = np.column_stack((walls, np.full(len(walls), MAIZE_Z)))
    return _finalize(name, "row_gap", width, cl, pts, np.full(len(pts), WALL_R))


def s_curve(name: str = "s_curve", width: float = 1.0, length: float = 50.0,
            amp: float = 1.4, wavelength: float = 12.0) -> CorridorScene:
    """S-shaped corridor: lateral offset amp*sin(2*pi*s/wavelength)."""
    s = np.arange(0.0, length + 1e-9, CL_STEP)
    y = amp * np.sin(2.0 * np.pi * s / wavelength)
    cl = np.column_stack((s, y))
    walls = _wall_bands(cl, 0.5 * width)
    return _finalize(name, "s_curve", width, cl, walls,
                     np.full(len(walls), WALL_R))


def hairpin(name: str = "tight_hairpin", width: float = 1.0, radius: float = 1.2,
            straight_in: float = 20.0, straight_out: float = 12.0) -> CorridorScene:
    """Tight 180 deg hairpin: approach, semicircle, return leg offset 2r."""
    r = float(radius)
    xs_in = np.arange(-float(straight_in), -1e-9, CL_STEP)
    a = np.column_stack((xs_in, np.zeros_like(xs_in)))
    dphi = CL_STEP / r
    phi = np.arange(-0.5 * np.pi, 0.5 * np.pi + 1e-9, dphi)
    b = np.column_stack((r * np.cos(phi), r + r * np.sin(phi)))
    xs_out = np.arange(-CL_STEP, -float(straight_out) - 1e-9, -CL_STEP)
    c = np.column_stack((xs_out, np.full_like(xs_out, 2.0 * r)))
    cl = np.vstack((a, b, c))
    walls = _wall_bands(cl, 0.5 * width)
    return _finalize(name, "hairpin", width, cl, walls,
                     np.full(len(walls), WALL_R))


def bales(name: str = "staggered_bales", width: float = 1.0, length: float = 50.0,
          spacing: float = 6.0, offset: float = 0.25, bale_r: float = 0.30,
          first: float = 6.0) -> CorridorScene:
    """Straight corridor with staggered hay bales (alternating side)."""
    cl = _straight_centerline(length)
    walls = _wall_bands(cl, 0.5 * width)
    xs = np.arange(first, length - 1.0 + 1e-9, spacing)
    side = np.where(np.arange(len(xs)) % 2 == 0, 1.0, -1.0)  # left, right, ...
    bale_xy = np.column_stack((xs, side * float(offset)))
    bales = np.column_stack((bale_xy, np.full(len(bale_xy), BALE_Z)))
    pts = np.vstack((walls, bales))
    r = np.concatenate((np.full(len(walls), WALL_R),
                       np.full(len(bale_xy), float(bale_r))))
    return _finalize(name, "bales", width, cl, pts, r)


def dead_end(name: str = "dead_end", width: float = 1.0, length: float = 40.0,
             end_margin: float = 6.0) -> CorridorScene:
    """Corridor closed by a full-width wall ``end_margin`` before the end."""
    cl = _straight_centerline(length)
    walls = _wall_bands(cl, 0.5 * width)
    xw = float(length - end_margin)
    # Symmetric (odd-count) grid so a point sits on the centreline: a head-on
    # robot must reliably detect penetration, not graze between point circles.
    half_span = 0.5 * width + 0.6
    n = 2 * int(np.ceil(half_span / 0.2)) + 1
    ys = np.linspace(-half_span, half_span, n)
    ewall = np.column_stack((np.full(len(ys), xw), ys, np.full(len(ys), ENDWALL_Z)))
    pts = np.vstack((walls, ewall))
    r = np.concatenate((np.full(len(walls), WALL_R), np.full(len(ewall), WALL_R)))
    return _finalize(name, "dead_end", width, cl, pts, r)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SCENES: dict[str, CorridorScene] = {}


def _registry() -> dict[str, CorridorScene]:
    if not _SCENES:
        _SCENES.update({
            "straight_0p8": straight(name="straight_0p8", width=0.8, length=40.0),
            "straight_1p0": straight(name="straight_1p0", width=1.0, length=40.0),
            "straight_1p8": straight(name="straight_1p8", width=1.8, length=40.0),
            "s_curve": s_curve(),
            "tight_hairpin": hairpin(),
            "row_gap_left": row_gap(name="row_gap_left", side="left"),
            "row_gap_both": row_gap(name="row_gap_both", side="both"),
            "staggered_bales": bales(),
            "dead_end": dead_end(),
            "drift_slip": straight(name="drift_slip", width=1.0, length=40.0,
                                   slip=0.35),
        })
    return _SCENES


def build(name: str) -> CorridorScene:
    """Return a scene by registry name (deterministically identical)."""
    scenes = _registry()
    if name not in scenes:
        raise KeyError(f"unknown scene {name!r}; known: {sorted(scenes)}")
    return scenes[name]


def all_scene_names() -> list[str]:
    return list(_registry())


# ---------------------------------------------------------------------------
# Robot-frame observation model (shared by the API form and the simulator)
# ---------------------------------------------------------------------------

def robot_frame_obstacles(scene: CorridorScene, pose: np.ndarray,
                          min_range: float = LIDAR_MIN_RANGE,
                          max_range: float = LIDAR_RANGE
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Obstacle points within range, expressed in the robot base frame.

    Returns ``(xy (N,2), heights (N,))``: x forward, y left, heights above
    the (flat) local ground.  Pure geometry on world-frame obstacles -- the
    only ground-truth-free view a planner may see.
    """
    pose = np.asarray(pose, dtype=np.float64)
    d = scene.obstacle_points[:, :2] - pose[:2]
    cy = np.cos(pose[2])
    sy = np.sin(pose[2])
    xr = cy * d[:, 0] + sy * d[:, 1]
    yr = -sy * d[:, 0] + cy * d[:, 1]
    dist = np.hypot(xr, yr)
    m = (dist >= min_range) & (dist <= max_range)
    if not np.any(m):
        return np.empty((0, 2)), np.empty(0)
    return np.column_stack((xr[m], yr[m])), scene.obstacle_points[m, 2]


# ---------------------------------------------------------------------------
# Recorded-scan loader (optional, read-only; synthetic tests never require it)
# ---------------------------------------------------------------------------

def load_recorded_scene(npz_path: str | Path, name: str | None = None,
                        mount=None,
                        min_range: float = LIDAR_MIN_RANGE,
                        max_range: float = LIDAR_RANGE,
                        max_frames: int | None = None) -> OfflineScene:
    """Load a ``record_standstill.py`` capture into an :class:`OfflineScene`.

    Expected npz key ``frames``: object array of
    ``(t, xyz float32 in the LIDAR sensor frame, odom (x, y, yaw),
    cmd (v, w), cmd_t, mode)`` -- exactly what
    ``test/results/diag_tools/record_standstill.py`` writes.

    ``odom`` is odometry (allowed runtime state), NOT ground truth: recorded
    captures carry no corridor ground truth, so the GT fields stay empty and
    the loader refuses to invent any.
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"recorded capture not found: {path} (optional input; "
            "synthetic scenes do not require it)")
    core_mod = _load_core_module()
    if mount is None:
        mount = core_mod.LidarMount()
    rot = core_mod.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    origin = np.array([mount.x, mount.y, mount.z], dtype=np.float64)

    arr = np.load(path, allow_pickle=True)["frames"]
    if max_frames is not None:
        arr = arr[:max_frames]
    frames: list[SceneFrame] = []
    for row in arr:
        t, xyz, odom, cmd, cmd_t, mode = row
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.size == 0:
            continue
        base = xyz @ rot.T + origin
        dist = np.hypot(base[:, 0], base[:, 1])
        m = (dist >= min_range) & (dist <= max_range)
        xy = base[m, :2]
        odom = np.asarray(odom, dtype=np.float64)
        cmd = np.asarray(cmd, dtype=np.float64)
        frames.append(SceneFrame(
            stamp=float(t),
            pose=odom,
            obstacles=Obstacles(float(t), xy, height=None, source="recorded"),
            cmd_prev=(float(cmd[0]), float(cmd[1])),
        ))
    if not frames:
        raise ValueError(f"no usable frames in {path}")
    stamps = np.array([f.stamp for f in frames])
    return OfflineScene(
        name=name or path.stem,
        kind="recorded",
        width=0.0,
        length=float(stamps[-1] - stamps[0]),
        frames=frames,
        ground_truth={
            "recorded": True,
            "source": str(path),
            "note": "Odom only; no corridor ground truth available.",
        },
    )
