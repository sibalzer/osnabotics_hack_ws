#!/usr/bin/env python3
"""Generic synthetic S-curve corridor scenes for the umkehr/curvature-cap
regression (Paket B).

The 950/980 m terrain runs (seeds 990001/990004, base 7443d8a) stalled for
~80 s in an S-curve where the corridor curvature reaches
kappa ~= 0.38 (measured polygon max of the built s_curve scene, 0.3799, lateral offset
``amp*sin(2*pi*s/wavelength)`` with amp=1.4 m, wavelength=12.0 m) while the
corridor arc planner (``scripts/core.py::plan_corridor_arcs``) only ever
probes constant-curvature arcs up to ``plan_k_max = 0.35``.  The planner is
pinned to the curvature cap (``kc ~= 0.35`` in the logs), the free
lookahead collapses (``free = 0.75``), the bounded-recovery channel
oscillates (hold -> reverse -> hold -> reverse), and the robot finally
U-turns and drives back onto the already driven forward route.

These scenes reproduce that failure mode generically:

* :func:`s_curve` -- the common single-S scene (kappa_max ~= 0.380, the
  value measured on the shared scene; width 1.0 m like the shared scene).
* :func:`dead_end` -- a straight corridor ending in a dense transverse
  barrier; the start pose sits ``free_target`` m (body-inflated free
  distance) in front of the barrier -- the 0.5-1.0 m crawl band observed
  in the 820_r2 / pair_r2 dead-end runs.
* :func:`ss_curve` -- a double-S corridor (bend direction alternates every
  half wavelength) at the 950-run width 0.9 m, kappa in the 0.37-0.40
  band.  Within the 10 m planning horizon no single constant-curvature arc
  of |k| <= 0.35 stays inside the corridor, which is what turns the
  curvature cap into a full stall + recovery cycle instead of a crawl.

Both are pure functions of their parameters (no RNG, no seed, no track
data).  The scenes and their kappa fixture values are diagnostic test
data only; the controller must never see them as track geometry.

World model: flat ground at z = 0, maize wall points at z = 1.2 m offset
0.5*width from the centreline, one point per wall every 0.25 m of arc.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CL_STEP = 0.25          # centreline / wall point spacing (m)
MAIZE_Z = 1.20          # wall height above the flat ground (m)
WALL_R = 0.10           # per-point collision radius (m)
LIDAR_MIN_RANGE = 0.30
LIDAR_RANGE = 12.0
GROUND_GRID = 0.75      # synthetic ground-return spacing (m)


@dataclass
class CurveScene:
    """World-frame corridor: centreline + wall points (flat ground)."""

    name: str
    width: float
    length: float
    kappa_max: float
    centerline: np.ndarray      # (M,2) world frame, arc-ordered
    tangent: np.ndarray        # (M,2) unit tangent per centreline point
    arc_s: np.ndarray          # (M,) arc length per centreline point
    wall_points: np.ndarray    # (N,3) world frame (x, y, z)
    obstacle_r: np.ndarray    # (N,)
    #: Per-centreline-point polygon curvature (diagnostic, same length as
    #: ``centerline``); ``kappa_max`` is its maximum.
    kappa: np.ndarray = None
    #: Arc position of the nominal start pose (replay start point).
    start_arc: float = 0.0

    @property
    def goal(self) -> np.ndarray:
        return self.centerline[-1]

    def pose_at_arc(self, s: float) -> np.ndarray:
        """(x, y, yaw) on the centreline at arc length s (clamped)."""
        s = min(max(float(s), 0.0), float(self.arc_s[-1]))
        i = int(min(np.searchsorted(self.arc_s, s), len(self.centerline) - 1))
        t = self.tangent[i]
        yaw = float(math.atan2(t[1], t[0]))
        return np.array([float(self.centerline[i, 0]),
                         float(self.centerline[i, 1]), yaw])


def _finalize(name: str, width: float, centerline: np.ndarray,
             kappa_max: float) -> CurveScene:
    cl = np.ascontiguousarray(centerline, dtype=np.float64)
    m = len(cl)
    seg = np.linalg.norm(np.diff(cl, axis=0), axis=1)
    arc_s = np.concatenate(([0.0], np.cumsum(seg)))
    tan = np.zeros_like(cl)
    tan[1:-1] = cl[2:] - cl[:-2]
    tan[0] = cl[1] - cl[0]
    tan[-1] = cl[-1] - cl[-2]
    n = np.linalg.norm(tan, axis=1)
    n[n == 0.0] = 1.0
    tan = tan / n[:, None]
    # Polygon curvature: |t_{i+1} - t_i| / segment length.
    k = np.zeros(m)
    for i in range(m - 1):
        ds = float(seg[i]) if i < len(seg) else float(seg[-1])
        if ds > 1e-9:
            k[i] = math.hypot(*(tan[i + 1] - tan[i])) / ds
    nrm = np.column_stack((-tan[:, 1], tan[:, 0]))
    hw = 0.5 * float(width)
    left = cl + hw * nrm
    right = cl - hw * nrm
    walls = np.vstack((left, right))
    pts = np.column_stack((walls, np.full(len(walls), MAIZE_Z)))
    return CurveScene(
        name=name, width=float(width), length=float(arc_s[-1]),
        kappa_max=float(np.max(k)), centerline=cl, tangent=tan,
        arc_s=arc_s, wall_points=pts,
        obstacle_r=np.full(len(pts), WALL_R), kappa=k,
    )


#: Planner body-inflation offset (path_half_width 0.32 + plan_margin 0.02,
#: ``scripts/core.py::plan_corridor_arcs``, base 7443d8a): the effective
#: stop line of an obstacle wall sits this far in front of its points.
BARRIER_INFLATION_M = 0.34
#: Lateral overlap of the dead-end barrier beyond the corridor walls (m),
#: so the wall corner is sealed for the inflated arc search.
BARRIER_OVERLAP_M = 0.35
#: Barriers / dead-end start-pose centreline spacing (m).
DEAD_END_CL_STEP = 0.01


def dead_end(free_target: float = 1.0, width: float = 0.9,
             length: float = 14.0, name: str | None = None) -> CurveScene:
    """Straight corridor ending in a dense transverse barrier (dead end).

    Reproduces the observed dead-end / crawl (Dauerstall) regime of the
    820_r2 and pair_r2 runs: the best forward arc stops at
    ``free_target`` m (body-inflated free distance, the observed 0.5-1.0 m
    band), so the speed law (stop 0.9 m / slow 3.5 m, ``scripts/core.py``
    base 7443d8a) yields v ~= 0.12 m/s at free 1.0 m -- the observed
    crawl -- and the bounded-recovery channel then pendulums
    (stuck -> hold 1.5 s -> 1.68 m reverse -> re-approach) without ever
    making net progress.

    Pure function of its parameters (no RNG, no seed, no track data):

    * straight corridor of ``width`` along +x, x in [0, length];
    * transverse barrier at x = ``length``: 0.05 m-spaced wall points
      spanning the corridor width plus ``BARRIER_OVERLAP_M`` on each side;
    * start pose on the centreline at x = length - (free_target +
      ``BARRIER_INFLATION_M``), so the straight-line free distance to the
      inflated barrier is exactly ``free_target`` (the corridor centreline
      is spaced at ``DEAD_END_CL_STEP`` so the start pose is exact).
    """
    name = name or f"dead_end_free{int(round(10.0 * free_target)):02d}"
    n_cl = int(round(length / DEAD_END_CL_STEP)) + 1
    xs = np.arange(n_cl) * DEAD_END_CL_STEP
    cl = np.column_stack((xs, np.zeros(n_cl)))
    arc_s = xs.copy()
    tan = np.column_stack((np.ones(n_cl), np.zeros(n_cl)))
    kappa = np.zeros(n_cl)
    hw = 0.5 * float(width)
    wall_x = np.arange(0.0, length + 1e-9, CL_STEP)
    left = np.column_stack((wall_x, np.full(len(wall_x), hw)))
    right = np.column_stack((wall_x, np.full(len(wall_x), -hw)))
    yb = np.arange(-hw - BARRIER_OVERLAP_M,
                   hw + BARRIER_OVERLAP_M + 1e-9, 0.05)
    bar = np.column_stack((np.full(len(yb), length), yb))
    walls = np.vstack((left, right, bar))
    pts = np.column_stack((walls, np.full(len(walls), MAIZE_Z)))
    start_arc = float(length) - float(free_target) - BARRIER_INFLATION_M
    return CurveScene(
        name=name, width=float(width), length=float(length),
        kappa_max=0.0, centerline=cl, tangent=tan, arc_s=arc_s,
        wall_points=pts, obstacle_r=np.full(len(pts), WALL_R),
        kappa=kappa, start_arc=start_arc,
    )


def s_curve(name: str = "s_curve_k386", width: float = 1.0, length: float = 50.0,
            amp: float = 1.4, wavelength: float = 12.0) -> CurveScene:
    """Single S corridor: y = amp*sin(2*pi*s/wavelength).

    amp=1.4, wavelength=12.0 gives measured polygon kappa_max ~= 0.380,
    the value band used for the 950-run diagnosis (kappa ~= 0.38).
    """
    s = np.arange(0.0, length + 1e-9, CL_STEP)
    y = amp * np.sin(2.0 * np.pi * s / wavelength)
    return _finalize(name, width, np.column_stack((s, y)),
                      amp * (2.0 * np.pi / wavelength) ** 2)


def ss_curve(name: str = "ss_curve_k386_w09", width: float = 0.9, length: float = 200.0,
            amp: float = 1.4, wavelength: float = 12.0) -> CurveScene:
    """Double-S corridor at the 950-run track width (0.9 m).

    Same sine curvature band (measured polygon kappa_max ~= 0.380, in
    [0.37, 0.40]) but the
    bend direction alternates every half wavelength, so within the 10 m
    planning horizon no constant-curvature arc of |k| <= 0.35 stays inside
    the corridor: the curvature cap becomes a hard stall, exactly as on
    the recorded 950/980 runs.
    """
    s = np.arange(0.0, length + 1e-9, CL_STEP)
    y = amp * np.sin(2.0 * np.pi * s / wavelength)
    return _finalize(name, width, np.column_stack((s, y)),
                      amp * (2.0 * np.pi / wavelength) ** 2)


# ---------------------------------------------------------------------------
# Robot-frame / sensor-frame observation model (synthetic, deterministic)
# ---------------------------------------------------------------------------

def robot_frame_xy(scene: CurveScene, pose: np.ndarray,
                   min_range: float = LIDAR_MIN_RANGE,
                   max_range: float = LIDAR_RANGE) -> np.ndarray:
    """Wall points inside range in the robot base frame (x fwd, y left).

    The planner-level view (what ``plan_corridor_arcs`` consumes after the
    ground model is removed); flat ground contributes no obstacle points.
    """
    pose = np.asarray(pose, dtype=np.float64)
    d = scene.wall_points[:, :2] - pose[:2]
    cy, sy = math.cos(pose[2]), math.sin(pose[2])
    xr = cy * d[:, 0] + sy * d[:, 1]
    yr = -sy * d[:, 0] + cy * d[:, 1]
    dist = np.hypot(xr, yr)
    m = (dist >= min_range) & (dist <= max_range)
    return np.column_stack((xr[m], yr[m]))


def sensor_frame_cloud(scene: CurveScene, pose: np.ndarray, mount,
                       min_range: float = LIDAR_MIN_RANGE,
                       max_range: float = LIDAR_RANGE) -> np.ndarray:
    """Deterministic lidar cloud in the SENSOR frame for one robot pose.

    Walls (z=1.2 m) inside ``max_range`` plus a synthetic flat-ground grid
    (z=0) inside ``max_range`` so the controller's ground model has real
    support.  The transform is exactly the inverse of
    ``core.transform_lidar_points`` for the given mount, so feeding the
    result to ``ControllerCore.process`` is bit-consistent.
    """
    pose = np.asarray(pose, dtype=np.float64)
    cx, cyy, cyaw = float(pose[0]), float(pose[1]), float(pose[2])
    world = scene.wall_points
    keep_w = np.hypot(world[:, 0] - cx, world[:, 1] - cyy) <= max_range + 0.5
    world = world[keep_w]
    # Ground grid in a disk around the robot.
    g0 = int(math.floor(-max_range / GROUND_GRID))
    g1 = int(math.ceil(max_range / GROUND_GRID))
    gx = (np.arange(g0, g1 + 1) * GROUND_GRID + cx).reshape(-1, 1)
    gy = (np.arange(g0, g1 + 1) * GROUND_GRID + cyy).reshape(1, -1)
    gx = gx + 0.5 * GROUND_GRID
    gy = gy + 0.5 * GROUND_GRID
    dist2 = np.hypot(gx - cx, gy - cyy)
    keep = dist2 <= max_range - 0.1
    Gx, Gy = np.broadcast_arrays(gx, gy)
    gg = np.column_stack((Gx[keep], Gy[keep],
                          np.zeros(int(keep.sum()))))
    world = np.vstack((world, gg))
    # world -> base (yaw rotation) -> sensor (mount rotation).
    b = np.column_stack((
        math.cos(cyaw) * (world[:, 0] - cx)
        + math.sin(cyaw) * (world[:, 1] - cyy),
        -math.sin(cyaw) * (world[:, 0] - cx)
        + math.cos(cyaw) * (world[:, 1] - cyy),
        world[:, 2],
    ))
    # Inverse of core.transform_lidar_points: base = R_mount @ sensor + m
    # with R_mount = Rz(yaw)Ry(pitch)Rx(roll) (core.rotation_matrix);
    # yaw=roll=0 for the default mount, so only pitch (Ry) remains:
    # sensor = Ry(-pitch) @ (base - m).
    rel = b - np.array([mount.x, mount.y, mount.z])
    cp, sp = math.cos(mount.pitch), math.sin(mount.pitch)
    s = np.column_stack((
        cp * rel[:, 0] - sp * rel[:, 2],
        rel[:, 1],
        sp * rel[:, 0] + cp * rel[:, 2],
    ))
    return s.astype(np.float32)


def scene_fixture_dict(scene: CurveScene) -> dict:
    """Compact fixture record (diagnostic data): geometry parameters + the
    measured polygon kappa_max of the built scene."""
    return {
        "name": scene.name,
        "kind": "sine-corridor",
        "width_m": scene.width,
        "length_m": scene.length,
        "kappa_max": round(scene.kappa_max, 5),
        "note": ("Deterministic synthetic curve scene (pure function of "
                 "parameters, no seed, no track data). Kappa fixture is the "
                 "measured polygon max of the built centreline. Diagnostic "
                 "test data only; never feed to the controller as track "
                 "geometry."),
    }


def dead_end_fixture_dict(scene: CurveScene, free_target: float) -> dict:
    """Compact fixture record for a dead-end scene (diagnostic data)."""
    return {
        "name": scene.name,
        "kind": "dead-end-corridor",
        "free_target_m": float(free_target),
        "width_m": scene.width,
        "length_m": scene.length,
        "start_arc_m": round(float(scene.start_arc), 4),
        "barrier_inflation_m": BARRIER_INFLATION_M,
        "barrier_overlap_m": BARRIER_OVERLAP_M,
        "kappa_max": 0.0,
        "note": ("Deterministic synthetic dead-end scene (straight corridor "
                 "ending in a dense transverse barrier; pure function of its "
                 "parameters, no seed, no track data). free_target_m is the "
                 "straight-line free distance to the body-inflated barrier "
                 "(observed dead-end crawl band 0.5-1.0 m). Diagnostic test "
                 "data only; never feed to the controller as track "
                 "geometry."),
    }
