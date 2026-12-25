#!/usr/bin/env python3
"""Pure, ROS-independent perception and control core for the ACORN racer.

All geometry assumes the robot frame: x forward, y left, z up, origin at
base_footprint. Lidar points arrive in the sensor frame (`os_lidar`) mounted at
`lidar_origin` with `roll/pitch/yaw` relative to base_footprint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from . import behavior  # type: ignore
except ImportError:
    import behavior  # type: ignore

# Moved to behavior.py (bit-exact extraction); re-exported so the public
# API stays unchanged without a circular import.
rotational_clearances = behavior.rotational_clearances


@dataclass
class LidarMount:
    x: float = 0.03839
    y: float = 0.0
    z: float = 0.49122
    roll: float = 0.0
    pitch: float = 0.3490658504
    yaw: float = 0.0


@dataclass
class ControllerParams:
    max_speed: float = 3.0
    max_turn_rate: float = 3.5
    k_outer_wheel: float = 0.35 / (2.0 * 0.94)  # 0.18617 s*m/rad
    max_range: float = 12.0
    ground_range: float = 9.0
    ground_cell_size: float = 0.5
    min_height: float = 0.30
    max_height: float = 3.0
    path_half_width: float = 0.32
    max_heading_deg: float = 90.0
    heading_step_deg: float = 2.5
    side_weight: float = 0.60
    continuity_weight: float = 0.35
    side_angle_deg: float = 15.0
    side_fov_deg: float = 100.0
    side_bias_deg: float = 40.0
    steering_gain: float = 2.2
    steering_filter: float = 0.0
    stop_distance: float = 0.90
    slow_distance: float = 3.5
    lookahead_m: float = 6.0
    stale_timeout: float = 0.6
    # --- curvature dynamic-window corridor planner (lidar + odometry only) ---
    plan_k_max: float = 0.35
    plan_k_step: float = 0.025
    plan_range_m: float = 10.0
    plan_step_m: float = 0.25
    plan_first_m: float = 0.5
    plan_cell_m: float = 0.10
    plan_margin_m: float = 0.02
    plan_curvature_penalty: float = 0.15
    plan_balance_weight: float = 0.5
    # --- lidar sheep-crossing wait (uses only robot lidar + odometry) ---
    sheep_wait_enable: bool = True
    sheep_min_path: float = 85.0
    sheep_min_height: float = 0.55
    sheep_max_height: float = 0.90
    sheep_cell: float = 0.30
    sheep_min_cell_points: int = 3
    sheep_min_points: int = 28
    sheep_min_cells: int = 5
    sheep_max_x_span: float = 0.72
    sheep_min_y_span: float = 0.55
    sheep_max_y_span: float = 1.35
    sheep_min_aspect: float = 1.55
    # A1: 0.65 missed the measured 780 m graze offset (cy = -0.75..-0.84):
    # the wait never latched (shc = shb = 0 on every approach frame) and the
    # generic deceleration law stopped the robot inside the contact zone
    # (free 0.5-0.75 m at touch).  0.85 covers the measured band with
    # margin; the close band (sheep_close_y) still decides blocking.
    sheep_trigger_y: float = 0.85
    sheep_close_y: float = 1.35
    sheep_confirm_frames: int = 2
    sheep_min_x: float = 1.2
    # B1: measured lidar-return flicker gaps were 0.31-0.6 s; releasing after
    # 0.6 s of cluster absence let the wait end while the lane was still
    # blocked and the generic law re-crept the robot into the contact zone.
    sheep_clear_time: float = 2.5
    sheep_min_hold: float = 0.0
    sheep_wait_timeout: float = 15.0
    sheep_trigger_cooldown: float = 8.0
    # B1: a NON-timeout release additionally requires the planner's free
    # distance along the chosen corridor arc (this frame) to be at least
    # this far, i.e. the stopped robot must not be able to re-creep into a
    # still-blocked lane.  Set to slow_distance so "clear" means "full speed
    # ahead is available again".  The 15 s timeout path is unaffected (a
    # static look-alike still costs exactly one timeout).
    sheep_release_free: float = 3.5
    # --- blocked-ahead reverse recovery (no ground truth; odom/lidar only) ---
    recovery_enable: bool = True
    recovery_zero_speed: float = 0.08
    recovery_stuck_time: float = 1.0
    recovery_reverse_speed: float = 1.2
    recovery_reverse_time: float = 1.4
    recovery_cooldown: float = 0.5
    recovery_hold_time: float = 9.0
    recovery_hold_time_early: float = 1.5
    recovery_early_path: float = 100.0
    recovery_orbit_window: float = 3.0
    recovery_orbit_radius: float = 1.3
    # Check lidar returns behind the robot before starting or continuing a reverse.
    recovery_rear_check: bool = True
    recovery_rear_extent_m: float = 0.29
    recovery_rear_margin_m: float = 0.15
    recovery_rear_half_width_m: float = 0.25
    recovery_rear_min_move_m: float = 0.15
    # Multi-scale full-speed orbit detector (odom yaw sweep over ~6 s).
    recovery_orbit_yaw_enable: bool = True
    recovery_orbit_yaw_window: float = 6.0
    recovery_orbit_yaw_min: float = 2.4
    recovery_orbit_yaw_min_radius: float = 1.2
    recovery_orbit_yaw_max_radius: float = 4.0
    recovery_orbit_yaw_min_speed: float = 0.5
    recovery_orbit_yaw_chord_tol: float = 0.15
    # --- in-place spin escape after repeated front+rear blocked holds ---
    # A static dead end (corridor blocked ahead AND lidar obstacle behind the
    # safe reverse margin) deadlocks the hold -> abort loop. After
    # ``escape_after_rb`` such aborted cycles, spin in place for a bounded
    # time toward the side with the larger clearance instead of holding.
    escape_enable: bool = True
    escape_after_rb: int = 2
    escape_spin_time: float = 0.8
    escape_spin_rate: float = 1.6
    # True hard deadlock cap: after this many consecutive bounded spins the
    # dead end is clearly not escapable by orientation alone (the robot
    # never drove forward or reversed between spins), so further escapes
    # alternate the spin direction instead of always chasing the freer
    # side, which would repeat the identical spin forever. The counter
    # resets whenever the robot drives forward again or starts a reverse.
    escape_max_repeats: int = 3
    # --- local 2.5D ground model (sensor cloud only). On hilly terrain a
    #     single 9 m plane misfits the surface by metres and turns the
    #     terrain itself into a phantom obstacle floor; the per-cell
    #     min-z envelope below measures heights against the true local
    #     surface instead. The plane path stays as fallback. ---
    local_ground_enable: bool = True
    local_ground_range: float = 12.0
    local_ground_cell: float = 0.5
    local_ground_z_min: float = -12.0
    local_ground_min_support_cells: int = 16
    local_ground_support_points: int = 2
    local_ground_fill_iters: int = 128
    # A return within this vertical band above the lowest return of its own
    # grid cell is terrain surface (slope top / roughness), not an obstacle.
    local_ground_surface_band: float = 0.30
    # The plane path (bit-identical to the single-plane behaviour) is kept
    # while the terrain's per-cell ground minima agree with the fitted
    # plane within this band (median |residual|, see
    # plane_terrain_misfit). On flat ground the minima sit on the plane to
    # within ~2 cm of sensor noise; on a sustained slope the min-in-cell fit
    # biases the plane down-slope and the terrain surface rides 0.1-0.3 m
    # above it (phantom floor). 0.08 m is 4-16x the flat noise floor and
    # below the smallest measured slope misfit (0.09 m on real stall
    # frames). Beyond it, the local envelope takes over.
    local_ground_planar_tol: float = 0.08


@dataclass
class StartEscapeGuard:
    """Candidate-only start-escape guard (switch, NOT a ControllerParams
    field: a new params field would shift the pinned characterization
    asdict block).  ``ControllerCore(..., start_escape_guard=None)`` keeps
    the bit-identical baseline; the guard instance enables the four
    candidate branches (far-field ground gate, start/corridor gate,
    lost-track reacquire, fresh ``_fallback`` debug).  All thresholds are
    candidate-side; see test/plans/start_escape_ground_gate.md."""
    # (b) start/corridor gate: no confirmed pose, within the start window,
    # no bilateral rows, corridor still free ahead -> clamp |k|.
    start_gate_max_dist_m: float = 6.0
    start_gate_max_curv: float = 0.1
    start_gate_free_straight_min_m: float = 6.0
    # (a) far-field ground gate: far-band [lo, hi] residual/phantom test
    # that may additionally switch the ground model to the local envelope.
    far_gate_lo_factor: float = 0.75  # times params.ground_range (6.75 m)
    far_gate_hi_m: float = 10.0  # = params.plan_range_m
    far_gate_phantom_min_cells: int = 2
    # rowok: bilateral maize-row evidence from obstacle line returns.
    rowok_min_pts: int = 4
    rowok_x_span_m: float = 2.5
    rowok_dist_min_m: float = 1.0
    rowok_dist_max_m: float = 4.5
    rowok_lat_max_m: float = 2.0
    rowok_sector_min_deg: float = 15.0
    rowok_sector_max_deg: float = 100.0
    # (c) lost track: lateral odometry deviation from the confirmed line.
    lost_lat_m: float = 1.0
    lost_streak_frames: int = 3
    reverse_speed_mps: float = 1.2
    reverse_max_s: float = 2.0
    reacquire_window_s: float = 3.0


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) mapping sensor -> base frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def transform_lidar_points(points: np.ndarray, mount: LidarMount) -> np.ndarray:
    """Transform Nx3 sensor-frame points into base_footprint frame."""
    if points.size == 0:
        return np.empty((0, 3))
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.size == 0:
        return np.empty((0, 3))
    rot = rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    out = pts @ rot.T
    out[:, 0] += mount.x
    out[:, 1] += mount.y
    out[:, 2] += mount.z
    return out


def estimate_ground_plane(
    points: np.ndarray,
    ground_range: float = 9.0,
    cell_size: float = 0.5,
) -> np.ndarray | None:
    """Fit z = a*x + b*y + c to the lower envelope of local lidar points.

    Uses the lowest point in each horizontal cell so vegetation cells keep the
    ground return when it exists, then trims high residuals. Returns None when
    there is not enough reliable ground support.
    """
    if points.size == 0:
        return None
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    dist = np.hypot(x, y)
    valid = (dist >= 0.35) & (dist <= ground_range) & (z > -1.5) & (z < 2.0)
    if np.count_nonzero(valid) < 16:
        return None
    x = x[valid]
    y = y[valid]
    z = z[valid]
    ix = np.floor(x / cell_size).astype(np.int64)
    iy = np.floor(y / cell_size).astype(np.int64)
    key = ix * 100000 + (iy + 50000)
    order = np.lexsort((z, key))
    sorted_keys = key[order]
    _, first = np.unique(sorted_keys, return_index=True)
    ground_idx = order[first]
    if ground_idx.size < 6:
        return None
    gx = x[ground_idx]
    gy = y[ground_idx]
    gz = z[ground_idx]
    design = np.column_stack((gx, gy, np.ones_like(gx)))
    try:
        coeff, *_ = np.linalg.lstsq(design, gz, rcond=None)
    except np.linalg.LinAlgError:
        return None
    for _ in range(2):
        residual = gz - design @ coeff
        keep = residual <= np.percentile(residual, 65)
        if np.count_nonzero(keep) < 5:
            break
        try:
            coeff, *_ = np.linalg.lstsq(design[keep], gz[keep], rcond=None)
        except np.linalg.LinAlgError:
            break
    if not np.isfinite(coeff).all():
        return None
    if abs(coeff[0]) > 1.2 or abs(coeff[1]) > 1.2:
        return None
    return coeff


def estimate_local_ground(
    points: np.ndarray,
    max_range: float = 12.0,
    cell_size: float = 0.5,
    z_min: float = -12.0,
    min_support_cells: int = 16,
    support_points: int = 2,
    n_fill: int = 128,
) -> dict | None:
    """Build a local 2.5D ground envelope from the lidar cloud (robot frame).

    World-aligned ``cell_size`` grid over the ``max_range`` window
    (``z >= z_min``): the lowest return of every cell and the (x, y) where
    it sits (anchor), Jacobi fill of unsupported cells from their supported
    neighbours, median 3x3 smoothing, and central-difference gradients. Each
    cell then evaluates its surface as the local affine
    ``z = g + gx (x - mx) + gy (y - my)``, which is exact on any plane, so
    rolling terrain (mounds, dips, sustained slopes) is measured against the
    true local surface instead of a single 9 m plane.

    Returns ``None`` when fewer than ``min_support_cells`` cells hold at
    least ``support_points`` returns; the caller then keeps the plane path.
    """
    if points.size == 0:
        return None
    finite = np.isfinite(points).all(axis=1)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    d = np.hypot(x, y)
    m = finite & (d >= 0.05) & (d <= max_range) & (z >= z_min)
    x, y, z = x[m], y[m], z[m]
    if x.size < min_support_cells:
        return None
    x0 = float(np.floor(x.min() / cell_size) * cell_size)
    y0 = float(np.floor(y.min() / cell_size) * cell_size)
    nx = min(int(np.ceil((x.max() - x0) / cell_size)) + 1, 90)
    ny = min(int(np.ceil((y.max() - y0) / cell_size)) + 1, 90)
    ix = np.clip(((x - x0) / cell_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(((y - y0) / cell_size).astype(np.int64), 0, ny - 1)
    # Lowest return of every cell and the (x, y) where it sits (anchor).
    order = np.lexsort((z, iy * nx + ix))
    keys = (iy[order] * nx + ix[order]).astype(np.int64)
    uniq_cells, first = np.unique(keys, return_index=True)
    r = (uniq_cells // nx).astype(np.int64)
    c = (uniq_cells % nx).astype(np.int64)
    minidx = order[first]
    gmin = np.full((ny, nx), np.inf)
    gmin[r, c] = z[minidx]
    mx = np.zeros((ny, nx))
    my = np.zeros((ny, nx))
    mx[r, c] = x[minidx]
    my[r, c] = y[minidx]
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    support = cnt >= support_points
    n_support = int(support.sum())
    if n_support < min_support_cells:
        return None
    # Jacobi fill: unsupported cells take the average of their supported
    # neighbours, iterated until the fill has propagated across the window.
    filled = gmin.copy()
    for _ in range(n_fill):
        nb = np.pad(filled, 1, mode="edge")
        avg = (nb[1:-1, 2:] + nb[1:-1, :-2] + nb[2:, 1:-1] + nb[:-2, 1:-1]) / 4.0
        filled = np.where(support, gmin, avg)
    # Median 3x3 smoothing suppresses single-cell dips and spikes.
    w = np.lib.stride_tricks.sliding_window_view(
        np.pad(filled, 1, mode="edge"), (3, 3))
    filled = np.median(w, axis=(-2, -1))
    finite_cells = np.isfinite(filled)
    if finite_cells.any() and not finite_cells.all():
        filled = np.where(finite_cells, filled, filled[finite_cells].min())
    # Unsupported cells anchor at their centre.
    cx_c = x0 + (np.arange(nx) + 0.5) * cell_size
    cy_c = y0 + (np.arange(ny) + 0.5) * cell_size
    mx = np.where(support, mx, cx_c[None, :])
    my = np.where(support, my, cy_c[:, None])
    # Gradients (central differences, one-sided at borders).
    gx = np.zeros_like(filled)
    gy = np.zeros_like(filled)
    if nx > 2:
        gx[:, 1:-1] = (filled[:, 2:] - filled[:, :-2]) / (2.0 * cell_size)
    if nx > 1:
        gx[:, 0] = (filled[:, 1] - filled[:, 0]) / cell_size
        gx[:, -1] = (filled[:, -1] - filled[:, -2]) / cell_size
    if ny > 2:
        gy[1:-1, :] = (filled[2:, :] - filled[:-2, :]) / (2.0 * cell_size)
    if ny > 1:
        gy[0, :] = (filled[1, :] - filled[0, :]) / cell_size
        gy[-1, :] = (filled[-1, :] - filled[-2, :]) / cell_size
    return dict(x0=x0, y0=y0, nx=nx, ny=ny, cell=cell_size, g=filled,
                gmin=gmin, cnt=cnt, mx=mx, my=my, gx=gx, gy=gy,
                min_pts=support_points, n_support=n_support)


def local_ground_heights(
    points: np.ndarray,
    gnd: dict,
    surface_band: float = 0.30,
) -> np.ndarray:
    """Per-point height above the local ground envelope from
    :func:`estimate_local_ground`.

    A return within ``surface_band`` above the lowest return of its own
    supported cell is terrain surface (slope top / roughness): its height is
    reported relative to that cell's lowest return, so it stays below the
    ``min_height`` obstacle band. Isolated returns (sheep, maize, bales,
    posts, cliff faces) are reported at their true local height.
    """
    finite = np.isfinite(points).all(axis=1)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    cell = gnd["cell"]
    xs = np.where(finite, x, 0.0)
    ys = np.where(finite, y, 0.0)
    ix = np.clip(((xs - gnd["x0"]) / cell).astype(np.int64), 0, gnd["nx"] - 1)
    iy = np.clip(((ys - gnd["y0"]) / cell).astype(np.int64), 0, gnd["ny"] - 1)
    gz = (gnd["g"][iy, ix]
          + gnd["gx"][iy, ix] * (x - gnd["mx"][iy, ix])
          + gnd["gy"][iy, ix] * (y - gnd["my"][iy, ix]))
    h = np.where(finite, z - gz, 0.0)
    own_min = gnd["gmin"][iy, ix]
    supported = (gnd["cnt"][iy, ix] >= gnd["min_pts"]) & np.isfinite(own_min)
    surf = supported & finite & (z <= own_min + surface_band)
    return np.where(surf, z - own_min, h)


def plane_terrain_misfit(
    points: np.ndarray,
    plane_coeff: np.ndarray | None,
    ground_range: float = 9.0,
    cell_size: float = 0.5,
) -> float | None:
    """Median |residual| of the per-cell ground minima vs the fitted plane.

    Recomputes the same gated window the plane fit uses (``ground_range``,
    ``-1.5 < z < 2.0``) and measures, for every cell's lowest return, how far
    it sits from the plane. A small value means the terrain is locally
    planar (walls are isolated protrusions the residual trim already
    rejects); a large value means the surface rolls and the plane misfits.
    Returns ``None`` when the plane is missing or support is insufficient.
    """
    if points.size == 0 or plane_coeff is None:
        return None
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    d = np.hypot(x, y)
    m = (d >= 0.35) & (d <= ground_range) & (z > -1.5) & (z < 2.0)
    x, y, z = x[m], y[m], z[m]
    if x.size < 16:
        return None
    ix = np.floor(x / cell_size).astype(np.int64)
    iy = np.floor(y / cell_size).astype(np.int64)
    key = ix * 100000 + (iy + 50000)
    order = np.lexsort((z, key))
    _, first = np.unique(key[order], return_index=True)
    gmin = z[order[first]]
    resid = (plane_coeff[0] * x[order[first]]
              + plane_coeff[1] * y[order[first]]
              + plane_coeff[2] - gmin)
    return float(np.median(np.abs(resid)))


def plane_terrain_far_gate(
    points: np.ndarray,
    plane_coeff: np.ndarray | None,
    lo_range: float = 6.75,
    hi_range: float = 10.0,
    min_height: float = 0.30,
    cell_size: float = 0.5,
) -> tuple[float | None, int, bool]:
    """Far-band ground gate (candidate-only; see StartEscapeGuard).

    Same per-cell ground-minima machinery as ``plane_terrain_misfit``, but
    gated to the far band ``[lo_range, hi_range]`` instead of the whole
    9 m plane window.  Returns ``(far_median_abs_residual, phantom_cells,
    evaluable)`` where ``phantom_cells`` counts far-band cells whose lowest
    return stands more than ``min_height`` ABOVE the fitted plane (a
    blocking band / phantom wall the plane path would score as free
    terrain).  ``evaluable`` is False when the band has no support (the
    gate then treats the far band as unevaluable and fires).
    """
    if points.size == 0 or plane_coeff is None:
        return (None, 0, False)
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    d = np.hypot(x, y)
    m = (d >= lo_range) & (d <= hi_range) & (z > -1.5) & (z < 2.0)
    x, y, z = x[m], y[m], z[m]
    if x.size < 8:
        return (None, 0, False)
    ix = np.floor(x / cell_size).astype(np.int64)
    iy = np.floor(y / cell_size).astype(np.int64)
    key = ix * 100000 + (iy + 50000)
    order = np.lexsort((z, key))
    _, first = np.unique(key[order], return_index=True)
    gmin = z[order[first]]
    resid = (plane_coeff[0] * x[order[first]]
             + plane_coeff[1] * y[order[first]]
             + plane_coeff[2] - gmin)
    return (float(np.median(np.abs(resid))),
            int(np.count_nonzero(resid > min_height)), True)


def rows_visible(
    obstacles: np.ndarray,
    min_pts: int = 4,
    x_span_m: float = 2.5,
    dist_min_m: float = 1.0,
    dist_max_m: float = 4.5,
    lat_max_m: float = 2.0,
    sector_min_deg: float = 15.0,
    sector_max_deg: float = 100.0,
) -> int:
    """Bilateral maize-row evidence (candidate-only; see StartEscapeGuard).

    Each side sector (``sector_min..max`` deg, ``x > 0.1``) must hold a
    LINE of obstacle returns: at least ``min_pts`` points, all within
    ``[dist_min, dist_max]`` m and ``|y| <= lat_max``, whose x-span is at
    least ``x_span_m``.  The gantry posts fail the distance band; the 9 m
    plane's terrain phantoms sit beyond the band, so only a true bilateral
    row pair qualifies.  Returns 1 when both sides qualify, else 0.
    """
    if obstacles is None or obstacles.size == 0 or obstacles.shape[0] == 0:
        return 0
    x = obstacles[:, 0]
    y = obstacles[:, 1]
    d = np.hypot(x, y)
    base = ((x > 0.1) & (np.abs(y) <= lat_max_m)
            & (d >= dist_min_m) & (d <= dist_max_m))
    if not np.any(base):
        return 0
    ang = np.degrees(np.arctan2(y[base], x[base]))
    for side in (+1.0, -1.0):
        if side > 0.0:
            m = (ang >= sector_min_deg) & (ang <= sector_max_deg)
        else:
            m = (ang <= -sector_min_deg) & (ang >= -sector_max_deg)
        if np.count_nonzero(m) < min_pts:
            return 0
        if float(x[base][m].max() - x[base][m].min()) < x_span_m:
            return 0
    return 1


def extract_obstacles(
    points: np.ndarray,
    plane_coeff: np.ndarray | None,
    max_range: float = 12.0,
    min_height: float = 0.30,
    max_height: float = 3.0,
    ground_heights: np.ndarray | None = None,
    return_heights: bool = False,
) -> np.ndarray:
    """Return obstacle points (x, y) in the robot frame above local ground.

    ``ground_heights`` (per-point height above the local ground model) is
    used verbatim when given; otherwise the height is measured against the
    fitted plane, or against z = 0 when no plane was fitted. With
    ``return_heights`` the per-point height is returned alongside the
    (x, y) points (through-crawl classifier input); the default keeps the
    historical single-array return.
    """
    if points.size == 0:
        if return_heights:
            return np.empty((0, 2)), np.empty(0)
        return np.empty((0, 2))
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    dist = np.hypot(x, y)
    if ground_heights is not None:
        height = ground_heights
    elif plane_coeff is None:
        height = z
    else:
        height = z - (plane_coeff[0] * x + plane_coeff[1] * y + plane_coeff[2])
    mask = (
        (dist >= 0.25)
        & (dist <= max_range)
        & (height >= min_height)
        & (height <= max_height)
    )
    if not np.any(mask):
        if return_heights:
            return np.empty((0, 2)), np.empty(0)
        return np.empty((0, 2))
    if return_heights:
        return np.column_stack((x[mask], y[mask])), height[mask]
    return np.column_stack((x[mask], y[mask]))


def corridor_headings(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> np.ndarray:
    """Discrete heading grid in radians."""
    n = int(round(2.0 * params.max_heading_deg / params.heading_step_deg))
    angles = np.linspace(
        -math.radians(params.max_heading_deg),
        math.radians(params.max_heading_deg),
        n + 1,
        dtype=np.float64,
    )
    return angles


def heading_clearances(
    obstacles: np.ndarray,
    headings: np.ndarray,
    params: ControllerParams,
) -> np.ndarray:
    """Nearest corridor-blocking distance for each candidate heading."""
    max_range = params.max_range
    if obstacles.size == 0:
        return np.full(headings.shape, max_range, dtype=np.float64)
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    cos_h = np.cos(headings)[:, None]
    sin_h = np.sin(headings)[:, None]
    along = cos_h * ox[None, :] + sin_h * oy[None, :]
    lateral = np.abs(-sin_h * ox[None, :] + cos_h * oy[None, :])
    blocked = (along > 0.05) & (lateral <= params.path_half_width)
    masked = np.where(blocked, along, max_range)
    clear = masked.min(axis=1)
    return np.minimum(clear, max_range)


def side_distances(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> tuple[float, float]:
    """Nearest obstacle distances in left/right side sectors of the robot."""
    if obstacles.size == 0:
        return params.max_range, params.max_range
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    dist = np.hypot(ox, oy)
    ang = np.degrees(np.arctan2(oy, ox))
    forward = (ox > 0.10) & (np.abs(ang) <= params.side_fov_deg)
    left_mask = forward & (ang >= params.side_angle_deg)
    right_mask = forward & (ang <= -params.side_angle_deg)
    left = float(dist[left_mask].min()) if np.any(left_mask) else params.max_range
    right = float(dist[right_mask].min()) if np.any(right_mask) else params.max_range
    return left, right


def plan_corridor_arcs(
    obstacles: np.ndarray,
    params: ControllerParams,
    clearance_radius_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score constant-curvature forward arcs by collision-free travel.

    Returns ``(curvatures, free_lengths, scores)``. Obstacle points are
    rasterised and inflated by the robot clearance radius; each candidate arc
    is followed from the robot origin until it first enters an inflated cell.
    The arc that stays free longest (with a small preference for straighter
    curvatures and for bending away from the nearer side) is the corridor
    direction to follow.

    ``clearance_radius_m`` (default None: the bit-exact base radius
    ``path_half_width + plan_margin_m``) overrides the inflation radius; the
    through-crawl supervisor evaluates the same arc candidates with the
    smaller candidates from its config sweep.
    """
    p = params
    cell = p.plan_cell_m
    x_min = -1.0
    y_lim = 8.0
    x_max = p.plan_range_m + 1.0
    nx = int(math.ceil((x_max - x_min) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    occ = np.zeros((nx, ny), dtype=bool)
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    ix = np.floor((ox - x_min) / cell).astype(np.int64)
    iy = np.floor((oy + y_lim) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    occ[ix[ok], iy[ok]] = True

    radius = (clearance_radius_m if clearance_radius_m is not None
              else p.path_half_width + p.plan_margin_m)
    rc = int(math.ceil(radius / cell))
    limit = (radius / cell) ** 2 + 1e-9
    inflated = np.zeros_like(occ)
    for dx in range(-rc, rc + 1):
        for dy in range(-rc, rc + 1):
            if dx * dx + dy * dy > limit:
                continue
            xs0 = max(0, -dx)
            xs1 = min(nx, nx - dx)
            ys0 = max(0, -dy)
            ys1 = min(ny, ny - dy)
            if xs0 < xs1 and ys0 < ys1:
                inflated[xs0 + dx:xs1 + dx, ys0 + dy:ys1 + dy] |= \
                    occ[xs0:xs1, ys0:ys1]

    curvatures = np.arange(
        -p.plan_k_max, p.plan_k_max + 1e-9, p.plan_k_step)
    steps = np.arange(p.plan_first_m, p.plan_range_m + 1e-9, p.plan_step_m)
    kk = curvatures[:, None]
    angle = kk * steps[None, :]
    flat = np.abs(kk) < 1e-6
    safe_k = np.where(flat, 1.0, kk)
    xs = np.where(flat, steps[None, :], np.sin(angle) / safe_k)
    ys = np.where(flat, 0.0, (1.0 - np.cos(angle)) / safe_k)
    gx = np.floor((xs - x_min) / cell).astype(np.int64)
    gy = np.floor((ys + y_lim) / cell).astype(np.int64)
    inside = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    gx = np.clip(gx, 0, nx - 1)
    gy = np.clip(gy, 0, ny - 1)
    hit = inflated[gx, gy] & inside
    free = np.where(
        hit.any(axis=1), steps[np.argmax(hit, axis=1)], steps[-1])

    # Lateral centering reward at lookahead checkpoints: an arc that follows
    # the corridor centre keeps similar clearance to left and right obstacles,
    # while a drifting arc approaches one side and loses its weaker margin.
    balance = np.zeros(curvatures.shape, dtype=np.float64)
    check_fracs = (0.3, 0.5, 0.7)
    search_cells = int(round(3.5 / cell))
    for frac in check_fracs:
        j = int(round(
            (frac * p.plan_range_m - p.plan_first_m) / p.plan_step_m))
        j = min(max(j, 0), len(steps) - 1)
        cx = xs[:, j]
        cy = ys[:, j]
        theta = kk[:, 0] * steps[j]
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        dl_cells = np.full(curvatures.shape, search_cells + 1, dtype=np.int64)
        dr_cells = np.full(curvatures.shape, search_cells + 1, dtype=np.int64)
        for t in range(1, search_cells + 1):
            off = t * cell
            lx = cx - off * sin_t
            ly = cy + off * cos_t
            gx_l = np.floor((lx - x_min) / cell).astype(np.int64)
            gy_l = np.floor((ly + y_lim) / cell).astype(np.int64)
            in_l = (gx_l >= 0) & (gx_l < nx) & (gy_l >= 0) & (gy_l < ny)
            hl = inflated[np.clip(gx_l, 0, nx - 1), np.clip(gy_l, 0, ny - 1)] \
                & in_l
            dl_cells = np.where(hl & (dl_cells > search_cells), t, dl_cells)
            rx = cx + off * sin_t
            ry = cy - off * cos_t
            gx_r = np.floor((rx - x_min) / cell).astype(np.int64)
            gy_r = np.floor((ry + y_lim) / cell).astype(np.int64)
            in_r = (gx_r >= 0) & (gx_r < nx) & (gy_r >= 0) & (gy_r < ny)
            hr = inflated[np.clip(gx_r, 0, nx - 1), np.clip(gy_r, 0, ny - 1)] \
                & in_r
            dr_cells = np.where(hr & (dr_cells > search_cells), t, dr_cells)
        dl = np.where(dl_cells > search_cells, search_cells * cell,
                      dl_cells * cell)
        dr = np.where(dr_cells > search_cells, search_cells * cell,
                      dr_cells * cell)
        # Only reward centering when BOTH side probes hit obstacles. If one
        # side is open (e.g. a gap in the maize row), leave the balance term
        # neutral; otherwise turning away from the single wall would lure the
        # robot through the row gap and off the track.
        both_bounded = (dl_cells <= search_cells) & (dr_cells <= search_cells)
        side_term = np.minimum(dl, dr) - 0.5 * np.abs(dl - dr)
        balance += np.where(both_bounded, side_term, 0.0)
    balance /= len(check_fracs)

    scores = (
        free
        - p.plan_curvature_penalty * np.abs(curvatures)
        + p.plan_balance_weight * balance
    )
    return curvatures, free, scores


class ControllerCore:
    """Stateful pure controller: feed sensor snapshots, get commands."""

    def __init__(
        self,
        mount: LidarMount | None = None,
        params: ControllerParams | None = None,
        start_escape_guard: StartEscapeGuard | None = None,
        hold_short_enable: bool = False,
        crawl_enable: bool = False,
        stillstand_config: "object | None" = None,
    ):
        self.mount = mount or LidarMount()
        self.params = params or ControllerParams()
        self.ground_coeff: np.ndarray | None = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
        # Planner's free distance along the chosen corridor arc this frame
        # (inf until the first planner run); read by the sheep-release gate
        # (see sheep_release_free).
        self.last_free = float("inf")
        self.last_update_time: float | None = None
        self.good_ground_streak = 0
        self.local_ground_cells = 0
        self.last_debug: dict = {}
        self._sheep_streak = 0
        self._sheep_waiting = False
        self._sheep_wait_start: float | None = None
        self._sheep_clear_start: float | None = None
        self._sheep_noticed = 0
        self._sheep_cooldown_until = 0.0
        self._zero_since: float | None = None
        self._recovery_until: float | None = None
        self._recovery_hold_until: float | None = None
        self._recovery_hold_done = False
        self._recovery_cooldown_until = 0.0
        self._recovery_count = 0
        self._pos_hist: list[tuple[float, float, float]] = []
        self._yaw_hist: list[tuple[float, float, float, float]] = []
        self._rb_streak = 0
        self._escape_until: float | None = None
        self._escape_omega = 0.0
        self._escape_count = 0
        # Stillstand P1 short hold + re-arm invariant: default OFF,
        # constructor-only flag (no ControllerParams field; the
        # characterization structure gate pins the dataclass asdict). When
        # on, a hold without sheep suspicion lasts
        # ``recovery_hold_time_early`` regardless of path distance, and a
        # cancelled or expired hold re-arms only after odom progress from
        # its anchor (``_hold_spot``) -- otherwise the reverse attempt
        # takes over immediately (additive ``hra`` debug).
        self._hold_short_enable = bool(hold_short_enable)
        self._hold_spot: tuple[float, float] | None = None
        self.start_escape_guard = start_escape_guard
        # Start-escape guard state (candidate-only; inert when the guard
        # switch is off -> bit-identical baseline).
        self._seg_confirmed: tuple[float, float, float] | None = None
        self._seg_rowok = 0
        self._seg_lost = False
        self._seg_lost_streak = 0
        self._seg_reverse_ok = False
        self._seg_reverse_v = 0.0
        self._seg_reverse_until: float | None = None
        self._seg_reacquire_until: float | None = None
        self._seg_halt = False
        # 48-series: the halt is time-limited (_seg_halt_since = entry
        # time) and the guard is a start-region guard (_seg_start_done
        # latches once the corridor was stably tracked; see
        # behavior._start_escape_guard_step).
        self._seg_halt_since: float | None = None
        # 48-series v2 / review F1: cumulative rowok time for the
        # flicker-tolerant start latch (see
        # behavior._start_escape_guard_step).
        self._seg_rowok_time: float = 0.0
        self._seg_rowok_last_t: float | None = None
        self._seg_start_done = False
        self._gg = 0
        # Inert trace hook (see behavior.behavior_step): None on NO_CLOUD
        # frames, else the frame's (entry, issuing) regime pair.
        self.last_behavior_path = None
        self._ss_rev_start: tuple[float, tuple[float, float]] | None = None
        # Through-crawl (Hebel 2, SWE-Plan A3-A5 + trigger fix): default
        # OFF, constructor-only flag (no ControllerParams field; the
        # characterization structure gate pins the dataclass asdict).
        # Once 8 s of gate-open odometry show net displacement below
        # max_crawl_m (2 m) with a closed corridor, the supervisor
        # crawls slowly along the best forward arc (smaller clearance
        # radius sweep, else lowest band-density arc); the stall gate
        # and the command override live in behavior (additive cw* debug).
        self._crawl_enable = bool(crawl_enable)
        self._still_config = None
        self._still_sup = None
        if self._crawl_enable:
            import stillstand_crawl

            self._still_config = (
                stillstand_config or stillstand_crawl.StillstandConfig())

            def _still_plan(obstacles, heights, clearance_radius_m):
                # Contract: (obstacles, heights, radius) -> (curvatures,
                # free) arrays over the planner's curvature candidates at
                # the given clearance radius. The heights stay on the
                # supervisor side (band / forbidden-arc logic).
                arc = plan_corridor_arcs(
                    obstacles, self.params,
                    clearance_radius_m=clearance_radius_m)
                return arc[0], arc[1]

            self._still_sup = stillstand_crawl.StillstandSupervisor(
                config=self._still_config, plan=_still_plan,
                max_speed=self.params.max_speed,
                max_turn_rate=self.params.max_turn_rate,
                k_outer_wheel=self.params.k_outer_wheel)

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
        self.last_free = float("inf")
        self.last_update_time = None
        self.good_ground_streak = 0
        self.local_ground_cells = 0
        self.last_debug = {}
        self._sheep_streak = 0
        self._sheep_waiting = False
        self._sheep_wait_start = None
        self._sheep_clear_start = None
        self._sheep_noticed = 0
        self._sheep_cooldown_until = 0.0
        self._zero_since = None
        self._recovery_until = None
        self._recovery_hold_until = None
        self._recovery_hold_done = False
        self._recovery_cooldown_until = 0.0
        self._recovery_count = 0
        self._pos_hist = []
        self._yaw_hist = []
        self._rb_streak = 0
        self._escape_until = None
        self._escape_omega = 0.0
        self._escape_count = 0
        self._hold_spot = None
        self._seg_confirmed = None
        self._seg_rowok = 0
        self._seg_lost = False
        self._seg_lost_streak = 0
        self._seg_reverse_ok = False
        self._seg_reverse_v = 0.0
        self._seg_reverse_until = None
        self._seg_reacquire_until = None
        self._seg_halt = False
        self._seg_halt_since = None
        self._seg_rowok_time = 0.0
        self._seg_rowok_last_t = None
        self._seg_start_done = False
        self._gg = 0
        self.last_behavior_path = None
        self._ss_rev_start = None
        if self._still_sup is not None:
            self._still_sup.reset()

    def _rear_clearance(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._rear_clearance(self, obstacles, p)

    def _reverse_budget(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._reverse_budget(self, obstacles, p)

    def _multi_scale_orbit(self, now: float) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._multi_scale_orbit(self, now)

    def _maybe_start_escape(
        self, obstacles: np.ndarray, now: float, p: ControllerParams
    ) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._maybe_start_escape(self, obstacles, now, p)

    def process(
        self,
        sensor_points: np.ndarray,
        now: float,
        pose: np.ndarray | None = None,
        path_distance: float = 0.0,
    ) -> tuple[float, float]:
        """Process one lidar frame and return (linear_x, angular_z).

        ``pose`` is planar odometry ``[x, y, yaw]`` and ``path_distance`` is
        the accumulated odometry distance (both optional, used only for the
        sheep hold/wait safety rule and anti-trap; no ground truth is used).
        """
        p = self.params
        self.last_update_time = now
        pose_xy: tuple[float, float] | None = None
        pose_yaw: float | None = None
        if pose is not None and len(pose) >= 2:
            pose_xy = (float(pose[0]), float(pose[1]))
            if len(pose) >= 3:
                pose_yaw = float(pose[2])
        if sensor_points is None or sensor_points.size == 0:
            if self._still_sup is not None:
                self._still_sup.reset()
            return self._fallback(now)

        robot_pts = transform_lidar_points(sensor_points, self.mount)
        if robot_pts.size == 0:
            if self._still_sup is not None:
                self._still_sup.reset()
            return self._fallback(now)

        coeff = estimate_ground_plane(
            robot_pts,
            ground_range=p.ground_range,
            cell_size=p.ground_cell_size,
        )
        if coeff is not None:
            self.ground_coeff = coeff
            self.good_ground_streak = min(self.good_ground_streak + 1, 10)
        elif self.ground_coeff is not None and self.good_ground_streak >= 2:
            # Keep the previous local plane for a short time through occlusions.
            pass
        else:
            self.ground_coeff = None

        # Local 2.5D ground model (per-cell min-z envelope): the height
        # reference on hilly terrain. The plane path (bit-identical to the
        # single-plane behaviour) stays in force while the local cell
        # minima agree with the fitted plane within
        # ``local_ground_planar_tol``; when the surface rolls and the plane
        # misfits, the local envelope takes over. If the cloud lacks ground
        # support (see estimate_local_ground) the plane path stays in force.
        ground_heights = None
        gnd = None
        g = self.start_escape_guard
        gg = 0
        if p.local_ground_enable:
            if coeff is None:
                use_local = True
            else:
                misfit = plane_terrain_misfit(
                    robot_pts, coeff,
                    ground_range=p.ground_range,
                    cell_size=p.ground_cell_size,
                )
                use_local = (misfit is None
                              or misfit > p.local_ground_planar_tol)
            # Candidate-only far-field ground gate (START REGION ONLY):
            # the 9 m median above can pass while a blocking band beyond
            # it (start terrain) stands > min_height above the plane and
            # is scored as a free phantom floor by the corridor planner.
            # When the far band misfits the plane, has phantom cells, or
            # is unevaluable, the local envelope is authorised to take
            # over (the plane stays the fallback when the local model
            # lacks support).  Same condition as the start guard: once
            # _seg_start_done latches (stably tracked corridor), the far
            # gate is skipped - ground-model selection is exactly the
            # baseline misfit trigger again (gg reports 0, mr the
            # baseline local-model state; see test 10).
            if g is not None and not self._seg_start_done:
                if coeff is None:
                    far_med, far_ph, far_ok = (None, 0, False)
                else:
                    far_med, far_ph, far_ok = plane_terrain_far_gate(
                        robot_pts, coeff,
                        lo_range=g.far_gate_lo_factor * p.ground_range,
                        hi_range=g.far_gate_hi_m,
                        min_height=p.min_height,
                        cell_size=p.ground_cell_size,
                    )
                if (far_med is not None
                        and far_med > p.local_ground_planar_tol) \
                        or far_ph >= g.far_gate_phantom_min_cells \
                        or not far_ok:
                    gg = 1
                    if coeff is not None:
                        use_local = True
            if use_local:
                gnd = estimate_local_ground(
                    robot_pts,
                    max_range=p.local_ground_range,
                    cell_size=p.local_ground_cell,
                    z_min=p.local_ground_z_min,
                    min_support_cells=p.local_ground_min_support_cells,
                    support_points=p.local_ground_support_points,
                    n_fill=p.local_ground_fill_iters,
                )
                if gnd is not None:
                    ground_heights = local_ground_heights(
                        robot_pts, gnd, p.local_ground_surface_band)
        self.local_ground_cells = (
            int(gnd["n_support"]) if gnd is not None else 0)

        if self._crawl_enable:
            obstacles, obs_heights = extract_obstacles(
                robot_pts,
                self.ground_coeff,
                max_range=p.max_range,
                min_height=p.min_height,
                max_height=p.max_height,
                ground_heights=ground_heights,
                return_heights=True,
            )
        else:
            obstacles = extract_obstacles(
                robot_pts,
                self.ground_coeff,
                max_range=p.max_range,
                min_height=p.min_height,
                max_height=p.max_height,
                ground_heights=ground_heights,
            )
            obs_heights = None
        if g is not None:
            # Candidate-only: bilateral row evidence drives the confirmed
            # corridor pose (rowok frames only; phantoms never overwrite).
            # Keeps computing after _seg_start_done (no behaviour effect
            # there - the guard is disarmed); rowok stays live in the log.
            self._seg_rowok = rows_visible(
                obstacles,
                min_pts=g.rowok_min_pts,
                x_span_m=g.rowok_x_span_m,
                dist_min_m=g.rowok_dist_min_m,
                dist_max_m=g.rowok_dist_max_m,
                lat_max_m=g.rowok_lat_max_m,
                sector_min_deg=g.rowok_sector_min_deg,
                sector_max_deg=g.rowok_sector_max_deg,
            )
            if self._seg_rowok and pose_xy is not None \
                    and pose_yaw is not None:
                self._seg_confirmed = (
                    float(pose_xy[0]), float(pose_xy[1]), float(pose_yaw))
        command = self._command_from_obstacles(
            obstacles, now, path_distance=path_distance)
        # Keep the local-model telemetry across the planner's debug rebuild.
        self.last_debug["lgs"] = self.local_ground_cells
        if g is not None:
            # After _seg_start_done the far gate is skipped, so gg stays
            # 0 (baseline-equivalent) and mr reports the baseline
            # local-model state (misfit-only trigger).  sd exposes the
            # start latch (0/1) in the 1-Hz log (review F3).
            self._gg = gg
            self.last_debug["gg"] = gg
            self.last_debug["mr"] = 1 if ground_heights is not None else 0
            self.last_debug["sd"] = int(self._seg_start_done)
        # Behaviour layer (sheep wait, spin escape, hold/reverse recovery,
        # orbit/stuck detection): bit-exact extraction into behavior.py;
        # it also sets the inert c.last_behavior_path trace hook.
        return behavior.behavior_step(
            self, command, obstacles, robot_pts, ground_heights,
            now, pose_xy, pose_yaw, path_distance,
            obs_heights=obs_heights)

    def _find_sheep_clusters(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        ground_heights: np.ndarray | None = None,
    ) -> list[dict]:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._find_sheep_clusters(
            self, robot_pts, plane, ground_heights)

    def _update_sheep_wait(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        now: float,
        path_distance: float,
        ground_heights: np.ndarray | None = None,
    ) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._update_sheep_wait(
            self, robot_pts, plane, now, path_distance,
            ground_heights=ground_heights)

    def _fallback(self, now: float) -> tuple[float, float]:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._fallback(self, now)

    def _start_gate_active(
        self, path_distance: float, straight_free: float
    ) -> int:
        """Candidate-only start/corridor gate (0/1).  Active while no
        corridor pose is confirmed yet, the robot is still inside the start
        window, no bilateral rows are visible, and the straight corridor
        ahead is still free -- i.e. exactly the situation where an
        extreme-curvature escape arc (phantom-wall driven) would steer the
        robot off the track.  Returns 0 when the guard switch is off, and
        also once ``_seg_start_done`` latches (start-region gate, same
        condition as the far ground gate)."""
        g = self.start_escape_guard
        if g is None:
            return 0
        return int(self._seg_confirmed is None
                   and not self._seg_start_done
                   and path_distance < g.start_gate_max_dist_m
                   and not self._seg_rowok
                   and straight_free >= g.start_gate_free_straight_min_m)

    def _command_from_obstacles(
        self, obstacles: np.ndarray, now: float,
        path_distance: float = 0.0,
    ) -> tuple[float, float]:
        p = self.params
        g = self.start_escape_guard
        if obstacles.size == 0 or obstacles.shape[0] == 0:
            # Open space (e.g. start/finish clear zone): keep heading and drive.
            self.prev_kappa *= 0.6
            self.filtered_omega = 0.0
            self.last_command = (float(p.max_speed), 0.0)
            self.last_free = float(p.plan_range_m)
            self.last_debug = {
                "n": 0, "g": float(self.ground_coeff[2]) if self.ground_coeff is not None else None,
                "gs": self.good_ground_streak, "k": 0.0, "free": round(p.plan_range_m, 2),
                "v": round(float(p.max_speed), 2), "w": 0.0,
            }
            if g is not None:
                # k = 0 already satisfies the gate's |k| bound; sg only
                # reports that the gate conditions hold.
                self.last_debug["sg"] = self._start_gate_active(
                    path_distance, p.plan_range_m)
                self.last_debug["rowok"] = int(self._seg_rowok)
                self.last_debug["cb"] = 0
            return self.last_command

        curvatures, free, scores = plan_corridor_arcs(obstacles, p)
        best_idx = int(np.argmax(scores))
        # Candidate-only start gate: after the FULL scoring (baseline debug
        # values computed unchanged), suppress extreme escape arcs by
        # re-argmaxing over |k| <= start_gate_max_curv only.
        sg = self._start_gate_active(
            path_distance, float(free[len(curvatures) // 2]))
        if sg:
            mask = np.abs(curvatures) <= g.start_gate_max_curv
            if mask.any():
                best_idx = int(np.argmax(np.where(mask, scores, -np.inf)))
        best_kappa = float(curvatures[best_idx])
        best_free = float(free[best_idx])
        self.last_free = best_free

        blend = p.steering_filter if p.steering_filter > 0.0 else 1.0
        blend = min(max(float(blend), 0.0), 1.0)
        kappa = blend * best_kappa + (1.0 - blend) * self.prev_kappa
        kappa = float(np.clip(kappa, -p.plan_k_max, p.plan_k_max))

        # Longitudinal speed from free travel along the chosen corridor arc.
        if best_free <= p.stop_distance:
            v_clear = 0.0
        elif best_free >= p.slow_distance:
            v_clear = p.max_speed
        else:
            frac = (best_free - p.stop_distance) / (p.slow_distance - p.stop_distance)
            v_clear = p.max_speed * frac

        left, right = side_distances(obstacles, p)
        self.last_debug = {
            "n": int(obstacles.shape[0]),
            "g": round(float(self.ground_coeff[2]), 3) if self.ground_coeff is not None else None,
            "gs": self.good_ground_streak,
            "L": round(left, 2), "R": round(right, 2),
            "k": round(best_kappa, 3), "kc": round(kappa, 3),
            "bk": round(math.degrees(best_kappa * p.lookahead_m), 1),
            "free": round(best_free, 2),
        }
        if g is not None:
            self.last_debug["sg"] = sg
            self.last_debug["rowok"] = int(self._seg_rowok)
            self.last_debug["cb"] = 0

        if v_clear <= 0.05:
            self.prev_kappa = kappa
            self.filtered_omega = 0.0
            self.last_command = (0.0, 0.0)
            self.last_debug["v"] = 0.0
            self.last_debug["w"] = 0.0
            return self.last_command

        # Curvature-matched steering (pure-pursuit equivalent): w = k * v.
        omega_target = float(np.clip(
            kappa * v_clear, -p.max_turn_rate, p.max_turn_rate))
        # Respect the outer-wheel clamp: v + k*|omega| <= max_speed.
        v_cap = p.max_speed - p.k_outer_wheel * abs(omega_target)
        v = float(min(v_clear, max(0.0, v_cap)))
        omega = float(np.clip(kappa * v, -p.max_turn_rate, p.max_turn_rate))
        self.prev_kappa = kappa
        self.filtered_omega = omega
        self.last_debug["v"] = round(v, 2)
        self.last_debug["w"] = round(omega, 2)
        self.last_command = (v, omega)
        return self.last_command
