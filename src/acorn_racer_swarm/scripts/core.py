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
    sheep_trigger_y: float = 0.65
    sheep_close_y: float = 1.35
    sheep_confirm_frames: int = 2
    sheep_min_x: float = 1.2
    sheep_clear_time: float = 0.6
    sheep_min_hold: float = 0.0
    sheep_wait_timeout: float = 15.0
    sheep_trigger_cooldown: float = 8.0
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


def extract_obstacles(
    points: np.ndarray,
    plane_coeff: np.ndarray | None,
    max_range: float = 12.0,
    min_height: float = 0.30,
    max_height: float = 3.0,
    ground_heights: np.ndarray | None = None,
) -> np.ndarray:
    """Return obstacle points (x, y) in the robot frame above local ground.

    ``ground_heights`` (per-point height above the local ground model) is
    used verbatim when given; otherwise the height is measured against the
    fitted plane, or against z = 0 when no plane was fitted.
    """
    if points.size == 0:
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
        return np.empty((0, 2))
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


def rotational_clearances(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> tuple[float, float]:
    """Nearest obstacle distance on the full left/right in-place spin sectors.

    Each side spans ``side_angle_deg``..180 deg (rear included) without the
    ``x > 0.10`` forward gate of :func:`side_distances`: the bounded spin
    sweeps its nose through the 101-180 deg rear sector, so an obstacle at
    e.g. 105 deg / 1 m must influence the sweep-side choice. The
    direct-rear corridor (x <= -0.08, |y| <= rear half width) is common to
    both sweep directions -- it is exactly what the rear reverse check
    handles -- and is excluded from both minima so a rear wall does not bias
    the choice.
    """
    if obstacles.size == 0:
        return params.max_range, params.max_range
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    dist = np.hypot(ox, oy)
    ang = np.degrees(np.arctan2(oy, ox))
    rear_band = (ox <= -0.08) & (np.abs(oy) <= params.recovery_rear_half_width_m)
    left_mask = (ang >= params.side_angle_deg) & ~rear_band
    right_mask = (ang <= -params.side_angle_deg) & ~rear_band
    left = float(dist[left_mask].min()) if np.any(left_mask) else params.max_range
    right = float(dist[right_mask].min()) if np.any(right_mask) else params.max_range
    return left, right


def plan_corridor_arcs(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score constant-curvature forward arcs by collision-free travel.

    Returns ``(curvatures, free_lengths, scores)``. Obstacle points are
    rasterised and inflated by the robot clearance radius; each candidate arc
    is followed from the robot origin until it first enters an inflated cell.
    The arc that stays free longest (with a small preference for straighter
    curvatures and for bending away from the nearer side) is the corridor
    direction to follow.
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

    radius = p.path_half_width + p.plan_margin_m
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
    ):
        self.mount = mount or LidarMount()
        self.params = params or ControllerParams()
        self.ground_coeff: np.ndarray | None = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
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

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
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

    def _rear_clearance(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        """Nearest lidar obstacle distance straight behind in the body band."""
        if not p.recovery_rear_check or obstacles.size == 0:
            return float("inf")
        if obstacles.ndim != 2 or obstacles.shape[1] < 2:
            return float("inf")
        x = obstacles[:, 0]
        y = obstacles[:, 1]
        limit = (p.recovery_reverse_speed * p.recovery_reverse_time
                 + p.recovery_rear_extent_m + p.recovery_rear_margin_m)
        mask = ((x >= -limit) & (x <= -0.08)
                & (np.abs(y) <= p.recovery_rear_half_width_m))
        if not np.any(mask):
            return float("inf")
        return float(np.min(-x[mask]))

    def _reverse_budget(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        """Safe reverse duration before a seen rear obstacle or full 1.4 s."""
        if not p.recovery_rear_check:
            return p.recovery_reverse_time
        clearance = self._rear_clearance(obstacles, p)
        if not math.isfinite(clearance):
            return p.recovery_reverse_time
        self.last_debug["rc"] = round(clearance, 2)
        allowed = clearance - p.recovery_rear_extent_m - p.recovery_rear_margin_m
        if allowed < p.recovery_rear_min_move_m:
            return 0.0
        return min(p.recovery_reverse_time, allowed / p.recovery_reverse_speed)

    def _multi_scale_orbit(self, now: float) -> bool:
        """Full-speed orbit test on an odometry yaw window (~6 s).

        Catches circles with radius ~1.2-4.0 m that the 3 s chord test misses:
        the yaw must sweep >= ~2.4 rad without flipping direction, the implied
        radius must lie in the band, and endpoint chord must match a circular
        arc of the same sweep. Odom only; no ground truth is used.
        """
        p = self.params
        h = self._yaw_hist
        while h and now - h[0][0] > p.recovery_orbit_yaw_window:
            h.pop(0)
        if len(h) < 3:
            return False
        t0, _yaw0, x0, y0 = h[0]
        span = now - t0
        if span < p.recovery_orbit_yaw_window - 0.15:
            return False
        incs: list[float] = []
        arc = 0.0
        for i in range(1, len(h)):
            d = h[i][1] - h[i - 1][1]
            incs.append(d - 2.0 * math.pi * math.floor(d / (2.0 * math.pi) + 0.5))
            arc += math.hypot(h[i][2] - h[i - 1][2], h[i][3] - h[i - 1][3])
        dyaw = math.fsum(incs)
        if abs(dyaw) < p.recovery_orbit_yaw_min:
            return False
        for d in incs:
            if d * dyaw < -0.02:
                return False
        if arc < p.recovery_orbit_yaw_min_speed * span:
            return False
        phi = abs(dyaw) / (len(h) - 1)
        radius = arc / abs(dyaw)
        if phi > 1e-6:
            radius /= 2.0 * math.sin(phi / 2.0) / phi
        if not (p.recovery_orbit_yaw_min_radius - 1e-9
                <= radius <= p.recovery_orbit_yaw_max_radius + 1e-9):
            return False
        expected_chord = arc * 2.0 * abs(math.sin(dyaw / 2.0)) / abs(dyaw)
        chord = math.hypot(h[-1][2] - x0, h[-1][3] - y0)
        return abs(chord - expected_chord) <= p.recovery_orbit_yaw_chord_tol * arc

    def _maybe_start_escape(
        self, obstacles: np.ndarray, now: float, p: ControllerParams
    ) -> bool:
        """Count one aborted front+rear block cycle; spin toward the freer side.

        After ``p.escape_after_rb`` consecutive blocked holds whose reverse was
        aborted by the rear lidar check, command a bounded in-place spin
        (zero linear, angular toward the side with the larger clearance) for
        ``p.escape_spin_time`` seconds. The sweep side is chosen from the full
        15-180 deg side sectors (:func:`rotational_clearances`), so rear-sector
        obstacles at 101-180 deg count instead of being ignored. After
        ``p.escape_max_repeats`` consecutive spins (a true hard deadlock where
        no orientation wins) the direction alternates every cycle instead of
        repeating the identical freer-side spin forever. Odometry histories
        and heading memory are cleared so the retry starts clean. Returns True
        when an escape was started; the caller must command
        ``(0.0, self._escape_omega)``.
        """
        self._rb_streak += 1
        if not (p.escape_enable and self._rb_streak >= p.escape_after_rb):
            return False
        left, right = rotational_clearances(obstacles, p)
        if self._escape_count >= p.escape_max_repeats:
            # True hard deadlock: no orientation keeps winning, so alternate
            # the spin direction every cycle instead of chasing the same
            # freer side forever.
            omega = (p.escape_spin_rate
                     if (self._escape_count & 1) == 0
                     else -p.escape_spin_rate)
        else:
            diff = left - right
            if diff > 1e-6:
                omega = p.escape_spin_rate        # more room left: spin left
            elif diff < -1e-6:
                omega = -p.escape_spin_rate       # more room right: spin right
            else:
                # Symmetric dead end: alternate the spin direction so we
                # never repeat an identical spin forever.
                omega = (p.escape_spin_rate
                         if (self._escape_count & 1) == 0
                         else -p.escape_spin_rate)
        self._escape_count += 1
        self._escape_omega = float(np.clip(
            omega, -p.max_turn_rate, p.max_turn_rate))
        self._escape_until = now + p.escape_spin_time
        self._zero_since = None
        self._recovery_hold_until = None
        self._recovery_hold_done = False
        self._recovery_cooldown_until = self._escape_until + p.recovery_cooldown
        self._pos_hist.clear()
        self._yaw_hist.clear()
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        return True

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
            return self._fallback(now)

        robot_pts = transform_lidar_points(sensor_points, self.mount)
        if robot_pts.size == 0:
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

        obstacles = extract_obstacles(
            robot_pts,
            self.ground_coeff,
            max_range=p.max_range,
            min_height=p.min_height,
            max_height=p.max_height,
            ground_heights=ground_heights,
        )
        command = self._command_from_obstacles(obstacles, now)
        # Keep the local-model telemetry across the planner's debug rebuild.
        self.last_debug["lgs"] = self.local_ground_cells
        if p.sheep_wait_enable and self._update_sheep_wait(
            robot_pts, self.ground_coeff, now, float(path_distance),
            ground_heights=ground_heights
        ):
            # A crossing sheep blocks the corridor: wait until the body clears
            # the lane (or timeout); keep heading memory so we can resume.
            self.last_command = (0.0, 0.0)
            self.last_debug["shw"] = 1
            self._zero_since = None
            # The stop is for a crossing body, not a front+rear dead end:
            # drop the aborted-reverse streak so it cannot survive the wait
            # and trigger the spin escape one cycle early on resume.
            self._rb_streak = 0
            self.last_debug["rec"] = 0
            return self.last_command
        self.last_debug.setdefault("shw", 0)
        if p.recovery_enable:
            # Bounded in-place spin escape (see _maybe_start_escape). While
            # the spin window is active hold the spin command unless the
            # planner just found a forward gap this frame (planner-gated
            # abort); afterwards the cleared histories and zeroed hold/reverse
            # state make the hold/reverse cycle retry instead of the deadlock.
            if self._escape_until is not None:
                if now < self._escape_until:
                    if command[0] > p.recovery_zero_speed:
                        # The corridor is traversable again: cancel the spin
                        # immediately and hand the forward command back.
                        self._escape_until = None
                        self._escape_omega = 0.0
                        self._rb_streak = 0
                        self._escape_count = 0
                        self._zero_since = None
                        self._recovery_hold_until = None
                        self._recovery_hold_done = False
                        self._recovery_cooldown_until = now + p.recovery_cooldown
                        self.last_debug["rec"] = 0
                        self.last_debug["esc"] = 0
                        self.last_debug["escx"] = 1
                        return command
                    self.last_command = (0.0, self._escape_omega)
                    self.last_debug["rec"] = 0
                    self.last_debug["esc"] = 1
                    return self.last_command
                self._escape_until = None
                self._escape_omega = 0.0
                self._rb_streak = 0
                self._zero_since = None
                self._recovery_hold_until = None
                self._recovery_hold_done = False
                self._recovery_cooldown_until = now + p.recovery_cooldown
                self._pos_hist.clear()
                self._yaw_hist.clear()
                self.prev_heading = 0.0
                self.prev_kappa = 0.0
                self.filtered_omega = 0.0
                self._omega_initialized = False
                self.last_debug["esc"] = 0
            if self._recovery_until is not None:
                if now < self._recovery_until:
                    budget = self._reverse_budget(obstacles, p)
                    if budget <= 0.0:
                        # Rear lidar sees an obstacle inside the safe reverse
                        # margin: abort rather than back into it.
                        self._recovery_until = None
                        self._zero_since = None
                        self._pos_hist.clear()
                        self._yaw_hist.clear()
                        self.last_debug["rec"] = 0
                        self.last_debug["rb"] = 1
                        if self._maybe_start_escape(obstacles, now, p):
                            self.last_command = (0.0, self._escape_omega)
                            self.last_debug["esc"] = 1
                            return self.last_command
                        self._recovery_cooldown_until = now + p.recovery_cooldown
                        self.last_command = (0.0, 0.0)
                        return self.last_command
                    self._recovery_until = min(self._recovery_until, now + budget)
                    self._rb_streak = 0
                    self._escape_count = 0
                    self.last_command = (-p.recovery_reverse_speed, 0.0)
                    self.last_debug["rec"] = 1
                    self.last_debug["rn"] = self._recovery_count
                    return self.last_command
                self._recovery_until = None
                self._recovery_cooldown_until = now + p.recovery_cooldown
                self._zero_since = None
                self._pos_hist.clear()
                self._yaw_hist.clear()
                self.prev_heading = 0.0
                self.prev_kappa = 0.0
                self.filtered_omega = 0.0
                self._omega_initialized = False
            # A blocked corridor may clear by itself (crossing sheep, moving
            # obstacle). Before backing out, hold still for several seconds;
            # cancel the hold as soon as a forward gap opens.
            if self._recovery_hold_until is not None:
                if command[0] > p.recovery_zero_speed:
                    self._recovery_hold_until = None
                    self._recovery_hold_done = False
                    self._rb_streak = 0
                elif now < self._recovery_hold_until:
                    self.last_command = (0.0, 0.0)
                    self.last_debug["rec"] = 0
                    self.last_debug["rhold"] = 1
                    return self.last_command
                else:
                    self._recovery_hold_until = None
                    self._recovery_hold_done = True
                    budget = self._reverse_budget(obstacles, p)
                    if budget <= 0.0:
                        self._recovery_hold_done = False
                        self._zero_since = None
                        self.last_debug["rec"] = 0
                        self.last_debug["rhold"] = 0
                        self.last_debug["rb"] = 1
                        if self._maybe_start_escape(obstacles, now, p):
                            self.last_command = (0.0, self._escape_omega)
                            self.last_debug["esc"] = 1
                            return self.last_command
                        self._recovery_cooldown_until = now + p.recovery_cooldown
                        self.last_command = (0.0, 0.0)
                        return self.last_command
                    self._recovery_until = now + budget
                    self._rb_streak = 0
                    self._escape_count = 0
                    self._recovery_cooldown_until = self._recovery_until + p.recovery_cooldown
                    self._recovery_count += 1
                    self._zero_since = None
                    self._pos_hist.clear()
                    self._yaw_hist.clear()
                    self.last_command = (-p.recovery_reverse_speed, 0.0)
                    self.last_debug["rec"] = 1
                    self.last_debug["rn"] = self._recovery_count
                    return self.last_command
            # Orbit / trapped-in-place detection using odometry only: moving
            # at speed but not getting anywhere for a few seconds means we
            # are circling a hazard or stuck on a wall.
            orbit_stuck = False
            if pose_xy is not None:
                self._pos_hist.append((now, pose_xy[0], pose_xy[1]))
                if pose_yaw is not None:
                    self._yaw_hist.append(
                        (now, pose_yaw, pose_xy[0], pose_xy[1]))
                while (self._pos_hist
                       and now - self._pos_hist[0][0] > p.recovery_orbit_window):
                    self._pos_hist.pop(0)
                if self._pos_hist:
                    t0, x0, y0 = self._pos_hist[0]
                    if (now - t0 >= p.recovery_orbit_window - 0.15
                            and math.hypot(pose_xy[0] - x0, pose_xy[1] - y0)
                            <= p.recovery_orbit_radius
                            and command[0] > 0.3):
                        orbit_stuck = True
            if (p.recovery_orbit_yaw_enable
                    and pose_xy is not None
                    and command[0] > 0.3
                    and not orbit_stuck
                    and self._multi_scale_orbit(now)):
                orbit_stuck = True
                self.last_debug["roy"] = 1
            stuck = False
            if command[0] <= p.recovery_zero_speed:
                if self._zero_since is None:
                    self._zero_since = now
                else:
                    # Once one hold+reverse cycle proved the gap is a static
                    # dead end, repeat reverse cycles promptly to back out.
                    limit = 0.35 if self._recovery_hold_done else p.recovery_stuck_time
                    if now - self._zero_since >= limit:
                        stuck = True
            else:
                self._zero_since = None
                self._recovery_hold_done = False
                if not orbit_stuck:
                    # The planner found a forward gap: the blocked-hold /
                    # aborted-reverse bookkeeping is stale. While orbiting a
                    # hazard the forward command stays high even though the
                    # robot makes no progress, so let the streak and the
                    # escape counter accumulate there instead.
                    self._rb_streak = 0
                    self._escape_count = 0
            if orbit_stuck and now >= self._recovery_cooldown_until:
                budget = self._reverse_budget(obstacles, p)
                if budget <= 0.0:
                    self.last_debug["rec"] = 0
                    self.last_debug["rb"] = 1
                    if self._maybe_start_escape(obstacles, now, p):
                        self.last_command = (0.0, self._escape_omega)
                        self.last_debug["esc"] = 1
                        return self.last_command
                    self._recovery_cooldown_until = now + p.recovery_cooldown
                    self.last_command = (0.0, 0.0)
                    return self.last_command
                self._recovery_until = now + budget
                self._rb_streak = 0
                self._escape_count = 0
                self._recovery_cooldown_until = self._recovery_until + p.recovery_cooldown
                self._recovery_count += 1
                self._zero_since = None
                self._pos_hist.clear()
                self._yaw_hist.clear()
                self.last_command = (-p.recovery_reverse_speed, 0.0)
                self.last_debug["rec"] = 1
                self.last_debug["rn"] = self._recovery_count
                return self.last_command
            if stuck and now >= self._recovery_cooldown_until and not self._recovery_hold_done:
                hold_s = (p.recovery_hold_time_early
                          if path_distance < p.recovery_early_path
                          else p.recovery_hold_time)
                self._recovery_hold_until = now + hold_s
                self.last_command = (0.0, 0.0)
                self.last_debug["rec"] = 0
                self.last_debug["rhold"] = 1
                return self.last_command
            if stuck and now >= self._recovery_cooldown_until and self._recovery_hold_done:
                budget = self._reverse_budget(obstacles, p)
                if budget <= 0.0:
                    self._recovery_hold_done = False
                    self.last_debug["rec"] = 0
                    self.last_debug["rb"] = 1
                    if self._maybe_start_escape(obstacles, now, p):
                        self.last_command = (0.0, self._escape_omega)
                        self.last_debug["esc"] = 1
                        return self.last_command
                    self._recovery_cooldown_until = now + p.recovery_cooldown
                    self.last_command = (0.0, 0.0)
                    return self.last_command
                self._recovery_until = now + budget
                self._rb_streak = 0
                self._escape_count = 0
                self._recovery_cooldown_until = self._recovery_until + p.recovery_cooldown
                self._recovery_count += 1
                self._zero_since = None
                self._pos_hist.clear()
                self._yaw_hist.clear()
                self.last_command = (-p.recovery_reverse_speed, 0.0)
                self.last_debug["rec"] = 1
                self.last_debug["rn"] = self._recovery_count
                return self.last_command
        self.last_debug["rec"] = 0
        return command

    def _find_sheep_clusters(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        ground_heights: np.ndarray | None = None,
    ) -> list[dict]:
        """Cluster low/dense obstacle returns shaped like a crossing sheep."""
        p = self.params
        if robot_pts.size == 0:
            return []
        x = robot_pts[:, 0]
        y = robot_pts[:, 1]
        z = robot_pts[:, 2]
        if ground_heights is not None:
            height = ground_heights
        elif plane is not None:
            height = z - (plane[0] * x + plane[1] * y + plane[2])
        else:
            height = z
        mask = (
            (x >= 1.2) & (x <= 10.5) & (np.abs(y) <= 3.2)
            & (height >= p.sheep_min_height) & (height <= p.sheep_max_height)
        )
        if np.count_nonzero(mask) < p.sheep_min_points:
            return []
        px, py = x[mask], y[mask]
        cell = p.sheep_cell
        ix = np.floor(px / cell).astype(np.int64)
        iy = np.floor(py / cell).astype(np.int64)
        keys = ix * 100000 + (iy + 50000)
        uniq, first_idx, inv, counts = np.unique(
            keys, return_index=True, return_inverse=True, return_counts=True
        )
        dense_mask = counts >= p.sheep_min_cell_points
        dense_idx = np.flatnonzero(dense_mask)
        if dense_idx.size == 0:
            return []
        cell_coords = {
            int(uniq[i]): (int(ix[first_idx[i]]), int(iy[first_idx[i]]))
            for i in dense_idx
        }
        # connected components over dense cells (8-neighbour)
        seen: set[int] = set()
        clusters: list[dict] = []
        for start in cell_coords:
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            comp = []
            while stack:
                key = stack.pop()
                comp.append(key)
                cx, cy = cell_coords[key]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nk = (cx + dx) * 100000 + (cy + dy + 50000)
                        if nk in cell_coords and nk not in seen:
                            seen.add(nk)
                            stack.append(nk)
            if len(comp) < p.sheep_min_cells:
                continue
            idxs = np.flatnonzero(np.isin(keys, comp))
            if idxs.size < p.sheep_min_points:
                continue
            xs = px[idxs]
            ys = py[idxs]
            xspan = float(xs.max() - xs.min())
            yspan = float(ys.max() - ys.min())
            cx = 0.5 * float(xs.max() + xs.min())
            cy = 0.5 * float(ys.max() + ys.min())
            if (xspan > p.sheep_max_x_span or yspan < p.sheep_min_y_span
                    or yspan > p.sheep_max_y_span):
                continue
            if yspan < p.sheep_min_aspect * max(xspan, 0.12):
                continue
            if abs(cy) > p.sheep_close_y:
                continue
            clusters.append({
                "n": int(idxs.size), "cells": len(comp),
                "cx": cx, "cy": cy, "xspan": xspan, "yspan": yspan,
            })
        return clusters

    def _update_sheep_wait(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        now: float,
        path_distance: float,
        ground_heights: np.ndarray | None = None,
    ) -> bool:
        p = self.params
        clusters = self._find_sheep_clusters(robot_pts, plane, ground_heights)
        # Trigger only when the crossing body is near the lane centre and
        # ahead but not already touching the robot (hay/wall clusters at
        # very close range are static obstacles, not crossing sheep).
        trigger = [
            c for c in clusters
            if abs(c["cy"]) <= p.sheep_trigger_y and c["cx"] >= p.sheep_min_x
        ]
        # While already waiting, stay stopped until the body has moved well
        # beyond the corridor edge (not merely out of the centre band).
        blocking = [c for c in clusters if abs(c["cy"]) <= p.sheep_close_y]
        if path_distance >= p.sheep_min_path:
            if trigger and now >= self._sheep_cooldown_until:
                self._sheep_streak += 1
            else:
                self._sheep_streak = 0
            if (not self._sheep_waiting
                    and self._sheep_streak >= p.sheep_confirm_frames
                    and now >= self._sheep_cooldown_until):
                self._sheep_waiting = True
                self._sheep_wait_start = now
                self._sheep_clear_start = None
                self._sheep_noticed += 1
            if self._sheep_waiting:
                waited = (now - self._sheep_wait_start
                          if self._sheep_wait_start is not None else float("inf"))
                timed_out = waited >= p.sheep_wait_timeout
                hold_done = waited >= p.sheep_min_hold
                if blocking and not timed_out:
                    self._sheep_clear_start = None
                elif not hold_done and not timed_out:
                    # Latch the hold: lidar visibility of the crossing body can
                    # drop for frames while it stands / walks out of the lane.
                    self._sheep_clear_start = None
                else:
                    if self._sheep_clear_start is None:
                        self._sheep_clear_start = now
                    if (timed_out
                            or now - self._sheep_clear_start >= p.sheep_clear_time):
                        self._sheep_waiting = False
                        self._sheep_wait_start = None
                        self._sheep_clear_start = None
                        self._sheep_streak = 0
                        if timed_out:
                            # Static look-alike (hay/foliage) kept us blocked;
                            # do not re-latch immediately on every frame.
                            self._sheep_cooldown_until = now + p.sheep_trigger_cooldown
        else:
            self._sheep_streak = 0
        self.last_debug["shw"] = int(self._sheep_waiting)
        self.last_debug["shsw"] = self._sheep_noticed
        self.last_debug["shc"] = len(trigger)
        self.last_debug["shb"] = len(blocking)
        if clusters:
            # Compact candidate summary for debugging false triggers.
            self.last_debug["shd"] = " | ".join(
                "n%d c%d(%d xy %.2f %.2f %.2f %.2f)" % (
                    c["n"], c["cells"], c["n"],
                    c["cx"], c["cy"], c["xspan"], c["yspan"])
                for c in sorted(clusters, key=lambda c: c["n"], reverse=True)[:2]
            )
        return self._sheep_waiting

    def _fallback(self, now: float) -> tuple[float, float]:
        if (
            self.last_update_time is not None
            and now - self.last_update_time > self.params.stale_timeout
        ):
            self.last_command = (0.0, 0.0)
        else:
            self.last_command = (0.0, 0.0)
        return self.last_command

    def _command_from_obstacles(
        self, obstacles: np.ndarray, now: float
    ) -> tuple[float, float]:
        p = self.params
        if obstacles.size == 0 or obstacles.shape[0] == 0:
            # Open space (e.g. start/finish clear zone): keep heading and drive.
            self.prev_kappa *= 0.6
            self.filtered_omega = 0.0
            self.last_command = (float(p.max_speed), 0.0)
            self.last_debug = {
                "n": 0, "g": float(self.ground_coeff[2]) if self.ground_coeff is not None else None,
                "gs": self.good_ground_streak, "k": 0.0, "free": round(p.plan_range_m, 2),
                "v": round(float(p.max_speed), 2), "w": 0.0,
            }
            return self.last_command

        curvatures, free, scores = plan_corridor_arcs(obstacles, p)
        best_idx = int(np.argmax(scores))
        best_kappa = float(curvatures[best_idx])
        best_free = float(free[best_idx])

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
