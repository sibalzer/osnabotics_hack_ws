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

try:
    from . import lost_track  # type: ignore
except ImportError:
    try:
        import lost_track  # type: ignore  # installed script mode
    except ImportError:  # pragma: no cover - incomplete checkout; monitor off
        lost_track = None  # type: ignore
LostTrackMonitor = (
    lost_track.LostTrackMonitor if lost_track is not None else None)

# Moved to behavior.py (bit-exact extraction); re-exported so the public
# API stays unchanged without a circular import.
rotational_clearances = behavior.rotational_clearances
side_distances = behavior.side_distances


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
    # Candidate (uturn regression, own branch): corridor speed up to which
    # the arc planner may explore curvatures beyond plan_k_max while the
    # robot crawls (up to plan_slow_speed / max_turn_rate).
    plan_slow_speed: float = 1.5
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
    # --- creep-orbit detector: closes the 0.08 < v <= 0.3 gap between the
    #     stuck rule (v <= recovery_zero_speed) and the fast orbit rules
    #     (v > 0.3). While the planner keeps a small forward command, the
    #     robot must neither make net progress nor drive straight: over the
    #     window it stays within a small chord of its start, rotates its
    #     heading by a sustained same-sign angle, and is actually moving.
    #     A slow straight creep (no yaw sweep) or a wide legitimate curve
    #     (large chord) is excluded. Odom only; no ground truth is used.
    recovery_creep_enable: bool = True
    recovery_creep_max_speed: float = 0.3
    recovery_creep_window: float = 16.0
    recovery_creep_max_chord: float = 2.0
    recovery_creep_min_yaw: float = 0.6
    recovery_creep_min_arc: float = 0.6
    # Wedged crawl: commanded forward in the band, but odometry progress is
    # almost nil (with or without rotation): the robot is pressed against
    # the blockage, not crawling out of it. A crawl that really is
    # progressing covers at least window x band-floor = 16 s x 0.08 m/s =
    # 1.28 m of chord in the band, so this threshold stays below that and
    # never false-positives on normal slow driving.
    recovery_creep_wedge_chord: float = 1.0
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
    # Cap the total in-place spin time per deadlock episode: after this many
    # seconds of consecutive bounded spins (the robot never drove forward or
    # reversed between them) the dead end is clearly hopeless for orientation
    # alone, so no further spin is started and the episode degrades to the
    # existing bounded static hold/retry cycle instead of an endless
    # alternating spin.
    escape_max_spin_time: float = 20.0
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
    # Object-underside guard (see estimate_local_ground): a supported
    # cell's lowest return is trusted as its GROUND reference only while
    # it is not clearly above the provisional surrounding-ground envelope
    # (finite-neighbour fill, 3x3 median) at its anchor; the flag threshold
    # is max(0.05, 0.25 * this) + 2 * local 3x3 median |residual|.  When
    # every ray in a cell hits an object underside (crossing sheep
    # 0.34-0.80 m, hay bale, maize wall) the cell min is the underside,
    # ~0.34+ m above the surrounding ground: trusted, it becomes the local
    # "ground" and the surface band then suppresses the object's own
    # returns as terrain and the 3x3-median fill lifts the envelope under
    # multi-cell objects, so the body drops out of the 0.30 m obstacle
    # band and of the 0.55 m sheep band (round-1 run_07 collision).
    # 0.20 m is ~50x the flat noise floor and below the smallest real
    # object underside; <= 0.20 the threshold floor stays the fixed 0.05 m,
    # and smooth terrain (Hang planes fit exactly, Kuppe/Senke
    # crests/dips sit within the neighbour median to <0.20 m) is never
    # flagged, so the terrain suppression behaviour is unchanged.
    local_ground_object_bottom_tol: float = 0.20
    # --- lost-track ("Strecke verlassen") monitor: open-field cruise ---
    # The planner treats open space as free travel, so leaving the maize-row
    # corridor (corner cut, yaw drift at a stall, orbit escape) produces
    # minutes of full-speed straight cruising (dev logs: 145-500 m of
    # cmd=(3.00, 0.00) with n~9-13, L=R=12.0, free=10.0). The monitor
    # declares a lost track when BOTH side sectors are empty AND the cloud is
    # sparse (n < lost_n_max), sustained lost_time_s while the planner still
    # wants forward motion -- after bilateral row evidence was seen, or (if
    # rows were never seen) after a sustained heading deviation from the
    # remembered initial track direction. The reaction backs up along own
    # odometry to the last bilateral-row pose, realigns to the remembered
    # corridor heading, waits for the rows to reappear, and gap-gates the
    # replan (capped speed, bounded hold against immediate re-entry). All
    # stages are time-bounded, so the monitor always fails open.
    lost_track_enable: bool = True
    lost_time_s: float = 2.0
    lost_n_max: int = 50
    lost_move_speed: float = 0.5
    lost_init_yaw_dev_deg: float = 50.0
    lost_return_speed: float = 1.2
    lost_return_tol_m: float = 0.30
    lost_return_max_s: float = 20.0
    lost_return_bearing_deg: float = 30.0
    lost_align_tol_deg: float = 5.0
    lost_reacquire_timeout_s: float = 8.0
    lost_gate_hold_s: float = 3.0
    lost_gate_window_s: float = 12.0
    lost_cap_speed: float = 1.5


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
    object_bottom_tol: float = 0.20,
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

    Cells whose lowest return is an OBJECT UNDERSIDE (clearly above the
    value the surrounding ground predicts, see ``object_bottom_tol``) are
    excluded from the ground reference: the fill extrapolates the
    surrounding ground across them, and :func:`local_ground_heights`
    reports their returns at true local height instead of suppressing the
    body against the underside.  The test: a provisional envelope is built
    from all supported cells (finite-neighbour fill, 3x3 median), and each
    supported cell's minimum is compared against that envelope at its own
    anchor point; the cell is flagged when the residual exceeds a
    roughness-adaptive band (floor ``max(0.05, 0.25 * object_bottom_tol)``
    m, widened by twice the 3x3 median |residual| of the neighbourhood, so
    steep rolling terrain keeps a wide band while an object face on
    locally smooth ground is caught, including the interior of a
    multi-cell footprint).  It catches a crossing sheep whose footprint
    cells have no ground returns (underside 0.34-0.80 m), hay bales and
    maize walls; terrain suppression is unchanged.  ``ground_ok`` in the
    returned dict marks the trusted cells.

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
    # A cell's lowest return is its GROUND reference only while it is
    # consistent with the surrounding, robustly smoothed ground envelope.
    # The preliminary envelope (all supported cells, median 3x3) suppresses
    # small object patches; comparing each cell minimum at its anchor
    # against that envelope identifies object-underside cells (crossing
    # sheep, bales, walls).  Steep rolling terrain has a broad residual
    # spread; the local roughness raises the seed threshold there, so normal
    # ground is not flagged while an object face sitting on locally smooth
    # ground is.  Flagged cells are excluded from the final fill so their
    # ground is extrapolated from the surrounding surface and the body's
    # returns keep their true local height.
    cx_c = x0 + (np.arange(nx) + 0.5) * cell_size
    cy_c = y0 + (np.arange(ny) + 0.5) * cell_size

    def _surface(supp_mask):
        filled = gmin.copy()
        known = supp_mask & np.isfinite(filled)
        for _ in range(n_fill):
            if known.all():
                break
            nb = np.pad(filled, 1, mode="edge")
            kb = np.pad(known, 1, mode="edge")
            total = np.zeros_like(filled)
            count = np.zeros((ny, nx), dtype=np.int32)
            for vals, ms in (
                    (nb[1:-1, 2:], kb[1:-1, 2:]),
                    (nb[1:-1, :-2], kb[1:-1, :-2]),
                    (nb[2:, 1:-1], kb[2:, 1:-1]),
                    (nb[:-2, 1:-1], kb[:-2, 1:-1])):
                total += np.where(ms, vals, 0.0)
                count += ms
            grow = ~known & (count > 0)
            if not grow.any():
                break
            filled = np.where(grow, total / np.maximum(count, 1), filled)
            known |= grow
        w = np.lib.stride_tricks.sliding_window_view(
            np.pad(filled, 1, mode="edge"), (3, 3))
        filled = np.median(w, axis=(-2, -1))
        finite_cells = np.isfinite(filled)
        if finite_cells.any() and not finite_cells.all():
            filled = np.where(finite_cells, filled,
                              filled[finite_cells].min())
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
        return filled, gx, gy

    g0, gx0, gy0 = _surface(support)
    anchor_dx = mx - cx_c[None, :]
    anchor_dy = my - cy_c[:, None]
    pred_anchor = g0 + gx0 * anchor_dx + gy0 * anchor_dy
    use = support & np.isfinite(gmin) & np.isfinite(pred_anchor)
    resid = np.full((ny, nx), np.nan)
    resid[use] = gmin[use] - pred_anchor[use]
    absr = np.where(use, np.abs(resid), np.nan)
    win = np.lib.stride_tricks.sliding_window_view(
        np.pad(absr, 1, mode="constant", constant_values=np.nan), (3, 3))
    win = np.sort(win.reshape(ny, nx, 9), axis=-1)
    count = np.isfinite(win).sum(axis=-1)
    idx = np.clip((count - 1) // 2, 0, 8)
    rough = np.take_along_axis(win, idx[..., None], axis=-1)[..., 0]
    rough = np.where(count > 0, rough, 0.0)
    flagged = np.zeros((ny, nx), dtype=bool)
    if object_bottom_tol > 0.0:
        # Floor ~ 0.05 m: below the smallest sampled object underside
        # (0.24-0.48 m measured).  On smooth hills the 2x-roughness term
        # (local 3x3 median |residual| ~0.07 m) lifts the effective
        # threshold above the sensor residual, so normal ground is never
        # flagged; under an object face on locally smooth ground it stays
        # tight.  Steep rolling-terrain minima are rejected by the same
        # roughness term.
        seed_floor = max(0.05, 0.25 * object_bottom_tol)
        flagged = use & (resid > seed_floor + 2.0 * rough)
    support_eff = support & ~flagged
    filled, gx, gy = _surface(support_eff)
    # Unsupported / flagged cells anchor at their centre.
    mx = np.where(support_eff, mx, cx_c[None, :])
    my = np.where(support_eff, my, cy_c[:, None])
    return dict(x0=x0, y0=y0, nx=nx, ny=ny, cell=cell_size, g=filled,
                gmin=gmin, cnt=cnt, mx=mx, my=my, gx=gx, gy=gy,
                min_pts=support_points, n_support=n_support,
                ground_ok=~flagged)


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
    ``min_height`` obstacle band.  The band is applied only to cells whose
    lowest return passed the object-bottom consistency test
    (``gnd["ground_ok"]``): when the cell min is an object underside
    (crossing sheep, bale, maize wall) the returns are reported against the
    surrounding-ground envelope instead, at their true local height.
    Isolated returns (sheep, maize, bales, posts, cliff faces) are reported
    at their true local height.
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
    ok = gnd.get("ground_ok")
    if ok is None:  # models built before the object-bottom test: no change
        ok = np.ones_like(supported)
    surf = supported & ok[iy, ix] & finite & (z <= own_min + surface_band)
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


def plan_corridor_arcs(
    obstacles: np.ndarray,
    params: ControllerParams,
    k_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score constant-curvature forward arcs by collision-free travel.

    Returns ``(curvatures, free_lengths, scores)``. Obstacle points are
    rasterised and inflated by the robot clearance radius; each candidate arc
    is followed from the robot origin until it first enters an inflated cell.
    The arc that stays free longest (with a small preference for straighter
    curvatures and for bending away from the nearer side) is the corridor
    direction to follow.

    ``k_cap`` (candidate, uturn regression): when given, the curvature grid
    is extended symmetrically to ``min(k_cap, plan_slow_speed /
    max_turn_rate)`` -- at crawling speed tighter bends are executable than
    at top speed.  At ``k_cap=None`` (or <= plan_k_max) the grid is exactly
    the default one.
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

    if k_cap is None:
        cap = p.plan_k_max
    else:
        cap = min(float(k_cap), p.plan_slow_speed / p.max_turn_rate)
    n_k = int(math.floor(cap / p.plan_k_step + 1e-9))
    curvatures = np.arange(
        -n_k * p.plan_k_step, n_k * p.plan_k_step + 1e-9, p.plan_k_step)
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
        # Lost-track monitor (see scripts/lost_track.py): detects the
        # open-field cruise and returns the robot along its own odometry to
        # the last bilateral-row pose; the behaviour layer feeds it at the
        # tail of process() and may override the planner command.
        self._lost_track = (LostTrackMonitor()
                            if LostTrackMonitor is not None else None)
        # Inert trace hook (see behavior.behavior_step): None on NO_CLOUD
        # frames, else the frame's (entry, issuing) regime pair.
        self.last_behavior_path = None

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
        if self._lost_track is not None:
            self._lost_track.reset()
        self.last_behavior_path = None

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
                    object_bottom_tol=p.local_ground_object_bottom_tol,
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
        # Behaviour layer (sheep wait, spin escape, hold/reverse recovery,
        # orbit/stuck detection): bit-exact extraction into behavior.py;
        # it also sets the inert c.last_behavior_path trace hook.
        return behavior.behavior_step(
            self, command, obstacles, robot_pts, ground_heights,
            now, pose_xy, pose_yaw, path_distance)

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

    def _adaptive_k_cap(self, now: float) -> float | None:
        """Low-speed adaptive curvature cap for the corridor planner.

        Measured odometry speed is the chord of the position history kept
        for the orbit check (window ``recovery_orbit_window``).  While the
        robot crawls (speed <= plan_slow_speed) the corridor arc planner may
        explore curvatures up to plan_slow_speed / max_turn_rate; above that
        speed the default cap (plan_k_max) applies.  Returns the cap, or
        None to keep the default (no usable speed sample yet).
        """
        h = self._pos_hist
        if len(h) < 2:
            return None
        t0, x0, y0 = h[0]
        t1, x1, y1 = h[-1]
        span = t1 - t0
        if span < 0.2:
            return None
        speed = math.hypot(x1 - x0, y1 - y0) / span
        if speed <= self.params.plan_slow_speed:
            return self.params.plan_slow_speed / self.params.max_turn_rate
        return None

    def _command_from_obstacles(
        self, obstacles: np.ndarray, now: float
    ) -> tuple[float, float]:
        p = self.params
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
            return self.last_command

        k_cap = self._adaptive_k_cap(now)
        curvatures, free, scores = plan_corridor_arcs(obstacles, p, k_cap=k_cap)
        best_idx = int(np.argmax(scores))
        best_kappa = float(curvatures[best_idx])
        best_free = float(free[best_idx])
        self.last_free = best_free

        blend = p.steering_filter if p.steering_filter > 0.0 else 1.0
        blend = min(max(float(blend), 0.0), 1.0)
        kappa = blend * best_kappa + (1.0 - blend) * self.prev_kappa
        k_lim = k_cap if k_cap is not None else p.plan_k_max
        kappa = float(np.clip(kappa, -k_lim, k_lim))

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
            "kcap": round(k_lim, 4),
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
