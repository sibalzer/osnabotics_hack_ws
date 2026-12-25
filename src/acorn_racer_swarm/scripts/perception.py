#!/usr/bin/env python3
"""Perception phase of the ACORN swarm controller (process() seam).

Bit-exact extraction from ``core.py`` (pinned d3aeda6/6ac3f0a behaviour;
the spec is the bit-exact references in ``test/characterization/``, see
``COVERAGE.md``): the lidar transform, the ground-plane fit and the
carried-plane streak bookkeeping, the local 2.5D ground-model selection
(including the candidate-only far-field ground gate), the support-cell
count and the obstacle extraction move here unchanged, gathered behind
the concrete :func:`update` seam that returns the frame's
:class:`frame.Frame` -- or ``None`` for the existing empty-input cases
(no sensor points, or a cloud that transforms to nothing), which the
caller handles with the NO_CLOUD fallback.

Causality is preserved exactly: transform -> ground fit / streak ->
local-ground selection -> support count -> obstacle extraction.  The
function writes the phase's controller state under the existing names
(``last_update_time``, ``ground_coeff``, ``good_ground_streak``,
``local_ground_cells`` and, with the start-escape guard on,
``_seg_rowok`` / ``_seg_confirmed`` / ``_gg``) and keeps no state of its
own; the raw sensor cloud is consumed here and not carried again.

Import contract: this module works both as a top-level module next to
``core.py`` (``import perception`` from ``scripts/``) and as a package
module (``from . import perception``); it imports nothing from ``core``
-- only stdlib, numpy and the sibling ``frame`` module.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from . import frame  # type: ignore
except ImportError:
    import frame  # type: ignore


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) mapping sensor -> base frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def transform_lidar_points(points: np.ndarray, mount: Any) -> np.ndarray:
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
    # COMMIT-9 (plan section 8.9, bit-exact rewrite): the pad buffer and
    # the neighbour-average buffer are allocated ONCE and reused across
    # all n_fill iterations.  The edge row/column of the pad buffer is
    # copied from the interior after the interior copy (identical values
    # to np.pad(mode="edge")), and the update is applied IN PLACE --
    # support cells are never written, so they stay pinned at gmin
    # exactly like the reference's np.where(support, gmin, avg).  Same
    # four neighbour values in the same right+left+down+up order, and
    # x*0.25 == x/4.0 bit-for-bit in IEEE-754 (exact rescale of the
    # exponent).  Measured (results/mppi_fast/bench_localground.*; 196
    # real frames, 128 iters, single-thread, all variants bit-identical):
    # median 6.76 -> 3.53 ms, p95 7.03 -> 3.85 ms per fill; the
    # gather/indexed variants (A, C, C+early-exit) are SLOWER on real
    # frames (advanced-index traffic; real grids are ~48x48 with ~77%
    # unsupported cells) and were dropped after the measurement.
    filled = gmin.copy()
    nb = np.empty((ny + 2, nx + 2))
    mask = ~support
    avg = np.empty((ny, nx))
    for _ in range(n_fill):
        nb[1:-1, 1:-1] = filled
        nb[0, :] = nb[1, :]
        nb[-1, :] = nb[-2, :]
        nb[:, 0] = nb[:, 1]
        nb[:, -1] = nb[:, -2]
        avg[...] = nb[1:-1, 2:]
        avg += nb[1:-1, :-2]
        avg += nb[2:, 1:-1]
        avg += nb[:-2, 1:-1]
        avg *= 0.25
        filled[mask] = avg[mask]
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


def update(
    c: Any,
    sensor_points: np.ndarray | None,
    now: float,
    pose: np.ndarray | None = None,
    path_distance: float = 0.0,
) -> "frame.Frame | None":
    """Run the perception phase for one lidar frame and return its Frame.

    Bit-exact extraction of the perception block of
    ``ControllerCore.process()``: lidar transform, ground-plane fit and the
    carried-plane streak bookkeeping, local 2.5D ground-model selection
    (including the candidate-only far-field ground gate), the support-cell
    count and obstacle extraction, in exactly that order.  Returns ``None``
    for the existing empty-input cases (no sensor points, or a cloud that
    transforms to nothing) -- the caller then takes the NO_CLOUD fallback.
    The ``pose`` parsing happens before the empty-input exit exactly as in
    the inlined code (it is pure; only a carried Frame would hold it).
    """
    p = c.params
    c.last_update_time = now
    pose_xy: tuple[float, float] | None = None
    pose_yaw: float | None = None
    if pose is not None and len(pose) >= 2:
        pose_xy = (float(pose[0]), float(pose[1]))
        if len(pose) >= 3:
            pose_yaw = float(pose[2])
    if sensor_points is None or sensor_points.size == 0:
        return None

    robot_pts = transform_lidar_points(sensor_points, c.mount)
    if robot_pts.size == 0:
        return None

    coeff = estimate_ground_plane(
        robot_pts,
        ground_range=p.ground_range,
        cell_size=p.ground_cell_size,
    )
    if coeff is not None:
        c.ground_coeff = coeff
        c.good_ground_streak = min(c.good_ground_streak + 1, 10)
    elif c.ground_coeff is not None and c.good_ground_streak >= 2:
        # Keep the previous local plane for a short time through occlusions.
        pass
    else:
        c.ground_coeff = None

    # Local 2.5D ground model (per-cell min-z envelope): the height
    # reference on hilly terrain. The plane path (bit-identical to the
    # single-plane behaviour) stays in force while the local cell
    # minima agree with the fitted plane within
    # ``local_ground_planar_tol``; when the surface rolls and the plane
    # misfits, the local envelope takes over. If the cloud lacks ground
    # support (see estimate_local_ground) the plane path stays in force.
    ground_heights = None
    gnd = None
    g = c.start_escape_guard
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
        if g is not None and not c._seg_start_done:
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
    c.local_ground_cells = (
        int(gnd["n_support"]) if gnd is not None else 0)

    obstacles = extract_obstacles(
        robot_pts,
        c.ground_coeff,
        max_range=p.max_range,
        min_height=p.min_height,
        max_height=p.max_height,
        ground_heights=ground_heights,
    )
    if g is not None:
        # Candidate-only: bilateral row evidence drives the confirmed
        # corridor pose (rowok frames only; phantoms never overwrite).
        # Keeps computing after _seg_start_done (no behaviour effect
        # there - the guard is disarmed); rowok stays live in the log.
        c._seg_rowok = rows_visible(
            obstacles,
            min_pts=g.rowok_min_pts,
            x_span_m=g.rowok_x_span_m,
            dist_min_m=g.rowok_dist_min_m,
            dist_max_m=g.rowok_dist_max_m,
            lat_max_m=g.rowok_lat_max_m,
            sector_min_deg=g.rowok_sector_min_deg,
            sector_max_deg=g.rowok_sector_max_deg,
        )
        if c._seg_rowok and pose_xy is not None \
                and pose_yaw is not None:
            c._seg_confirmed = (
                float(pose_xy[0]), float(pose_xy[1]), float(pose_yaw))
        # Far-gate telemetry for the post-planner debug finalization
        # (the planner's last_debug rebuild runs after this phase).
        c._gg = gg

    return frame.Frame(
        robot_pts=robot_pts,
        ground_coeff=c.ground_coeff,
        ground_heights=ground_heights,
        obstacles=obstacles,
        local_ground_cells=c.local_ground_cells,
        now=now,
        pose_xy=pose_xy,
        pose_yaw=pose_yaw,
        path_distance=path_distance,
    )
