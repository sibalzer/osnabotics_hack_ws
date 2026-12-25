#!/usr/bin/env python3
"""Self-contained MPPI local planner for acorn_racer_swarm.

Pure numpy, ROS-independent.  Ported from the swarm-mppi worktree
(commit e6ef672) as the swappable planner behind
``core.ControllerCore(planner="mppi")``: one :meth:`MppiPlanner.plan`
call per lidar scan inside ``ControllerCore._command_from_obstacles``,
with the shipped curvature-arc planner as fallback (see
``test/MPII_PORT_PLAN.md``).  All MPPI knobs stay in :class:`MppiParams`
below; the arc planner and every threshold outside this branch are
untouched.

Input semantics are deliberately identical to ``core.py``:

* ``obstacles`` -- ``(N, 2)`` obstacle points in the robot frame (x forward,
  y left), i.e. exactly what ``core.extract_obstacles`` (plane model) or the
  terrain worktree's ``extract_obstacles(ground_heights=local_ground_heights
  (...))`` produce: points above local ground inside the lidar window.
* ``guide``     -- corridor / row-centering guidance ``{"angle", "center_y",
  "bounded"}`` in the robot frame.  When ``None`` it is computed from the
  same obstacles via :func:`corridor_guide` (a coarse corridor-direction
  search over the local map -- the "simple path search" option from the
  design; no ground-truth waypoints, no track data, no seed).
* hard limits come from :class:`core.ControllerParams`: ``max_speed``,
  ``max_turn_rate`` and the skid-steer outer-wheel clamp
  ``v + k_outer_wheel * |omega| <= max_speed`` (the same empirical clamp
  ``core._command_from_obstacles`` applies; see the ``k_outer_wheel``
  constant there).

Design notes
------------
* Vectorized rollouts of many piecewise-constant ``(v, omega)`` sequences
  over a finite horizon (default 1.6 s @ 0.05 s).  Warm start: the best
  ``n_keep`` controls of the previous scan are carried over and
  re-noised; constant-kappa curvature arcs (like the arc planner's
  candidates) are always present as additional start candidates, at
  wheel-clamped max speed and at a fixed low speed, plus max-rate
  in-place pivots (``pivot_speed``) that stay in reserve for yawed
  corridor entries where no kappa <= plan_k_max arc can swing the nose
  out of the body margin in time.
* Progress is the FINAL displacement along the local corridor guide
  direction, not a max-over-trajectory term: a circle ends where it
  started (progress ~ 0), a U-turn ends negative, and an escape through a
  row gap costs via the lateral-excursion term.  So circling / U-turns /
  gap short-cuts do not pay off, while driving down the corridor does.
* Obstacles are rasterised into a small window and turned into a coarse
  distance field by a fully vectorized 8-direction chamfer transform
  (pure numpy, no scipy).  For sparse lidar dots that field can read up to
  ~0.2 m LOWER than the true clearance (it measures distance to the
  occupied cell, not to the dot), so it is used only for the softer
  clearance COST.  Collision itself is tested with a rigorous per-cell
  LOWER-BOUND grid (:func:`build_exact_grid`): each cell stores the exact
  minimum L2 distance from the cell REGION (clamped rectangle) to any
  nearby obstacle point, and a query is a plain read -- so for ANY point q
  in the cell, the true clearance of q is >= the read (no query-time
  slack at all).  The band cuts the other way: a candidate that is truly
  body-clear by less than one cell diagonal (~6 cm) can still be
  rejected.  The hard margin is the robot BODY half-width
  (``ControllerParams.path_half_width``): the footprint points (base / nose
  / rear) at every rollout step are guaranteed never to touch an obstacle
  point (read >= margin implies true >= margin).  The rollout has no t=0
  entry (its first state is already t = dt), so a yawed entry pose whose
  nose sits inside the margin at the instant of planning can still be
  driven away by a candidate that immediately swings the nose away, and
  the two-tier check keeps such entries drivable: the full horizon is
  tested against the banded grid (cheap, every scan), and when no
  candidate survives it, the executed window (one scan period plus one
  rollout step of margin -- the only part the caller actually drives
  before re-planning) is re-tested against the EXACT spatial-hash
  distance, so the degraded path still carries a strict body-margin
  guarantee with no grid band.  The core 0.34 m planning
  reservation (body + ``plan_margin_m``) is enforced SOFTLY -- clearance
  and centreing costs plus the deterministic corridor-arc candidates --
  because a hard 0.34 in a 0.8 m corridor is a knife edge (~1 cm of
  centring tolerance) that kills the very candidates needed to recover a
  small drift.  Any candidate with a read below the body margin is
  HARD-discarded (never selected, never warm-started).
* If no candidate survives (or too few, or the time budget is exceeded on
  the last scans) the planner raises the ``fallback`` flag and the caller
  is expected to fall back to the arc planner; sheep detection / wait and
  the hold / reverse recovery logic remain upstream in ``core`` and are
  untouched here.
* A fixed RNG seed makes every test deterministic; no network, no files.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:  # same ControllerParams as the rest of the package (no new dependency)
    from .core import ControllerParams  # type: ignore
except ImportError:  # pragma: no cover - flat layout / direct execution
    try:
        from core import ControllerParams  # type: ignore
    except ImportError:  # pragma: no cover - bare script, no package on path
        ControllerParams = None  # type: ignore


# ---------------------------------------------------------------------------
# Shared offline API compatibility (offline_api.PlannerOutput, PlannerLike)
# ---------------------------------------------------------------------------
# The work packages share the read-only contract
#   <worktree>/src/acorn_racer_swarm/test/offline_api.py
# (Obstacles / MapSnapshot / PoseTrailSnapshot / CorridorPath / PlannerOutput /
# PlannerLike).  mppi_planner stays importable WITHOUT that module: compute()
# accepts duck-typed inputs and returns the contract PlannerOutput when it is
# importable (tests import it), otherwise a field-compatible stand-in.

try:  # pragma: no cover - depends on sys.path at import time
    from offline_api import PlannerOutput as _ContractPlannerOutput  # type: ignore
except Exception:  # noqa: BLE001
    _ContractPlannerOutput = None  # type: ignore


@dataclass
class PlannerOutputCompat:
    """Field-compatible stand-in for ``offline_api.PlannerOutput``."""

    stamp: float
    v: float
    omega: float
    source: str
    valid: bool = True
    cost: Optional[float] = None
    runtime_ms: float = 0.0
    fallback: bool = False
    debug: dict = field(default_factory=dict)


def _planner_output_cls():
    return _ContractPlannerOutput if _ContractPlannerOutput is not None \
        else PlannerOutputCompat


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class MppiParams:
    """MPPI sampling / cost configuration (see module docstring)."""

    # --- population / rollouts ---
    n_candidates: int = 480      # total control sequences per scan
    n_keep: int = 240            # warm-start population carried to next scan
    horizon_s: float = 1.6       # finite horizon, seconds
    dt_s: float = 0.05           # rollout integration step
    n_ctrl: int = 4              # piecewise-constant segments per horizon
    v_min: float = -1.0          # allow bounded reverse in rollouts
    v_max: float = 3.0
    omega_max: float = 3.5
    noise_sigma_v: float = 0.45
    noise_sigma_omega: float = 0.50
    temperature: float = 0.7     # re-noise factor for the warm population

    # --- local map / clearance grids (robot frame) ---
    # Coarse chamfer field, used ONLY for the soft clearance cost.
    cell_m: float = 0.15
    map_x0: float = -2.2         # behind the robot (|v_min|*horizon + rear overhang)
    map_x1: float = 6.2          # ahead (3 m/s * 1.6 s + nose + margin)
    map_y_lim: float = 4.5      # max lateral excursion of any 1.6 s arc + nose
    edt_w_diag: float = 0.85    # chamfer diagonal weight (underestimates L2)
    edt_iters: int = 70         # chamfer propagation rounds (converged for
                                 # the default 57x61 grid; None = max(nx,ny))
    # Fine lower-bound grid for the HARD collision test: exact point-to-cell
    # region stamping, no query-time slack (band = one cell diagonal).
    ring_cell_m: float = 0.04
    exact_bin_m: float = 0.40       # hash bin size for _min_dist2_grid;
                                    # exact margin test for the executed
                                    # window (tier 2, see plan())
    # Core-convention planning reservation (path_half_width + plan_margin_m).
    # Kept for reference / corridor-arc speed logic; the HARD test uses
    # p.path_half_width (body fit), see plan().
    collision_margin: float = 0.34
    nose_m: float = 0.40            # front overhang sampled for collisions
    rear_m: float = 0.40            # rear overhang sampled for collisions
    clearance_sat_m: float = 2.5    # clearance cost saturation

    # --- cost weights ---
    w_progress: float = 2.6      # [m] final displacement along guide
    w_lateral: float = 0.9      # [m] final + 0.3*max lateral excursion
    w_clearance: float = 1.1    # mean over horizon of (1 - d/sat)^2
    w_centering: float = 1.4    # (lateral - center)^2 at checkpoints,
                                # only when BOTH corridor sides are bounded
    w_smooth: float = 2.2       # mean-segment (dv^2 + domega^2)
    w_spin: float = 0.05        # mean omega^2 (anti jitter)
    progress_max_m: float = 7.0

    # --- corridor guide (corridor direction search over the local map) ---
    guide_fov_deg: float = 90.0
    guide_step_deg: float = 3.0
    guide_window_m: float = 2.5  # along-range used for wall / centre search

    # --- fallback / time budget ---
    time_budget_ms: float = 40.0   # must stay below the 10 Hz lidar period
    # The deterministic arc sweep always contains the straight candidate, so
    # ONE valid candidate means the straight baseline is collision-free --
    # that IS the safety condition.  Requiring more would fall back in
    # healthy narrow corridors (e.g. 0.8 m) where few trajectories can
    # hold the reservation, even though the robot is safe.
    min_valid: int = 1
    # --- sampling (two-scale MPPI noise) ---
    # The FIRST control segment carries the aim / turn decision (e.g.
    # entering a corridor that is angled to the current heading) and is
    # sampled widest; later segments refine.
    fresh_seg_scale: tuple = (2.0, 1.4, 1.0, 1.0)
    # Constant-curvature arcs added as deterministic start candidates
    # (same idea as the arc planner's kappa sweep, denser; 0.0 = straight).
    # Each kappa is added at wheel-clamped max speed AND at the fixed low
    # speed ``low_arc_speed`` below: high-curvature corridor entries are
    # unreachable by the max-speed arcs (they clip the inner wall).
    arc_kappas: tuple = (-0.35, -0.20, -0.10, -0.025, 0.0,
                         0.025, 0.10, 0.20, 0.35)
    low_arc_speed: float = 1.5
    # Speed of the non-stationary in-place pivot candidates (max-rate
    # heading slew): the nose sweeps laterally at omega_max * nose_m
    # while the base barely advances, which is the only deterministic
    # way to clear a yawed corridor entry where the nose sits inside
    # the body margin (see the population block in plan()).
    pivot_speed: float = 0.2
    rng_seed: int = 20261223


# ---------------------------------------------------------------------------
# Distance field (chamfer, pure numpy) -- clearance cost only
# ---------------------------------------------------------------------------

def _chamfer_l2_lower(occ: np.ndarray, w_diag: float, iters: int) -> np.ndarray:
    """Vectorized 8-direction chamfer distance transform, in CELL units.

    Edge weights: orthogonal 1.0, diagonal ``w_diag`` (``w_diag`` <= 1).
    The result is the shortest-path metric of the 8-connected cell graph,
    which UNDERESTIMATES the Euclidean distance (a diagonal step costs
    ``w_diag`` < ``sqrt(2)``); combined with measuring distance to the
    occupied cell's origin rather than to the dot inside it, the resulting
    field can read below the true L2 clearance to the nearest obstacle
    point.  It is used only for the soft clearance cost -- the hard
    collision test uses the exact point distance (:func:`_min_dist2_grid`).
    With ``iters`` >= grid half-diagonal the propagation is exact for that
    metric.
    """
    d = np.where(occ, 0.0, np.inf)
    for _ in range(iters):
        d_up = d[:-1, :] + 1.0
        d_left = d[:, :-1] + 1.0
        d_ul = d[:-1, :-1] + w_diag
        d_ur = d[:-1, 1:] + w_diag
        d[1:, :] = np.minimum(d[1:, :], d_up)
        d[:, 1:] = np.minimum(d[:, 1:], d_left)
        d[1:, 1:] = np.minimum(d[1:, 1:], d_ul)
        d[1:, :-1] = np.minimum(d[1:, :-1], d_ur)
        d_dn = d[1:, :] + 1.0
        d_rt = d[:, 1:] + 1.0
        d_ll = d[1:, 1:] + w_diag
        d_lr = d[1:, :-1] + w_diag
        d[:-1, :] = np.minimum(d[:-1, :], d_dn)
        d[:, :-1] = np.minimum(d[:, :-1], d_rt)
        d[:-1, :-1] = np.minimum(d[:-1, :-1], d_ll)
        d[:-1, 1:] = np.minimum(d[:-1, 1:], d_lr)
    return d


def build_distance_field(
    obstacles: np.ndarray,
    x0: float,
    x1: float,
    y_lim: float,
    cell: float,
    w_diag: float = 0.85,
    iters: Optional[int] = None,
) -> dict:
    """Rasterise robot-frame obstacle points into a window aligned with the
    rollout region and compute a chamfer distance field (in METRES) to the
    occupied cells.  Returns ``{"dist", "x0", "y0", "nx", "ny", "cell"}``.

    NOTE: for sparse lidar dots the field value at a point is the distance
    to the OCCUPIED CELL (its origin), measured with a chamfer metric that
    itself underestimates Euclidean distance -- the field can therefore
    read up to ~2 cells (0.2 m) LOWER than the true L2 clearance to the
    nearest dot.  It must be used only for the (soft) clearance cost,
    never for the hard collision test (which uses the exact point
    distance, :func:`_min_dist2_grid`).
    """
    obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 2)
    obstacles = obstacles[np.isfinite(obstacles).all(axis=1)]
    nx = int(math.ceil((x1 - x0) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    occ = np.zeros((ny, nx), dtype=bool)
    if obstacles.size:
        ox, oy = obstacles[:, 0], obstacles[:, 1]
        # nearest cell (round, not floor): a dot on the upper/right edge of a
        # cell belongs to that cell, not to its lower-left neighbour
        ix = np.floor((ox - x0) / cell + 0.5).astype(np.int64)
        iy = np.floor((oy + y_lim) / cell + 0.5).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        occ[iy[ok], ix[ok]] = True        # occ is (ny, nx)
    # Converged propagation: one iteration advances values ~2 cells/pass.
    if iters is None:
        iters = max(nx, ny)
    dist = _chamfer_l2_lower(occ, w_diag, iters) * cell
    return {"dist": dist, "x0": x0, "y0": -y_lim,
            "nx": nx, "ny": ny, "cell": cell}


def query_distance_field(
    field: dict,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Field value at point arrays (x, y): chamfer distance (metres) to the
    nearest occupied cell, saturated outside the window.  This can read
    below the true L2 clearance to the nearest dot (see
    :func:`build_distance_field`) -- clearance-cost use only, never for
    the hard collision test."""
    cell = field["cell"]
    ix = np.floor((x - field["x0"]) / cell).astype(np.int64)
    iy = np.floor((y - field["y0"]) / cell).astype(np.int64)
    nx, ny = field["nx"], field["ny"]
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    d = field["dist"][iy, ix]
    # Out-of-window points: the corridor is certainly not empty there, so
    # report a saturated distance (neutral for clearance, never "free").
    sat = field["dist"].max(initial=0.0)
    return np.where(inside, d, max(sat, 10.0))


def build_exact_grid(
    obstacles: np.ndarray,
    x0: float,
    x1: float,
    y_lim: float,
    cell: float,
    margin: float,
    guard_m: float = 1e-3,
) -> dict:
    """Rigorous per-cell LOWER-BOUND clearance grid (pure numpy, vectorised
    scatter; no chamfer, no path metric).

    For every obstacle point the squared distance from the point to each
    cell REGION within ``margin + half-diagonal + guard`` is scattered into
    the grid (cell-wise minimum).  A cell keeps ``inf`` unless some obstacle
    point could be the margin decider there, so a missing stamp cannot make
    a cell look safer.

    Query semantics (see :func:`query_exact_grid`): for ANY point q inside
    the queried cell, its true clearance to any obstacle point p is >= the
    stored per-cell value ``min_p S(cell, p)^0.5`` -- a rigorous lower bound
    with NO query-time slack.  The band only cuts the other way: a
    candidate is rejected when its whole cell is within ``margin`` of some
    obstacle point, which can cost up to one cell diagonal of acceptance
    in the worst case.  Returns
    ``{"d2", "x0", "y0", "nx", "ny", "cell"}``.
    """
    obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 2)
    obstacles = obstacles[np.isfinite(obstacles).all(axis=1)]
    nx = int(math.ceil((x1 - x0) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    d2 = np.full(nx * ny, np.inf)
    if obstacles.size:
        half_diag = math.sqrt(2.0) * 0.5 * cell
        R = margin + half_diag + guard_m
        ox, oy = obstacles[:, 0], obstacles[:, 1]
        # For each obstacle point p, only cells whose REGION is within R of
        # p can ever be the margin decider.  Relative to p's own cell that
        # span is a disk of radius ~R/cell in "offset" units; the +2 in m
        # absorbs a +/-1 float-ulp error in the floor below.
        m = int(math.ceil(R / cell)) + 2
        ra = np.arange(-m, m + 1)                          # (2m+1,)
        gap = np.maximum(0.0, (np.abs(ra) - 1) * cell)      # min x/y gap
        can = np.hypot(gap[:, None], gap[None, :]) < R      # (2m+1, 2m+1)
        a_sel, b_sel = np.nonzero(can)                     # row/col indices
        a_off, b_off = ra[a_sel], ra[b_sel]               # the offsets
        ipx = np.floor((ox - x0) / cell).astype(np.int64)  # p's own cell
        ipy = np.floor((oy + y_lim) / cell).astype(np.int64)
        ixs = ipx[:, None] + a_off[None, :]               # (N, M)
        iys = ipy[:, None] + b_off[None, :]
        inx = (ixs >= 0) & (ixs < nx)
        iny = (iys >= 0) & (iys < ny)
        ixs = np.where(inx, ixs, 0)
        iys = np.where(iny, iys, 0)
        # squared distance p -> cell REGION (clamped rectangle): the minimum
        # over all q in the cell of d(q, p)^2, one scalar per (p, cell) pair
        lx = x0 + ixs * cell
        rx = x0 + (ixs + 1) * cell
        ly = -y_lim + iys * cell
        ry = -y_lim + (iys + 1) * cell
        dx = ox[:, None] - np.clip(ox[:, None], lx, rx)
        dy = oy[:, None] - np.clip(oy[:, None], ly, ry)
        dd2 = dx * dx + dy * dy                             # (N, M)
        dd2 = np.where(inx & iny, dd2, np.inf)
        np.minimum.at(d2, np.ravel(iys * nx + ixs), np.ravel(dd2))
    d2 = d2.reshape(ny, nx)
    return {"d2": d2, "x0": x0, "y0": -y_lim, "nx": nx, "ny": ny,
            "cell": cell}


def query_exact_grid(
    grid: dict,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Lower-bound clearance (metres) at point arrays (x, y) from
    :func:`build_exact_grid`: the stored per-cell minimum point-to-region
    distance, which is <= the true clearance of every point in the cell.
    Unstamped cells (and points outside the window) read ``inf``: no
    obstacle point can be closer than ``margin`` there."""
    cell = grid["cell"]
    x0, y0 = grid["x0"], grid["y0"]
    # +1e-12 cell absorbs float ulp in the boundary quotient (it can land an
    # ulp low); a misassignment, if any, is then < 1e-12 * cell, far below
    # the 1e-3 m stamp guard, so the lower-bound property is unaffected.
    # (A point on the lower boundary belongs to this cell; on the upper
    # boundary to the next -- floor + eps gives exactly that.)
    ix = np.floor((x - x0) / cell + 1e-12).astype(np.int64)
    iy = np.floor((y - y0) / cell + 1e-12).astype(np.int64)
    nx, ny = grid["nx"], grid["ny"]
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    d2 = grid["d2"][iy, ix]
    d = np.sqrt(np.maximum(d2, 0.0))
    return np.where(inside & np.isfinite(d2), d, np.inf)


def _min_dist2_grid(
    qx: np.ndarray,
    qy: np.ndarray,
    obx: np.ndarray,
    oby: np.ndarray,
    bin_m: float = 0.40,
    max_per_bin: int = 8,
) -> np.ndarray:
    """Minimum squared L2 distance from each query point to any obstacle
    point, vectorized over a uniform spatial hash.

    Each query is tested against the obstacle points in its 3x3 bin
    neighbourhood (bins of ``bin_m``).  Every obstacle point at true
    distance < ``bin_m`` lies inside that neighbourhood, so for a
    ``margin < bin_m`` the validity test ``min_dist >= margin`` is
    INDISTINGUISHABLE from the fully exact minimum:

    * when the true minimum is < ``bin_m`` the result is exactly that
      minimum squared;
    * otherwise the result is a lower bound on it (the neighbourhood
      minimum, or ``inf`` for an empty neighbourhood).

    Fully exact within that guarantee -- no grid discretisation, no
    lower-bound slack on the decision.  Denser than ``max_per_bin``
    obstacle points per bin falls back to chunked brute force (still
    exact).
    """
    nq = qx.shape[0]
    if obx.size == 0:
        return np.full(nq, np.inf)
    lx = np.minimum(np.min(qx), np.min(obx)) - 0.5 * bin_m
    ly = np.minimum(np.min(qy), np.min(oby)) - 0.5 * bin_m
    nx = int(np.ceil((np.maximum(np.max(qx), np.max(obx)) + 0.5 * bin_m - lx) / bin_m))
    ny = int(np.ceil((np.maximum(np.max(qy), np.max(oby)) + 0.5 * bin_m - ly) / bin_m))
    nbx, nby = max(1, nx), max(1, ny)
    ob_idx = (np.floor((obx - lx) / bin_m).astype(np.int64)
               * nby + np.floor((oby - ly) / bin_m).astype(np.int64))
    q_idx = (np.floor((qx - lx) / bin_m).astype(np.int64)
             * nby + np.floor((qy - ly) / bin_m).astype(np.int64))
    counts = np.bincount(ob_idx, minlength=nbx * nby)
    maxc = int(counts.max())
    if maxc > max_per_bin:
        # Dense bins: exact chunked brute force (correctness over speed).
        d2 = np.full(nq, np.inf)
        for i in range(0, obx.shape[0], 96):
            ch = obx[i:i + 96]
            dh = oby[i:i + 96]
            d2 = np.minimum(
                d2, ((qx[:, None] - ch[None, :]) ** 2
                     + (qy[:, None] - dh[None, :]) ** 2).min(axis=1))
        return d2
    order = np.argsort(ob_idx, kind="stable")
    dots = np.stack((obx[order], oby[order]), axis=1)
    start = np.zeros(nbx * nby + 1, dtype=np.int64)
    start[1:] = np.cumsum(counts)
    pad = maxc
    D = np.full((nbx * nby * pad, 2), np.nan)
    slot = ob_idx[order] * pad + (np.arange(obx.shape[0]) - start[ob_idx[order]])
    D[slot] = dots
    d2min = np.full(nq, np.inf)
    rows = np.arange(pad)[None, :]
    for off in (-1, 0, 1):
        for off2 in (-1, 0, 1):
            b = q_idx + off2 * nby + off
            b = np.clip(b, 0, nbx * nby - 1)
            s = b * pad                     # D is laid out as bin * pad rows
            P = D[s[:, None] + rows]          # (nq, pad, 2)
            dd = (qx[:, None] - P[..., 0]) ** 2 + (qy[:, None] - P[..., 1]) ** 2
            dd = np.where(np.isfinite(P[..., 0]), dd, np.inf)
            d2min = np.minimum(d2min, dd.min(axis=1))
    return d2min


# ---------------------------------------------------------------------------
# Corridor guide: direction + row centre (from the local map only)
# ---------------------------------------------------------------------------

def corridor_guide(
    obstacles: np.ndarray,
    p: ControllerParams,
    mp: MppiParams,
) -> tuple[float, Optional[float], bool]:
    """Estimate the corridor direction and (when bounded) its lateral centre.

    Returns ``(guide_angle_rad, center_y_or_None, bounded)`` in the robot
    frame.  The guide is a coarse "clear corridor" search: for each
    candidate heading in ``-fov .. +fov`` take the nearest obstacle that
    blocks a band of half width ``path_half_width`` along that heading;
    the guide is the heading with the largest free range (a simple
    path-following search over the local map, no waypoints).  The centre is
    the mean of the nearest left/right wall within ``guide_window_m``
    ahead -- reported only when BOTH walls exist (same "both bounded"
    rule as the arc planner's balance term, so an open gap in a maize row
    does not pull the robot out of the corridor).
    """
    if obstacles is None or obstacles.shape[0] == 0:
        return 0.0, None, False
    n = int(round(2.0 * mp.guide_fov_deg / mp.guide_step_deg))
    headings = np.linspace(
        -math.radians(mp.guide_fov_deg), math.radians(mp.guide_fov_deg), n + 1)
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    cos_h = np.cos(headings)[:, None]
    sin_h = np.sin(headings)[:, None]
    along = cos_h * ox[None, :] + sin_h * oy[None, :]
    lat = np.abs(-sin_h * ox[None, :] + cos_h * oy[None, :])
    blocked = (along > 0.25) & (along <= p.plan_range_m) \
        & (lat <= p.path_half_width)
    masked = np.where(blocked, along, p.plan_range_m)
    clear = np.minimum(masked.min(axis=1), p.plan_range_m)
    # Tiny forward bias so ties (e.g. straight vs pure sideways when the
    # corridor is clear) resolve toward the forward heading.
    guide_angle = float(headings[int(np.argmax(
        clear - 1e-3 * headings ** 2))])

    cg, sg = math.cos(guide_angle), math.sin(guide_angle)
    along_g = ox * cg + oy * sg
    lat_g = -ox * sg + oy * cg
    win = (along_g > 0.4) & (along_g <= mp.guide_window_m) \
        & (np.abs(lat_g) <= 3.5)
    if not np.any(win):
        return guide_angle, None, False
    lw = lat_g[win]
    up = lw[lw >= 0.0]
    dn = lw[lw <= 0.0]
    if up.size == 0 or dn.size == 0:
        # Only one corridor side visible (gap in a row, open flank): keep
        # the centreing term neutral, same rule as the arc planner's
        # "both bounded" balance condition.
        return guide_angle, None, False
    left = float(up.max())     # nearest wall left of the robot centreline
    right = float(dn.min())    # nearest wall right of it
    width = left - right
    bounded = (2.0 * p.path_half_width < width < 5.0)
    if not bounded:
        return guide_angle, None, False
    center_y = 0.5 * (left + right)
    return guide_angle, float(center_y), True


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def _polyline_distance(pts: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance from each point of ``pts`` (P, 2) to polyline (M, 2)."""
    if line.shape[0] < 2:
        d2 = ((pts - line[:1]) ** 2).sum(axis=1)
        return np.sqrt(np.maximum(d2, 0.0))
    a = line[:-1]                                  # (M-1, 2)
    b = line[1:]
    ab = b - a
    l2 = np.maximum((ab ** 2).sum(axis=1), 1e-12)  # (M-1,)
    dpa = pts[:, None, :] - a[None, :, :]           # (P, M-1, 2)
    t = (dpa * ab[None, :, :]).sum(axis=2) / l2[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = ((pts[:, None, :] - proj) ** 2).sum(axis=2)
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))


def guide_from_path(path) -> Optional[dict]:
    """Build a planner guide from a shared-API CorridorPath-like object.

    Returns ``{"angle", "polyline", "bounded", "speed_cap"}`` or ``None``
    when the path is invalid / too short / low-confidence.  The path is
    consumed as a *local* corridor centreline only (robot frame); no
    world-frame or goal information is read.
    """
    if path is None or not getattr(path, "valid", False):
        return None
    conf = getattr(path, "confidence", None)
    if conf is not None and float(conf) < 0.2:
        return None
    pts = np.asarray(getattr(path, "points_xy", np.empty((0, 2))),
                     dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return None
    head = pts[:min(5, pts.shape[0])]
    dvec = head[-1] - head[0]
    ang = float(math.atan2(dvec[1], dvec[0])) \
        if math.hypot(dvec[0], dvec[1]) > 0.05 else 0.0
    return {"angle": ang, "polyline": pts, "bounded": True,
            "speed_cap": getattr(path, "speed_limit_hint", None)}


class MppiPlanner:
    """Vectorized MPPI local planner with warm start and hard collision.

    Call :meth:`plan` once per lidar scan with the current
    robot-frame obstacles.  The returned ``solution`` (K, 2) piecewise-
    constant controls is kept internally for the next warm start; only the
    first segment is executed by the caller.  Nothing is persisted between
    scans except that running population (no route, no map, no waypoints).
    """

    def __init__(
        self,
        params: Optional[ControllerParams] = None,
        mppi: Optional[MppiParams] = None,
    ):
        if ControllerParams is None:  # pragma: no cover
            raise ImportError("mppi_planner needs core.ControllerParams")
        self.p = params or ControllerParams()
        self.mp = mppi or MppiParams()
        mp = self.mp
        mp.v_max = min(mp.v_max, self.p.max_speed)
        mp.omega_max = min(mp.omega_max, self.p.max_turn_rate)
        self.rng = np.random.default_rng(mp.rng_seed)
        self._arc_kappas = list(mp.arc_kappas)
        self.n_steps = int(round(mp.horizon_s / mp.dt_s))
        self.n_per_ctrl = max(1, self.n_steps // mp.n_ctrl)
        self._pop: Optional[np.ndarray] = None   # (n_keep, n_ctrl, 2)
        self._best: Optional[np.ndarray] = None  # (n_ctrl, 2)
        self._recent_ms: deque = deque(maxlen=5)
        self._degraded = False

    def reset(self) -> None:
        """Clear the warm-start population and RNG stream (PlannerLike)."""
        self._pop = None
        self._best = None
        self._degraded = False
        self._recent_ms.clear()
        self.rng = np.random.default_rng(self.mp.rng_seed)

    # -- control projection ------------------------------------------------
    def _project(self, v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, mp = self.p, self.mp
        v = np.clip(v, mp.v_min, mp.v_max)
        w = np.clip(w, -mp.omega_max, mp.omega_max)
        cap = mp.v_max - p.k_outer_wheel * np.abs(w)      # outer-wheel clamp
        cap = np.maximum(cap, 0.0)
        v = np.where(v > 0.0, np.minimum(v, cap), np.maximum(v, -cap))
        return v, w

    # -- rollout -----------------------------------------------------------
    def _rollout(self, ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Integrate (N, K, 2) piecewise-constant controls.

        Returns positions (N, n_steps, 2) and yaws (N, n_steps).
        """
        mp = self.mp
        n, k = ctrl.shape[0], ctrl.shape[1]
        dt = mp.dt_s
        pos = np.zeros((n, self.n_steps, 2))
        yaw = np.zeros((n, self.n_steps))
        x = np.zeros(n)
        y = np.zeros(n)
        th = np.zeros(n)
        si = 0
        for s in range(k):
            v = ctrl[:, s, 0]
            w = ctrl[:, s, 1]
            for _ in range(self.n_per_ctrl):
                # midpoint integration
                th = th + 0.5 * w * dt
                x = x + v * dt * np.cos(th)
                y = y + v * dt * np.sin(th)
                th = th + 0.5 * w * dt
                pos[:, si, 0] = x
                pos[:, si, 1] = y
                yaw[:, si] = th
                si += 1
        return pos, yaw

    # -- main entry --------------------------------------------------------
    def plan(
        self,
        obstacles: np.ndarray,
        guide: Optional[dict] = None,
        pose: Optional[np.ndarray] = None,
        vel: Optional[tuple[float, float]] = None,
        field: Optional[dict] = None,
        ring: Optional[dict] = None,
        now: float = 0.0,
    ) -> dict:
        """Plan one scan.

        Parameters
        ----------
        obstacles : (N, 2)
            Robot-frame obstacle points (x forward, y left), same semantics
            as ``core.extract_obstacles`` / the terrain local-ground API.
        guide : dict, optional
            ``{"angle": rad, "center_y": m or None, "bounded": bool}`` from
            upstream corridor / row-centreing logic.  ``None`` computes it
            from the obstacles via :func:`corridor_guide`.
        pose : (x, y, yaw), optional
            Odometry pose, kept for diagnostics / future anti-trap use.
        vel : (v, omega), optional
            Previous command; smoothness reference when no warm solution
            exists yet.
        field : dict, optional
            Prebuilt distance field (:func:`build_distance_field`); lets a
            future rolling local map feed the planner without re-rasterising.
        ring : dict, optional
            Prebuilt exact lower-bound clearance grid
            (:func:`build_exact_grid`); same idea for the hard collision
            test.
        """
        t_start = time.perf_counter()
        mp = self.mp
        p = self.p

        # Open space: same fast path as core (no planning needed).
        if obstacles is None or np.asarray(obstacles).size == 0:
            self._pop = None
            self._best = None
            return self._result(
                float(mp.v_max), 0.0, False, "open", 0.0,
                self._diag(t_start, 0, 0.0, 0.0, 0.0, 0.0, None, None, False))

        if field is None:
            field = build_distance_field(
                np.asarray(obstacles, dtype=np.float64),
                mp.map_x0, mp.map_x1, mp.map_y_lim, mp.cell_m,
                w_diag=mp.edt_w_diag, iters=mp.edt_iters)

        if guide is None:
            g_ang, c_y, bounded = corridor_guide(obstacles, p, mp)
            polyline = None
            speed_cap = None
        else:
            g_ang = float(guide.get("angle", 0.0))
            c_y = guide.get("center_y", None)
            bounded = bool(guide.get("bounded", c_y is not None))
            polyline = guide.get("polyline", None)
            speed_cap = guide.get("speed_cap", None)
        cg, sg = math.cos(g_ang), math.sin(g_ang)

        # ---- population ----------------------------------------------------
        # Fresh samples fill ALL slots first (uniform speed over
        # [0, v_max]; two-scale omega noise: the first segment carries the
        # aim / turn decision and is sampled widest), then the warm-start
        # population and the deterministic curvature arcs overwrite their
        # slots -- so no slot is ever left with uninitialised data.
        n_tot = mp.n_candidates if not self._degraded \
            else max(mp.n_keep + mp.n_keep // 2, mp.min_valid)
        ref_v, ref_w = (0.0, 0.0)
        if vel is not None:
            ref_v, ref_w = float(vel[0]), float(vel[1])
        elif self._best is not None:
            ref_v, ref_w = float(self._best[0, 0]), float(self._best[0, 1])

        have_warm = (self._pop is not None
                     and self._pop.shape[0] == mp.n_keep)
        used_warm = mp.n_keep if have_warm else 0
        n_arc = min(len(self._arc_kappas),
                    max(0, n_tot - (mp.n_keep if have_warm else 0)))
        ctrl = np.empty((n_tot, mp.n_ctrl, 2))
        sc = np.asarray(mp.fresh_seg_scale, dtype=np.float64)
        sc = np.concatenate(
            (sc, np.ones(max(0, mp.n_ctrl - sc.shape[0]))))[:mp.n_ctrl]
        sc = np.maximum(sc, 1.0)
        # Fresh v is UNIFORM over [0, v_max]: a ref-speed Gaussian biases
        # the sample cloud toward high speed, where high-curvature
        # corridor entries clip the inner wall; speed continuity is the
        # warm population's job (below).
        ctrl[:, :, 0] = self.rng.uniform(
            0.0, mp.v_max, size=(n_tot, mp.n_ctrl))
        ctrl[:, :, 1] = self.rng.normal(
            ref_w, mp.noise_sigma_omega * sc[None, :],
            size=(n_tot, mp.n_ctrl))
        if have_warm:
            # re-noise the surviving (warm-start) population, temperature-
            # scaled
            sig_v = mp.noise_sigma_v * mp.temperature
            sig_w = mp.noise_sigma_omega * mp.temperature
            ctrl[:mp.n_keep] = self._pop + self.rng.normal(
                0.0, 1.0, size=(mp.n_keep, mp.n_ctrl, 2)) * np.stack(
                    ([sig_v, sig_w]))[None, None, :]
        # curvature arcs as deterministic start candidates (denser kappa
        # sweep than the arc planner; kappa = 0 is the straight candidate):
        # at wheel-clamped max speed AND at a fixed low speed (the low
        # variants make high-curvature entries reachable).
        base = mp.n_keep if have_warm else 0
        for i, k in enumerate(self._arc_kappas[:n_arc]):
            vw = float(mp.v_max - p.k_outer_wheel * abs(k * mp.v_max))
            vw = max(0.0, min(mp.v_max, vw))
            ctrl[base + i, :, 0] = vw
            ctrl[base + i, :, 1] = k * vw
        for i, k in enumerate(self._arc_kappas[:n_arc]):
            j = base + n_arc + i
            if j >= n_tot:
                break
            ctrl[j, :, 0] = mp.low_arc_speed
            ctrl[j, :, 1] = k * mp.low_arc_speed
        # in-place pivots (max-rate heading slew at ~zero speed): at a
        # yawed corridor entry the nose can sit inside the body margin,
        # and no kappa <= plan_k_max arc swings it away in time; a
        # max-rate pivot sweeps the nose laterally at
        # omega_max * nose_m while the base barely advances.  The cost
        # normally keeps these in reserve; the hard validity mask
        # promotes them only when nothing else is body-clear.
        j = base + 2 * n_arc
        for pv in (0.0, mp.pivot_speed):
            for sgn in (1.0, -1.0):
                if j >= n_tot:
                    break
                ctrl[j, :, 0] = pv
                ctrl[j, :, 1] = sgn * mp.omega_max
                j += 1
        vp, wp = self._project(
            ctrl[:, :, 0], ctrl[:, :, 1])
        ctrl[:, :, 0] = vp
        ctrl[:, :, 1] = wp

        # ---- rollouts ------------------------------------------------------
        pos, yaw = self._rollout(ctrl)

        # ---- collision: rigorous lower-bound grid (point-to-cell-region
        # stamping, no query-time slack; band = one cell diagonal).  Hard
        # margin = body half-width: the footprint points (base/nose/rear)
        # are guaranteed never to touch an obstacle point; the core 0.34 m
        # reservation is enforced softly.  Chamfer field stays cost-only.
        hard_m = p.path_half_width
        cos_t = np.cos(yaw)
        sin_t = np.sin(yaw)
        pts_x = np.stack((
            pos[:, :, 0],
            pos[:, :, 0] + mp.nose_m * cos_t,
            pos[:, :, 0] - mp.rear_m * cos_t), axis=1)   # (N, 3, S)
        pts_y = np.stack((
            pos[:, :, 1],
            pos[:, :, 1] + mp.nose_m * sin_t,
            pos[:, :, 1] - mp.rear_m * sin_t), axis=1)
        if ring is None:
            ring = build_exact_grid(
                np.asarray(obstacles, dtype=np.float64),
                mp.map_x0, mp.map_x1, mp.map_y_lim,
                mp.ring_cell_m, hard_m)
        dpts = query_exact_grid(ring, pts_x, pts_y)      # (N, 3, S)
        # Two-tier hard check.  dpts layout: N candidates x 3 footprint
        # points (base/nose/rear) x S rollout steps.  The rollout has no
        # t=0 entry: its first state is already t = dt, so both tiers
        # cover the executed motion from its first integration step on.
        #
        # Primary tier: FULL-HORIZON validity -- when at least ``min_valid``
        # candidates are body-clear over the whole 1.6 s, the chosen
        # trajectory is hard-guaranteed end to end.
        # Secondary tier: at corridor entries the full horizon can be
        # temporarily unreachable for EVERY candidate (the corridor curves
        # away faster than any constant-kappa arc or the sampled profiles
        # follow it, and the lower-bound grid can additionally over-reject
        # by up to one cell diagonal of band).  The caller re-plans every
        # scan, so degrade to the EXECUTED window (one scan period + one
        # rollout step of margin) and mark the result ``partial_horizon``.
        # The window is re-tested with the EXACT spatial-hash distance
        # (:func:`_min_dist2_grid`; exact for margin < bin size), so it
        # carries a strict body-margin guarantee with no grid band, while
        # the full horizon keeps the cheaper banded grid test.
        valid = (dpts >= hard_m).all(axis=(1, 2))
        partial = False
        if int(valid.sum()) < mp.min_valid:
            exec_steps = max(1, int(round(0.1 / mp.dt_s))) + 1
            obs_xy2 = np.asarray(obstacles, dtype=np.float64)
            d2w = _min_dist2_grid(
                pts_x[:, :, :exec_steps].ravel(),
                pts_y[:, :, :exec_steps].ravel(),
                obs_xy2[:, 0], obs_xy2[:, 1], mp.exact_bin_m)
            d2w = d2w.reshape(n_tot, 3, exec_steps)
            valid = (d2w >= hard_m * hard_m).all(axis=(1, 2))
            partial = bool(int(valid.sum()) >= mp.min_valid)
        # field-based clearance (softer, base point only) for the cost
        d_fld = query_distance_field(field, pts_x, pts_y)   # (N, S, 3)

        # ---- costs ---------------------------------------------------------
        n, s = pos.shape[0], pos.shape[1]
        # progress: FINAL displacement along the guide (anti circle/U-turn/gap)
        lat = -pos[:, :, 0] * sg + pos[:, :, 1] * cg
        prog = (pos[:, -1, 0] * cg + pos[:, -1, 1] * sg)
        prog = np.clip(prog, -mp.progress_max_m, mp.progress_max_m)
        # lateral excursion: endpoint + a share of the maximum
        lat_end = np.abs(lat[:, -1])
        lat_max = np.abs(lat).max(axis=1)
        # clearance (saturated, mean over horizon, base-point distance)
        d_base = d_fld[:, :, 0]
        clr = (1.0 - np.minimum(d_base, mp.clearance_sat_m)
               / mp.clearance_sat_m) ** 2
        # centering at checkpoints, only when the corridor is bounded:
        # either both walls seen (center_y) or a corridor path polyline.
        chk = tuple(min(i, s - 1) for i in (s // 4, s // 2, 3 * s // 4))
        if bounded and (polyline is not None or c_y is not None):
            chk_pos = pos[:, chk, :]                       # (N, C, 2)
            if polyline is not None:
                off = _polyline_distance(
                    chk_pos.reshape(-1, 2),
                    np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
                ).reshape(n, len(chk))
            else:
                off = lat[:, chk] - c_y
            ctr = (off ** 2).mean(axis=1)
        else:
            ctr = np.zeros(n)
        # smoothness vs the previous solution (segment means)
        if self._best is not None:
            ref = self._best
        else:
            ref = np.stack((np.full(mp.n_ctrl, ref_v),
                             np.full(mp.n_ctrl, ref_w))).T
        dv = (ctrl - ref[None, :, :])
        smo = (dv ** 2).mean(axis=(1, 2))
        spin = (ctrl[:, :, 1] ** 2).mean(axis=1)

        cost = (
            -mp.w_progress * prog
            + mp.w_lateral * (lat_end + 0.3 * lat_max)
            + mp.w_clearance * clr.mean(axis=1)
            + mp.w_centering * ctr
            + mp.w_smooth * smo
            + mp.w_spin * spin
        )

        # ---- selection -----------------------------------------------------
        cost = np.where(valid, cost, np.inf)
        diag_extra = {"n_valid": int(valid.sum()),
                      "n_warm": used_warm, "n_candidates": n_tot}
        if int(valid.sum()) < mp.min_valid:
            reason = "no_valid" if not valid.any() else "too_few_valid"
            v_out, w_out = 0.0, 0.0
            # keep the population alive for the next scan
            self._pop, self._best = self._store(cost, ctrl, valid)
            res = self._result(v_out, w_out, True, reason, float(np.inf),
                                self._diag(t_start, n_tot, float(np.inf),
                                           float(np.inf), 0.0, 0.0, g_ang,
                                           c_y, bounded, diag_extra))
            self._budget(res)
            return res

        best = int(np.argmin(cost))
        v_out = float(ctrl[best, 0, 0])
        w_out = float(ctrl[best, 0, 1])
        if speed_cap is not None:
            cap = float(speed_cap)
            if cap > 0.0:
                v_out = float(np.clip(v_out, -cap, cap))
        self._pop, self._best = self._store(cost, ctrl, valid)
        # partial: the window was tested with the exact hash distance
        # (squared metres); otherwise the banded lower-bound grid.
        dmin_region = np.sqrt(d2w) if partial else dpts
        min_d = float(dmin_region[valid].min())
        prog_b = float(prog[best])
        res = self._result(
            v_out, w_out, False,
            "ok" if not partial else "partial_horizon",
            float(cost[best]),
            self._diag(t_start, n_tot, min_d, prog_b,
                       float(cost[valid].min()), float(cost[valid].max()),
                       g_ang, c_y, bounded, diag_extra),
            solution=ctrl[best].copy())
        self._budget(res)
        return res

    # -- bookkeeping ---------------------------------------------------------
    def _store(self, cost, ctrl, valid):
        mp = self.mp
        order = np.argsort(cost, kind="stable")
        order = order[valid[order]]
        top = order[:mp.n_keep]
        return ctrl[top].copy(), ctrl[top[0]].copy() if top.size else None

    def _diag(self, t_start, n_tot, min_d, prog, cmin, cmax, g_ang,
              c_y, bounded, extra=None):
        d = {
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            "n_candidates": n_tot,
            "min_dist": min_d,
            "progress": prog,
            "cost_min": cmin,
            "cost_max": cmax,
            "guide_angle": g_ang,
            "center_y": c_y,
            "bounded": bounded,
        }
        if extra:
            d.update(extra)
        return d

    def _budget(self, res):
        mp = self.mp
        self._recent_ms.append(res["diag"]["elapsed_ms"])
        if len(self._recent_ms) >= 3:
            recent = list(self._recent_ms)[-3:]
            if all(t > mp.time_budget_ms for t in recent):
                self._degraded = True
                res["diag"]["degraded"] = True
            elif all(t < mp.time_budget_ms * 0.6 for t in recent):
                self._degraded = False

    def _result(self, v, w, fallback, reason, cost, diag,
               solution=None):
        return {
            "v": v,
            "omega": w,
            "fallback": bool(fallback),
            "reason": reason,
            "cost": cost,
            "diag": diag,
            "solution": solution,  # (K, 2) best controls, None when fallback
        }

    # -- shared offline API (offline_api.PlannerLike) -------------------------
    def compute(
        self,
        stamp: float,
        obstacles,
        map_snapshot=None,
        corridor_path=None,
        pose: Optional[np.ndarray] = None,
        pose_trail=None,
        params=None,
    ):
        """One controller step in the shared offline API shape.

        Matches the ``PlannerLike`` protocol of ``offline_api``: accepts
        ``Obstacles`` (or a raw (N, 2) array), an optional ``MapSnapshot``
        (occupied robot-frame cell centres, treated as obstacle points,
        confidence >= 0.5), an optional ``CorridorPath`` guide (local
        centreline; its ``speed_limit_hint`` caps |v|), plus odometry pose /
        trail (trail kept for diagnostics / future anti-trap use -- never
        read as ground truth).  Returns a ``PlannerOutput``-compatible
        object (the contract dataclass when ``offline_api`` is importable).
        ``pose_trail``/``pose`` are NOT used to infer the world layout.
        """
        if params is not None and ControllerParams is not None \
                and isinstance(params, ControllerParams):
            self.p = params
            self.mp.v_max = min(self.mp.v_max, self.p.max_speed)
            self.mp.omega_max = min(self.mp.omega_max, self.p.max_turn_rate)
        obs_xy = np.asarray(
            getattr(obstacles, "xy", obstacles), dtype=np.float64
        ).reshape(-1, 2)
        parts = []
        if map_snapshot is not None:
            mxy = np.asarray(
                getattr(map_snapshot, "xy", np.empty((0, 2))),
                dtype=np.float64).reshape(-1, 2)
            conf = getattr(map_snapshot, "confidence", None)
            if conf is not None:
                conf = np.asarray(conf, dtype=np.float64).reshape(-1)
                mxy = mxy[conf >= 0.5]
            if mxy.size:
                parts.append(mxy)
        if parts:
            obs_xy = np.vstack((obs_xy, *parts)) if obs_xy.size \
                else np.concatenate(parts)
        guide = guide_from_path(corridor_path) \
            if corridor_path is not None else None
        res = self.plan(
            obs_xy, guide=guide, pose=pose, vel=None, now=float(stamp))
        out = _planner_output_cls()
        cost = res["cost"]
        return out(
            stamp=float(stamp),
            v=float(res["v"]),
            omega=float(res["omega"]),
            source="mppi",
            valid=not res["fallback"],
            cost=None if cost in (None, float("inf"), float("-inf")) else cost,
            runtime_ms=float(res["diag"]["elapsed_ms"]),
            fallback=bool(res["fallback"]),
            debug={**res["diag"], "reason": res["reason"]},
        )


# ---------------------------------------------------------------------------
# Convenience wrapper (the API the integration round will call)
# ---------------------------------------------------------------------------

def make_command(
    obstacles: np.ndarray,
    params: Optional[ControllerParams] = None,
    mppi: Optional[MppiParams] = None,
    guide: Optional[dict] = None,
    pose: Optional[np.ndarray] = None,
    vel: Optional[tuple[float, float]] = None,
    field: Optional[dict] = None,
    state: Optional[dict] = None,
    now: float = 0.0,
) -> dict:
    """One-shot helper: plan a (v, omega) command for one scan.

    Returns the :meth:`MppiPlanner.plan` dict plus ``"solution"`` (the
    executed first segment) so callers can thread it into the next scan's
    ``vel``/warm start.  ``state`` may hold a previous full ``result``.
    """
    planner = MppiPlanner(params, mppi)
    if state and "planner" in state:
        planner = state["planner"]
    res = planner.plan(
        obstacles, guide=guide, pose=pose, vel=vel, field=field, now=now)
    res["planner"] = planner
    res["solution"] = (res["v"], res["omega"])
    return res
