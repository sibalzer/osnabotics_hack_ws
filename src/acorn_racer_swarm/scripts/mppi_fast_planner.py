#!/usr/bin/env python3
"""Fast MPPI local planner (``planner="mppi_fast"``).

The opt-in fast port of :mod:`mppi_planner` (see
``test/plans/mppi_fast_profile.md``): the same MPPI algorithm, the same
:class:`MppiParams` (imported, never redefined), the same
``plan()`` result contract and the same two-tier hard collision check --
but with the per-frame hotspots (ring stamping, chamfer field, rollout
integration, population sampling, grid queries, allocation) made
vectorized / cached / lower-bit-width where provably safe.

The module-level builder functions live HERE (in this namespace) so the
fast planner can evolve them without touching :mod:`mppi_planner`; the
old module is imported read-only and its ``MppiParams`` / helpers are
shared.  The local bindings start as aliases of the reference
implementation and the performance commits (plan section 8) replace them
one at a time behind the safety / determinism / quality checks:
commit 4 already replaced ``build_exact_grid`` (cached ring context +
window prefilter + chunked constant-bound stamping; same contract,
decision-equivalent values, see its docstring) and turned the
planner's per-frame templates into cached values and its work arrays
into bounded reusable buffers -- no math change, so the fast arm stays
bit-identical to the old arm through commit 4.  Commit 5 replaces the
exact-grid query with the decision-equivalent SQUARED form
(:func:`_query_exact_d2`) and the rollout loop with its closed-form
cumsum form: the values change by ~1 ulp in float64 (analytically
identical midpoint scheme, different addition order), so the arm is NO
LONGER bit-identical to the old arm -- per-arm determinism, the
2564-frame clearance checks and the quality scenes of plan section 8
carry the guarantee from here on.  Commit 6 moves the SOFT chamfer
clearance field to float32 (in-place zero-allocation iteration, cached
saturation value; it feeds only the saturated clearance cost -- the
hard collision test stays on the float64 exact grid; f32 rounding at
the ~5 m field scale is ~1e-6 m, a ~1e-5 cost perturbation; see the
field section banner for the full analysis).  Commit 7 draws fresh
samples only for the trailing fresh block (the warm population and the
deterministic arcs / pivots no longer receive draws that get
overwritten); the RNG stream shifts vs the reference, which plan
section 8.7 reserves to the new mode.  Commit 8 adopts the
sample-budget study's winner (plan section 8.8, results/mppi_fast/
study_budget_n.{json,txt}) as the flag's own default: the default
construction now starts at ``n_candidates=360`` (240 warm + 60 arc +
60 low, zero fresh draws) instead of the shared reference default of
480 -- 360 is also the budget-degrade target
``max(n_keep + n_keep//2, min_valid)``, so at the default the degrade
is a no-op by design.  Explicit ``mppi=`` constructions and the old
``mppi`` arm keep the reference default of 480; restoring 480 as the
fast default is a one-line change (see the plan's section 14 table).

Opt-in only: ``core.ControllerCore(planner="mppi_fast")``.  The default
``"arc"`` and the old ``"mppi"`` arm are untouched.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

import numpy as np

try:  # same ControllerParams as the rest of the package (no new dependency)
    from .core import ControllerParams  # type: ignore
except ImportError:  # pragma: no cover - flat layout / direct execution
    try:
        from core import ControllerParams  # type: ignore
    except ImportError:  # pragma: no cover - bare script, no package on path
        ControllerParams = None  # type: ignore

try:  # the reference module (shared MppiParams + helpers; imported read-only)
    from . import mppi_planner as _M  # type: ignore
except ImportError:  # pragma: no cover - installed script mode
    try:
        import mppi_planner as _M  # type: ignore
    except ImportError:  # pragma: no cover - bare script, no package on path
        _M = None  # type: ignore

# Shared offline API compatibility: re-exported from the reference module
# (offline_api is NOT imported here -- the module's import allow-list is
# numpy + stdlib + the reference module + core, see test_mppi_fast.py).
if _M is None:  # pragma: no cover - needs the reference module
    raise ImportError("mppi_fast_planner needs mppi_planner (shared MppiParams)")

# MppiParams is SHARED (imported, never redefined/mutated here).
MppiParams = _M.MppiParams
_planner_output_cls = _M._planner_output_cls

# ---------------------------------------------------------------------------
# Grid / field / guide builders.
#
# Aliases of the reference mppi_planner functions, EXCEPT build_exact_grid
# (commit 4), the exact-grid query (commit 5: the reference
# query_exact_grid is replaced by the decision-equivalent SQUARED form
# :func:`_query_exact_d2` below) and the SOFT chamfer clearance field
# (commit 6: local float32 definitions below replace the reference's
# build_distance_field / query_distance_field aliases).  The old module
# stays the reference and is never modified.
# ---------------------------------------------------------------------------

_min_dist2_grid = _M._min_dist2_grid               # stays float64 (exact tier 2)
corridor_guide = _M.corridor_guide                 # perf: cached headings
_polyline_distance = _M._polyline_distance
guide_from_path = _M.guide_from_path

# ---------------------------------------------------------------------------
# Chamfer distance field (SOFT clearance cost only) -- float32, in-place,
# zero per-iteration allocation (commit 6; was an alias of the reference
# float64 build_distance_field / query_distance_field, whose chamfer loop
# materialised 8 fresh f64 temporaries per iteration and recomputed the
# saturation inside every query).
#
# Safety: the field NEVER enters the hard collision test (that reads the
# exact grid / _query_exact_d2 and _min_dist2_grid, both still float64);
# it feeds only the saturated clearance cost
#     clr = (1 - min(d, clearance_sat_m) / clearance_sat_m)^2   (sat 2.5 m)
# with d_base = d_fld[:, :, 0] (the 3 footprint points at the FIRST step).
# Field values are in metres, bounded by the field half-diagonal
# (~5.1 m at the 0.15 m cell size); the f32 ulp at 5.1 m is ~2.4e-7 m, so
# per-cell rounding over the ~70 propagation relaxations stays well under
# 1e-5 m => |deltas in clr| <= 2/2.5 * 1e-5 ~ 1e-5 cost units, i.e. 4-5
# orders below any real candidate-to-candidate cost difference.  No hard
# decision can change; the field dict never leaves plan() (the returned
# result carries only v/omega/fallback/reason/cost/diag/solution).
#
# Iteration semantics: SAME relaxation metric, weights (orthogonal 1.0,
# diagonal w_diag) and pass structure as the reference
# _M._chamfer_l2_lower -- each body is one forward sweep (up / left /
# up-left / up-right views snapshotted from the pre-update d, applied in
# that order) plus one backward sweep (down / right / down-left /
# down-right views snapshotted AFTER the forward updates, applied in
# that order).  The in-place form applies each add+minimum pair
# immediately, reusing the shared f32 scratch buffers of
# :func:`_chamfer_bufs` instead of snapshotting 8 fresh temporaries;
# every pair is the same edge relaxation, values only decrease, and
# after `iters` passes the Bellman-Ford induction gives
# x[i] <= shortest path with <= iters edges (<= 60 hops on the ~61x81
# grid) == the exact chamfer metric, while x[i] >= the true metric
# always -- so both forms converge to the same field up to f32 rounding
# (verified empirically on capture frames, see the commit evidence).
# ---------------------------------------------------------------------------

# (d, up, left, up-left, up-right) scratch buffers per grid shape: the 8
# shifted+weighted views of one chamfer iteration materialise into the
# shared f32 arrays instead of 8 fresh f64 temporaries.
_CHAMFER_BUF_CACHE: dict = {}


def _chamfer_bufs(ny: int, nx: int) -> tuple:
    bufs = _CHAMFER_BUF_CACHE.get((ny, nx))
    if bufs is None:
        d = np.empty((ny, nx), dtype=np.float32)
        u = np.empty((ny - 1, nx), dtype=np.float32)
        l = np.empty((ny, nx - 1), dtype=np.float32)
        ul = np.empty((ny - 1, nx - 1), dtype=np.float32)
        ur = np.empty((ny - 1, nx - 1), dtype=np.float32)
        bufs = (d, u, l, ul, ur)
        _CHAMFER_BUF_CACHE[(ny, nx)] = bufs
    return bufs


def _chamfer_l2_lower_f32(occ: np.ndarray, w_diag: float,
                          iters: int) -> np.ndarray:
    """Float32 8-direction chamfer distance transform, in CELL units.

    Same metric, weights (orthogonal 1.0, diagonal ``w_diag``) and
    iteration semantics as the reference ``_M._chamfer_l2_lower`` (see
    the section banner); differs in float32 arithmetic and zero
    per-iteration allocations (the 8 shifted+weighted views materialise
    into the shared f32 scratch buffers of :func:`_chamfer_bufs`).
    """
    d, u, l, ul, ur = _chamfer_bufs(occ.shape[0], occ.shape[1])
    d[...] = np.inf
    d[occ] = 0.0
    w = np.float32(w_diag)
    one = np.float32(1.0)
    for _ in range(iters):
        # forward sweep (views snapshotted from the pre-update d)
        np.add(d[:-1, :], one, out=u)
        np.minimum(d[1:, :], u, out=d[1:, :])
        np.add(d[:, :-1], one, out=l)
        np.minimum(d[:, 1:], l, out=d[:, 1:])
        np.add(d[:-1, :-1], w, out=ul)
        np.minimum(d[1:, 1:], ul, out=d[1:, 1:])
        np.add(d[:-1, 1:], w, out=ur)
        np.minimum(d[1:, :-1], ur, out=d[1:, :-1])
        # backward sweep (views snapshotted AFTER the forward updates)
        np.add(d[1:, :], one, out=u)
        np.minimum(d[:-1, :], u, out=d[:-1, :])
        np.add(d[:, 1:], one, out=l)
        np.minimum(d[:, :-1], l, out=d[:, :-1])
        np.add(d[1:, 1:], w, out=ul)
        np.minimum(d[:-1, :-1], ul, out=d[:-1, :-1])
        np.add(d[1:, :-1], w, out=ur)
        np.minimum(d[:-1, 1:], ur, out=d[:-1, 1:])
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
    """Rasterise robot-frame obstacle points and compute a chamfer
    distance field (in METRES) to the occupied cells -- the same
    contract as :func:`mppi_planner.build_distance_field` (chamfer
    metric UNDERESTIMATES L2; distance to the occupied cell's origin,
    not the dot inside it; cost-only, never the hard collision test).

    COMMIT-6: ``dist`` is float32 (see the section banner for the error
    analysis) and the dict gains one key, ``"sat"``: the saturated
    out-of-window value (the field max, floored at 10.0 m) cached HERE
    so the query does not re-scan the grid on every call.
    """
    obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 2)
    obstacles = obstacles[np.isfinite(obstacles).all(axis=1)]
    nx = int(math.ceil((x1 - x0) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    occ = np.zeros((ny, nx), dtype=bool)
    if obstacles.size:
        ox, oy = obstacles[:, 0], obstacles[:, 1]
        # nearest cell (round, not floor): a dot on the upper/right edge
        # of a cell belongs to that cell, not to its lower-left neighbour
        ix = np.floor((ox - x0) / cell + 0.5).astype(np.int64)
        iy = np.floor((oy + y_lim) / cell + 0.5).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        occ[iy[ok], ix[ok]] = True        # occ is (ny, nx)
    if iters is None:
        iters = max(nx, ny)
    dist = _chamfer_l2_lower_f32(occ, w_diag, iters) * np.float32(cell)
    return {"dist": dist,
            "sat": float(max(dist.max(initial=0.0), 10.0)),
            "x0": x0, "y0": -y_lim, "nx": nx, "ny": ny, "cell": cell}


def query_distance_field(
    field: dict,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Field value at point arrays (x, y): chamfer distance (metres) to
    the nearest occupied cell, saturated outside the window -- the same
    contract as :func:`mppi_planner.query_distance_field` (can read
    below the true L2 clearance; clearance-cost use only).

    COMMIT-6: reads the float32 field of the local
    :func:`build_distance_field` and its CACHED ``"sat"`` value (the
    reference recomputes ``dist.max(initial=0.0)`` inside every call);
    out-of-window points get the same saturated value as the reference's
    ``max(sat, 10.0)`` (the cached sat is already floored at 10.0).
    Returns float64 with exactly the input shape (plan() queries the
    (N, 3, S) footprint layout; d_base = d_fld[:, :, 0] is the 3
    footprint points at the FIRST step).  A reference-built field (no
    ``"sat"`` key) is accepted too, at the reference's per-call
    recompute cost.
    """
    cell = field["cell"]
    ix = np.floor((x - field["x0"]) / cell).astype(np.int64)
    iy = np.floor((y - field["y0"]) / cell).astype(np.int64)
    nx, ny = field["nx"], field["ny"]
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    d = field["dist"][iy, ix].astype(np.float64)
    sat = field.get("sat")
    if sat is None:  # reference-built field (no cached saturation)
        sat = float(max(field["dist"].max(initial=0.0), 10.0))
    return np.where(inside, d, sat)


def _query_exact_d2(grid: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-point SQUARED lower-bound clearance (m^2) from the exact grid
    (commit 5, replaces the reference :func:`mppi_planner.query_exact_grid`
    in this module).

    Same index handling as the reference: floor with the +1e-12 cell ulp
    guard, clip to the window, and the inside mask -- points outside the
    window (or in unstamped cells) read ``inf`` (free), so the inf set is
    identical to the reference's.  The reference additionally returns
    ``sqrt(max(d2, 0))`` behind a final ``np.where``; the stored values are
    >= 0, so the margin decision ``d >= m`` is EXACTLY equivalent to
    ``d2 >= m^2`` (decision-equivalent, no quality change) -- and the
    sqrt/maximum pass over the whole (N, 3, S) footprint array is skipped
    (the reference's final np.where(inside & isfinite, d, inf) maps the
    same cells to inf: unstamped cells store inf here as well).
    """
    cell = grid["cell"]
    x0, y0 = grid["x0"], grid["y0"]
    # +1e-12 cell absorbs float ulp in the boundary quotient (it can land
    # an ulp low); same rule as the reference query_exact_grid.
    ix = np.floor((x - x0) / cell + 1e-12).astype(np.int64)
    iy = np.floor((y - y0) / cell + 1e-12).astype(np.int64)
    nx, ny = grid["nx"], grid["ny"]
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    d2 = grid["d2"][iy, ix]
    return np.where(inside, d2, np.inf)

# ---------------------------------------------------------------------------
# build_exact_grid -- LOCAL fast definition since commit 4 (was an alias of
# _M.build_exact_grid): cached ring context + obstacle prefilter (window
# +/- R) + chunked stamps with constant-bound clip.  Same contract and
# per-cell values (to float rounding); see its docstring for the safety
# proof and the verification against the reference.
# ---------------------------------------------------------------------------

# (chunk x ring pairs) per stamp iteration: keeps the (chunk x M) stamp
# temporaries to a few MB regardless of the per-frame obstacle count.
_STAMP_CHUNK_PAIRS = 65536

_RING_CTX_CACHE: dict = {}


def _ring_ctx(cell: float, margin: float,
             guard_m: float) -> dict:
    """Offset table for the ring stamping (module-level cache).

    Depends only on (cell, margin, guard_m); the reference rebuilds the
    same table inside every build_exact_grid call.  Bit-identical to the
    reference computation (same formulas, same operations).
    """
    key = (cell, margin, guard_m)
    ctx = _RING_CTX_CACHE.get(key)
    if ctx is None:
        half_diag = math.sqrt(2.0) * 0.5 * cell
        R = margin + half_diag + guard_m
        m = int(math.ceil(R / cell)) + 2
        ra = np.arange(-m, m + 1)
        gap = np.maximum(0.0, (np.abs(ra) - 1) * cell)
        can = np.hypot(gap[:, None], gap[None, :]) < R
        a_sel, b_sel = np.nonzero(can)
        # OFFSET VALUES (ra-mapped), exactly like the reference:
        # a_off, b_off = ra[a_sel], ra[b_sel]
        a_off, b_off = ra[a_sel], ra[b_sel]
        ctx = {"R": R, "m": m, "M": int(a_off.shape[0]),
               "a_off": a_off, "b_off": b_off}
        _RING_CTX_CACHE[key] = ctx
    return ctx


def build_exact_grid(
    obstacles: np.ndarray,
    x0: float,
    x1: float,
    y_lim: float,
    cell: float,
    margin: float,
    guard_m: float = 1e-3,
) -> dict:
    """Fast port of :func:`mppi_planner.build_exact_grid` (commit 4).

    Returns the same ``{"d2", "x0", "y0", "nx", "ny", "cell"}`` dict with
    the same contract: ``d2`` is a rigorous per-cell LOWER bound (squared
    metres) on the point-to-region clearance, and the stored value of any
    cell whose margin matters (value < margin^2) is identical to the
    reference's.  Differences vs the reference implementation:

    * the offset ring table is CACHED at module level (keyed on
      (cell, margin, guard_m)) instead of rebuilt per call;
    * an obstacle PREFILTER drops points farther than
      ``R = margin + half-diagonal + guard_m`` from the window.  Safety:
      for a dropped point p, dist(p, window) > R > margin, hence
      dist(p, cell region) > margin for EVERY window cell c -- p can
      never be the margin decider of any cell, so its absence cannot
      flip a single query decision (the query only ever depends on
      values < margin^2 < R^2);
    * stamps are CHUNKED over obstacles so the (chunk x M) temporaries
      stay bounded (a few MB) instead of one (N x M) per frame;
    * the point-to-clamped-region distance uses
      ``|clip(A, 0, cell) - A|`` with CONSTANT clip bounds per side
      (no lx/rx/ly/ry temporaries).

    Verified against the reference on real capture frames (ulpscale
    agreement where both grids are finite; the inf sets differ only on
    prefilter-legal boundary cells, all > R^2; margin-decision
    equivalent at margin^2 on every sampled cell -- see
    test/plans/mppi_fast_profile.md).
    """
    obs = np.asarray(obstacles, dtype=np.float64).reshape(-1, 2)
    obs = obs[np.isfinite(obs).all(axis=1)]
    nx = int(math.ceil((x1 - x0) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    ctx = _ring_ctx(cell, margin, guard_m)
    R = ctx["R"]
    # prefilter: only obstacles within R of the window can stamp a
    # decision-relevant value (see docstring)
    keep = ((obs[:, 0] >= x0 - R) & (obs[:, 0] <= x1 + R)
            & (obs[:, 1] >= -y_lim - R) & (obs[:, 1] <= y_lim + R))
    obs = obs[keep]
    d2 = np.full(nx * ny, np.inf)
    if obs.size:
        a_off = ctx["a_off"]
        b_off = ctx["b_off"]
        M = ctx["M"]
        ox, oy = obs[:, 0], obs[:, 1]
        # own cell of each obstacle point (floor is exact over the
        # offset span by construction of m)
        ipx = np.floor((ox - x0) / cell).astype(np.int64)
        ipy = np.floor((oy + y_lim) / cell).astype(np.int64)
        n = obs.shape[0]
        n_chunk = max(1, _STAMP_CHUNK_PAIRS // M)
        for i in range(0, n, n_chunk):
            oxc = ox[i:i + n_chunk]
            oyc = oy[i:i + n_chunk]
            a = a_off[None, :] + ipx[i:i + n_chunk][:, None]
            b = b_off[None, :] + ipy[i:i + n_chunk][:, None]
            inx = (a >= 0) & (a < nx)
            iny = (b >= 0) & (b < ny)
            ac = np.where(inx, a, 0)
            bc = np.where(iny, b, 0)
            # squared distance p -> clamped cell REGION, per (p, cell).
            # A = ox - lx (lx = x0 + ac*cell; rx = lx + cell).  In the
            # three regions of A:  A < 0  -> dx = lx - ox = -A;
            #  0 <= A <= cell  -> dx = 0;  A > cell  -> dx = ox - rx =
            #  A - cell.  All three are exactly |clip(A, 0, cell) - A|,
            # one 3-arg clip against CONSTANT bounds (no lx/rx/ly/ry
            # arrays).  NOTE: the naive two-endpoint form clip(A,
            # A-cell, 0) is WRONG for A > cell (numpy clamps to 0, not
            # to A - cell) -- do not "simplify" it back.
            ax = ac * cell
            A = oxc[:, None] - x0 - ax
            dx = np.abs(np.clip(A, 0.0, cell) - A)
            ay = bc * cell
            A2 = oyc[:, None] + y_lim - ay
            dy = np.abs(np.clip(A2, 0.0, cell) - A2)
            dd2 = dx * dx + dy * dy
            dd2 = np.where(inx & iny, dd2, np.inf)
            np.minimum.at(d2, (bc * nx + ac).ravel(), dd2.ravel())
    return {"d2": d2.reshape(ny, nx), "x0": x0, "y0": -y_lim,
            "nx": nx, "ny": ny, "cell": cell}


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class MppiFastPlanner:
    """Fast vectorized MPPI local planner with warm start and hard collision.

    Same interface as :class:`mppi_planner.MppiPlanner`: one
    :meth:`plan` call per lidar scan with the current robot-frame
    obstacles; the returned ``solution`` (K, 2) piecewise-constant
    controls is kept internally for the next warm start.  Nothing is
    persisted between scans except the running population (no route, no
    map, no waypoints).

    Since commit 7: the per-frame templates (fresh-sample segment scale,
    checkpoint indices, rollout step map) are cached in :meth:`__init__`
    and the work arrays (ctrl / pos / yaw / footprint points) are
    bounded buffers reused across plan() calls; the obstacles are
    normalized once per scan; the exact grid uses the fast local
    :func:`build_exact_grid` and is queried in SQUARED form
    (:func:`_query_exact_d2`); the rollout is the closed-form cumsum of
    the reference midpoint loop; the SOFT chamfer clearance field is
    float32 with zero-allocation in-place iteration and a cached
    saturation value (cost-only: the hard collision test stays on the
    float64 exact grid and _min_dist2_grid); and the sampling is
    warmstart-aware -- fresh draws fill only the trailing fresh block,
    the warm population and the deterministic arcs / pivots are written
    by their own loops (the RNG stream shifts vs the reference, which
    plan section 8.7 reserves to the new mode).  Commit 8 sets the
    default construction to ``n_candidates=360`` (plan section 8.8
    study; 360 is also the degrade target, so at the default the
    degrade is a no-op by design -- explicit ``mppi=`` constructions
    and the old arm keep the reference default of 480).  From commit 5
    the arm
    is no longer bit-identical to the old ``mppi`` arm (float64 ulp-level
    differences from the addition order; commit 6 adds float32 rounding
    of the cost-only field); the guarantees are per-arm determinism
    (budget-off double replay), the 2564-frame clearance checks and the
    quality scenes.
    """

    def __init__(
        self,
        params: Optional[ControllerParams] = None,
        mppi: Optional[MppiParams] = None,
    ):
        if ControllerParams is None:  # pragma: no cover
            raise ImportError("mppi_fast_planner needs core.ControllerParams")
        self.p = params or ControllerParams()
        if mppi is None:
            # COMMIT-8 (plan section 8.8 study, results/mppi_fast/
            # study_budget_n.{json,txt}): the fast flag's own default is
            # n_candidates=360 -- 240 warm + 60 arc + 60 low, zero fresh
            # draws -- the same population the time-budget degrade path
            # falls to.  Adopted on clear non-inferiority vs the shared
            # reference default of 480 (one FEWER arc fallback, zero
            # clearance/bounds/sheep/mp_fb violations on 2564 frames,
            # planner p95 ~5 ms lower; 400 loses 1.47 m on tight_hairpin
            # and 320 gets stuck there, so neither was adopted).  The
            # shared reference MppiParams keeps its 480 default for the
            # old arm and for explicit constructions.
            mppi = MppiParams(n_candidates=360)
        self.mp = mppi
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
        # COMMIT-4 (perf): cached templates (depend only on immutable mp
        # fields; the reference recomputes them every frame) and bounded
        # per-frame work buffers, reused across plan() calls and sized to
        # the maximum candidate count.  plan() still writes every used
        # slot, and the only per-frame copies OUT of the planner remain
        # ``solution`` and the warm-start population (_store copies both).
        sc = np.asarray(mp.fresh_seg_scale, dtype=np.float64)
        sc = np.concatenate(
            (sc, np.ones(max(0, mp.n_ctrl - sc.shape[0]))))[:mp.n_ctrl]
        self._fresh_scale = np.maximum(sc, 1.0)
        self._chk = tuple(
            min(i, self.n_steps - 1)
            for i in (self.n_steps // 4, self.n_steps // 2,
                      3 * self.n_steps // 4))
        # COMMIT-5: rollout step -> (control index, half-step remainder)
        # for the closed-form midpoint rollout (see _rollout).
        ar = np.arange(self.n_steps)
        self._roll_s = ar // self.n_per_ctrl
        self._roll_r = ar % self.n_per_ctrl
        n_max = max(mp.n_candidates, mp.n_keep + mp.n_keep // 2,
                    mp.min_valid)
        self._n_max = n_max
        self._ctrl = np.empty((n_max, mp.n_ctrl, 2))
        self._pos = np.empty((n_max, self.n_steps, 2))
        self._yaw = np.empty((n_max, self.n_steps))
        self._pts_x = np.empty((n_max, 3, self.n_steps))
        self._pts_y = np.empty((n_max, 3, self.n_steps))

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
        """Integrate (N, K, 2) piecewise-constant controls (midpoint).

        Returns positions (N, n_steps, 2) and yaws (N, n_steps) as VIEWS
        of the planner's bounded work buffers (safe: every plan()
        overwrites all slots it uses before the next frame; the stored
        population copies are made from ``ctrl`` in _store).

        COMMIT-5: closed form of the reference's per-half-step midpoint
        loop.  The loop advances th by w_s*dt per HALF-STEP (two
        0.5*w*dt updates), i.e. by n_per_ctrl*w_s*dt per control.  With
        C_s = sum_{k<=s} w_k (inclusive cumsum over the K controls) and
        rollout step i = (s, r) (s = control index,
        r = half-step 0..n_per_ctrl-1), the reference loop's state is
        exactly:

          yaw[i]   = dt * (n_per_ctrl*C_s - (n_per_ctrl-1-r) * w_s)
                     (th after half-step r)
          angle[i] = dt * (n_per_ctrl*C_s - (n_per_ctrl-0.5-r) * w_s)
                     (midpoint heading used for the position increment)
          pos[i]   = cumulative sum of v_s * dt * cos/sin(angle[i])

        i.e. the SAME midpoint scheme, vectorised: one cumsum over K
        plus two cumsums over S per axis, instead of 2*S python-level
        loop iterations.  The addition ORDER differs from the loop (a
        cumsum over K grouped terms vs S sequential half-step updates),
        so the values can differ from the reference rollout by ~1 ulp in
        float64 -- analytically identical, per plan section 8 (float64
        accuracy is the bar; bit-identity to the old arm ends at commit 5
        and per-arm determinism + the clearance/quality checks carry the
        guarantee from here on).  Verified against the reference loop on
        30 random (N, K, 2) clouds: worst relative position difference
        ~2e-15 (ulp scale).
        """
        n = ctrl.shape[0]
        dt = self.mp.dt_s
        npc = self.n_per_ctrl
        v = ctrl[:, :, 0]
        w = ctrl[:, :, 1]
        C = np.cumsum(w, axis=1)                  # (N, K) inclusive
        s = self._roll_s
        r = self._roll_r
        w_s = w[:, s]                             # (N, S)
        C_s = C[:, s]                             # (N, S)
        ang = dt * (npc * C_s - (npc - 0.5 - r) * w_s)  # midpoints
        pos = self._pos[:n]
        pos[:, :, 0] = np.cumsum(v[:, s] * dt * np.cos(ang), axis=1)
        pos[:, :, 1] = np.cumsum(v[:, s] * dt * np.sin(ang), axis=1)
        self._yaw[:n] = dt * (npc * C_s - (npc - 1 - r) * w_s)
        return pos, self._yaw[:n]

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

        # COMMIT-4: one normalization of the scan (the reference
        # asarray()s it up to four times below); every consumer takes the
        # same array (asarray on an ndarray is a no-op view).
        obs = np.asarray(obstacles, dtype=np.float64)

        if field is None:
            field = build_distance_field(
                obs,
                mp.map_x0, mp.map_x1, mp.map_y_lim, mp.cell_m,
                w_diag=mp.edt_w_diag, iters=mp.edt_iters)

        if guide is None:
            g_ang, c_y, bounded = corridor_guide(obs, p, mp)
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
        # COMMIT-7 (warmstart-aware sampling): fresh samples fill ONLY
        # the trailing contiguous fresh block -- the warm-start
        # population and the deterministic curvature arcs / pivots
        # occupy the leading rows and are written by their loops
        # below.  Before this commit every row got a fresh draw that
        # was then overwritten for those slots, wasting
        # n_tot - n_det uniform + normal draws per frame.  The RNG
        # stream therefore shifts vs the reference (plan section 8.7:
        # the fast arm is a new mode; the old mppi arm is untouched).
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
        # COMMIT-7: deterministic leading rows, counted with the SAME
        # clamps as the fill loops below: n_arc max-speed arcs, n_low
        # low-speed arcs, n_piv pivots -- the fresh block is the tail
        # after base + n_arc + n_low + n_piv (n_fresh >= 0 by the
        # clamps; every slot is written exactly once).
        base = mp.n_keep if have_warm else 0
        n_low = min(n_arc, max(0, n_tot - base - n_arc))
        n_piv = min(4, max(0, n_tot - base - 2 * n_arc))
        n_fresh = n_tot - base - n_arc - n_low - n_piv
        # COMMIT-4: bounded buffer (n_tot <= _n_max always: the degraded
        # count is n_keep + n_keep//2 <= n_candidates).
        ctrl = self._ctrl[:n_tot]
        sc = self._fresh_scale
        # Fresh v is UNIFORM over [0, v_max]: a ref-speed Gaussian biases
        # the sample cloud toward high speed, where high-curvature
        # corridor entries clip the inner wall; speed continuity is the
        # warm population's job (below).
        if n_fresh > 0:
            fs = base + n_arc + n_low + n_piv
            ctrl[fs:n_tot, :, 0] = self.rng.uniform(
                0.0, mp.v_max, size=(n_fresh, mp.n_ctrl))
            ctrl[fs:n_tot, :, 1] = self.rng.normal(
                ref_w, mp.noise_sigma_omega * sc[None, :],
                size=(n_fresh, mp.n_ctrl))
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
        # variants make high-curvature entries reachable); `base` was
        # computed above (commit 7).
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
        # COMMIT-4: _rollout integrates in place into the bounded work
        # buffers and returns views of them (see its docstring).
        pos, yaw = self._rollout(ctrl)

        # ---- collision: rigorous lower-bound grid (point-to-cell-region
        # stamping, no query-time slack; band = one cell diagonal).  Hard
        # margin = body half-width: the footprint points (base/nose/rear)
        # are guaranteed never to touch an obstacle point; the core 0.34 m
        # reservation is enforced softly.  Chamfer field stays cost-only.
        hard_m = p.path_half_width
        cos_t = np.cos(yaw)
        sin_t = np.sin(yaw)
        # COMMIT-4: footprint points into bounded buffers (no per-frame
        # stack allocation); layout identical to the np.stack reference.
        pts_x = self._pts_x[:n_tot]
        pts_y = self._pts_y[:n_tot]
        pts_x[:, 0] = pos[:, :, 0]
        pts_x[:, 1] = pos[:, :, 0] + mp.nose_m * cos_t
        pts_x[:, 2] = pos[:, :, 0] - mp.rear_m * cos_t
        pts_y[:, 0] = pos[:, :, 1]
        pts_y[:, 1] = pos[:, :, 1] + mp.nose_m * sin_t
        pts_y[:, 2] = pos[:, :, 1] - mp.rear_m * sin_t
        if ring is None:
            ring = build_exact_grid(
                obs,
                mp.map_x0, mp.map_x1, mp.map_y_lim,
                mp.ring_cell_m, hard_m)
        # COMMIT-5: squared query (decision-equivalent, no sqrt/where pass;
        # see _query_exact_d2).
        d2pts = _query_exact_d2(ring, pts_x, pts_y)     # (N, 3, S)
        # Two-tier hard check.  d2pts layout: N candidates x 3 footprint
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
        hard_m2 = hard_m * hard_m
        valid = (d2pts >= hard_m2).all(axis=(1, 2))
        partial = False
        if int(valid.sum()) < mp.min_valid:
            exec_steps = max(1, int(round(0.1 / mp.dt_s))) + 1
            # COMMIT-4: the once-normalized scan (no second asarray).
            d2w = _min_dist2_grid(
                pts_x[:, :, :exec_steps].ravel(),
                pts_y[:, :, :exec_steps].ravel(),
                obs[:, 0], obs[:, 1], mp.exact_bin_m)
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
        # COMMIT-4: cached in __init__ (s == n_steps is fixed per planner).
        chk = self._chk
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
        # COMMIT-5: same diagnostic quantity in squared space (sqrt is
        # monotone, so the argmin -- and the value to ~1 ulp -- is the
        # same as the reference's sqrt-then-min).
        min_d = float(np.sqrt((d2w if partial else d2pts)[valid].min()))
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
            source="mppi_fast",
            valid=not res["fallback"],
            cost=None if cost in (None, float("inf"), float("-inf")) else cost,
            runtime_ms=float(res["diag"]["elapsed_ms"]),
            fallback=bool(res["fallback"]),
            debug={**res["diag"], "reason": res["reason"]},
        )
