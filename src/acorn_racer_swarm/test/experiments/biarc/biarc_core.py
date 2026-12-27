#!/usr/bin/env python3
"""Bi-arc (two concatenated constant-curvature arcs) corridor scorer.

Offline experiment only (scratch tool, outside the repo).  Mirrors the
v0.7 corridor-arc scoring in the read-only worktree
``swarm-sheep-v06-corr`` (scripts/planner.py, commit 682377e) bit-for-bit
where the semantics are unchanged, and extends the candidate set from 29
single arcs to 29x9 bi-arcs:

* front arc  k1 (29 values) covers s in [0, 3] m -- the existing
  planner curvature grid in full (plan_k_max=0.35, plan_k_step=0.025);
* rear arc   k2 (9 values)  covers s in [3, 10] m -- a strict subset of
  the same 29-grid at indices {0,4,8,12,14,16,20,24,28}, i.e.
  {-0.35,-0.25,-0.15,-0.05,0,0.05,0.15,0.25,0.35} (every 4th grid
  value plus the middle zero, spacing 4*plan_k_step);
* total length 10 m = plan_range_m; C0 continuity (position + tangent)
  at the junction s = 3 m.

Scoring (same evaluation as the existing planner, Safety/Free-Law
untouched):
* same 0.1 m raster, same inflation radius (path_half_width +
  plan_margin_m), same step sampling (0.25 m from 0.5 to 10 m),
  free = first entering step (10 m when never);
* same lateral-clearance balance term at the same checkpoints
  (s = 3, 5, 7 m = fracs 0.3/0.5/0.7 of plan_range_m), same
  both-sides-bounded rule;
* curvature penalty on the FRONT curvature only (-plan_curvature_penalty
  * |k1|) -- the commanded curvature; the rear arc shapes the path but
  is not commanded (documented alternative: |k1|+|k2| penalty);
* selection = argmax with the same candidate-only start gate re-argmax
  restricted to |k1| <= start_gate_max_curv.

Command law (v_clear from free, kappa blend, outer-wheel clamp) is the
unchanged planner law applied to the chosen (k1, free).
"""
from __future__ import annotations

import math

import numpy as np

# Junction location in metres along the path.  3 m front / 7 m rear;
# the balance checkpoints land exactly on s = 3, 5, 7 m for
# plan_range_m = 10 m (fracs 0.3/0.5/0.7), so the front-arc endpoint
# is itself the first balance checkpoint.
BIARC_FRONT_END_M = 3.0
K2_INDICES = (0, 4, 8, 12, 14, 16, 20, 24, 28)


def biarc_grids(k_max: float, k_step: float) -> tuple[np.ndarray, np.ndarray]:
    """(k1 grid = the existing 29-value planner grid, k2 grid = 9-value
    subset at every-4th index plus the middle zero)."""
    k1s = np.arange(-k_max, k_max + 1e-9, k_step)
    assert k1s.size == 29, "the existing planner grid must stay 29 values"
    k2s = k1s[list(K2_INDICES)]
    assert k2s.size == 9
    return k1s, k2s


def _arc_xy(k: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arc position (x, y) for curvatures k and arc lengths s (broadcast
    to a common shape); flat arcs handled by the 1.0 safe divide,
    exactly as in the baseline scorer."""
    flat = np.abs(k) < 1e-6
    safe = np.where(flat, 1.0, k)
    ang = k * s
    x = np.where(flat, s, np.sin(ang) / safe)
    y = np.where(flat, 0.0, (1.0 - np.cos(ang)) / safe)
    return x, y


def plan_biarcs(
    obstacles: np.ndarray,
    params,
    k1s: np.ndarray | None = None,
    k2s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score 29x9 bi-arc candidates.

    Returns ``(free, scores, balance)`` shaped (29, 9); ``free`` is the
    free distance along each candidate bi-arc (first entering step, or
    ``plan_range_m``), ``scores`` = free - penalty*|k1| + w*balance.
    The rasterisation/inflation and all constants are the baseline
    scorer's, read from ``params`` (no new parameters).
    """
    p = params
    if k1s is None or k2s is None:
        k1s, k2s = biarc_grids(p.plan_k_max, p.plan_k_step)
    cell = p.plan_cell_m
    x_min = -1.0
    y_lim = 8.0
    x_max = p.plan_range_m + 1.0
    nx = int(math.ceil((x_max - x_min) / cell)) + 1
    ny = int(math.ceil((2.0 * y_lim) / cell)) + 1
    occ = np.zeros((nx, ny), dtype=bool)
    if obstacles.size:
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

    steps = np.arange(p.plan_first_m, p.plan_range_m + 1e-9, p.plan_step_m)
    S = steps[None, None, :]                    # (1,1,39)
    K1 = k1s[:, None, None]                      # (29,1,1)
    K2 = k2s[None, :, None]                     # (1,9,1)
    s1 = np.minimum(S, BIARC_FRONT_END_M)       # arc-1 length at each step
    s2 = np.clip(S - BIARC_FRONT_END_M, 0.0, None)  # arc-2 length

    # Arc-1 part (evaluated for all steps; used where S <= front end).
    x1, y1 = _arc_xy(K1, s1)
    # Junction pose: end of arc 1, heading theta1 = k1 * front_end.
    theta1 = K1 * BIARC_FRONT_END_M              # (29,1,1) broadcast
    # Mirror the baseline scorer's flat mask at the composition level:
    # for the grid "zero" curvature (3.33e-16 from arange accumulation)
    # the rotation is the exact identity, not sin(1e-15) ~ 1e-15 m of
    # deviation (that residual could flip a balance cell in
    # knife-edge cases, measured up to w*0.15/... see the smoke test).
    flat1 = np.abs(theta1) < 1e-6
    cos1 = np.where(flat1, 1.0, np.cos(theta1))
    sin1 = np.where(flat1, 0.0, np.sin(theta1))
    # Arc-2 local part, rotated into global frame.
    x2, y2 = _arc_xy(K2, s2)
    xg = x1 + cos1 * x2 - sin1 * y2
    yg = y1 + sin1 * x2 + cos1 * y2
    xs = np.where(S <= BIARC_FRONT_END_M, x1, xg)
    ys = np.where(S <= BIARC_FRONT_END_M, y1, yg)

    gx = np.floor((xs - x_min) / cell).astype(np.int64)
    gy = np.floor((ys + y_lim) / cell).astype(np.int64)
    inside = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    gx = np.clip(gx, 0, nx - 1)
    gy = np.clip(gy, 0, ny - 1)
    hit = inflated[gx, gy] & inside
    free = np.where(
        hit.any(axis=2),
        steps[np.argmax(hit, axis=2)],
        steps[-1])

    # Lateral-clearance balance at the same checkpoints as the baseline
    # (fracs 0.3/0.5/0.7 of plan_range_m -> s = 3, 5, 7 m).
    balance = np.zeros((k1s.size, k2s.size), dtype=np.float64)
    check_fracs = (0.3, 0.5, 0.7)
    search_cells = int(round(3.5 / cell))
    for frac in check_fracs:
        j = int(round((frac * p.plan_range_m - p.plan_first_m) / p.plan_step_m))
        j = min(max(j, 0), len(steps) - 1)
        s_j = steps[j]
        s1_j = np.minimum(s_j, BIARC_FRONT_END_M)
        s2_j = np.clip(s_j - BIARC_FRONT_END_M, 0.0, None)
        cx, cy = _arc_xy(K1, s1_j)                        # (29,1,1)
        x2j, y2j = _arc_xy(K2, s2_j)                       # (1,9,1)
        cxg = (cx + cos1 * x2j - sin1 * y2j)[..., 0]       # (29,9)
        cyg = (cy + sin1 * x2j + cos1 * y2j)[..., 0]
        # Tangent heading at the checkpoint: k1*s1 on arc 1, else the
        # junction heading plus k2*s2.
        theta = np.where(
            s_j <= BIARC_FRONT_END_M,
            K1 * s1_j,
            theta1 + K2 * s2_j)[..., 0]
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        dl_cells = np.full(cxg.shape, search_cells + 1, dtype=np.int64)
        dr_cells = np.full(cxg.shape, search_cells + 1, dtype=np.int64)
        for t in range(1, search_cells + 1):
            off = t * cell
            lx = cxg - off * sin_t
            ly = cyg + off * cos_t
            gx_l = np.floor((lx - x_min) / cell).astype(np.int64)
            gy_l = np.floor((ly + y_lim) / cell).astype(np.int64)
            in_l = (gx_l >= 0) & (gx_l < nx) & (gy_l >= 0) & (gy_l < ny)
            hl = inflated[np.clip(gx_l, 0, nx - 1),
                           np.clip(gy_l, 0, ny - 1)] & in_l
            dl_cells = np.where(
                hl & (dl_cells > search_cells), t, dl_cells)
            rx = cxg + off * sin_t
            ry = cyg - off * cos_t
            gx_r = np.floor((rx - x_min) / cell).astype(np.int64)
            gy_r = np.floor((ry + y_lim) / cell).astype(np.int64)
            in_r = (gx_r >= 0) & (gx_r < nx) & (gy_r >= 0) & (gy_r < ny)
            hr = inflated[np.clip(gx_r, 0, nx - 1),
                           np.clip(gy_r, 0, ny - 1)] & in_r
            dr_cells = np.where(
                hr & (dr_cells > search_cells), t, dr_cells)
        dl = np.where(dl_cells > search_cells, search_cells * cell,
                      dl_cells * cell)
        dr = np.where(dr_cells > search_cells, search_cells * cell,
                      dr_cells * cell)
        both_bounded = (dl_cells <= search_cells) & (dr_cells <= search_cells)
        side_term = np.minimum(dl, dr) - 0.5 * np.abs(dl - dr)
        balance += np.where(both_bounded, side_term, 0.0)
    balance /= len(check_fracs)

    scores = (
        free
        - p.plan_curvature_penalty * np.abs(k1s)[:, None]
        + p.plan_balance_weight * balance
    )
    return free, scores, balance


def _start_gate_flag(c, path_distance: float, straight_free: float) -> int:
    """Same rule as planner._start_gate_active (read-only mirror on the
    duck-typed controller ``c``)."""
    g = c.start_escape_guard
    if g is None:
        return 0
    return int(c._seg_confirmed is None
               and not c._seg_start_done
               and path_distance < g.start_gate_max_dist_m
               and not c._seg_rowok
               and straight_free >= g.start_gate_free_straight_min_m)


def choose_biarc(
    obstacles: np.ndarray,
    params,
    c=None,
    path_distance: float = 0.0,
) -> tuple[float, float, float, int]:
    """Score and select one bi-arc like the baseline selects one arc.

    Returns ``(k1, k2, best_free, sg)`` where ``sg`` is the start-gate
    flag (same rule, same inputs; the gate's straight-free input is the
    k1=k2=0 candidate's free = the straight-arc free).  The selection
    mirrors the baseline: argmax over scores, re-argmax over
    |k1| <= start_gate_max_curv when the gate is active.
    """
    k1s, k2s = biarc_grids(params.plan_k_max, params.plan_k_step)
    free, scores, _bal = plan_biarcs(obstacles, params, k1s, k2s)
    i0 = int(np.argmin(np.abs(k1s)))
    j0 = int(np.argmin(np.abs(k2s)))
    straight_free = float(free[i0, j0])
    sg = _start_gate_flag(c, path_distance, straight_free) if c is not None \
        else 0
    if sg:
        g = c.start_escape_guard
        mask = np.abs(k1s)[:, None] <= g.start_gate_max_curv
        if mask.any():
            i1, i2 = np.unravel_index(
                int(np.argmax(np.where(mask, scores, -np.inf))),
                scores.shape)
        else:
            i1, i2 = np.unravel_index(int(np.argmax(scores)), scores.shape)
    else:
        i1, i2 = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return float(k1s[i1]), float(k2s[i2]), float(free[i1, i2]), sg


def make_biarc_planner(planner_mod):
    """Build the drop-in planner seam class bound to the loaded package's
    ``planner`` module (so ``PlanDecision`` / the baseline open-space
    decision resolve against exactly the v0.7 code under test).

    The class mirrors ``ArcPlanner.plan`` (same controller state writes,
    same ``last_debug`` contract, same debug finalization) with the
    decision coming from the bi-arc selection.  The chosen front
    curvature k1 feeds the existing steering law (kappa blend, w = k*v,
    outer-wheel clamp); ``best_free`` (free along the chosen bi-arc)
    feeds the unchanged longitudinal speed law.
    """

    class BiarcPlanner:
        def __init__(self, c) -> None:
            self.c = c

        def plan(self, f):
            c = self.c
            p = c.params
            g = c.start_escape_guard
            if f.obstacles.size == 0 or f.obstacles.shape[0] == 0:
                decision = planner_mod.command_from_obstacles(
                    c, f.obstacles, f.now, path_distance=f.path_distance)
            else:
                k1, k2, best_free, sg = choose_biarc(
                    f.obstacles, p, c=c, path_distance=f.path_distance)
                decision = _command_biarc(planner_mod, c, f, p, g,
                                          k1, k2, best_free, sg)
            # Keep the local-model telemetry across the planner's debug
            # rebuild (same as ArcPlanner.plan).
            c.last_debug["lgs"] = f.local_ground_cells
            if g is not None:
                c.last_debug["gg"] = c._gg
                c.last_debug["mr"] = 1 if f.ground_heights is not None else 0
                c.last_debug["sd"] = int(c._seg_start_done)
            return decision

    return BiarcPlanner


def _command_biarc(planner_mod, c, f, p, g, k1, k2, best_free, sg):
    """The per-frame command decision with the bi-arc selection (the
    baseline ``command_from_obstacles`` with the arc-argmax replaced)."""
    PlanDecision = planner_mod.PlanDecision

    c.last_free = best_free
    blend = p.steering_filter if p.steering_filter > 0.0 else 1.0
    blend = min(max(float(blend), 0.0), 1.0)
    kappa = blend * k1 + (1.0 - blend) * c.prev_kappa
    kappa = float(np.clip(kappa, -p.plan_k_max, p.plan_k_max))

    # Longitudinal speed from free travel along the chosen corridor arc.
    if best_free <= p.stop_distance:
        v_clear = 0.0
    elif best_free >= p.slow_distance:
        v_clear = p.max_speed
    else:
        frac = (best_free - p.stop_distance) / (p.slow_distance - p.stop_distance)
        v_clear = p.max_speed * frac

    left, right = planner_mod.side_distances(f.obstacles, p)
    c.last_debug = {
        "n": int(f.obstacles.shape[0]),
        "g": round(float(c.ground_coeff[2]), 3)
        if c.ground_coeff is not None else None,
        "gs": c.good_ground_streak,
        "L": round(left, 2), "R": round(right, 2),
        "k": round(k1, 3), "kc": round(kappa, 3),
        "bk": round(math.degrees(k1 * p.lookahead_m), 1),
        "free": round(best_free, 2),
    }
    if g is not None:
        c.last_debug["sg"] = sg
        c.last_debug["rowok"] = int(c._seg_rowok)
        c.last_debug["cb"] = 0

    if v_clear <= 0.05:
        c.prev_kappa = kappa
        c.filtered_omega = 0.0
        c.last_command = (0.0, 0.0)
        c.last_debug["v"] = 0.0
        c.last_debug["w"] = 0.0
        return PlanDecision(command=c.last_command, best_kappa=k1,
                            best_free=best_free)

    # Curvature-matched steering (pure-pursuit equivalent): w = k * v.
    omega_target = float(np.clip(
        kappa * v_clear, -p.max_turn_rate, p.max_turn_rate))
    # Respect the outer-wheel clamp: v + k*|omega| <= max_speed.
    v_cap = p.max_speed - p.k_outer_wheel * abs(omega_target)
    v = float(min(v_clear, max(0.0, v_cap)))
    omega = float(np.clip(kappa * v, -p.max_turn_rate, p.max_turn_rate))
    c.prev_kappa = kappa
    c.filtered_omega = omega
    c.last_debug["v"] = round(v, 2)
    c.last_debug["w"] = round(omega, 2)
    c.last_command = (v, omega)
    return PlanDecision(command=c.last_command, best_kappa=k1,
                        best_free=best_free)
