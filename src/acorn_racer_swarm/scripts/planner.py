#!/usr/bin/env python3
"""Planner phase of the ACORN swarm controller (process() seam).

Bit-exact extraction from ``core.py`` (pinned d3aeda6/6ac3f0a behaviour;
the spec is the bit-exact references in ``test/characterization/``, see
``COVERAGE.md``): the corridor-arc scoring (``corridor_headings``,
``heading_clearances``, ``side_distances``, ``plan_corridor_arcs``), the
candidate-only start gate (``_start_gate_active``) and the per-frame
command decision (``command_from_obstacles``) move here unchanged,
gathered behind the single planner protocol (:class:`Planner`) and its
default implementation (:class:`ArcPlanner`).

The planner owns the command decision: it writes exactly the same
controller state as the inlined code did (``prev_kappa``,
``filtered_omega``, ``last_command``, ``last_free`` and the pinned
``last_debug`` rebuild) and returns the decision as a lightweight
:class:`PlanDecision` (the command plus the best curvature and free
distance -- no debug mapping; the pinned ``last_debug`` contract stays
on the controller).  The per-frame debug finalization (``lgs`` always;
``gg`` / ``mr`` / ``sd`` only with the start-escape guard on) runs in
:meth:`ArcPlanner.plan` exactly where the inlined code did it -- after
the decision: the far-gate flag comes from the perception phase
(``c._gg``), the local-model state from the frame's ``ground_heights``,
the start latch from ``c._seg_start_done``.

The decision is handed to the behaviour step, which owns the regime
chain; ``last_free`` stays on the controller (planner-written,
behaviour-side sheep-release-gate-read) and is NOT a Frame field.

Import contract: this module works both as a top-level module next to
``core.py`` (``import planner`` from ``scripts/``) and as a package
module (``from . import planner``); it imports nothing from ``core`` --
only stdlib, numpy and the sibling ``frame`` module (for typing).  The
controller is duck-typed: :class:`ArcPlanner` holds the plain object and
reads/writes the existing attribute names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

try:
    from . import frame  # type: ignore
except ImportError:
    import frame  # type: ignore


@dataclass(frozen=True)
class PlanDecision:
    """The lightweight planner decision handed to the behaviour step.

    ``command``    the (linear, angular) command the planner decided this
                   frame (already written to ``c.last_command``);
    ``best_kappa`` the best corridor curvature (0.0 in open space);
    ``best_free``  the free distance along the chosen arc (``plan_range_m``
                   in open space).

    It deliberately carries no debug mapping: the per-frame ``last_debug``
    contract is rebuilt on the controller by the planner phase.
    """

    command: tuple[float, float]
    best_kappa: float
    best_free: float


@runtime_checkable
class Planner(Protocol):
    """The single planner protocol of the process() decomposition.

    One method: decide one frame.  The default no-adapter path is
    :class:`ArcPlanner` (the unchanged corridor-arc decision); adapter
    tests may inject any object with a compatible ``plan`` method via
    the ``ControllerCore`` constructor keyword.
    """

    def plan(self, f: frame.Frame) -> PlanDecision:
        ...


def corridor_headings(
    obstacles: np.ndarray,
    params: Any,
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
    params: Any,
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
    params: Any,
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
    params: Any,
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


def _start_gate_active(
    c: Any, path_distance: float, straight_free: float
) -> int:
    """Candidate-only start/corridor gate (0/1).  Active while no
    corridor pose is confirmed yet, the robot is still inside the start
    window, no bilateral rows are visible, and the straight corridor
    ahead is still free -- i.e. exactly the situation where an
    extreme-curvature escape arc (phantom-wall driven) would steer the
    robot off the track.  Returns 0 when the guard switch is off, and
    also once ``_seg_start_done`` latches (start-region gate, same
    condition as the far ground gate)."""
    g = c.start_escape_guard
    if g is None:
        return 0
    return int(c._seg_confirmed is None
               and not c._seg_start_done
               and path_distance < g.start_gate_max_dist_m
               and not c._seg_rowok
               and straight_free >= g.start_gate_free_straight_min_m)


def _rl_outside_choice(
    c: Any,
    curvatures: np.ndarray,
    free: np.ndarray,
    scores: np.ndarray,
    best_idx: int,
    sg: int,
) -> int | None:
    """The rankloop v0.6 one-shot outside-arc choice, shared by the
    planner bias block and the behaviour-side veto-frame drive (ON
    only; returns ``None`` when the switch is off).

    Outside = the side opposite the last chosen curvature when it was
    curved, else the side with more forward-permitted arcs (the
    planner's own free grid, counted over the existing arc set; a tie
    takes the left, k > 0).  A side arc is |k| >= half a curvature
    step (the float-dust "straight" element, a linspace residue of
    ~3e-16 that sorts as k > 0, is never counted nor a candidate) and
    needs forward permission (``free > stop_distance``); while the
    start gate is active its |k| bound applies.  Returns the best
    qualifying arc's index -- always different from ``best_idx`` (the
    baseline choice is masked out, so a finite argmax can only land
    elsewhere) -- or ``None`` when no qualified outside arc exists on
    this frame's grid.  All parameters are existing planner
    parameters (no new threshold)."""
    p = c.params
    if not c._rl_enable:
        return None
    rl_k_min = 0.5 * p.plan_k_step
    if abs(c.prev_kappa) >= p.plan_k_step:
        rl_side = -1.0 if c.prev_kappa > 0.0 else 1.0
    else:
        rl_ok = free > p.stop_distance
        rl_left = int(rl_ok[curvatures >= rl_k_min].sum())
        rl_right = int(rl_ok[curvatures <= -rl_k_min].sum())
        rl_side = 1.0 if rl_left >= rl_right - 1e-6 else -1.0
    rl_cand = ((curvatures >= rl_k_min) if rl_side > 0.0
               else (curvatures <= -rl_k_min)) \
        & (free > p.stop_distance)
    g = c.start_escape_guard
    if sg and g is not None:
        rl_cand &= np.abs(curvatures) <= g.start_gate_max_curv
    rl_cand[best_idx] = False
    if not rl_cand.any():
        return None
    return int(np.argmax(np.where(rl_cand, scores, -np.inf)))


def command_from_obstacles(
    c: Any, obstacles: np.ndarray, now: float,
    path_distance: float = 0.0,
) -> PlanDecision:
    """The per-frame command decision (the planner's public seam).

    Bit-exact extraction of ``ControllerCore._command_from_obstacles``
    (``self`` -> first argument ``c``): the open-space branch (no
    obstacles: keep the heading, decay the memory, drive at top speed)
    and the corridor branch (scored arcs, the candidate-only start-gate
    re-argmax, the curvature-blended steering, the free-distance
    longitudinal speed, the outer-wheel clamp) write exactly the same
    controller state as the inlined code, and the returned decision
    carries the command value the function just wrote to
    ``c.last_command``.  One ON-only deviation (rankloop v0.6): with
    ``_rl_enable`` on and the ``_rl_alt_pending`` latch armed, the
    corridor branch may re-pick the best existing outside arc (see the
    bias block); both branches reset the ``_rl_alt_arc_frame`` marker
    so it reflects this frame only.  With the switch off the decision
    is bit-identical to the extraction.
    """
    p = c.params
    g = c.start_escape_guard
    if obstacles.size == 0 or obstacles.shape[0] == 0:
        # Open space (e.g. start/finish clear zone): keep heading and drive.
        c._rl_alt_arc_frame = False
        c.prev_kappa *= 0.6
        c.filtered_omega = 0.0
        c.last_command = (float(p.max_speed), 0.0)
        c.last_free = float(p.plan_range_m)
        c.last_debug = {
            "n": 0, "g": float(c.ground_coeff[2]) if c.ground_coeff is not None else None,
            "gs": c.good_ground_streak, "k": 0.0, "free": round(p.plan_range_m, 2),
            "v": round(float(p.max_speed), 2), "w": 0.0,
        }
        if g is not None:
            # k = 0 already satisfies the gate's |k| bound; sg only
            # reports that the gate conditions hold.
            c.last_debug["sg"] = _start_gate_active(
                c, path_distance, p.plan_range_m)
            c.last_debug["rowok"] = int(c._seg_rowok)
            c.last_debug["cb"] = 0
        return PlanDecision(
            command=c.last_command, best_kappa=0.0,
            best_free=float(p.plan_range_m))

    curvatures, free, scores = plan_corridor_arcs(obstacles, p)
    c._rl_alt_arc_frame = False
    best_idx = int(np.argmax(scores))
    # Candidate-only start gate: after the FULL scoring (baseline debug
    # values computed unchanged), suppress extreme escape arcs by
    # re-argmaxing over |k| <= start_gate_max_curv only.
    sg = _start_gate_active(
        c, path_distance, float(free[len(curvatures) // 2]))
    if sg:
        mask = np.abs(curvatures) <= g.start_gate_max_curv
        if mask.any():
            best_idx = int(np.argmax(np.where(mask, scores, -np.inf)))
    # Rankloop v0.6 one-shot outside preference (ON only, armed by the
    # behaviour-side vetoed-attempt wait): the shared choice
    # (:func:`_rl_outside_choice`) prefers the best EXISTING arc on the
    # outside side -- opposite the last chosen curvature when it was
    # curved, otherwise the side with more forward-permitted arcs (the
    # planner's own free grid, counted over the existing arc set; a tie
    # takes the left, k > 0) -- provided the candidate has forward
    # permission (free > stop_distance).  A side arc is |k| >= half a
    # curvature step: the float-dust "straight" element (linspace
    # residue ~3e-16, which sorts as k > 0) is never counted nor a
    # candidate.  The existing grid, the free/speed law and the start
    # gate stay untouched; the marker latches only when the choice
    # actually changed (the behaviour-side finalize consumes the
    # pending latch when the arc is issued as a drive).  The same
    # choice is re-decided on the veto frame itself when the memory
    # vetoes (see :func:`rl_outside_arc`).
    if c._rl_enable and c._rl_alt_pending:
        rl_alt = _rl_outside_choice(c, curvatures, free, scores,
                                    best_idx, sg)
        if rl_alt is not None:
            best_idx = rl_alt
            c._rl_alt_arc_frame = True
    best_kappa = float(curvatures[best_idx])
    best_free = float(free[best_idx])
    c.last_free = best_free

    blend = p.steering_filter if p.steering_filter > 0.0 else 1.0
    blend = min(max(float(blend), 0.0), 1.0)
    kappa = blend * best_kappa + (1.0 - blend) * c.prev_kappa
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
    c.last_debug = {
        "n": int(obstacles.shape[0]),
        "g": round(float(c.ground_coeff[2]), 3) if c.ground_coeff is not None else None,
        "gs": c.good_ground_streak,
        "L": round(left, 2), "R": round(right, 2),
        "k": round(best_kappa, 3), "kc": round(kappa, 3),
        "bk": round(math.degrees(best_kappa * p.lookahead_m), 1),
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
        return PlanDecision(
            command=c.last_command, best_kappa=best_kappa, best_free=best_free)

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
    return PlanDecision(
        command=c.last_command, best_kappa=best_kappa, best_free=best_free)


def rl_outside_arc(
    c: Any,
    obstacles: np.ndarray,
    path_distance: float,
) -> tuple[float, float, float, float] | None:
    """The rankloop v0.6 veto-frame outside arc (ON only).

    Re-decides the one-shot outside preference on the veto frame's own
    planner grid -- the same grid the planner just scored this frame,
    streamed through the unchanged :func:`plan_corridor_arcs` -- and,
    when a qualified outside arc is available NOW (the existing side
    rule, the existing forward-permission mask, no new threshold),
    returns ``(kappa, free, v, omega)`` of the best one with the
    existing free-distance speed law and the outer-wheel clamp
    applied: the command the veto frame issues immediately as a
    forward drive (the bounded wait is the no-qualified-arc case
    only).  Returns ``None`` when the switch is off, the grid is
    empty, no qualified outside arc exists, or the law would not
    yield an effective forward speed (v <= 0.05: the bounded wait
    then applies, fail-safe)."""
    p = c.params
    if not c._rl_enable or obstacles.size == 0 or obstacles.shape[0] == 0:
        return None
    curvatures, free, scores = plan_corridor_arcs(obstacles, p)
    best_idx = int(np.argmax(scores))
    g = c.start_escape_guard
    sg = _start_gate_active(
        c, path_distance, float(free[len(curvatures) // 2]))
    if sg:
        mask = np.abs(curvatures) <= g.start_gate_max_curv
        if mask.any():
            best_idx = int(np.argmax(np.where(mask, scores, -np.inf)))
    idx = _rl_outside_choice(c, curvatures, free, scores, best_idx, sg)
    if idx is None:
        return None
    kappa = float(curvatures[idx])
    arc_free = float(free[idx])
    if arc_free <= p.stop_distance:
        return None
    # The existing free-distance speed law (corridor branch, verbatim):
    if arc_free >= p.slow_distance:
        v_clear = p.max_speed
    else:
        frac = (arc_free - p.stop_distance) / (
            p.slow_distance - p.stop_distance)
        v_clear = p.max_speed * frac
    # Curvature-matched steering + outer-wheel clamp (verbatim):
    omega_target = float(np.clip(
        kappa * v_clear, -p.max_turn_rate, p.max_turn_rate))
    v_cap = p.max_speed - p.k_outer_wheel * abs(omega_target)
    v = float(min(v_clear, max(0.0, v_cap)))
    omega = float(np.clip(kappa * v, -p.max_turn_rate, p.max_turn_rate))
    if v <= 0.05:
        return None
    return kappa, arc_free, v, omega


class ArcPlanner:
    """The default planner: the unchanged corridor-arc decision.

    Holds the duck-typed controller (no ROS parameter or flag selects it;
    the ``ControllerCore`` constructor keyword is the only injection
    point).  :meth:`plan` runs :func:`command_from_obstacles` on the
    frame's obstacle set and then finalizes the frame's debug keys
    exactly where the inlined code did it -- after the decision:
    ``lgs`` always, and ``gg`` / ``mr`` / ``sd`` only with the
    start-escape guard on (the far-gate flag is parked on ``c._gg`` by
    the perception phase, the local-model state comes from the frame's
    ``ground_heights``, the start latch from ``c._seg_start_done``).
    """

    def __init__(self, c: Any) -> None:
        self.c = c

    def plan(self, f: frame.Frame) -> PlanDecision:
        c = self.c
        decision = command_from_obstacles(
            c, f.obstacles, f.now, path_distance=f.path_distance)
        # Keep the local-model telemetry across the planner's debug rebuild.
        c.last_debug["lgs"] = f.local_ground_cells
        g = c.start_escape_guard
        if g is not None:
            # After _seg_start_done the far gate is skipped, so gg stays
            # 0 (baseline-equivalent) and mr reports the baseline
            # local-model state (misfit-only trigger).  sd exposes the
            # start latch (0/1) in the 1-Hz log (review F3).
            c.last_debug["gg"] = c._gg
            c.last_debug["mr"] = 1 if f.ground_heights is not None else 0
            c.last_debug["sd"] = int(c._seg_start_done)
        return decision
