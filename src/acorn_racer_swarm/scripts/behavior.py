#!/usr/bin/env python3
"""Behaviour layer of the ACORN swarm controller.

Pure extraction from ``core.py`` (pinned d3aeda6 behaviour; the spec is the
bit-exact references in ``test/characterization/``, see ``COVERAGE.md``):
every function takes the ``ControllerCore`` instance as its first argument
(duck-typed) and mutates exactly the plain state attributes the inlined
code used.  No threshold, parameter or geometry changes.

The single addition is the trace hook ``c.last_behavior_path``:
``None`` on NO_CLOUD frames, otherwise the frame's ``(entry, issuing)``
regime pair.  It is inert -- nothing published or tested by the legacy
suite reads it -- and its semantics must match the v2 characterization
mirror exactly (that equivalence is the Part-B proof, checked by the
characterization tools in ``--live`` mode).

Import contract: this module works both as a top-level module next to
``core.py`` (``import behavior`` from ``scripts/``) and as a package
module (``from . import behavior``); it therefore imports nothing from
``core`` -- only stdlib, numpy and the pure ``side_distances`` helper
from the sibling ``planner`` module (3a-v2 lost-track trigger gate),
plus a lazy (function-local) import of ``plan_corridor_arcs`` for the
shoulder-return sweep that runs only when the constructor switch
``shoulder_return_enable`` is ON.  ``planner`` itself imports only
stdlib, numpy and ``frame`` and never imports ``behavior`` -- no cycle.

Stage-1 transition helpers (regime-transition consolidation, candidate A):
:func:`_start_reverse`, :func:`_abort_recovery` and :func:`_window_expiry`
consolidate the copied reverse-start, recovery-abort and window-expiry
transitions behind the unchanged :func:`behavior_step` seam.  The
consolidation is bit-identical: the public seam, the regime chain and its
first-owner rule, the per-frame debug key set and insertion order, the
``(entry, issuing)`` pairs, the pinned parameter form and the trace hook
are unchanged, and reverse-run plus the turning-escape cancel keep their
separate branches by design.  Every state attribute below keeps its
existing name and stays hosted on ``ControllerCore``; the helpers are
duck-typed over the controller (no properties, aliases or wrapper
containers).

The second thin seam is :func:`step` (the process() decomposition, b03):
it runs :func:`behavior_step` on the frame's per-frame artefacts (the
duck-typed ``frame.Frame``) with the planner's command; the regime chain,
the pinned per-frame debug-key insertions and the trace hook are all
unchanged, and :func:`behavior_step` stays the public seam.

Ownership / state table (all hosted on ``ControllerCore``; the behaviour
layer is the reader/writer of each):

    Attribute                  Purpose
    -------------------------  -------------------------------------------
    ``last_command``           command issued this frame (every path)
    ``last_behavior_path``     trace hook: the ``(entry, issuing)`` regime
                               pair, or ``None`` on NO_CLOUD frames
    ``last_debug``            per-frame debug dict: the planner rebuilds
                               it each frame, the behaviour layer appends
                               its keys in the pinned per-frame order
    ``params``                 pinned ``ControllerParams`` (read-only)
    ``ground_coeff``           fitted ground plane (sheep wait)
    ``last_free``              planner free distance this frame (sheep
                               release gate)
    ``last_update_time``       last frame timestamp (NO_CLOUD fallback)
    ``_sheep_streak``          consecutive frames the crossing body
                               triggered
    ``_sheep_waiting``         whether the sheep wait is latched
    ``_sheep_wait_start``      wait latch timestamp
    ``_sheep_clear_start``     cluster-absence release timer start
    ``_sheep_noticed``         latched-wait counter (debug)
    ``_sheep_cooldown_until``  trigger cooldown after a timeout release
    ``_zero_since``            zero-speed timestamp: when the robot last
                               stood still (stuck detection; cleared by
                               reverse runs and by transitions)
    ``_recovery_until``        deadline of the active reverse window
    ``_recovery_hold_until``   deadline of the active hold
    ``_recovery_hold_done``    whether the hold has finished (stuck limit
                               and the AB4 gate)
    ``_recovery_cooldown_until``  recovery cooldown gate (a gate, not a
                               regime)
    ``_recovery_count``        reverse-start counter (debug ``rn``)
    ``_pos_hist``              odometry position history (orbit chord
                               test; cleared by reverse starts and window
                               expiries)
    ``_yaw_hist``              odometry yaw history (multi-scale orbit
                               test; cleared like ``_pos_hist``)
    ``_rb_streak``             aborted-reverse streak feeding the spin
                               escape
    ``_escape_until``          deadline of the active spin-escape window
    ``_escape_omega``          spin rate the escape commands
    ``_escape_count``          consecutive escape counter (alternates the
                               spin direction past the cap)
    ``prev_heading`` / ``prev_kappa`` /
    ``filtered_omega`` / ``_omega_initialized``
                               steering continuity state, re-zeroed by
                               transitions that must start clean; the
                               lost-track guard also latches
                               ``prev_kappa`` into
                               ``_seg_last_kappa`` at trigger and
                               re-seeds it on LOST-episode handbacks
                               (3a-v2 curve view)
    ``_shoulder_on``           shoulder-return switch (constructor
                               flag; OFF = bit-identical baseline)
    ``_sr_latch`` / ``_sr_n`` /
    ``_sr_stage_rn`` / ``_sr_srx`` /
    ``_sr_target`` / ``_sr_anchor`` /
    ``_sr_until``              shoulder-return stage state (debug
                               ``sr`` / ``srn`` / ``srx``): the latch,
                               the stage counter (trigger = srn growth),
                               the reverse counter at the trigger
                               (re-arm (a)), the per-frame event code
                               (2 trigger / 1 search fail / 3 rear
                               abort / 4 timeout persist; 5 only on the
                               success frame), the swept cell
                               (dy, dth, fmax), the trigger anchor
                               (x, y, yaw) and the deadline of the
                               active arc window
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from .planner import side_distances  # type: ignore
except ImportError:
    from planner import side_distances  # type: ignore


# ---------------------------------------------------------------------------
# Rotational clearances (moved here from core.py, which re-exports it so the
# public API stays unchanged and no circular import appears).
# ---------------------------------------------------------------------------

def rotational_clearances(
    obstacles: np.ndarray,
    params: Any,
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


# ---------------------------------------------------------------------------
# Recovery helpers (moved verbatim; ``self`` -> first argument ``c``)
# ---------------------------------------------------------------------------

def _rear_clearance(c: Any, obstacles: np.ndarray, p: Any) -> float:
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


def _reverse_budget(c: Any, obstacles: np.ndarray, p: Any) -> float:
    """Safe reverse duration before a seen rear obstacle or full 1.4 s."""
    if not p.recovery_rear_check:
        return p.recovery_reverse_time
    clearance = _rear_clearance(c, obstacles, p)
    if not math.isfinite(clearance):
        return p.recovery_reverse_time
    c.last_debug["rc"] = round(clearance, 2)
    allowed = clearance - p.recovery_rear_extent_m - p.recovery_rear_margin_m
    if allowed < p.recovery_rear_min_move_m:
        return 0.0
    return min(p.recovery_reverse_time, allowed / p.recovery_reverse_speed)


def _multi_scale_orbit(c: Any, now: float) -> bool:
    """Full-speed orbit test on an odometry yaw window (~6 s).

    Catches circles with radius ~1.2-4.0 m that the 3 s chord test misses:
    the yaw must sweep >= ~2.4 rad without flipping direction, the implied
    radius must lie in the band, and endpoint chord must match a circular
    arc of the same sweep. Odom only; no ground truth is used.
    """
    p = c.params
    h = c._yaw_hist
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
    c: Any, obstacles: np.ndarray, now: float, p: Any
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
    ``(0.0, c._escape_omega)``.
    """
    c._rb_streak += 1
    if not (p.escape_enable and c._rb_streak >= p.escape_after_rb):
        return False
    left, right = rotational_clearances(obstacles, p)
    if c._escape_count >= p.escape_max_repeats:
        # True hard deadlock: no orientation keeps winning, so alternate
        # the spin direction every cycle instead of chasing the same
        # freer side forever.
        omega = (p.escape_spin_rate
                 if (c._escape_count & 1) == 0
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
                     if (c._escape_count & 1) == 0
                     else -p.escape_spin_rate)
    c._escape_count += 1
    c._escape_omega = float(np.clip(
        omega, -p.max_turn_rate, p.max_turn_rate))
    c._escape_until = now + p.escape_spin_time
    c._zero_since = None
    c._recovery_hold_until = None
    c._recovery_hold_done = False
    c._recovery_cooldown_until = c._escape_until + p.recovery_cooldown
    c._pos_hist.clear()
    c._yaw_hist.clear()
    c.prev_heading = 0.0
    c.prev_kappa = 0.0
    c.filtered_omega = 0.0
    c._omega_initialized = False
    return True


# ---------------------------------------------------------------------------
# Shoulder-return (v0.6 port of the v0.7 spec; the constructor flag
# ``shoulder_return_enable`` on ControllerCore switches the whole regime,
# OFF = bit-identical baseline).  A bounded, lidar-validated reverse arc
# at the hold-start entry frame that breaks the shoulder row-lattice
# trap instead of Hold -> (Rear-Abort) -> Spin.  The trigger gates run
# in spec order (see the 5.5 chain position on :func:`behavior_step`);
# the sweep, the arc law and the state/seam live here.
# ---------------------------------------------------------------------------

# Sweep grid: dy in -0.4..+0.4 m x dth in -20..+20 deg (9x5), one static
# pass per trigger frame (no re-sweep on the arc frames).
_SR_DY_STEPS_M = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4)
_SR_DTH_STEPS_DEG = (-20, -11, 0, 11, 20)
# Trigger gates (spec 2): last_free band max and the |L - R| / 2 offset
# floor.
_SR_FREE_MAX_M = 0.75
_SR_OFFSET_MIN_M = 0.40
# A swept cell qualifies at >= last_free + 0.5 m of free arc.
_SR_QUALIFY_MARGIN_M = 0.5
# Success floor: trigger band max 0.75 + margin 0.5 -- the recovered
# forward gap an active arc hands back on (spec 5: "mit erholtem free").
_SR_SUCCESS_FREE_M = 1.25
# The arc's hard duration bound is the parameter recovery_reverse_time
# (1.4 s default): the deadline is the nominal value from the trigger
# (spec 5: "Dauer <= recovery_reverse_time"); the per-frame rear budget
# only rear-aborts at <= 0, it never shrinks the deadline.
# The arc law's lateral normalisation: the |dy| error over the sweep
# span.  (The yaw side is constant-rate: the cell's full dth over the
# arc duration -- |dth| <= 20 deg over 1.4 s stays under
# max_turn_rate.)
_SR_DY_FULL_M = 0.40


def _sr_sweep(c: Any, obstacles: np.ndarray, p: Any
              ) -> tuple[float, float, float, bool]:
    """The static 9x5 shoulder sweep (spec 4) on the current cloud.

    Cell transform: ``py = y - dy`` then a rotation by ``R(-dth)``, i.e.
    the candidate pose is ``(y_a + dy, yaw_a - dth)``.  The metric is the
    ``plan_corridor_arcs`` max free arc; the tie-break is ``|dy|`` then
    ``|dth|`` (strict ``>``, so the first max cell wins); a cell
    qualifies at ``fmax >= last_free + 0.5``.  Returns
    ``(dy, dth, fmax, qualified)``.
    """
    try:
        from .planner import plan_corridor_arcs  # type: ignore
    except ImportError:  # installed script mode
        from planner import plan_corridor_arcs  # type: ignore
    lf = c.last_free
    best = None
    for dy in _SR_DY_STEPS_M:
        for dth in (math.radians(a) for a in _SR_DTH_STEPS_DEG):
            c_, s_ = math.cos(-dth), math.sin(-dth)
            px, py = obstacles[:, 0], obstacles[:, 1] - dy
            ox = c_ * px - s_ * py
            oy = s_ * px + c_ * py
            _cv, free, _sc = plan_corridor_arcs(
                np.column_stack((ox, oy)), p)
            fmax = float(free.max())
            key = (fmax, -abs(dy), -abs(dth))
            if best is None or key > best[0]:
                best = (key, dy, dth, fmax)
    _key, dy, dth, fmax = best
    return dy, dth, fmax, bool(fmax >= lf + _SR_QUALIFY_MARGIN_M)


def _sr_arc_command(c: Any, p: Any,
                    pose_y: float, pose_yaw: float
                    ) -> tuple[float, float]:
    """The bounded differential reverse arc command (spec 5).

    Drives the current pose toward the swept target pose of the active
    stage: ``v`` is the lateral error ``pose_y - (y_a + dy)`` over the
    0.40 m sweep span, capped at ``recovery_reverse_speed`` (exactly 0.0
    when the lateral error is 0); ``w`` is the constant-rate turn that
    completes the cell's yaw ``(-dth)`` over the arc's nominal duration
    (``recovery_reverse_time``) -- the arc rotates the robot from the
    anchor pose into the swept
    cell's bearing, and the constant rate is what keeps the arc turning
    for the whole window (a settling proportional law would arrive after
    one frame and the S1 arc pins ``w > 0`` on every arc frame).  The
    bound is structural: |dth| <= 20 deg over 1.4 s never exceeds
    ``max_turn_rate``.  ``pose_yaw`` is the pose record (the rate is
    anchor-fixed); reads the anchor 3-tuple ``(x, y, yaw)`` (x is the
    pose record, the law drives on y and the anchor-fixed rate) and the
    target; writes nothing.
    """
    _x_a, y_a, _yaw_a = c._sr_anchor
    dy_t, dth_t, _fmax = c._sr_target
    dy_err = pose_y - (y_a + dy_t)
    v = -p.recovery_reverse_speed * min(abs(dy_err) / _SR_DY_FULL_M, 1.0)
    w = -dth_t / p.recovery_reverse_time
    return v, w


# ---------------------------------------------------------------------------
# Regime-transition helpers (Stage-1 consolidation; the chain contract,
# the first-owner rule and the per-frame debug key order live on
# behavior_step)
# ---------------------------------------------------------------------------

def _start_reverse(
    c: Any,
    now: float,
    budget: float,
    p: Any,
    issuing: str,
) -> tuple[float, float]:
    """Open a fresh reverse window: the shared reverse-start bookkeeping.

    The three reverse starts (hold-end, orbit/stuck, stuck-after-hold)
    are line-identical transitions -- open the window for the rear-checked
    budget, re-arm the recovery cooldown past its end, increment the
    reverse counter, clear the zero-speed timestamp and the odometry
    histories, and issue ``(-p.recovery_reverse_speed, 0.0)`` -- only the
    ``(entry, issuing)`` trace label differs, so the caller passes it.
    Returns the issued command.

    reverse-run (continuing an already-open reverse window) is
    deliberately NOT routed through here: it clamps the existing deadline
    instead of opening a fresh window, does not increment the reverse
    counter or re-arm the cooldown, and keeps the zero-speed timestamp and
    the movement histories.  It stays its own branch in
    :func:`behavior_step`.
    """
    c._recovery_until = now + budget
    c._rb_streak = 0
    c._escape_count = 0
    c._recovery_cooldown_until = c._recovery_until + p.recovery_cooldown
    c._recovery_count += 1
    c._zero_since = None
    c._pos_hist.clear()
    c._yaw_hist.clear()
    c.last_command = (-p.recovery_reverse_speed, 0.0)
    c.last_debug["rec"] = 1
    c.last_debug["rn"] = c._recovery_count
    c.last_behavior_path = ("REVERSE", issuing)
    return c.last_command


def _abort_recovery(
    c: Any,
    obstacles: np.ndarray,
    now: float,
    p: Any,
    *,
    spin_issuing: str,
    abort_issuing: str,
    clear_reverse_window: bool = False,
    clear_zero_since: bool = False,
    clear_movement_histories: bool = False,
    clear_hold_done: bool = False,
    hold_debug: int | None = None,
) -> tuple[float, float]:
    """Abort the active recovery cycle: the shared recovery-abort core.

    The four abort sites share one branch shape -- write the per-frame
    abort debug keys (``rec``, then the optional ``rhold`` clear, then
    ``rb``, then ``esc`` when the spin arms), attempt the spin escape via
    :func:`_maybe_start_escape`, and either claim the frame with the spin
    or hand back a zero command re-armed on the recovery cooldown -- but
    each site carries its own leading state operations.  The keyword
    flags name them explicitly so the consolidation cannot silently align
    one variant with another:

    ======  =============================  ==============================
    Variant  Starting regime                Explicit operations
    ======  =============================  ==============================
    AB1     active REVERSE window          ``clear_reverse_window``
                                            (the reverse deadline),
                                            ``clear_zero_since``,
                                            ``clear_movement_histories``
    AB2     hold just ended, budget        ``clear_zero_since``,
            exhausted                      ``clear_hold_done``,
                                           ``hold_debug=0`` (clears the
                                           hold debug value, which sits
                                           between ``rec`` and ``rb`` in
                                           the per-frame insertion order)
    AB3     orbit/stuck in DRIVE, budget   none beyond the shared abort
            exhausted                      core
    AB4     stuck, hold already done,     ``clear_hold_done``
            budget exhausted
    ======  =============================  ==============================

    Classification (Stage-1 product decision, repeated in
    ``test/test_behavior_transitions.py``): AB1, AB2 and AB4 are
    deliberate behaviour and must not be normalized casually; AB3 is
    classified unclear/artifact and is LEFT UNCHANGED in Stage 1 -- any
    cleanup is a later-stage decision with its own proof.  The explicit
    operations are plain field stores/clears that read no other field, so
    their order relative to one another is unobservable; they all run
    before the shared core, as at every call site.  Returns the command
    the abort issues (the spin or the zero command).
    """
    if clear_reverse_window:
        c._recovery_until = None
    if clear_zero_since:
        c._zero_since = None
    if clear_movement_histories:
        c._pos_hist.clear()
        c._yaw_hist.clear()
    if clear_hold_done:
        c._recovery_hold_done = False
    c.last_debug["rec"] = 0
    if hold_debug is not None:
        c.last_debug["rhold"] = hold_debug
    c.last_debug["rb"] = 1
    if _maybe_start_escape(c, obstacles, now, p):
        c.last_command = (0.0, c._escape_omega)
        c.last_debug["esc"] = 1
        c.last_behavior_path = ("SPIN", spin_issuing)
        return c.last_command
    c._recovery_cooldown_until = now + p.recovery_cooldown
    c.last_command = (0.0, 0.0)
    c.last_behavior_path = ("DRIVE", abort_issuing)
    return c.last_command


def _window_expiry(c: Any, now: float, p: Any) -> None:
    """Clear the shared window-expiry state; the pure expiries' common core.

    Used ONLY by the two pure window expiries in :func:`behavior_step`:
    the spin-escape window's expiry (which first clears the escape
    window's own fields -- deadline, spin rate, aborted-reverse streak,
    hold state -- and writes ``esc = 0`` after this call) and the reverse
    window's expiry (which first clears its own deadline and writes no
    debug key of its own).  Both then fall through to the rest of the
    chain; neither expiry claims the frame.  The turning-escape CANCEL
    branch is deliberately NOT an expiry and does not use this helper:
    it returns the planner command and leaves the movement histories and
    the angular state untouched.
    """
    c._recovery_cooldown_until = now + p.recovery_cooldown
    c._zero_since = None
    c._pos_hist.clear()
    c._yaw_hist.clear()
    c.prev_heading = 0.0
    c.prev_kappa = 0.0
    c.filtered_omega = 0.0
    c._omega_initialized = False


# ---------------------------------------------------------------------------
# Sheep detection / wait state machine (moved verbatim)
# ---------------------------------------------------------------------------

def _find_sheep_clusters(
    c: Any,
    robot_pts: np.ndarray,
    plane: np.ndarray | None,
    ground_heights: np.ndarray | None = None,
) -> list[dict]:
    """Cluster low/dense obstacle returns shaped like a crossing sheep."""
    p = c.params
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
    c: Any,
    robot_pts: np.ndarray,
    plane: np.ndarray | None,
    now: float,
    path_distance: float,
    ground_heights: np.ndarray | None = None,
) -> bool:
    p = c.params
    clusters = _find_sheep_clusters(c, robot_pts, plane, ground_heights)
    # Trigger only when the crossing body is near the lane centre and
    # ahead but not already touching the robot (hay/wall clusters at
    # very close range are static obstacles, not crossing sheep).
    trigger = [
        cc for cc in clusters
        if abs(cc["cy"]) <= p.sheep_trigger_y and cc["cx"] >= p.sheep_min_x
    ]
    # While already waiting, stay stopped until the body has moved well
    # beyond the corridor edge (not merely out of the centre band).
    blocking = [cc for cc in clusters if abs(cc["cy"]) <= p.sheep_close_y]
    if path_distance >= p.sheep_min_path:
        if trigger and now >= c._sheep_cooldown_until:
            c._sheep_streak += 1
        else:
            c._sheep_streak = 0
        if (not c._sheep_waiting
                and c._sheep_streak >= p.sheep_confirm_frames
                and now >= c._sheep_cooldown_until):
            c._sheep_waiting = True
            c._sheep_wait_start = now
            c._sheep_clear_start = None
            c._sheep_noticed += 1
        if c._sheep_waiting:
            waited = (now - c._sheep_wait_start
                      if c._sheep_wait_start is not None else float("inf"))
            timed_out = waited >= p.sheep_wait_timeout
            hold_done = waited >= p.sheep_min_hold
            if blocking and not timed_out:
                c._sheep_clear_start = None
            elif not hold_done and not timed_out:
                # Latch the hold: lidar visibility of the crossing body can
                # drop for frames while it stands / walks out of the lane.
                c._sheep_clear_start = None
            else:
                if c._sheep_clear_start is None:
                    c._sheep_clear_start = now
                # B1: a non-timeout release additionally requires the
                # corridor to be actually clear again (the planner's free
                # distance this frame >= sheep_release_free): releasing
                # while the body still blocks the lane let the deceleration
                # law re-creep the stopped robot into the contact zone
                # (980 m run_10 touched at free 0.75, still fully stopped).
                if (timed_out
                        or (now - c._sheep_clear_start
                            >= p.sheep_clear_time
                            and c.last_free >= p.sheep_release_free)):
                    c._sheep_waiting = False
                    c._sheep_wait_start = None
                    c._sheep_clear_start = None
                    c._sheep_streak = 0
                    if timed_out:
                        # Static look-alike (hay/foliage) kept us blocked;
                        # do not re-latch immediately on every frame.
                        c._sheep_cooldown_until = now + p.sheep_trigger_cooldown
    else:
        c._sheep_streak = 0
    c.last_debug["shw"] = int(c._sheep_waiting)
    c.last_debug["shsw"] = c._sheep_noticed
    c.last_debug["shc"] = len(trigger)
    c.last_debug["shb"] = len(blocking)
    if clusters:
        # Compact candidate summary for debugging false triggers.
        c.last_debug["shd"] = " | ".join(
            "n%d c%d(%d xy %.2f %.2f %.2f %.2f)" % (
                cc["n"], cc["cells"], cc["n"],
                cc["cx"], cc["cy"], cc["xspan"], cc["yspan"])
            for cc in sorted(clusters, key=lambda cc: cc["n"], reverse=True)[:2]
        )
    return c._sheep_waiting


def _fallback(c: Any, now: float) -> tuple[float, float]:
    if c._hold_short_enable:
        # NO_CLOUD frame: no odometry update, the hold anchor (re-arm
        # invariant) is stale.
        c._hold_spot = None
    if (
        c.last_update_time is not None
        and now - c.last_update_time > c.params.stale_timeout
    ):
        c.last_command = (0.0, 0.0)
    else:
        c.last_command = (0.0, 0.0)
    c.last_behavior_path = None
    g = c.start_escape_guard
    if g is not None:
        # Candidate-only: the unguarded core keeps the previous frame's
        # dict (stale, bit-identical baseline); the guarded core reports a
        # fresh fallback frame so the log cannot confuse it with the last
        # real planner frame.
        c.last_debug = {
            "n": 0,
            "g": (float(c.ground_coeff[2])
                   if c.ground_coeff is not None else None),
            "gs": c.good_ground_streak,
            "k": 0.0, "free": round(c.params.plan_range_m, 2),
            "v": 0.0, "w": 0.0,
            "lgs": c.local_ground_cells,
            "rowok": 0, "cb": 1, "lost": 0, "ret": -1,
            "sd": int(c._seg_start_done),
        }
    return c.last_command


# ---------------------------------------------------------------------------
# The per-frame behaviour step (the recovery/orbit/sheep block of process())
# ---------------------------------------------------------------------------

# Stillstand P1: an odom chord below this does not count as progress for
# the hold re-arm invariant (one hold per blockade episode).
HOLD_REARM_MIN_PROGRESS_M = 0.20

def _planner_issuing(c: Any, obstacles: np.ndarray) -> str:
    """Which planner branch produced this frame's command.

    Mirrors the v2 characterization mirror's planner-branch detection; the
    three branches are distinguishable by the issued command alone: the
    open branch runs iff the obstacle set is empty; the stop branch issues
    exactly ``(0.0, 0.0)``; the drive branch always issues a linear speed
    > 0.05 (``v = min(v_clear, v_cap)`` with ``v_clear > 0.05`` and
    ``v_cap >= max_speed - k_outer_wheel * plan_k_max * max_speed`` > 2.8 m/s
    for the shipped params).
    """
    if obstacles.size == 0 or obstacles.shape[0] == 0:
        return "planner_open"
    if c.last_command == (0.0, 0.0):
        return "planner_stop"
    return "planner_drive"


def _return_omega(
        c: Any,
        confirmed: tuple[float, float, float] | None,
        pose_yaw: float | None) -> float:
    """run_06 fix (test/plans/startfix_lost_return_fix.md): the return
    steering of the rowok=0 lost response.

    The return runs ALONG the last confirmed odom pose: the heading
    turns back to the confirmed yaw so the reverse (v = -0.5 m/s)
    runs straight back along the confirmed axis line, odometry only
    (no GT, no track, no seed).  The P gain (``return_kp``, 1/s) is
    rate-clamped to the EXISTING in-place spin budget
    (``escape_spin_rate``), so the return can never spin faster than
    the proven escape spin.  Without a confirmed pose or a yaw it
    degenerates to omega = 0 (plain straight reverse).
    """
    if confirmed is None or pose_yaw is None:
        return 0.0
    err = math.atan2(math.sin(confirmed[2] - pose_yaw),
                      math.cos(confirmed[2] - pose_yaw))
    cap = c.params.escape_spin_rate
    w = c.start_escape_guard.return_kp * err
    return max(-cap, min(cap, w))


def _start_escape_guard_step(
    c: Any,
    command: tuple[float, float],
    obstacles: np.ndarray,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
) -> tuple[tuple[float, float], bool]:
    """Candidate-only lost-track reacquire (switch on the guard).

    Runs at the TOP of ``behavior_step`` (before the sheep-wait and the
    stuck-recovery blocks) so the bounded response owns its frames: while
    reversing, holding the reacquire window, or halting, the recovery
    block below cannot overwrite the response.  Returns
    ``(command, owns_frame)``.

    With a confirmed corridor pose (``c._seg_confirmed``, latched by the
    core on bilateral-rowok frames), a lateral odometry deviation beyond
    ``lost_lat_m`` for ``lost_streak_frames`` consecutive moving frames
    means the track is lost - but 3a-v2 makes the streak evidence
    SUSTAINED: a streak frame additionally needs BOTH side sectors clear
    beyond ``rowok_dist_max_m`` (the rowok band edge, the existing guard
    threshold - no new parameter).  Inside the corridor at least one
    side always carries a row return, so only a genuine breakthrough
    into open ground clears both; a true curve that drives laterally
    off the confirmed axis (rows still alongside) never triggers (the
    v1 odometry-only trigger false-alarmed on the 990004 curve,
    run_23).  The response: reverse at ``reverse_speed_mps`` for at most
    ``reverse_max_s``, then hold for ``reacquire_window_s`` - the hold
    is the curve view (Kurvenblick, 3a-v2): it steers at the latched
    planned curvature (``_seg_last_kappa``, the planner's own blended
    ``prev_kappa`` at trigger) times the return speed, rate-clamped to
    the existing ``escape_spin_rate`` budget - not a dead stop - waiting
    for a rowok frame back inside the lateral band (heal); when the
    window expires, halt - but the halt heals again on a rowok frame
    (review F2) and is TIME-LIMITED to one further reacquire budget:
    after ``reacquire_window_s`` of halting without rowok the frame is
    handed back (fail-open, ret=1, path "halt_timeout") so the robot
    never stays v=0 because of the guard (48-series fix).  Every
    LOST-episode handback (heal, halt heal, halt fail-open) seeds
    ``c.prev_kappa`` from the latched curvature, so the planner resumes
    curved, not straight (3a-v2 curve view).  The guard is also
    a START-REGION guard: once the corridor has been stably tracked -
    rowok present for ``reacquire_window_s`` in TOTAL (cumulative, no
    continuity; a 10-Hz rowok flicker in short bursts resets nothing,
    review F1) - it is permanently disarmed and every frame is handed
    back untouched (exactly the old behaviour).  The reverse is gated by the rear
    clearance measured with the
    stuck-recovery stop envelope (``recovery_rear_extent_m`` + margin vs
    ``recovery_rear_min_move_m``, fail-open when the rear is clear) at
    trigger AND re-checked every reverse frame, aborting to the reacquire
    hold when the gap closes (review F1).  Writes the candidate debug
    keys on guarded frames only: ``lost`` (1 while actively reversing the
    response, else 0) and ``ret`` (-1 none, 0 lost-response incl. the
    reacquire hold, 1 reacquired, 2 halt); bit-identical otherwise.
    """
    g = c.start_escape_guard
    if g is None:
        return command, False
    p = c.params
    confirmed = c._seg_confirmed
    lat = None
    if (confirmed is not None and pose_xy is not None
            and pose_yaw is not None):
        nx, ny = -math.sin(confirmed[2]), math.cos(confirmed[2])
        lat = ((pose_xy[0] - confirmed[0]) * nx
               + (pose_xy[1] - confirmed[1]) * ny)
    # 3a-v2 trigger gate: nearest side-sector distances, one call per
    # guard step (the planner's own sector geometry, reused).
    left, right = side_distances(obstacles, p)
    # Start region (48-series v2 / review F1): the guard is a
    # start-region guard.  The corridor counts as stably tracked - and
    # the guard is permanently disarmed from then on, every frame
    # handed back untouched (exactly the old behaviour: planner,
    # sheep-wait, stuck recovery) - once rowok has been PRESENT for a
    # full reacquire_window_s in TOTAL (cumulative; no continuity).  At
    # 10 Hz the rowok evidence flickers in short bursts, so an UNBROKEN
    # streak never completes and the strict rule never latched on
    # 990004; counting the time rowok is present (any rowok=1 frame
    # accumulates the frame interval, gaps reset nothing) is
    # flicker-tolerant.  Same budget the response uses to wait for a
    # reacquire; no fixed meter value, no new parameter.  The start
    # escape happens in the first metres; the 48-series damage (guard
    # halts with rowok=0, free=0.5) happened far behind that point.
    dt = (now - c._seg_rowok_last_t
          if c._seg_rowok_last_t is not None else 0.0)
    c._seg_rowok_last_t = now
    if c._seg_rowok:
        c._seg_rowok_time += max(dt, 0.0)
    if not c._seg_start_done and c._seg_rowok_time >= g.reacquire_window_s:
        c._seg_start_done = True
        # disarm: clear any in-progress response state on the latch
        c._seg_halt = False
        c._seg_halt_since = None
        c._seg_lost = False
        c._seg_lost_streak = 0
        c._seg_reverse_until = None
        c._seg_reacquire_until = None
        c._seg_return = False
    if c._seg_start_done:
        c.last_debug["lost"] = 0
        c.last_debug["ret"] = -1
        return command, False
    if c._seg_halt:
        # Review F2: the halt must heal, not persist.  A bilateral-rowok
        # frame back inside the lateral band re-confirms the corridor
        # (the core re-latches the confirmed pose on rowok frames, so the
        # deviation is small here) and lifts the halt, handing the frame
        # back to the planner; without rowok the halt holds (0,0).
        if (c._seg_rowok and lat is not None
                and abs(lat) < g.lost_lat_m):
            c._seg_halt = False
            c._seg_lost = False
            c._seg_lost_streak = 0
            c._seg_reverse_until = None
            c._seg_reacquire_until = None
            c._seg_return = False
            c._seg_halt_since = None
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "reacquired")
            # 3a-v2 curve view: the LOST-episode handback seeds the
            # planner's curvature memory from the latch.
            c.prev_kappa = c._seg_last_kappa
            return command, False
        if c._seg_halt_since is None:
            c._seg_halt_since = now
        elif now - c._seg_halt_since >= g.reacquire_window_s:
            # 48-series fix: the halt is time-limited, not terminal.
            # After one more full window without rowok the frame is
            # handed back (fail-open - works even with rowok=0 for
            # good) so the robot never stays v=0 because of the guard;
            # the normal regime chain (planner, stuck recovery, spin
            # escape) takes over.  Worst-case guard ownership per lost
            # episode stays bounded: reverse 2.0 s + hold 3.0 s +
            # halt 3.0 s.
            c._seg_halt = False
            c._seg_halt_since = None
            c._seg_lost = False
            c._seg_lost_streak = 0
            c._seg_reverse_until = None
            c._seg_reacquire_until = None
            c._seg_return = False
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "halt_timeout")
            # 3a-v2 curve view: the LOST-episode handback seeds the
            # planner's curvature memory from the latch.
            c.prev_kappa = c._seg_last_kappa
            return command, False
        c.last_debug["lost"] = 0
        c.last_debug["ret"] = 2
        c.last_behavior_path = ("LOST", "halt")
        return (0.0, 0.0), True
    if c._seg_lost:
        if (lat is not None and c._seg_rowok
                and abs(lat) < g.lost_lat_m):
            # Healed: corridor evidence again inside the lateral band.
            c._seg_lost = False
            c._seg_lost_streak = 0
            c._seg_reverse_until = None
            c._seg_reacquire_until = None
            c._seg_return = False
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "reacquired")
            # 3a-v2 curve view: seed the planner's curvature memory from
            # the latch -- the planner resumes curved, not straight.
            c.prev_kappa = c._seg_last_kappa
            return command, False
        if (c._seg_reverse_until is not None
                and now < c._seg_reverse_until):
            # Review F1: the one-shot rear check at trigger is not enough
            # - re-measure every frame and abort to the reacquire hold
            # when the gap falls to the stuck-recovery stop envelope
            # (extent + margin below the minimum move); fail-open on a
            # clear rear keeps the bounded reverse.
            clearance = _rear_clearance(c, obstacles, p)
            if ((clearance - p.recovery_rear_extent_m
                 - p.recovery_rear_margin_m)
                    < p.recovery_rear_min_move_m):
                c._seg_reverse_until = None
            elif (c._seg_return and lat is not None
                    and abs(lat) < g.lost_lat_m):
                # run_06 fix: the return only needs to cross the
                # confirmed axis - back inside the lateral band the
                # reverse window is spent and the reacquire hold
                # finishes the episode (the rows re-confirm).
                c._seg_reverse_until = None
            else:
                c.last_debug["lost"] = 1
                c.last_debug["ret"] = 0
                c.last_behavior_path = ("LOST", "return" if c._seg_return
                                        else "reverse")
                return ((c._seg_reverse_v,
                          _return_omega(c, confirmed, pose_yaw)
                          if c._seg_return else 0.0)), True
        if c._seg_reacquire_until is None:
            c._seg_reacquire_until = now + g.reacquire_window_s
        if now < c._seg_reacquire_until:
            # The response is bounded and in progress: the reverse has
            # ended and the robot holds for the reacquire window.  The
            # live ``lost`` flag clears; ``ret``=0 marks the in-progress
            # response (the heal frame flips it to 1, expiry to 2).
            # 3a-v2 curve view: the hold is not a dead stop -- it steers
            # at the latched planned curvature times the return speed
            # (rate-clamped to the existing spin budget), so the rows
            # re-confirm while the heading already looks into the curve
            # the planner was following.
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 0
            c.last_behavior_path = ("LOST", "reacquire_hold")
            omega = float(np.clip(
                c._seg_last_kappa * g.return_speed_mps,
                -p.escape_spin_rate, p.escape_spin_rate))
            return (0.0, omega), True
        c._seg_halt = True
        c._seg_halt_since = now
        c._seg_lost = False
        c._seg_reverse_until = None
        c._seg_reacquire_until = None
        c._seg_return = False
        c.last_debug["lost"] = 0
        c.last_debug["ret"] = 2
        c.last_behavior_path = ("LOST", "halt")
        return (0.0, 0.0), True
    # Not lost: count the moving-frame lateral streak.  3a-v2: a streak
    # frame additionally needs BOTH side sectors clear beyond the rowok
    # band (``rowok_dist_max_m``) - sustained breakthrough evidence.
    # Inside the corridor at least one side always carries a row
    # return, so a true curve that drives laterally off the confirmed
    # axis never triggers (the v1 odometry-only trigger false-alarmed on
    # the 990004 curve, run_23); only a genuine breakout into open
    # ground clears both sectors for the same 3-frame window.
    if (lat is not None and abs(command[0]) > 0.05
            and abs(lat) > g.lost_lat_m
            and left > g.rowok_dist_max_m
            and right > g.rowok_dist_max_m):
        c._seg_lost_streak += 1
    else:
        c._seg_lost_streak = 0
    if c._seg_lost_streak >= g.lost_streak_frames:
        c._seg_lost = True
        # 3a-v2 curve view: latch the last planned curvature (the
        # planner's own blended kappa, written back every planner
        # frame) for the reacquire hold and the LOST-episode handback
        # seeding (see the handbacks above).
        c._seg_last_kappa = c.prev_kappa
        # Review F1: the reverse budget is the stuck-recovery stop
        # envelope - only reverse when the measured rear gap leaves
        # extent + margin + the minimum move (fail-open when clear).
        clearance = _rear_clearance(c, obstacles, p)
        c._seg_reverse_ok = ((clearance - p.recovery_rear_extent_m
                              - p.recovery_rear_margin_m)
                             >= p.recovery_rear_min_move_m)
        # run_06 fix (test/plans/startfix_lost_return_fix.md): with no
        # row evidence (rowok=0) and the robot laterally OFF the
        # confirmed axis, the reverse is the RETURN along the last
        # confirmed odom pose - a 0.5 m/s reverse that runs straight
        # back along the confirmed axis instead of an in-place
        # 1.2 m/s reverse; the rowok=1 or on-axis cases keep the
        # existing path untouched.
        c._seg_return = bool(c._seg_reverse_ok and lat is not None
                            and c._seg_rowok == 0
                            and abs(lat) > 1e-6)
        c._seg_reverse_v = (-(g.return_speed_mps if c._seg_return
                              else g.reverse_speed_mps)
                            if c._seg_reverse_ok else 0.0)
        c._seg_reverse_until = now + g.reverse_max_s
        c._seg_reacquire_until = None
        c.last_debug["lost"] = 1
        c.last_debug["ret"] = 0
        c.last_behavior_path = ("LOST", ("return" if c._seg_return
                                         else "reverse")
                                if c._seg_reverse_ok else "hold")
        return ((c._seg_reverse_v,
                _return_omega(c, confirmed, pose_yaw)
                if c._seg_return else 0.0)), True
    c.last_debug["lost"] = 0
    c.last_debug["ret"] = -1
    return command, False


def behavior_step(
    c: Any,
    command: tuple[float, float],
    obstacles: np.ndarray,
    robot_pts: np.ndarray,
    ground_heights: np.ndarray | None,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
    path_distance: float,
) -> tuple[float, float]:
    """Run the behaviour layer for one frame and return its command.

    Called from ``ControllerCore.process()`` after the planner; returns
    the frame's command and sets ``c.last_behavior_path`` (the
    ``(entry, issuing)`` regime pair, or ``None`` on NO_CLOUD frames via
    :func:`_fallback`).

    Chain contract (reserved guard positions): the frame walks the
    regimes below in this fixed order, and the FIRST branch that claims
    the frame decides the command and the regime pair (first-owner
    rule) -- every claiming branch returns immediately, so no later
    branch ever runs after a claim:

    1.  SHEEP_WAIT -- a crossing body blocks the corridor (claims).
    2.  SPIN -- an active spin-escape window: hold the spin, or cancel it
        back to the planner command on a forward gap (both claim); an
        expired spin window clears its state via :func:`_window_expiry`
        and falls through.
    3.  REVERSE -- an active reverse window: reverse-run clamps the
        deadline, a rear-clearance abort goes to AB1 (both claim); an
        expired reverse window clears its state via
        :func:`_window_expiry` and falls through.
    4.  HOLD -- the blocked-hold: hold (claims), cancel on a forward
        gap (falls through; the tail reports ``hold_cancel``), or once
        the hold has ended a rear abort goes to AB2 or the hold-end
        reverse start opens (both claim).
    5.  REVERSE -- the orbit/stuck start: a rear abort goes to AB3 or a
        reverse start opens (both claim).
    5.5 SHOULDER RETURN -- constructor switch (``_shoulder_on``) only,
        OFF the position is inert and the chain is bit-identical: an
        active arc is continued (success / rear abort AB1 / deadline /
        issue, all claim except the fail-open deadline), or on the
        hold-start entry frame the trigger gates + the static 9x5 sweep
        either claim the frame with the bounded reverse arc (srx=2) or
        record the search fail (srx=1, not claimed).  The per-frame
        ``sr``/``srx``/``srn`` status write sits after the start-escape
        guard (before position 1); the re-arm checks (reverse start,
        forward gap without an active arc) run there, and the SHEEP_WAIT
        claim clears the stage behind it.
    6.  HOLD -- stuck with the hold not yet done: enter the hold
        (claims).
    7.  REVERSE -- stuck with the hold already done: a rear abort goes
        to AB4 or a reverse start opens (both claim).
    8.  DRIVE -- the tail hands the planner command back (claims).

    The Stage-1 transition helpers :func:`_start_reverse`,
    :func:`_abort_recovery` and :func:`_window_expiry` hold the
    start-identical, abort-identical and expiry-identical state
    transitions; reverse-run and the turning-escape cancel keep their own
    branches on purpose.  Extension recipe for a new regime: insert its
    claiming branch at the chain position where its regime takes
    ownership, write its per-frame debug keys in the order its
    characterizations pin, reuse a transition helper when the transition
    shape is identical, and add a seam-level characterization in
    ``test/test_behavior_transitions.py``.

    Debug-key contract: the planner rebuilds ``c.last_debug`` every
    frame; the behaviour layer appends its keys without rewriting or
    removing a planner key, and writes each of its keys at most once per
    frame -- the per-frame key set and INSERTION ORDER are pinned by the
    characterizations and must not drift.
    """
    p = c.params
    hold_cancelled = False
    # Candidate-only lost-track response (guard switch): owns the frame
    # while reversing, holding the reacquire window, or halting, so the
    # stuck-recovery block below cannot overwrite the bounded response.
    command, _seg_owned = _start_escape_guard_step(
        c, command, obstacles, now, pose_xy, pose_yaw)
    if _seg_owned:
        # run_06 fix: the node publishes last_command (racer
        # _publish_command), not the process() return value (the cloud
        # callback discards it) - a guard-owned frame must write the
        # issued command to last_command like every other regime.
        c.last_command = command
        return command
    # Shoulder-return per-frame status (constructor switch, ON only):
    # the re-arm checks run BEFORE the regime chain, then the sr/srx/srn
    # keys are written (inserted after the planner keys and before any
    # other behaviour key).  Event frames (trigger / rear abort /
    # timeout / success at the 5.5 chain position) re-assert the keys
    # in-chain after this write ran, so the event code wins on its own
    # frame and the persistence codes hold until the next re-arm.
    #   (a) a new reverse start (the reverse counter moved on) re-arms;
    #   (b) a forward gap with no active arc window releases the latch;
    #   (c) the SHEEP_WAIT claim frame clears the state (behind the
    #       status write, so the claim frame keeps the pre-clear codes);
    #   (d) reset() clears the stage (core.reset).
    if c._shoulder_on:
        if (c._sr_latch
                and (c._recovery_count != c._sr_stage_rn
                     or (command[0] > p.recovery_zero_speed
                        and c._sr_until is None))):
            c._sr_latch = False
            c._sr_srx = 0
            c._sr_stage_rn = 0
            c._sr_until = None
            c._sr_target = None
            c._sr_anchor = None
        c.last_debug["sr"] = int(c._sr_latch)
        c.last_debug["srx"] = int(c._sr_srx)
        c.last_debug["srn"] = int(c._sr_n)
    # A crossing sheep blocks the corridor: wait until the body clears
    # the lane (or timeout); keep heading memory so we can resume.
    if p.sheep_wait_enable and _update_sheep_wait(
        c, robot_pts, c.ground_coeff, now, float(path_distance),
        ground_heights=ground_heights
    ):
        c.last_command = (0.0, 0.0)
        c.last_debug["shw"] = 1
        c._zero_since = None
        # The hold anchor (re-arm invariant) dies with a sheep wait: the
        # blocked episode is over, the next hold may re-arm.
        if c._hold_short_enable:
            c._hold_spot = None
        # The stop is for a crossing body, not a front+rear dead end:
        # drop the aborted-reverse streak so it cannot survive the wait
        # and trigger the spin escape one cycle early on resume.
        c._rb_streak = 0
        c.last_debug["rec"] = 0
        c.last_behavior_path = ("SHEEP_WAIT", "sheep_wait")
        # Re-arm (c): a sheep wait is a crossing body, not a static dead
        # end, so the blocked episode ends the shoulder stage.  The clear
        # runs after the per-frame status write above, so the claim frame
        # itself still reports the pre-clear codes (the clear shows from
        # the next frame).
        if c._shoulder_on:
            c._sr_latch = False
            c._sr_srx = 0
            c._sr_stage_rn = 0
            c._sr_until = None
            c._sr_target = None
            c._sr_anchor = None
        return c.last_command
    c.last_debug.setdefault("shw", 0)
    if p.recovery_enable:
        # Bounded in-place spin escape (see _maybe_start_escape). While
        # the spin window is active hold the spin command unless the
        # planner just found a forward gap this frame (planner-gated
        # abort); afterwards the cleared histories and zeroed hold/reverse
        # state make the hold/reverse cycle retry instead of the deadlock.
        if c._escape_until is not None:
            if now < c._escape_until:
                if command[0] > p.recovery_zero_speed:
                    # The corridor is traversable again: cancel the spin
                    # immediately and hand the forward command back.
                    c._escape_until = None
                    c._escape_omega = 0.0
                    c._rb_streak = 0
                    c._escape_count = 0
                    c._zero_since = None
                    c._recovery_hold_until = None
                    c._recovery_hold_done = False
                    if c._hold_short_enable:
                        # The spin ended (planner-gated cancel): a new
                        # episode, the hold anchor is stale.
                        c._hold_spot = None
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_debug["rec"] = 0
                    c.last_debug["esc"] = 0
                    c.last_debug["escx"] = 1
                    c.last_behavior_path = ("DRIVE", "spin_cancel")
                    return command
                c.last_command = (0.0, c._escape_omega)
                c.last_debug["rec"] = 0
                c.last_debug["esc"] = 1
                c.last_behavior_path = ("SPIN", "spin_hold")
                return c.last_command
            c._escape_until = None
            c._escape_omega = 0.0
            c._rb_streak = 0
            c._recovery_hold_until = None
            c._recovery_hold_done = False
            if c._hold_short_enable:
                # The spin window expired: a new episode, the hold
                # anchor is stale.
                c._hold_spot = None
            _window_expiry(c, now, p)
            c.last_debug["esc"] = 0
        if c._recovery_until is not None:
            if now < c._recovery_until:
                budget = _reverse_budget(c, obstacles, p)
                if budget <= 0.0:
                    # Rear lidar sees an obstacle inside the safe reverse
                    # margin: abort rather than back into it (AB1).
                    return _abort_recovery(
                        c, obstacles, now, p,
                        spin_issuing="abort_ab1_spin",
                        abort_issuing="abort_ab1",
                        clear_reverse_window=True,
                        clear_zero_since=True,
                        clear_movement_histories=True)
                c._recovery_until = min(c._recovery_until, now + budget)
                c._rb_streak = 0
                c._escape_count = 0
                c.last_command = (-p.recovery_reverse_speed, 0.0)
                c.last_debug["rec"] = 1
                c.last_debug["rn"] = c._recovery_count
                c.last_behavior_path = ("REVERSE", "reverse_run")
                return c.last_command
            c._recovery_until = None
            _window_expiry(c, now, p)
        # A blocked corridor may clear by itself (crossing sheep, moving
        # obstacle). Before backing out, hold still for several seconds;
        # cancel the hold as soon as a forward gap opens.
        if c._recovery_hold_until is not None:
            if command[0] > p.recovery_zero_speed:
                c._recovery_hold_until = None
                c._recovery_hold_done = False
                c._rb_streak = 0
                hold_cancelled = True
            elif now < c._recovery_hold_until:
                c.last_command = (0.0, 0.0)
                c.last_debug["rec"] = 0
                c.last_debug["rhold"] = 1
                c.last_behavior_path = ("HOLD", "hold")
                return c.last_command
            else:
                c._recovery_hold_until = None
                c._recovery_hold_done = True
                budget = _reverse_budget(c, obstacles, p)
                if budget <= 0.0:
                    return _abort_recovery(
                        c, obstacles, now, p,
                        spin_issuing="abort_ab2_spin",
                        abort_issuing="abort_ab2",
                        clear_zero_since=True,
                        clear_hold_done=True,
                        hold_debug=0)
                return _start_reverse(
                    c, now, budget, p, "reverse_start_holdend")
        # Orbit / trapped-in-place detection using odometry only: moving
        # at speed but not getting anywhere for a few seconds means we
        # are circling a hazard or stuck on a wall.
        orbit_stuck = False
        if pose_xy is not None:
            c._pos_hist.append((now, pose_xy[0], pose_xy[1]))
            if pose_yaw is not None:
                c._yaw_hist.append(
                    (now, pose_yaw, pose_xy[0], pose_xy[1]))
            while (c._pos_hist
                   and now - c._pos_hist[0][0] > p.recovery_orbit_window):
                c._pos_hist.pop(0)
            if c._pos_hist:
                t0, x0, y0 = c._pos_hist[0]
                if (now - t0 >= p.recovery_orbit_window - 0.15
                        and math.hypot(pose_xy[0] - x0, pose_xy[1] - y0)
                        <= p.recovery_orbit_radius
                        and command[0] > 0.3):
                    orbit_stuck = True
        if (p.recovery_orbit_yaw_enable
                and pose_xy is not None
                and command[0] > 0.3
                and not orbit_stuck
                and _multi_scale_orbit(c, now)):
            orbit_stuck = True
            c.last_debug["roy"] = 1
        stuck = False
        if command[0] <= p.recovery_zero_speed:
            if c._zero_since is None:
                c._zero_since = now
            else:
                # Once one hold+reverse cycle proved the gap is a static
                # dead end, repeat reverse cycles promptly to back out.
                limit = 0.35 if c._recovery_hold_done else p.recovery_stuck_time
                if now - c._zero_since >= limit:
                    stuck = True
        else:
            c._zero_since = None
            c._recovery_hold_done = False
            if not orbit_stuck:
                # The planner found a forward gap: the blocked-hold /
                # aborted-reverse bookkeeping is stale. While orbiting a
                # hazard the forward command stays high even though the
                # robot makes no progress, so let the streak and the
                # escape counter accumulate there instead.
                c._rb_streak = 0
                c._escape_count = 0
        if orbit_stuck and now >= c._recovery_cooldown_until:
            budget = _reverse_budget(c, obstacles, p)
            if budget <= 0.0:
                return _abort_recovery(
                    c, obstacles, now, p,
                    spin_issuing="abort_ab3_spin",
                    abort_issuing="abort_ab3")
            return _start_reverse(
                c, now, budget, p, "reverse_start_orbit")
        # 5.5 SHOULDER RETURN (constructor switch, ON only): the bounded,
        # lidar-validated reverse arc at the hold-start entry frame (the
        # frame the baseline assigns to position 6; invariant 2: the
        # trigger never fires on a position-7 frame, where the hold-spot
        # exclusion below closes the gate -- a stuck pose never moved
        # from the hold anchor).
        #
        #   Role A (active arc, the trigger frame is an arc frame):
        #   success (recovered forward gap) -> rear abort (AB1
        #   verbatim, the latch stays armed) -> deadline (timeout,
        #   fail-open fall-through) -> issue the bounded arc.
        #
        #   Role B (not yet latched): the trigger gates in spec order --
        #   shw == 0 and shb == 0 (this frame's last_debug), the chain
        #   ``stuck`` variable, last_free <= 0.75, valid odometry, the
        #   |L - R| / 2 >= 0.40 offset, the hold-spot (hra) exclusion --
        #   then the static 9x5 sweep: a qualified cell claims the frame
        #   with the arc (srx=2), a search fail records srx=1 and is NOT
        #   claimed (the baseline hold proceeds).
        #
        # The per-frame sr/srx/srn status write ran after the start-
        # escape guard above; every branch here re-asserts the event
        # codes in-chain after that write.
        if c._shoulder_on:
            if c._sr_latch and c._sr_until is not None:
                # A. active arc frame.
                if (command[0] > p.recovery_zero_speed
                        and c.last_free >= _SR_SUCCESS_FREE_M):
                    # Success: the recovered forward gap clears the
                    # success floor -- hand the planner command back
                    # (the spin-cancel shape); srx=5 on this frame only,
                    # the stage is cleared behind it.
                    c.last_debug["rec"] = 0
                    c.last_debug["sr"] = 1
                    c.last_debug["srx"] = 5
                    c.last_debug["srn"] = c._sr_n
                    c.last_behavior_path = ("DRIVE", "shoulder_cancel")
                    c._sr_latch = False
                    c._sr_srx = 0
                    c._sr_until = None
                    c._sr_target = None
                    c._sr_anchor = None
                    return command
                budget = _reverse_budget(c, obstacles, p)
                if budget <= 0.0:
                    # Rear abort (AB1 verbatim): the abort owns the
                    # frame; srx=3 persists until the next re-arm and
                    # the latch stays armed (the stage is spent).
                    c._sr_srx = 3
                    c._sr_until = None
                    c._sr_target = None
                    c._sr_anchor = None
                    c.last_debug["sr"] = 1
                    c.last_debug["srx"] = 3
                    c.last_debug["srn"] = c._sr_n
                    return _abort_recovery(
                        c, obstacles, now, p,
                        spin_issuing="abort_ab1_spin",
                        abort_issuing="abort_ab1",
                        clear_reverse_window=True,
                        clear_zero_since=True,
                        clear_movement_histories=True)
                if (now >= c._sr_until
                        or pose_xy is None or pose_yaw is None):
                    # Deadline (or odometry lost, fail-open): the
                    # timeout code srx=4 persists until the next
                    # re-arm; fall through to the baseline.
                    c._sr_srx = 4
                    c._sr_until = None
                    c._sr_target = None
                    c._sr_anchor = None
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_debug["sr"] = 1
                    c.last_debug["srx"] = 4
                    c.last_debug["srn"] = c._sr_n
                else:
                    # Issue the bounded arc toward the swept target
                    # pose.  The deadline is the nominal
                    # recovery_reverse_time from the trigger (spec 5:
                    # "Dauer <= recovery_reverse_time"); the per-frame
                    # rear budget only rear-aborts at <= 0 -- it does
                    # NOT shrink the deadline (and there is no rear
                    # check on the trigger frame itself).
                    v, w = _sr_arc_command(c, p, pose_xy[1], pose_yaw)
                    c.last_command = (v, w)
                    c.last_debug["rec"] = 1
                    c.last_debug["sr"] = 1
                    c.last_debug["srx"] = c._sr_srx
                    c.last_debug["srn"] = c._sr_n
                    c.last_behavior_path = ("REVERSE", "shoulder_arc")
                    return c.last_command
            elif (not c._sr_latch
                    and stuck
                    and int(c.last_debug.get("shw", 0)) == 0
                    and int(c.last_debug.get("shb", 0)) == 0
                    and c.last_free <= _SR_FREE_MAX_M
                    and pose_xy is not None
                    and pose_yaw is not None):
                left, right = side_distances(obstacles, p)
                if (abs(left - right) / 2.0 >= _SR_OFFSET_MIN_M
                        and not (c._hold_short_enable
                                 and c._hold_spot is not None
                                 and math.hypot(
                                     pose_xy[0] - c._hold_spot[0],
                                     pose_xy[1] - c._hold_spot[1])
                                 < HOLD_REARM_MIN_PROGRESS_M)):
                    dy_t, dth_t, fmax_t, qual = _sr_sweep(
                        c, obstacles, p)
                    c._sr_latch = True
                    c._sr_n += 1
                    c._sr_stage_rn = c._recovery_count
                    if qual:
                        # Trigger (claim): the bounded reverse arc
                        # replaces the hold-start entry; the arc law is
                        # issued at the anchor (no rear check on this
                        # frame).
                        c._sr_target = (dy_t, dth_t, fmax_t)
                        c._sr_anchor = (pose_xy[0], pose_xy[1],
                                        pose_yaw)
                        c._sr_until = now + p.recovery_reverse_time
                        # srx=2 is frame-local: this frame's debug dict
                        # carries the 2, but the state stays 0, so the
                        # per-frame status write on the arc frames
                        # reports 0 (the per-frame srx pins).
                        c.last_debug["sr"] = 1
                        c.last_debug["srx"] = 2
                        c.last_debug["srn"] = c._sr_n
                        c.last_debug["rec"] = 1
                        v, w = _sr_arc_command(c, p, pose_xy[1], pose_yaw)
                        c.last_command = (v, w)
                        c.last_behavior_path = ("REVERSE", "shoulder_arc")
                        return c.last_command
                    # Search fail: srx=1, NOT claimed -- the baseline
                    # hold proceeds (fall through); the latch persists
                    # until the next re-arm.
                    c._sr_srx = 1
                    c.last_debug["sr"] = 1
                    c.last_debug["srx"] = 1
                    c.last_debug["srn"] = c._sr_n
        # The hold anchor (re-arm invariant) dies with odom progress:
        # the blockade episode is over and the next hold may re-arm.
        if (c._hold_short_enable and c._hold_spot is not None
                and pose_xy is not None
                and math.hypot(pose_xy[0] - c._hold_spot[0],
                               pose_xy[1] - c._hold_spot[1])
                >= HOLD_REARM_MIN_PROGRESS_M):
            c._hold_spot = None
        if stuck and now >= c._recovery_cooldown_until and not c._recovery_hold_done:
            if (c._hold_short_enable
                    and c._hold_spot is not None
                    and pose_xy is not None
                    and math.hypot(pose_xy[0] - c._hold_spot[0],
                                   pose_xy[1] - c._hold_spot[1])
                    < HOLD_REARM_MIN_PROGRESS_M):
                # Re-arm invariant: a cancelled or expired hold re-arms
                # only after odom progress from its anchor. Without the
                # progress the transient planner opening cancels the
                # hold, one stuck second later a fresh hold re-arms,
                # and the reverse never happens (run_09: 40 s rhold,
                # 0 rec). Fall through to the reverse attempt instead.
                c._recovery_hold_done = True
                c.last_debug["hra"] = 1
            else:
                if c._hold_short_enable:
                    # Sheep suspicion keeps the long hold; otherwise the
                    # short hold, regardless of path distance.
                    suspicion = (
                        int(c.last_debug.get("shw", 0))
                        or (int(c.last_debug.get("shc", 0))
                            + int(c.last_debug.get("shb", 0))))
                    hold_s = (p.recovery_hold_time
                              if suspicion else p.recovery_hold_time_early)
                else:
                    hold_s = (p.recovery_hold_time_early
                              if path_distance < p.recovery_early_path
                              else p.recovery_hold_time)
                c._recovery_hold_until = now + hold_s
                if c._hold_short_enable and pose_xy is not None:
                    c._hold_spot = (pose_xy[0], pose_xy[1])
                c.last_command = (0.0, 0.0)
                c.last_debug["rec"] = 0
                c.last_debug["rhold"] = 1
                c.last_behavior_path = ("HOLD", "hold_start")
                return c.last_command
        if stuck and now >= c._recovery_cooldown_until and c._recovery_hold_done:
            budget = _reverse_budget(c, obstacles, p)
            if budget <= 0.0:
                return _abort_recovery(
                    c, obstacles, now, p,
                    spin_issuing="abort_ab4_spin",
                    abort_issuing="abort_ab4",
                    clear_hold_done=True)
            return _start_reverse(
                c, now, budget, p, "reverse_start_stuck")
    c.last_debug["rec"] = 0
    if hold_cancelled:
        c.last_behavior_path = ("DRIVE", "hold_cancel")
    else:
        c.last_behavior_path = ("DRIVE", _planner_issuing(c, obstacles))
    return command


def step(
    c: Any,
    f: Any,
    command: tuple[float, float],
) -> tuple[float, float]:
    """The thin behaviour seam of the process() decomposition (b03).

    Runs :func:`behavior_step` on the frame's per-frame artefacts -- the
    duck-typed ``f`` is the :class:`frame.Frame` the perception phase
    produced (``obstacles``, ``robot_pts``, ``ground_heights``, ``now``,
    ``pose_xy``, ``pose_yaw``, ``path_distance``) and ``command`` is the
    planner's decision command.  Everything downstream is unchanged: the
    same regime chain and first-owner rule, the same pinned per-frame
    debug-key insertions, the same ``c.last_behavior_path`` trace hook.
    :func:`behavior_step` itself is unchanged and stays the public seam.
    """
    return behavior_step(
        c, command, f.obstacles, f.robot_pts, f.ground_heights,
        f.now, f.pose_xy, f.pose_yaw, f.path_distance)
