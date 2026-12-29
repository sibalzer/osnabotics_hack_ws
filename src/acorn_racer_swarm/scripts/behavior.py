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
from the sibling ``planner`` module (3a-v2 lost-track trigger gate).
``planner`` itself imports only stdlib, numpy and ``frame`` and never
imports ``behavior`` -- no cycle.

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
    ``_sheep_prereg_enable``   candidate switch (constructor-only, OFF =
                               bit-identical baseline)
    ``_sheep_prereg``          armed pre-alert frame counter (single dense
                               in-band frame; None when inactive/expired)
   ``_sheep_static_enable``   run_16 re-hold suppression switch
                               (constructor-only, OFF = bit-identical)
   ``_sheep_static_anchor``   (wx, wy, t_release) world anchor of the last
                               timed-out static candidate (None until a
                               timeout release sets it)
   ``_sheep_static_block_xy`` last blocking-cluster centre (cx, cy, robot
                               frame) seen while waiting: the anchor
                               transform source
    ``_sheep_wait_start``      wait latch timestamp
    ``_sheep_clear_start``     cluster-absence release timer start
    ``_sheep_noticed``         latched-wait counter (debug)
    ``_sheep_cooldown_until``  trigger cooldown after a timeout release
    ``_sheep_prev_block_cy``   |cy| of the previous blocking sighting
                                (-1.0 = none; release-tail trend key)
    ``_sheep_last_block_cy``   |cy| of the last blocking sighting
                                (release-tail trend key)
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


def _eb_rear_envelope(p: Any) -> float:
    """The full reverse travel an ungated reverse may use: the rear
    band's own limit (reverse speed x reverse time plus rear extent and
    safety margin) that ``_rear_clearance`` scans behind for."""
    return (p.recovery_reverse_speed * p.recovery_reverse_time
            + p.recovery_rear_extent_m + p.recovery_rear_margin_m)


def _eb_gate_active(
    c: Any,
    p: Any,
    gate: Any,
    obstacles: np.ndarray,
    path_distance: float,
) -> bool:
    """The early-boundary context test at a would-be reverse start:
    early in the run (path distance below the early-recovery line), at
    a curved position (the last planned curvature at/above the gate's
    kappa_min), or close to a rear boundary (rear clearance below the
    full reverse travel).  Any term gates the reverse; none is read
    from GT, track files or seeds."""
    if path_distance < p.recovery_early_path:
        return True
    if abs(c.prev_kappa) >= gate.kappa_min:
        return True
    return _rear_clearance(c, obstacles, p) < _eb_rear_envelope(p)


def _eb_arc_free(
    c: Any, kappa: float, obstacles: np.ndarray, p: Any
) -> float:
    """The planner-quantised free length of the single constant-
    curvature arc (curvature ``kappa``) from the robot origin: the
    first arc step that enters an inflated cell, else the last step.
    Rasterised exactly like ``planner.plan_corridor_arcs`` (same grid,
    same inflation radius, same step quantisation) for one curvature
    only; the planner itself is untouched.  Used by the early-boundary
    gate to probe the row arc the realign window would re-scan."""
    cell = p.plan_cell_m
    x_min = -1.0
    y_lim = 8.0
    x_max = p.plan_range_m + 1.0
    nx = int(math.ceil((x_max - x_min) / cell)) + 1
    ny = int(math.ceil(2.0 * y_lim / cell)) + 1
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
    steps = np.arange(p.plan_first_m, p.plan_range_m + 1e-9,
                     p.plan_step_m)
    if abs(kappa) < 1e-6:
        xs = steps
        ys = np.zeros_like(steps)
    else:
        angle = kappa * steps
        xs = np.sin(angle) / kappa
        ys = (1.0 - np.cos(angle)) / kappa
    gx = np.floor((xs - x_min) / cell).astype(np.int64)
    gy = np.floor((ys + y_lim) / cell).astype(np.int64)
    inside = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    gx = np.clip(gx, 0, nx - 1)
    gy = np.clip(gy, 0, ny - 1)
    hit = inflated[gx, gy] & inside
    return float(steps[np.argmax(hit)] if hit.any() else steps[-1])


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
    c: Any,
    obstacles: np.ndarray,
    now: float,
    p: Any,
    *,
    pose_xy: tuple[float, float] | None = None,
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
    if (getattr(c, "_anchor_static_enable", False)
            and min(left, right) < ANCHOR_STATIC_SPIN_GUARD_M
            and _anchor_static_confirmed(c, now)
            and _anchor_static_at_spot(c, pose_xy, now)):
        # Anchor-static spin guard (Class-B, switch ON only): both side
        # sectors too tight for a bounded in-place spin -> never start
        # the spin (it would sweep into the wall before it can clear the
        # sector).  Fail-open: the streak (already incremented above) is
        # dropped back to 0 and the caller's legacy abort + recovery
        # cooldown stay in effect; one-shot shag telemetry token.
        #
        # Guard scope (B1-v2): the block applies ONLY in confirmed
        # timeout-anchor context -- >= 2 registered sheep-wait
        # timeouts at the same fresh spot (``_anchor_static_confirmed``)
        # AND the current pose within the re-hold radius of that spot
        # (``_anchor_static_at_spot``; pose None -> fail-open OFF).
        # The pre-B1-v2 guard keyed on the enable switch alone, so it
        # deadlocked every tight-sector escape on a plain anchor-ON run
        # (no confirmed anchor possible) -- the B1 regression.  Every
        # unconfirmed context (no anchor yet, count < 2, stale
        # registration, pose off the spot, no pose, switch OFF) takes
        # the exact OFF behaviour: the spin is allowed and the streak
        # is kept (no shag / shagc).
        c._rb_streak = 0
        c.last_debug["shag"] = 1
        # B1-v2 telemetry: the cumulative spin-guard counter (ON-only,
        # same rewrite contract as egc).
        c._shag_count += 1
        c.last_debug["shagc"] = c._shag_count
        return False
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
    obstacles: np.ndarray | None = None,
    path_distance: float | None = None,
    *,
    pose_xy: tuple[float, float] | None = None,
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

    Early-boundary gate hook (candidate-only, inert when
    ``c.early_boundary_gate`` is None or the context inputs are not
    passed): a would-be reverse started early in the run, at a curved
    position or close to a rear boundary is answered by either the
    bounded forward-only realign window (probe arc free at least
    ``gate.realign_min_free_m``; the frame is claimed
    ``("REALIGN", "realign_start")``) or the shared bounded spin/zero
    abort (AB3 shape).
    """
    gate = c.early_boundary_gate
    if gate is not None and obstacles is not None \
            and path_distance is not None:
        if _eb_gate_active(c, p, gate, obstacles, path_distance):
            if abs(c.prev_kappa) > 1e-6:
                kappa_probe = math.copysign(
                    gate.kappa_probe, c.prev_kappa)
            else:
                kappa_probe = gate.kappa_probe
            free = _eb_arc_free(c, kappa_probe, obstacles, p)
            c.last_debug["eg"] = 1
            # B1-v2 telemetry: the cumulative gate-event counter
            # (ON-only; the fresh value is written on the event frame
            # itself so the last frame of the run carries the full
            # count, and behavior_step re-writes it on every following
            # valid frame).
            c._eb_eg_count += 1
            c.last_debug["egc"] = c._eb_eg_count
            if free >= gate.realign_min_free_m:
                # Forward-only bounded realign: re-scan the row arc
                # slowly instead of backing toward the boundary
                # (window bookkeeping mirrors the reverse start minus
                # the reverse counter/window: no _recovery_until, no
                # _recovery_count, no rn key).
                c._eb_until = now + gate.realign_max_s
                c._eb_kappa = kappa_probe
                c._rb_streak = 0
                c._escape_count = 0
                c._recovery_cooldown_until = (
                    c._eb_until + p.recovery_cooldown)
                c._zero_since = None
                c._pos_hist.clear()
                c._yaw_hist.clear()
                c.last_command = (
                    gate.realign_speed,
                    float(np.clip(
                        kappa_probe * gate.realign_speed,
                        -p.max_turn_rate, p.max_turn_rate)))
                c.last_debug["rec"] = 1
                c.last_debug["eb"] = 1
                c.last_debug["ebf"] = round(float(free), 2)
                # B1-v2 telemetry: the cumulative realign-arm counter
                # counts the realign_start frames ONLY (the eb=1 key
                # also marks the window's hold frames).
                c._eb_arm_count += 1
                c.last_debug["ebac"] = c._eb_arm_count
                c.last_behavior_path = ("REALIGN", "realign_start")
                return c.last_command
            # The probe arc is not free enough: fall back to the
            # shared bounded spin/zero abort (AB3 shape).
            return _abort_recovery(
                c, obstacles, now, p,
                spin_issuing="eb_abort_spin",
                abort_issuing="eb_abort",
                pose_xy=pose_xy)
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
    pose_xy: tuple[float, float] | None = None,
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
    if _maybe_start_escape(c, obstacles, now, p, pose_xy=pose_xy):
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
    pz = z[mask]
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
        entry = {
            "n": int(idxs.size), "cells": len(comp),
            "cx": cx, "cy": cy, "xspan": xspan, "yspan": yspan,
        }
        # Anchor moving-detection source (switch ON only): the raw
        # robot-frame points of the cluster, so the observation can
        # compare the WORLD point sets frame-to-frame (a moving sheep
        # shifts every world point; an identical rest object keeps its
        # world points even when cell quantization/boundary clipping
        # changes the apparent centroid).  OFF path: no extra field, no
        # debug change, bit-identical legacy clusters.
        if c._sheep_static_enable:
            entry["pts"] = np.column_stack((px[idxs], py[idxs], pz[idxs]))
        clusters.append(entry)
    return clusters


# ---------------------------------------------------------------------------
# Sheep pre-alert (preregistration) — candidate switch
# ``sheep_prereg_enable`` (constructor-only, default OFF, NOT a
# ControllerParams field; ON only in the measurement copy).
#
# The nodrop contract has no single-frame latch: the removed tier-2
# (commit 486059d, ``sheep_single_frame_min_points``) latched one dense
# in-band frame immediately and produced three measured false latches on
# static look-alikes in the 8-recording replay, so it was dropped.  Case
# run_32 shows the residual: a sheep crossing visible in ONE 10 Hz frame
# (n43, xy 4.85 -1.08 0.69 1.11, shc=1) whose near-range return then
# degrades to nothing (next 1 Hz samples shc=0) — no wait, generic law
# into the contact zone (free 0.5-0.75 m, touched 5.16 s after the
# sighting).
#
# The ON path arms a PRE-ALERT on that same dense single frame (never a
# wait): it holds the robot at the existing clear line (planner free <
# sheep_release_free) for a frame-counted sensor window and expires with
# no effect.  A wait latches while the pre-alert is armed ONLY through
# the unchanged tier-1 2-consecutive-frame confirm — the pre-alert itself
# confirms nothing (no single-frame latch, no fragment/motion confirm).
# An earlier variant also confirmed from a motion fragment near the
# odometry-predicted arm centre (>= 2 x sheep_cell apparent
# world-centroid displacement); the 18-recording replay REFUTED it: the
# static wall/terrain cluster t3r1 (n54, xy 1.49 -0.97 0.58 1.33)
# "moved" >= 0.60 m of apparent centroid displacement by window/ground
# clipping alone and latched a 10.5 s false wait (t3r1, i=1221), so the
# fragment confirmation is removed and tier-1 is the only confirm.
# OFF: nothing of this runs (no state, no debug key) — bit-identical.
# ---------------------------------------------------------------------------

#: arm point minimum of the removed tier-2 latch (486059d
#: ``sheep_single_frame_min_points`` = 42 = 1.5 x the 28-pt cluster gate
#: minimum; measured decisive sheep frames 42-184 pts, measured hay/wall
#: specks 35-36 pts).  run_32 sighting n43 >= 42.
SHEEP_PREREG_ARM_POINTS = 42
#: sensor-frame window: 20 frames = 2.0 s at the 10 Hz lidar rate — the
#: measured 1 Hz sample spacing is 1.000-1.156 s across the three 96-run
#: series (10-11.6 frames) plus one sampling interval.  Frame-counted,
#: not a wall-clock/crossing time.
SHEEP_PREREG_FRAMES = 20
#: own-odometry progress (meters of ``path_distance`` since the last hold
#: release) that disarms the timeout stagger and re-arms the FULL
#: ``sheep_wait_timeout``; 19.99 m does not (strict >=).  The check runs
#: only while NOT waiting (no reset during an active hold), and the
#: reference only advances with travel distance (standing still never
#: resets; no scored scene drives reverse).  Default of the
#: ``sheep_timeout_decay_reset_path`` constructor kwarg (see
#: core.ControllerCore).
SHEEP_TIMEOUT_DECAY_RESET_M = 20.0
#: anchor-static spin guard (Class-B, switch ``sheep_anchor_static_enable``,
#: default OFF = inert): minimum of BOTH side-sector clearances below
#: which an in-place spin escape never starts (fail-open to the caller's
#: legacy abort + recovery cooldown).  0.7 m sits in the measured
#: Scene-A clearance band (tight side 0.60 m vs open side 12 m; a spin
#: started in a 0.6 m sector sweeps into the wall before it can clear
#: the sector) -- see the spin-guard unit test (S6).
ANCHOR_STATIC_SPIN_GUARD_M = 0.7


def _sheep_edge_confirm_ok(c: Any) -> bool:
    """Blockerfix band-edge continuity gate (switch
    ``sheep_edge_confirm_enable``, default False = always True, the
    legacy path).

    The repaired-GT adjudication of the 18 recordings (reports/issues/
    sheep_blockerfix_spec.md) reclassified all 9 cand latch episodes as
    false waits; the two blockers (extra1-02, extra1-03) are a TWO-frame
    static band-edge flicker with |cy| up to 1.11 m -- the sheep
    3.08-3.24 m away in terrain the robot was circling.  No static
    shape or |cy| threshold separates the classes (the true run07
    cluster is shape-identical to the false extra1-03 cluster), but
    every measured true crossing persists for seconds (waits 4.89-
    14.25 s) while the false class vanishes after exactly 2 in-band
    frames.  The gate therefore demands continuity only where the
    confirm pair touched the band edge (either frame's |cy| above
    ``sheep_clear_edge``): such a pair latches at streak
    ``sheep_confirm_frames + 1`` (3) instead of the legacy 2-frame
    confirm; a centre pair (both frames at/near centre, |cy| <=
    ``sheep_clear_edge``) keeps the legacy 2-frame confirm verbatim.
    The pair is the max |cy| over the trigger clusters of the last two
    streak-counted frames (sentinel -1.0 before the first sighting).
    """
    p = c.params
    if not c._sheep_edge_confirm_enable:
        return True
    if (c._sheep_prev_edge_cy <= p.sheep_clear_edge
            and c._sheep_last_edge_cy <= p.sheep_clear_edge):
        return True
    return c._sheep_streak >= p.sheep_confirm_frames + 1


# Numerical identity tolerance (metres) for WORLD point matching of
# the same rest object between consecutive 10 Hz trigger frames.  This
# is the float re-projection noise floor, NOT a physical motion
# threshold: a moving crossing sheep shifts every world point by
# v*dt (0.0045..0.0065 m per frame at the slow crossings), while an
# identical stationary look-alike keeps its world points (even when
# robot motion shifts cell quantization / boundary clipping and the
# apparent centroid moves 0.02-0.05 m).  Conservative safety-first:
# any current anchor-near cluster with even ONE world point that has no
# identity-matching point in the previous frame's anchor-near clusters
# marks the candidate as moving/not-the-rest-object and BLOCKS the
# suppression (the wait latches).
_SHEEP_STATIC_IDENTITY_EPS = 1e-6


def _sheep_world_points(pts: np.ndarray, pose_xy: tuple[float, float],
                        cos_y: float, sin_y: float) -> np.ndarray:
    """Robot-frame xyz points -> WORLD xyz for the planar odometry pose."""
    wx = pose_xy[0] + pts[:, 0] * cos_y - pts[:, 1] * sin_y
    wy = pose_xy[1] + pts[:, 0] * sin_y + pts[:, 1] * cos_y
    return np.column_stack((wx, wy, pts[:, 2]))


def _sheep_static_cluster_identical(cur: np.ndarray,
                                    prev: np.ndarray) -> bool:
    """True iff EVERY world point of ``cur`` has an identical-tolerance
    point in the previous cluster ``prev`` (a retained-subset match: a
    static box whose cell quantization/boundary clipping changes keeps
    all its world points; a moving sheep's shifted points match none)."""
    if cur.size == 0 or prev.size == 0:
        return False
    diff = cur[:, None, :] - prev[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    nearest = np.sqrt(d2.min(axis=1))
    return bool(np.all(nearest <= _SHEEP_STATIC_IDENTITY_EPS))


def _sheep_static_rehold_observe(
    c: Any,
    trigger: list,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
) -> None:
    """Moving-detection observation for the run_16 re-hold gate
    (switch ``sheep_static_rehold_enable``; OFF = inert no-op).

    On every streak-counted trigger frame, remember the WORLD-frame raw
    point sets of the trigger clusters inside the fresh anchor's radius.
    A candidate is the identical rest object only if every current
    anchor-near cluster's world points are the SAME points as a cluster
    of the previous streak frame (to the numerical identity floor).
    Any point drift (a moving sheep translates its whole point set), or
    a newly appearing anchor-near cluster at streak >= 2, sets
    ``_sheep_static_obs_moving``: the candidate is then NOT suppressed
    -- the wait latches (a moving real sheep detection must never be
    cancelled by the anchor).  No new debug key, no new physical
    threshold: the tolerance is the float identity floor and the match
    is restricted to the retained subset (stationary rest object),
    which is why centroid/quantization flicker cannot fake motion.
    """
    if not c._sheep_static_enable:
        return
    anchor = c._sheep_static_anchor
    if (anchor is None or pose_xy is None or pose_yaw is None
            or now - anchor[2] > c._sheep_static_window):
        c._sheep_static_obs_pts = None
        c._sheep_static_obs_moving = False
        return
    ax, ay, _t0 = anchor
    yaw = float(pose_yaw)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cur: list[np.ndarray] = []
    for cc in trigger:
        wx = pose_xy[0] + cc["cx"] * cos_y - cc["cy"] * sin_y
        wy = pose_xy[1] + cc["cx"] * sin_y + cc["cy"] * cos_y
        if math.hypot(wx - ax, wy - ay) <= c._sheep_static_radius:
            pts = cc.get("pts")
            if pts is None:
                # Unknown point set: conservative safety-first -> moving
                # (never suppress an unverified candidate).
                c._sheep_static_obs_moving = True
                cur.append(np.empty((0, 3)))
            else:
                cur.append(_sheep_world_points(
                    np.asarray(pts), pose_xy, cos_y, sin_y))
    if not cur:
        c._sheep_static_obs_pts = None
        c._sheep_static_obs_moving = False
        return
    prev = c._sheep_static_obs_pts
    if prev is None:
        # First observation of the streak (streak == 1).  A candidate
        # that only appears at streak >= 2 is a NEW body, not the same
        # rest object: mark it moving (conservative safety-first).
        c._sheep_static_obs_moving = bool(c._sheep_streak >= 2)
    else:
        for pts_cur in cur:
            if not any(_sheep_static_cluster_identical(pts_cur, pts_prev)
                       for pts_prev in prev):
                c._sheep_static_obs_moving = True
                break
    c._sheep_static_obs_pts = cur


def _anchor_static_confirmed(c: Any, now: float) -> bool:
    """Anchor-static confirmation (Class-B, Q-OUTAGE2-05; switch
    ``sheep_anchor_static_enable``, ON-only -- OFF returns False like
    every other clause below).

    The re-hold anchor of the CURRENT attempt is a CONFIRMED spot iff
    >= 2 sheep-wait timeouts are registered at the same world spot
    (``_anchor_static_pos``), that registration is still inside the
    re-hold window (``_sheep_static_window``), and the current re-hold
    anchor is within the re-hold radius (``_sheep_static_radius``) of
    that spot.  When True, the re-hold gate no longer defers to the
    eps-identity moving flag on this consult: the same-spot re-latch is
    suppressed even though the identity test flickers (the measured
    b55 creep failure mode).  A timeout at a DIFFERENT world spot is
    outside the radius and never confirms (the g94 cross-spot
    transition); a stale registration expires with the window; no
    re-hold anchor (no timeout yet) never confirms.
    """
    if not c._anchor_static_enable:
        return False
    if c._anchor_static_count < 2:
        return False
    pos = c._anchor_static_pos
    if pos is None:
        return False
    if now - pos[2] > c._sheep_static_window:
        return False
    anchor = c._sheep_static_anchor
    if anchor is None:
        return False
    return (math.hypot(anchor[0] - pos[0], anchor[1] - pos[1])
            <= c._sheep_static_radius)


def _anchor_static_at_spot(c: Any,
                          pose_xy: tuple[float, float] | None,
                          now: float) -> bool:
    """Anchor-static "the robot stands at the confirmed spot" check
    (Class-B, switch ON-only; pose-based, no odometry -> False).

    Pose version of :func:`_anchor_static_confirmed`: >= 2 timeouts
    registered, the registration inside the re-hold window, and the
    robot pose within the re-hold radius of the registered spot.
    Drives the two pose-keyed behaviours: the SHEEP_WAIT streak-keep
    flag (set at latch, cleared at release/reset) and the short 1.5 s
    recovery hold selection at the confirmed spot.
    """
    if not c._anchor_static_enable:
        return False
    if pose_xy is None:
        return False
    if c._anchor_static_count < 2:
        return False
    pos = c._anchor_static_pos
    if pos is None:
        return False
    if now - pos[2] > c._sheep_static_window:
        return False
    return (math.hypot(pose_xy[0] - pos[0], pose_xy[1] - pos[1])
            <= c._sheep_static_radius)


def _anchor_static_register_timeout(c: Any, now: float) -> None:
    """Anchor-static: book one sheep-wait timeout at the re-hold anchor
    (Class-B, switch ON-only; called by the timeout-release branch
    right after the anchor has been set).

    A FRESH spot registers ``(anchor.xy, now)`` with count 1; a timeout
    at the SAME spot (the registered spot within the re-hold radius of
    the anchor, inside the window) grows the count -- 1 -> 2 writes
    the one-shot ``shas`` telemetry token, the confirmation after which
    the gate stops deferring to the moving flag for same-spot
    re-latches; a timeout at a DIFFERENT spot (or a stale
    registration) resets to ``(anchor.xy, now)`` with count 1 (no
    accumulation across spots, the g94 cross-spot transition).  No
    re-hold anchor -> no-op (a non-timeout release sets no anchor and
    poisons no spot).
    """
    if not c._anchor_static_enable:
        return
    anchor = c._sheep_static_anchor
    if anchor is None:
        return
    ax, ay = float(anchor[0]), float(anchor[1])
    pos = c._anchor_static_pos
    if (pos is not None
            and now - pos[2] <= c._sheep_static_window
            and math.hypot(ax - pos[0], ay - pos[1])
            <= c._sheep_static_radius):
        if c._anchor_static_count < 2:
            c._anchor_static_count += 1
            if c._anchor_static_count == 2:
                c.last_debug["shas"] = 1
                # B1-v2 telemetry: the cumulative confirmation counter
                # counts the 1 -> 2 transitions only (ON-only, same
                # rewrite contract as egc).
                c._shas_count += 1
                c.last_debug["shasc"] = c._shas_count
    else:
        c._anchor_static_pos = (ax, ay, now)
        c._anchor_static_count = 1


def _sheep_static_rehold_suppress(
    c: Any,
    trigger: list,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
) -> bool:
    """run_16 re-hold suppression (switch ``sheep_static_rehold_enable``,
    OFF = bit-identical no-op).

    A candidate that already ran a timeout -- the FULL
    ``sheep_wait_timeout`` or the halved staggered limit (every timeout
    release, whatever limit was in effect) -- is a static look-alike,
    not a sheep (a crossing sheep blocks ~5 s and walks out; the timeout
    is the "stationary" proof).  On that timeout release the candidate
    is anchored at its WORLD position -- the
    odometry pose transform of the last blocking-cluster sighting;
    fail-open: no pose (or no remembered sighting) -> no anchor, no
    suppression.  Inside ``c._sheep_static_window`` seconds a NEW latch
    whose trigger cluster centre (current lidar, robot frame -> world)
    is within ``c._sheep_static_radius`` of the anchor is the SAME spot:
    suppress it (streak reset, no wait, sparse ON-only ``shsx`` debug
    key) -- ONLY if it is the identical STATIONARY rest object
    (``_sheep_static_rehold_observe``: no world-centre drift and no
    newly appearing anchor-near cluster).  A MOVING real sheep crossing
    inside the radius/window is detected by its world-centre drift and
    is never suppressed: the wait latches (safety-first; see
    CLAUDE-Vorgabe C).  A non-timeout release (a real sheep that
    cleared) sets NO anchor and poisons no spot; a second object at a
    different spot is outside the radius and latches unaffected; the
    anchor expires with the window (bounded).  The wait is a courtesy
    layer only -- the planner's free line / obstacle arcs stay what
    keeps the robot out of the object after the release.
    """
    if not c._sheep_static_enable:
        return False
    anchor = c._sheep_static_anchor
    if anchor is None:
        return False
    ax, ay, t0 = anchor
    if now - t0 > c._sheep_static_window:
        return False
    if pose_xy is None or pose_yaw is None:
        return False          # fail-open: no odometry, no suppression
    if (c._sheep_static_obs_moving
            and not _anchor_static_confirmed(c, now)):
        # moving detection: never suppress -- unless the spot is
        # CONFIRMED (Class-B anchor-static, switch ON only): >= 2
        # timeouts registered at this same world spot, inside the
        # window, keep the suppression even though the eps-identity
        # test flickers (the measured b55 creep failure mode).
        return False
    yaw = float(pose_yaw)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    for cc in trigger:
        wx = pose_xy[0] + cc["cx"] * cos_y - cc["cy"] * sin_y
        wy = pose_xy[1] + cc["cx"] * sin_y + cc["cy"] * cos_y
        if math.hypot(wx - ax, wy - ay) <= c._sheep_static_radius:
            c._sheep_streak = 0
            c.last_debug["shsx"] = 1
            return True
    return False


def _update_sheep_wait(
    c: Any,
    robot_pts: np.ndarray,
    plane: np.ndarray | None,
    now: float,
    path_distance: float,
    ground_heights: np.ndarray | None = None,
    pose_xy: tuple[float, float] | None = None,
    pose_yaw: float | None = None,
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
    prereg_on = bool(c._sheep_prereg_enable)
    if prereg_on and c._sheep_prereg is not None:
        # Frame-counted sensor window of the pre-alert: expires quietly
        # after SHEEP_PREREG_FRAMES frames (no cooldown, no state change).
        c._sheep_prereg += 1
        if c._sheep_prereg >= SHEEP_PREREG_FRAMES:
            c._sheep_prereg = None
    if path_distance >= p.sheep_min_path:
        if trigger and now >= c._sheep_cooldown_until:
            c._sheep_streak += 1
            # Blockerfix: remember the last two streak-counted frames'
            # max |cy| (the confirm pair) for the band-edge gate.
            c._sheep_prev_edge_cy = c._sheep_last_edge_cy
            c._sheep_last_edge_cy = (
                max(abs(cc["cy"]) for cc in trigger))
            # Moving-detection observation for the anchor gate (switch
            # ON only; OFF is an inert no-op).  Records the anchor-near
            # trigger clusters' world centres and flags any drift /
            # newly appearing cluster as MOVING (not the identical rest
            # object): such a candidate must latch, never be suppressed.
            _sheep_static_rehold_observe(
                c, trigger, now, pose_xy, pose_yaw)
        else:
            c._sheep_streak = 0
            c._sheep_prev_edge_cy = -1.0
            c._sheep_last_edge_cy = -1.0
            c._sheep_static_obs_pts = None
            c._sheep_static_obs_moving = False
        # (The pre-S3 tier-2 single-frame latch is REMOVED in this
        # variant: it is what produced the three measured false latches
        # on static look-alikes.  The tier-1 two-frame confirm is the
        # ONLY confirm, also with the pre-alert switch ON: the pre-alert
        # itself never latches, and its earlier motion-fragment confirm
        # is removed — the 18-recording replay showed the static wall
        # cluster t3r1 false-confirming through apparent centroid
        # displacement (window/ground clipping), a 10.5 s false wait.)
        if (not c._sheep_waiting
                and c._sheep_streak >= p.sheep_confirm_frames
                and _sheep_edge_confirm_ok(c)
                and not _sheep_static_rehold_suppress(
                    c, trigger, now, pose_xy, pose_yaw)):
            c._sheep_waiting = True
            c._sheep_wait_start = now
            # Timeout stagger (Fix C, switch ON only): the limit in effect
            # for THIS wait is the HALVED limit while the stagger is armed
            # (a prior timeout release armed it; a normal release or
            # >= the reset path of own odom disarmed it, see the release
            # branch below and the non-waiting branch at the end).  With
            # the switch OFF the legacy full-limit path below is
            # bit-identical (the eff value is never read then).
            if c._sheep_timeout_decay_enable:
                c._sheep_wait_timeout_eff = (
                    p.sheep_wait_timeout * 0.5
                    if c._sheep_timeout_decay_active
                    else p.sheep_wait_timeout)
            c._sheep_clear_start = None
            c._sheep_noticed += 1
            # Remember where the body was last seen: the release tail
            # below is coupled to the |cy| trend across the last two
            # blocking sightings (magnitude growth = leaving the lane;
            # the lane is symmetric, so the sign of cy is irrelevant).
            c._sheep_prev_block_cy = -1.0
            c._sheep_last_block_cy = (
                max(abs(cc["cy"]) for cc in blocking) if blocking else 0.0)
            # A tier-1 latch also disarms an armed pre-alert (the
            # sighting the pre-alert tracked is what the wait now owns).
            if prereg_on:
                c._sheep_prereg = None
            # Anchor-static (Class-B, switch ON only): a wait that
            # latched AT the confirmed spot keeps its _rb_streak
            # across the SHEEP_WAIT frames (the legacy reset below is
            # skipped while the flag is set); the release branch,
            # reset() and every non-confirmed latch clear it again.
            # OFF: the flag stays False, the legacy reset runs.
            if c._anchor_static_enable and pose_xy is not None:
                c._anchor_static_wait_confirmed = (
                    _anchor_static_at_spot(c, pose_xy, now))
        if c._sheep_waiting:
            if c._sheep_static_enable and blocking:
                # Anchor transform source: the blocking candidate's
                # last-seen centre (robot frame), refreshed on every
                # waiting frame with a blocking cluster (on gap frames it
                # keeps the last sighting; the wait is bounded by the
                # 15 s timeout, so the staleness is bounded too).
                top = max(blocking, key=lambda cc: cc["n"])
                c._sheep_static_block_xy = (top["cx"], top["cy"])
            waited = (now - c._sheep_wait_start
                      if c._sheep_wait_start is not None else float("inf"))
            timed_out = (
                waited >= c._sheep_wait_timeout_eff
                if c._sheep_timeout_decay_enable
                else waited >= p.sheep_wait_timeout)
            hold_done = waited >= p.sheep_min_hold
            if blocking and not timed_out:
                c._sheep_clear_start = None
                # Shift the blocking-sighting pair: the release tail below
                # is coupled to the |cy| *trend* across the last two
                # sightings.  Only blocking-band sightings (|cy| <=
                # sheep_close_y) update it.  Magnitude, not sign: the lane
                # is symmetric, so a body leaving at +cy or -cy both show
                # growing |cy|; a body running inward past the edge shows a
                # decreasing trend and must never take the fast tail.
                c._sheep_prev_block_cy = c._sheep_last_block_cy
                c._sheep_last_block_cy = max(abs(cc["cy"]) for cc in blocking)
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
                # Motion coupling, trend-keyed: the fast tail
                # (sheep_clear_time_fast = 3 x dt, one frame more than the
                # tier-1 confirm latency) is taken only when the body is
                # measurably *leaving* the lane, i.e. the last two blocking
                # sightings show strictly growing |cy| (magnitude -- the
                # lane is symmetric, a body leaving at +cy or -cy both show
                # growing |cy|) and the last is at/near the band edge
                # (|cy| >= sheep_clear_edge).  A single sighting or a
                # decreasing trend (the body running inward past the edge,
                # or jitter) keeps the full sheep_clear_time: the body may
                # be standing mid-lane with a flickering return (measured
                # absence gaps 0.31-0.6 s; scenario B's 0.7 s gaps must be
                # held).  A body leaving the 1.35 m band while moving
                # outward cannot re-enter it within the fast tail, and if
                # it did, the trigger re-arms immediately (no cooldown after
                # a non-timeout release) and re-latches on the next in-band
                # frame.  No release condition references a sheep speed or
                # a crossing duration.
                leaving = (c._sheep_last_block_cy >= p.sheep_clear_edge
                           and c._sheep_prev_block_cy >= 0.0
                           and c._sheep_last_block_cy > c._sheep_prev_block_cy)
                clear_tail = (
                    p.sheep_clear_time_fast
                    if leaving
                    else p.sheep_clear_time)
                if (timed_out
                        or (now - c._sheep_clear_start >= clear_tail
                            and c.last_free >= p.sheep_release_free)):
                    c._sheep_waiting = False
                    c._sheep_wait_start = None
                    c._sheep_clear_start = None
                    c._sheep_streak = 0
                    c._sheep_prev_edge_cy = -1.0
                    c._sheep_last_edge_cy = -1.0
                    c._sheep_prev_block_cy = -1.0
                    c._sheep_last_block_cy = 0.0
                    # The moving-detection observation dies with the wait
                    # (a fresh anchor / cooldown starts a fresh streak).
                    c._sheep_static_obs_pts = None
                    c._sheep_static_obs_moving = False
                    # A wait release also disarms any pre-alert (defensive:
                    # the latch already clears it; the switch-OFF state is
                    # None either way).
                    c._sheep_prereg = None
                    # Anchor-static: the wait left the spot -- the
                    # streak-keep flag dies with the wait (the
                    # ctor-constant enable flag is not spot state and
                    # survives the release, like the switch itself).
                    c._anchor_static_wait_confirmed = False
                    # Timeout stagger (Fix C, switch ON only): a TIMEOUT
                    # release arms the halved limit for the NEXT wait and
                    # re-arms it on every further timeout (the limit stays
                    # halved, it is never quartered); a NORMAL release
                    # (the body cleared / the corridor opened) disarms it.
                    # The >= reset_path m own-odometry reset runs only in
                    # the non-waiting branch below, so no reset fires
                    # during an active hold (and none on this release
                    # frame itself: progress_m just became
                    # path_distance).
                    if c._sheep_timeout_decay_enable:
                        if timed_out:
                            c._sheep_timeout_decay_active = True
                            c._sheep_timeout_decay_progress_m = path_distance
                        else:
                            c._sheep_timeout_decay_active = False
                            c._sheep_timeout_decay_progress_m = 0.0
                    if timed_out:
                        # Static look-alike (hay/foliage) kept us blocked;
                        # do not re-latch immediately on every frame.
                        c._sheep_cooldown_until = now + p.sheep_trigger_cooldown
                        # run_16 re-hold suppression (switch ON only):
                        # anchor this timed-out candidate at its WORLD
                        # position -- the odometry transform of the last
                        # blocking-cluster sighting (fail-open: no pose or
                        # no remembered sighting -> no anchor).  Each
                        # timeout release re-anchors to the just-blocked
                        # candidate; the window bounds its effect, and a
                        # NON-timeout release (a real sheep that cleared)
                        # sets no anchor and poisons no spot.
                        # Fix B (every-timeout anchor, run_09 Ep3+Ep4
                        # clarification): EVERY timeout release anchors
                        # the just-blocked spot, whether the wait ended
                        # at the FULL 15.0 s limit or at the halved 7.5 s
                        # staggered limit (Fix C).  The timeout itself at
                        # the limit in effect is the "stationary" proof;
                        # a halved timeout that did not anchor let the
                        # same persistent look-alike re-latch at the same
                        # pose after the 8 s cooldown.  A NORMAL release
                        # still sets no anchor (the clause is inside the
                        # ``if timed_out:`` branch), and with the stagger
                        # OFF the eff value is never read, so the OFF
                        # path is bit-identical.
                        if (c._sheep_static_enable
                                and c._sheep_static_block_xy is not None
                                and pose_xy is not None
                                and pose_yaw is not None):
                            bx, by = c._sheep_static_block_xy
                            yaw = float(pose_yaw)
                            c._sheep_static_anchor = (
                                pose_xy[0] + bx * math.cos(yaw)
                                - by * math.sin(yaw),
                                pose_xy[1] + bx * math.sin(yaw)
                                + by * math.cos(yaw),
                                now)
                        # Anchor-static (Class-B, switch ON only):
                        # book the timeout at the just-anchored spot
                        # (fresh spot registers it, a same-spot second
                        # timeout confirms it with the one-shot shas,
                        # a cross-spot timeout resets the spot).
                        if c._anchor_static_enable:
                            _anchor_static_register_timeout(c, now)
                    # A fresh anchor starts a fresh moving-detection
                    # observation (never compare across anchor changes).
                    c._sheep_static_obs_pts = None
                    c._sheep_static_obs_moving = False
                    # The anchor transform source dies with the wait
                    # (after the timeout branch has consumed it).
                    c._sheep_static_block_xy = None
        elif (prereg_on and c._sheep_prereg is None
              and now >= c._sheep_cooldown_until
              and pose_xy is not None and pose_yaw is not None):
            # Arm the pre-alert on a dense single frame (removed tier-2
            # threshold); it never starts a wait by itself.  The sighting
            # itself stays in the ``shd`` cluster summary; the armed state
            # is only the frame counter of the sensor window.  (The pose
            # gate is fail-open: no pose, no pre-alert.)
            dense = [cc for cc in trigger
                     if cc["n"] >= SHEEP_PREREG_ARM_POINTS]
            if dense:
                c._sheep_prereg = 0
        # Timeout stagger (Fix C, switch ON only): >= reset_path m of own
        # path_distance since the last hold release disarms the halved
        # limit and re-arms the full one (19.99 m does not; strict >=).
        # The reference is the path_distance at the timeout release, so
        # standing still never resets.  The check runs only while NOT
        # waiting: a timeout release this frame just set progress_m =
        # path_distance (a normal release disarmed the flag), so it can
        # never fire on the release frame itself.
        if (c._sheep_timeout_decay_enable
                and c._sheep_timeout_decay_active
                and (path_distance - c._sheep_timeout_decay_progress_m
                     >= c._sheep_timeout_decay_reset_path)):
            c._sheep_timeout_decay_active = False
            c._sheep_timeout_decay_progress_m = 0.0
    else:
        c._sheep_streak = 0
        c._sheep_prev_edge_cy = -1.0
        c._sheep_last_edge_cy = -1.0
        c._sheep_static_obs_pts = None
        c._sheep_static_obs_moving = False
    c.last_debug["shw"] = int(c._sheep_waiting)
    c.last_debug["shsw"] = c._sheep_noticed
    if (c._sheep_timeout_decay_enable and c._sheep_waiting):
        # ON-only sparse key: the limit actually in effect for the
        # current wait (1 = halved, 0 = full), written on every waiting
        # frame with the switch ON; the OFF debug-key set is untouched.
        c.last_debug["shdh"] = int(c._sheep_wait_timeout_eff
                                    < p.sheep_wait_timeout)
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
    if prereg_on:
        # Pre-alert telemetry, written ONLY with the switch ON (the OFF
        # debug-key set and order stay bit-identical).
        c.last_debug["shpr"] = int(c._sheep_prereg is not None)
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
    if c._no_cloud_freeze_enable:
        # NO_CLOUD freeze guard (B1): this frame is a sensor outage, not
        # robot evidence -- no recovery / row-loss decision may age on it.
        # Shift the frozen wall-clock timers by the gap since the last
        # processed frame (the anchor is re-set below; a valid frame after
        # the dropout re-anchors it in behavior_step, so the total shift
        # across the dropout is exactly t_last_valid_after -
        # t_first_valid_before).  Fail-safe: a non-positive gap (clock
        # skew, first frame after a reset) shifts nothing.  The sheep wait
        # timers are deliberately NOT frozen (courtesy layer, fail-open);
        # see the core anchor comment.
        gap = (now - c._ncf_prev_t) if c._ncf_prev_t is not None else 0.0
        if gap > 0.0:
            if c._zero_since is not None:
                c._zero_since += gap
            if c._recovery_until is not None:
                c._recovery_until += gap
            if c._recovery_hold_until is not None:
                c._recovery_hold_until += gap
            if c._escape_until is not None:
                c._escape_until += gap
            if c._seg_rowok_last_t is not None:
                c._seg_rowok_last_t += gap
            if c._seg_reverse_until is not None:
                c._seg_reverse_until += gap
            if c._seg_reacquire_until is not None:
                c._seg_reacquire_until += gap
            if c._seg_halt_since is not None:
                c._seg_halt_since += gap
            # always armed (0.0 at init); the cooldown is a deadline too
            c._recovery_cooldown_until += gap
        c._ncf_prev_t = now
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
            # freeze ON: report the frozen last-valid rowok evidence
            # instead of a hardcoded 0 (the dropout is no row evidence
            # AND no loss of it); freeze OFF: exactly the baseline 0.
            "rowok": (int(c._seg_rowok)
                       if c._no_cloud_freeze_enable else 0),
            "cb": 1, "lost": 0, "ret": -1,
            "sd": int(c._seg_start_done),
        }
        if c._no_cloud_freeze_enable:
            # ON-only dropout marker (inserted after "sd", the existing
            # last key): this fallback frame is freeze-protected.  Absent
            # when the switch is OFF (the dict, and therefore the node log
            # line, stays bit-identical).
            c.last_debug["ncf"] = 1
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
    6.  HOLD -- stuck with the hold not yet done: enter the hold
        (claims).
    7.  REVERSE -- stuck with the hold already done: a rear abort goes
        to AB4 or a reverse start opens (both claim).
    8.  DRIVE -- the tail hands the planner command back (claims).
        Candidate-only SHEEP_PREREG hold: with the pre-alert switch ON
        and an armed pre-alert, a planner free below sheep_release_free
        claims the tail with v=0 and the ``("SHEEP_PREREG", "prereg_stop")``
        pair (switch OFF: never taken).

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
    if c._no_cloud_freeze_enable:
        # NO_CLOUD freeze guard (B1): every valid frame re-anchors the
        # wall-clock anchor (behavior._fallback consumes it to shift the
        # frozen timers across dropouts; switch OFF: never written).
        c._ncf_prev_t = now
    # B1-v2 cumulative event telemetry (ON-only): a zero counter writes
    # NO key, so the all-OFF stream stays bit-identical.  The event
    # sites write the fresh value on the event frame itself (the last
    # frame of the run carries the full count); this top-of-step
    # rewrite keeps the key visible on every following valid frame
    # until reset() (the planner rebuilds last_debug, so without it the
    # key would vanish after the event frame).  Written for the
    # behaviour layer's own keys, before any regime appends its own.
    if c._eb_eg_count:
        c.last_debug["egc"] = c._eb_eg_count
    if c._eb_arm_count:
        c.last_debug["ebac"] = c._eb_arm_count
    if c._eb_cancel_count:
        c.last_debug["ebcc"] = c._eb_cancel_count
    if c._shag_count:
        c.last_debug["shagc"] = c._shag_count
    if c._shas_count:
        c.last_debug["shasc"] = c._shas_count
    p = c.params
    gate = c.early_boundary_gate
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
    # A crossing sheep blocks the corridor: wait until the body clears
    # the lane (or timeout); keep heading memory so we can resume.
    if p.sheep_wait_enable and _update_sheep_wait(
        c, robot_pts, c.ground_coeff, now, float(path_distance),
        ground_heights=ground_heights,
        pose_xy=pose_xy, pose_yaw=pose_yaw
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
        # and trigger the spin escape one cycle early on resume --
        # except a wait that latched AT the confirmed anchor-static spot
        # (Class-B, switch ON only): its streak is the escape-start
        # count the post-wait spin guard must see, so keep it across the
        # wait (the flag clears at release; OFF is bit-identical).
        if not (c._anchor_static_enable
                and c._anchor_static_wait_confirmed):
            c._rb_streak = 0
        c.last_debug["rec"] = 0
        c.last_behavior_path = ("SHEEP_WAIT", "sheep_wait")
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
                        clear_movement_histories=True,
                        pose_xy=pose_xy)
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
        # Early-boundary realign window (candidate-only; without a gate
        # the branch is dead -> bit-identical): a gated reverse start
        # arms the bounded forward-only re-scan.  The window owns its
        # frames, fail-closes to a stop when the probe arc is blocked
        # at the first step, cancels on a planner forward gap (handing
        # the command back), and its expiry writes eb = 0 and falls
        # through to the rest of the chain (no claim).
        if gate is not None and c._eb_until is not None:
            if now < c._eb_until:
                free_now = _eb_arc_free(c, c._eb_kappa, obstacles, p)
                if free_now <= gate.realign_stop_margin_m:
                    # Blocked at the first probe step: fail close to a
                    # stop instead of driving on (the window ends).
                    c._eb_until = None
                    c._eb_kappa = 0.0
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_debug["eb"] = 0
                    c.last_command = (0.0, 0.0)
                    c.last_behavior_path = ("DRIVE", "eb_failclose")
                    return c.last_command
                if command[0] > p.recovery_zero_speed:
                    # The planner found a forward gap: cancel the
                    # window and hand its command back.
                    c._eb_until = None
                    c._eb_kappa = 0.0
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_debug["eb"] = 0
                    c.last_debug["ebc"] = 1
                    # B1-v2 telemetry: the cumulative realign-cancel
                    # counter (ON-only, same rewrite contract as egc).
                    c._eb_cancel_count += 1
                    c.last_debug["ebcc"] = c._eb_cancel_count
                    c.last_behavior_path = ("DRIVE", "eb_cancel")
                    return command
                c.last_command = (
                    gate.realign_speed,
                    float(np.clip(
                        c._eb_kappa * gate.realign_speed,
                        -p.max_turn_rate, p.max_turn_rate)))
                c.last_debug["eb"] = 1
                c.last_behavior_path = ("REALIGN", "realign_hold")
                return c.last_command
            c._eb_until = None
            c._eb_kappa = 0.0
            c.last_debug["eb"] = 0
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
                        hold_debug=0,
                        pose_xy=pose_xy)
                return _start_reverse(
                    c, now, budget, p, "reverse_start_holdend",
                    obstacles=obstacles, path_distance=path_distance,
                    pose_xy=pose_xy)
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
                    abort_issuing="abort_ab3",
                    pose_xy=pose_xy)
            return _start_reverse(
                c, now, budget, p, "reverse_start_orbit",
                obstacles=obstacles, path_distance=path_distance,
                pose_xy=pose_xy)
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
                    if (c._anchor_static_enable
                            and _anchor_static_at_spot(c, pose_xy, now)):
                        # Anchor-static (Class-B, switch ON only): a pose
                        # AT the confirmed spot takes the short 1.5 s
                        # recovery hold regardless of the sheep suspicion
                        # (the proven-static-spot hold).
                        hold_s = p.recovery_hold_time_early
                    else:
                        hold_s = (p.recovery_hold_time
                                  if suspicion else
                                  p.recovery_hold_time_early)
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
                    clear_hold_done=True,
                    pose_xy=pose_xy)
            return _start_reverse(
                c, now, budget, p, "reverse_start_stuck",
                obstacles=obstacles, path_distance=path_distance,
                pose_xy=pose_xy)
    # Candidate-only sheep pre-alert hold (switch ON): a single dense
    # in-band frame is under suspicion (the pre-alert is armed) and the
    # corridor is not clear at the existing release line -> hold here
    # instead of letting the generic law creep into the contact zone.
    # Placed after the recovery blocks so the short pre-alert stop cannot
    # arm the stuck hold/reverse machinery; the planner's forward command
    # is still what the stuck detector saw.
    if (c._sheep_prereg_enable and c._sheep_prereg is not None
            and c.last_free < p.sheep_release_free):
        c.last_debug["rec"] = 0
        c.last_command = (0.0, 0.0)
        c.last_behavior_path = ("SHEEP_PREREG", "prereg_stop")
        return c.last_command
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
