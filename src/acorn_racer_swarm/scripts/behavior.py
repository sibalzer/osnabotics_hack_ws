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
# In-row recovery escalation (candidate-only, default OFF; see
# core.InRowRecoveryEscalation).  OFF (c._inrow_esc is None): no state, no
# key, no regime pair -- the released baseline stays bit-identical.
#
# Bookkeeping rule (the Q-OUTAGE2-01 decision, fixed -- not tuned): the
# reverse-counter deltas count FIRST on every inrow-running frame (a
# rowok==1 start frame and a reverse-start frame count the same way; the
# increment of a reverse start lands on the NEXT inrow-running frame),
# and a reset / latch clear / maneuver heal happens ONLY on a confirmed
# clean re-acquire (rowok==1 continuously for at least confirm_s, closed
# by a DRIVE-forward frame with finite pose and forward odometry
# progress).  Short rowok==1 blips reset nothing.  The trigger runs on an
# explicit rowok==0 frame and only while the base rear envelope is
# passable RIGHT NOW (the pre-trigger rear gate: no latch consumption,
# no new threshold).
# ---------------------------------------------------------------------------

def _inrow_rear_passable(c: Any, obstacles: np.ndarray, p: Any) -> bool:
    """The pre-trigger rear gate: the base reverse stop envelope
    (``clearance - extent - margin >= min_move``) applied BEFORE a
    trigger.  Fail-closed: no trigger while the envelope is not
    passable right now.  Evaluated without side effects -- no ``rc`` /
    ``irrc`` debug write, no latch consumption, no budget side effect
    (the envelope is the existing ``recovery_rear_*`` values)."""
    clearance = _rear_clearance(c, obstacles, p)
    return (not math.isfinite(clearance)
            or clearance - p.recovery_rear_extent_m
            - p.recovery_rear_margin_m
            >= p.recovery_rear_min_move_m)


def _inrow_clean_reacquire(
    c: Any,
    now: float,
    esc: Any,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
    command: tuple[float, float],
) -> bool:
    """The confirmed clean re-acquire (the O1 close rule).

    The shared consecutive rowok==1 run (inrow-running frames only;
    frozen across HOLD/REVERSE/SPIN/sheep/NO_CLOUD frames, which never
    reach the escalation step) is at least ``confirm_s`` long AND this
    frame closes it: DRIVE forward (the planner v > 0) with a finite
    odometry pose and forward progress (the step from the run-start
    pose projected onto the heading is positive), in an in-row-loss
    episode (start done, a confirmed corridor pose, no sheep wait /
    confirm / block).  Single or brief rowok==1 frames, and rowok==1
    while HOLD/REVERSE/planner_stop owns the frame, reset nothing.
    """
    return (c._ire_rowok1_since is not None
            and now - c._ire_rowok1_since >= esc.confirm_s
            and command[0] > 0.0
            and c._ire_odom_prev is not None
            and pose_xy is not None
            and pose_yaw is not None
            and math.isfinite(pose_xy[0])
            and math.isfinite(pose_xy[1])
            and math.isfinite(pose_yaw)
            and ((pose_xy[0] - c._ire_odom_prev[0]) * math.cos(pose_yaw)
                  + (pose_xy[1] - c._ire_odom_prev[1])
                  * math.sin(pose_yaw)) > 0.0
            and c._seg_start_done
            and c._seg_confirmed is not None
            and not int(c.last_debug.get("shw", 0))
            and not int(c.last_debug.get("shc", 0))
            and not int(c.last_debug.get("shb", 0)))


def _inrow_abort(
    c: Any,
    now: float,
    esc: Any,
    p: Any,
    code: int,
    irrc: float | None = None,
) -> None:
    """Release/abort an active in-row maneuver: the shared state core.

    Writes the ON-only telemetry in the pinned order (``ire``, ``ired``,
    ``iren``, ``irea``, then ``irrc`` when a finite rear clearance was
    measured -- a NO_CLOUD abort has no obstacles to rear-gate and so
    writes no ``irrc``), latches the release code (``irea``; 0 while
    active, visible from the next inrow-running frame on), clears the
    maneuver state, re-arms the recovery cooldown (no immediate
    base-reverse storm, no re-trigger before it elapses) and clears the
    zero-speed timestamp and movement histories (a fresh reverse
    episode, like the base reverse starts).  The frame is handed back to
    the base chain by the caller (the abort never claims a frame).  The
    once-per-episode latch (``_ire_done``) is deliberately NOT cleared:
    one maneuver per episode -- it resets only on a confirmed clean
    re-acquire (the heal release does that explicitly).  No infinite
    halt: every release is a handback.
    """
    c.last_debug["ire"] = 0
    c.last_debug["ired"] = round(c._ire_travel_m, 2)
    c.last_debug["iren"] = c._ire_total
    c.last_debug["irea"] = code
    if irrc is not None:
        c.last_debug["irrc"] = irrc
    c._ire_release_code = code
    c._ire_active = False
    c._ire_travel_m = 0.0
    c._ire_elapsed_s = 0.0
    c._ire_rowok1_since = None
    c._ire_odom_prev = None
    c._ire_last_t = None
    c._recovery_cooldown_until = now + p.recovery_cooldown
    c._zero_since = None
    c._pos_hist.clear()
    c._yaw_hist.clear()


def _inrow_maneuver_frame(
    c: Any,
    now: float,
    obstacles: np.ndarray,
    esc: Any,
    p: Any,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
    command: tuple[float, float],
) -> bool:
    """One ACTIVE in-row maneuver frame.

    Fail-closed gates in the frozen order -- no evidence (empty obstacle
    set, no confirmed axis, invalid odometry pose) aborts with code 4;
    the rear gate runs EVERY frame with the base reverse stop envelope
    (extent + margin vs the minimum move) and aborts with code 2; a
    confirmed clean re-acquire (rowok==1 continuously for at least
    ``confirm_s``, closed by a DRIVE-forward frame with finite pose and
    forward odometry progress from the run start) heals the row and
    releases with code 1 (the episode closes: that frame is the
    confirmed clean re-acquire; short rowok==1 blips heal nothing); the
    travel / elapsed budgets (the reused caps) abort with code 3 --
    then the bounded breadcrumb is issued.  Returns True when the frame
    is claimed (the breadcrumb was issued).
    """
    # (a) Fail-closed on missing evidence.
    if (obstacles.size == 0
            or c._seg_confirmed is None
            or pose_xy is None
            or pose_yaw is None
            or not math.isfinite(pose_xy[0])
            or not math.isfinite(pose_xy[1])
            or not math.isfinite(pose_yaw)):
        _inrow_abort(c, now, esc, p, 4)
        return False
    # (b) Rear gate, EVERY frame.
    clearance = _rear_clearance(c, obstacles, p)
    irrc: float | None = None
    if math.isfinite(clearance):
        irrc = round(clearance, 2)
        if (clearance - p.recovery_rear_extent_m
                - p.recovery_rear_margin_m
                < p.recovery_rear_min_move_m):
            _inrow_abort(c, now, esc, p, 2, irrc=irrc)
            return False
    # (c) Heal: the confirmed clean re-acquire ends the maneuver
    # (release code 1).  The shared rowok==1 run tracker updates here
    # (inrow-running frames only); short blips heal nothing.
    if int(c._seg_rowok) == 1:
        if c._ire_rowok1_since is None:
            c._ire_rowok1_since = now
            c._ire_odom_prev = (pose_xy[0], pose_xy[1])
        if _inrow_clean_reacquire(
                c, now, esc, pose_xy, pose_yaw, command):
            c._ire_rowok1_since = None
            c._ire_odom_prev = None
            _inrow_abort(c, now, esc, p, 1, irrc=irrc)
            # A heal release is the confirmed clean re-acquire: the
            # episode closes (one maneuver per episode, the latch
            # re-arms).
            c._ire_done = False
            c._ire_cycles = 0
            c._ire_last_rn = c._recovery_count
            return False
    else:
        c._ire_rowok1_since = None
        c._ire_odom_prev = None
    # (d) Budget: commanded travel and elapsed time (the reused caps).
    if c._ire_last_t is not None:
        dt = max(0.0, now - c._ire_last_t)
        c._ire_last_t = now
        c._ire_travel_m += p.recovery_reverse_speed * dt
        c._ire_elapsed_s += dt
    else:
        c._ire_last_t = now
    if (c._ire_travel_m >= esc.max_travel_m
            or c._ire_elapsed_s >= esc.max_time_s):
        _inrow_abort(c, now, esc, p, 3, irrc=irrc)
        return False
    # (e) Issue the bounded breadcrumb: the reused reverse speed, the P
    # heading gain onto the confirmed axis, rate-clamped to the spin
    # budget.
    w = esc.return_kp * math.sin(c._seg_confirmed[2] - pose_yaw)
    w = max(-p.escape_spin_rate, min(p.escape_spin_rate, w))
    c.last_command = (-p.recovery_reverse_speed, w)
    c.last_debug["ire"] = 1
    c.last_debug["ired"] = round(c._ire_travel_m, 2)
    c.last_debug["iren"] = c._ire_total
    c.last_debug["irea"] = 0
    if irrc is not None:
        c.last_debug["irrc"] = irrc
    c.last_behavior_path = ("INROW", "inrow_reverse")
    return True


def _inrow_escalation_step(
    c: Any,
    now: float,
    obstacles: np.ndarray,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
    command: tuple[float, float],
) -> bool:
    """In-row recovery escalation step (candidate-only, default OFF).

    Runs on every frame the behaviour chain reaches without an earlier
    regime having claimed it (the inrow-running frames).  Inactive, it
    keeps the per-episode bookkeeping the trigger needs: the reverse
    counter deltas are counted FIRST on every inrow-running frame (a
    rowok==1 start frame and a reverse-start frame count the same way;
    the increment of a reverse start lands on the NEXT inrow-running
    frame), and the frozen trigger gates evaluate on an explicit
    rowok==0 frame.  A reset, a latch clear and a maneuver heal happen
    ONLY on a confirmed clean re-acquire (rowok==1 continuously for at
    least ``confirm_s``, closed by a DRIVE-forward frame with finite
    pose and forward odometry progress); short rowok==1 blips -- also
    on HOLD/REVERSE/SPIN/planner_stop frames, which never reach this
    step -- reset nothing.  The trigger additionally requires the base
    rear envelope to be passable RIGHT NOW (the pre-trigger rear gate:
    a blocked frame consumes no latch and keeps the counted cycles).
    Active, it steps the bounded reverse-breadcrumb maneuver.  Returns
    True when the step CLAIMS the frame (a trigger, or an active
    maneuver frame) and the chain returns the issued command;
    otherwise the frame falls through to the base chain.  The ON-only
    telemetry (``ire`` / ``ired`` / ``iren`` / ``irea``, plus ``irrc`` on
    maneuver frames with a finite rear clearance) is written on every
    inrow-running frame -- and, through :func:`_inrow_abort`, on the
    NO_CLOUD code-4 abort frame; OFF (``c._inrow_esc is None``) the
    step is inert and writes nothing.
    """
    esc = c._inrow_esc
    if esc is None:
        return False
    # Deltas first, on EVERY inrow-running frame (a rowok==1 start frame
    # and a reverse-start frame included): the reverse-counter deltas
    # count, then the episode close is checked.
    c._ire_cycles += c._recovery_count - c._ire_last_rn
    c._ire_last_rn = c._recovery_count
    if c._ire_active:
        return _inrow_maneuver_frame(
            c, now, obstacles, esc, c.params, pose_xy, pose_yaw, command)
    if int(c._seg_rowok) == 1:
        # The rowok==1 run tracker (inrow-running frames only: the run
        # is frozen across the frames an earlier regime claimed).
        if c._ire_rowok1_since is None:
            c._ire_rowok1_since = now
            c._ire_odom_prev = (
                (pose_xy[0], pose_xy[1])
                if (pose_xy is not None
                     and math.isfinite(pose_xy[0])
                     and math.isfinite(pose_xy[1]))
                else None)
        if _inrow_clean_reacquire(
                c, now, esc, pose_xy, pose_yaw, command):
            # The confirmed clean re-acquire closes the episode: the
            # trigger latch, the cycle count and the reverse reference
            # all reset (no retry storm).
            c._ire_rowok1_since = None
            c._ire_odom_prev = None
            c._ire_cycles = 0
            c._ire_done = False
            c._ire_last_rn = c._recovery_count
        c.last_debug["ire"] = 0
        c.last_debug["ired"] = round(c._ire_travel_m, 2)
        c.last_debug["iren"] = c._ire_total
        c.last_debug["irea"] = c._ire_release_code
        return False
    # rowok==0: a brief rowok==1 blip ends here (it resets nothing: the
    # run clears, the counted cycles and the latch stay).
    c._ire_rowok1_since = None
    c._ire_odom_prev = None
    if (not c._ire_done
            and c._seg_start_done
            and c._seg_confirmed is not None
            and obstacles.size > 0
            and not int(c.last_debug.get("shw", 0))
            and not int(c.last_debug.get("shc", 0))
            and not int(c.last_debug.get("shb", 0))
            and now >= c._recovery_cooldown_until
            and pose_xy is not None
            and pose_yaw is not None
            and math.isfinite(pose_xy[0])
            and math.isfinite(pose_xy[1])
            and math.isfinite(pose_yaw)
            and c._ire_cycles >= esc.trigger_min_cycles
            and math.hypot(pose_xy[0] - c._seg_confirmed[0],
                          pose_xy[1] - c._seg_confirmed[1])
            <= esc.max_progress_m
            and _inrow_rear_passable(c, obstacles, c.params)):
        # Repeated failed recovery in a true in-row stall, rear envelope
        # passable right now: open ONE bounded reverse-breadcrumb
        # maneuver (this frame claims).
        c._ire_done = True
        c._ire_active = True
        c._ire_total += 1
        c._ire_release_code = 0
        c._ire_last_t = now
        c._ire_travel_m = 0.0
        c._ire_elapsed_s = 0.0
        # A fresh reverse episode (like the base reverse starts): the
        # zero-speed timestamp and movement histories clear.
        c._zero_since = None
        c._pos_hist.clear()
        c._yaw_hist.clear()
        return _inrow_maneuver_frame(
            c, now, obstacles, esc, c.params, pose_xy, pose_yaw, command)
    c.last_debug["ire"] = 0
    c.last_debug["ired"] = round(c._ire_travel_m, 2)
    c.last_debug["iren"] = c._ire_total
    c.last_debug["irea"] = c._ire_release_code
    return False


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
    if c._sheep_static_obs_moving:
        return False          # moving detection: never suppress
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
    if c._inrow_esc is not None and c._ire_active:
        # In-row escalation (candidate-only): an active maneuver loses
        # its cloud -> no reverse step in the dark.  Fail closed (code 4);
        # the keys land in the fresh dict (guard ON) or the carried dict
        # (guard off) -- the released baseline (escalation None) never
        # reaches this branch.
        _inrow_abort(c, now, c._inrow_esc, c.params, 4)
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
    5.  INROW -- the candidate-only in-row recovery escalation (the
        ``inrow_recovery_escalation`` switch, default OFF / inert): on a
        trigger, or while its bounded reverse-breadcrumb maneuver is
        active, it claims the frame with the ``("INROW",
        "inrow_reverse")`` pair; on a release (heal / rear-gate / budget
        abort) the frame falls through to the base chain (the NO_CLOUD
        code-4 abort lives in :func:`_fallback`, which claims before the
        chain at all).
    6.  REVERSE -- the orbit/stuck start: a rear abort goes to AB3 or a
        reverse start opens (both claim).
    7.  HOLD -- stuck with the hold not yet done: enter the hold
        (claims).
    8.  REVERSE -- stuck with the hold already done: a rear abort goes
        to AB4 or a reverse start opens (both claim).
    9.  DRIVE -- the tail hands the planner command back (claims).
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
        # and trigger the spin escape one cycle early on resume.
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
        # Candidate-only in-row recovery escalation (switch ON only):
        # after repeated failed base-recovery cycles in a true in-row
        # stall it claims the frame with ONE bounded, rear-gated
        # reverse-breadcrumb maneuver (default OFF: inert, bit-identical;
        # the ON-only telemetry is written on every inrow-running frame).
        if _inrow_escalation_step(
                c, now, obstacles, pose_xy, pose_yaw, command):
            return c.last_command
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
