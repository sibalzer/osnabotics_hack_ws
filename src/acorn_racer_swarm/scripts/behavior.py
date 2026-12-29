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

# Rest-object match tolerance (metres), the minimum one-direction
# retained fraction (current point set vs the anchor-time reference)
# and the minimum point-count ratio (current cluster size vs the
# reference) for the WORLD point-set match of the same stationary
# object (switch ``sheep_static_rehold_rest_enable``, v0.7.1).
#
# Tolerance: measured Gazebo lidar noise floor (fr_stall_980_990026
# stillstand frames, robot pose perfectly frozen, 1.9 s apart):
# nearest-neighbour point distances p50 9.4 mm, p90 20.1 mm,
# p95 23.9 mm, p99 33.0 mm, p99.9 103 mm, max 275 mm against the
# 0.3 m cluster cutoff -- so a 5 cm per-point tolerance keeps ~99 %+
# of a jittered static box's points matched.
#
# Retained fraction (ONE direction: current -> reference): at least
# 80 % of the CURRENTLY visible points must have a reference point
# within the tolerance ("everything I see now was there at anchor
# time").  Robust to the robot's pose: the x >= 1.2 m sensor window
# only ever clips points OFF the current view, and those clipped
# points are all present in the reference (measured: f_cur = 1.0 at
# a 0.115 m approach, 1296 of 1728 points still visible); driving
# AWAY only loses ~3-4 % to the independent 3 % dropout (measured:
# f_cur >= 0.96 at -1.19 m).  A sheep shifted off its anchor-time
# position retains only the positional overlap of the two point
# clouds (measured: 0.688 at a 0.369 m shift, the (1.16 m span -
# shift) / span overlap), below the 80 % gate.
#
# Count ratio: the retained-fraction direction alone cannot see "a
# SMALL object sitting on an old look-alike's footprint" -- a real
# sheep (0.28 x 1.16 m) on the old box (0.57 x 1.16 m) footprint
# keeps 0.938 of the retained fraction (its points sit ON the box
# grid) but only 25 % of the box's point count.  The count ratio
# catches that, and it is pose-robust over every pose the trigger
# can latch at: a static box loses one of its 12 x-columns per 0.05 m
# of robot approach through the x >= 1.2 m window (measured minimum
# 1296/1728 = 0.750 at the fixture equilibrium pose 0.115 m; the
# window-wide minimum is 0.583; beyond 0.26 m of approach the box
# leaves the trigger window entirely and no latch can fire); a
# moving sheep's measured maximum is 0.333 (the re-anchored
# shifted-sheep case, 144 of 432 points).  0.50 sits between the
# classes, with the larger margin on the safety side (a moving real
# sheep must never be suppressed).  Note: the anchor-time DIRECTION
# of the retained fraction (reference -> current) was TRIED and
# REJECTED: it measures how much of the anchor-time view is still
# visible, which is set by the robot's APPROACH, not by the
# object's motion (measured: a purely static 0.115 m pose shift
# alone drops it to 0.778, below the 0.80 gate, while the current
# direction stays 1.0).  Below either gate the candidate is NOT the
# rest object (the wait latches; safety-first, no new physical
# motion threshold).
#
# v0.7.1 fix2: the shell is DUAL.  The 2.4 cm LATTICE shell (strictly
# below the 2.5 cm nearest-grid alias of the 0.05/0.075 m point
# grids) applies when the current cloud carries LATTICE-LOCKED
# points (see the selection below); otherwise the 5.0 cm JITTER
# shell applies.  Two measured curves pin the values.  Lattice
# side: the B3b re-hold unit pins (+0.5 m y-shifted cloud of exact
# grid points: 6.67 grid steps over the 0.075 m y-grid, so the
# nearest-grid residual is exactly 2.5 cm) require the lattice
# shell STRICTLY below 2.5 cm -- at exactly 2.5 cm `dmin <= eps`
# counts the residual as kept and f_cur becomes 1.0 on
# rh058/rh050, breaking the same-pose "f_cur ~0.58 must NOT match"
# pin (and the 0.50 re-hold floor).  At the 2.4 cm lattice shell
# the 2.5 cm residual falls OUT: rh058 keeps only the unshifted
# share (f_cur = 334/576 = 0.58 < 0.80 same-pose), while the
# pose/yaw-shift selection still sees 0.58 >= 0.55 (the re-hold
# band), rh050 stays 0.50 < 0.55 (the floor), and rot058 (25 deg
# yaw) keeps ~0.59-0.61 >= 0.55.  Jitter side: the T2 oblique-
# rotation unit pins (a real Train donor cloud: the jittered
# kept-point legs must retain EXACTLY the k/N share at the 5 cm
# shell -- 0.496 / 0.588 / 0.619 for the 321 / 378 / 398 legs --
# with the floor leg below the 0.55 re-hold band, the boundary leg
# inside it, and the full jittered donor staying the same
# stationary object at 19-60 deg) calibrate the jitter shell at
# 5.0 cm: the twin-jitter 1.414 cm sigma of two independent 1 cm
# realizations keeps every kept point inside 5 cm with ~10^-4
# slack, so the jittered kept legs read exactly k/N (the unit
# asserts it within 1 %).  The B2b documented-limit scene (the
# continuously identical jittered cloud through the real cluster
# pipeline -- the in-scene twin-jitter sigma 1.414 cm plus the 3 %
# dropout and the cell-density thinning, which make the in-scene
# same-pose fraction far lower than the Gaussian model) only grows
# looser at 5 cm: the measured in-scene f_cur curve, min over the
# trigger frames -- 2.4 cm 0.520, 3.4 cm 0.828 (every frame
# passes), 3.9 cm 0.906 -- so the B2b cloud stays the rest object
# (exactly one hold, shsx >= 1) with a >= 0.10 margin on the 0.80
# same-pose gate.  The SELECTION is the lattice-locked atom: a
# shifted body keeps most of its points at EXACTLY the reference
# lattice (58 % of rh058's points at zero displacement, the grid
# offset is a clean 2.5 cm), while a jittered realization keeps
# only a few % of its points within 0.5 cm of the reference
# (twin-jitter 1.414 cm sigma); the match takes the tight lattice
# shell when >= 30 % of the current points sit within the 0.5 cm
# band of the reference (a lattice-locked point set) and the
# widened jitter shell otherwise.  The A1b fail-closed frame
# (+0.5 m shift of the finite box) is unaffected on the match
# side: its shifted residue sits >= 0.22 m from every reference
# point (far outside even the 5 cm jitter shell, f_cur = 3/864),
# and the pin is on the MONITOR's fail-closed leg (n_common = 3 < 5,
# hood < 2.5 cm -- see ``_SHEEP_STATIC_REST_MOVE_HOOD``).  The
# taint-protected
# scenes (B1a/B1c/B2a by growth / entry, A1 by the motion gate)
# never consult the match once tainted, so the widened shell does
# not reopen them (the B1d merged cloud at the 23.2 s decision frame
# is the one scene the widened shell must KEEP matching: measured
# frac_zero ~ 3.8 % -> jitter shell -> f_cur ~ 0.84 >= 0.80, so the
# entry / growth taint ON that frame is what blocks the suppression
# -- see the GROWTH / ENTRY notes below).
_SHEEP_STATIC_REST_EPS = 0.05
# Tight lattice shell (strictly below the 2.5 cm nearest-grid alias
# of the 0.05/0.075 m point grids), selected ONLY when the current
# cloud carries lattice-locked points (the B3b pins: rh058 f_cur =
# 0.58 < 0.80 same-pose reject, rh050 f_cur = 0.50 < 0.55 re-hold
# floor; a wider shell would keep the 2.5 cm alias and reopen the
# same-pose false accept).
_SHEEP_STATIC_REST_LATTICE_EPS = 0.024
# Lattice-locked atom: the band around the reference lattice that
# only a lattice-locked point set fills (a jittered point sits at
# most ~6 % within 0.5 cm of its jittered partner), and the share
# of current points in the band that marks the point set as
# lattice-locked (58 % on the B3b shifted cloud, ~6 % on the B2b
# jitter floor: the 30 % threshold sits between with a >= 22 pp
# margin on both sides).
_SHEEP_STATIC_REST_LATTICE_BAND = 0.005
_SHEEP_STATIC_REST_LATTICE_FRAC = 0.30
# Same-pose retained fraction (pose/yaw shift below the thresholds):
# preserved from the rest-match base (measured Same-Pose 85 % PASS,
# moving 0/68; the anchor-direction 0.115 m approach clip keeps the
# visible subset of a stationary object at >= 0.80 of its points).
_SHEEP_STATIC_REST_FRACTION_SAME = 0.80
# Re-hold / oblique retained fraction, selected ONLY on a pose/yaw
# shift (drive-off re-hold view: realval Re-Hold f_cur p50 = 0.582,
# Gray p90 = 0.527 -- the LOTO band [0.55, 0.58) keeps >= 50 % of the
# shifted static re-hold views while rejecting every moving / gray
# false-accept at its own position-overlap fraction).
_SHEEP_STATIC_REST_FRACTION_REHOLD = 0.55
# Minimum point-count ratio current/reference.  Replaces the pre-fix
# 0.50 exact edge (a 288/576 dropout coin flip decided the B1c scene
# seed-by-seed): the small-residue moving object on the old footprint
# keeps only ~25 % of the reference's count, so 0.30 rejects it with
# a >= 0.05 margin (real Re-Hold ratio p10 = 0.249 sits below the
# small residue, the LOTO band is [0.30, 0.35]).
_SHEEP_STATIC_REST_COUNT_LO = 0.30
# Pose/yaw shift that selects the re-hold fraction over the same-pose
# one (drive-off re-hold / in-place oblique rotation): >= 0.30 m of
# own motion or >= 20 deg of yaw change against the anchor stamp.
_SHEEP_STATIC_REST_SHIFT_X = 0.30
_SHEEP_STATIC_REST_SHIFT_YAW = math.radians(20.0)
# Rolling common-point motion monitor (BL-1, slow + fast drift): the
# oldest world-frame union snapshot (the buffer spans <= 3.5 s) is the
# baseline; a current point is "common" when its baseline NN sits
# within the hood (immune to the pose / window clipping that moves
# the apparent subset).  Three legs decide: fewer than
# ``_SHEEP_STATIC_REST_MOVE_MIN_COMMON`` common points fails closed
# to taint (ambiguous, never "static" -- the A1b alias pin); the
# registered motion detector is the UNION-CENTROID displacement
# against the baseline (>= ``_SHEEP_STATIC_REST_MOVE_DIST`` for
# ``_SHEEP_STATIC_REST_MOVE_PERSIST`` consecutive frames); the
# common-point mean-displacement leg (same budget, same
# persistence) is inert by construction while partners remain -- the
# kept points' displacement is bounded by the hood, below the
# budget.
#
# v0.7.1 fix2: the hood tightens from 0.30 m to 2.4 cm, STRICTLY
# below the 2.5 cm nearest-grid alias of the 0.05/0.075 m point
# grids (a point shifted by an odd half-pitch sits exactly 2.5 cm
# from every lattice neighbour -- the B3b +0.5 m y-shift residual).
# The A1b fail-closed unit pin requires it: its frame B (3 unshifted
# points + 861 points shifted +0.5 m in y) has the measured NN
# profile 162 points at exactly 2.5 cm, 18 at 5 cm, the rest
# >= 12.5 cm, so a hood < 2.5 cm leaves n_common = 3 < 5 ->
# fail-closed taint, while the previous 8 cm hood kept 183 points
# (mean 2.7 cm) and the pin stayed untainted.  The hood's in-scene
# jobs are the fail-closed window and the common-point statistics
# (the novelty gate's stationary-body precondition); the IN-SCENE
# A1 drift (all four speeds) is carried by the CENTROID leg, which
# the hood probes show the other two legs never reach in-scene:
# the sliding 3.5 s window keeps 29-165 baseline partners (always
# >= 5, the fail-closed leg inert in-scene) and the kept points'
# mean displacement plateaus at 1.6-2.0 cm (capped at the hood,
# never the budget), while the centroid displacement d_c(t) =
# v (t - 23.2) under the window (capped at 3.5 v = 7 / 17.5 / 35 /
# 98 cm) crosses the registered 0.06 m worst-case budget of the A1
# latency arithmetic (plan section 2.2, A1_LATENCY 4.0 / 2.0 / 1.5 /
# 0.9 s) at ~26.4 / 24.6 / 23.9 / 23.6 s -- inside every deadline
# (27.2 / 25.2 / 24.7 / 24.1 s = t_move + L(v)) -- and stays above
# it after the 2nd latch's timeout re-stamp (the centroid keeps the
# "above" flag, the verified counter never re-arms, the taint is
# sticky to the capture end, taints[-1] True), pushing the slow
# speeds' 3rd latch (~L + 15.6 s) past the 40 s capture; the fast
# speeds' bodies leave the lane-blocking y-band before it.
_SHEEP_STATIC_REST_MOVE_DIST = 0.06
_SHEEP_STATIC_REST_MOVE_MAX_T = 3.5
_SHEEP_STATIC_REST_MOVE_HOOD = 0.024
_SHEEP_STATIC_REST_MOVE_MIN_COMMON = 5
_SHEEP_STATIC_REST_MOVE_PERSIST = 2
# Novelty (BL-2, second body / merged growth): the fraction of
# current points with NO reference point within the novelty shell
# (above the stillstand NN p99.9 = 103 mm / 3 % dropout floor) on a
# quasi-static pose (0.05 m / 2 deg against the previous snapshot --
# a moving viewpoint legitimately re-sorts the visible subset); two
# consecutive above-boundary frames taint (one frame of dropout /
# clutter does not).
#
# v0.7.1 fix2 calibration on the measured 0.05 x 0.075 m point grid
# (the pinned B3c unit scene: the 288-point 0.28 x 1.16 m sheep
# box, seed 0xC3, a +0.15 m in-x swap of a point subset): the
# swapped points land three 5 cm grid steps over; a swap into an
# occupied grid position aliases to 0, an empty destination still
# keeps the 0.05 m neighbour residual (counted novel by the 4 cm
# shell), and the rest are fully off-grid -- so the novel share of
# the swap is seed/geometry dependent, not a fixed ~50 %.  The
# measured fractions: the 5 % swap is 15/288 = 5.21 % novel, the
# 15 % swap 26/288 = 9.03 % novel (both pinned by the B3c unit
# scene).  The gate sits between the two at 8.5 %: it must also
# stay ABOVE the measured jitter tail of the scene streams --
# the A1 anchor-sheep jitter frames (seeds 0xA100+i, the
# 15.2-23.1 s static window) peak at 8.24 % (p99 7.72 %) and the
# B2b continuously-identical cloud (seed 0xB210, 15.2-30.9 s)
# peaks at 8.33 % (p99 8.26 %): at 7 % BOTH streams 2-run above
# the bound (A1 at 22.6/22.7 s, B2b at 17.5 s), which is an early
# false taint (A1's post-motion 2nd latch then lands inside the
# 40 s capture) and for B2b a 2nd hold (its pin: exactly ONE
# full hold, the cloud must stay the rest object).  At 8.5 % no
# measured stream ever 2-runs above (A1: 0 frames >= 8.5 %; B2b:
# 0 frames), while the B3c 15 % swap (9.03 %) still taints with a
# 0.53 pp margin.
_SHEEP_STATIC_REST_NOV_EPS = 0.04
_SHEEP_STATIC_REST_NOV_FRAC = 0.085
_SHEEP_STATIC_REST_NOV_PERSIST = 2
_SHEEP_STATIC_REST_NOV_POSE_X = 0.05
_SHEEP_STATIC_REST_NOV_POSE_YAW = math.radians(2.0)
# Quasi-static precondition of the novelty gate: it judges a
# SECOND body landing on the rest object, so the retained (common)
# body must itself be stationary -- the common-point mean
# displacement (same baseline / hood as the motion gate) below
# this value, and at least the minimum-common point count
# available.  A uniformly drifting cloud is NOT a second body:
# on the measured jitter floor the drift novelty crosses the 8.5 %
# bound at only ~2 cm of drift (A1 v=0.02 m/s: 2-run at 24.1 s =
# 1.8 cm in), which would latch the A1 wait 0.3-2.3 s BEFORE the
# motion gate's registered 0.06 m budget (the crossing resets the
# verified count) and break the post-motion 2nd-latch exclusion
# (the 2nd latch at L + 15.6 s must land past the 40 s capture for
# the slow speeds).  Handing the drifting cloud to the motion gate
# (0.06 m + 2-frame persistence, the registered "0.06 m worst
# case") -- verdict AND alarm on the precondition, so the crossing
# neither taints nor resets the verified count -- keeps every A1
# speed latching at its budget (L = taint + 0.1, ~26.5 / 24.7 /
# 24.0 / 23.7) with the slow speeds' 2nd latch past the capture;
# B3c's swapped points sit on the exact grid with common mean
# displacement 0, so the unit pin is unaffected.
_SHEEP_STATIC_REST_NOV_STATIC_MEAN = 0.015
# Growth (the 0.50 count-edge replacement, anchor-time reference
# direction): the anchor-near union count >= 1.15 x the reference
# count taints (the merged box+sheep case 720/576 = 1.25 is rejected
# with a > 0.10 margin; the stillstand dropout is +/- 3 %).
#
# v0.7.1 fix2: persistence 2 -> 1 (the first above-threshold frame
# taints).  The B1d decision frame (23.2 s, the merged box+sheep
# cloud back after its 8.1 s absence) PASSES the v2 rest match
# (frac_zero ~ 3.8 % -> widened 3.9 cm shell -> f_cur ~ 0.84 >=
# 0.80), so only a taint that is ALREADY True on that frame blocks
# the suppression (an shsx at 23.2 violates the B1d pin); persist 2
# would delay the taint to 23.3 s.  B1c / B2a share the structure
# (8.1 s entry gaps, decision frame 23.2 s).  No scene expects
# "growth above for a single frame without taint".
_SHEEP_STATIC_REST_GROWTH_1F = 1.15
_SHEEP_STATIC_REST_GROWTH_PERSIST = 1
# Entry (BL-2, re-appearance after an absence): an anchor-near cloud
# (>= 15 points, below the measured cluster minimum ~29/35 with
# margin) reappearing after an absence gap > 0.8 s (measured real
# absence gaps 0.31-0.6 s + 0.2 margin) taints -- the 8 s trigger
# cooldown / the Test-b entry sit far above it, short dropouts under
# 0.8 s do not.  v0.7.1 fix2: persistence 2 -> 1, the first present
# frame after a gap > 0.8 s taints (the gap itself is the confirm;
# see the GROWTH note -- the B1d/B1c/B2a decision frame at 23.2 s
# needs the taint set ON that frame).
_SHEEP_STATIC_REST_ENTRY_GAP = 0.8
_SHEEP_STATIC_REST_ENTRY_MIN_N = 15
_SHEEP_STATIC_REST_ENTRY_PERSIST = 1
# Frame persistence of the suppress gate: >= 3 consecutive verified
# frames (minimal extra latency after an entry / motion start) plus
# a >= 0.5 s motion-baseline span in the snapshot history.
_SHEEP_STATIC_REST_STATIC_PERSIST = 3
_SHEEP_STATIC_REST_BASELINE_SPAN = 0.5
# Rolling snapshot history (world-frame anchor-near unions): pruned
# to the last 3.5 s and capped at 36 snapshots (RAM budget; a 576-pt
# snapshot is ~14 KB).  v0.7.1 fix2: 32 -> 36.  The cap must not cut
# the registered 3.5 s span (10 Hz x 3.5 s + 1 = 36): with the old
# 32-snapshot cap the span shrank to 3.1 s and the motion gate's
# centroid displacement capped at 3.1 v -- 6.2 cm at the slowest A1
# speed, only 0.2 cm above the registered 0.06 m budget, so the
# sticky-taint pin (taints[-1] True) would ride on jitter; at 36 the
# 3.5 s prune is the binding limit and the centroid caps at 3.5 v =
# 7 / 17.5 / 35 / 98 cm, above the budget at every A1 speed.
_SHEEP_STATIC_REST_HIST_MAX_S = 3.5
_SHEEP_STATIC_REST_HIST_CAP = 36
# One-direction NN match chunking (the full 1728 x 1728 distance
# matrix is ~24 MB per copy; the registered budget is 10 MB of
# high-water RSS growth -- a 128-row chunk keeps the per-chunk
# temporaries at ~4 MB).
_SHEEP_STATIC_REST_MATCH_CHUNK = 128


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


def _sheep_static_rest_match_stats(cur: np.ndarray, ref: np.ndarray,
                                   pose_delta: float = 0.0,
                                   yaw_delta: float = 0.0
                                   ) -> tuple[float, float, bool]:
    """The retained-fraction rest match AS STATS (switch
    ``sheep_static_rehold_rest_enable``, ON only): one pass over the
    per-point NN distances returns ``(f_cur, ratio, ok)`` -- the
    retained fraction of the CURRENT points, the current/reference
    point-count ratio, and the boolean decision
    (``_sheep_static_rest_match`` below is the boolean projection).

    At least the selected fraction of the CURRENT points must have a
    reference point within the rest shell (the retained direction,
    pose-robust: the sensor window only ever clips points off the
    current view, and those are all in the reference) AND the
    current point count at least ``_SHEEP_STATIC_REST_COUNT_LO`` of
    the reference's (the count gate: a small moving object on an
    old look-alike's footprint keeps ~0.94 of the retained fraction
    -- its points sit on the reference grid -- but only ~25 % of the
    point count, so it latches).  Gate selection: below the
    pose/yaw-shift thresholds (0.30 m / 20 deg against the anchor
    stamp) the SAME-pose fraction decides (0.80, preserved); on a
    shift the RE-HOLD fraction (0.55, the drive-off / oblique
    re-hold view band) decides.  There is deliberately NO raw upper
    anchor-time ratio bound (a pose shift may carry a ratio of 3.59
    on real clouds) -- the rolling window supplies the temporal
    upper bound instead (motion / novelty / entry gates).

    The shell is DUAL (v0.7.1 fix2): the 5.0 cm JITTER shell by
    default, tightened to the 2.4 cm LATTICE shell only when the
    current cloud CARRIES lattice-locked points -- the share of
    current points within the 0.5 cm
    ``_SHEEP_STATIC_REST_LATTICE_BAND`` of the reference at or above
    ``_SHEEP_STATIC_REST_LATTICE_FRAC``.  A lattice-locked point set
    (a shifted copy of the reference grid) keeps most of its points
    exactly on the lattice (58 % at zero displacement on the B3b
    +0.5 m y-shift, whose 2.5 cm nearest-grid residual the tight
    shell must stay strictly below), while a jittered realization
    keeps only a few % within the band (twin-jitter 1.414 cm
    sigma); the 30 % threshold sits between the two with a >= 22 pp
    margin on both sides.  The per-point NN distances are computed
    once (chunked, ``_SHEEP_STATIC_REST_MATCH_CHUNK`` rows) and the
    band fraction and the retained fraction at the selected shell
    both come off them.  See the constant block above for the
    measured B2b / B3b / T2 curves that pin the two shells.
    Conservative safety-first: an empty side marks the candidate as
    NOT the rest object (the wait latches, never a suppressed
    unknown).
    """
    if cur.size == 0 or ref.size == 0:
        return 0.0, 0.0, False
    dmin = _sheep_static_rest_nn_dist(cur, ref)
    n_cur = int(cur.shape[0])
    frac_zero = float(np.count_nonzero(
        dmin <= _SHEEP_STATIC_REST_LATTICE_BAND)) / n_cur
    eps = (_SHEEP_STATIC_REST_LATTICE_EPS
           if frac_zero >= _SHEEP_STATIC_REST_LATTICE_FRAC
           else _SHEEP_STATIC_REST_EPS)
    f_cur = float(np.count_nonzero(dmin <= eps)) / n_cur
    ratio = float(n_cur / ref.shape[0])
    shifted = (pose_delta >= _SHEEP_STATIC_REST_SHIFT_X
               or abs(yaw_delta) >= _SHEEP_STATIC_REST_SHIFT_YAW)
    frac = (_SHEEP_STATIC_REST_FRACTION_REHOLD if shifted
            else _SHEEP_STATIC_REST_FRACTION_SAME)
    ok = bool(f_cur >= frac and ratio >= _SHEEP_STATIC_REST_COUNT_LO)
    return f_cur, ratio, ok


def _sheep_static_rest_match(cur: np.ndarray, ref: np.ndarray,
                              pose_delta: float = 0.0,
                              yaw_delta: float = 0.0) -> bool:
    """True iff the current cloud is the SAME stationary rest object
    as the anchor-time reference (the boolean projection of
    ``_sheep_static_rest_match_stats``; the per-cluster call site of
    the rest observation -- switch ``sheep_static_rehold_rest_enable``,
    ON only)."""
    return _sheep_static_rest_match_stats(
        cur, ref, pose_delta, yaw_delta)[2]


def _sheep_static_rest_nn_dist(cur: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-current-point nearest-neighbour distance to ``ref`` (m),
    chunked (``_SHEEP_STATIC_REST_MATCH_CHUNK`` rows at a time; the
    squared-distance form, no (chunk x ref x 3) diff tensor -- the
    registered large-cloud benchmark budgets 10 MB of high-water RSS
    growth)."""
    n_cur = cur.shape[0]
    n_ref = ref.shape[0]
    if n_cur == 0 or n_ref == 0:
        return np.zeros(n_cur)
    ref_t = ref.T
    ref_sq = np.einsum("ij,ij->i", ref, ref)
    out = np.empty(n_cur)
    for lo in range(0, n_cur, _SHEEP_STATIC_REST_MATCH_CHUNK):
        hi = min(lo + _SHEEP_STATIC_REST_MATCH_CHUNK, n_cur)
        blk = cur[lo:hi]
        c_sq = np.einsum("ij,ij->i", blk, blk)
        d2 = c_sq[:, None] + ref_sq[None, :] - 2.0 * (blk @ ref_t)
        out[lo:hi] = np.sqrt(np.clip(d2, 0.0, None)).min(axis=1)
    return out


def _sheep_wrap_pi(a: float) -> float:
    """Wrap an angle difference to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _sheep_static_rest_clear_states(c: Any) -> None:
    """Fail-closed clear of the Fix2 rest lifecycle states (the fifteen
    pinned states: the monitor-owned rolling counters -- snapshot
    history, verified frame counter, last-seen bookkeeping, growth
    persistence, previous-frame cluster / point statistics -- and the
    suppress telemetry / verdict; the lazy ``_sheep_static_rest_mon``
    dict dies with them).  Runs ONLY on the anchor-None/expiry paths
    (the monitor early exits and the rest observation early return):
    outside a live anchor there is no rest object to verify, so the
    sticky taint and every counter / snapshot must die with the anchor
    (a taint set under a dead anchor must not outlive it -- anchor
    expiry is the one clear the sticky rule allows besides
    re-verification under a fresh stamp)."""
    c._sheep_static_rest_taint = None
    c._sheep_static_rest_anchor_pose = None
    c._sheep_static_rest_hist = []
    c._sheep_static_rest_static_frames = 0
    c._sheep_static_rest_prev_present = False
    c._sheep_static_rest_seen_t = None
    c._sheep_static_rest_prev_n = 0
    c._sheep_static_rest_growth_hits = 0
    c._sheep_static_rest_prev_cluster_count = 0
    c._sheep_static_rest_frame_ok = False
    c._sheep_static_rest_verdict = 0
    c._sheep_static_rest_f_cur = 0.0
    c._sheep_static_rest_ratio = 0.0
    c._sheep_static_rest_ref_n = 0
    c._sheep_static_rest_cur_n = 0
    c._sheep_static_rest_mon = None


def _sheep_static_rest_monitor(
    c: Any,
    trigger: list,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
) -> None:
    """Fix2 rolling motion / entry / novelty / growth / split monitor:
    the STICKY taint that keeps a non-rest cloud out of the re-hold
    suppression (``_sheep_static_rest_taint``: None = clean, True =
    tainted; never False).

    Runs on every frame while the anchor is alive (called from the
    streak branch AND the non-streak branches of the wait update, so
    the absence-gap tracking also sees the gap frames).  The rolling
    state is split: the lazy ``_sheep_static_rest_mon`` dict carries
    the unpinned bookkeeping (per-gate persistence counters, the
    previous snapshot pose, the taint's anchor stamp), the pinned
    rest lifecycle states carry the rest (``_sheep_static_rest_hist``
    the world-frame snapshot history, pruned to
    ``_SHEEP_STATIC_REST_HIST_MAX_S`` / capped
    ``_SHEEP_STATIC_REST_HIST_CAP``; ``_sheep_static_rest_seen_t`` /
    ``_sheep_static_rest_prev_present`` the entry gate's last-seen
    bookkeeping; ``_sheep_static_rest_growth_hits`` the growth
    persistence; ``_sheep_static_rest_static_frames`` the verified
    counter; ``_sheep_static_rest_prev_cluster_count`` /
    ``_sheep_static_rest_prev_n`` / ``_sheep_static_rest_frame_ok``
    the previous-frame statistics).  Gates, all in the world frame of
    the anchor-near trigger clusters:

    * SPLIT (v0.7.1 fix2): the anchor-near cluster SET changing
      (previous frame >= 1 cluster, this frame a different count)
      taints on the first different frame -- a second body landing on
      the rest object (or one leaving) is not the verified single-
      cluster rest object (the run_16 moving-sheep counterproof
      latch driver).  The count is over the anchor-near trigger
      clusters WITH a point set; a pts-None cluster already failed
      closed on the leg below.
    * MOTION (BL-1): the oldest snapshot (span <= 3.5 s) is the
      baseline; a current point is "common" when its baseline NN sits
      within the ``_SHEEP_STATIC_REST_MOVE_HOOD`` (2.4 cm, strictly
      below the 2.5 cm nearest-grid alias -- see the constant).
      Fewer than ``_SHEEP_STATIC_REST_MOVE_MIN_COMMON`` common points
      fails closed to taint (ambiguous, never "static", the A1b pin).
      The registered detector is the UNION-CENTROID displacement
      against the baseline: >= ``_SHEEP_STATIC_REST_MOVE_DIST`` (the
      registered 0.06 m worst-case budget of the A1 latency
      arithmetic) for ``_SHEEP_STATIC_REST_MOVE_PERSIST`` consecutive
      frames taints (d_c(t) = v (t - t_move) under the sliding
      window, capped at 3.5 v, inside every A1 deadline); an empty
      baseline skips the centroid (no baseline centroid to compare
      against).  The common-point mean-displacement leg (same budget,
      same persistence) is inert by construction while partners
      remain: the kept points' displacement is bounded by the hood,
      below the budget.  A first frame (no older snapshot yet) skips
      the gate (baseline = itself, verified static).
    * GROWTH (the 0.50 count-edge replacement): the anchor-near union
      count >= ``_SHEEP_STATIC_REST_GROWTH_1F`` x the reference count
      for ``_SHEEP_STATIC_REST_GROWTH_PERSIST`` consecutive frames
      taints (the merged box+sheep 1.5 x is rejected; the stillstand
      dropout is +/- 3 %).
    * ENTRY (BL-2): an anchor-near cloud (>=
      ``_SHEEP_STATIC_REST_ENTRY_MIN_N`` points) reappearing after an
      absence gap > ``_SHEEP_STATIC_REST_ENTRY_GAP`` taints on the
      FIRST present frame (v0.7.1 fix2: 1-frame persistence -- the
      gap > 0.8 s is already the confirm, a dropout under 0.8 s never
      taints, and the B1d decision frame at 23.2 s needs the taint
      set ON that frame).  The first monitored frame does not judge
      the gap (the absence before the first monitored frame is not
      observable; last-seen starts there).
    * NOVELTY (BL-2, second body / merged growth): on a quasi-static
      pose (<= ``_SHEEP_STATIC_REST_NOV_POSE_X`` m / <=
      ``_SHEEP_STATIC_REST_NOV_POSE_YAW`` deg against the previous
      snapshot) AND a stationary retained body (the common-point mean
      displacement against the shared baseline below
      ``_SHEEP_STATIC_REST_NOV_STATIC_MEAN`` with at least
      ``_SHEEP_STATIC_REST_MOVE_MIN_COMMON`` common points), the
      fraction of current points with NO reference point within
      ``_SHEEP_STATIC_REST_NOV_EPS`` (above the stillstand NN noise
      floor) >= ``_SHEEP_STATIC_REST_NOV_FRAC`` (8.5 % -- between the
      measured jitter tails, A1 8.24 % / B2b 8.33 %, and the B3c 15 %
      swap's 9.03 %) for ``_SHEEP_STATIC_REST_NOV_PERSIST``
      consecutive frames taints.  The stationary-body precondition
      keeps a uniformly drifting cloud out of this gate: on the
      jitter floor its novelty crosses 8.5 % at only ~2 cm of drift,
      which would taint before the motion gate's 0.06 m
      registered budget; such a cloud is owned by MOTION.  The
      precondition gates the VERDICT and the ALARM: a drift frame
      with ``nov_above`` on a moving retained body neither taints
      nor resets the verified count -- the A1 wait must latch at the
      motion budget, not on the novelty jitter tail, and the
      re-verification block comes from the centroid leg's "above"
      at the budget.  A stationary retained body (the B3c pin)
      alarms and taints as before.  A moving viewpoint re-sorts the
      visible subset legitimately: the novelty verdict resets (no
      taint from it).
    * FAIL-CLOSED (v0.7.1 fix2): an EMPTY anchor-near union (no
      anchor-near cluster at all this frame) taints -- the absence is
      ambiguous, never "static" (the A1 fast speeds' drift-out tail
      and the unit-level empty-cloud pin both fail closed; the
      pts-None cluster leg below fails closed the same way).

    Taint lifecycle: set by any gate (sticky -- the monitor keeps
    RUNNING while tainted, so the verification counter stays live),
    CLEARED only by re-verification:
    ``_SHEEP_STATIC_REST_STATIC_PERSIST`` consecutive frames with NO
    gate above threshold AND the anchor newer than the stamp the
    taint was set under (the cloud proves itself static again, which
    also re-arms the suppression gate after an anchor re-stamp; the
    monitor state itself is never reset by the stamp -- the anchor
    None/expiry paths run ``_sheep_static_rest_clear_states``
    instead).  Fail-closed: a missing pose (or an anchor-near
    cluster without a point set, or the empty union above) taints,
    and a frame is only "verified" when the pose is known, the
    anchor-near cloud is OBSERVED (union non-empty -- an empty union
    is no verification at all: the A1 fast speeds drift out of the
    trigger band and their sticky taint must survive the unobserved
    tail frames), and every gate either passes or is not applicable.
    Safety-first: taint blocks the suppression (the wait latches);
    only a verified static cloud is suppressed.  The sticky taint is
    likewise the LATCH driver of the rest gate
    (``_sheep_static_rehold_suppress``): the base single-frame rest-
    match moving flag must not outrun the rolling motion budget.
    """
    anchor = c._sheep_static_anchor
    if anchor is None:
        _sheep_static_rest_clear_states(c)
        return
    if now - anchor[2] > c._sheep_static_window:
        _sheep_static_rest_clear_states(c)
        return
    # No early exit on a tainted state: the gates (and the rolling
    # history / verification counter) keep running so the sticky taint
    # can be CLEARED by re-verification (3 consecutive verified
    # frames) once the cloud proves itself static again.
    mon = getattr(c, "_sheep_static_rest_mon", None)
    if mon is None:
        mon = {"move_c": 0, "nov_c": 0, "entry_c": 0,
               "prev_pose": None, "taint_anchor_t": None}
        c._sheep_static_rest_mon = mon
    # Fail-closed: no odometry -> no static verdict (taint stays set).
    if pose_xy is None or pose_yaw is None:
        if c._sheep_static_rest_taint is not True:
            mon["taint_anchor_t"] = float(anchor[2])
        c._sheep_static_rest_taint = True
        return
    ax, ay, _t0 = anchor
    cos_y, sin_y = math.cos(float(pose_yaw)), math.sin(float(pose_yaw))
    world_pts: list[np.ndarray] = []
    for cc in trigger:
        wx = pose_xy[0] + cc["cx"] * cos_y - cc["cy"] * sin_y
        wy = pose_xy[1] + cc["cx"] * sin_y + cc["cy"] * cos_y
        if math.hypot(wx - ax, wy - ay) <= c._sheep_static_radius:
            pts = cc.get("pts")
            if pts is None:
                # Unknown point set: fail-closed (never "static").
                if c._sheep_static_rest_taint is not True:
                    mon["taint_anchor_t"] = float(anchor[2])
                c._sheep_static_rest_taint = True
                return
            world_pts.append(_sheep_world_points(
                np.asarray(pts), pose_xy, cos_y, sin_y))
    union = np.vstack(world_pts) if world_pts else np.empty((0, 3))
    n = int(union.shape[0])
    taint = False
    above = False
    # --- Split (anchor-near cluster set changed).
    if (c._sheep_static_rest_prev_cluster_count >= 1
            and len(world_pts)
            != c._sheep_static_rest_prev_cluster_count):
        taint = True
    # --- Fail-closed: empty anchor-near union (ambiguous, never
    #     "static").
    if n == 0:
        taint = True
    # --- Entry (re-appearance after an absence gap).
    if not c._sheep_static_rest_prev_present:
        # First monitored frame: the absence before this frame is
        # unknown (the anchor-time gap is not observable from here)
        # -> no gap verdict, last-seen starts at THIS frame.  In the
        # live flow the first call coincides with the anchor stamp
        # (cloud present), so this equals the stamp time; a later
        # start (unit-level / late enable) must not be read as a gap.
        c._sheep_static_rest_seen_t = float(now)
    else:
        if n >= _SHEEP_STATIC_REST_ENTRY_MIN_N:
            gap = now - float(c._sheep_static_rest_seen_t)
            if gap > _SHEEP_STATIC_REST_ENTRY_GAP:
                mon["entry_c"] = 1
            elif mon["entry_c"] >= 1:
                mon["entry_c"] += 1
            if mon["entry_c"] >= _SHEEP_STATIC_REST_ENTRY_PERSIST:
                taint = True
            c._sheep_static_rest_seen_t = float(now)
        else:
            mon["entry_c"] = 0          # absent: the gap keeps growing
    # --- Growth (anchor-time reference direction).
    ref = c._sheep_static_rest_ref
    if ref is not None and n >= 1:
        grow = n >= _SHEEP_STATIC_REST_GROWTH_1F * ref.shape[0]
        c._sheep_static_rest_growth_hits = (
            c._sheep_static_rest_growth_hits + 1) if grow else 0
        if (c._sheep_static_rest_growth_hits
                >= _SHEEP_STATIC_REST_GROWTH_PERSIST):
            taint = True
        if grow:
            above = True
    else:
        c._sheep_static_rest_growth_hits = 0
    # --- Common-point stats (shared by the motion gate and the
    #     novelty gate's quasi-static precondition): the oldest
    #     world-frame snapshot (span <= 3.5 s) is the baseline.
    hist = c._sheep_static_rest_hist
    common = None
    base_pts = None
    if hist:
        base_t, base_pts = hist[0]
        if base_t < now and n >= 1:
            dd = _sheep_static_rest_nn_dist(union, base_pts)
            keep = dd <= _SHEEP_STATIC_REST_MOVE_HOOD
            n_common = int(np.count_nonzero(keep))
            common = (n_common,
                      float(dd[keep].mean()) if n_common >= 1 else 0.0)
    # --- Motion (rolling union vs the oldest snapshot): the
    #     registered detector is the union-centroid displacement;
    #     the common-point legs bound it (fail-closed on too few
    #     partners, mean displacement inert while partners remain --
    #     see the _SHEEP_STATIC_REST_MOVE_DIST note).
    move_above = False
    cent_above = False
    if common is not None:
        n_common, mean_common = common
        if n_common < _SHEEP_STATIC_REST_MOVE_MIN_COMMON:
            # Ambiguous (few common points): fail-closed taint.
            taint = True
        move_above = (mean_common >= _SHEEP_STATIC_REST_MOVE_DIST
                       if n_common >= _SHEEP_STATIC_REST_MOVE_MIN_COMMON
                       else False)
        if base_pts.shape[0] >= 1:
            # Union-centroid displacement against the baseline
            # snapshot (world frame, x/y): d_c(t) = v (t - t_move)
            # under the sliding window, capped at 3.5 v -- the
            # registered 0.06 m budget of the A1 latency arithmetic.
            dcent = math.hypot(
                float(union[:, 0].mean() - base_pts[:, 0].mean()),
                float(union[:, 1].mean() - base_pts[:, 1].mean()))
            cent_above = dcent >= _SHEEP_STATIC_REST_MOVE_DIST
        if move_above or cent_above:
            mon["move_c"] = (mon["move_c"] + 1)
        else:
            mon["move_c"] = 0
        if mon["move_c"] >= _SHEEP_STATIC_REST_MOVE_PERSIST:
            taint = True
        if move_above or cent_above:
            above = True
    else:
        # First frame (no older snapshot yet): baseline = itself
        # (verified static).
        mon["move_c"] = 0
    # --- Novelty (second body / merged growth, quasi-static pose
    #     on a stationary retained body).
    if ref is not None and n >= 1:
        prev_pose = mon["prev_pose"]
        if prev_pose is None:
            quasi = True
        else:
            dpos = math.hypot(pose_xy[0] - prev_pose[0],
                               pose_xy[1] - prev_pose[1])
            dyaw = abs(_sheep_wrap_pi(float(pose_yaw) - prev_pose[2]))
            quasi = (dpos <= _SHEEP_STATIC_REST_NOV_POSE_X
                     and dyaw <= _SHEEP_STATIC_REST_NOV_POSE_YAW)
        if quasi:
            dref = _sheep_static_rest_nn_dist(union, ref)
            nov_frac = float(np.count_nonzero(
                dref > _SHEEP_STATIC_REST_NOV_EPS)) / n
            nov_above = nov_frac >= _SHEEP_STATIC_REST_NOV_FRAC
            # The novelty gate judges a SECOND body landing on the
            # rest object: the retained (common) body must itself be
            # stationary (mean common-point displacement below the
            # novelty-static bound, at least the minimum common
            # count).  A uniformly drifting cloud is owned by the
            # motion gate's centroid leg at the registered 0.06 m
            # budget; its jitter-tail novelty crossing (~2 cm of
            # drift) must not reset the verified count here, or the
            # A1 wait latches before the slow speeds' post-motion
            # 2nd-latch exclusion.
            static_body = (
                common is not None
                and common[0] >= _SHEEP_STATIC_REST_MOVE_MIN_COMMON
                and common[1] < _SHEEP_STATIC_REST_NOV_STATIC_MEAN)
            if nov_above and static_body:
                mon["nov_c"] = (mon["nov_c"] + 1)
                if mon["nov_c"] >= _SHEEP_STATIC_REST_NOV_PERSIST:
                    taint = True
                # The alarm rides the stationary-body precondition:
                # a drifting cloud's jitter-tail novelty must not
                # reset the verified count (it would latch the A1
                # wait on the ~2 cm novelty crossing, before the
                # motion gate's registered 0.06 m budget) -- the
                # drifting cloud is owned by MOTION (the centroid
                # leg's "above" blocks re-verification at the
                # budget).  A stationary retained body (the B3c
                # pin) still alarms and taints.
                above = True
            else:
                mon["nov_c"] = 0
        else:
            mon["nov_c"] = 0
    else:
        mon["nov_c"] = 0
    # --- Taint / verification bookkeeping.  The taint is STICKY: it
    # clears only after (a) a FRESH timeout anchor re-stamp (the taint
    # records the anchor it was set under; a taint set under the
    # current anchor -- e.g. an entry re-appearance during the
    # cooldown -- must outlive the cooldown and any pre-re-stamp
    # re-verification) and (b) 3 consecutive verified-static frames
    # (the minimal extra latency after an entry / motion start).
    if taint:
        c._sheep_static_rest_taint = True
        c._sheep_static_rest_static_frames = 0
        if mon["taint_anchor_t"] is None:
            mon["taint_anchor_t"] = float(anchor[2])
    else:
        if n >= 1:
            # Only an OBSERVED cloud can prove the rest object static:
            # an empty anchor-near union (the body left the trigger
            # neighbourhood, or the cloud vanished from view) is no
            # verification at all -- fail-closed: the sticky taint may
            # not be cleared by unobserved frames (the A1 fast speeds
            # drift out of the trigger band before the capture end;
            # their taint must stay True to the end).
            c._sheep_static_rest_static_frames = (
                c._sheep_static_rest_static_frames + 1) if not above else 0
        if (c._sheep_static_rest_static_frames
                >= _SHEEP_STATIC_REST_STATIC_PERSIST
                and anchor[2] > (mon["taint_anchor_t"]
                                if mon["taint_anchor_t"] is not None
                                else float("-inf"))):
            # Re-verified static after a fresh re-stamp: the sticky
            # taint clears (also re-arming the suppression gate).
            c._sheep_static_rest_taint = None
    # --- Rolling snapshot history (world-frame anchor-near unions).
    hist.append((now, union))
    while hist and now - hist[0][0] > _SHEEP_STATIC_REST_HIST_MAX_S:
        hist.pop(0)
    if len(hist) > _SHEEP_STATIC_REST_HIST_CAP:
        del hist[:len(hist) - _SHEEP_STATIC_REST_HIST_CAP]
    mon["prev_pose"] = (float(pose_xy[0]), float(pose_xy[1]),
                        float(pose_yaw))
    # --- Previous-frame statistics (pinned lifecycle states).
    c._sheep_static_rest_prev_cluster_count = len(world_pts)
    c._sheep_static_rest_prev_n = n
    c._sheep_static_rest_prev_present = True
    c._sheep_static_rest_frame_ok = bool(n >= 1 and not taint)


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
    if c._sheep_static_rest_enable:
        # v0.7.1 rest-object gate: the "same stationary object" test is
        # the retained-fraction match against the ANCHOR-TIME reference
        # (the legacy frame-to-frame identity below runs when it is
        # off; the two observation states never mix).
        _sheep_static_rest_observe(c, trigger, now, pose_xy, pose_yaw)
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


def _sheep_static_rest_observe(
    c: Any,
    trigger: list,
    now: float,
    pose_xy: tuple[float, float] | None,
    pose_yaw: float | None,
) -> None:
    """Rest-object observation for the run_16 re-hold gate (switch
    ``sheep_static_rehold_rest_enable``, ON only -- the legacy identity
    observation runs when it is off).

    The "same stationary object" test of the re-hold suppression: on
    every streak-counted trigger frame, match every anchor-near
    trigger cluster's WORLD point set against the ANCHOR-TIME
    reference (the blocked cluster's raw points transformed to the
    world at the last timeout release, ``_sheep_static_rest_ref``) by
    the one-direction retained fraction plus point-count margin
    (``_sheep_static_rest_match``: >= 80 % of the current points
    within the rest shell of the reference at the SAME pose (the
    5.0 cm jitter shell, tightened to the 2.4 cm lattice shell when
    the current cloud carries lattice-locked points) -- 55 % on a
    pose/yaw shift of >= 0.30 m / >= 20 deg against the anchor stamp
    -- AND the current point count >= 30 % of the reference's).  A
    jittered static look-alike keeps >= 90 % of
    its visible points matched at the jitter shell (measured in-
    scene B2b floor 0.906 min) and >= 58 % of its points at every
    pose the trigger can latch at (measured Gazebo lidar noise floor
    plus the x >= 1.2 m window approach clip); a moving sheep either
    sits on the old footprint with only ~25 % of the reference's
    point count (its points sit on the reference grid, so the
    retained fraction alone would pass) or has shifted off it (the
    retained fraction drops to the positional overlap, measured
    0.688 at a 0.37 m shift): it marks
    ``_sheep_static_rest_moving`` and is
    NOT suppressed -- the wait latches (safety-first, CLAUDE-Vorgabe C:
    a moving real sheep crossing near a freshly anchored timeout spot
    must still hold).  The flag's lifecycle mirrors the legacy moving
    observation: reset on anchor None/expiry (v0.7.1 fix2: an
    anchor-None/expired observation ALSO runs
    ``_sheep_static_rest_clear_states`` -- the sticky taint and every
    rolling counter / snapshot die with the anchor), on every
    non-trigger frame (the caller), and on every wait release; the
    REFERENCE itself lives with the anchor (re-stamped on every
    timeout release, never cleared on a normal release -- it is the
    anchor's point-set evidence).  Fail-open: no odometry -> no motion
    verdict this frame (no clear -- the anchor is still alive).
    Fail-closed (v0.7.1 fix2): a MISSING reference is never adopted
    from a first sighting (the pre-Fix2 fallback) -- without the
    anchor-time point set there is nothing to verify against, so the
    candidate is marked moving (the wait latches; the suppress gate
    independently refuses to suppress without a reference).  v0.7.1
    fix2: the re-hold suppression no longer reads this flag as its
    latch driver -- the sticky taint of the rolling monitor
    (``_sheep_static_rest_monitor``: motion / fail-closed / entry /
    novelty / growth / split legs) is the "not the rest object"
    driver (``_sheep_static_rehold_suppress``), so a first-frame rest-
    match failure cannot outrun the registered 0.06 m rolling motion
    budget (the A1 pin: the post-motion wait latches at the budget,
    and the 2nd post-motion latch lands past the 40 s capture only
    when the 1st follows the taint).
    """
    anchor = c._sheep_static_anchor
    if anchor is None or now - anchor[2] > c._sheep_static_window:
        # Anchor gone / expired: no rest object to verify -- the
        # moving flag resets AND the full rest lifecycle state clears
        # (the clear helper restores every pinned state to the fresh
        # value; a taint set under a dead anchor must not outlive it).
        c._sheep_static_rest_moving = False
        _sheep_static_rest_clear_states(c)
        return
    if pose_xy is None or pose_yaw is None:
        # Fail-open on missing odometry: no motion verdict this frame.
        # NO clear -- the anchor is still alive, the states keep their
        # values (the monitor's own fail-closed taint owns this case).
        c._sheep_static_rest_moving = False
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
                # Unknown point set: conservative safety-first -> NOT
                # the rest object (never suppress an unverified
                # candidate).
                c._sheep_static_rest_moving = True
                cur.append(np.empty((0, 3)))
            else:
                cur.append(_sheep_world_points(
                    np.asarray(pts), pose_xy, cos_y, sin_y))
    if not cur:
        # No anchor-near cluster this frame: nothing to verify.
        c._sheep_static_rest_moving = False
        return
    # Pose / yaw shift against the anchor stamp (the re-hold fraction
    # selection of the rest-match; the stamp pose is remembered at the
    # timeout release that stamped the anchor).
    stamp_pose = getattr(c, "_sheep_static_rest_anchor_pose", None)
    if stamp_pose is not None:
        pose_delta = math.hypot(pose_xy[0] - stamp_pose[0],
                                pose_xy[1] - stamp_pose[1])
        yaw_delta = _sheep_wrap_pi(float(pose_yaw) - stamp_pose[2])
    else:
        pose_delta, yaw_delta = 0.0, 0.0
    ref = c._sheep_static_rest_ref
    if ref is None:
        # Fail-closed (v0.7.1 fix2): a MISSING reference stays missing
        # (no first-seen adoption -- without the anchor-time point set
        # there is nothing to verify against): the candidate is marked
        # moving, the wait latches.
        c._sheep_static_rest_moving = True
        return
    for pts_cur in cur:
        if not _sheep_static_rest_match(
                pts_cur, ref, pose_delta, yaw_delta):
            # NOT the identical rest object (a moving sheep on the old
            # footprint, a shifted body, or a new object): the wait
            # latches, never suppressed.
            c._sheep_static_rest_moving = True
            break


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
    yaw = float(pose_yaw)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    if c._sheep_static_rest_enable:
        # v0.7.1 rest-object gate: the candidate is suppressed only if
        # it is the identical STATIONARY rest object of the anchor-time
        # reference -- the rolling monitor's sticky taint and verified
        # frame counter (motion / fail-closed / entry / novelty /
        # growth / split legs), a >= 0.5 s baseline span in the
        # snapshot history, and the per-cluster retained-fraction rest
        # match (the pose/yaw-shift selection plus the point-count
        # margin, see _sheep_static_rest_match_stats /
        # _sheep_static_rest_observe); a moving sheep (any gate
        # above) is never suppressed: the wait latches (safety-first,
        # CLAUDE-Vorgabe C).  The base single-frame rest-match moving
        # flag (_sheep_static_rest_moving) is NOT a driver here -- it
        # must not outrun the rolling motion budget (in-scene the
        # rest match fails on the approach clip / pose shift from the
        # first motion frame, 0.5 s BEFORE the 0.06 m budget taint,
        # which would pull the 2nd post-motion latch into the 40 s
        # capture); the rolling gates carry the safety role: the
        # centroid leg taints a moving body at the registered 0.06 m
        # budget, the fail-closed legs cover the ambiguous frames,
        # and entry / novelty / growth / split cover the re-
        # appearance, second-body, merged-growth, and cluster-set
        # change cases -- all within the registered detection
        # budget.  The VERDICT and the gate telemetry (rest_f_cur /
        # rest_ratio / ref_n / cur_n / rest_verdict, ON-only debug
        # keys) are written on EVERY rest-branch call (rest switch ON,
        # anchor alive, pose known): verdict 1 = rest object
        # (suppressed), 0 = not.
        stamp_pose = getattr(c, "_sheep_static_rest_anchor_pose", None)
        if stamp_pose is not None:
            pose_delta = math.hypot(pose_xy[0] - stamp_pose[0],
                                    pose_xy[1] - stamp_pose[1])
            yaw_delta = _sheep_wrap_pi(float(pose_yaw) - stamp_pose[2])
        else:
            pose_delta, yaw_delta = 0.0, 0.0
        ref = c._sheep_static_rest_ref
        ref_n = int(ref.shape[0]) if ref is not None else 0
        stats: list[tuple[float, float, int, bool]] = []
        for cc in trigger:
            wx = pose_xy[0] + cc["cx"] * cos_y - cc["cy"] * sin_y
            wy = pose_xy[1] + cc["cx"] * sin_y + cc["cy"] * cos_y
            if math.hypot(wx - ax, wy - ay) <= c._sheep_static_radius:
                pts = cc.get("pts")
                if pts is None:
                    # Unknown point set: fail-closed (never "the rest
                    # object").  The monitor's same-frame taint already
                    # blocks the suppression; this is the redundant
                    # second door.
                    stats.append((0.0, 0.0, int(cc.get("n", 0)), False))
                    continue
                cur_i = _sheep_world_points(
                    np.asarray(pts), pose_xy, cos_y, sin_y)
                if ref is not None:
                    f_i, r_i, ok_i = _sheep_static_rest_match_stats(
                        cur_i, ref, pose_delta, yaw_delta)
                else:
                    # Fail-closed: without the anchor-time reference
                    # nothing can be verified (no suppression).
                    f_i, r_i, ok_i = 0.0, 0.0, False
                stats.append((f_i, r_i, int(cur_i.shape[0]), ok_i))
        if stats:
            f_cur = min(st[0] for st in stats)
            ratio = min(st[1] for st in stats)
            cur_n = max(st[2] for st in stats)
            match_ok = all(st[3] for st in stats)
        else:
            # No anchor-near trigger cluster this frame: not the rest
            # object (nothing to verify against the reference).
            f_cur, ratio, cur_n, match_ok = 0.0, 0.0, 0, False
        hist = c._sheep_static_rest_hist
        span_ok = (len(hist) >= 2
                   and hist[-1][0] - hist[0][0]
                   >= _SHEEP_STATIC_REST_BASELINE_SPAN)
        verdict = int(c._sheep_static_rest_taint is not True
                      and c._sheep_static_rest_static_frames
                      >= _SHEEP_STATIC_REST_STATIC_PERSIST
                      and span_ok and match_ok)
        c._sheep_static_rest_f_cur = float(f_cur)
        c._sheep_static_rest_ratio = float(ratio)
        c._sheep_static_rest_ref_n = ref_n
        c._sheep_static_rest_cur_n = int(cur_n)
        c._sheep_static_rest_verdict = verdict
        c.last_debug["rest_f_cur"] = float(f_cur)
        c.last_debug["rest_ratio"] = float(ratio)
        c.last_debug["ref_n"] = ref_n
        c.last_debug["cur_n"] = int(cur_n)
        c.last_debug["rest_verdict"] = verdict
        if verdict != 1:
            # Not the verified stationary rest object (tainted, not
            # verified yet, no baseline span, or a rest-match
            # failure): the wait latches, never suppressed.
            return False
    elif c._sheep_static_obs_moving:
        return False          # moving detection: never suppress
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
            # Fix2 rolling monitor (rest switch ON only): the sticky
            # motion / entry / novelty / growth taint behind the
            # re-hold suppression (fail-closed on missing pose / few
            # common points).
            if c._sheep_static_rest_enable:
                _sheep_static_rest_monitor(
                    c, trigger, now, pose_xy, pose_yaw)
        else:
            c._sheep_streak = 0
            c._sheep_prev_edge_cy = -1.0
            c._sheep_last_edge_cy = -1.0
            c._sheep_static_obs_pts = None
            c._sheep_static_obs_moving = False
            c._sheep_static_rest_moving = False
            if c._sheep_static_rest_enable:
                _sheep_static_rest_monitor(
                    c, trigger, now, pose_xy, pose_yaw)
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
                if c._sheep_static_rest_enable:
                    # Rest-reference source (rest switch ON only): the
                    # raw robot-frame points of the top blocking
                    # cluster, transformed to the world at the anchor
                    # stamp below (None until the first waiting frame
                    # with a blocking cluster, like _block_xy).
                    c._sheep_static_block_pts = top["pts"]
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
                    # (a fresh anchor / cooldown starts a fresh streak);
                    # the rest-object flag mirrors it.  The rest
                    # REFERENCE itself lives with the anchor (re-stamped
                    # below on every timeout release).
                    c._sheep_static_obs_pts = None
                    c._sheep_static_obs_moving = False
                    c._sheep_static_rest_moving = False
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
                            # Fix2: the stamp pose (odometry) of the
                            # release frame -- the rest-match's
                            # pose/yaw shift selection baseline
                            # (same-pose 80 % vs re-hold 55 %
                            # fraction).
                            c._sheep_static_rest_anchor_pose = (
                                float(pose_xy[0]), float(pose_xy[1]),
                                float(pose_yaw))
                            if c._sheep_static_rest_enable:
                                # Rest-object reference: the anchor-time
                                # WORLD point set of the blocked cluster
                                # (the raw robot-frame points with the
                                # same pose transform; None -> the
                                # observe first-seen fallback and the
                                # suppress fail-open).  Every timeout
                                # release re-stamps it (Fix B: the
                                # reference lives with the anchor).
                                c._sheep_static_rest_ref = (
                                    _sheep_world_points(
                                        np.asarray(
                                            c._sheep_static_block_pts),
                                        pose_xy,
                                        math.cos(yaw), math.sin(yaw))
                                    if c._sheep_static_block_pts
                                    is not None
                                    else None)
                    # A fresh anchor starts a fresh moving-detection
                    # observation (never compare across anchor changes);
                    # the rest-object flag mirrors it.
                    c._sheep_static_obs_pts = None
                    c._sheep_static_obs_moving = False
                    c._sheep_static_rest_moving = False
                    # The anchor transform source dies with the wait
                    # (after the timeout branch has consumed it).
                    c._sheep_static_block_xy = None
                    if c._sheep_static_rest_enable:
                        c._sheep_static_block_pts = None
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
        c._sheep_static_rest_moving = False
        if c._sheep_static_rest_enable:
            _sheep_static_rest_monitor(
                c, trigger, now, pose_xy, pose_yaw)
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
