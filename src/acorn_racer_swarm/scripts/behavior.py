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
_SHEEP_STATIC_REST_EPS = 0.05
_SHEEP_STATIC_REST_FRACTION = 0.80
_SHEEP_STATIC_REST_COUNT_RATIO = 0.50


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


def _sheep_static_rest_match(cur: np.ndarray, ref: np.ndarray) -> bool:
    """True iff the current cluster is the SAME stationary rest object
    as the anchor-time reference (switch ``sheep_static_rehold_rest_
    enable``, ON only): one-direction retained fraction AND point
    count ratio.

    At least ``_SHEEP_STATIC_REST_FRACTION`` of the CURRENT points
    must have a reference point within ``_SHEEP_STATIC_REST_EPS``
    (the retained direction, pose-robust: the sensor window only
    ever clips points off the current view, and those are all in the
    reference) AND the current point count at least
    ``_SHEEP_STATIC_REST_COUNT_RATIO`` of the reference's (the count
    gate: a small moving object on an old look-alike's footprint
    keeps ~0.94 of the retained fraction -- its points sit on the
    reference grid -- but only ~25 % of the point count, so it
    latches).  Conservative safety-first: an empty side marks the
    candidate as NOT the rest object (the wait latches, never a
    suppressed unknown).
    """
    if cur.size == 0 or ref.size == 0:
        return False
    diff = cur[:, None, :] - ref[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    eps2 = _SHEEP_STATIC_REST_EPS * _SHEEP_STATIC_REST_EPS
    f_cur = float((d2.min(axis=1) <= eps2).mean())
    ratio = float(cur.shape[0] / ref.shape[0])
    return (f_cur >= _SHEEP_STATIC_REST_FRACTION
            and ratio >= _SHEEP_STATIC_REST_COUNT_RATIO)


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
    the one-direction retained fraction plus point-count ratio
    (``_sheep_static_rest_match``: >= 80 % of the current points
    within 5 cm of the reference AND the current point count >= 50 %
    of the reference's).  A jittered static look-alike keeps ~99 % of
    its visible points matched and >= 58 % of its points at every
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
    observation exactly: reset on anchor None/expiry, on every
    non-trigger frame (the caller), and on every wait release; the
    REFERENCE itself lives with the anchor (re-stamped on every
    timeout release, never cleared on a normal release -- it is the
    anchor's point-set evidence).  Fail-open: no odometry or no
    reference -> no suppression; a candidate whose first verified
    sighting is already at streak >= 2 cannot be verified as the rest
    object from its first sighting (the legacy first-observation
    rule).
    """
    anchor = c._sheep_static_anchor
    if (anchor is None or pose_xy is None or pose_yaw is None
            or now - anchor[2] > c._sheep_static_window):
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
    ref = c._sheep_static_rest_ref
    if ref is None:
        # Fail-open fallback: the anchor was stamped without a
        # remembered point set.  Capture the first-seen anchor-near
        # cluster as the reference; a candidate already confirmed at
        # streak >= 2 cannot be verified from its first sighting, mark
        # it not-rest conservatively (the legacy first-observation
        # rule at streak >= 2).
        c._sheep_static_rest_ref = cur[0]
        c._sheep_static_rest_moving = bool(c._sheep_streak >= 2)
        return
    for pts_cur in cur:
        if not _sheep_static_rest_match(pts_cur, ref):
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
    if c._sheep_static_rest_enable:
        # v0.7.1 rest-object gate: the candidate is suppressed only if
        # it is the identical STATIONARY rest object of the anchor-time
        # reference (one-direction retained fraction >= 80 % plus point
        # count ratio >= 50 %, see _sheep_static_rest_match /
        # _sheep_static_rest_observe); a moving sheep (below either
        # gate) is never suppressed.
        if c._sheep_static_rest_moving:
            return False
        if c._sheep_static_rest_ref is None:
            return False      # fail-open: no reference, no suppression
    elif c._sheep_static_obs_moving:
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
            c._sheep_static_rest_moving = False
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
    if (c.start_escape_guard is not None
            and c.return_track_guard is not None):
        # The return guard's NO_CLOUD frame (return switch ON only): the
        # same seam runs on the empty obstacle set with the last finite
        # odometry pose, the fallback's (0,0) command and no_cloud=True
        # (travel counts the issued distance, the pose is not trusted).
        # A return or halt-owned frame overwrites the (0,0); the regime
        # pair resets to None (NO_CLOUD semantics: no pair on a frame
        # without a cloud) while the guard's debug keys survive the
        # fresh-dict rebuild.
        _rt_fpose = c._rt_last_pose
        _rt_cmd, _rt_fowned = _return_track_step(
            c, c.last_command, np.zeros((0, 3)), now,
            (float(_rt_fpose[0]), float(_rt_fpose[1]))
            if _rt_fpose is not None else None,
            float(_rt_fpose[2]) if _rt_fpose is not None else None,
            no_cloud=True)
        if _rt_fowned or c._rt_handback:
            c.last_command = _rt_cmd
        c.last_behavior_path = None
    if (c.start_escape_guard is not None
            and c.return_track_guard is not None
            and c.wedge_return_guard is not None):
        # The wedge guard's NO_CLOUD frame (wedge switch ON only): never
        # triggers on the fallback dict (cb=1, no side evidence); a
        # running reverse is aborted with wra=5 (no pose trust without
        # a cloud), a latched halt keeps its bounded timeout, and a
        # pre-attempt episode is released (the fallback stretch is not
        # dwell evidence -- plan revision R1).  The regime pair stays
        # None (NO_CLOUD semantics).
        _wr_fpose = c._wr_last_pose
        _wr_cmd, _wr_fowned = _wedge_return_step(
            c, c.last_command, np.zeros((0, 3)), now,
            (float(_wr_fpose[0]), float(_wr_fpose[1]))
            if _wr_fpose is not None else None,
            float(_wr_fpose[2]) if _wr_fpose is not None else None,
            no_cloud=True)
        if _wr_fowned or c._wr_handback:
            c.last_command = _wr_cmd
        c.last_behavior_path = None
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


def _return_track_observe(
        c: Any,
        pose: tuple[float, float, float] | np.ndarray | None,
        path_distance: float,
        now: float,
        has_finite: bool,
) -> None:
    """Per-frame own-odometry trace feed for the return-to-track guard.

    Runs in ``ControllerCore.process`` BEFORE ``perception.update`` (the
    trace must see every raw frame, including the all-NaN captures the
    perception phase drops).  The trace is odometry-only: the caller's
    ``(x, y, yaw)`` pose plus the caller's ``path_distance`` -- no world
    reference of any kind.  ``has_finite`` (the raw input carried finite
    points) gates the extension: the trace is the path actually driven,
    a message without finite points adds no path.

    While the guard is reactive (loss latched or a return running) a
    non-finite pose or an odometry jump > 1.0 m against the previous
    finite pose latches ``_rt_odom_bad`` -> the step seam halts with
    rta=4.  The window is the last 20.0 m of path distance (the return
    bound) plus a 512-point cap.

    The ring (``c._rt_trace``) keeps moving AFTER the trigger as well
    (the return only ever runs over the FROZEN path ``c._rt_path``):
    the path distance is odometry and keeps counting the forward drive
    that precedes the return, so the ring's 20 m window must not be the
    structure the cursor walks.
    """
    if pose is None or len(pose) < 3:
        return
    try:
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    except (TypeError, ValueError):
        return
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
        if c._rt_active or c._rt_loss_since is not None:
            c._rt_odom_bad = True
        return
    reactive = c._rt_active or c._rt_loss_since is not None
    if reactive and c._rt_last_pose is not None:
        px, py, _pyaw = c._rt_last_pose
        if math.hypot(x - px, y - py) > 1.0:
            c._rt_odom_bad = True
    c._rt_last_pose = (x, y, yaw)
    if has_finite:
        c._rt_trace.append((x, y, yaw, float(path_distance)))
        while (len(c._rt_trace) > 1
               and (c._rt_trace[-1][3] - c._rt_trace[0][3]) > 20.0):
            c._rt_trace.pop(0)
        if len(c._rt_trace) > 512:
            del c._rt_trace[:-512]


def _return_track_step(
        c: Any,
        command: tuple[float, float],
        obstacles: np.ndarray,
        now: float,
        pose_xy: tuple[float, float] | None,
        pose_yaw: float | None,
        no_cloud: bool = False,
) -> tuple[tuple[float, float], bool]:
    """The return-to-track guard's frame step (switch on the guard).

    Reserved position right after the start-escape guard in
    :func:`behavior_step` (and in :func:`_fallback` for the NO_CLOUD
    frames): owns the frame while returning on the own odometry trace
    or at a terminal halt, and hands the frame BACK to the chain on the
    heal (a rowok=1 frame within ``lost_lat_m`` of the confirmed pose)
    -- the first-owner rule applies to the handback as well, so the
    heal must stop the chain to keep its pair.

    Returns ``(command, owns_frame)``.  The per-frame debug keys
    ``rt`` (0 idle/confirming, 1 active, 2 terminal halt, 3 healed),
    ``rtd`` (accumulated return travel, m) and ``rta`` (0 normal, 1
    time bound, 2 distance bound, 3 rear abort, 4 odom abort, 5
    stale/empty message, 6 path end / no target) are appended to
    ``c.last_debug`` on every call when the guard is ON (never written
    OFF).

    The travel bound is odometry-only: real frames accumulate the
    pose chord against the previous frame (the trigger frame counts
    0, base pose = trigger pose); a NO_CLOUD frame counts the issued
    distance instead (return speed x time on the return, the pose is
    not trusted while there are no finite points).  Distance is
    checked before time, so an exact 20.0 m / 40.0 s tie is rta=2.
    """
    c._rt_handback = False
    g = c.return_track_guard
    if g is None or c.start_escape_guard is None:
        return command, False
    s = c.start_escape_guard
    p = c.params
    x = y = None
    if pose_xy is not None:
        x, y = float(pose_xy[0]), float(pose_xy[1])

    def _halt(rta: int) -> tuple[tuple[float, float], bool]:
        c._rt_halt_rta = rta
        c._rt_active = False
        c._rt_loss_since = None
        c.last_debug["rt"] = 2
        c.last_debug["rtd"] = round(c._rt_travel, 2)
        c.last_debug["rta"] = rta
        # rta=5 (stale/empty message) keeps the NO_CLOUD trace
        # semantics: the regime pair stays None even on a real frame.
        c.last_behavior_path = (
            None if rta == 5 else ("RETURN", "halt"))
        return (0.0, 0.0), True

    # Heal: the only release of a terminal halt (and the end of an
    # active return) -- a rowok=1 frame within lost_lat_m of the
    # confirmed pose.  Hands the frame back to the chain with the
    # latched curvature re-seeded onto the planner's heading memory;
    # never taken while idle (no episode to hand back from).
    if c._rt_active or c._rt_halt_rta is not None:
        confirmed = c._seg_confirmed
        if (c._seg_rowok == 1 and confirmed is not None and x is not None
                and math.hypot(x - confirmed[0], y - confirmed[1])
                <= s.lost_lat_m):
            c.prev_kappa = c._rt_last_kappa
            c._rt_active = False
            c._rt_halt_rta = None
            c._rt_loss_since = None
            c._rt_travel = 0.0
            c._rt_prev_xy = None
            c._rt_start_t = None
            c._rt_odom_bad = False
            c._rt_handback = True
            c.last_debug["rt"] = 3
            c.last_debug["rtd"] = round(c._rt_travel, 2)
            c.last_debug["rta"] = 0
            c.last_behavior_path = ("RETURN", "reacquired")
            return command, False

    # Terminal halt: latched owned (0,0), no retry, no reverse, until
    # the rowok=1 frame above.  An rta=5 halt (stale/empty message
    # pre-set) keeps the NO_CLOUD pair semantics even on the real frames
    # that follow the abort.
    if c._rt_halt_rta is not None:
        c.last_debug["rt"] = 2
        c.last_debug["rtd"] = round(c._rt_travel, 2)
        c.last_debug["rta"] = c._rt_halt_rta
        c.last_behavior_path = (
            None if c._rt_halt_rta == 5 else ("RETURN", "halt"))
        return (0.0, 0.0), True

    # Gate C (idle / confirming): the breakout evidence on a real frame
    # -- start region done, no bilateral rows, BOTH side sectors clear
    # beyond the existing 4.5 m rowok band edge, planner moving.  Any
    # non-C frame resets the confirmation; a NO_CLOUD frame (the
    # fallback path) only CONTINUES a confirmation latched on a real
    # frame (it may fire here), it never starts one.
    if not c._rt_active:
        is_c = (c._seg_start_done and c._seg_rowok == 0
               and abs(command[0]) > 0.05)
        if is_c:
            lft, rgt = side_distances(obstacles, p)
            is_c = (lft > s.rowok_dist_max_m
                    and rgt > s.rowok_dist_max_m)
        if is_c or (no_cloud and c._rt_loss_since is not None):
            if c._rt_loss_since is None:
                # confirmation just started: still idle this frame, the
                # latch holds the first C frame's now.
                c._rt_loss_since = now
                c.last_debug["rt"] = 0
                c.last_debug["rtd"] = round(c._rt_travel, 2)
                c.last_debug["rta"] = 0
                return command, False
            elif now - c._rt_loss_since >= g.lost_confirm_s:
                # 1.0 s sustained: trigger, latch, run the active logic
                # on this same frame (the trigger counts travel 0).
                c._rt_active = True
                c._rt_loss_since = None
                c._rt_start_t = now
                c._rt_travel = 0.0
                c._rt_prev_xy = (x, y) if x is not None else None
                c._rt_last_kappa = c.prev_kappa
                if (x is None or c._seg_confirmed is None
                        or not c._rt_trace):
                    # no target to return to (no pose, no confirmed
                    # pose, or an empty own trace): the trigger frame
                    # IS the halt.
                    return _halt(6)
                # _rt_path (spec 4.1): FROZEN at trigger to the
                # subsequence of the ring from the confirmed pose (the
                # nearest ring entry to it; the rolling 20 m window may
                # have trimmed older entries) to the trigger pose -- the
                # return only ever runs over the driven path since
                # confirmation, and the ring keeps moving afterwards
                # (odometry path distance counts the return itself).
                _cx, _cy = c._seg_confirmed[0], c._seg_confirmed[1]
                _k0 = min(
                    range(len(c._rt_trace)),
                    key=lambda i: math.hypot(
                        c._rt_trace[i][0] - _cx,
                        c._rt_trace[i][1] - _cy))
                c._rt_path = [(e[0], e[1]) for e in c._rt_trace[_k0:]]
            else:
                # confirming (latched, not yet sustained): still idle --
                # the chain keeps the planner command, the latch holds.
                c.last_debug["rt"] = 0
                c.last_debug["rtd"] = round(c._rt_travel, 2)
                c.last_debug["rta"] = 0
                return command, False
        else:
            c._rt_loss_since = None
            c.last_debug["rt"] = 0
            c.last_debug["rtd"] = round(c._rt_travel, 2)
            c.last_debug["rta"] = 0
            return command, False

    # -- active (or just triggered this frame)
    # Travel bound: real frames accumulate the odom pose chord (the
    # trigger frame adds 0, its base pose was just latched); NO_CLOUD
    # frames count the issued distance (speed x time on the return).
    if no_cloud:
        c._rt_travel = s.return_speed_mps * (now - c._rt_start_t)
        if x is not None:
            c._rt_prev_xy = (x, y)
    else:
        if x is not None and c._rt_prev_xy is not None:
            c._rt_travel += math.hypot(x - c._rt_prev_xy[0],
                                       y - c._rt_prev_xy[1])
            c._rt_prev_xy = (x, y)
        elif x is not None:
            c._rt_prev_xy = (x, y)

    # Rear-clearance abort (rta=3): a blocked rear kills the reverse
    # before any bound can run (inf = no obstacle in the rear band ->
    # the residual test is False -> free).
    clearance = _rear_clearance(c, obstacles, p)
    if (clearance - p.recovery_rear_extent_m
            - p.recovery_rear_margin_m < p.recovery_rear_min_move_m):
        return _halt(3)
    # Odom abort (rta=4): non-finite pose or a > 1.0 m odometry jump
    # while reactive (latched by _return_track_observe).
    if c._rt_odom_bad:
        return _halt(4)
    # Bounds: distance FIRST (an exact 20.0 m / 40.0 s tie is rta=2),
    # then time.
    if c._rt_travel >= g.return_max_m - 1e-9:
        return _halt(2)
    if now - c._rt_start_t >= g.return_max_s:
        return _halt(1)

    # Cursor on the FROZEN own-trace path: the path-end halt (rta=6)
    # fires once the robot is within lost_lat_m of the CONFIRMED pose
    # (spec 4.1: "Pfadende ... Abstand zu confirmed <= lost_lat_m" --
    # the goal is the confirmed corridor, not the first ring entry,
    # which the rolling window may have trimmed away from it).  The
    # target anchors on the entry NEAREST the robot and walks toward
    # the path start (the confirmed side): the first entry there at
    # >= lost_lat_m.  The spec's literal newest-first walk is unstable
    # while reversing -- once the robot is > lost_lat_m from the
    # newest (trigger-side) entry that entry itself satisfies the
    # test, the nose flips by pi and the robot limit-cycles around
    # the trigger point instead of running back to the confirmed
    # side; the nearest-anchored walk keeps the target on the
    # confirmed side of the robot.  When every entry is < lost_lat_m
    # ahead (the robot has run the path into the confirmed corridor)
    # the target vanishes and the reverse continues straight (w = 0)
    # on the last heading until the confirmed ball releases it (heal)
    # or a bound halts it.  The nose points AWAY from the target so
    # the reverse runs toward it; the rate is P-gained (return_kp)
    # and clamped to the existing spin budget.  (The nose vector is
    # target->robot: the same angle as atan2(ty-y, tx-x) + pi, exact
    # in the collinear straight-line case.)
    if x is None:
        w = 0.0
    else:
        confirmed = c._seg_confirmed
        if (confirmed is not None
                and math.hypot(x - confirmed[0], y - confirmed[1])
                <= s.lost_lat_m):
            return _halt(6)
        tx = ty = None
        if c._rt_path:
            i0 = min(
                range(len(c._rt_path)),
                key=lambda i: math.hypot(
                    x - c._rt_path[i][0], y - c._rt_path[i][1]))
            for i in range(i0, -1, -1):
                ex, ey = c._rt_path[i]
                if math.hypot(x - ex, y - ey) >= s.lost_lat_m:
                    tx, ty = ex, ey
                    break
        if tx is None or pose_yaw is None:
            w = 0.0
        else:
            yaw_d = math.atan2(y - ty, x - tx)
            err = math.atan2(math.sin(yaw_d - pose_yaw),
                             math.cos(yaw_d - pose_yaw))
            w = max(-p.escape_spin_rate,
                    min(p.escape_spin_rate, s.return_kp * err))
    c.last_debug["rt"] = 1
    c.last_debug["rtd"] = round(c._rt_travel, 2)
    c.last_debug["rta"] = 0
    c.last_behavior_path = ("RETURN", "trace")
    return (-s.return_speed_mps, float(w)), True


# ---------------------------------------------------------------------------
# Wedge-return guard (Gate W, v0.7.1; constructor-only switch, default OFF)
# ---------------------------------------------------------------------------

# Progress ring cap (10 s at 10 Hz is ~101 entries; the cap is a memory
# bound, not a behaviour threshold) and the slide-window coverage
# tolerance (the 9-10 Hz frame jitter must not reject a complete ring;
# a gap only blocks the trigger frame via the no-message latch, it never
# ends the episode itself -- plan revision R1).
_WR_PROG_HIST_CAP = 512
_WR_CHORD_GAP_TOL_S = 0.25


def _wedge_reset_episode(c: Any) -> None:
    """Re-arm Gate W's episode state to the fresh values.

    Clears the dwell accumulator, the episode-onset latches (recovery
    budget base, spin counter), the one-attempt latch, the running/halt
    state, the frozen path and the odom/gap latches.  ``reset()`` sets
    the same values; the cumulative trigger count ``_wr_count`` (wrn) is
    per-run telemetry and is NOT part of the episode -- it is left
    untouched (reset() clears it).
    """
    c._wr_loss_accum_s = 0.0
    c._wr_last_t = None
    c._wr_loss_start_pose = None
    c._wr_rn_at_loss = 0
    c._wr_spin_episodes = 0
    c._wr_spin_prev = False
    c._wr_ok_since = None
    c._wr_done = False
    c._wr_active = False
    c._wr_halt_code = None
    c._wr_halt_since = None
    c._wr_start_t = None
    c._wr_travel = 0.0
    c._wr_prev_xy = None
    c._wr_path = []
    c._wr_last_kappa = 0.0
    c._wr_odom_bad = False
    c._wr_no_message = False


def _wedge_return_release(c: Any) -> None:
    """Release Gate W on a frame owned by the start guard or Gate C.

    An owned frame skips the wedge step entirely, so the wedge state
    must be re-armed here: the claim ends a pre-attempt episode and
    kills a running reverse or a latched halt (no stale chord, travel
    or active state may survive the claim -- plan revision R1), the
    per-frame handback marker is cleared, and the four ON-only
    telemetry keys are written so the owned frame carries the same
    ``wr/wrd/wra/wrn`` as every other ON frame.  The owner's regime
    pair is left untouched, and OFF cores (guard trio incomplete) run
    the bit-identical baseline without any state write.
    """
    if (c.wedge_return_guard is None or c.start_escape_guard is None
            or c.return_track_guard is None):
        return
    _wedge_reset_episode(c)
    c._wr_handback = False
    c.last_debug["wr"] = 0
    c.last_debug["wrd"] = 0.0
    c.last_debug["wra"] = 0
    c.last_debug["wrn"] = c._wr_count


def _wedge_goal(
        c: Any, x: float, y: float
) -> tuple[float, float] | None:
    """Gate W cursor on the frozen own-odometry path.

    Anchors on the path entry nearest the robot and walks toward the
    path start; the first entry at >= ``lost_lat_m`` is the target (the
    same arithmetic as the Gate C cursor, on the wedge's own frozen
    list).  None when every entry is closer than ``lost_lat_m`` (path
    end / no trace): the caller fails closed with wra=6.  Never the
    confirmed corridor pose.
    """
    path = c._wr_path
    if not path:
        return None
    i0 = min(range(len(path)),
             key=lambda i: math.hypot(x - path[i][0],
                                      y - path[i][1]))
    lat = c.start_escape_guard.lost_lat_m
    for i in range(i0, -1, -1):
        ex, ey = path[i]
        if math.hypot(x - ex, y - ey) >= lat:
            return (ex, ey)
    return None


def _wedge_chord_ok(
        c: Any, x: float, y: float, now: float, g: Any
) -> bool:
    """The 10 s slide-chord gate (no progress): the oldest kept ring
    entry must cover the window start (fail-closed on a missing entry)
    and the pose chord from there to now must be <= progress_max_m."""
    h = c._wr_prog_hist
    if len(h) < 2:
        return False
    if h[0][0] > now - g.progress_window_s + _WR_CHORD_GAP_TOL_S:
        return False
    return math.hypot(x - h[0][1], y - h[0][2]) <= g.progress_max_m + 1e-9


def _wedge_return_observe(
        c: Any,
        pose: tuple[float, float, float] | np.ndarray | None,
        path_distance: float,
        now: float,
        has_finite: bool,
) -> None:
    """Per-frame Gate W pre-perception observation (switch ON only).

    Runs in ``ControllerCore.process`` BEFORE ``perception.update`` (and
    directly in the unit seam): odometry-only, never any world
    reference.  Guarded so OFF cores never reach it.

    (1) the sensor gap / no-message latch: a gap above the existing
        ``stale_timeout`` latches ``_wr_no_message``; the step turns it
        into the wra=5 halt of a running/halted wedge action and never
        triggers on the stale frame itself (fail-closed).  A still-
        untriggered episode is not continued blindly: the stale frame is
        excluded from the trigger gate, while the episode's dwell keeps
        the recorded frame intervals (the open-loop fixtures' capture
        holes are the same elapsed time -- the preregistered proxy
        counts ``elapsed = t - t0``);
    (2) the odom bad-pose latch: a non-finite pose latches
        ``_wr_odom_bad`` while reactive only (a corrupted pose on a
        pre-attempt trigger frame latches nothing -- the step's trigger
        gate fails closed on ``pose_ok`` there instead), while an
        odometry jump > 1.0 m against the previous finite pose latches
        while reactive or while a pre-attempt episode is open; the jump
        check is applied on fresh data only (gap <= stale_timeout, a
        capture hole is not a pose corruption).  The step blocks the
        trigger on the latch and fails closed with wra=4 while active;
        the latch persists until an episode reset (fail-closed, plan
        revision R1);
    (3) the progress ring ``_wr_prog_hist`` [(t, x, y)] over the last
        ``progress_window_s`` and the guard's own odometry trace ring
        ``_wr_trace`` [(x, y, yaw, path_distance)] over the last
        ``return_max_m`` (20 m) / 512 entries, finite poses only, fed
        only on frames whose raw message carried finite points (a
        message without finite points adds no progress evidence and no
        path -- same structure and trimming as the return guard's own
        ring; the frozen wedge path is snapshotted from this ring at
        trigger, never from the confirmed corridor pose).
    """
    g = c.wedge_return_guard
    if (g is None or c.start_escape_guard is None
            or c.return_track_guard is None):
        return
    _reactive = c._wr_active or c._wr_halt_code is not None
    # (1) gap / no-message latch (the step aborts a running/halted action
    # with wra=5 and never triggers on the stale frame itself).
    _last_t = c.last_update_time
    _gap = 0.0 if _last_t is None else max(now - _last_t, 0.0)
    c._wr_no_message = bool(_gap > c.params.stale_timeout)
    # (2) pose validity / jump latch (odometry).
    if pose is None or len(pose) < 3:
        if _reactive:
            c._wr_odom_bad = True
        return
    try:
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    except (TypeError, ValueError):
        if _reactive:
            c._wr_odom_bad = True
        return
    if not (math.isfinite(x) and math.isfinite(y)
            and math.isfinite(yaw)):
        if _reactive:
            c._wr_odom_bad = True
        return
    # (2) pose validity / jump latch (odometry): while reactive OR while
    # a pre-attempt episode is open (a corrupted pose on a trigger frame
    # must not seed a blind reverse, plan revision R1); on a stale frame
    # (gap > stale_timeout) a capture hole is not a pose corruption, so
    # the jump is not checked there.
    if ((_reactive or c._wr_last_t is not None)
            and not c._wr_no_message
            and c._wr_last_pose is not None):
        _px, _py, _ = c._wr_last_pose
        if math.hypot(x - _px, y - _py) > 1.0:
            c._wr_odom_bad = True
    c._wr_last_pose = (x, y, yaw)
    # (3) progress ring and own odometry trace ring (finite raw cloud).
    if has_finite:
        c._wr_prog_hist.append((now, x, y))
        _cut = now - g.progress_window_s - 1e-9
        while (len(c._wr_prog_hist) > 1
               and c._wr_prog_hist[0][0] < _cut):
            c._wr_prog_hist.pop(0)
        if len(c._wr_prog_hist) > _WR_PROG_HIST_CAP:
            del c._wr_prog_hist[:-_WR_PROG_HIST_CAP]
        # own trace ring: last <= return_max_m of path distance, the
        # 512-entry cap (the frozen path is snapshotted at trigger).
        c._wr_trace.append((x, y, yaw, float(path_distance)))
        _trace_max = c.return_track_guard.return_max_m
        while (len(c._wr_trace) > 1
               and (c._wr_trace[-1][3] - c._wr_trace[0][3]) > _trace_max):
            c._wr_trace.pop(0)
        if len(c._wr_trace) > _WR_PROG_HIST_CAP:
            del c._wr_trace[:-_WR_PROG_HIST_CAP]


def _wedge_return_step(
        c: Any,
        command: tuple[float, float],
        obstacles: np.ndarray,
        now: float,
        pose_xy: tuple[float, float] | None,
        pose_yaw: float | None,
        no_cloud: bool = False,
) -> tuple[tuple[float, float], bool]:
    """The wedge-return guard's frame step (Gate W, switch on the guard).

    Positioned in ``behavior_step`` directly after the sheep wait (first
    owner) and before the recovery regimes, and in ``_fallback`` for the
    NO_CLOUD frames (``no_cloud=True``).  It only runs on frames no
    earlier owner claimed: an owned start-guard or Gate C frame takes the
    early-owner return instead, where the claim release
    (:func:`_wedge_return_release`) re-arms the episode and writes the
    telemetry (plan revision R1).  Returns ``(command,
    owns_frame)`` and writes the four ON-only debug keys ``wr`` (0 idle,
    1 reverse, 2 halt-owned, 3 heal handback, 4 halt-timeout handback),
    ``wrd`` (accumulated reverse travel, m), ``wra`` (0 none/heal, 1
    time, 2 distance, 3 rear/no measurement, 4 odom invalid, 5 no
    message/stale, 6 path end/no trace/no target, 7 sheep preemption,
    8 alignment) and ``wrn`` (cumulative triggers) on every call.
    Gate C state (``_rt_*``) is only read, never written; the wedge
    never spins in place and never issues a forward command.

    Trigger (Gate W): a clean intermediate frame (no Gate C loss/return/
    halt, recovery/escape/hold windows all None, recovery cooldown
    elapsed) with the start region done, a finite raw cloud (cb=0),
    finite odom pose, rowok=0, the cumulative rowok=0 dwell >=
    loss_min_s, the 10 s slide chord <= progress_max_m (full ring
    coverage), the local recovery budget exhausted (delta recovery_count
    since the episode onset + observed spin windows >=
    recovery_attempts_min), both sides <= the start guard's rowok band
    edge (complement of Gate C), and no sheep evidence (shw/shc/shb,
    sheep wait, sheep cooldown).  A fresh-data odometry jump > 1.0 m
    latched while the episode is open blocks the trigger (``_wr_odom_bad``
    is only cleared by an episode reset -- fail-closed, plan revision
    R1).  One attempt per episode (_wr_done); the episode and the
    latch end only on sustained rowok=1 >= lost_confirm_s, a sheep wait
    claim, a start-guard / Gate C claim (release), a NO_CLOUD fallback
    frame (pre-attempt only), or reset().

    Action: bounded reverse (v = -return_speed_mps, |w| <=
    escape_spin_rate) on the FROZEN own-odometry trace ring (read only;
    never ``_seg_confirmed``), with the rear hard gate at trigger and
    every frame, distance-first bounds (return_max_m / return_max_s), a
    rear half-plane alignment gate and the path-end fail-closed (a
    ``None`` goal on the trigger frame halts with wra=6 immediately, no
    blind straight reverse -- plan revision R1); every abort halts (0,0)
    owned for at most reacquire_window_s and hands the frame back
    (wr=4) without retry.  A sustained rowok=1 heals (wr=3) with the
    latched curvature seeded onto prev_kappa.  NO_CLOUD frames never
    trigger, abort a running action with wra=5 and release a pre-attempt
    episode.
    """
    g = c.wedge_return_guard
    if (g is None or c.start_escape_guard is None
            or c.return_track_guard is None):
        # Guard OFF (or a guard trio incomplete): the baseline core runs
        # the unchanged chain -- no state write at all (plan revision R1).
        return command, False
    c._wr_handback = False
    s = c.start_escape_guard
    rtg = c.return_track_guard
    p = c.params
    x = y = None
    if pose_xy is not None:
        try:
            x, y = float(pose_xy[0]), float(pose_xy[1])
        except (TypeError, ValueError, IndexError):
            x = y = None
    pose_ok = (x is not None and y is not None
               and math.isfinite(x) and math.isfinite(y)
               and pose_yaw is not None
               and math.isfinite(float(pose_yaw)))

    def _keys(wr: int, wra: int) -> None:
        c.last_debug["wr"] = wr
        c.last_debug["wrd"] = round(c._wr_travel, 2)
        c.last_debug["wra"] = wra
        c.last_debug["wrn"] = c._wr_count

    def _halt(code: int) -> tuple[tuple[float, float], bool]:
        # terminal fail-closed halt (owned (0,0)); the heal (wr=3) or
        # the reacquire_window_s timeout (wr=4) releases it, no retry.
        c._wr_active = False
        c._wr_halt_code = code
        c._wr_halt_since = now
        c.last_behavior_path = (None if code == 5
                                else ("WEDGE", "halt"))
        _keys(2, code)
        return (0.0, 0.0), True

    _no_cloud = bool(no_cloud)
    _rowok = int(c._seg_rowok) if not _no_cloud else None

    # (0) RT-claim release (plan revision R1): while the Gate C domain
    # is claimed (active reverse, terminal halt, or loss confirmation)
    # the wedge step must not run its own episode: re-arm it, clear the
    # handback marker and report wr=0 so the frame carries the full ON
    # telemetry.  This covers the frames where the step runs despite an
    # RT state (the NO_CLOUD fallback seam, where the RT step has no
    # early return); on the main chain the early-owner returns call the
    # same release directly.
    if (c._rt_active
            or c._rt_halt_rta is not None
            or c._rt_loss_since is not None):
        _wedge_return_release(c)
        return command, False

    # (1) sheep wait claim: the sheep wait is the first owner (it claims
    # the frame in behavior_step ahead of the wedge position).  The
    # claim ends a pre-attempt episode and preempts a running reverse
    # (wra=7, owned halt, no re-stamp once latched).  The cluster-detector
    # flags (shc/shb) and the trigger cooldown do NOT end the episode:
    # per the plan they only block the trigger frame (fixture a: shc/shb
    # blips 50.58-51.0 s mid-episode must not restart the dwell).
    _sheep_claim = (
        int(c.last_debug.get("shw", 0) or 0) > 0
        or bool(c._sheep_waiting)
    )
    if _sheep_claim and not _no_cloud:
        if c._wr_active:
            return _halt(7)
        if c._wr_halt_code is None:
            _wedge_reset_episode(c)
            c.last_behavior_path = None
            _keys(0, 0)
            return command, False

    # (2) sustained rowok=1 >= lost_confirm_s: heal (active/halted ->
    # wr=3 handback, first owner) or episode reset (pre-attempt / post-
    # handback latch cleared).  A single rowok=1 frame only pauses.
    if _no_cloud:
        c._wr_ok_since = None
    else:
        _sustained = False
        if _rowok == 1:
            if c._wr_ok_since is None:
                c._wr_ok_since = now
            elif now - c._wr_ok_since >= rtg.lost_confirm_s - 1e-9:
                _sustained = True
        else:
            c._wr_ok_since = None
        if _sustained:
            if c._wr_active or c._wr_halt_code is not None:
                # heal handback (first owner: the planner command stays)
                c.prev_kappa = c._wr_last_kappa
                c._zero_since = None
                c._recovery_hold_done = False
                c._pos_hist.clear()
                c._yaw_hist.clear()
                _wedge_reset_episode(c)
                c._wr_handback = True
                c.last_behavior_path = ("WEDGE", "reacquired")
                _keys(3, 0)
                return command, False
            if (c._wr_loss_accum_s > 0.0 or c._wr_done
                    or c._wr_last_t is not None):
                # pre-attempt / post-handback episode latch: clear it.
                _wedge_reset_episode(c)
        # episode onset, dwell accumulator and spin-window tracker.
        if _rowok == 0:
            if (c._wr_last_t is None and not c._wr_done
                    and not c._wr_active and c._wr_halt_code is None):
                c._wr_last_t = now
                c._wr_rn_at_loss = c._recovery_count
                c._wr_spin_episodes = 0
                c._wr_spin_prev = (
                    c._escape_until is not None
                    and now < c._escape_until)
                if pose_ok:
                    c._wr_loss_start_pose = (x, y, float(pose_yaw))
        if c._wr_last_t is not None:
            if _rowok == 0:
                c._wr_loss_accum_s += max(now - c._wr_last_t, 0.0)
            c._wr_last_t = now
            _spin_now = (c._escape_until is not None
                         and now < c._escape_until)
            if _spin_now and not c._wr_spin_prev:
                c._wr_spin_episodes += 1
            c._wr_spin_prev = _spin_now

    # (3) terminal halt (owned (0,0), wr=2; heal handled above): the
    # reacquire_window_s timeout hands the frame back (wr=4, the code
    # stays in wra) and ends the episode without retry (_wr_done).
    if c._wr_halt_code is not None:
        _code = int(c._wr_halt_code)
        c.last_behavior_path = (
            None if _code == 5 else ("WEDGE", "halt"))
        _keys(2, _code)
        if c._wr_halt_since is None:
            c._wr_halt_since = now
        elif now - c._wr_halt_since >= s.reacquire_window_s - 1e-9:
            _wedge_reset_episode(c)
            c._wr_done = True
            c._wr_handback = True
            c.last_behavior_path = ("WEDGE", "halt_timeout")
            _keys(4, _code)
            return command, False
        return (0.0, 0.0), True

    # (4) NO_CLOUD frame (fallback seam): never triggers; a running
    # reverse is aborted with wra=5 (fail-closed: no pose trust without
    # a cloud) and handed to the halt branch above on the next frame.
    # A pre-attempt episode is released instead: the fallback stretch is
    # not dwell evidence, and the return frame must not inherit the
    # bridged interval (plan revision R1; the a/b fixtures carry zero
    # fallback frames, so the F1 pins are unaffected).
    if _no_cloud:
        if c._wr_active:
            return _halt(5)
        _wedge_reset_episode(c)
        c.last_behavior_path = None
        _keys(0, 0)
        return command, False

    # (5) active bounded reverse on the frozen own-odometry path.
    if c._wr_active:
        if c._wr_no_message:
            # stale-but-present message: the observe gap latch aborts.
            return _halt(5)
        if c._wr_odom_bad or not pose_ok:
            return _halt(4)
        if x is not None and c._wr_prev_xy is not None:
            c._wr_travel += math.hypot(x - c._wr_prev_xy[0],
                                       y - c._wr_prev_xy[1])
        if x is not None:
            c._wr_prev_xy = (x, y)
        # rear hard gate every frame (no measurement = no move).
        clearance = _rear_clearance(c, obstacles, p)
        if (obstacles.size == 0
                or (clearance - p.recovery_rear_extent_m
                    - p.recovery_rear_margin_m
                    < p.recovery_rear_min_move_m)):
            return _halt(3)
        # bounds: distance first (an exact 20 m / 40 s tie is wra=2),
        # then time.
        if c._wr_travel >= rtg.return_max_m - 1e-9:
            return _halt(2)
        if now - c._wr_start_t >= rtg.return_max_s - 1e-9:
            return _halt(1)
        # cursor on the frozen path (path end -> wra=6) and the rear
        # half-plane alignment gate (the target must lie behind the
        # heading, else wra=8).
        goal = _wedge_goal(c, x, y)
        if goal is None:
            return _halt(6)
        tx, ty = goal
        if ((tx - x) * math.cos(pose_yaw)
                + (ty - y) * math.sin(pose_yaw)) >= 0.0:
            return _halt(8)
        yaw_d = math.atan2(y - ty, x - tx)
        err = math.atan2(math.sin(yaw_d - pose_yaw),
                         math.cos(yaw_d - pose_yaw))
        w = max(-p.escape_spin_rate,
                min(p.escape_spin_rate, s.return_kp * err))
        c.last_behavior_path = ("WEDGE", "return")
        _keys(1, 0)
        return (-s.return_speed_mps, float(w)), True

    # (6) trigger gate (idle): all of Gate W on this clean frame.
    _d = c.last_debug
    _cb = _d.get("cb", 1)
    _L = _d.get("L")
    _R = _d.get("R")
    try:
        _sides_ok = (math.isfinite(float(_L))
                     and math.isfinite(float(_R))
                     and float(_L) <= s.rowok_dist_max_m + 1e-9
                     and float(_R) <= s.rowok_dist_max_m + 1e-9)
    except (TypeError, ValueError):
        _sides_ok = False
    _attempts = (c._recovery_count - c._wr_rn_at_loss
                 + c._wr_spin_episodes)
    _eligible = (
        bool(c._seg_start_done)
        and _rowok == 0
        and _cb == 0
        and pose_ok
        and not c._rt_active
        and c._rt_halt_rta is None
        and c._rt_loss_since is None
        and not c._wr_no_message
        and not c._wr_odom_bad
        and c._escape_until is None
        and c._recovery_until is None
        and c._recovery_hold_until is None
        and now >= c._recovery_cooldown_until
        and c._wr_loss_accum_s >= g.loss_min_s - 1e-9
        and not c._wr_done
        and not c._sheep_waiting
        and now >= c._sheep_cooldown_until
        and int(_d.get("shw", 0) or 0) == 0
        and int(_d.get("shc", 0) or 0) == 0
        and int(_d.get("shb", 0) or 0) == 0
        and _sides_ok
        and _attempts >= g.recovery_attempts_min
        and _wedge_chord_ok(c, x, y, now, g)
    )
    if not _eligible:
        _keys(0, 0)
        return command, False

    # -- trigger frame: path freeze from the own-odometry ring (read
    # only; never _seg_confirmed), then the first action frame's
    # fail-closed checks (trace, rear, path end, alignment) and the
    # bounded reverse (travel 0 at trigger, previous pose = trigger).
    c._wr_count += 1
    c._wr_done = True
    c._wr_active = True
    c._wr_start_t = now
    c._wr_travel = 0.0
    c._wr_prev_xy = (x, y)
    c._wr_last_kappa = c.prev_kappa
    c._wr_odom_bad = False
    c._wr_no_message = False
    c._wr_halt_code = None
    c._wr_halt_since = None
    ring = c._wr_trace
    if len(ring) < 2:
        return _halt(6)
    c._wr_path = [(float(e[0]), float(e[1])) for e in ring]
    clearance = _rear_clearance(c, obstacles, p)
    if (obstacles.size == 0
            or (clearance - p.recovery_rear_extent_m
                - p.recovery_rear_margin_m
                < p.recovery_rear_min_move_m)):
        return _halt(3)
    goal = _wedge_goal(c, x, y)
    if goal is None:
        # Every trace entry is within lost_lat_m (path end): fail
        # closed on the trigger frame itself -- no blind straight
        # reverse without a target (plan revision R1).
        return _halt(6)
    else:
        tx, ty = goal
        if ((tx - x) * math.cos(pose_yaw)
                + (ty - y) * math.sin(pose_yaw)) >= 0.0:
            return _halt(8)
        yaw_d = math.atan2(y - ty, x - tx)
        err = math.atan2(math.sin(yaw_d - pose_yaw),
                         math.cos(yaw_d - pose_yaw))
        w = max(-p.escape_spin_rate,
                min(p.escape_spin_rate, s.return_kp * err))
    c.last_behavior_path = ("WEDGE", "return")
    _keys(1, 0)
    return (-s.return_speed_mps, float(w)), True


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
        # The escape claim skips the W step below: release the wedge
        # episode so no dwell / active state survives the claim and
        # the owned frame carries the full ON telemetry (plan revision
        # R1).
        _wedge_return_release(c)
        c.last_command = command
        return command
    # Reserved position after the start-escape guard (the return switch):
    # owns the frame while returning on the own odometry trace or at a
    # terminal halt; the heal handback claims it too (first-owner rule).
    command, _rt_owned = _return_track_step(
        c, command, obstacles, now, pose_xy, pose_yaw)
    if _rt_owned or c._rt_handback:
        # The Gate C claim (or its heal handback) skips the W step
        # below: release the wedge episode so no stale chord, dwell,
        # active reverse or halt survives the claim, and write the full
        # ON telemetry on the owned frame (plan revision R1).
        _wedge_return_release(c)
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
        if (c.wedge_return_guard is not None
                and c.return_track_guard is not None
                and c.start_escape_guard is not None):
            # Wedge guard ON only: the sheep wait owns the frame (no
            # regime pair, no command).  The step only re-arms the wedge
            # state behind the first owner and preempts a running
            # reverse into the owned wra=7 halt; the sheep pair stays.
            _wedge_return_step(
                c, c.last_command, obstacles, now, pose_xy, pose_yaw)
            c.last_behavior_path = ("SHEEP_WAIT", "sheep_wait")
        return c.last_command
    c.last_debug.setdefault("shw", 0)
    # Wedge-return guard position (candidate-only switch, v0.7.1):
    # directly after the sheep wait (first owner) and before the
    # recovery regimes.  Owns the frame while reversing on the frozen
    # own-odometry path, at a bounded halt, or at the heal handback;
    # otherwise returns (command, False) and the chain is unchanged.
    # The step self-gates on the guard instance, so an OFF core (guard
    # trio incomplete) runs the bit-identical baseline with no state
    # write (plan revision R1); an owned frame never reaches this
    # call (early-owner returns above released the episode instead).
    command, _wr_owned = _wedge_return_step(
        c, command, obstacles, now, pose_xy, pose_yaw)
    if _wr_owned or c._wr_handback:
        c.last_command = command
        return command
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
