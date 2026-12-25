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
``core`` -- only stdlib and numpy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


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
                if (timed_out
                        or now - c._sheep_clear_start >= p.sheep_clear_time):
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
    means the track is lost: reverse at ``reverse_speed_mps`` for at most
    ``reverse_max_s``, then hold for ``reacquire_window_s`` waiting for a
    rowok frame back inside the lateral band (heal); when the window
    expires, halt - but the halt heals again on a rowok frame (review
    F2) and is TIME-LIMITED to one further reacquire budget: after
    ``reacquire_window_s`` of halting without rowok the frame is handed
    back (fail-open, ret=1, path "halt_timeout") so the robot never
    stays v=0 because of the guard (48-series fix).  The guard is also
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
            c._seg_halt_since = None
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "reacquired")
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
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "halt_timeout")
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
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 1
            c.last_behavior_path = ("LOST", "reacquired")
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
            else:
                c.last_debug["lost"] = 1
                c.last_debug["ret"] = 0
                c.last_behavior_path = ("LOST", "reverse")
                return (c._seg_reverse_v, 0.0), True
        if c._seg_reacquire_until is None:
            c._seg_reacquire_until = now + g.reacquire_window_s
        if now < c._seg_reacquire_until:
            # The response is bounded and in progress: the reverse has
            # ended and the robot holds for the reacquire window.  The
            # live ``lost`` flag clears; ``ret``=0 marks the in-progress
            # response (the heal frame flips it to 1, expiry to 2).
            c.last_debug["lost"] = 0
            c.last_debug["ret"] = 0
            c.last_behavior_path = ("LOST", "reacquire_hold")
            return (0.0, 0.0), True
        c._seg_halt = True
        c._seg_halt_since = now
        c._seg_lost = False
        c._seg_reverse_until = None
        c._seg_reacquire_until = None
        c.last_debug["lost"] = 0
        c.last_debug["ret"] = 2
        c.last_behavior_path = ("LOST", "halt")
        return (0.0, 0.0), True
    # Not lost: count the moving-frame lateral streak (odometry only).
    if (lat is not None and abs(command[0]) > 0.05
            and abs(lat) > g.lost_lat_m):
        c._seg_lost_streak += 1
    else:
        c._seg_lost_streak = 0
    if c._seg_lost_streak >= g.lost_streak_frames:
        c._seg_lost = True
        # Review F1: the reverse budget is the stuck-recovery stop
        # envelope - only reverse when the measured rear gap leaves
        # extent + margin + the minimum move (fail-open when clear).
        clearance = _rear_clearance(c, obstacles, p)
        c._seg_reverse_ok = ((clearance - p.recovery_rear_extent_m
                              - p.recovery_rear_margin_m)
                             >= p.recovery_rear_min_move_m)
        c._seg_reverse_v = (-g.reverse_speed_mps
                            if c._seg_reverse_ok else 0.0)
        c._seg_reverse_until = now + g.reverse_max_s
        c._seg_reacquire_until = None
        c.last_debug["lost"] = 1
        c.last_debug["ret"] = 0
        c.last_behavior_path = ("LOST", "reverse"
                                if c._seg_reverse_ok else "hold")
        return (c._seg_reverse_v, 0.0), True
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

    Called from ``ControllerCore.process()`` after the planner; sets
    ``c.last_behavior_path`` (the ``(entry, issuing)`` regime pair, or
    ``None`` on NO_CLOUD frames via :func:`_fallback`).
    """
    p = c.params
    hold_cancelled = False
    # Candidate-only lost-track response (guard switch): owns the frame
    # while reversing, holding the reacquire window, or halting, so the
    # stuck-recovery block below cannot overwrite the bounded response.
    command, _seg_owned = _start_escape_guard_step(
        c, command, obstacles, now, pose_xy, pose_yaw)
    if _seg_owned:
        return command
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
            c._zero_since = None
            c._recovery_hold_until = None
            c._recovery_hold_done = False
            if c._hold_short_enable:
                # The spin window expired: a new episode, the hold
                # anchor is stale.
                c._hold_spot = None
            c._recovery_cooldown_until = now + p.recovery_cooldown
            c._pos_hist.clear()
            c._yaw_hist.clear()
            c.prev_heading = 0.0
            c.prev_kappa = 0.0
            c.filtered_omega = 0.0
            c._omega_initialized = False
            c.last_debug["esc"] = 0
        if c._recovery_until is not None:
            if now < c._recovery_until:
                budget = _reverse_budget(c, obstacles, p)
                if budget <= 0.0:
                    # Rear lidar sees an obstacle inside the safe reverse
                    # margin: abort rather than back into it.
                    c._recovery_until = None
                    c._zero_since = None
                    c._pos_hist.clear()
                    c._yaw_hist.clear()
                    c.last_debug["rec"] = 0
                    c.last_debug["rb"] = 1
                    if _maybe_start_escape(c, obstacles, now, p):
                        c.last_command = (0.0, c._escape_omega)
                        c.last_debug["esc"] = 1
                        c.last_behavior_path = ("SPIN", "abort_ab1_spin")
                        return c.last_command
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_command = (0.0, 0.0)
                    c.last_behavior_path = ("DRIVE", "abort_ab1")
                    return c.last_command
                c._recovery_until = min(c._recovery_until, now + budget)
                c._rb_streak = 0
                c._escape_count = 0
                c.last_command = (-p.recovery_reverse_speed, 0.0)
                c.last_debug["rec"] = 1
                c.last_debug["rn"] = c._recovery_count
                c.last_behavior_path = ("REVERSE", "reverse_run")
                return c.last_command
            c._recovery_until = None
            c._recovery_cooldown_until = now + p.recovery_cooldown
            c._zero_since = None
            c._pos_hist.clear()
            c._yaw_hist.clear()
            c.prev_heading = 0.0
            c.prev_kappa = 0.0
            c.filtered_omega = 0.0
            c._omega_initialized = False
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
                    c._recovery_hold_done = False
                    c._zero_since = None
                    c.last_debug["rec"] = 0
                    c.last_debug["rhold"] = 0
                    c.last_debug["rb"] = 1
                    if _maybe_start_escape(c, obstacles, now, p):
                        c.last_command = (0.0, c._escape_omega)
                        c.last_debug["esc"] = 1
                        c.last_behavior_path = ("SPIN", "abort_ab2_spin")
                        return c.last_command
                    c._recovery_cooldown_until = now + p.recovery_cooldown
                    c.last_command = (0.0, 0.0)
                    c.last_behavior_path = ("DRIVE", "abort_ab2")
                    return c.last_command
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
                c.last_behavior_path = ("REVERSE", "reverse_start_holdend")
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
                c.last_debug["rec"] = 0
                c.last_debug["rb"] = 1
                if _maybe_start_escape(c, obstacles, now, p):
                    c.last_command = (0.0, c._escape_omega)
                    c.last_debug["esc"] = 1
                    c.last_behavior_path = ("SPIN", "abort_ab3_spin")
                    return c.last_command
                c._recovery_cooldown_until = now + p.recovery_cooldown
                c.last_command = (0.0, 0.0)
                c.last_behavior_path = ("DRIVE", "abort_ab3")
                return c.last_command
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
            c.last_behavior_path = ("REVERSE", "reverse_start_orbit")
            return c.last_command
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
                c._recovery_hold_done = False
                c.last_debug["rec"] = 0
                c.last_debug["rb"] = 1
                if _maybe_start_escape(c, obstacles, now, p):
                    c.last_command = (0.0, c._escape_omega)
                    c.last_debug["esc"] = 1
                    c.last_behavior_path = ("SPIN", "abort_ab4_spin")
                    return c.last_command
                c._recovery_cooldown_until = now + p.recovery_cooldown
                c.last_command = (0.0, 0.0)
                c.last_behavior_path = ("DRIVE", "abort_ab4")
                return c.last_command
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
            c.last_behavior_path = ("REVERSE", "reverse_start_stuck")
            return c.last_command
    c.last_debug["rec"] = 0
    if hold_cancelled:
        c.last_behavior_path = ("DRIVE", "hold_cancel")
    else:
        c.last_behavior_path = ("DRIVE", _planner_issuing(c, obstacles))
    return command
