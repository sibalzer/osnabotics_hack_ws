#!/usr/bin/env python3
"""Synthetic scenarios: the characterization cases the real captures miss.

The four recorded terrain captures never visit some recovery regimes
(spin escape, hold cancel, sheep timeout/cooldown, rear-abort streaks,
orbit detectors, empty-cloud fallback).  This tool builds small, fully
deterministic sensor scenes (flat ground + selected obstacle patches in
the BASE frame, mapped to the sensor frame with the exact mount transform)
plus odometry trajectories, feeds a FRESH controller per scenario at 10 Hz,
and pins the result in ``synthetic_reference.json`` with the same frame
record schema as the capture replay (see replay_reference_v2.py): issued
command bits, the full last_debug dict with key order and per-value
encoding, the regime pair, and per-scenario key-frame expectations.

Usage (plain python3 + numpy, no ROS, no Gazebo):

    # check (default): replay everything on the pinned 6ac3f0a core and
    # demand record-exact equality with the committed reference:
    python3 test/characterization/synthetic_scenarios.py

    # check the LIVE worktree core (Part-B refactor validation; the regime
    # pairs are read from the last_behavior_path hook):
    python3 test/characterization/synthetic_scenarios.py --live

    # regenerate the reference (explicit only; double replay self-check):
    python3 test/characterization/synthetic_scenarios.py --write-reference

No ground truth is used: the scenes are plain clouds, the odometry is a
plain trajectory, and the node's literal path_distance rule (planar step
added only when step < 1.0) is mirrored verbatim from replay_v2.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import types
import unittest
from pathlib import Path

import numpy as np  # noqa: E402  (v1 set the single-thread env first)

_HERE = Path(__file__).resolve().parent


def _import_sib(name: str):
    mod_name = "acorn_char_syn_" + name
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name,
                                                  _HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_V2 = _import_sib("replay_reference_v2")   # record_frame, mirrors, encoding
_V1 = _V2._V1                             # pinned core, loader, config

REFERENCE = _HERE / "synthetic_reference.json"
_SCHEMA = 2
DT = 0.1                                    # 10 Hz synthetic clock

_MOUNT_CACHE = {}


def _mount_and_core(core):
    mount, params = _V2._V1.extract_node_config(core)
    return mount, params


def _sensor(base_pts: np.ndarray, mount) -> np.ndarray:
    """Base-frame points -> sensor frame (exact inverse of the transform)."""
    if base_pts.size == 0:
        return base_pts.astype(np.float64).reshape(-1, 3)
    R = _V1._CORE.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    return (base_pts - np.array([mount.x, mount.y, mount.z])) @ R


# ---------------------------------------------------------------------------
# Cloud builders (base frame; z is height above the flat ground at z = 0)
# ---------------------------------------------------------------------------

def ground_cloud(x_max=9.0, y_max=7.0, step=0.4) -> np.ndarray:
    """Flat ground grid: the plane fit lands on z = 0 to ~1e-16."""
    xs = np.arange(-x_max, x_max + 1e-9, step)
    ys = np.arange(-y_max, y_max + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(),
                            np.zeros_like(gx.ravel())))


def wall_cloud(x0=0.8, x1=12.0, y_max=8.0, step=0.4,
               zs=(0.5, 1.5)) -> np.ndarray:
    """Dense wall ahead: nearest return at x = x0 (planner stops: free < 0.9)."""
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(-y_max, y_max + 1e-9, step)
    wx, wy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in zs:
        pts.append(np.column_stack(
            (wx.ravel(), wy.ravel(), np.full(wx.size, z))))
    return np.concatenate(pts)


def sheep_cloud() -> np.ndarray:
    """A crossing sheep: box centred at (2.975, 0), spans 0.325 x / 0.525 y,
    heights 0.62/0.72/0.82 (plain z - plane on the flat synthetic ground).
    Passes every cluster gate: n=630, cells=16, xspan=0.65, yspan=1.05,
    aspect 1.05 >= 1.55 * 0.65, cy = 0 <= trigger_y."""
    xs = np.arange(2.975 - 0.325, 2.975 + 0.325 + 1e-9, 0.05)
    ys = np.arange(-0.525, 0.525 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def post_cloud(cx, cy, step=0.3,
               zs=(0.6, 1.0, 1.4)) -> np.ndarray:
    """Small square obstacle patch (3x3 grid) centred at (cx, cy)."""
    offs = np.array([-step, 0.0, step])
    px = cx + offs
    py = cy + offs
    ox, oy = np.meshgrid(px, py, indexing="ij")
    pts = []
    for z in zs:
        pts.append(np.column_stack(
            (ox.ravel(), oy.ravel(), np.full(ox.size, z))))
    return np.concatenate(pts)


def rear_post_cloud() -> np.ndarray:
    """Single return behind the robot: rear clearance = 0.5 -> reverse budget
    0.5 - 0.29 - 0.15 = 0.06 < 0.15 -> every reverse start aborts (AB)."""
    return np.array([[-0.5, 0.0, 1.0]])


def _empty() -> np.ndarray:
    return np.empty((0, 3), dtype=np.float64)


def _nan_cloud() -> np.ndarray:
    """Non-empty but all-NaN cloud: the finite filter yields zero robot
    points -> the same fallback path, with empty=0 (not an empty input)."""
    return np.full((4, 3), np.nan)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------
# Each scenario: n_frames (t = i * 0.1 s), initial path_distance, a pose
# trajectory pose_fn(t) -> (x, y, yaw) (the odom the harness feeds), a cloud
# function cloud_fn(t) -> base-frame points, and the key-frame expectations.
#
# pose_fn may be discontinuous in VELOCITY (the trajectory is the odometry
# the robot "did"); per-frame planar steps stay < 1.0 so the node's literal
# path_distance rule keeps accumulating.

def _at(t: float, a: int, b: int) -> bool:
    """Frame-index range test (robust to i*0.1 float representation)."""
    return a <= int(round(t / DT)) <= b


S1 = dict(
    name="S1_sheep_latch_release",
    n_frames=40,
    pd0=90.0,
    # The robot drives the whole time (a stationary pose with a 3 m/s
    # planner command would false-trigger the 3 s chord orbit test right
    # after the release); the sheep cloud is static in the robot frame.
    pose_fn=lambda t: (3.0 * t, 0.0, 0.0),
    cloud_fn=lambda t: (ground_cloud() if t > 2.0
                        else np.vstack((ground_cloud(), sheep_cloud()))),
    expectations=[
        # frame 0: sheep in the lane -> it IS an obstacle (free 2.65 m,
        # 0.9 < free < 3.5 -> v = 2.02) but the latch needs 2 streak
        # frames (no single-frame tier-2 path exists in the final code --
        # tier 1 only):
        (0, ("DRIVE", "planner_drive")),
        # frame 1: streak 2 -> latch (shsw 1), wait
        (1, ("SHEEP_WAIT", "sheep_wait")),
        # sheep out of the cloud from t > 2.0; min_hold = 0 so the clear
        # timer starts at frame 21 (first non-blocking frame).  The
        # release tail is the conservative 2.5 s one: the last two
        # blocking sightings are both |cy| = 0 (dead centre, no growing
        # trend).  Plus the free gate which IS open here (corridor clear
        # -> free 10 m) the release would land at t = 4.6 s (frame 46),
        # OUTSIDE the 40-frame capture -- the wait persists to frame 39:
        (26, ("SHEEP_WAIT", "sheep_wait")),
        (39, ("SHEEP_WAIT", "sheep_wait")),
    ],
    debug={1: {"shw": 1, "shsw": 1}, 39: {"shw": 1, "shsw": 1}},
    absent_keys=("rc", "esc", "escx", "rn", "rhold", "rb", "roy"),
    must_not_entries=("REVERSE", "HOLD", "SPIN"),
)

S2 = dict(
    name="S2_sheep_timeout_cooldown",
    n_frames=300,
    pd0=90.0,
    # Moving pose from t=0: a stationary robot with a forward demand would
    # false-trigger the chord orbit test right after the timeout release.
    pose_fn=lambda t: (3.0 * t, 0.0, 0.0),
    cloud_fn=lambda t: np.vstack((ground_cloud(), sheep_cloud())),
    expectations=[
        # frame 0: in-band, streak 1 (no single-frame tier-2 path exists
        # in the final code; the wait starts at the tier-1 confirm):
        (0, ("DRIVE", "planner_drive")),
        # frame 1: streak 2 -> latch, wait starts at t = 0.1
        (1, ("SHEEP_WAIT", "sheep_wait")),
        # blocking the whole time; timeout at waited = 15.0 -> frame 151
        (150, ("SHEEP_WAIT", "sheep_wait")),
        # frame 151: timeout release + 8 s trigger cooldown (until 23.1)
        (151, ("DRIVE", "planner_drive")),
        # frame 231 (t=23.1): cooldown elapsed, streak 1
        (231, ("DRIVE", "planner_drive")),
        # frame 232 (t=23.2): streak 2 -> re-latch, noticed count 2
        (232, ("SHEEP_WAIT", "sheep_wait")),
        (299, ("SHEEP_WAIT", "sheep_wait")),
    ],
    debug={151: {"shc": 1}, 231: {"shsw": 1}, 232: {"shsw": 2}},
    absent_keys=("rc", "esc", "escx", "rn", "rhold", "rb", "roy"),
    must_not_entries=("REVERSE", "HOLD", "SPIN"),
)

S3 = dict(
    name="S3_hold_end_long",
    n_frames=150,
    pd0=150.0,
    pose_fn=lambda t: (0.0, 0.0, 0.0),
    cloud_fn=lambda t: np.vstack((ground_cloud(), wall_cloud())),
    expectations=[
        (0, ("DRIVE", "planner_stop")),
        # stuck needs 1.2 s of planner-stop (zs from frame 0) -> frame 12
        (12, ("HOLD", "hold_start")),
        (13, ("HOLD", "hold")),
        # 9 s hold (pd >= 100): 1.2 + 9.0 = 10.2, so hold ends at frame 102
        (101, ("HOLD", "hold")),
        (102, ("REVERSE", "reverse_start_holdend")),
        (103, ("REVERSE", "reverse_run")),
        # reverse window 10.2 + 1.4 = 11.6
        (115, ("REVERSE", "reverse_run")),
        (116, ("DRIVE", "planner_stop")),
        # post-hold stuck limit is 0.35 s, but the 0.5 s cooldown set at
        # the expiry gates it (float comparison: gated at 12.0, opens at
        # 12.1) -> second reverse at frame 121
        (120, ("DRIVE", "planner_stop")),
        (121, ("REVERSE", "reverse_start_stuck")),
        (135, ("REVERSE", "reverse_run")),
        # second expiry at 13.6, cooldown to 14.1, third reverse at 14.1
        (136, ("DRIVE", "planner_stop")),
        (141, ("REVERSE", "reverse_start_stuck")),
        (149, ("REVERSE", "reverse_run")),
    ],
    # pd >= 100 -> the 9 s hold; the 0.35 s post-hold stuck limit and the
    # 0.5 s cooldown interleave into the reverse cycle above.
    debug={102: {"rn": 1}, 121: {"rn": 2}, 141: {"rn": 3}},
    absent_keys=("rc",),
    must_not_entries=("SHEEP_WAIT", "SPIN"),
)

S4 = dict(
    name="S4_hold_end_early_start_fence",
    n_frames=60,
    pd0=50.0,
    pose_fn=lambda t: (0.0, 0.0, 0.0),
    cloud_fn=lambda t: np.vstack((ground_cloud(), wall_cloud())),
    expectations=[
        (0, ("DRIVE", "planner_stop")),
        (12, ("HOLD", "hold_start")),
        (13, ("HOLD", "hold")),
        # 1.5 s early hold (pd < 100): 1.2 + 1.5 = 2.7
        (26, ("HOLD", "hold")),
        (27, ("REVERSE", "reverse_start_holdend")),
        (28, ("REVERSE", "reverse_run")),
        # reverse window 2.7 + 1.4 = 4.1
        (40, ("REVERSE", "reverse_run")),
        (41, ("DRIVE", "planner_stop")),
        # 0.35 s post-hold stuck limit (stuck at 4.45) but the 0.5 s
        # cooldown from the expiry (4.6) gates it -> frame 46
        (45, ("DRIVE", "planner_stop")),
        (46, ("REVERSE", "reverse_start_stuck")),
        (47, ("REVERSE", "reverse_run")),
        (59, ("REVERSE", "reverse_run")),
    ],
    # pd < 100 -> the 1.5 s early hold; second reverse (rn=2) starts at
    # t=4.6 with window to 6.0 (the scenario ends mid-reverse at 5.9).
    debug={27: {"rn": 1}, 46: {"rn": 2}},
    absent_keys=("rc",),
    must_not_entries=("SHEEP_WAIT", "SPIN"),
)

S5 = dict(
    name="S5_rear_abort_streak_spin",
    n_frames=110,
    pd0=50.0,
    pose_fn=lambda t: (0.0, 0.0, 0.0),
    cloud_fn=lambda t: np.vstack((ground_cloud(), wall_cloud(),
                                  rear_post_cloud())),
    expectations=[
        (0, ("DRIVE", "planner_stop")),
        (12, ("HOLD", "hold_start")),
        # early hold (pd < 100): 1.2 + 1.5 = 2.7; budget 0.0 (rear post,
        # clearance 0.5 -> allowed 0.06 < 0.15) -> AB2, streak 1 < 2
        (27, ("DRIVE", "abort_ab2")),
        # zs set at frame 28 (t = 2.8000000000000002665 as i*0.1 float):
        # 4.0 - 2.8000000000000002665 < 1.2, so stuck opens one frame late
        (40, ("DRIVE", "planner_stop")),
        (41, ("HOLD", "hold_start")),
        (42, ("HOLD", "hold")),
        # second hold end (t=5.6): streak 2 -> escape spin (+1.6 rad/s,
        # escape_count 0; wall symmetric in y -> left == right clearance)
        (55, ("HOLD", "hold")),
        (56, ("SPIN", "abort_ab2_spin")),
        (57, ("SPIN", "spin_hold")),
        (63, ("SPIN", "spin_hold")),
        # spin window 5.6 + 0.8 = 6.4: expiry clears, plain planner_stop
        # (the wall is still there, so v_plan = 0 and the planner stops)
        (64, ("DRIVE", "planner_stop")),
        # zs=6.4, stuck at 7.6, cooldown was 6.9 -> hold again
        (75, ("DRIVE", "planner_stop")),
        (76, ("HOLD", "hold_start")),
        (91, ("HOLD", "hold")),
        # third hold end (t=9.2): streak back at 1 -> plain AB2
        (92, ("DRIVE", "abort_ab2")),
        (93, ("DRIVE", "planner_stop")),
        (105, ("DRIVE", "planner_stop")),
        # zs=9.3, stuck at 10.6, cooldown was 9.7
        (106, ("HOLD", "hold_start")),
        (109, ("HOLD", "hold")),
    ],
    # The rear post makes every reverse unsafe (budget 0.06 < 0.15 -> 0.0):
    # hold-end aborts (AB2) instead of reverses. The first abort only bumps
    # the streak (1 < 2); the second (frame 56) starts the bounded spin.
    # The spin expires at t=6.4 (plain planner_stop), the streak was reset,
    # so the next abort (frame 92) is plain AB2 again.
    debug={
        27: {"rb": 1, "rc": 0.5, "rhold": 0},
        56: {"esc": 1, "rb": 1, "rc": 0.5},
        64: {"esc": 0},
        92: {"rb": 1, "rc": 0.5, "rhold": 0},
    },
    cmd_bits={56: (0.0, 1.6), 57: (0.0, 1.6)},
    must_not_entries=("REVERSE", "SHEEP_WAIT"),
)

S6 = dict(
    name="S6_spin_cancel_via_gap",
    n_frames=80,
    pd0=50.0,
    pose_fn=lambda t: ((0.0, 0.0, 0.0) if t <= 5.5
                      else (3.0 * (t - 5.5), 0.0, 0.0)),
    # Wall stays until t = 5.8 (so the spin can START at frame 56), then
    # vanishes while the spin window is still active.
    cloud_fn=lambda t: (np.vstack((ground_cloud(), rear_post_cloud()))
                        if t >= 5.8
                        else np.vstack((ground_cloud(), wall_cloud(),
                                        rear_post_cloud()))),
    expectations=[
        (0, ("DRIVE", "planner_stop")),
        (12, ("HOLD", "hold_start")),
        (27, ("DRIVE", "abort_ab2")),
        (40, ("DRIVE", "planner_stop")),
        (41, ("HOLD", "hold_start")),
        (55, ("HOLD", "hold")),
        # second hold end (t=5.6): streak 2 -> escape spin
        (56, ("SPIN", "abort_ab2_spin")),
        (57, ("SPIN", "spin_hold")),
        # the wall vanishes at t >= 5.8: the next spin frame sees the
        # forward gap (v_plan = 3.0) and CANCELS the spin, handing the
        # planner command back (escx=1)
        (58, ("DRIVE", "spin_cancel")),
        (59, ("DRIVE", "planner_drive")),
        # frames 59-60 run the 3 s chord test on the just-ended stationary
        # tail (chord <= 1.3 m) but the 0.5 s cooldown set by the cancel
        # gates any reverse -> plain planner_drive; from frame 61 the
        # chord (1.5 m) leaves the band entirely
        (60, ("DRIVE", "planner_drive")),
        (61, ("DRIVE", "planner_drive")),
        (79, ("DRIVE", "planner_drive")),
    ],
    # As S5 until frame 56 (spin starts at t=5.6, window to 6.4). The wall
    # vanishes at t=5.8: the spin is cancelled at frame 58 with the planner
    # command handed back; the pose then moves (3 m/s) so no orbit follows.
    debug={
        56: {"esc": 1, "rb": 1, "rc": 0.5},
        58: {"escx": 1, "esc": 0},
    },
    cmd_bits={56: (0.0, 1.6), 57: (0.0, 1.6)},
    # no REVERSE ever issues (the rear post keeps the budget at 0.0 and the
    # chord-orbit frames 59-60 are cooldown-gated)
    must_not_entries=("REVERSE", "SHEEP_WAIT"),
)

S7 = dict(
    name="S7_orbit_stuck_chord",
    n_frames=120,
    pd0=50.0,
    pose_fn=lambda t: ((0.8 * math.sin(0.43 * t),
                        -0.8 + 0.8 * math.cos(0.43 * t),
                        -0.43 * t)),
    cloud_fn=lambda t: np.vstack((ground_cloud(),
                                  post_cloud(2.0, 1.5))),
    expectations=[
        (0, ("DRIVE", "planner_drive")),
        # frame 28: window 2.8 s < 2.85 s -> no trigger yet
        (28, ("DRIVE", "planner_drive")),
        # frame 29 (t=2.9): t0=0, window 2.9 s, chord 0.93 m <= 1.3 m,
        # planner demanding 1.37 m/s -> chord orbit reverse (rn=1)
        (29, ("REVERSE", "reverse_start_orbit")),
        (30, ("REVERSE", "reverse_run")),
        (43, ("REVERSE", "reverse_run")),
        # reverse window 2.9 + 1.4 = 4.3 (float: expires at frame 44); the
        # cleared history restarts the 3 s window, second trigger at 7.3
        (44, ("DRIVE", "planner_drive")),
        (72, ("DRIVE", "planner_drive")),
        (73, ("REVERSE", "reverse_start_orbit")),
        (86, ("REVERSE", "reverse_run")),
        # third cycle: expiry 8.7, trigger at t=11.6 (rn=3)
        (87, ("DRIVE", "planner_drive")),
        (115, ("DRIVE", "planner_drive")),
        (116, ("REVERSE", "reverse_start_orbit")),
        (119, ("REVERSE", "reverse_run")),
    ],
    # Circles a post at radius 0.8 m / 0.43 rad/s: the 3 s chord stays
    # <= 1.3 m while the planner keeps demanding forward motion -> the CHORD
    # orbit test fires. The multi-scale YAW test never fires (radius 0.8 m
    # below the 1.2-4.0 m band, speed 0.34 m/s below the 0.5 m/s floor) ->
    # "roy" must never appear.
    debug={29: {"rn": 1}, 73: {"rn": 2}, 116: {"rn": 3}},
    absent_keys=("roy", "rc"),
    must_not_entries=("HOLD", "SPIN", "SHEEP_WAIT"),
)

S8 = dict(
    name="S8_orbit_yaw_multiscale",
    n_frames=140,
    pd0=50.0,
    pose_fn=lambda t: ((2.0 * math.sin(0.45 * t),
                        -2.0 + 2.0 * math.cos(0.45 * t),
                        -0.45 * t)),
    cloud_fn=lambda t: np.vstack((ground_cloud(),
                                  post_cloud(2.0, 1.5))),
    expectations=[
        (0, ("DRIVE", "planner_drive")),
        (58, ("DRIVE", "planner_drive")),
        # frame 58: yaw window span 5.8 s < 5.85 s -> no trigger yet
        # frame 59 (t=5.9): span 5.9 s, 2.655 rad sweep, radius ~2.0 m,
        # chord matches the arc -> yaw orbit reverse (rn=1, roy=1)
        (59, ("REVERSE", "reverse_start_orbit")),
        (60, ("REVERSE", "reverse_run")),
        # reverse window 5.9 + 1.4 = 7.3; the cleared yaw window refills
        # (frame 131: span 5.8 s < 5.85 s), second trigger at t=13.2 (rn=2)
        (73, ("DRIVE", "planner_drive")),
        (131, ("DRIVE", "planner_drive")),
        (132, ("REVERSE", "reverse_start_orbit")),
        (139, ("REVERSE", "reverse_run")),
    ],
    # Circles a post at radius 2.0 m / 0.45 rad/s: the 3 s chord (2.5 m)
    # exceeds the 1.3 m band, so only the multi-scale YAW test can fire.
    debug={59: {"rn": 1, "roy": 1}, 132: {"rn": 2}},
    absent_keys=("rc",),
    must_not_entries=("HOLD", "SPIN", "SHEEP_WAIT"),
)

S9 = dict(
    name="S9_empty_cloud_fallback",
    n_frames=23,
    pd0=0.0,
    pose_fn=lambda t: (0.0, 0.0, 0.0),
    cloud_fn=lambda t: (_empty() if (_at(t, 1, 5) or _at(t, 10, 15))
                        else _nan_cloud() if _at(t, 20, 21)
                        else ground_cloud()),
    expectations=[
        (0, ("DRIVE", "planner_open")),
        (1, None),
        (5, None),
        (6, ("DRIVE", "planner_open")),
        (10, None),
        (15, None),
        (16, ("DRIVE", "planner_open")),
        (20, None),
        (21, None),
        (22, ("DRIVE", "planner_open")),
    ],
    # Empty input clouds (frames 1-5, 10-15) and an all-NaN cloud (frames
    # 20-21: finite filter -> zero robot points) both take the fallback
    # path: (0,0), last_debug NOT rebound (the previous dict stays), regime
    # null.  Note the distinction empty=1 vs empty=0 for the two cases.
    flags={1: {"empty": 1}, 20: {"empty": 0}, 21: {"empty": 0}},
    must_not_entries=("SHEEP_WAIT", "REVERSE", "HOLD", "SPIN"),
)

S10 = dict(
    name="S10_hold_cancel_via_gap",
    n_frames=40,
    pd0=50.0,
    # Moving pose from t=0: a stationary robot with a 3 m/s planner command
    # would false-trigger the 3 s chord orbit test right after the cancel.
    pose_fn=lambda t: (3.0 * t, 0.0, 0.0),
    cloud_fn=lambda t: (ground_cloud() if t >= 2.5
                        else np.vstack((ground_cloud(), wall_cloud()))),
    expectations=[
        (0, ("DRIVE", "planner_stop")),
        # stuck at t=1.2 -> hold_start; 1.5 s early hold (pd < 100) to 2.7
        (12, ("HOLD", "hold_start")),
        (13, ("HOLD", "hold")),
        (24, ("HOLD", "hold")),
        # the wall vanishes at t=2.5: the hold branch sees a forward gap
        # (planner (3.0, 0.0)) and CANCELS the hold (no return -- the frame
        # hands the planner command back and is named for the cancel)
        (25, ("DRIVE", "hold_cancel")),
        (26, ("DRIVE", "planner_open")),
        (39, ("DRIVE", "planner_open")),
    ],
    debug={},
    cmd_bits={25: (3.0, 0.0)},
    must_not_entries=("REVERSE", "SPIN", "SHEEP_WAIT"),
)

SCENARIOS = (S1, S2, S3, S4, S5, S6, S7, S8, S9, S10)


# ---------------------------------------------------------------------------
# Value decoding (inverse of v2's encode_value) + expectation verification
# ---------------------------------------------------------------------------

def _decode_value(enc):
    tag = enc[0]
    if tag == "i":
        return enc[1]
    if tag == "f":
        return float.fromhex(enc[1])
    if tag == "s":
        return enc[1]
    if tag == "b":
        return enc[1]
    if tag == "n":
        return None
    raise ValueError("unknown encoding: %r" % (enc,))


def _debug_map(rec) -> dict:
    return {k: _decode_value(enc) for k, enc in rec["debug"]}


def _bits_ok(got, want) -> bool:
    """Equality with float-bit semantics (both plain floats)."""
    if isinstance(want, float) and isinstance(got, float):
        return got.hex() == want.hex()
    return got == want


def verify_scenario(scen, records, say) -> list:
    """Check the key-frame expectations against one scenario's records.

    Returns a list of problem lines (empty when all hold).  The
    expectations are DESIGN PREDICTIONS; when the pinned core violates one
    the scenario table must be reconciled with the actual (pinned) code
    before the reference is written -- the reference pins what the old
    code does, and the expectations document WHY it does it.
    """
    problems = []
    for i, pair in scen.get("expectations", ()):
        want = None if pair is None else list(pair)
        got = records[i]["regime"]
        if (want is None and got is not None) or (
                want is not None and (got is None or list(got) != want)):
            problems.append("  %s frame %d: regime %r != expected %r"
                            % (scen["name"], i, got, pair))
    for i, kv in scen.get("debug", {}).items():
        d = _debug_map(records[i])
        for key, val in kv.items():
            if key not in d:
                problems.append("  %s frame %d: debug key %r absent (want %r)"
                                % (scen["name"], i, key, val))
            elif not _bits_ok(d[key], val):
                problems.append("  %s frame %d: debug %s = %r (want %r)"
                                % (scen["name"], i, key, d[key], val))
    for i, (v, w) in scen.get("cmd_bits", {}).items():
        got = records[i]["cmd"]
        if got != [v.hex(), w.hex()]:
            problems.append("  %s frame %d: cmd %r != expected (%s, %s)"
                            % (scen["name"], i, got, v.hex(), w.hex()))
    for i, flags in scen.get("flags", {}).items():
        for key, val in flags.items():
            if records[i].get(key) != val:
                problems.append("  %s frame %d: flag %s = %r (want %r)"
                                % (scen["name"], i, key,
                                   records[i].get(key), val))
    for key in scen.get("absent_keys", ()):
        for i, rec in enumerate(records):
            if any(k == key for k, _ in rec["debug"]):
                problems.append("  %s frame %d: debug key %r must never appear"
                                % (scen["name"], i, key))
                break
    for entry in scen.get("must_not_entries", ()):
        for i, rec in enumerate(records):
            r = rec["regime"]
            if r is not None and r[0] == entry:
                problems.append("  %s frame %d: entry %r must never appear"
                                % (scen["name"], i, entry))
                break
    for line in problems:
        say(line, flush=True)
    return problems


# ---------------------------------------------------------------------------
# One scenario replay (fresh controller, 10 Hz, node-literal path_distance)
# ---------------------------------------------------------------------------

def run_scenario(core, mount, params, scen, say, want_hook: bool):
    """Replay one scenario.  Returns records, or None on mirror failure."""
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)
    path_distance = float(scen["pd0"])
    last_odom = None
    records = []
    for i in range(scen["n_frames"]):
        t = i * DT
        xyz = _sensor(np.asarray(scen["cloud_fn"](t), dtype=np.float64),
                      mount)
        odom = np.asarray(scen["pose_fn"](t), dtype=np.float64)
        if np.isfinite(odom).all():
            if last_odom is not None:
                step = math.hypot(odom[0] - last_odom[0],
                                 odom[1] - last_odom[1])
                if step < 1.0:
                    path_distance += step   # node's literal rule
            last_odom = (float(odom[0]), float(odom[1]))
            pose = odom
        fr = {"t": t, "xyz": xyz, "odom": odom}
        rec, ok, problems = _V2.record_frame(
            core, ctrl, fr, scen["name"], i, t, pose, path_distance,
            say, want_hook)
        for line in problems:
            say(line, flush=True)
        if not ok:
            return None
        records.append(rec)
    return records


def _all_scenarios(core, mount, params, say, want_hook: bool):
    """Replay every scenario; returns {name: records} or None."""
    out = {}
    for scen in SCENARIOS:
        recs = run_scenario(core, mount, params, scen, say, want_hook)
        if recs is None:
            return None
        out[scen["name"]] = recs
    return out


def _scenarios_meta() -> dict:
    return {s["name"]: {"n_frames": s["n_frames"],
                        "pd0": float(s["pd0"]).hex()}
            for s in SCENARIOS}


# ---------------------------------------------------------------------------
# Reference write / check
# ---------------------------------------------------------------------------

def run_write(say=print) -> int:
    """Explicit reference regeneration (--write-reference only).

    Double replay of the PINNED 6ac3f0a core must be record-identical AND
    every scenario's key-frame expectations must hold, before anything is
    written.
    """
    core = _V1._CORE
    mount, params = _V1.extract_node_config(core)
    say("synthetic scenarios: WRITE (pinned 6ac3f0a core)")
    say("  threads : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _V1._THREAD_ENV))
    t0 = time.perf_counter()
    recs_a = _all_scenarios(core, mount, params, say, want_hook=False)
    wall_a = time.perf_counter() - t0
    if recs_a is None:
        return 2
    problems = []
    for scen in SCENARIOS:
        problems += verify_scenario(scen, recs_a[scen["name"]], say)
    if problems:
        say("FAIL: %d expectation(s) violated against the pinned core -- "
            "reconcile the scenario table before writing." % len(problems))
        return 2
    say("  replaying again for the intra-process determinism self-check ...")
    t1 = time.perf_counter()
    recs_b = _all_scenarios(core, mount, params, say, want_hook=False)
    wall_b = time.perf_counter() - t1
    if recs_b is None:
        return 2
    if recs_a != recs_b:
        say("FAIL: the two replays diverged -- the environment is not "
            "deterministic; do NOT write the reference.")
        return 2
    gen = _V2._generated_block()
    gen["tool"] = "test/characterization/synthetic_scenarios.py"
    ref = {
        "schema": _SCHEMA,
        "generated": gen,
        "controller": _V1._controller_block(mount, params),
        "scenarios": _scenarios_meta(),
        "n_frames": sum(len(v) for v in recs_a.values()),
        "frames": recs_a,
    }
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n")
    n = ref["n_frames"]
    say("  %d frames in %d scenarios, replay A %.1f s, replay B %.1f s, "
        "self-check: record-identical, expectations hold"
        % (n, len(SCENARIOS), wall_a, wall_b))
    say("  wrote %s (%.1f KB)" % (REFERENCE,
                                  REFERENCE.stat().st_size / 1024.0))
    return 0


def run_check(say=print, live: bool = False) -> tuple:
    """Check: replay everything and demand record-exact equality.

    Pinned mode (default): 6ac3f0a harness core, regime pairs from the
    mirror.  Live mode (--live): worktree core, regime pairs read from
    the last_behavior_path hook (the Part-B refactor proof).
    """
    lines = []

    def say2(s, **_kw) -> None:
        lines.append(s)
        say(s, flush=True)

    if live:
        core = _V2._load_live_core()
        mount, params = _V2._extract_live_config(core)
        probe = core.ControllerCore(mount, params)
        if not hasattr(probe, "last_behavior_path"):
            say2("FAIL: the live core has no last_behavior_path hook -- "
                 "live mode only validates the Part-B refactor.  (If the "
                 "refactor is not in place yet, run without --live.)")
            return False, "\n".join(lines)
        want_hook = True
        core_desc = "live worktree core"
    else:
        core = _V1._CORE
        mount, params = _V1.extract_node_config(core)
        want_hook = False
        core_desc = "pinned 6ac3f0a harness core"
    say2("synthetic scenarios: CHECK (%s)" % core_desc)
    say2("  threads : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _V1._THREAD_ENV))
    if not REFERENCE.is_file():
        say2("FAIL: reference missing: %s" % REFERENCE)
        say2("  generate it explicitly with:")
        say2("  python3 %s --write-reference" % (_HERE / "synthetic_scenarios.py"))
        return False, "\n".join(lines)
    ref = json.loads(REFERENCE.read_text())
    if ref.get("schema") != _SCHEMA:
        say2("FAIL: reference schema %r != %d"
             % (ref.get("schema"), _SCHEMA))
        return False, "\n".join(lines)
    meta = ref.get("scenarios", {})
    if meta != _scenarios_meta():
        say2("FAIL: scenario set changed (n_frames/pd0 differ) -> "
             "regenerate with --write-reference")
        return False, "\n".join(lines)
    if ref.get("controller") != _V1._controller_block(mount, params):
        say2("FAIL: ControllerParams/LidarMount differ from the reference "
             "(scripts/racer.py defaults changed?) -> regenerate with "
             "--write-reference")
        return False, "\n".join(lines)
    t0 = time.perf_counter()
    recs = _all_scenarios(core, mount, params, say2, want_hook)
    wall = time.perf_counter() - t0
    if recs is None:
        say2("FAIL: per-frame mirror assertion failed (see above)")
        return False, "\n".join(lines)
    mismatches = []
    ref_frames = ref.get("frames", {})
    n_checked = 0
    for scen in SCENARIOS:
        name = scen["name"]
        got, want_frames = recs[name], ref_frames.get(name, [])
        if len(got) != len(want_frames):
            mismatches.append("    %s: frame count %d != %d"
                              % (name, len(got), len(want_frames)))
            continue
        for i, (rec, refrec) in enumerate(zip(got, want_frames)):
            _V2._check_one(i, rec, refrec, live, mismatches)
            n_checked += 1
    say2("  %d frames in %d scenarios replayed in %.1f s (reference: %s)"
         % (n_checked, len(SCENARIOS), wall, ref.get("n_frames")))
    if ref.get("n_frames") != n_checked:
        mismatches.append("    total frames %d != reference %r"
                         % (n_checked, ref.get("n_frames")))
    if mismatches:
        say2("  first divergences:")
        say2("\n".join(mismatches[:10]) or "    (none listed)")
        return False, ("\n".join(lines) + "\nFAIL: %d divergences"
                       % len(mismatches))
    say2("PASS: %d/%d scenario frames bit-exact vs %s"
         % (n_checked, ref.get("n_frames"), REFERENCE))
    return True, "\n".join(lines)


class SyntheticScenarioTests(unittest.TestCase):
    """Tooling hook (``python3 -m unittest``); direct invocation is main()."""

    def test_scenarios_bit_exact(self):
        ok, report = run_check()
        self.assertTrue(ok, report)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--write-reference" in argv:
        return run_write()
    ok, _report = run_check(live="--live" in argv)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
