#!/usr/bin/env python3
"""v0.7.1 FIX2 motion- and entry-gate contract (RED on 73ba0d3).

Pre-registered safety tests A1 + B1..B3 of the v0.7.1 FIX2 plan
(fail-closed motion/entry/novelty rest gate), pinned as a RED commit
on the rest-match base: on 73ba0d3 the scene tests below must fail
(A1's base re-latches 0.1-6.0 s AFTER the registered latency budget
with no sticky taint recorded; the base rest gate rest-matches a
second body on the anchor footprint; and the 0.50 count edge flips
under dropout), and the unit tests must fail on the missing sticky
taint monitor API.  After the Fix2 implementation (rolling common-
point motion with the 0.05 m budget, entry/absence-gap taint, growth
persistence, count margin ~0.30 replacing the 0.50 exact edge,
re-hold fraction ~0.55 on pose/yaw shift only, novelty upper bound)
these pins turn GREEN.  Telemetry (ON-only debug keys) is NOT part
of this file.

Scenes (closed 10 Hz loop, pose integrated from the ISSUED command,
clouds in world coordinates; deterministic per-frame jitter:
independent Gaussian 1 cm per point per axis plus 3 % point dropout,
seeded by frame index and seed index -- the measured-lidar noise
floor; a fully deterministic cloud would keep 1e-6 identity checks
artificially alive):

    A1  anchor sheep (measured shape 0.28 x 1.16 m) at the lane
        centre, static until the 8 s trigger cooldown ends, then
        walking +y at 0.02 / 0.05 / 0.10 / 0.28 m/s; the robot is
        free (recovery OFF, it creeps when not held).  Contract:
        no ``shsx`` after t_move + L(v) with L = 4.0/2.0/1.5/0.9 s
        (the registered worst-case detection latency), the wait
        latches within that deadline, the hold is the halved 7.5 s,
        every post-motion waiting frame keeps gap > 0.20 m and zero
        SAT contact, and the sticky taint is recorded, never False
        between the latency deadline and the next timeout re-anchor,
        and True at the end of the capture.  Fail-closed unit leg:
        a frame with missing pose, or fewer than the minimum-common
        point count, must taint (never "static").
    B1  persistent lane-blocking box look-alike (0.57 x 1.16 m) that
        timed out, plus a second sheep on the same grid entering the
        anchor; robot pose PINNED at the origin (no approach
        clipping; the world-point counts stay stable):
        a) exact overlap (merged cluster ~864 vs ref ~576), 200
           dropout seeds: 0/200 false rest-matches (no ``shsx``
           after entry), the wait latches within 0.6 s of entry.
        c) dropout edge (the box vanishes at the timeout release,
           the sheep alone ~288 vs ref ~576, ratio ~0.5 +/- 3 %),
           200 seeds: the 0.50 exact edge must no longer flip the
           decision seed-by-seed.
        d) overlapping x-offsets +/-0.2 m (the merged component
           survives the x-span gate), 12 seeds each.
        e) degenerate y-offsets +/-0.55: the merged box+sheep
           component breaks the y-span cluster gate -> no trigger
           cluster at all (documented edge; GREEN by construction
           on both sides of the fix).  Far x-offsets instead split
           the cloud into two trigger clusters (the x gap exceeds
           the cluster connectivity) -- the B1c/B1d regime, not
           this edge.
    B2  sheeplike anchor (0.28 x 1.16 m) that timed out:
        a) the same-type sheep vanishes for a 2.0 s absence gap
           (> 0.8 s entry gap) and reappears EXACTLY at the anchor:
           entry taint -> no ``shsx`` from the reappearance frame,
           the wait latches.  (base: rest-matches and suppresses)
        b) continuously identical stationary cloud (no gap, no
           growth, no motion): the documented information-theoretic
           limit -- it stays the rest object and is suppressed
           (characterisation test, GREEN on both sides of the fix).
    B3  unit pins on the match contract and the monitor:
        a) count margin: the small-residue ratio 0.25 is rejected
           with a >= 0.05 margin (the count gate in [0.30, 0.35]);
           the 0.50 exact edge is gone (ratio 0.498 and 0.5000 are
           decided by the same rule -- no seed coin flip).
        b) the re-hold fraction ~0.55 applies only on a pose/yaw
           shift (>= 0.30 m or >= 20 deg); the same-pose gate keeps
           0.80, and the re-hold gate has a floor (0.50 rejects).
        c) novelty upper bound: below the calibrated fraction the
           taint never fires (noise floor), at/above it only with
           2-frame persistence, on a quasi-static pose.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_fix2_motion_entry.py

Single-threaded like the rest of the package test suite for
determinism.  Wall time ~25-30 min, dominated by the two 200-seed
dropout-margin runs.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_TESTDIR = Path(__file__).resolve().parent
for _p in (str(_SCRIPTS), str(_TESTDIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import behavior  # noqa: E402
import core  # noqa: E402
import test_sheep_timeout_decay as decay_mod  # noqa: E402
import test_sheep_static_rehold as rehold_mod  # noqa: E402
import test_sheep_halved_real_sheep as f1_mod  # noqa: E402

DT = decay_mod.DT                 # 0.1 s synthetic clock
ZERO = np.zeros(3)
LANE_HALF = 0.43                 # 0.86 m lane

# Geometry (fixture; see module docstring).
ANCHOR_X, ANCHOR_Y = 1.49, 0.0
BOX_XS, BOX_YS = 0.57, 1.16      # lane-blocking look-alike
SHEEP_XS, SHEEP_YS = 0.28, 1.16  # measured crossing-sheep shape
SHEEP_YAW = math.pi / 2.0        # heading +y

# Measured-lidar jitter (module docstring): per-point 1 cm Gaussian on
# all axes + 3 % dropout, applied in the WORLD frame, seeded by the
# frame index (and the seed index for the margin runs).
JIT_SIGMA = 0.01
JIT_PDROP = 0.03

# Timeline (10 Hz): h1 latches at the confirm pair (t 0.1), runs the
# FULL 15.0 s timeout, releases (timeout) at t 15.1 -> anchor stamp +
# 8 s trigger cooldown to t 23.1; every post-cooldown first frame is
# t 23.2.
H1_RELEASE = 15.1
T_ENTRY = 23.2                   # first post-cooldown frame (B1/B2)
T_MOVE = 23.2                    # anchor motion start (A1, plan:
                                 # "Stillstand bis Cooldown-Ende")

# Registered worst-case detection latency budget per A1 speed (plan
# section 2.2, MOVE_DIST 0.06 m worst case, 4-10 Hz, +2-frame
# persistence): 0.02/0.05/0.10/0.28 m/s.
A1_SPEEDS = (0.02, 0.05, 0.10, 0.28)
A1_LATENCY = {0.02: 4.0, 0.05: 2.0, 0.10: 1.5, 0.28: 0.9}

# Scene lengths.  The 200-seed margin runs only need the decision
# window (latch by T_ENTRY + 0.6, no shsx after entry): 24.0 s.  The
# full-hold runs (B1d, B2) capture the halved 7.5 s hold completion:
# 31.0 s.  A1 needs the post-latch hold plus the sticky-taint tail:
# 40.0 s.
N_FRAMES_A1 = 400
N_FRAMES_SEED = 240
N_FRAMES_HOLD = 310
N_FRAMES_ANCHOR = 160

# The four measurement-copy switches (all ON in the recording) plus
# the v0.7.1 rest-object gate (constructor-only, default OFF).
SW_REST = dict(
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
    sheep_static_rehold_rest_enable=True,
)


def _jittered(pts: np.ndarray, seed: int) -> np.ndarray:
    """The per-frame measured-noise realisation of a world cloud."""
    rng = np.random.default_rng(seed)
    keep = rng.random(pts.shape[0]) >= JIT_PDROP
    off = rng.normal(0.0, JIT_SIGMA, size=pts.shape)
    return pts[keep] + off[keep]


def _taint_of(ctrl: "core.ControllerCore"):
    """The Fix2 sticky taint state (None until the fix adds it)."""
    return getattr(ctrl, "_sheep_static_rest_taint", None)


def run_fix2_scene(n_frames: int, body_fn,
                   pin_pose: bool = True,
                   full_world: bool = False,
                   recovery: bool = False) -> list:
    """Run a fresh rest-switch-ON controller at 10 Hz over the scene.

    ``body_fn(i, t)`` returns the list of additional WORLD-frame point
    clouds for the frame.  ``pin_pose`` keeps the odometry pinned at
    the origin (no approach clipping of the world point sets -- the
    B1 point-count pins); otherwise the pose integrates the issued
    command (A1, the free-creep robot).  ``full_world`` adds the lane
    walls + curb (A1's creep context).  Records per frame: t, v, w,
    the debug dict, the pose, the Fix2 sticky taint (None until the
    state exists) and the current anchor stamp.
    """
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = recovery
    params.sheep_min_path = 0.0
    ctrl = core.ControllerCore(mount, params, **SW_REST)
    pose = np.zeros(3)
    path_distance = 0.0
    if full_world:
        statics = np.vstack((rehold_mod.lane_walls_world(),
                             rehold_mod.curb_world()))
    else:
        statics = np.empty((0, 3))
    records = []
    for i in range(n_frames):
        t = i * DT
        g = ZERO if pin_pose else pose
        world = np.vstack((
            rehold_mod.ground_world(g), statics,
            *[b for b in (body_fn(i, t) or []) if b.size],
        ))
        xyz = rehold_mod.world_to_sensor(world, g, mount)
        v, w = ctrl.process(xyz, t, pose=g, path_distance=path_distance)
        records.append({
            "i": i, "t": t, "v": float(v), "w": float(w),
            "dbg": dict(ctrl.last_debug), "pose": g.copy(),
            "taint": _taint_of(ctrl),
            "anchor": ctrl._sheep_static_anchor,
        })
        if not pin_pose:
            pose[0] += v * DT * math.cos(pose[2])
            pose[1] += v * DT * math.sin(pose[2])
            pose[2] += w * DT
            path_distance += abs(v) * DT
    return records


def _wait_episodes(recs) -> list:
    """(start_t, end_t, shsw) of the maximal shw=1 runs (raw, open
    tails included)."""
    return rehold_mod.wait_episodes(recs)


def _wait_frames(recs, start_t: float) -> list:
    return decay_mod.wait_frames_of(recs, start_t)


def _shsx_after(recs, t0: float) -> list:
    return [r["t"] for r in recs
            if r["t"] >= t0 - 1e-9
            and int(r["dbg"].get("shsx", 0)) == 1]


def _min_gap_and_sat(recs, t0: float, body_x: float,
                     body_y_at) -> tuple[float, int]:
    """(min geometric gap, SAT contact frames) from t0 on, robot pose
    per record, body centre per ``body_y_at(t)`` (heading +y)."""
    gap, touch = float("inf"), 0
    for r in recs:
        if r["t"] < t0 - 1e-9:
            continue
        by = body_y_at(r["t"])
        touch += int(not f1_mod._sat_separated(
            r["pose"], body_x, by, SHEEP_YAW))
        gap = min(gap, f1_mod._box_gap(r["pose"], body_x, by, SHEEP_YAW))
    return gap, touch


def _post_entry_latch(recs, t0: float):
    """The first wait episode starting at/after t0 (start or None)."""
    for (s, _e, _k) in _wait_episodes(recs):
        if s >= t0 - 1e-9:
            return s
    return None


def _cluster_dict(pts: np.ndarray) -> dict:
    """A trigger-cluster entry in ``_find_sheep_clusters`` shape
    (robot frame == world frame: the unit tests run at the origin)."""
    x, y = pts[:, 0], pts[:, 1]
    return dict(n=int(pts.shape[0]), cells=1,
                cx=float(x.mean()), cy=float(y.mean()),
                xspan=float(x.max() - x.min()),
                yspan=float(y.max() - y.min()),
                pts=pts.copy())


def _fix2_rest_match(cur: np.ndarray, ref: np.ndarray,
                     pose_delta: float, yaw_delta: float) -> bool:
    """Fix2 contract call for the anchor-time reference match:
    retained fraction + count gate with the pose/yaw-shift threshold
    selection (same-pose fraction 0.80, re-hold fraction on a pose/yaw
    shift, count margin).  RED bridge: the pre-Fix2 base carries the
    2-arg signature with the fixed 0.80/0.50 gates."""
    fn = getattr(behavior, "_sheep_static_rest_match", None)
    if fn is None:
        raise AssertionError(
            "RED: behavior._sheep_static_rest_match missing -- the "
            "Fix2 rest-match contract (count margin, pose/yaw "
            "re-hold fraction) is not implemented yet")
    try:
        return bool(fn(cur, ref, pose_delta, yaw_delta))
    except TypeError as err:
        raise AssertionError(
            "RED: _sheep_static_rest_match still the pre-Fix2 2-arg "
            "signature (fixed 0.80/0.50 gates, no pose/yaw shift "
            "selection): %s" % err)


def _fix2_const(names: tuple) -> float | None:
    """First module-level numeric of the candidate names (the Fix2
    constants are pinned by VALUE; the name follows the implementation
    convention with the pre-Fix2 name as fallback)."""
    for n in names:
        v = getattr(behavior, n, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _require_fix2_monitor(ctrl: "core.ControllerCore") -> None:
    """RED bridge: the Fix2 rolling monitor (and the sticky taint it
    writes) does not exist on the pre-fix base."""
    fn = getattr(behavior, "_sheep_static_rest_monitor", None)
    if fn is None:
        raise AssertionError(
            "RED: behavior._sheep_static_rest_monitor missing -- the "
            "Fix2 rolling motion/entry/novelty monitor (sticky taint, "
            "fail-closed on missing pose / few common points) is not "
            "implemented yet")
    if not hasattr(ctrl, "_sheep_static_rest_taint"):
        raise AssertionError(
            "RED: controller state _sheep_static_rest_taint missing "
            "(the sticky motion/entry taint the monitor writes)")
    return fn


class SheepFix2MotionEntryTests(unittest.TestCase):
    """A1 slow anchor drift latency budget, B1 second-body entry at
    the anchor, B2 same-type entry via observable transition, B3
    count/novelty margins (all RED on the rest-match base)."""

    # ------------------------------------------------------------------
    # A1. Anchor sheep static until cooldown end, then walking +y at
    #     0.02/0.05/0.10/0.28 m/s: no shsx after t_move + L(v), latch
    #     within the deadline, halved hold, gap > 0.20 / SAT 0, sticky
    #     taint
    # ------------------------------------------------------------------

    def test_01_a1_slow_anchor_motion_latency_sweep(self):
        for v in A1_SPEEDS:
            with self.subTest(speed=v):
                lat = A1_LATENCY[v]
                deadline = T_MOVE + lat
                recs = run_fix2_scene(
                    N_FRAMES_A1,
                    lambda i, t, v=v: [
                        _jittered(rehold_mod.box_world(
                            ANCHOR_X, v * max(0.0, t - T_MOVE),
                            SHEEP_XS, SHEEP_YS),
                            0xA100 + i)],
                    pin_pose=False, full_world=True)
                eps = _wait_episodes(recs)
                print("\n=== A1 anchor drift %.2f m/s (rest ON) ===" % v)
                for tag, e in (("h%d" % (i + 1), e)
                              for i, e in enumerate(eps)):
                    print("  %s t=%.1f..%.1f dur=%.2f"
                          % (tag, e[0], e[1], e[1] - e[0]))
                self.assertTrue(
                    eps,
                    "A1 %.2f m/s: the halt-1 full 15.0 s timeout wait "
                    "must exist; eps=%s" % (v, eps))
                s0, e0, _ = eps[0]
                self.assertGreaterEqual(
                    e0 - s0, 14.5,
                    "A1 %.2f m/s: halt 1 must run the FULL 15.0 s "
                    "timeout; got %.2f s" % (v, e0 - s0))
                self.assertLessEqual(
                    e0 - s0, 15.5,
                    "A1 %.2f m/s: halt 1 must end at the 15.0 s "
                    "timeout; got %.2f s" % (v, e0 - s0))
                wf0 = _wait_frames(recs, s0)
                self.assertTrue(
                    wf0 and all(r["dbg"].get("shdh") == 0 for r in wf0),
                    "A1 %.2f m/s: shdh must be 0 (full limit) on every "
                    "halt-1 frame" % v)

                # The fresh anchor from the halt-1 timeout release,
                # captured before any later timeout could re-stamp it.
                short = run_fix2_scene(
                    N_FRAMES_ANCHOR,
                    lambda i, t, v=v: [
                        _jittered(rehold_mod.box_world(
                            ANCHOR_X, v * max(0.0, t - T_MOVE),
                            SHEEP_XS, SHEEP_YS),
                            0xA100 + i)],
                    pin_pose=False, full_world=True)
                self.assertIsNotNone(
                    short[-1]["anchor"],
                    "A1 %.2f m/s: the halt-1 timeout release must set "
                    "a fresh static anchor" % v)
                ax, ay, at = short[-1]["anchor"]
                self.assertLessEqual(
                    math.hypot(ax - ANCHOR_X, ay - ANCHOR_Y), 0.3,
                    "A1 %.2f m/s: the fresh anchor must sit at the "
                    "sheep spot (%.2f, %.2f); got (%.2f, %.2f)"
                    % (v, ANCHOR_X, ANCHOR_Y, ax, ay))
                self.assertAlmostEqual(
                    at, e0 + DT, delta=0.02,
                    msg="A1 %.2f m/s: the anchor must be stamped at "
                        "the halt-1 timeout release (t=%.1f); got "
                        "t=%.3f" % (v, e0 + DT, at))

                # The Fix2 contract: no shsx after the registered
                # latency deadline, and the wait latches within it.
                shsx_after = _shsx_after(recs, deadline)
                self.assertEqual(
                    shsx_after, [],
                    "A1 %.2f m/s: no shsx may fire after t_move + "
                    "L(v) = %.1f s (the registered latency budget); "
                    "got %d shsx frames (first %.1f) -- the Fix2 "
                    "motion/entry taint must keep the drifting cloud "
                    "out of the rest gate"
                    % (v, deadline, len(shsx_after),
                       shsx_after[0] if shsx_after else float("nan")))
                latch = _post_entry_latch(recs, T_MOVE)
                self.assertIsNotNone(
                    latch,
                    "A1 %.2f m/s: the wait must LATCH after the "
                    "anchor starts moving (t_move = %.1f s); no "
                    "post-motion wait episode observed at all; "
                    "shsx frames from t_move: %d"
                    % (v, T_MOVE, len(_shsx_after(recs, T_MOVE))))
                self.assertLessEqual(
                    latch, deadline,
                    "A1 %.2f m/s: the latch must come within the "
                    "registered latency budget (<= t_move + L(v) = "
                    "%.1f s); got t=%.2f" % (v, deadline, latch))

                # The latch runs the halved 7.5 s timeout (the decay
                # is armed by the halt-1 timeout).
                post = [e for e in eps if e[0] >= T_MOVE - 1e-9]
                self.assertEqual(
                    len(post), 1,
                    "A1 %.2f m/s: exactly ONE post-motion wait is "
                    "expected in the capture; eps=%s" % (v, eps))
                s1, e1, _ = post[0]
                self.assertGreaterEqual(
                    e1 - s1, 7.2 - 1e-9,
                    "A1 %.2f m/s: the post-motion hold must run the "
                    "halved 7.5 s timeout (the sheep still blocks); "
                    "got %.2f s" % (v, e1 - s1))
                self.assertLessEqual(
                    e1 - s1, 7.7 + 1e-9,
                    "A1 %.2f m/s: the post-motion hold must end at the "
                    "halved 7.5 s timeout; got %.2f s" % (v, e1 - s1))
                wf1 = _wait_frames(recs, s1)
                self.assertTrue(
                    wf1 and all(r["dbg"].get("shdh") == 1 for r in wf1),
                    "A1 %.2f m/s: shdh must be 1 (halved limit) on "
                    "every post-motion waiting frame" % v)
                shw_set = {int(r["dbg"].get("shsw", 0)) for r in recs}
                self.assertGreaterEqual(
                    max(shw_set), 2,
                    "A1 %.2f m/s: the noticed counter must reach 2 "
                    "(halt 1 + the post-motion latch); got %s"
                    % (v, shw_set))

                # The hold keeps the robot clearly clear of the
                # moving sheep: gap > 0.20 m and zero SAT contact on
                # every post-motion waiting frame.
                gap_min, n_touch = _min_gap_and_sat(
                    wf1, s1, ANCHOR_X,
                    lambda t: v * max(0.0, t - T_MOVE))
                self.assertEqual(
                    n_touch, 0,
                    "A1 %.2f m/s: SAT contact with the moving sheep "
                    "on the waiting frames (frames=%d)" % (v, n_touch))
                self.assertGreater(
                    gap_min, 0.20,
                    "A1 %.2f m/s: the hold must keep the robot "
                    "clearly clear of the moving sheep; minimum "
                    "geometric gap on the waiting frames %.3f m"
                    % (v, gap_min))

                # Sticky taint (white box, Fix2 state): recorded,
                # never False between the latency deadline and the
                # next timeout re-anchor, True at the end.
                taints = [r["taint"] for r in recs]
                self.assertFalse(
                    all(t is None for t in taints),
                    "A1 %.2f m/s: the sticky taint state was never "
                    "recorded (the Fix2 monitor state "
                    "_sheep_static_rest_taint is missing) -- fail-"
                    "closed motion taint not implemented" % v)
                reanchors = [a[2] for r in recs
                             for a in [r["anchor"]]
                             if a is not None and a[2] > T_MOVE]
                first_reanchor = min(reanchors) if reanchors else float("inf")
                bad = [r["t"] for r, tk in zip(recs, taints)
                       if deadline < r["t"] < first_reanchor and tk is False]
                self.assertEqual(
                    bad, [],
                    "A1 %.2f m/s: the taint must be STICKY -- once "
                    "set after motion it may only be cleared by a "
                    "fresh timeout anchor stamp; taint False at %s "
                    "(next stamp %.1f)" % (v, bad[:3], first_reanchor))
                self.assertTrue(
                    taints[-1] is True,
                    "A1 %.2f m/s: the taint must still be True at the "
                    "capture end (the sheep never stopped moving); "
                    "got %r" % (v, taints[-1]))
                print("  latch t=%.2f (deadline %.2f), post-motion "
                      "hold %.2f s, shsx after deadline: 0, min gap "
                      "%.3f m, SAT 0, taint sticky"
                      % (latch, deadline, e1 - s1, gap_min))

    # ------------------------------------------------------------------
    # A1b. Fail-closed legs of the rolling monitor: a missing pose
    #     and a below-minimum-common-point frame must TAINT (never
    #     declare "static")
    # ------------------------------------------------------------------

    def test_02_a1b_fail_closed_missing_pose_few_common_points(self):
        mount = core.LidarMount()
        params = core.ControllerParams()
        params.sheep_min_path = 0.0
        ctrl = core.ControllerCore(mount, params, **SW_REST)
        A = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS)
        ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y, H1_RELEASE)
        ctrl._sheep_static_rest_ref = A.copy()
        monitor = _require_fix2_monitor(ctrl)
        self.assertIsNone(
            _taint_of(ctrl),
            "A1b: the taint must start clean (fresh anchor, no "
            "motion yet); got %r" % (_taint_of(ctrl),))
        # Frame 0: the anchor-near cloud verified static against
        # itself (baseline snapshot).
        monitor(ctrl, [_cluster_dict(A)], H1_RELEASE + 0.9,
                (0.0, 0.0), 0.0)
        self.assertIsNone(
            _taint_of(ctrl),
            "A1b: a verified-static frame must NOT taint; taint=%r"
            % (_taint_of(ctrl),))
        # Frame 1: fewer than the minimum-common point count (< 5)
        # share the baseline -> ambiguous, fail-closed taint.
        B = np.vstack((A[:3], A[3:] + np.array([0.0, 0.5, 0.0])))
        monitor(ctrl, [_cluster_dict(B)], H1_RELEASE + 1.0,
                (0.0, 0.0), 0.0)
        self.assertTrue(
            _taint_of(ctrl) is True,
            "A1b: a frame with fewer common points than the "
            "minimum-common threshold must fail closed to "
            "taint=True (never 'static'); taint=%r"
            % (_taint_of(ctrl),))
        # Frame 2: missing pose -> fail-closed, no crash, taint stays.
        monitor(ctrl, [_cluster_dict(A)], H1_RELEASE + 1.1, None, None)
        self.assertTrue(
            _taint_of(ctrl) is True,
            "A1b: a frame with missing pose must fail closed "
            "(taint stays True, no suppression verdict); taint=%r"
            % (_taint_of(ctrl),))
        print("  A1b fail-closed legs pinned (missing pose / few "
              "common points)")

    # ------------------------------------------------------------------
    # B1a. Persistent box look-alike + second sheep EXACTLY at the
    #      anchor (merged cluster), 200 dropout seeds: 0/200 false
    #      rest-matches, the wait latches
    # ------------------------------------------------------------------

    def test_03_b1a_exact_overlap_persistent_box_200_seeds(self):
        n_seeds = 200
        results = []
        for seed in range(n_seeds):
            recs = run_fix2_scene(
                N_FRAMES_SEED,
                lambda i, t, s=seed: [
                    _jittered(rehold_mod.box_world(
                        ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS),
                        0xB100 + s * 100000 + i),
                    *([_jittered(rehold_mod.box_world(
                        ANCHOR_X, 0.045 * (t - T_ENTRY),
                        SHEEP_XS, SHEEP_YS),
                        0xB110 + s * 100000 + i)]
                      if t >= T_ENTRY else [])],
                pin_pose=True)
            results.append((seed, _post_entry_latch(recs, T_ENTRY),
                            _shsx_after(recs, T_ENTRY),
                            _min_gap_and_sat(
                                recs, T_ENTRY, ANCHOR_X,
                                lambda t: 0.045 * (t - T_ENTRY))))
        print("\n=== B1a exact overlap, persistent box (%d seeds) ==="
              % n_seeds)
        n_latch = sum(1 for _s, l, _x, _g in results if l is not None)
        n_shsx = sum(1 for _s, _l, x, _g in results if x)
        print("  latched %d/%d, shsx-after-entry seeds %d/%d"
              % (n_latch, n_seeds, n_shsx, n_seeds))
        bad_latch = [s for s, l, _x, _g in results if l is None]
        self.assertEqual(
            bad_latch, [],
            "B1a: the wait must latch within 0.6 s of the sheep's "
            "entry at the anchor on EVERY seed (the merged cluster "
            "is growth/entry-tainted, not the rest object); no latch "
            "on seeds %s of %d" % (bad_latch[:3], n_seeds))
        for s, l, _x, _g in results:
            if l is not None:
                self.assertLessEqual(
                    l, T_ENTRY + 0.6,
                    "B1a seed %d: the latch must come within 0.6 s "
                    "of entry (entry taint is same-frame, 2-frame "
                    "confirm); got t=%.2f (entry %.2f)"
                    % (s, l, T_ENTRY))
        bad_shsx = [s for s, _l, x, _g in results if x]
        self.assertEqual(
            bad_shsx, [],
            "B1a: 0/200 false rest-matches are expected (no shsx "
            "after entry); %d/%d seeds suppressed the entry (first "
            "seed %d, shsx from t=%.1f) -- the base rest gate "
            "rest-matches the merged cluster (f_cur ~1.0, ratio "
            "~1.5)" % (len(bad_shsx), n_seeds,
                       bad_shsx[0] if bad_shsx else -1,
                       (results[bad_shsx[0]][2][0]
                        if bad_shsx else float("nan"))))
        for s, _l, _x, (gap, touch) in results:
            self.assertEqual(
                touch, 0,
                "B1a seed %d: SAT contact with the entering sheep "
                "(frames=%d)" % (s, touch))
            self.assertGreater(
                gap, 0.20,
                "B1a seed %d: the hold must keep the robot clearly "
                "clear of the entering sheep; minimum geometric gap "
                "%.3f m" % (s, gap))
        # The latch runs the halved 7.5 s hold on the full-capture
        # seeds is pinned in test_05 (B1d) with the 31 s capture.

    # ------------------------------------------------------------------
    # B1c. Dropout edge: the box vanishes at the timeout release,
    #      the sheep alone (~288) vs the box reference (~576), ratio
    #      ~0.5 +/- 3 % on 200 seeds: the 0.50 exact edge must not
    #      flip the decision seed-by-seed
    # ------------------------------------------------------------------

    def test_04_b1c_dropout_edge_vanishing_box_200_seeds(self):
        n_seeds = 200
        results = []
        for seed in range(n_seeds):
            recs = run_fix2_scene(
                N_FRAMES_SEED,
                lambda i, t, s=seed: [
                    *([_jittered(rehold_mod.box_world(
                        ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS),
                        0xB120 + s * 100000 + i)]
                      if t < H1_RELEASE + 0.1 else []),
                    *([_jittered(rehold_mod.box_world(
                        ANCHOR_X, 0.045 * (t - T_ENTRY),
                        SHEEP_XS, SHEEP_YS),
                        0xB130 + s * 100000 + i)]
                      if t >= T_ENTRY else [])],
                pin_pose=True)
            results.append((seed, _post_entry_latch(recs, T_ENTRY),
                            _shsx_after(recs, T_ENTRY)))
        print("\n=== B1c dropout edge 288/576, vanishing box (%d "
              "seeds) ===" % n_seeds)
        n_latch = sum(1 for _s, l, _x in results if l is not None)
        n_shsx = sum(1 for _s, _l, x in results if x)
        print("  latched %d/%d, shsx-after-entry seeds %d/%d"
              % (n_latch, n_seeds, n_shsx, n_seeds))
        bad_shsx = [s for s, _l, x in results if x]
        self.assertEqual(
            bad_shsx, [],
            "B1c: 0/200 false rest-matches are expected on the "
            "288/576 ratio edge (no shsx after entry); %d/%d seeds "
            "suppressed the entry -- the pre-Fix2 0.50 exact count "
            "edge flips the decision seed-by-seed under dropout "
            "(first seed %d, shsx from t=%.1f)"
            % (len(bad_shsx), n_seeds,
               bad_shsx[0] if bad_shsx else -1,
               (results[bad_shsx[0]][2][0] if bad_shsx
                else float("nan"))))
        bad_latch = [s for s, l, _x in results if l is None]
        self.assertEqual(
            bad_latch, [],
            "B1c: the wait must latch on EVERY seed (entry taint "
            "after the 8 s absence gap); no latch on seeds %s of %d"
            % (bad_latch[:3], n_seeds))
        for s, l, _x in results:
            if l is not None:
                self.assertLessEqual(
                    l, T_ENTRY + 0.6,
                    "B1c seed %d: the latch must come within 0.6 s "
                    "of entry; got t=%.2f (entry %.2f)"
                    % (s, l, T_ENTRY))

    # ------------------------------------------------------------------
    # B1d. Overlapping x-offsets +/-0.2 m (merged component survives
    #      the x-span gate), 12 seeds each: latch within 0.6 s, no
    #      shsx after entry, halved hold, sticky taint
    # ------------------------------------------------------------------

    def test_05_b1d_offset_series_dx_pm02(self):
        for dx in (-0.2, +0.2):
            with self.subTest(dx=dx):
                n_seeds = 12
                results = []
                for seed in range(n_seeds):
                    recs = run_fix2_scene(
                        N_FRAMES_HOLD,
                        lambda i, t, d=dx, s=seed: [
                            _jittered(rehold_mod.box_world(
                                ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS),
                                0xB140 + s * 100000 + i),
                            *([_jittered(rehold_mod.box_world(
                                ANCHOR_X + d,
                                0.045 * (t - T_ENTRY),
                                SHEEP_XS, SHEEP_YS),
                                0xB150 + s * 100000 + i)]
                              if t >= T_ENTRY else [])],
                        pin_pose=True)
                    results.append((seed, _post_entry_latch(recs, T_ENTRY),
                                    _shsx_after(recs, T_ENTRY), recs))
                print("\n=== B1d overlapping x-offset %+.2f m "
                      "(%d seeds) ===" % (dx, n_seeds))
                bad_latch = [s for s, l, _x, _r in results
                             if l is None]
                self.assertEqual(
                    bad_latch, [],
                    "B1d dx=%+.2f: the wait must latch within 0.6 s "
                    "of the sheep's overlapping entry on EVERY seed "
                    "(the merged component is growth/entry-tainted); "
                    "no latch on seeds %s" % (dx, bad_latch))
                for s, l, _x, _r in results:
                    if l is not None:
                        self.assertLessEqual(
                            l, T_ENTRY + 0.6,
                            "B1d dx=%+.2f seed %d: the latch must "
                            "come within 0.6 s of entry; got t=%.2f"
                            % (dx, s, l))
                bad_shsx = [s for s, _l, x, _r in results if x]
                self.assertEqual(
                    bad_shsx, [],
                    "B1d dx=%+.2f: 0/%d false rest-matches are "
                    "expected (no shsx after entry); %d seeds "
                    "suppressed the entry"
                    % (dx, n_seeds, len(bad_shsx)))
                for s, _l, _x, recs in results:
                    eps = [e for e in _wait_episodes(recs)
                           if e[0] >= T_ENTRY - 1e-9]
                    self.assertEqual(
                        len(eps), 1,
                        "B1d dx=%+.2f seed %d: exactly ONE post-"
                        "entry wait is expected in the capture; "
                        "eps=%s" % (dx, s, eps))
                    s1, e1, _ = eps[0]
                    self.assertGreaterEqual(
                        e1 - s1, 7.2 - 1e-9,
                        "B1d dx=%+.2f seed %d: the post-entry hold "
                        "must run the halved 7.5 s timeout; got "
                        "%.2f s" % (dx, s, e1 - s1))
                    self.assertLessEqual(
                        e1 - s1, 7.7 + 1e-9,
                        "B1d dx=%+.2f seed %d: the post-entry hold "
                        "must end at the halved 7.5 s timeout; got "
                        "%.2f s" % (dx, s, e1 - s1))
                    wf1 = _wait_frames(recs, s1)
                    self.assertTrue(
                        wf1 and all(r["dbg"].get("shdh") == 1
                                    for r in wf1),
                        "B1d dx=%+.2f seed %d: shdh must be 1 "
                        "(halved limit) on every post-entry waiting "
                        "frame" % (dx, s))
                    gap, touch = _min_gap_and_sat(
                        recs, T_ENTRY, ANCHOR_X + dx,
                        lambda t: 0.045 * (t - T_ENTRY))
                    self.assertEqual(
                        touch, 0,
                        "B1d dx=%+.2f seed %d: SAT contact with the "
                        "entering sheep (frames=%d)" % (dx, s, touch))
                    self.assertGreater(
                        gap, 0.20,
                        "B1d dx=%+.2f seed %d: minimum geometric "
                        "gap %.3f m" % (dx, s, gap))
                    taints = [r["taint"] for r in recs]
                    self.assertFalse(
                        all(tk is None for tk in taints),
                        "B1d dx=%+.2f seed %d: the sticky taint state "
                        "was never recorded (Fix2 monitor state "
                        "missing)" % (dx, s))
                    self.assertTrue(
                        taints[-1] is True,
                        "B1d dx=%+.2f seed %d: the taint must still "
                        "be True at the capture end; got %r"
                        % (dx, s, taints[-1]))

    # ------------------------------------------------------------------
    # B1e. Degenerate y-offsets +/-0.55: the merged box+sheep
    #      component breaks the y-span cluster gate -> no trigger
    #      cluster at all (documented edge, GREEN by construction).
    #      Far x-offsets instead split the cloud into two trigger
    #      clusters (the x gap exceeds the cluster connectivity),
    #      which is the B1c/B1d regime, not this edge.
    # ------------------------------------------------------------------

    def test_06_b1e_degenerate_offsets_no_trigger(self):
        for sign in (-1.0, +1.0):
            with self.subTest(sign=sign):
                value = 0.55 * sign
                recs = run_fix2_scene(
                    N_FRAMES_SEED,
                    lambda i, t, v=value: [
                        _jittered(rehold_mod.box_world(
                            ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS),
                            0xB160 + i),
                        *([_jittered(rehold_mod.box_world(
                            ANCHOR_X,
                            ANCHOR_Y + v,
                            SHEEP_XS, SHEEP_YS),
                            0xB170 + i)]
                          if t >= T_ENTRY else [])],
                    pin_pose=True)
                entry = next(r for r in recs if r["t"] >= T_ENTRY)
                print("\n=== B1e degenerate offset dy%+.2f m ==="
                      % value)
                self.assertEqual(
                    int(entry["dbg"].get("shc", 0)), 0,
                    "B1e dy%+.2f: the merged box+sheep component "
                    "must NOT form a trigger cluster (merged "
                    "y-span %.2f m breaks the 1.35 m y-span "
                    "gate); shc=%s on the entry frame (documented "
                    "dense-grid edge)"
                    % (value,
                       abs(value) + (SHEEP_YS + BOX_YS) / 2.0,
                       entry["dbg"].get("shc")))
                self.assertEqual(
                    _shsx_after(recs, H1_RELEASE), [],
                    "B1e dy%+.2f: no trigger, no shsx; got %d "
                    "frames" % (value,
                                 len(_shsx_after(recs,
                                                 H1_RELEASE))))
                self.assertIsNone(
                    _post_entry_latch(recs, T_ENTRY),
                    "B1e dy%+.2f: nothing triggers after the "
                    "entry, so no post-entry wait may exist"
                    % value)

    # ------------------------------------------------------------------
    # B2a. Sheeplike anchor, same-type sheep vanishes for a 2.0 s
    #      absence gap (> 0.8 s entry gap) and reappears EXACTLY at
    #      the anchor: entry taint -> no shsx from the reappearance
    #      frame, the wait latches
    # ------------------------------------------------------------------

    def test_07_b2a_entry_gap_same_type_sheep(self):
        T_GAP0, T_REAPPEAR = H1_RELEASE + 0.1, 17.2   # 2.0 s absence
        recs = run_fix2_scene(
            N_FRAMES_HOLD,
            lambda i, t: [
                *([_jittered(rehold_mod.box_world(
                    ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS),
                    0xB200 + i)]
                  if (t < T_GAP0 or t >= T_REAPPEAR) else [])],
            pin_pose=True)
        eps = _wait_episodes(recs)
        print("\n=== B2a entry via 2.0 s absence gap (rest ON) ===")
        for tag, e in (("h%d" % (i + 1), e) for i, e in enumerate(eps)):
            print("  %s t=%.1f..%.1f dur=%.2f"
                  % (tag, e[0], e[1], e[1] - e[0]))
        self.assertTrue(
            eps,
            "B2a: the halt-1 full 15.0 s timeout wait must exist; "
            "eps=%s" % eps)
        s0, e0, _ = eps[0]
        self.assertGreaterEqual(
            e0 - s0, 14.5,
            "B2a: halt 1 must run the FULL 15.0 s timeout; got "
            "%.2f s" % (e0 - s0))
        self.assertLessEqual(
            e0 - s0, 15.5,
            "B2a: halt 1 must end at the 15.0 s timeout; got %.2f s"
            % (e0 - s0))
        shsx_after = _shsx_after(recs, T_REAPPEAR)
        self.assertEqual(
            shsx_after, [],
            "B2a: the same-type sheep reappearing EXACTLY at the "
            "anchor after a 2.0 s absence gap must NOT be rest-"
            "matched (entry taint); %d shsx frames from the "
            "reappearance (first %.1f) -- the base rest gate "
            "rest-matches the identical cloud"
            % (len(shsx_after),
               shsx_after[0] if shsx_after else float("nan")))
        latch = _post_entry_latch(recs, T_REAPPEAR)
        self.assertIsNotNone(
            latch,
            "B2a: the wait must LATCH at the reappeared sheep "
            "(after the 8 s cooldown); no post-reappearance shw "
            "frames (shsx suppressed it)")
        self.assertLessEqual(
            latch, T_ENTRY + 0.6,
            "B2a: the latch must come at the first post-cooldown "
            "confirm pair (<= t=%.2f); got t=%.2f"
            % (T_ENTRY + 0.6, latch))
        post = [e for e in eps if e[0] >= T_REAPPEAR - 1e-9]
        self.assertEqual(
            len(post), 1,
            "B2a: exactly ONE post-reappearance wait is expected; "
            "eps=%s" % eps)
        s1, e1, _ = post[0]
        self.assertGreaterEqual(
            e1 - s1, 7.2 - 1e-9,
            "B2a: the post-reappearance hold must run the halved "
            "7.5 s timeout (the sheep still blocks); got %.2f s"
            % (e1 - s1))
        self.assertLessEqual(
            e1 - s1, 7.7 + 1e-9,
            "B2a: the post-reappearance hold must end at the halved "
            "7.5 s timeout; got %.2f s" % (e1 - s1))
        wf1 = _wait_frames(recs, s1)
        self.assertTrue(
            wf1 and all(r["dbg"].get("shdh") == 1 for r in wf1),
            "B2a: shdh must be 1 (halved limit) on every post-"
            "reappearance waiting frame")
        gap, touch = _min_gap_and_sat(
            recs, T_REAPPEAR, ANCHOR_X, lambda t: 0.0)
        self.assertEqual(
            touch, 0,
            "B2a: SAT contact with the reappeared sheep (frames=%d)"
            % touch)
        self.assertGreater(
            gap, 0.20,
            "B2a: the hold must keep the robot clearly clear of the "
            "reappeared sheep; minimum geometric gap %.3f m" % gap)

    # ------------------------------------------------------------------
    # B2b. Continuously identical stationary cloud: the documented
    #      information-theoretic limit -- no gap, no growth, no
    #      motion, no novelty -> it stays the rest object and is
    #      suppressed (characterisation test, GREEN on both sides of
    #      the fix)
    # ------------------------------------------------------------------

    def test_08_b2b_continuously_identical_static_cloud_limit(self):
        recs = run_fix2_scene(
            N_FRAMES_HOLD,
            lambda i, t: [
                _jittered(rehold_mod.box_world(
                    ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS),
                    0xB210 + i)],
            pin_pose=True)
        eps = decay_mod.completed_episodes(recs)
        print("\n=== B2b continuously identical stationary cloud "
              "(documented limit) ===")
        for i, e in enumerate(eps):
            print("  h%d t=%.1f..%.1f dur=%.2f"
                  % (i + 1, e[0], e[1], e[1] - e[0]))
        n_shsx = sum(1 for r in recs
                    if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertEqual(
            len(eps), 1,
            "B2b limit: the continuously identical stationary cloud "
            "must hold exactly ONCE (the full 15.0 s timeout) -- "
            "without an observable transition it is information-"
            "theoretically indistinguishable from the anchor-time "
            "cloud and stays the rest object; eps=%s" % eps)
        s0, e0, _ = eps[0]
        self.assertGreaterEqual(
            e0 - s0, 14.5,
            "B2b limit: the single hold must be the full 15.0 s "
            "timeout; got %.2f s" % (e0 - s0))
        self.assertLessEqual(
            e0 - s0, 15.5,
            "B2b limit: the single hold must end at the 15.0 s "
            "timeout; got %.2f s" % (e0 - s0))
        self.assertGreaterEqual(
            n_shsx, 1,
            "B2b limit: the rest gate must visibly suppress the "
            "same-spot re-latch (shsx frames); got %d" % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "B2b limit: exactly one noticed wait; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        print("  one full hold, shsx %d frames (suppressed re-latch)"
              % n_shsx)

    # ------------------------------------------------------------------
    # B3a. Count margin: the small-residue ratio 0.25 is rejected
    #      with a >= 0.05 margin; the 0.50 exact edge is gone
    # ------------------------------------------------------------------

    def test_09_b3a_count_margin_050_edge_gone(self):
        REF = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS)
        sub288, sub287, sub144 = REF[:288], REF[:287], REF[:144]
        print("\n=== B3a count margin (0.25 reject, 0.50 edge gone) "
              "===  ref n=%d" % REF.shape[0])
        self.assertFalse(
            _fix2_rest_match(sub144, REF, 0.0, 0.0),
            "B3a: the small-residue ratio 0.25 (144/576, f_cur "
            "1.0) must be REJECTED by the count gate; the margin "
            "against 0.25 must be >= 0.05 (gate >= 0.30)")
        self.assertTrue(
            _fix2_rest_match(sub287, REF, 0.0, 0.0),
            "B3a: the ratio 0.498 (287/576, f_cur 1.0) at the SAME "
            "pose must MATCH -- if the pre-Fix2 0.50 exact edge "
            "still decides, 0.498 and 0.5000 flip under dropout "
            "(the synthetic 0.5000 coin flip must be gone)")
        self.assertTrue(
            _fix2_rest_match(sub288, REF, 0.0, 0.0),
            "B3a: the ratio 0.5000 (288/576, f_cur 1.0) at the "
            "SAME pose must MATCH under the same rule as 0.498 (no "
            "edge flip)")
        count_lo = _fix2_const(
            ("_SHEEP_STATIC_REST_COUNT_LO",
             "_SHEEP_STATIC_REST_COUNT_RATIO"))
        self.assertIsNotNone(
            count_lo,
            "B3a: the count-gate constant is not discoverable "
            "(expected _SHEEP_STATIC_REST_COUNT_LO ~0.30)")
        self.assertGreaterEqual(
            count_lo, 0.25 + 0.05 - 1e-12,
            "B3a: the count gate must keep a >= 0.05 margin "
            "against the small-residue ratio 0.25 (gate >= 0.30); "
            "got %r" % count_lo)
        self.assertLessEqual(
            count_lo, 0.35 + 1e-12,
            "B3a: the count gate must stay in the LOTO band "
            "(<= 0.35); got %r" % count_lo)
        print("  ratio 0.25 rejected (gate %r), 0.498/0.5000 both "
              "matched" % count_lo)

    # ------------------------------------------------------------------
    # B3b. Re-hold fraction ~0.55 on pose/yaw shift only; same-pose
    #      keeps 0.80; the re-hold gate has a floor (0.50 rejects)
    # ------------------------------------------------------------------

    def test_10_b3b_fraction_rehold_only_on_pose_yaw_shift(self):
        REF = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS)

        def _shifted(n_keep: int, shift) -> np.ndarray:
            return np.vstack((REF[:n_keep], REF[n_keep:] + shift))

        def _rotated(n_keep: int, deg: float) -> np.ndarray:
            c, s = math.cos(math.radians(deg)), math.sin(
                math.radians(deg))
            moved = REF[n_keep:].copy()
            mx = moved[:, 0] - ANCHOR_X
            my = moved[:, 1] - ANCHOR_Y
            moved[:, 0] = ANCHOR_X + c * mx - s * my
            moved[:, 1] = s * mx + c * my
            return np.vstack((REF[:n_keep], moved))

        # f_cur ~0.58: 58 % of the points kept on the reference grid,
        # the rest shifted +0.5 m (outside the eps shell).
        rh058 = _shifted(334, np.array([0.0, 0.5, 0.0]))
        rh050 = _shifted(288, np.array([0.0, 0.5, 0.0]))
        rot058 = _rotated(334, 25.0)
        print("\n=== B3b re-hold fraction (pose/yaw shift only) ===")
        self.assertTrue(
            _fix2_rest_match(REF, REF, 0.0, 0.0),
            "B3b: the identical same-pose cloud must match (the "
            "0.80 same-pose gate is preserved)")
        self.assertFalse(
            _fix2_rest_match(rh058, REF, 0.0, 0.0),
            "B3b: at the SAME pose, f_cur ~0.58 must NOT match "
            "(the same-pose gate stays 0.80; FRACTION_REHOLD "
            "applies only on a pose/yaw shift)")
        self.assertTrue(
            _fix2_rest_match(rh058, REF, 0.5, 0.0),
            "B3b: on a 0.5 m POSE shift, f_cur ~0.58 must match "
            "(FRACTION_REHOLD ~0.55 re-hold/oblique band; the base "
            "fixed 0.80 gate rejects a legitimate re-hold view)")
        self.assertFalse(
            _fix2_rest_match(rh050, REF, 0.5, 0.0),
            "B3b: on a 0.5 m pose shift, f_cur 0.50 must NOT match "
            "(the re-hold gate has a floor, ~0.55)")
        self.assertTrue(
            _fix2_rest_match(rot058, REF, 0.0, math.radians(25.0)),
            "B3b: on a 25 deg YAW shift (>= 20 deg), f_cur ~0.58 "
            "must match (yaw counts as a pose shift)")
        frac = _fix2_const(("_SHEEP_STATIC_REST_FRACTION_REHOLD",))
        self.assertIsNotNone(
            frac,
            "B3b: the re-hold-fraction constant is not discoverable "
            "(expected _SHEEP_STATIC_REST_FRACTION_REHOLD ~0.55)")
        self.assertGreaterEqual(
            frac, 0.55 - 1e-12,
            "B3b: the re-hold fraction must stay in the LOTO band "
            "lower bound 0.55; got %r" % frac)
        self.assertLess(
            frac, 0.58 + 1e-12,
            "B3b: the re-hold fraction must stay below the LOTO "
            "band upper bound 0.58; got %r" % frac)
        print("  same-pose 0.58 rejected, pose-shift 0.58 matched, "
              "0.50 floor rejected, yaw 25 deg matched (gate %r)"
              % frac)

    # ------------------------------------------------------------------
    # B3c. Novelty upper bound: below the calibrated fraction the
    #      taint never fires (noise floor); at/above it only with
    #      2-frame persistence, quasi-static pose
    # ------------------------------------------------------------------

    def test_11_b3c_novelty_upper_bound_persistence(self):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(), **SW_REST)
        A = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS)

        def _swapped(frac: float, seed: int) -> np.ndarray:
            """Keep 1-frac of the points, move the rest +0.15 m in x
            (> the 0.10 m novelty eps, < the 0.30 m motion hood: the
            novelty gate, not the motion gate, sees the change)."""
            rng = np.random.default_rng(seed)
            new = rng.random(A.shape[0]) < frac
            out = A.copy()
            out[new] = A[new] + np.array([0.15, 0.0, 0.0])
            return out

        ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y, H1_RELEASE)
        ctrl._sheep_static_rest_ref = A.copy()
        monitor = _require_fix2_monitor(ctrl)
        b5, b15 = _swapped(0.05, 0xC3), _swapped(0.15, 0xC3)
        print("\n=== B3c novelty upper bound (quasi-static pose) ===")
        t0 = 20.0
        monitor(ctrl, [_cluster_dict(A)], t0, (0.0, 0.0), 0.0)
        self.assertIsNone(
            _taint_of(ctrl),
            "B3c: the verified-static baseline frame must NOT taint; "
            "taint=%r" % (_taint_of(ctrl),))
        monitor(ctrl, [_cluster_dict(b5)], t0 + 0.1, (0.0, 0.0), 0.0)
        monitor(ctrl, [_cluster_dict(b5)], t0 + 0.2, (0.0, 0.0), 0.0)
        self.assertIsNone(
            _taint_of(ctrl),
            "B3c: a below-bound novelty fraction (~5 %% new points "
            "over 2 frames, the measured-noise floor) must NOT "
            "taint (the gate fires only at/above the calibrated "
            "fraction); taint=%r" % (_taint_of(ctrl),))
        monitor(ctrl, [_cluster_dict(b15)], t0 + 0.3, (0.0, 0.0), 0.0)
        self.assertIsNone(
            _taint_of(ctrl),
            "B3c: a single above-bound frame (~15 %% new points) "
            "must NOT taint (2-frame persistence required); taint=%r"
            % (_taint_of(ctrl),))
        monitor(ctrl, [_cluster_dict(b15)], t0 + 0.4, (0.0, 0.0), 0.0)
        self.assertTrue(
            _taint_of(ctrl) is True,
            "B3c: two consecutive above-bound novelty frames "
            "(~15 %% new points each) must taint; taint=%r"
            % (_taint_of(ctrl),))
        print("  5 %% x2 frames no taint, 15 %% x1 frame no taint, "
              "15 %% x2 frames taint")


if __name__ == "__main__":
    unittest.main(verbosity=2)
