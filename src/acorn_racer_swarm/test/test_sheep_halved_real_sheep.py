#!/usr/bin/env python3
"""Regression test: F1 corner of sheep package v0.7 -- a REAL sheep that
blocks at the HALVED wait limit (7.5 s) while the timeout stagger is
armed, and the robot must not drive into it after that timeout.

Provenance
----------
CLAUDE-ENTSCHEID F1 (26.12.2026): the untested corner of Fix C
(``sheep_timeout_decay_enable``) x Fix B (``sheep_static_rehold_enable``
anchor) is a real sheep that still blocks the lane after an earlier
timeout armed the halved limit.  F1 was written at c651f80 against the
old full-limit-only Fix B (halt 2's halved timeout anchored nothing and
the still-blocking sheep re-latched a third time after the cooldown).
CLAUDE-Auftrag 1 (26.12.2026 ~19:10 UTC, run_09 Ep3+Ep4 clarification)
requires EVERY timeout release to anchor its spot -- full 15.0 s AND
halved 7.5 s.  At 0482121 the positional-only anchor suppressed the
same-spot re-latch (h3) of the still-MOVING sheep after the cooldown
(two holds, min geometric gap 0.080 m).
CLAUDE-Vorgabe C (26.12.2026 ~21:45 UTC) makes the boundary explicit:
a REAL moving sheep crossing inside a fresh anchor's 1 m / 90 s
radius MUST NOT be suppressed -- the anchor gate may only suppress the
identical/stationary rest object (world-centre drift / newly appearing
cluster marks the candidate moving).  Halt 2's halved timeout
therefore re-anchors the sheep spot AND the still-moving sheep's
re-latch h3 after the 8 s cooldown now LATCHES (halved 7.5 s) instead
of being suppressed: exactly THREE holds (h1 full, h2 halved, h3
halved), ZERO ``shsx`` frames (moving detection not suppressed), and
the post-timeout minimum geometric gap rises from 0.080 m to > 0.30 m
(safety improved, no contact).  The contact criterion and all safety
bounds below are tightened, not weakened.  The four measurement-copy
switches are ON:

    sheep_prereg_enable   = True
    sheep_static_rehold_enable = True
    sheep_edge_confirm_enable  = True
    sheep_timeout_decay_enable = True  (sheep_timeout_decay_reset_path=20.0)

Scene (closed 10 Hz loop, pose integrated from the ISSUED command,
clouds in world coordinates -- same driver as
``test_sheep_timeout_decay.py`` / ``test_sheep_package_v07_replay.py``):

    Halt 1: a full-lane STATIC look-alike (run_16/run_71-style in-lane
            box 0.57 x 1.24 m at world x = 1.49, centred on the lane)
            present from the start until t = 16 s.  It latches on the
            centre pair, holds the FULL 15.0 s and releases by timeout
            at t = 15.1 s -> the halved limit is armed and the static
            anchor is set at the look-alike spot (world ~(1.48, -0.02)).
    Halt 2: a REAL crossing sheep of the run07 (G1) measured shape
            (0.28 x 1.16 m in the lidar cluster, +y crossing), at world
            x = 10.0 (> 1 m away from the halt-1 anchor, so the static
            re-hold radius cannot suppress it), moving +y at 0.065 m/s
            from cy0 = -0.85 starting at t = 16 s.  It is still crossing
            / standing across the lane through the whole second hold:
            at the timeout release (t = 30.7 s) its cluster still blocks
            (shc = 1, shb = 1 on the last waiting frame) and its box
            still covers the whole lane.  The wait runs the 7.5 s
            HALVED limit and releases by timeout (shdh = 1 on every
            waiting frame).
    After the timeout: the halved timeout release (every-timeout
            anchor) re-anchors the static anchor from the halt-1
            look-alike to the sheep spot (world ~(10.06, 0.09) at the
            release).  The 8 s trigger cooldown expires; the still
            blocking, still-MOVING sheep's re-latch (h3) is NOT
            suppressed (its world centre drifts every frame; moving
            detection must hold) and latches the 7.5 s HALVED timeout
            at the anchor radius (cluster centre inside 1 m, within the
            90 s window), shdh = 1 everywhere.  Halt 3's timeout
            re-anchors the anchor again to the sheep spot at t = 47.1 s.
            The robot then resumes and drives past the cleared sheep.
            Capture (700 frames = 70 s) covers the cooldown, the
            re-latch hold, the second timeout and the pass.

Geometric contact criterion (no GT/seed/track access; constants are
the simulator's own contact geometry, documented here so the fixture
stays self-contained):

    robot contact footprint : half 0.36 m x (forward) x 0.25 m
                              (acorn_race_evaluator::CircleTouchesRobot /
                              BoxTouchesRobot)
    sheep contact footprint : half 0.62 m along its heading, 0.27 m
                              lateral (generate_race_track.py:
                              SHEEP_HALF_LENGTH = 0.62,
                              SHEEP_HALF_WIDTH = 0.27), heading +y
                              (crossing +y -> yaw = pi/2)
    touch = oriented-box SAT overlap as in BoxTouchesRobot; the
    reported distance is the exact minimum polygon boundary distance
    (0.0 iff the two footprints overlap/touch).  The physical sheep
    footprint is LARGER than the fixture's synthetic lidar cluster box,
    so this is the stricter criterion.

Assertions (no weakened thresholds, no xfail/skip):
    H  halt 1 is the full 15.0 s timeout (14.8..15.6 s, shdh 0), sets
       the anchor at the static look-alike (world ~(1.49, 0.0),
       released at t = 15.1 s); the halt-2 sheep spot is > 1.0 m away
       and no suppression fires before halt 2's timeout (shsx = 0 up to
       the halt-2 release).
    H2 halt 2 latches after the 8 s cooldown at the sheep spot
       (> 1.0 m from the halt-1 anchor), runs the 7.5 s halved timeout
       (7.2..7.7 s, shdh 1 on every waiting frame) with the sheep still
       blocking (last waiting frame shc >= 1, shb >= 1; its box covers
       the full lane at the timeout), and the HALVED timeout release
       re-anchors the static anchor to the sheep spot at the release
       time (overwriting the halt-1 look-alike anchor; every-timeout
       anchor, Fix B x Fix C).
    H3 after the timeout the robot never contacts the sheep (SAT touch
       false on every frame, minimum geometric gap strictly positive
       and clearly above the old 0.080 m creep: > 0.20 m, measured
       ~0.308 m) over the whole cooldown + re-latch + re-approach +
       pass, the robot actually resumes (drives past the sheep; final
       pose x is beyond the sheep).  Exactly THREE completed waits
       (h1 full, h2 halved, h3 halved): the still-moving sheep's
       re-latch after the halt-2 cooldown latches h3 (cluster centre
       inside 1.0 m of the halt-2 anchor and inside the 90 s window;
       shdh = 1 on every h3 waiting frame; last h3 waiting frame still
       blocking shc/shb >= 1), ZERO shsx frames in the whole capture
       (moving detection never suppressed), noticed counter reaches 3,
       total hold = 15.0 + 7.5 + 7.5 = ~29.7 s, and halt 3's timeout
       re-anchors the anchor again to the sheep spot at t = 47.1 s.

Expected outcome on the every-timeout-anchor candidate with the
moving-detection fix (this worktree): GREEN.  RED on 0482121 (the
positional-only suppression hid the moving h3: only 2 waits, shsx =
17 frames, min gap 0.080 m) and RED on the old full-limit-only Fix B
(c651f80: the anchor stays at the halt-1 look-alike, halt 2 does not
re-anchor, h3 latches after the cooldown).

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_halved_real_sheep.py

Single-threaded like the rest of the package test suite for
determinism.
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

import test_sheep_timeout_decay as decay_mod  # noqa: E402
import test_sheep_static_rehold as rehold_mod  # noqa: E402

DT = decay_mod.DT                  # 0.1 s synthetic clock
N_FRAMES = 700                     # 70 s capture (t = 0 .. 69.9 s)
LANE_HALF = 0.43                   # run_16/run07 0.86 m lane
NEG_INF = -1e9                     # "present from the start"

# Scene constants (fixture; see module docstring).
HALT1_X, HALT1_Y = 1.49, 0.0       # halt-1 full-lane static look-alike
HALT1_XS, HALT1_YS = 0.57, 1.24
HALT1_T1 = 16.0                    # vanishes after the timeout release

SHEEP_X, SHEEP_Y0 = 10.0, -0.85    # real G1-shaped +y crossing at another spot
SHEEP_VY = 0.065                   # slow crossing -> blocks > 7.5 s
SHEEP_T0 = 16.0                    # appears when the robot resumes
SHEEP_XS, SHEEP_YS = 0.28, 1.16    # run07 (G1) measured cluster shape

# The measurement-copy switch set: all four switches ON.
ON_SW = dict(
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
)

# Contact geometry (simulator footprints; see module docstring).
ROBOT_HALF_X = 0.36                # forward half extent (evaluator)
ROBOT_HALF_Y = 0.25                # lateral half extent (evaluator)
SHEEP_HALF_LEN = 0.62              # along heading (generate_race_track.py)
SHEEP_HALF_WID = 0.27              # lateral (generate_race_track.py)
SHEEP_YAW = math.pi / 2.0          # heading +y (crossing +y)

# Hold-duration bands (the same bounds the decay/replay files use).
FULL_HOLD = (14.8, 15.6)           # the 15.0 s timeout
HALF_HOLD = (7.2, 7.7)             # the 7.5 s halved timeout

SCENE = dict(
    lane_half=LANE_HALF,
    boxes=[
        # Halt 1: full-lane static look-alike (vanishes after timeout).
        dict(cx=HALT1_X, cy=HALT1_Y, xs=HALT1_XS, ys=HALT1_YS,
             t0=NEG_INF, t1=HALT1_T1),
        # Real +y crossing sheep (G1 shape), slower than 7.5 s.
        dict(cx=SHEEP_X, cy=SHEEP_Y0, xs=SHEEP_XS, ys=SHEEP_YS,
             vy=SHEEP_VY, t0=SHEEP_T0, t1=float("inf")),
    ],
    strips=[],
)


def sheep_world_y(t: float) -> float:
    """World y of the +y crossing sheep at scene time t."""
    return SHEEP_Y0 + SHEEP_VY * (t - SHEEP_T0)


def _rect_corners(cx: float, cy: float, yaw: float,
                  half_x: float, half_y: float) -> list:
    """Four world corners of an oriented rectangle centred at (cx, cy)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + c * dx - s * dy, cy + s * dx + c * dy)
        for dx, dy in ((half_x, half_y), (-half_x, half_y),
                       (-half_x, -half_y), (half_x, -half_y))
    ]


def _sat_separated(robot_pose, sheep_x: float, sheep_y: float,
                   sheep_yaw: float) -> bool:
    """Exact evaluator contact criterion (BoxTouchesRobot): True iff
    the robot contact OBB and the sheep contact OBB are separated on at
    least one of the four edge axes.  False means TOUCH (penalty)."""
    rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    rc, rs = math.cos(ryaw), math.sin(ryaw)
    oc, os_ = math.cos(sheep_yaw), math.sin(sheep_yaw)
    axes = ((rc, rs), (-rs, rc), (oc, os_), (-os_, oc))
    dx = sheep_x - rx
    dy = sheep_y - ry
    for ax, ay in axes:
        r_robot = (ROBOT_HALF_X * abs(ax * rc + ay * rs)
                   + ROBOT_HALF_Y * abs(ax * -rs + ay * rc))
        r_obj = (SHEEP_HALF_LEN * abs(ax * oc + ay * os_)
                 + SHEEP_HALF_WID * abs(ax * -os_ + ay * oc))
        if abs(dx * ax + dy * ay) > r_robot + r_obj + 1e-9:
            return True
    return False


def _pt_seg_dist(px: float, py: float, ax: float, ay: float,
                 bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-18:
        return math.hypot(wx, wy)
    tt = max(0.0, min(1.0, (wx * vx + wy * vy) / l2))
    return math.hypot(px - (ax + tt * vx), py - (ay + tt * vy))


def _box_gap(robot_pose, sheep_x: float, sheep_y: float,
             sheep_yaw: float) -> float:
    """Minimum boundary distance between the robot and sheep contact
    rectangles; 0.0 iff they overlap/touch (SAT contact)."""
    if not _sat_separated(robot_pose, sheep_x, sheep_y, sheep_yaw):
        return 0.0
    ra = _rect_corners(float(robot_pose[0]), float(robot_pose[1]),
                       float(robot_pose[2]), ROBOT_HALF_X, ROBOT_HALF_Y)
    sa = _rect_corners(sheep_x, sheep_y, sheep_yaw, SHEEP_HALF_LEN,
                       SHEEP_HALF_WID)
    best = float("inf")
    for i in range(4):
        for j in range(4):
            ax, ay = ra[i]
            bx, by = ra[(i + 1) % 4]
            cx, cy = sa[j]
            dx, dy = sa[(j + 1) % 4]
            best = min(best,
                       _pt_seg_dist(ax, ay, cx, cy, dx, dy),
                       _pt_seg_dist(bx, by, cx, cy, dx, dy),
                       _pt_seg_dist(cx, cy, ax, ay, bx, by),
                       _pt_seg_dist(dx, dy, ax, ay, bx, by))
    return best


class SheepHalvedRealSheepF1Tests(unittest.TestCase):
    """F1: armed halved limit at a real blocking sheep, post-timeout
    driving must not contact the sheep."""

    def _run_scene(self, n_frames: int = N_FRAMES):
        recs, ctrl = decay_mod.run_scene(
            SCENE, n_frames, switches=ON_SW, return_ctrl=True)
        return recs, ctrl

    def _self_check_geometry(self):
        """The contact criterion is live and geometry-derived (not
        vacuous): an overlapping pose touches, a separated pose has a
        positive gap."""
        gap_overlap = _box_gap((SHEEP_X, 0.0, 0.0), SHEEP_X, 0.0, SHEEP_YAW)
        self.assertEqual(gap_overlap, 0.0,
                         "geometry self-check: pose inside the sheep box "
                         "must be a contact (gap 0.0)")
        # Robot facing +x at x = SHEEP_X + 1.0: its rear face is at
        # x = 10.64, the sheep's +x face at 10.27 -> gap 0.37 m
        # (1.0 - robot half 0.36 - sheep half-width 0.27).
        gap_sep = _box_gap((SHEEP_X + 1.0, 0.0, 0.0), SHEEP_X, 0.0, SHEEP_YAW)
        self.assertAlmostEqual(
            gap_sep, 0.37, delta=0.02,
            msg="geometry self-check: separated pose x+1.0 must measure "
                "~0.37 m (robot half 0.36 + sheep half-width 0.27); got "
                "%.3f" % gap_sep)

    def test_01_f1_halved_real_sheep_timeout_no_contact(self):
        self._self_check_geometry()

        recs, ctrl = self._run_scene()
        eps = decay_mod.completed_episodes(recs)
        self.assertGreaterEqual(
            len(eps), 3,
            "F1: three completed waits are expected (h1 full timeout, h2 "
            "halved timeout at the real sheep, h3 halved re-latch of the "
            "still-moving sheep); episodes=%s" % eps)
        self.assertEqual(
            len(eps), 3,
            "F1: exactly THREE waits are expected after the every-timeout "
            "anchor fix + moving-detection fix (h1 full, h2 halved, h3 "
            "halved re-latch of the moving sheep -- moving detections "
            "must not be suppressed); episodes=%s" % eps)
        e0, e1, e2 = eps[0], eps[1], eps[2]
        print("\n=== F1 armed halved limit at a real sheep (ON, four "
              "switches) ===")
        for tag, e in (("h1", e0), ("h2", e1), ("h3", e2)):
            print("  %s t=%.1f..%.1f dur=%.2f" %
                  (tag, e[0], e[1], e[1] - e[0]))

        # --------------------------------------------------------------
        # Halt 1: full 15.0 s timeout at the full-lane static look-alike
        # --------------------------------------------------------------
        dur0 = e0[1] - e0[0]
        self.assertGreaterEqual(
            dur0, FULL_HOLD[0],
            "F1: halt 1 must run the FULL 15.0 s timeout at the static "
            "look-alike; got %.2f s" % dur0)
        self.assertLessEqual(
            dur0, FULL_HOLD[1],
            "F1: halt 1 must end at the 15.0 s timeout; got %.2f s" % dur0)
        wf0 = decay_mod.wait_frames_of(recs, e0[0])
        self.assertTrue(
            wf0 and all(r["dbg"].get("shdh") == 0 for r in wf0),
            "F1: shdh must be 0 (full limit in effect) on every halt-1 "
            "frame; got %s"
            % [r["dbg"].get("shdh") for r in wf0[:5]])
        self.assertGreaterEqual(
            int(wf0[-1]["dbg"].get("shc", 0)), 1,
            "F1: the static look-alike must still trigger on h1's last "
            "waiting frame (timeout, not a clear release)")
        self.assertGreaterEqual(
            int(wf0[-1]["dbg"].get("shb", 0)), 1,
            "F1: the static look-alike must still block on h1's last "
            "waiting frame")
        # The full timeout set the static anchor at the look-alike spot
        # (white-box, odometry transform): ~(1.49, 0.0), set at the
        # release time.  Captured in a short sub-run ending after the
        # halt-1 release (before halt 2 latches and overwrites it).
        short_recs, short_ctrl = self._run_scene(200)
        self.assertGreaterEqual(
            short_recs[-1]["t"], e0[1] + DT,
            "F1: the short anchor capture must cover the halt-1 timeout "
            "release (release %.1f, capture end %.1f)"
            % (e0[1] + DT, short_recs[-1]["t"]))
        anchor_h1 = short_ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor_h1, "F1: the full 15.0 s timeout must set the static "
                       "anchor at the halt-1 look-alike")
        ax, ay, at = anchor_h1
        self.assertLessEqual(
            math.hypot(ax - HALT1_X, ay - HALT1_Y), 0.5,
            "F1: the static anchor must sit at the halt-1 look-alike "
            "(1.49, 0.0); got %s" % (anchor_h1,))
        self.assertAlmostEqual(
            at, e0[1] + DT, delta=0.02,
            msg="F1: the anchor must be set at the halt-1 timeout "
                "release (t=%.1f); got t=%.3f" % (e0[1] + DT, at))
        self.assertTrue(
            short_ctrl._sheep_timeout_decay_active,
            "F1: halt 1's timeout must arm the halved limit "
            "(_sheep_timeout_decay_active)")

        # --------------------------------------------------------------
        # Halt 2: the REAL sheep, halved 7.5 s timeout while blocking
        # --------------------------------------------------------------
        # The latch waits for the 8 s trigger cooldown after the timeout.
        self.assertGreaterEqual(
            e1[0], e0[1] + DT + 8.0 - 1e-9,
            "F1: halt 2 must respect the 8 s trigger cooldown after h1's "
            "timeout release (h1 release %.1f, latch %.1f)"
            % (e0[1] + DT, e1[0]))
        dur1 = e1[1] - e1[0]
        self.assertGreaterEqual(
            dur1, HALF_HOLD[0],
            "F1: halt 2 at the real sheep must run the 7.5 s HALVED "
            "timeout; got %.2f s" % dur1)
        self.assertLessEqual(
            dur1, HALF_HOLD[1],
            "F1: halt 2 must end at the 7.5 s halved timeout; got %.2f s"
            % dur1)
        wf1 = decay_mod.wait_frames_of(recs, e1[0])
        self.assertTrue(
            wf1 and all(r["dbg"].get("shdh") == 1 for r in wf1),
            "F1: shdh must be 1 (halved limit in effect) on every halt-2 "
            "frame; got %s"
            % [r["dbg"].get("shdh") for r in wf1[:5]])
        last1 = wf1[-1]
        self.assertGreaterEqual(
            int(last1["dbg"].get("shc", 0)), 1,
            "F1: the real sheep must still trigger on halt 2's last "
            "waiting frame (timeout while blocking, not a clear "
            "release); shc=%s" % last1["dbg"].get("shc"))
        self.assertGreaterEqual(
            int(last1["dbg"].get("shb", 0)), 1,
            "F1: the real sheep must still block on halt 2's last "
            "waiting frame; shb=%s" % last1["dbg"].get("shb"))
        # The sheep lies across the whole lane at the timeout release:
        # its synthetic cluster box still covers both lane edges.
        sy_rel1 = sheep_world_y(e1[1])
        self.assertLessEqual(
            sy_rel1 - SHEEP_YS / 2.0, -LANE_HALF,
            "F1: the real sheep must still span the lane's -y edge at "
            "the halt-2 timeout (y centre %.3f, span %.2f)"
            % (sy_rel1, SHEEP_YS))
        self.assertGreaterEqual(
            sy_rel1 + SHEEP_YS / 2.0, LANE_HALF,
            "F1: the real sheep must still span the lane's +y edge at "
            "the halt-2 timeout (y centre %.3f, span %.2f)"
            % (sy_rel1, SHEEP_YS))
        # Different spot (> 1 m from the halt-1 anchor; the static
        # re-hold radius cannot suppress the halt-2 latch).  No
        # suppression may fire up to the halt-2 timeout release (the
        # halt-1 anchor must not touch the sheep spot at x = 10.0).
        sy_latch1 = sheep_world_y(e1[0])
        self.assertGreater(
            math.hypot(SHEEP_X - ax, sy_latch1 - ay), 1.0,
            "F1: the sheep spot at the halt-2 latch must be outside the "
            "1 m static-anchor radius of the halt-1 look-alike")
        pre_suppress = sum(1 for r in recs
                           if r["t"] < e1[1] + DT
                           and int(r["dbg"].get("shsx", 0)) == 1)
        self.assertEqual(
            pre_suppress, 0,
            "F1: no suppression may fire before halt 2's timeout "
            "release (the halt-1 anchor at (1.49, 0.0) is > 1 m from "
            "the sheep); got %d shsx frames" % pre_suppress)
        # The halved limit was armed by h1's timeout and not yet reset
        # by own odometry: the robot covered < 20 m between h1's release
        # and the h2 latch.
        odom_to_h2 = sum(
            abs(r["v"]) * DT for r in recs
            if e0[1] <= r["t"] < e1[0])
        self.assertLess(
            odom_to_h2, 20.0,
            "F1: the robot must not have covered the 20 m decay-reset "
            "odometry before the halt-2 latch; covered %.1f m"
            % odom_to_h2)

        # --------------------------------------------------------------
        # Halt 2's HALVED timeout re-anchors the anchor to the REAL
        # sheep spot (every-timeout anchor: the halved timeout IS a
        # timeout release; it overwrites the halt-1 anchor).  Captured in
        # a second short sub-run ending after halt 2's release (t=30.7)
        # and before halt 3 latches (t=39.6), so the h2 anchor is not yet
        # overwritten by halt 3's timeout.
        # --------------------------------------------------------------
        short2_recs, short2_ctrl = self._run_scene(330)
        self.assertGreaterEqual(
            short2_recs[-1]["t"], e1[1] + DT,
            "F1: the second short anchor capture must cover halt 2's "
            "timeout release (release %.1f, capture end %.1f)"
            % (e1[1] + DT, short2_recs[-1]["t"]))
        anchor = short2_ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor, "F1: halt 2's halved timeout must set the static "
                    "anchor at the real sheep spot")
        bx, by, bt = anchor
        self.assertLessEqual(
            math.hypot(bx - SHEEP_X, by - sy_rel1), 0.5,
            "F1: the halt-2 HALVED timeout must re-anchor the static "
            "anchor to the sheep spot (%.2f, %.3f); got %s"
            % (SHEEP_X, sy_rel1, anchor))
        self.assertAlmostEqual(
            bt, e1[1] + DT, delta=0.02,
            msg="F1: the anchor must be stamped at halt 2's halved "
                "timeout release (t=%.1f); got t=%.3f"
                % (e1[1] + DT, bt))
        self.assertGreater(
            math.hypot(bx - ax, by - ay), 1.0,
            "F1: the re-anchored halt-2 spot must be > 1 m away from "
            "the halt-1 look-alike anchor (overwrite, not suppression)")

        # --------------------------------------------------------------
        # Halt 3: the still-MOVING sheep re-latches after the h2
        # cooldown.  CLAUDE-Vorgabe C: a moving detection inside the
        # fresh anchor's 1 m / 90 s radius must NOT be suppressed -- the
        # anchor only suppresses the identical stationary rest object.
        # --------------------------------------------------------------
        self.assertGreaterEqual(
            e2[0], e1[1] + DT + 8.0 - 1e-9,
            "F1: halt 3 must respect the 8 s cooldown after halt 2's "
            "timeout release (release %.1f, latch %.1f)"
            % (e1[1] + DT, e2[0]))
        dur2 = e2[1] - e2[0]
        self.assertGreaterEqual(
            dur2, HALF_HOLD[0],
            "F1: halt 3 at the still-moving sheep must run the 7.5 s "
            "HALVED timeout; got %.2f s" % dur2)
        self.assertLessEqual(
            dur2, HALF_HOLD[1],
            "F1: halt 3 must end at the 7.5 s halved timeout; got %.2f s"
            % dur2)
        wf2 = decay_mod.wait_frames_of(recs, e2[0])
        self.assertTrue(
            wf2 and all(r["dbg"].get("shdh") == 1 for r in wf2),
            "F1: shdh must be 1 (halved limit) on every halt-3 frame; "
            "got %s" % [r["dbg"].get("shdh") for r in wf2[:5]])
        last2 = wf2[-1]
        self.assertGreaterEqual(
            int(last2["dbg"].get("shc", 0)), 1,
            "F1: the moving sheep must still trigger on halt 3's last "
            "waiting frame (timeout while blocking); shc=%s"
            % last2["dbg"].get("shc"))
        self.assertGreaterEqual(
            int(last2["dbg"].get("shb", 0)), 1,
            "F1: the moving sheep must still block on halt 3's last "
            "waiting frame; shb=%s" % last2["dbg"].get("shb"))
        # The moving cluster at the h3 latch is inside the halt-2
        # anchor's 1 m radius and inside the 90 s window (world space).
        sy_l2 = sheep_world_y(e2[0])
        dist_l2 = math.hypot(SHEEP_X - bx, sy_l2 - by)
        self.assertLessEqual(
            dist_l2, 1.0,
            "F1: the still-moving sheep at the halt-3 latch must be "
            "inside the 1.0 m anchor radius of the halt-2 spot "
            "(sheep (%.2f, %.3f), anchor (%.2f, %.2f), dist %.3f)"
            % (SHEEP_X, sy_l2, bx, by, dist_l2))
        self.assertLessEqual(
            e2[0] - bt, 90.0,
            "F1: halt 3 must latch inside the 90 s anchor window "
            "(latch %.1f, anchor %.1f)" % (e2[0], bt))

        # Halt 3's timeout (every timeout release anchors) re-anchors
        # the anchor AGAIN to the sheep's then-current spot at t=47.1 s.
        anchor_h3 = ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor_h3, "F1: halt 3's timeout must re-anchor the static "
                       "spot at the moving sheep")
        cx3, cy3, ct3 = anchor_h3
        sy_rel2 = sheep_world_y(e2[1])
        self.assertLessEqual(
            math.hypot(cx3 - SHEEP_X, cy3 - sy_rel2), 0.5,
            "F1: halt 3's halved timeout must re-anchor the anchor to "
            "the sheep's then-current spot (%.2f, %.3f); got %s"
            % (SHEEP_X, sy_rel2, anchor_h3))
        self.assertAlmostEqual(
            ct3, e2[1] + DT, delta=0.02,
            msg="F1: the anchor must be stamped at halt 3's halved "
                "timeout release (t=%.1f); got t=%.3f"
                % (e2[1] + DT, ct3))
        self.assertGreater(
            math.hypot(cx3 - bx, cy3 - by), 1.0,
            "F1: the halt-3 re-anchored spot must be > 1 m away from the "
            "halt-2 anchor (the moving sheep migrated out of the band)")
        # CLAUDE-Vorgabe C: the moving detection was NOT suppressed.
        n_shsx = sum(1 for r in recs
                     if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertEqual(
            n_shsx, 0,
            "F1: shsx must be ZERO -- the still-moving sheep inside the "
            "fresh anchor radius must not be suppressed; got %d frames"
            % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1, 2, 3},
            "F1: exactly three noticed waits (h1, h2, h3); got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        post_wait = [r for r in recs
                     if r["t"] > e1[1] and int(r["dbg"].get("shw", 0)) == 1]
        self.assertGreater(
            len(post_wait), 0,
            "F1: halt 3 must hold after halt 2 (the moving sheep "
            "re-latch is NOT suppressed)")
        total_hold = rehold_mod.total_wait_s(recs)
        self.assertGreaterEqual(
            total_hold, FULL_HOLD[0] + 2 * HALF_HOLD[0],
            "F1: expected total hold = h1 full + h2 halved + h3 halved "
            "(~29.7 s); got %.2f s" % total_hold)
        self.assertLessEqual(
            total_hold, FULL_HOLD[1] + 2 * HALF_HOLD[1],
            "F1: expected total hold = h1 full + two halved holds only "
            "(~29.7 s); got %.2f s" % total_hold)

        # --------------------------------------------------------------
        # Post-timeout safety: no contact with the real sheep, the
        # geometric gap stays strictly positive (and clearly above the
        # old 0.080 m creep) through the cooldown + re-latch hold +
        # re-approach + pass
        # --------------------------------------------------------------
        self.assertGreaterEqual(
            recs[-1]["t"], e1[1] + DT + 8.0,
            "F1: the capture must cover at least the post-timeout "
            "cooldown (ends %.1f, capture end %.1f)"
            % (e1[1] + DT + 8.0, recs[-1]["t"]))
        # Contact geometry on every frame where the sheep is present.
        n_touch = 0
        min_gap = float("inf")
        min_gap_t = None
        for r in recs:
            if r["t"] < SHEEP_T0:
                continue
            sy = sheep_world_y(r["t"])
            touch = not _sat_separated(r["pose"], SHEEP_X, sy, SHEEP_YAW)
            gap = _box_gap(r["pose"], SHEEP_X, sy, SHEEP_YAW)
            if touch:
                n_touch += 1
            self.assertGreater(
                gap, 0.0,
                "F1: robot footprint overlaps the real sheep at t=%.1f "
                "(pose %s, sheep (%.2f, %.2f), gap %.3f) -- drove into "
                "the sheep" % (r["t"], r["pose"], SHEEP_X, sy, gap))
            if r["t"] >= e1[1] + DT and gap < min_gap:
                min_gap, min_gap_t = gap, r["t"]
        self.assertEqual(
            n_touch, 0,
            "F1: SAT contact with the real sheep after a timeout "
            "release (frames=%d)" % n_touch)
        self.assertIsNotNone(
            min_gap_t,
            "F1: the post-timeout capture window must contain frames "
            "(no post-release contact window measured)")
        self.assertGreater(
            min_gap, 0.20,
            "F1: minimum geometric robot-sheep gap after the timeout "
            "must stay clearly clear (old positional suppression crept "
            "to 0.080 m; the moving h3 hold must keep it > 0.20 m); "
            "got %.3f m at t=%.1f" % (min_gap, min_gap_t))

        # The robot must actually resume after the timeout (not merely
        # stay parked): it issues forward drive and gets past the sheep,
        # proving the post-timeout driving path was exercised.
        max_v_post = max(r["v"] for r in recs if r["t"] >= e2[1] + DT)
        self.assertGreater(
            max_v_post, 1.0,
            "F1: the robot must resume driving after the timeout "
            "(max v=%.2f m/s)" % max_v_post)
        self.assertGreater(
            float(recs[-1]["pose"][0]), SHEEP_X + 1.0,
            "F1: the robot must get past the sheep after the timeout "
            "(final pose x=%.2f, sheep x=%.1f)"
            % (recs[-1]["pose"][0], SHEEP_X))

        # Evidence line for the report: timeout ends, min geometric gap.
        print("  h1 timeout release t=%.1f s (hold dur %.2f s, anchor at "
              "(%.2f, %.2f))" % (e0[1] + DT, dur0, ax, ay))
        print("  h2 timeout release t=%.1f s (hold dur %.2f s, sheep "
              "y=%.3f, spans lane; re-anchored at (%.2f, %.2f))"
              % (e1[1] + DT, dur1, sy_rel1, bx, by))
        print("  h3 moving-sheep re-latch HELD: t=%.1f..%.1f dur=%.2f "
              "(dist to h2 anchor %.3f m, within 90 s=%s); shsx=%d "
              "frames; total hold=%.2f s"
              % (e2[0], e2[1], dur2, dist_l2,
                 e2[0] - bt <= 90.0, n_shsx, total_hold))
        print("  h3 timeout re-anchored at (%.2f, %.2f) @ t=%.1f"
              % (cx3, cy3, ct3))
        print("  post-timeout min geometric gap %.3f m at t=%.1f s; "
              "SAT contact frames=0; final pose x=%.2f"
              % (min_gap, min_gap_t, float(recs[-1]["pose"][0])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
