#!/usr/bin/env python3
"""Regression test: EVERY sheep timeout release sets the static
re-hold anchor -- the full AND the halved (staggered) timeout limit
(sheep package v0.7, Fix B x Fix C interaction).

Provenance
----------
run_09 clarification (26.12.2026): the measured pathology is a robot
held twice in a row at the SAME pose before a persistent static
look-alike (run_09 Ep3 + Ep4 at (234, 27, 225, 91)); the timeout
stagger (Fix C, ``sheep_timeout_decay_enable``) reduced the second
wait to the 7.5 s halved limit, but Fix B anchored only a wait that
ended at the FULL 15.0 s limit.  A wait that ended at the halved
7.5 s timeout therefore set NO anchor at its spot, the 8 s trigger
cooldown expired, and the same persistent static look-alike re-latched
at exactly the same pose (no ``shsx`` suppression) -- holding the
robot again.

Requirement (CLAUDE-Auftrag 1, 26.12.2026 ~19:10 UTC): EVERY timeout
release arms the anchor for a resting object, regardless of which
limit was in effect (15.0 s full or 7.5 s halved).  A normal release
still sets no anchor; the anchor radius / window / overwrite / reset
semantics stay unchanged; the switch-OFF path stays bit-identical
(the OFF path never reaches the new clause: ``sheep_static_rehold_enable``
is False there).

Scene (closed 10 Hz loop; pose integrated from the ISSUED command,
world-coordinate point clouds -- same driver as
``test_sheep_timeout_decay.py`` / ``test_sheep_package_v07_replay.py``;
the measurement-copy switch set ON: prereg + static re-hold + edge
gate + timeout stagger):

    Halt 1 (ep1, short/NORMAL): a real crossing look-alike (run07
            shape 0.28 x 1.16 m) at world x = 1.49, +y at 0.45 m/s from
            cy0 = -0.81.  The lane clears and the wait releases NORMALLY
            well before the 7.5 s halved limit: short hold, no anchor,
            the halved limit is NOT armed.
    Halt 2 (ep2, FULL timeout): a static full-lane look-alike (0.57 x
            1.16 m) at world x = 12.0, present until t = 30 s.  It latches
            on the centre pair, runs the FULL 15.0 s timeout (shdh 0 on
            every waiting frame), sets the anchor at (12, 0), and arms
            the halved limit for the next wait.
    Halt 3 (ep3, HALVED timeout at ANOTHER spot): the robot resumes at
            t = 30 s and meets a persistent static full-lane look-alike
            (0.57 x 1.16 m) at world x = 20.0 (outside the 1.0 m anchor
            radius of the halt-2 spot; appears at t = 32.65 s, when the
            robot is squarely in front of it).  The halved limit is still
            armed (own odometry since the halt-2 release < 20 m reset
            path).  It runs the 7.5 s HALVED timeout (shdh 1 everywhere)
            with the cluster still blocking on the last waiting frame
            (shc/shb >= 1).  AFTER THE FIX this timeout release anchors
            world (20, 0), the spot of the persistent look-alike, at
            the release time; BEFORE THE FIX the anchor stayed at the
            stale halt-2 spot (12, 0).
    Halt 4 (would-be ep4, suppressed): after the 8 s trigger cooldown
            the same persistent look-alike at world (20, 0) -- the
            robot at exactly the same pose as the halt-3 latch -- is
            latched again (streak confirm) BEFORE THE FIX and re-held
            for another 7.5 s (no anchor at its spot -> no shsx).  AFTER
            THE FIX the fresh halt-3 anchor suppresses this re-latch:
            no wait episode, sparse ON-only ``shsx`` frames, no fourth
            hold, the expected total hold time is halt 1 + halt 2 +
            halt 3 only.

Assertions (no weakened thresholds, no xfail/skip):
    Halt 1: normal short hold (< 7.2 s, > 2.0 s), shdh 0, no blocking
            cluster on the last waiting frame; the controller's anchor
            after halt 2's release (captured in a 25 s sub-run) sits at
            the halt-2 spot (12, 0) and is stamped at halt 2's release
            time -- NOT at halt 1's release (normal release sets no
            anchor), and the halved flag is armed.
    Halt 2: FULL 15.0 s timeout (14.8..15.6 s, shdh 0), shc/shb >= 1 on
            the last waiting frame, anchor at (12, 0) at its release.
    Halt 3: another spot (> 1.0 m from the halt-2 anchor), latch after
            the halt-2 cooldown, HALVED 7.5 s timeout (7.2..7.7 s,
            shdh 1 everywhere), shc/shb >= 1 on the last waiting frame
            (the timeout is temporal, the look-alike still blocks).
    Anchor overwrite: after halt 3 the anchor sits at the halt-3 spot
            (20, 0) and is stamped at halt 3's release time (it was
            re-anchored by the halved timeout).
    No Halt 4: exactly three wait episodes in the 60 s capture (none
            after halt 3), the robot's pose at the suppression frames
            matches the halt-3 latch pose, ON-only ``shsx`` suppression
            fires after the cooldown, the noticed-wait counter stops at
            3, and the total hold time is the three-hold sum (~27.4 s,
            bounds 26.5..28.5 s) -- no fourth hold.

Expected outcome on the v0.7 candidate (1f11237 + F1 test c651f80):
    RED -- halt 3's halved timeout does not anchor; the anchor stays
    at the halt-2 spot (12, 0); the same-spot re-latch at the halt-3
    spot re-holds (ep4 exists, total ~34.8 s, no shsx post-cooldown).
GREEN after the every-timeout-anchor fix.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_anchor_all_timeouts.py

Single-threaded like the rest of the package test suite for
determinism.
"""

from __future__ import annotations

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
LANE_HALF = 0.43                   # run_16/run09 0.86 m lane
NEG_INF = -1e9                     # "present from the start"

# The measurement-copy switch set (all four switches ON).
ON_SW = dict(
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
)

# Scene constants (fixture; see module docstring).
HALT1_X, HALT1_Y0, HALT1_VY = 1.49, -0.81, 0.45
HALT1_XS, HALT1_YS = 0.28, 1.16    # run07 (G1) crossing look-alike

HALT2_X = 12.0                     # full-lane static look-alike (anchor A)
HALT2_T1 = 30.0                    # vanishes after the timeout + cooldown
BLOCK_XS, BLOCK_YS = 0.57, 1.16    # full-lane blocking box (lane 0.86 m)

HALT3_X = 20.0                     # persistent static look-alike (anchor X)
HALT3_T0 = 32.65                   # appears when the robot is in front of it

# Hold-duration bands (same bounds the decay/replay/F1 files use).
FULL_HOLD = (14.8, 15.6)           # the 15.0 s timeout
HALF_HOLD = (7.2, 7.7)             # the 7.5 s halved timeout
SHORT_NORMAL = (2.0, 7.2)          # halt 1: real crossing, normal release
TOTAL_HOLD = (26.5, 28.5)          # halt 1 + halt 2 + halt 3 only

N_FRAMES = 600                     # 60 s capture: covers a would-be halt 4

SCENE = dict(
    lane_half=LANE_HALF,
    boxes=[
        # Halt 1: real crossing look-alike (run07 shape), normal release.
        dict(cx=HALT1_X, cy=HALT1_Y0, xs=HALT1_XS, ys=HALT1_YS,
             vy=HALT1_VY, t0=0.0, t1=float("inf")),
        # Halt 2: full-lane static look-alike, vanishes after the
        # timeout + cooldown so the robot can reach the next spot.
        dict(cx=HALT2_X, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
             t0=NEG_INF, t1=HALT2_T1),
        # Halt 3: persistent full-lane static look-alike at the next
        # spot, appears when the robot is already in front of it.
        dict(cx=HALT3_X, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
             t0=HALT3_T0, t1=float("inf")),
    ],
    strips=[],
)


class SheepAnchorAllTimeoutsTests(unittest.TestCase):
    """Every timeout (full OR halved) anchors its resting-object spot;
    the next same-spot re-latch is suppressed (Fix B x Fix C)."""

    def test_01_halved_timeout_anchors_and_suppresses_same_spot_hold4(self):
        recs, ctrl = decay_mod.run_scene(
            SCENE, N_FRAMES, switches=ON_SW, return_ctrl=True)
        eps = rehold_mod.wait_episodes(recs)
        print("\n=== every-timeout anchor: halt 3 halved timeout -> no halt 4 ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f"
                  % (shsw, start, end, end - start))
        self.assertGreaterEqual(
            len(eps), 3,
            "A0: halt 1 normal, halt 2 full timeout and halt 3 halved "
            "timeout are expected; episodes=%s" % eps)
        e0, e1, e2 = eps[0], eps[1], eps[2]

        # --------------------------------------------------------------
        # Halt 1 (ep1): real crossing look-alike, short NORMAL release
        # --------------------------------------------------------------
        dur0 = e0[1] - e0[0]
        self.assertGreaterEqual(
            dur0, SHORT_NORMAL[0],
            "A0: halt 1 must actually wait for the crossing; got %.2f s"
            % dur0)
        self.assertLess(
            dur0, SHORT_NORMAL[1],
            "A0: halt 1 must release NORMALLY before the 7.5 s halved "
            "timeout; got %.2f s" % dur0)
        wf0 = decay_mod.wait_frames_of(recs, e0[0])
        self.assertTrue(
            wf0 and all(r["dbg"].get("shdh") == 0 for r in wf0),
            "A0: shdh must be 0 (full limit in effect, halved not armed) "
            "on every halt-1 frame; got %s"
            % [r["dbg"].get("shdh") for r in wf0[:5]])
        self.assertEqual(
            int(wf0[-1]["dbg"].get("shb", 0)), 0,
            "A0: halt 1 must release via the clear corridor (no blocking "
            "cluster on the last waiting frame), not a timeout; shb=%s"
            % wf0[-1]["dbg"].get("shb"))

        # --------------------------------------------------------------
        # Halt 2 (ep2): FULL 15.0 s timeout, arms halved, anchors B
        # --------------------------------------------------------------
        dur1 = e1[1] - e1[0]
        self.assertGreaterEqual(
            dur1, FULL_HOLD[0],
            "A1: halt 2 must run the FULL 15.0 s timeout (the normal "
            "release at halt 1 armed nothing); got %.2f s" % dur1)
        self.assertLessEqual(
            dur1, FULL_HOLD[1],
            "A1: halt 2 must end at the 15.0 s timeout; got %.2f s" % dur1)
        wf1 = decay_mod.wait_frames_of(recs, e1[0])
        self.assertTrue(
            wf1 and all(r["dbg"].get("shdh") == 0 for r in wf1),
            "A1: shdh must be 0 (full limit in effect) on every halt-2 "
            "frame; got %s" % [r["dbg"].get("shdh") for r in wf1[:5]])
        self.assertGreaterEqual(
            int(wf1[-1]["dbg"].get("shc", 0)), 1,
            "A1: halt 2 must end at the timeout while the static "
            "look-alike still triggers; shc=%s" % wf1[-1]["dbg"].get("shc"))
        self.assertGreaterEqual(
            int(wf1[-1]["dbg"].get("shb", 0)), 1,
            "A1: halt 2 must end at the timeout with the static "
            "look-alike still blocking; shb=%s" % wf1[-1]["dbg"].get("shb"))

        # Short sub-run ending right after halt 2's timeout release:
        # white-box anchor/decay state at that moment.  The anchor MUST be
        # the halt-2 spot at halt 2's release time (the halt-1 normal
        # release set no anchor) and the halved flag must be armed.
        short_recs, short_ctrl = decay_mod.run_scene(
            SCENE, 250, switches=ON_SW, return_ctrl=True)
        short_eps = rehold_mod.wait_episodes(short_recs)
        self.assertGreaterEqual(len(short_eps), 2,
                                "A1: the 25 s sub-run must contain halt 1 "
                                "and halt 2; episodes=%s" % short_eps)
        se0, se1 = short_eps[0], short_eps[1]
        self.assertGreaterEqual(short_recs[-1]["t"], se1[1] + DT,
                                "A1: the sub-run must cover halt 2's "
                                "timeout release frame")
        anchor_b = short_ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor_b,
            "A1: halt 2's FULL timeout must set the static anchor")
        abx, aby, abt = anchor_b
        self.assertLessEqual(
            abs(abx - HALT2_X), 0.5,
            "A1: the anchor after halt 2 must sit at the halt-2 spot "
            "(%s, 0); got %s" % (HALT2_X, anchor_b))
        self.assertLessEqual(
            abs(aby), 0.5,
            "A1: the anchor after halt 2 must be centred on the lane; "
            "got %s" % (anchor_b,))
        self.assertAlmostEqual(
            abt, se1[1] + DT, delta=0.02,
            msg="A1: the anchor must be stamped at halt 2's timeout "
                "release (t=%.1f), not halt 1's normal release (t=%.1f); "
                "got t=%.3f" % (se1[1] + DT, se0[1] + DT, abt))
        self.assertTrue(
            short_ctrl._sheep_timeout_decay_active,
            "A1: halt 2's timeout must arm the halved limit "
            "(_sheep_timeout_decay_active)")

        # --------------------------------------------------------------
        # Halt 3 (ep3): OTHER spot, HALVED 7.5 s timeout while blocking
        # --------------------------------------------------------------
        self.assertEqual(
            e2[2], 3, "A2: halt 3 must be the third noticed wait; got %s"
            % (e2,))
        # Different world spot: outside the 1.0 m anchor radius of the
        # halt-2 spot, so the halt-2 anchor cannot suppress it.
        self.assertGreater(
            abs(HALT3_X - abx), 1.0,
            "A2: the halt-3 spot must be outside the 1.0 m anchor "
            "radius of the halt-2 spot (halt-2 anchor %.2f, halt-3 "
            "spot %.2f)" % (abx, HALT3_X))
        self.assertGreater(
            e2[0], e1[1] + DT + 8.0 - 1e-9,
            "A2: halt 3 must respect the 8 s trigger cooldown after "
            "halt 2's timeout release (halt-2 release %.1f, halt-3 "
            "latch %.1f)" % (e1[1] + DT, e2[0]))
        dur2 = e2[1] - e2[0]
        self.assertGreaterEqual(
            dur2, HALF_HOLD[0],
            "A2: halt 3 at the other spot must run the 7.5 s HALVED "
            "timeout (the halved limit was armed by halt 2's timeout "
            "and not reset: own odom since that release < 20 m); got "
            "%.2f s" % dur2)
        self.assertLessEqual(
            dur2, HALF_HOLD[1],
            "A2: halt 3 must end at the 7.5 s halved timeout; got %.2f s"
            % dur2)
        wf2 = decay_mod.wait_frames_of(recs, e2[0])
        self.assertTrue(
            wf2 and all(r["dbg"].get("shdh") == 1 for r in wf2),
            "A2: shdh must be 1 (halved limit in effect) on every halt-3 "
            "frame; got %s" % [r["dbg"].get("shdh") for r in wf2[:5]])
        self.assertGreaterEqual(
            int(wf2[-1]["dbg"].get("shc", 0)), 1,
            "A2: halt 3 must end at the halved timeout while the "
            "look-alike still triggers (temporal timeout); shc=%s"
            % wf2[-1]["dbg"].get("shc"))
        self.assertGreaterEqual(
            int(wf2[-1]["dbg"].get("shb", 0)), 1,
            "A2: halt 3 must end at the halved timeout with the look-alike "
            "still blocking; shb=%s" % wf2[-1]["dbg"].get("shb"))

        # Own odometry between halt 2's release and halt 3's latch is
        # below the 20 m decay reset path (so only the stagger explains
        # the 7.5 s limit at halt 3).
        odom_12 = sum(abs(r["v"]) * DT for r in recs
                      if e1[1] + DT <= r["t"] < e2[0])
        self.assertLess(
            odom_12, 20.0,
            "A2: the 20 m decay reset must not have fired before halt 3; "
            "covered %.1f m" % odom_12)

        # --------------------------------------------------------------
        # Anchor overwrite: the HALVED timeout anchored the halt-3 spot
        # --------------------------------------------------------------
        anchor_x = ctrl._sheep_static_anchor
        ax, ay, at = anchor_x
        self.assertLessEqual(
            abs(ax - HALT3_X), 0.5,
            "A3: the halt-3 HALVED timeout must re-anchor the static "
            "anchor to the halt-3 spot (%s, 0); got %s"
            % (HALT3_X, anchor_x))
        self.assertLessEqual(
            abs(ay), 0.5,
            "A3: the halt-3 anchor must be centred on the lane; got %s"
            % (anchor_x,))
        self.assertAlmostEqual(
            at, e2[1] + DT, delta=0.02,
            msg="A3: the anchor must be stamped at halt 3's HALVED "
                "timeout release (t=%.1f); got t=%.3f"
                % (e2[1] + DT, at))

        # --------------------------------------------------------------
        # Halt 4 must be suppressed at exactly the same pose (no wait,
        # shsx evidence, expected total hold time)
        # --------------------------------------------------------------
        self.assertGreaterEqual(
            recs[-1]["t"], e2[1] + DT + 8.0 + HALF_HOLD[1],
            "A4: the 60 s capture must cover the cooldown + a full "
            "would-be halved re-hold (ends %.1f, capture end %.1f)"
            % (e2[1] + DT + 8.0 + HALF_HOLD[1], recs[-1]["t"]))
        self.assertEqual(
            len(eps), 3,
            "A4: exactly THREE holds are expected (halt 1 normal, halt "
            "2 full timeout, halt 3 halved timeout; the same-spot halt 4 "
            "must be suppressed by the halt-3 anchor); episodes=%s" % eps)
        post_wait = [r for r in recs
                     if r["t"] > e2[1] and int(r["dbg"].get("shw", 0)) == 1]
        self.assertEqual(
            len(post_wait), 0,
            "A4: no wait after halt 3 is allowed (halt 4 at the SAME "
            "pose must be anchor-suppressed); got %d waiting frames "
            "starting t=%.1f"
            % (len(post_wait), post_wait[0]["t"] if post_wait else -1))
        sup = [r for r in recs
               if r["t"] >= e2[1] + DT + 8.0
               and int(r["dbg"].get("shsx", 0)) == 1]
        self.assertGreater(
            len(sup), 0,
            "A4: the halt-3 anchor must visibly suppress the same-spot "
            "re-latch after the 8 s cooldown (shsx frames); got none")
        # Same pose: the robot at the suppression frames stays at the
        # halt-3 latch pose (the persistent look-alike pins it).
        pose3 = [r for r in recs
                 if abs(r["t"] - e2[0]) < 1e-9][0]["pose"]
        for r in sup[:5]:
            self.assertLessEqual(
                abs(float(r["pose"][0]) - float(pose3[0])), 0.02,
                "A4: the suppression frame t=%.1f must be at the halt-3 "
                "pose (x %.3f vs %.3f)" % (r["t"], r["pose"][0], pose3[0]))
            self.assertLessEqual(
                abs(float(r["pose"][1]) - float(pose3[1])), 0.02,
                "A4: the suppression frame t=%.1f must be at the halt-3 "
                "pose (y %.3f vs %.3f)" % (r["t"], r["pose"][1], pose3[1]))
            self.assertLessEqual(
                abs(float(r["pose"][2]) - float(pose3[2])), 0.02,
                "A4: the suppression frame t=%.1f must be at the halt-3 "
                "pose (yaw %.3f vs %.3f)" % (r["t"], r["pose"][2], pose3[2]))
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1, 2, 3},
            "A4: exactly three noticed waits (halt 4 suppressed, not "
            "counted); got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        total = rehold_mod.total_wait_s(recs)
        self.assertGreaterEqual(
            total, TOTAL_HOLD[0],
            "A4: expected total hold time = halt 1 + halt 2 + halt 3 "
            "(~27.4 s); got %.2f s" % total)
        self.assertLessEqual(
            total, TOTAL_HOLD[1],
            "A4: expected total hold time = halt 1 + halt 2 + halt 3 "
            "only (~27.4 s, no halt 4); got %.2f s" % total)

        print("  halt 1 normal   dur=%.2f s (pose x=%.3f)"
              % (dur0, float(recs[0]["pose"][0])))
        print("  halt 2 full     dur=%.2f s anchor@t=%.1f (%.2f, %.2f)"
              % (dur1, abt, abx, aby))
        print("  halt 3 halved   dur=%.2f s anchor@t=%.1f (%.2f, %.2f)"
              % (dur2, at, ax, ay))
        print("  halt 4 suppressed: shsx frames=%d, total hold=%.2f s"
              % (len(sup), total))


if __name__ == "__main__":
    unittest.main(verbosity=2)
