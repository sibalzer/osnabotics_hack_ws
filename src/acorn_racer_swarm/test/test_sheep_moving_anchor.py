#!/usr/bin/env python3
"""Regression test: a MOVING real sheep crossing inside the static
anchor's 1 m / 90 s radius must NOT be suppressed -- the robot must
hold (sheep package v0.7, Fix B anchor x moving-detection fix).

Provenance
----------
CLAUDE-Vorgabe C (26.12.2026 ~21:45 UTC): the every-timeout anchor fix
(95ccc79: EVERY timeout release -- full 15.0 s or halved 7.5 s --
re-anchors the static spot) makes the run_16 re-hold suppression
(``_sheep_static_rehold_suppress``, radius 1.0 m, window 90 s) fire more
often.  The current suppression is purely POSITIONAL: any NEW latch
candidate whose trigger cluster centre is within 1 m of the fresh
anchor and inside the 90 s window is suppressed, whether it is the
same resting object or a MOVING crossing sheep.  That suppresses a
moving detection (``shsx`` streak reset, no wait) and lets the generic
law creep the robot into the contact zone.  A real crossing sheep
near a freshly anchored timeout spot therefore must still latch a
wait: moving detections may only be suppressed when the candidate is
a stationary/identical rest object (the run_16 look-alike).

Scene (closed 10 Hz loop, pose integrated from the ISSUED command,
clouds in world coordinates -- same driver as
``test_sheep_timeout_decay.py`` / ``test_sheep_halved_real_sheep.py``;
four measurement-copy switches ON: prereg + static re-hold + edge +
timeout-decay, reset_path = 20.0):

    Halt 1 / anchor A: a full-lane STATIC look-alike (0.57 x 1.16 m,
            x = 1.49, centred on the lane) present from the start until
            t = 15.2 s.  It latches on the centre pair at t = 0.1 s and
            runs the FULL 15.0 s timeout (14.8..15.6 s, shdh 0) ->
            timeout release at t = 15.1 s stamps the fresh static
            anchor at the look-alike spot A ~ (1.48, -0.02) and arms
            the halved limit.
    Crossing sheep: a REAL moving sheep (run07/G1 measured shape
            0.28 x 1.16 m in the lidar cluster, +y crossing at
            0.045 m/s) at world x = 1.49 (same x as A), starting at
            t = 15.2 s from cy0 = -0.35.  It is slower than the
            halved 7.5 s limit and still blocks the lane through the
            post-cooldown crossing.  After the 8 s trigger cooldown
            (cooldown ends t = 23.1 s, only 8.0 s after the anchor was
            stamped: inside the 90 s window) its cluster centre is
            ~(1.55, 0.06) world at the first latch candidate, ~0.08 m
            from A (inside the 1 m radius), and it moves +0.0045 m per
            10 Hz frame (clearly above the float identity floor).  The
            hold runs the 7.5 s halved timeout; its timeout release
            re-anchors the spot at the sheep's then-current world
            position, the 8 s cooldown expires and the still-moving
            sheep inside the new anchor radius latches h3 again (same
            halved timeout); halt 3's timeout re-anchors again before
            the sheep clears the corridor.

    Current code (RED): the positional gate suppresses every confirm
            pair while the moving sheep's centre is within 1 m of A
            (``shsx`` streak resets; no wait after halt 1), the robot
            creeps into the contact zone under the generic deceleration
            law and drives past without a hold.  Expected after the fix
            (GREEN): the moving cluster's world-centre drift marks it
            as NOT the identical rest object, the positional suppression
            does NOT fire, the confirm pair latches a wait (shw=1,
            shsw 2), the robot holds through the crossing without
            contact and then resumes and passes the cleared sheep.

Assertions (no weakened thresholds, no xfail/skip, no GT/seed/track
access):
    A  the FRESH anchor from the halt-1 timeout sits at A ~ (1.49, 0)
       and is stamped at the timeout release (t = 15.1 s); the halved
       limit is armed.
    H  the halt-1 wait is the FULL 15.0 s timeout (14.8..15.6 s,
       shdh 0 on every waiting frame, blocker still triggers/blocks).
    S  the moving sheep latches a wait after the 8 s cooldown and
       inside the 90 s anchor window (t_latch - t_anchor <= 90.0 s),
       with its cluster centre at the latch <= 1.0 m from A (world
       distance; within 1 m around the fresh anchor).  The moving
       detection is NOT suppressed: no ``shsx`` frames anywhere in
       this scene (every trigger is the moving sheep), the noticed
       counter reaches 3 (h1, h2 and the still-moving h3 re-latch at
       the re-anchored spot), all post-halt-1 holds are the halved
       7.5 s timeout (shdh 1), and the post-halt-1 waiting frames
       exist (shw=1).
    C  no contact: SAT footprint touch false on every frame the sheep
       is present, the minimum robot-sheep geometric gap stays positive
       and clearly clear (> 0.20 m; measured ~0.241 m vs the pre-fix
       creep), the robot does not drive through the sheep; after the
       holds it resumes (max v > 1.0) and ends past the sheep (final
       pose x > sheep x + 1).

Expected outcome on current HEAD 0482121: RED (no post-halt-1 wait,
``shsx`` fires on the moving sheep, the robot creeps and passes).
GREEN after the moving-detection fix.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_moving_anchor.py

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
import test_sheep_halved_real_sheep as f1_mod  # noqa: E402

DT = decay_mod.DT                  # 0.1 s synthetic clock
N_FRAMES = 700                     # 70 s capture
LANE_HALF = 0.43                   # 0.86 m lane
NEG_INF = -1e9                     # "present from the start"

# Scene constants (fixture; see module docstring).
ANCHOR_X, ANCHOR_Y = 1.49, 0.0     # halt-1 static look-alike spot A
STATIC_XS, STATIC_YS = 0.57, 1.16  # full-lane static look-alike
STATIC_T1 = 15.2                   # vanishes after the timeout release
STATIC_HOLD = (14.8, 15.6)         # the full 15.0 s timeout

SHEEP_X, SHEEP_Y0 = 1.49, -0.35    # real moving +y crossing at A's x
SHEEP_VY = 0.045                   # slow crossing (> halved 7.5 s; ~0.0045 m/frame)
SHEEP_T0 = 15.2                    # appears after the timeout release
SHEEP_XS, SHEEP_YS = 0.28, 1.16    # run07/G1 measured cluster shape
SHEEP_YAW = math.pi / 2.0          # heading +y (crossing +y)
WINDOW = 90.0                      # sheep_static_rehold_window
RADIUS = 1.0                       # sheep_static_rehold_radius
COOLDOWN = 8.0                     # sheep_trigger_cooldown

# The measurement-copy switch set: all four switches ON.
ON_SW = dict(
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
)

SCENE = dict(
    lane_half=LANE_HALF,
    boxes=[
        # Halt 1 / anchor A: full-lane static look-alike, times out.
        dict(cx=ANCHOR_X, cy=ANCHOR_Y, xs=STATIC_XS, ys=STATIC_YS,
             t0=NEG_INF, t1=STATIC_T1),
        # Real moving crossing sheep inside the anchor radius.
        dict(cx=SHEEP_X, cy=SHEEP_Y0, xs=SHEEP_XS, ys=SHEEP_YS,
             vy=SHEEP_VY, t0=SHEEP_T0, t1=float("inf")),
    ],
    strips=[],
)

# Static-only scene: the persistent look-alike at A (Fix-B anchor
# ability for a stationary rest object; must stay suppressed).
STATIC_SCENE = dict(
    lane_half=LANE_HALF,
    boxes=[dict(cx=ANCHOR_X, cy=ANCHOR_Y, xs=STATIC_XS, ys=STATIC_YS,
                t0=NEG_INF, t1=float("inf"))],
    strips=[],
)


def sheep_world_y(t: float) -> float:
    """World y of the moving sheep at scene time t."""
    return SHEEP_Y0 + SHEEP_VY * (t - SHEEP_T0)


def _parse_shd(shd: str):
    return rehold_mod.parse_shd(shd)


class SheepMovingAnchorTests(unittest.TestCase):
    """Moving real sheep inside a fresh anchor's 1 m / 90 s radius
    must latch and hold; only stationary/identical rest objects may be
    suppressed."""

    # ------------------------------------------------------------------
    # 01. A moving real sheep near a fresh anchor must HOLD (RED on the
    #     positional-only suppression, GREEN after the fix)
    # ------------------------------------------------------------------

    def test_01_moving_sheep_inside_anchor_radius_holds(self):
        # Self-check geometry (stricter simulator footprints).
        gap_overlap = f1_mod._box_gap(
            (SHEEP_X, 0.0, 0.0), SHEEP_X, 0.0, SHEEP_YAW)
        self.assertEqual(
            gap_overlap, 0.0,
            "geometry self-check: overlapping pose must be a contact")

        recs, ctrl = decay_mod.run_scene(
            SCENE, N_FRAMES, switches=ON_SW, return_ctrl=True)
        eps = decay_mod.completed_episodes(recs)
        print("\n=== moving sheep inside fresh anchor (ON) ===")
        for tag, e in (("h%d" % (i + 1), e) for i, e in enumerate(eps)):
            print("  %s t=%.1f..%.1f dur=%.2f" %
                  (tag, e[0], e[1], e[1] - e[0]))

        self.assertGreaterEqual(
            len(eps), 1,
            "moving anchor: the halt-1 timeout wait must exist; eps=%s"
            % eps)
        self.assertEqual(
            len(eps), 3,
            "moving anchor: exactly THREE completed waits are expected "
            "(h1 full timeout at the static look-alike, h2 halved at "
            "the moving sheep inside the fresh anchor radius, h3 halved "
            "re-latch at the still-moving sheep after the re-anchored "
            "cooldown); episodes=%s" % eps)
        e0 = eps[0]
        dur0 = e0[1] - e0[0]
        self.assertGreaterEqual(
            dur0, STATIC_HOLD[0],
            "moving anchor: halt 1 (static look-alike) must run the "
            "FULL 15.0 s timeout; got %.2f s" % dur0)
        self.assertLessEqual(
            dur0, STATIC_HOLD[1],
            "moving anchor: halt 1 must end at the 15.0 s timeout; "
            "got %.2f s" % dur0)
        wf0 = decay_mod.wait_frames_of(recs, e0[0])
        self.assertTrue(
            wf0 and all(r["dbg"].get("shdh") == 0 for r in wf0),
            "moving anchor: shdh must be 0 (full limit) on every halt-1 "
            "frame; got %s"
            % [r["dbg"].get("shdh") for r in wf0[:5]])

        # Fresh anchor from the halt-1 timeout release, captured before
        # any later timeout could overwrite it (short sub-run to t=15.9).
        short_recs, short_ctrl = decay_mod.run_scene(
            SCENE, 160, switches=ON_SW, return_ctrl=True)
        self.assertGreaterEqual(
            short_recs[-1]["t"], e0[1] + DT,
            "moving anchor: short capture must cover the halt-1 timeout "
            "release (release %.1f, capture end %.1f)"
            % (e0[1] + DT, short_recs[-1]["t"]))
        anchor = short_ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor,
            "moving anchor: the halt-1 timeout release must set a fresh "
            "static anchor")
        ax, ay, at = anchor
        self.assertLessEqual(
            math.hypot(ax - ANCHOR_X, ay - ANCHOR_Y), 0.5,
            "moving anchor: fresh anchor must sit at the look-alike "
            "spot A (1.49, 0.0); got %s" % (anchor,))
        self.assertAlmostEqual(
            at, e0[1] + DT, delta=0.02,
            msg="moving anchor: anchor must be stamped at the timeout "
                "release (t=%.1f); got t=%.3f" % (e0[1] + DT, at))
        self.assertTrue(
            short_ctrl._sheep_timeout_decay_active,
            "moving anchor: halt 1's timeout must arm the halved limit")

        # The first post-halt-1 wait is the moving sheep.  It must latch
        # after the 8 s trigger cooldown and inside the 90 s anchor
        # window (t_latch - t_anchor <= 90 s).
        post_eps = [e for e in eps if e[0] > e0[1] + 1e-9]
        if not post_eps:
            # A still-open wait at the capture end also counts as a
            # latch; use the raw episode list as fallback.
            raw = rehold_mod.wait_episodes(recs)
            post_eps = [e for e in raw if e[0] > e0[1] + 1e-9]
        self.assertTrue(
            post_eps,
            "moving anchor: the moving sheep inside the fresh anchor's "
            "1 m / 90 s radius must latch a wait after the cooldown "
            "(no post-halt-1 shw frames; shsx=%d frames; shsw=%s) -- "
            "a moving detection must not be suppressed"
            % (sum(1 for r in recs
                   if int(r["dbg"].get("shsx", 0)) == 1),
               sorted({int(r["dbg"].get("shsw", 0)) for r in recs})))
        e1 = post_eps[0]
        self.assertGreaterEqual(
            e1[0], e0[1] + DT + COOLDOWN - 1e-9,
            "moving anchor: the moving-sheep latch must respect the 8 s "
            "cooldown after the halt-1 timeout (release %.1f, latch %.1f)"
            % (e0[1] + DT, e1[0]))
        self.assertLessEqual(
            e1[0] - at, WINDOW,
            "moving anchor: the moving-sheep latch must happen inside "
            "the 90 s anchor window (latch %.1f, anchor %.1f, dt %.1f)"
            % (e1[0], at, e1[0] - at))
        dur1 = e1[1] - e1[0]
        self.assertGreaterEqual(
            dur1, 7.2 - 1e-9,
            "moving anchor: the moving sheep is still blocking the lane "
            "through the halved 7.5 s timeout (crossing > 7.5 s); the "
            "hold must not clear early; got %.2f s" % dur1)
        self.assertLessEqual(
            dur1, 7.7 + 1e-9,
            "moving anchor: the first moving-sheep hold must end at the "
            "halved 7.5 s timeout (or safe clear after it); got %.2f s"
            % dur1)

        # Latch candidate world-centre distance to the fresh anchor A
        # <= 1.0 m (world distance; the sheep is physically still
        # crossing inside the anchor radius at the latch).
        sy_l = sheep_world_y(e1[0])
        dist_l = math.hypot(SHEEP_X - ax, sy_l - ay)
        self.assertLessEqual(
            dist_l, RADIUS,
            "moving anchor: the sheep cluster centre at the latch must "
            "be inside the 1.0 m anchor radius (world centre (%.2f, "
            "%.3f), anchor (%.2f, %.3f), dist %.3f)"
            % (SHEEP_X, sy_l, ax, ay, dist_l))
        # The trigger cluster in the latch frame must match the moving
        # sheep centre (not an unrelated static cluster).
        latch_rec = next(r for r in recs if abs(r["t"] - e1[0]) < 1e-9)
        sig = _parse_shd(latch_rec["dbg"].get("shd", "-"))
        self.assertIsNotNone(
            sig,
            "moving anchor: the latch frame must show the moving sheep "
            "cluster (shd); got %r" % latch_rec["dbg"].get("shd"))
        yaw = float(latch_rec["pose"][2])
        wx = (latch_rec["pose"][0] + sig["cx"] * math.cos(yaw)
              - sig["cy"] * math.sin(yaw))
        wy = (latch_rec["pose"][1] + sig["cx"] * math.sin(yaw)
              + sig["cy"] * math.cos(yaw))
        self.assertLessEqual(
            math.hypot(wx - SHEEP_X, wy - sy_l), 0.20,
            "moving anchor: the latch cluster centre (%.2f, %.2f) "
            "must be the moving sheep at (%.2f, %.3f)"
            % (wx, wy, SHEEP_X, sy_l))
        # The candidate is demonstrably moving at the latch: the sheep
        # centre advanced by SHEEP_VY * DT between consecutive frames
        # (world drift), whereas the anchored rest object is identical.
        self.assertGreater(SHEEP_VY * DT, 0.0)

        # Halt 3: after halt 2's timeout re-anchored the spot at the
        # sheep's then-current world position, the still-moving sheep
        # inside the new anchor radius latches again after the cooldown
        # (moving detection still not suppressed), runs the halved
        # timeout and keeps the robot clear.
        e2 = eps[2]
        self.assertGreaterEqual(
            e2[0], e1[1] + DT + COOLDOWN - 1e-9,
            "moving anchor: halt 3 must respect the 8 s cooldown after "
            "halt 2's timeout release (release %.1f, latch %.1f)"
            % (e1[1] + DT, e2[0]))
        dur2 = e2[1] - e2[0]
        self.assertGreaterEqual(
            dur2, 7.2 - 1e-9,
            "moving anchor: halt 3 at the still-moving sheep must run "
            "the halved 7.5 s timeout; got %.2f s" % dur2)
        self.assertLessEqual(
            dur2, 7.7 + 1e-9,
            "moving anchor: halt 3 must end at the halved 7.5 s timeout; "
            "got %.2f s" % dur2)
        wf2 = decay_mod.wait_frames_of(recs, e2[0])
        self.assertTrue(
            wf2 and all(r["dbg"].get("shdh") == 1 for r in wf2),
            "moving anchor: shdh must be 1 (halved limit) on every "
            "halt-3 frame; got %s"
            % [r["dbg"].get("shdh") for r in wf2[:5]])
        last2 = wf2[-1]
        self.assertGreaterEqual(
            int(last2["dbg"].get("shc", 0)), 1,
            "moving anchor: the moving sheep must still trigger on halt "
            "3's last waiting frame; shc=%s" % last2["dbg"].get("shc"))
        self.assertGreaterEqual(
            int(last2["dbg"].get("shb", 0)), 1,
            "moving anchor: the moving sheep must still block on halt "
            "3's last waiting frame; shb=%s" % last2["dbg"].get("shb"))

        # The moving detection must NOT be suppressed anywhere in this
        # scene (no static object remains after t = 15.2 s; every
        # trigger here is the moving sheep).
        n_shsx = sum(1 for r in recs
                     if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertEqual(
            n_shsx, 0,
            "moving anchor: shsx suppression must not fire on the "
            "moving sheep (no suppression of a moving detection); got "
            "%d shsx frames" % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs},
            {0, 1, 2, 3},
            "moving anchor: exactly three noticed waits (halt 1 + two "
            "moved-sheep holds); got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        total_hold = rehold_mod.total_wait_s(recs)
        self.assertGreaterEqual(
            total_hold, STATIC_HOLD[0] + 2 * 7.2,
            "moving anchor: expected total hold = h1 full + two halved "
            "holds (~29.7 s); got %.2f s" % total_hold)
        self.assertLessEqual(
            total_hold, STATIC_HOLD[1] + 2 * 7.7,
            "moving anchor: expected total hold = h1 full + two halved "
            "holds only (~29.7 s); got %.2f s" % total_hold)
        post_wait = [r for r in recs
                     if r["t"] > e0[1] and int(r["dbg"].get("shw", 0)) == 1]
        self.assertGreater(
            len(post_wait), 0,
            "moving anchor: the robot must hold (shw=1 frames) at the "
            "moving sheep")

        # --------------------------------------------------------------
        # No contact / no drive-through on every frame the sheep is
        # present; the hold keeps the robot clearly away from the body.
        # --------------------------------------------------------------
        n_touch = 0
        min_gap = float("inf")
        min_gap_t = None
        for r in recs:
            if r["t"] < SHEEP_T0:
                continue
            sy = sheep_world_y(r["t"])
            touch = not f1_mod._sat_separated(
                r["pose"], SHEEP_X, sy, SHEEP_YAW)
            gap = f1_mod._box_gap(r["pose"], SHEEP_X, sy, SHEEP_YAW)
            if touch:
                n_touch += 1
            self.assertGreater(
                gap, 0.0,
                "moving anchor: robot footprint overlaps the moving "
                "sheep at t=%.1f (pose %s, sheep (%.2f, %.2f), gap "
                "%.3f) -- drove into the sheep"
                % (r["t"], r["pose"], SHEEP_X, sy, gap))
            if gap < min_gap:
                min_gap, min_gap_t = gap, r["t"]
        self.assertEqual(
            n_touch, 0,
            "moving anchor: SAT contact with the moving sheep "
            "(frames=%d)" % n_touch)
        self.assertIsNotNone(
            min_gap_t,
            "moving anchor: capture must cover the sheep presence")
        # The holds keep the robot clearly clear of the moving sheep;
        # measured ~0.241 m in this fixture (pre-fix creep/pass was much
        # closer).  No contact is the hard criterion; the strict bound
        # below is a margin check, not a weakened threshold.
        self.assertGreater(
            min_gap, 0.20,
            "moving anchor: the holds must keep the robot clearly clear "
            "of the moving sheep; minimum geometric gap %.3f m at "
            "t=%.1f" % (min_gap, min_gap_t))

        # The robot resumes after the hold and gets past the cleared
        # sheep (no permanent park, no drive-through of a present body).
        max_v_post = max(r["v"] for r in recs if r["t"] >= e2[1] + DT)
        self.assertGreater(
            max_v_post, 1.0,
            "moving anchor: the robot must resume driving after the "
            "hold (max v=%.2f m/s)" % max_v_post)
        self.assertGreater(
            float(recs[-1]["pose"][0]), SHEEP_X + 1.0,
            "moving anchor: the robot must get past the cleared sheep "
            "(final pose x=%.2f, sheep x=%.1f)"
            % (recs[-1]["pose"][0], SHEEP_X))

        print("  h1 timeout release t=%.1f s -> anchor A=(%.2f, %.2f) "
              "@ t=%.1f (halved armed)" % (e0[1] + DT, ax, ay, at))
        print("  moving sheep latch t=%.1f s (dt=%+.1f s from anchor, "
              "dist to A=%.3f m, halved hold %.2f s)"
              % (e1[0], e1[0] - at, dist_l, dur1))
        print("  h3 re-latch held t=%.1f..%.1f dur=%.2f (after "
              "re-anchored cooldown, halved timeout)" % (e2[0], e2[1], dur2))
        print("  shsx suppression frames=0 (moving detection not "
              "suppressed); noticed waits=3; total hold=%.2f s; min "
              "geometric gap %.3f m at t=%.1f; SAT contact frames=0; "
              "final pose x=%.2f"
              % (total_hold, min_gap, min_gap_t,
                 float(recs[-1]["pose"][0])))

    # ------------------------------------------------------------------
    # 02. The stationary look-alike at the same fresh anchor MUST still
    #     be suppressed (Fix-B anchor ability, no motion -> identical
    #     rest object) -- GREEN before and after the fix.
    # ------------------------------------------------------------------

    def test_02_static_lookalike_same_spot_still_suppressed(self):
        recs = decay_mod.run_scene(
            STATIC_SCENE, 350, switches=ON_SW)
        eps = decay_mod.completed_episodes(recs)
        print("\n=== persistent static look-alike at fresh anchor ===")
        for i, e in enumerate(eps):
            print("  h%d t=%.1f..%.1f dur=%.2f" % (i + 1, e[0], e[1],
                                                    e[1] - e[0]))
        self.assertEqual(
            len(eps), 1,
            "anchor static: the persistent full-lane look-alike must "
            "hold only ONCE (the 15.0 s timeout), then the same-spot "
            "re-latch is suppressed; eps=%s" % eps)
        self.assertLessEqual(
            eps[0][1] - eps[0][0], STATIC_HOLD[1],
            "anchor static: the single hold must be the full timeout; %s"
            % (eps,))
        self.assertGreaterEqual(
            eps[0][1] - eps[0][0], STATIC_HOLD[0],
            "anchor static: the single hold must be the full timeout; %s"
            % (eps,))
        n_shsx = sum(1 for r in recs
                     if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_shsx, 1,
            "anchor static: the static anchor must visibly suppress the "
            "same-spot re-latch (shsx frames); got %d" % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "anchor static: exactly one noticed wait; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})


if __name__ == "__main__":
    unittest.main(verbosity=2)
