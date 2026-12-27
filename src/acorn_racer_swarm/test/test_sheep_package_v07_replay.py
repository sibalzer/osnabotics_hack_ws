#!/usr/bin/env python3
"""Replay test: the four measured "unrecognised sheep" runs of the
v0.7 measurement series, rebuilt as closed-loop fixtures on top of
the sheep package (2d8e4b8 blockerfix port + run_16 re-hold
suppression + the timeout stagger under test here).

Provenance (1 Hz controller logs, series srv_rand96b_v07_b6a17d3)
------------------------------------------------------------------
run_19  seed 996319, 648.0 m, lane 0.84 m, 3 sheep touched: 0.
        The robot meets a STATIC look-alike (cluster
        "n54..n67 xy ~1.5 -1.17..-1.19, xspan 0.56-0.71, yspan
        1.03-1.24") at dist 192.0 and is held by the sheep wait
        again and again at the SAME spot (shsw 2, 3, 4 full 15.0 s
        timeout holds, pose (101.23, -67.82) frozen across the
        159.27-175.12 s hold pair, zero creep; the re-approach
        between the 2nd and 3rd hold threads the narrow gap, 0.85 m
        in ~5 s).  Total shw 47+ s.
run_44  seed 996344, 723.2 m, lane 1.04 m.  One timeout-class hold
        (shsw 1, 134.46-152.28 s window, cluster
        "n36 xy 2.60 -1.28 0.52 0.83" -- |cy| 1.28, just inside the
        1.35 m close band, off-lane on the -y side; the robot creeps
        v 0.69 -> 1.27, free 1.5 -> 2.0, dist +1.1 m).
run_71  seed 996371, 796.8 m, lane 1.14 m.  A short moving wait
        (shsw 1, 93.52-95.62 s, v 2.85), then THREE full 15.0 s
        timeout holds at the same spot (shsw 2/3/4, cluster
        "n37..n46 xy ~3.6 -0.37, xspan 0.46-0.47, yspan 1.23-1.25";
        the 2nd hold pair has the pose AND dist frozen:
        (215.61, 51.79) / 283.8 at both 121.71 s and 136.28 s).
        Total shw 47+ s.
run_49  seed 996349, 608.0 m, lane 0.82 m.  Three SHORT early-
        release holds (measured first cluster
        "n46 xy 4.29 -1.09 0.20 1.18", holds < 12 s: the candidates
        vanish / clear the corridor before the 15.0 s limit -- the
        normal-release path the stagger must not touch).

Fixture convention (same closed 10 Hz driver as
test_sheep_static_rehold.py / test_sheep_timeout_decay.py: pose
integrated from the ISSUED command, clouds in world coords):
the measured boxes sit partially OFF-ROAD in a straight lane, so
the measured pinning (the robot re-holds the same spot and cannot
get past) is rebuilt IN-LANE: a full-lane-blocking box (y_span
closes the lane inside the cluster gates: yspan <= 1.35 m, aspect
yspan/xspan >= 1.55, xspan <= 0.72 m) plus, where the measured
box left a threadable gap, a curb strip (z 0.30/0.40: planner-
visible, never a sheep cluster).  run_71 keeps the threadable +y
gap (0.315 m) on purpose: the drift box must OPEN the lane.  The
deviation from the measured off-road geometry is documented in the
external report (the fixture pins the same spot, the same hold
structure, the same cadence -- in a self-contained lane).

Replay targets (ON run, total shw in the fixture)
--------------------------------------------------
run_19  <= 17 s   (fixture: the single 15.0 s hold; the measured
                  first hold carries a ~2-3 s transient not in
                  the fixture, so the real total is ~17.2-17.6 s --
                  KNIFE EDGE, documented)
run_44  <= 24 s   (fixture: the single 15.0 s hold; the parent
                  report's "2 full holds" = 30.7 s is the
                  pathology the anchor removes)
run_71  <= 30 s   (fixture: normal release ~12.5 s + the single
                  15.0 s hold = ~27.5 s; if the 1st hold were
                  counted as a timeout-class 15.0 s the total
                  would be ~30.6 s -- the normal release is what
                  keeps it under the target, documented)

OFF runs pin the LEGACY structure (the base pathology the package
removes); ON runs pin the targets + the switch evidence (shsx
suppression frames, shdh halved-limit marker, episode counts).
Where the switch changes nothing (run_49: no timeout, no anchor,
no halved limit; G1: one true crossing), OFF and ON must be frame-
identical on (v, w) plus the debug dict minus the ON-only keys
(shpr/shsx/shdh -- see filtered_dbg).

Test map (OFF tests before ON tests alphabetically)
---------------------------------------------------
    R19  (01/02)  full-lane pinning spot: OFF >= 3 full 15.0 s
                  timeout holds (>= 44.6 s total, ~8.2 s cadence);
                  ON exactly one 15.0 s hold (<= 17 s), every
                  would-be re-latch suppressed (shsx), one noticed
                  wait (shsw 1).
    R44  (03/04)  the run_44 spot: OFF >= 2 full holds (>= 29.6 s);
                  ON exactly one hold, total <= 24 s, shsx.
    R71  (05/06)  drift box 1 (vy 0.13, +y, [0, 14 s)) clears the
                  lane -> h1 a NORMAL release < 14.85 s (no timeout);
                  static box 2 [14 s, inf) -> h2 the FULL 15.0 s
                  (the normal release disarmed... rather, never
                  armed the halved limit); OFF loops [~12.5, 15.0,
                  15.0, ...]; ON: the h2 timeout anchors the spot,
                  the 3rd latch is suppressed (shsx) -> exactly two
                  holds, total <= 30 s.  The halved limit is armed
                  by h2's timeout but NEVER CONSUMED (the anchor
                  layer wins the 3rd latch) -- shdh stays 0 on both
                  waits, pinned.
    R49  (07/08)  three static full-lane boxes, each visible only
                  in a window around the robot's arrival (fixture
                  windows [0, 9.5) / [12.0, 21.5) / [26.0, 34.0);
                  the measured 1 Hz windows are documented in the
                  report): 3 early-release holds, all < 12 s; OFF
                  and ON frame-identical (no timeout -> no anchor,
                  no halved limit; mid-band boxes -> the edge gate
                  is a no-op).
    G1   (09)     a TRUE crossing sheep (run07 shape, +y 0.45 m/s):
                  OFF and ON frame-identical; one hold < 9.0 s;
                  the release happens only AFTER the sheep leaves
                  the centre band (release t >= 4.3 s) -- G3.
    G2   (10)     corner: the pinned spot AND the crossing sheep at
                  the anchor position.  OFF: the pinned spot keeps
                  the free line < 3.5 m, so the wait runs to the
                  15.0 s timeout although the sheep actually
                  crosses (2 full holds -- documented); ON: the
                  timeout anchors the spot, the re-latch (spot and
                  sheep co-cluster there) is suppressed (shsx) ->
                  exactly one hold.

RED state (3277f34 + the 2d8e4b8 port, BEFORE the timeout stagger):
    every ON test fails in the driver with the bridge AssertionError
    (``sheep_timeout_decay_enable`` constructor switch missing);
    every OFF test is GREEN and stays GREEN (bit-identical legacy
    behaviour -- the OFF side is the evidence).

Expected outcome (after the stagger): all GREEN.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_package_v07_replay.py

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

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import core  # noqa: E402  (scripts/core.py)
import test_sheep_static_rehold as rehold_mod  # noqa: E402
import test_sheep_timeout_decay as decay_mod  # noqa: E402

DT = rehold_mod.DT                 # 0.1 s synthetic clock
NEG_INF = -1e9                    # "present from the start"

# The ON switch set of this file: the anchor + the edge gate + the
# timeout stagger.  (The pre-alert switch stays OFF: its shpr debug
# key is written on every frame and its mechanical effect is not part
# of the package being replayed -- the OFF/ON identity below would
# break on the key alone.)
ON_SW = dict(sheep_static_rehold_enable=True,
             sheep_edge_confirm_enable=True,
             sheep_timeout_decay_enable=True)

# ON-only debug keys: the filtered identity surface.  shpr (pre-
# alert marker, every frame with the switch ON), shsx (anchor
# suppression frames), shdh (halved-limit marker, waiting frames).
ON_ONLY_KEYS = ("shpr", "shsx", "shdh")

# run_71 drift-box calibration: vy 0.13 m/s (+y) keeps h1's normal
# release inside (12.0, 14.9) s with ~1.5 s margin at each edge
# (release_t = (sheep_close_y - cy0) / vy + clear_tail_fast =
# 1.72 / vy + 0.3).  The window is 0.11-0.14.
R71_VY = 0.13

# ---------------------------------------------------------------------------
# Scenes (fixture geometry; see the module docstring for the measured
# provenance of each)
# ---------------------------------------------------------------------------

# R19 (lane half 0.42): the measured cluster at robot frame
# (~1.5, -1.18, 0.6 x 1.2) rebuilt as a full-lane pinning spot: the
# box covers y [-0.825, 0.225] of the lane [-0.42, 0.42], the curb
# closes the remaining +y threadable gap y [0.15, 0.42].
R19_SCENE = dict(
    lane_half=0.42,
    boxes=[dict(cx=1.70, cy=-0.30, xs=0.57, ys=1.05,
                t0=NEG_INF, t1=float("inf"))],
    strips=[dict(x0=1.4, x1=2.2, y0=0.15, y1=0.42,
                 t0=NEG_INF, t1=float("inf"))],
)

# R44 (lane half 0.52): the measured cluster at robot frame
# (2.60, -1.28, 0.52 x 0.83) rebuilt in-lane: the box covers
# y [-0.90, 0.30], the curb closes y [0.25, 0.52].
R44_SCENE = dict(
    lane_half=0.52,
    boxes=[dict(cx=1.80, cy=-0.30, xs=0.52, ys=1.20,
                t0=NEG_INF, t1=float("inf"))],
    strips=[dict(x0=1.5, x1=2.3, y0=0.25, y1=0.52,
                 t0=NEG_INF, t1=float("inf"))],
)

# R71 (lane half 0.57): the measured box at robot frame
# (3.59, -0.37, 0.47 x 1.25).  Box 1 drifts +y (vy 0.13) and clears
# the lane at ~12.1 s (|cy| = 1.2) / leaves the close band at
# 1.72 / vy; box 2 (the same shape, static) takes over at 14.0 s.
# The +y gap [0.255, 0.57] = 0.315 m stays THREADABLE (no curb):
# the drift box must open the lane, and the pinned robot (creep
# < 0.3 m) keeps box 2 at trigger range for h2/h3.
R71_SCENE = dict(
    lane_half=0.57,
    # Box 1's t0 is 0.0, NOT NEG_INF: box_at() computes the drift as
    # cy + vy * (t - t0), so an infinite-past t0 with a nonzero vy
    # projects the box a million metres down the lane.
    boxes=[dict(cx=3.59, cy=-0.37, xs=0.47, ys=1.25, vy=R71_VY,
                t0=0.0, t1=14.0),
           dict(cx=3.59, cy=-0.37, xs=0.47, ys=1.25,
                t0=14.0, t1=float("inf"))],
    strips=[],
)

# R49 (lane half 0.41): three static full-lane boxes (yspan 1.10
# closes the 0.82 m lane), each visible only in a window around the
# robot's arrival (fixture windows computed on the fixture timeline
# with holds: the robot stops at the latch, the box vanishes, the
# wait releases via the free line after clear_time 2.5 s).
R49_BOX_XS = (4.0, 14.0, 24.0)
R49_WINDOWS = ((0.0, 9.5), (12.0, 21.5), (26.0, 34.0))
R49_SCENE = dict(
    lane_half=0.41,
    boxes=[dict(cx=x, cy=0.0, xs=0.57, ys=1.10,
                t0=t0, t1=t1)
           for x, (t0, t1) in zip(R49_BOX_XS, R49_WINDOWS)],
    strips=[],
)

# G1 (lane half 0.43): the TRUE crossing sheep (run07 measured shape
# n65 xy 3.25 -0.81 0.28 1.16), moving +y 0.45 m/s from the start.
G1_SCENE = dict(
    lane_half=0.43,
    # t0 0.0 (not NEG_INF): the drift is measured from the frame clock
    # (box_at uses cy + vy * (t - t0)).
    boxes=[dict(cx=3.25, cy=-0.81, xs=0.28, ys=1.16, vy=0.45,
                t0=0.0, t1=float("inf"))],
    strips=[],
)

# G2 (lane half 0.43): the corner.  The pinned spot (a full-lane
# box at the anchor position) from the start, and the TRUE crossing
# sheep at the SAME x (1.49) from 20 s on.
G2_SCENE = dict(
    lane_half=0.43,
    boxes=[dict(cx=1.49, cy=0.0, xs=0.57, ys=1.16,
                t0=NEG_INF, t1=float("inf")),
           dict(cx=1.49, cy=-0.81, xs=0.28, ys=1.16, vy=0.45,
                t0=20.0, t1=float("inf"))],
    strips=[],
)

# Frame counts (OFF and ON run of each scene): 6700 frames total,
# ~60-70 s of CPU at the suite's single-threaded rate.
N_R19, N_R44, N_R71 = 700, 700, 700
N_R49, N_G1, N_G2 = 500, 300, 450

# The full-hold bounds a 15.0 s timeout produces in wait_episodes()
# (14.9 s = 150 waiting frames; the release frame is already shw 0).
FULL_HOLD = (14.8, 15.6)


def run_scene(scene: dict, n_frames: int,
              switches: dict | None = None):
    """The decay file's driver (RED bridge included)."""
    return decay_mod.run_scene(scene, n_frames, switches=switches)


def completed_episodes(recs) -> list:
    return decay_mod.completed_episodes(recs)


def closed_episodes(recs) -> list:
    """All wait episodes, minus a hold still open at the scene's end.
    (Unlike completed_episodes(), short holds are kept: a true crossing
    hold of ~4-6 s is exactly what G1 pins.)"""
    eps = rehold_mod.wait_episodes(recs)
    if int(recs[-1]["dbg"].get("shw", 0)):
        eps = eps[:-1]
    return eps


def wait_frames_of(recs, start_t: float) -> list:
    return decay_mod.wait_frames_of(recs, start_t)


def total_wait_s(recs) -> float:
    return rehold_mod.total_wait_s(recs)


def filtered_dbg(rec) -> dict:
    """The frame's debug dict minus the ON-only keys -- the OFF/ON
    frame-identity surface."""
    return {k: v for k, v in rec["dbg"].items()
            if k not in ON_ONLY_KEYS}


def shsw_starts(eps) -> set:
    """The shsw counter value at the start of each wait episode
    (wait_episodes() already carries it as the 3rd tuple element)."""
    return {shsw for _, _, shsw in eps}


class SheepPackageV07ReplayTests(unittest.TestCase):
    """The four measured unrecognised-sheep runs replayed on the
    sheep package v0.7 (OFF = the legacy pathology, ON = the
    targets)."""

    # ------------------------------------------------------------------
    # frame identity helper
    # ------------------------------------------------------------------

    def _assert_frame_identity(self, off: list, on: list, tag: str):
        """(v, w) to 9 decimals and the debug dict minus the ON-only
        keys, frame by frame."""
        self.assertEqual(len(off), len(on),
                         "%s: the frame counts must match" % tag)
        for i, (a, b) in enumerate(zip(off, on)):
            self.assertEqual(
                round(a["v"], 9), round(b["v"], 9),
                "%s: frame %d v differs (%r vs %r)"
                % (tag, i, a["v"], b["v"]))
            self.assertEqual(
                round(a["w"], 9), round(b["w"], 9),
                "%s: frame %d w differs (%r vs %r)"
                % (tag, i, a["w"], b["w"]))
            self.assertEqual(
                filtered_dbg(a), filtered_dbg(b),
                "%s: frame %d filtered debug dict differs" % (tag, i))

    def _assert_pinned(self, recs, tag: str, bound: float = 0.5):
        """The fixture pinning: the robot never leaves the spot."""
        self.assertLess(
            recs[-1]["pose"][0], bound,
            "%s: the robot must stay pinned in front of the spot "
            "(pose x %.2f >= %.2f -- the pinning broke)"
            % (tag, recs[-1]["pose"][0], bound))

    def _print_eps(self, tag: str, eps):
        print("\n=== %s ===" % tag)
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f"
                  % (shsw, start, end, end - start))

    # ------------------------------------------------------------------
    # R19. The pinned full-lane spot: OFF loops full 15.0 s timeout
    #       holds; ON takes exactly one hold and suppresses the rest
    # ------------------------------------------------------------------

    def test_01_r19_off_legacy_loop(self):
        recs = run_scene(R19_SCENE, N_R19)
        eps = completed_episodes(recs)
        self._print_eps("R19 OFF (plain constructor)", eps)
        full = [e for e in eps if e[1] - e[0] >= FULL_HOLD[0]]
        self.assertGreaterEqual(
            len(eps), 3,
            "R19-OFF: the pinned spot must re-hold >= 3 times in 70 s "
            "(the base pathology); episodes=%s" % eps)
        self.assertEqual(
            len(full), len(eps),
            "R19-OFF: every completed hold must be the FULL 15.0 s "
            "timeout (no early release on a full-lane blocker); "
            "episodes=%s" % eps)
        for e in eps:
            self.assertLessEqual(e[1] - e[0], FULL_HOLD[1],
                "R19-OFF: a full hold must not exceed 15.6 s; %s" % (e,))
        self.assertGreaterEqual(
            total_wait_s(recs), 44.6,
            "R19-OFF: total shw of 3 full holds must be >= 44.6 s "
            "(the measured run_19 was 47+ s); got %.1f s"
            % total_wait_s(recs))
        for a, b in zip(eps, eps[1:]):
            self.assertGreaterEqual(
                b[0] - a[1], 7.5,
                "R19-OFF: the re-hold cadence must be the 8 s "
                "cooldown + confirm (>= 7.5 s); got %.1f s"
                % (b[0] - a[1]))
        self.assertEqual(shsw_starts(eps), {1, 2, 3},
            "R19-OFF: three noticed waits (shsw 1, 2, 3); got %s"
            % shsw_starts(eps))
        for r in recs:
            for key in ON_ONLY_KEYS:
                self.assertNotIn(
                    key, r["dbg"],
                    "R19-OFF: the ON-only key %r must not appear on "
                    "the plain constructor" % key)
        self._assert_pinned(recs, "R19-OFF")

    def test_02_r19_on_single_hold(self):
        recs = run_scene(R19_SCENE, N_R19, switches=ON_SW)
        eps = completed_episodes(recs)
        self._print_eps("R19 ON (anchor + edge + decay)", eps)
        self.assertEqual(
            len(eps), 1,
            "R19-ON: exactly ONE hold (the anchor suppresses every "
            "later same-spot latch); episodes=%s" % eps)
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], FULL_HOLD[0],
            "R19-ON: the single hold must be the FULL 15.0 s "
            "timeout; got %.2f s" % (e0[1] - e0[0]))
        self.assertLessEqual(e0[1] - e0[0], FULL_HOLD[1],
            "R19-ON: the single hold must not exceed 15.6 s; %s" % (e0,))
        self.assertLessEqual(
            total_wait_s(recs), 17.0,
            "R19-ON: total shw must be <= 17 s (the replay target; "
            "the measured first hold carries a ~2-3 s transient not "
            "in the fixture); got %.1f s" % total_wait_s(recs))
        n_suppress = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_suppress, 1,
            "R19-ON: the anchor gate must visibly suppress the "
            "would-be re-latches (shsx frames); got %d" % n_suppress)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "R19-ON: exactly one noticed wait (the suppressed "
            "attempts must not increment shsw)")
        self._assert_pinned(recs, "R19-ON")

    # ------------------------------------------------------------------
    # R44. The run_44 spot: OFF >= 2 full holds; ON one hold <= 24 s
    # ------------------------------------------------------------------

    def test_03_r44_off_legacy_loop(self):
        recs = run_scene(R44_SCENE, N_R44)
        eps = completed_episodes(recs)
        self._print_eps("R44 OFF (plain constructor)", eps)
        full = [e for e in eps if e[1] - e[0] >= FULL_HOLD[0]]
        self.assertGreaterEqual(
            len(full), 2,
            "R44-OFF: >= 2 FULL 15.0 s timeout holds (the parent "
            "report's '2 full holds' = 30.7 s, the pathology); "
            "episodes=%s" % eps)
        for e in full:
            self.assertLessEqual(e[1] - e[0], FULL_HOLD[1],
                "R44-OFF: a full hold must not exceed 15.6 s; %s" % (e,))
        self.assertGreaterEqual(
            total_wait_s(recs), 2 * FULL_HOLD[0],
            "R44-OFF: total shw of 2 full holds must be >= 29.6 s; "
            "got %.1f s" % total_wait_s(recs))
        for a, b in zip(eps, eps[1:]):
            self.assertGreaterEqual(
                b[0] - a[1], 7.5,
                "R44-OFF: the re-hold cadence must be the 8 s "
                "cooldown + confirm (>= 7.5 s); got %.1f s"
                % (b[0] - a[1]))
        self._assert_pinned(recs, "R44-OFF")

    def test_04_r44_on_single_hold(self):
        recs = run_scene(R44_SCENE, N_R44, switches=ON_SW)
        eps = completed_episodes(recs)
        self._print_eps("R44 ON (anchor + edge + decay)", eps)
        self.assertEqual(
            len(eps), 1,
            "R44-ON: exactly ONE hold (the anchor suppresses every "
            "later same-spot latch); episodes=%s" % eps)
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], FULL_HOLD[0],
            "R44-ON: the single hold must be the FULL 15.0 s "
            "timeout; got %.2f s" % (e0[1] - e0[0]))
        self.assertLessEqual(e0[1] - e0[0], FULL_HOLD[1],
            "R44-ON: the single hold must not exceed 15.6 s; %s" % (e0,))
        self.assertLessEqual(
            total_wait_s(recs), 24.0,
            "R44-ON: total shw must be <= 24 s (the replay target); "
            "got %.1f s" % total_wait_s(recs))
        n_suppress = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_suppress, 1,
            "R44-ON: the anchor gate must visibly suppress the "
            "would-be re-latches (shsx frames); got %d" % n_suppress)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "R44-ON: exactly one noticed wait (the suppressed "
            "attempts must not increment shsw)")
        self._assert_pinned(recs, "R44-ON")

    # ------------------------------------------------------------------
    # R71. Drift box clears the lane (h1 NORMAL release, no timeout)
    #      -> static box holds the FULL 15.0 s (the halved limit was
    #      never armed) -> OFF loops on, ON stops after the anchor
    # ------------------------------------------------------------------

    def test_05_r71_off_loop_after_normal_release(self):
        recs = run_scene(R71_SCENE, N_R71)
        eps = completed_episodes(recs)
        self._print_eps("R71 OFF (plain constructor)", eps)
        self.assertGreaterEqual(
            len(eps), 3,
            "R71-OFF: the base must loop [~12.5, 15.0, 15.0, ...] "
            "(the normal release of h1 does NOT stop the full "
            "re-holds -- the pathology); episodes=%s" % eps)
        e0, e1, e2 = eps[0], eps[1], eps[2]
        # h1: the drift box clears the lane -> a NORMAL release,
        # strictly before the 15.0 s timeout (a timeout would give
        # exactly 14.9 s in wait_episodes).
        self.assertGreater(
            e0[1] - e0[0], 11.8,
            "R71-OFF: h1 must actually wait for the drift box to "
            "clear (the fixture is vacuous otherwise); got %.2f s"
            % (e0[1] - e0[0]))
        self.assertLess(
            e0[1] - e0[0], 14.85,
            "R71-OFF: h1 must be a NORMAL release (the drift box "
            "leaves the close band at 1.72 / vy = %.2f / %.2f s "
            "+ 0.3 s fast tail); a timeout would give 14.9 s; got "
            "%.2f s" % (1.72, R71_VY, e0[1] - e0[0]))
        # The release is normal: no blocking cluster on the last
        # waiting frame (the box left the 1.35 m band).
        e0wf = wait_frames_of(recs, e0[0])
        self.assertEqual(
            int(e0wf[-1]["dbg"].get("shb", 0)), 0,
            "R71-OFF: h1's last waiting frame must have no blocking "
            "cluster (normal release); shb=%s"
            % e0wf[-1]["dbg"].get("shb"))
        # h2 / h3: the static box holds the FULL 15.0 s again and
        # again (no stagger on the base).
        for e in (e1, e2):
            self.assertGreaterEqual(
                e[1] - e[0], FULL_HOLD[0],
                "R71-OFF: the static-box re-holds must be FULL 15.0 "
                "s timeouts; got %.2f s" % (e[1] - e[0]))
            self.assertLessEqual(e[1] - e[0], FULL_HOLD[1],
                "R71-OFF: a full hold must not exceed 15.6 s; %s" % (e,))
        self.assertGreaterEqual(
            total_wait_s(recs), 43.0,
            "R71-OFF: total shw must be >= 43 s (3 closed holds); "
            "got %.1f s" % total_wait_s(recs))
        # The loop continues into a 4th hold (open at the end of the
        # run -- it has only run >= 7 s of its 15.0 s limit, which
        # still exceeds the 7.0 s completed_episodes minimum): four
        # noticed waits in 70 s is the pinned pathology.
        self.assertEqual(shsw_starts(eps), {1, 2, 3, 4},
            "R71-OFF: four noticed waits (the 4th is the open loop "
            "tail); got %s" % shsw_starts(eps))
        self.assertLess(
            eps[-1][1] - eps[-1][0], FULL_HOLD[0],
            "R71-OFF: the 4th hold must still be running at the "
            "end of the 70 s run (the loop never closes); got %.2f s"
            % (eps[-1][1] - eps[-1][0]))
        # The pinning (the creep keeps box 2 at trigger range: the
        # threadable +y gap lets the robot creep more than in the
        # fully-closed R19/R44 lanes -- measured 2.26 m in 70 s -- but
        # box 2 at 3.59 m stays at relative x >= 1.2 m, which is what
        # the re-latches need).
        self.assertLess(
            recs[-1]["pose"][0], 2.30,
            "R71-OFF: the robot must stay in front of box 2's "
            "trigger range (pose x %.2f >= 2.39 would put box 2 at "
            "relative x < 1.2 m)" % recs[-1]["pose"][0])

    def test_06_r71_on_anchor_ends_the_loop(self):
        recs = run_scene(R71_SCENE, N_R71, switches=ON_SW)
        eps = completed_episodes(recs)
        self._print_eps("R71 ON (anchor + edge + decay)", eps)
        # Exactly TWO holds: h1 the normal release, h2 the full
        # timeout; the 3rd latch is anchor-suppressed.
        self.assertEqual(
            len(eps), 2,
            "R71-ON: exactly two holds (h1 normal release, h2 full "
            "timeout; the 3rd latch is suppressed by the h2 anchor); "
            "episodes=%s" % eps)
        e0, e1 = eps[0], eps[1]
        self.assertGreater(
            e0[1] - e0[0], 11.8,
            "R71-ON: h1 must wait for the drift box to clear; got "
            "%.2f s" % (e0[1] - e0[0]))
        self.assertLess(
            e0[1] - e0[0], 14.85,
            "R71-ON: h1 must be a NORMAL release (the normal "
            "release is what keeps the total under the 30 s "
            "target); got %.2f s" % (e0[1] - e0[0]))
        self.assertGreaterEqual(
            e1[1] - e1[0], FULL_HOLD[0],
            "R71-ON: h2 must be the FULL 15.0 s timeout (the h1 "
            "normal release never armed the halved limit); got "
            "%.2f s" % (e1[1] - e1[0]))
        self.assertLessEqual(e1[1] - e1[0], FULL_HOLD[1],
            "R71-ON: h2 must not exceed 15.6 s; %s" % (e1,))
        self.assertLessEqual(
            total_wait_s(recs), 30.0,
            "R71-ON: total shw must be <= 30 s (the replay target; "
            "fixture ~12.5 + 15.0 = ~27.5 s); got %.1f s"
            % total_wait_s(recs))
        # The anchor suppressed the 3rd latch (sparse ON-only key).
        n_suppress = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_suppress, 1,
            "R71-ON: the h2 timeout must anchor the spot and "
            "suppress the 3rd latch (shsx frames); got %d"
            % n_suppress)
        # The halved limit was ARMED by h2's timeout but never
        # CONSUMED (the anchor wins the 3rd latch): shdh stays 0 on
        # both waits.
        for e in (e0, e1):
            wf = wait_frames_of(recs, e[0])
            self.assertTrue(
                len(wf) and all(r["dbg"].get("shdh", 0) == 0
                                for r in wf),
                "R71-ON: shdh must be 0 on the wait starting t=%.1f "
                "(the halved limit is never in effect there); got %s"
                % (e[0], [r["dbg"].get("shdh") for r in wf[:5]]))
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1, 2},
            "R71-ON: exactly two noticed waits; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        self.assertLess(
            recs[-1]["pose"][0], 2.30,
            "R71-ON: the robot must stay in front of box 2's trigger "
            "range (pose x %.2f >= 2.39 would put box 2 at relative "
            "x < 1.2 m)" % recs[-1]["pose"][0])

    # ------------------------------------------------------------------
    # R49. Three short-lived static boxes: 3 early-release holds,
    #      all < 12 s; OFF and ON frame-identical (no timeout, no
    #      anchor, no halved limit, mid-band boxes)
    # ------------------------------------------------------------------

    def test_07_r49_off_early_releases(self):
        recs = run_scene(R49_SCENE, N_R49)
        eps = completed_episodes(recs)
        self._print_eps("R49 OFF (plain constructor)", eps)
        self.assertEqual(
            len(eps), 3,
            "R49-OFF: exactly three early-release holds (one per "
            "box window); episodes=%s" % eps)
        for e in eps:
            self.assertGreater(
                e[1] - e[0], 1.5,
                "R49-OFF: each hold must actually wait (not a "
                "min-hold blip); got %.2f s" % (e[1] - e[0]))
            self.assertLess(
                e[1] - e[0], 12.0,
                "R49-OFF: each hold must release EARLY (box vanishes "
                "+ 2.5 s clear tail; no 15.0 s timeout); got %.2f s"
                % (e[1] - e[0]))
        self.assertEqual(
            [shsw for _, _, shsw in eps], [1, 2, 3],
            "R49-OFF: three noticed waits in order; got %s"
            % [shsw for _, _, shsw in eps])
        for r in recs:
            for key in ON_ONLY_KEYS:
                self.assertNotIn(
                    key, r["dbg"],
                    "R49-OFF: the ON-only key %r must not appear on "
                    "the plain constructor" % key)

    def test_08_r49_on_frame_identical(self):
        off = run_scene(R49_SCENE, N_R49)
        on = run_scene(R49_SCENE, N_R49, switches=ON_SW)
        eps_off = completed_episodes(off)
        eps_on = completed_episodes(on)
        self._print_eps("R49 OFF", eps_off)
        self._print_eps("R49 ON (anchor + edge + decay)", eps_on)
        self.assertEqual(len(eps_on), 3,
            "R49-ON: the early releases must survive the switches; "
            "episodes=%s" % eps_on)
        for s, e in zip(eps_off, eps_on):
            self.assertLessEqual(
                abs((e[1] - e[0]) - (s[1] - s[0])), 0.25,
                "R49-ON: the hold durations must match OFF/ON "
                "(no timeout -> the stagger is inert, mid-band -> "
                "the edge gate is a no-op); %s vs %s" % (s, e))
        self._assert_frame_identity(off, on, "R49")
        # No timeout on either side: the halved limit is never armed,
        # the anchor is never set.
        self.assertEqual(
            sum(1 for r in on if int(r["dbg"].get("shdh", 0)) == 1),
            0, "R49-ON: shdh must never be 1 (no timeout release)")
        self.assertEqual(
            sum(1 for r in on if int(r["dbg"].get("shsx", 0)) == 1),
            0, "R49-ON: shsx must never appear (no anchor)")
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in on}, {0, 1, 2, 3},
            "R49-ON: three noticed waits; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in on})

    # ------------------------------------------------------------------
    # G1. A TRUE crossing sheep: OFF and ON frame-identical; the wait
    #     releases only AFTER the sheep leaves the centre band (G3)
    # ------------------------------------------------------------------

    def test_09_g1_true_crossing_frame_identical(self):
        off = run_scene(G1_SCENE, N_G1)
        on = run_scene(G1_SCENE, N_G1, switches=ON_SW)
        eps_off = closed_episodes(off)
        eps_on = closed_episodes(on)
        self._print_eps("G1 OFF (true crossing sheep)", eps_off)
        self._print_eps("G1 ON (anchor + edge + decay)", eps_on)
        self.assertEqual(
            len(eps_off), 1,
            "G1-OFF: the crossing sheep must produce exactly one "
            "wait; episodes=%s" % eps_off)
        e0 = eps_off[0]
        self.assertLess(
            e0[1] - e0[0], 9.0,
            "G1-OFF: the wait must end with the crossing (a real "
            "sheep clears in ~4-6 s, not the 15.0 s timeout); got "
            "%.2f s" % (e0[1] - e0[0]))
        self.assertGreater(
            e0[1] - e0[0], 2.0,
            "G1-OFF: the wait must actually wait for the crossing; "
            "got %.2f s" % (e0[1] - e0[0]))
        # G3: the release happens only after the sheep left the
        # centre band (|cy| = 1.2 at t = (1.2 - (-0.81)) / 0.45 =
        # 4.47 s): a release before the lane is clear would mean the
        # wait no longer waits for the sheep.
        self.assertGreaterEqual(
            e0[1], 4.3,
            "G1-OFF/G3: the release (t=%.2f s) must come after the "
            "sheep left the centre band (~4.5 s)" % e0[1])
        # The crossing is untouched by the package: frame-identical.
        self.assertEqual(
            len(eps_on), 1,
            "G1-ON: exactly one wait; episodes=%s" % eps_on)
        self.assertLessEqual(
            abs((eps_on[0][1] - eps_on[0][0])
                - (e0[1] - e0[0])), 0.25,
            "G1-ON: the hold duration must match OFF; %s vs %s"
            % (e0, eps_on[0]))
        self._assert_frame_identity(off, on, "G1")
        # No timeout on either side (the crossing clears in time):
        # the anchor is never set, the halved limit never armed.
        self.assertEqual(
            sum(1 for r in on if int(r["dbg"].get("shsx", 0)) == 1),
            0, "G1-ON: shsx must never appear (no timeout)")
        self.assertEqual(
            sum(1 for r in on if int(r["dbg"].get("shdh", 0)) == 1),
            0, "G1-ON: shdh must never be 1 (no timeout)")

    # ------------------------------------------------------------------
    # G2. The corner: pinned spot AND crossing sheep at the anchor
    #     position.  OFF: the pinned spot keeps the free line < 3.5
    #     m, so the wait runs to the 15.0 s timeout although the
    #     sheep crosses (2 full holds -- documented).  ON: the
    #     timeout anchors the spot, the re-latch is suppressed
    #     (exactly one hold).
    # ------------------------------------------------------------------

    def test_10_g2_off_timeout_despite_crossing(self):
        recs = run_scene(G2_SCENE, N_G2)
        eps = completed_episodes(recs)
        self._print_eps("G2 OFF (plain constructor)", eps)
        self.assertGreaterEqual(
            len(eps), 2,
            "G2-OFF: the pinned spot must re-hold (the crossing "
            "sheep at the anchor position does not shorten the "
            "hold -- the spot keeps the free line < 3.5 m); "
            "episodes=%s" % eps)
        for e in eps[:2]:
            self.assertGreaterEqual(
                e[1] - e[0], FULL_HOLD[0],
                "G2-OFF: both holds must run the FULL 15.0 s "
                "timeout (documented corner: the real crossing does "
                "not release the wait); got %.2f s" % (e[1] - e[0]))
            self.assertLessEqual(e[1] - e[0], FULL_HOLD[1],
                "G2-OFF: a full hold must not exceed 15.6 s; %s" % (e,))
        self._assert_pinned(recs, "G2-OFF")

    def test_10b_g2_on_anchor_suppresses_relatch(self):
        recs = run_scene(G2_SCENE, N_G2, switches=ON_SW)
        eps = completed_episodes(recs)
        self._print_eps("G2 ON (anchor + edge + decay)", eps)
        self.assertEqual(
            len(eps), 1,
            "G2-ON: exactly ONE hold (the timeout anchors the spot; "
            "the re-latch -- spot and sheep co-cluster there -- is "
            "suppressed); episodes=%s" % eps)
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], FULL_HOLD[0],
            "G2-ON: the single hold must be the FULL 15.0 s "
            "timeout; got %.2f s" % (e0[1] - e0[0]))
        self.assertLessEqual(e0[1] - e0[0], FULL_HOLD[1],
            "G2-ON: the single hold must not exceed 15.6 s; %s" % (e0,))
        n_suppress = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_suppress, 1,
            "G2-ON: the anchor must visibly suppress the re-latch "
            "(shsx frames; the accepted corner: a real crossing at "
            "the anchor position is held back <= 90 s after the "
            "timeout); got %d" % n_suppress)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "G2-ON: exactly one noticed wait; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})
        self._assert_pinned(recs, "G2-ON")


if __name__ == "__main__":
    unittest.main(verbosity=2)
