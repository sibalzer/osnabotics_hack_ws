#!/usr/bin/env python3
"""Offline suite: the direction guard (Richtungsprüfung).

After a maneuver (reverse/hold/spin window, in-place turn, or crawl) the
guard remembers the last CONFIRMED forward direction and claims a bounded
in-place turn (0, +/-1.6) when a commanded motion is >90 deg off the
confirmed nose (Test A) or its planned arc arcs back onto the robot's own
STRICTLY OLDER odometry trail with opposing tangents (Test B).

Test-first: without the scripts/direction_guard.py module and the
``direction_guard`` constructor kwarg this suite is RED (ImportError /
TypeError).  Pins:

  T1  fixture replays (1 Hz log, dt = 0.1 s feed, claimed rotation applied
      to the simulated yaw of the FOLLOWING frame, x/y never rotated):
        run_06_hebel2      34 claims, all +1.6 (lines 339-394)
        run_12_combo_v3hold1 15 claims, all -1.6 (lines 359-378)
        run_23_rand24      60 claims, +/-1.6 (lines 342-416)
        run_09_filler_rand48 22 claims, +/-1.6 (lines 265-328)
  T2/T3 synthetic sequences (fixed yaw per row, claims on every row):
      same-dir return (no trigger), 180 deg flip (A, +1.6 antipode tie),
      spin return (A, -1.6), 80 deg crossing (no trigger), B-only
      corridor (A false at 20 deg off the frozen EAST nose, B true on the
      old westward corridor), sheep abort, both/cw rotational sectors
      blocked, latch -> progress-unlatch -> retrigger, staleness reset.
  T4  off-probe: OFF byte-identical to the pinned
      stillstand_off_probe.json (incl. the 89-field ControllerParams
      asdict meta); ON dormant (identical (v, w) + path, dbg = fixture
      keys + exactly dg/dgd/dga/dgm = 0/0/0/-1).
  T5  pose-driven ControllerCore integration: clear corridor (nose
      confirms), wall, hold_short reverse cycle arms the guard, pose yaw
      flipped to pi -> the guard claims (0, +1.6) with the
      ("DRIVE", "dg_turn") path, bounded to <= ~2.2 s streaks.

Only own odometry/trail enters the guard; no track data, ground truth,
or seeds.  All clouds are synthetic robot-frame geometry streamed through
``ControllerCore.process``.
"""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core  # noqa: E402
import direction_guard as dg  # noqa: E402  (RED without the module)
sys.path.insert(0, str(REPO / "test"))
import test_stillstand_hold1 as hold1  # noqa: E402

DT = 0.1
CFG = dg.DirectionGuardConfig.from_params(core.ControllerParams())


# ---------------------------------------------------------------------------
# T1: fixture replays
# ---------------------------------------------------------------------------

def replay_fixture(path, stop_after=None):
    """Replay one 1 Hz case fixture through the guard API.

    Returns (guard, claims, first_man) with claims = [(line, (v, w)), ...]
    pinned against the fixture's original log line field "i".
    """
    doc = json.loads(Path(path).read_text())
    g = dg.DirectionGuard(CFG)
    claims = []
    first_man = None
    prev_omega = None
    for i, f in enumerate(doc["frames"]):
        if stop_after is not None and i > stop_after:
            break
        t = i * DT
        # apply the previous claim's rotation to this frame's simulated yaw
        yaw = f["yaw"] + (prev_omega * DT if prev_omega is not None else 0.0)
        maneuver = (f["rec"] == 1 or f["rhold"] == 1 or f["esc"] == 1
                    or (abs(f["pv"]) <= 0.3 and abs(f["pw"]) >= 0.5)
                    or f["cw"] == 1)
        if first_man is None and maneuver:
            first_man = i
        g.feed(t, f["x"], f["y"], yaw, f["pv"], f["pw"], maneuver)
        reach = (f["rec"] == 0 and f["rhold"] == 0 and f["esc"] == 0
                 and f["shw"] == 0 and f["lost"] == 0 and f["ret"] == -1)
        cmd = None
        if reach:
            cmd = g.claim(
                t, f["x"], f["y"], yaw, f["pv"], f["pw"],
                f["free"], f["shw"], f["shc"], f["shb"])
        if cmd is not None:
            claims.append((f["i"], cmd))
        prev_omega = cmd[1] if cmd is not None else None
    return g, claims, first_man


class T1FixtureReplay(unittest.TestCase):
    """The three historical failure cases + the run_09 filler case."""

    def _check(self, fixture, expect):
        g, claims, first_man = replay_fixture(
            REPO / "test" / "fixtures" / fixture)
        lines = [ln for ln, _ in claims]
        omegas = {w for _, cmd in claims for w in (cmd[0], cmd[1])}
        self.assertEqual(lines, expect["claims"],
                         "%s: claim lines drifted" % fixture)
        self.assertEqual(
            {cmd[1] for _, cmd in claims}, expect["omegas"],
            "%s: claim omegas drifted" % fixture)
        self.assertTrue(all(cmd[0] == 0.0 for _, cmd in claims),
                        "%s: a claim must be a pure in-place turn" % fixture)
        self.assertEqual(g.stats, expect["events"],
                         "%s: event list drifted" % fixture)
        self.assertEqual(first_man, expect["first_man"],
                         "%s: first maneuver frame drifted" % fixture)
        self.assertTrue(all(ln >= expect["first_man"] for ln in lines),
                        "%s: no claim may precede the first maneuver"
                        % fixture)

    def test_run06_hebel2(self):
        self._check("direction_guard_run06.json", {
            "claims": [339, 340, 343, 344, 346, 347,
                        350, 351, 352, 353, 354, 355, 356, 357, 358,
                        365, 366, 369, 370,
                        372, 373, 374,
                        376, 377, 378,
                        380, 381, 382, 384,
                        388, 389, 390,
                        393, 394],
            "omegas": {1.6},
            "first_man": 26,
            "events": [
                ("OPEN", 2.6, -0.78, (1.0, 0.017), 0),
                ("CLOSE", 3.1, 0.293, None, 1),
                ("OPEN", 3.2, -0.78, (1.0, 0.017), 1),
                ("TRIGGER", 6.9, "A", None, None),
                ("LATCH", 8.9, None, None, None),
                ("UNLATCH", 9.3, None, None, None),
                ("TRIGGER", 9.5, "A", 0.676, None),
                ("LATCH", 11.5, None, None, None),
                ("UNLATCH", 11.7, None, None, None),
                ("TRIGGER", 11.8, "A", 1.497, None),
            ]})

    def test_run12_combo_v3hold1(self):
        self._check("direction_guard_run12.json", {
            "claims": [359, 360, 361, 362, 363, 365,
                        367, 368, 369, 370,
                        372,
                        375, 376, 377, 378],
            "omegas": {-1.6},
            "first_man": 35,
            "events": [
                ("OPEN", 3.5, 2.68, (-0.441, 0.898), 0),
                ("CLOSE", 4.3, 0.261, None, 1),
                ("OPEN", 4.4, 2.98, (-0.597, 0.802), 1),
                ("CLOSE", 4.7, 0.355, None, 2),
                ("OPEN", 5.1, 3.13, (-0.602, 0.799), 2),
                ("TRIGGER", 8.9, "A", 2.593, None),
                ("LATCH", 10.9, None, None, None),
                ("UNLATCH-PROG", 11.0, None, None, None),
            ]})

    def test_run23_rand24(self):
        self._check("direction_guard_run23.json", {
            "claims": [342, 343, 344, 345, 346, 347, 348, 349, 350, 351,
                        352, 353, 354, 355,
                        359, 360, 361,
                        367, 368,
                        372, 373, 374, 375, 376, 377, 378, 379, 380, 381,
                        382, 383, 384, 385, 386,
                        389, 390, 391, 392, 393, 394, 395, 396, 397, 398,
                        399, 400, 401, 402, 403, 404, 405, 406, 407, 408,
                        411, 412, 413, 414, 415, 416],
            "omegas": {1.6, -1.6},
            "first_man": 38,
            "events": [
                ("OPEN", 3.8, 1.23, (0.372, 0.928), 0),
                ("TRIGGER", 5.0, "A", None, None),
                ("LATCH", 7.3, None, None, None),
                ("UNLATCH-PROG", 7.4, None, None, None),
                ("TRIGGER", 7.5, "A", None, None),
                ("LATCH", 9.5, None, None, None),
                ("UNLATCH-PROG", 9.6, None, None, None),
                ("TRIGGER", 9.7, "A", None, None),
                ("LATCH", 11.7, None, None, None),
                ("UNLATCH-PROG", 11.8, None, None, None),
                ("TRIGGER", 11.9, "A", None, None),
            ]})

    def test_run09_filler_rand48(self):
        # series_a490d (seed 900009): forward to 64 m (nose
        # yaw ~1.36), hold+reverse, 114 deg CCW drift to yaw -2.94, then an
        # 87 s stuck hold/reverse loop incl. a sheep-wait window.  The guard
        # claims bounded turns instead of the ~180 deg heading walk-off.
        self._check("direction_guard_run09.json", {
            "claims": [265,
                        268, 269,
                        272, 273,
                        275, 276,
                        279, 280,
                        283, 284,
                        287, 288, 289,
                        295, 296, 297,
                        299,
                        322, 323,
                        327, 328],
            "omegas": {1.6, -1.6},
            "first_man": 23,
            "events": [
                ("OPEN", 2.3, 1.19, (0.495, 0.869), 0),
                ("CLOSE", 2.8, 0.886, None, 1),
                ("OPEN", 2.9, 1.19, (0.495, 0.869), 1),
                ("CLOSE", 3.1, 0.646, None, 2),
                ("OPEN", 3.2, 1.19, (0.495, 0.869), 2),
                ("CLOSE", 3.6, 0.334, None, 3),
                ("OPEN", 3.7, 1.19, (0.495, 0.869), 3),
                ("TRIGGER", 4.3, "A", None, None),
                ("LATCH", 6.3, None, None, None),
                ("UNLATCH-PROG", 6.4, None, None, None),
                ("TRIGGER", 6.5, "A", 0.005, None),
                ("ABORT", 8.0),
                ("TRIGGER", 10.0, "B", 0.003, None),
                ("RELEASE", 10.9),
            ]})

    def test_no_claim_before_first_maneuver(self):
        # The guard is inert until a maneuver frame opens the window:
        # the run_06 prefix (26 frames, no rec/rhold/esc/in-place turn)
        # must produce no claim and an unarmed guard.
        # Feed frames 0..26: the 26-frame prefix (indices 0..25) has no
        # maneuver frame, so nothing may be claimed; the arming window
        # opens exactly at the first maneuver frame, index 26 (the pin),
        # and the replay prefix must stay claim-free.
        g, claims, first_man = replay_fixture(
            REPO / "test" / "fixtures" / "direction_guard_run06.json",
            stop_after=26)
        self.assertEqual(first_man, 26)
        self.assertEqual(claims, [])
        self.assertTrue(g.armed)      # the window opened at frame 26


# ---------------------------------------------------------------------------
# T2/T3: synthetic sequences
# ---------------------------------------------------------------------------

def approach(n=67, speed=0.3):
    """x = speed*i along +x, heading 0, forward.  Ends at x = 19.8."""
    return [(speed * i, 0.0, 0.0, 3.0, 0.0, False, 10.0, 0)
            for i in range(n)]


def reverse(n, x0, speed=0.2):
    """n reverse frames starting at x0 (maneuver rows)."""
    return [(x0 - speed * i, 0.0, 0.0, -1.0, 0.0, True, 5.0, 0)
            for i in range(n)]


def feed_seq(g, rows, clear_cw=9.0, clear_ccw=9.0):
    """rows: (x, y, yaw, v, w, maneuver, free, shw).  Feed at dt = 0.1 and
    claim on every row (synthetic rows are all hook-reachable)."""
    claims = []
    for i, (x, y, yaw, v, w, man, free, shw) in enumerate(rows):
        t = i * DT
        g.feed(t, x, y, yaw, v, w, man)
        cmd = g.claim(t, x, y, yaw, v, w, free, shw, 0, 0,
                      clear_cw, clear_ccw)
        if cmd is not None:
            claims.append((i, cmd))
    return claims


def t2e_corridor():
    """B-only: old WESTWARD corridor (epoch 0).  The robot U-turns, runs
    north over the corridor, then east (nose freezes EAST).  After a
    close+rearm cycle (D ~ east) the right-turning command arc
    (heading 20 deg, kappa = -0.35) swings back south over the corridor
    with an opposing (east-southeast) tangent.  A is false: 20 deg is
    only 20 deg off the east nose."""
    rows = []
    x, y = 10.0, 0.0
    for i in range(34):
        rows.append((x, y, math.pi, 3.0, 0.0, False, 10.0, 0))
        x -= 0.3
    yaw = math.pi
    for j in range(30):
        yaw += math.radians(9)
        rows.append((x, y, yaw, 3.0, 0.9, False, 10.0, 0))
        x += 0.3 * math.cos(yaw)
        y += 0.3 * math.sin(yaw)
    for j in range(8):
        rows.append((x, y, yaw, 3.0, 0.0, False, 10.0, 0))
        y += 0.3
    for j in range(15):
        rows.append((x, y, 0.0, 3.0, 0.0, False, 10.0, 0))
        x += 0.3
    rows.append((6.40, 0.40, 0.0, -1.0, 0.0, True, 5.0, 0))    # R1 OPEN
    rows.append((6.70, 0.40, 0.0, 2.0, 0.0, False, 10.0, 0))   # F1 east
    rows.append((7.00, 0.40, 0.0, 2.0, 0.0, False, 10.0, 0))   # F2 east
    rows.append((6.85, 0.55, 0.0, -1.0, 0.0, True, 5.0, 0))   # R2 CLOSE
    rows.append((6.70, 0.50, 0.0, -1.0, 0.0, True, 5.0, 0))   # R3 OPEN
    rows.append((6.55, 0.50, 0.0, -1.0, 0.0, True, 5.0, 0))   # R4
    yc = math.radians(20)
    for i in range(40):
        rows.append((6.55, 0.50, yc, 2.0, -0.7, False, 10.0, 0))
    return rows


class T2Synthetic(unittest.TestCase):
    def test_same_dir_return_no_trigger(self):
        g = dg.DirectionGuard(CFG)
        fwd = [(18.0 + 0.2 * i, 0.0, 0.0, 2.0, 0.0, False, 10.0, 0)
              for i in range(30)]
        claims = feed_seq(g, approach() + reverse(10, 19.8) + fwd)
        self.assertEqual(claims, [])
        self.assertEqual(g.stats, [("OPEN", 6.7, 0.0, (1.0, 0.0), 0)])

    def test_180_flip_trigger_a_antipode_tie(self):
        g = dg.DirectionGuard(CFG)
        rows = approach() + reverse(10, 19.8) + [
            (18.0 - 0.3 * i, 0.0, math.pi, 2.0, 0.0, False, 10.0, 0)
            for i in range(40)]
        claims = feed_seq(g, rows)
        self.assertEqual(len(claims), 38)
        self.assertEqual(claims[0], (77, (0.0, 1.6)))
        self.assertEqual({cmd[1] for _, cmd in claims}, {1.6})
        self.assertEqual(g.stats, [
            ("OPEN", 6.7, 0.0, (1.0, 0.0), 0),
            ("TRIGGER", 7.7, "A", None, None),
            ("LATCH", 9.7, None, None, None),
            ("UNLATCH-PROG", 9.8, None, None, None),
            ("TRIGGER", 9.9, "A", None, None),
        ])

    def test_spin_return_trigger_a(self):
        g = dg.DirectionGuard(CFG)
        spin = [(19.8, 0.0, min(math.pi, 0.16 * i), 0.0, 1.6, True, 5.0, 0)
                for i in range(1, 21)]
        rows = approach() + spin + [
            (19.8 - 0.3 * i, 0.0, math.pi, 2.0, 0.0, False, 10.0, 0)
            for i in range(40)]
        claims = feed_seq(g, rows)
        self.assertEqual(len(claims), 47)
        self.assertEqual(claims[0], (76, (0.0, -1.6)))
        self.assertEqual({cmd[1] for _, cmd in claims}, {-1.6, 1.6})
        self.assertEqual(g.stats, [
            ("OPEN", 6.7, 0.0, (1.0, 0.0), 0),
            ("TRIGGER", 7.6, "A", None, None),
            ("LATCH", 9.6, None, None, None),
            ("UNLATCH-PROG", 9.7, None, None, None),
            ("TRIGGER", 9.8, "A", None, None),
            ("LATCH", 11.8, None, None, None),
            ("UNLATCH-PROG", 11.9, None, None, None),
            ("TRIGGER", 12.0, "A", None, None),
        ])

    def test_80deg_crossing_no_trigger(self):
        g = dg.DirectionGuard(CFG)
        hx, hy = math.cos(1.4), math.sin(1.4)
        rows = approach() + reverse(10, 19.8) + [
            (18.0 + hx * 0.2 * i, hy * 0.2 * i, 1.4, 2.0, 0.0, False,
             10.0, 0)
            for i in range(30)]
        claims = feed_seq(g, rows)
        self.assertEqual(claims, [])
        self.assertEqual(g.stats, [("OPEN", 6.7, 0.0, (1.0, 0.0), 0)])

    def test_b_only_corridor(self):
        g = dg.DirectionGuard(CFG)
        rows = t2e_corridor()
        claims = feed_seq(g, rows)
        self.assertEqual(len(claims), 20)
        self.assertEqual(claims[0], (93, (0.0, 1.6)))
        self.assertEqual({cmd[1] for _, cmd in claims}, {1.6})
        # the command row at the first claim
        self.assertEqual(
            (rows[93][0], rows[93][1], rows[93][2]),
            (6.55, 0.50, math.radians(20)))
        self.assertEqual(g.stats, [
            ("OPEN", 8.7, 0.0, (0.83, 0.558), 0),
            ("CLOSE", 9.0, 0.457, None, 1),
            ("OPEN", 9.1, 0.0, (0.83, 0.558), 1),
            ("TRIGGER", 9.3, "B", 0.14, None),
            ("LATCH", 11.3, None, None, None),
        ])


class T3Synthetic(unittest.TestCase):
    def test_sheep_abort_mid_turn(self):
        g = dg.DirectionGuard(CFG)
        rows = approach() + reverse(10, 19.8) + [
            (18.0 - 0.3 * i, 0.0, math.pi, 2.0, 0.0, False, 10.0,
             1 if i == 1 else 0)
            for i in range(25)]
        claims = feed_seq(g, rows)
        self.assertEqual(len(claims), 22)
        self.assertEqual(g.stats, [
            ("OPEN", 6.7, 0.0, (1.0, 0.0), 0),
            ("TRIGGER", 7.7, "A", None, None),
            ("ABORT", 7.8),
            ("TRIGGER", 7.9, "A", None, None),
            ("LATCH", 9.9, None, None, None),
            ("UNLATCH-PROG", 10.0, None, None, None),
            ("TRIGGER", 10.1, "A", None, None),
        ])

    def test_rotational_sectors(self):
        rows = approach() + reverse(10, 19.8) + [
            (18.0 - 0.3 * i, 0.0, math.pi, 2.0, 0.0, False, 10.0, 0)
            for i in range(5)]
        g = dg.DirectionGuard(CFG)
        claims = feed_seq(g, rows, clear_cw=0.3, clear_ccw=0.3)
        self.assertEqual(claims, [])
        self.assertEqual(g.stats, [
            ("OPEN", 6.7, 0.0, (1.0, 0.0), 0),
            ("NOSECTOR", 7.7, "A", None, None),
            ("NOSECTOR", 7.8, "A", None, None),
            ("NOSECTOR", 7.9, "A", None, None),
            ("NOSECTOR", 8.0, "A", None, None),
            ("NOSECTOR", 8.1, "A", None, None),
        ])
        g = dg.DirectionGuard(CFG)
        claims = feed_seq(g, rows, clear_cw=9.0, clear_ccw=0.3)
        self.assertEqual(claims[0][1], (0.0, -1.6))

    def test_latch_progress_unlatch_retrigger(self):
        g = dg.DirectionGuard(CFG)
        rows = approach() + reverse(10, 19.8) + [
            (18.0 - 0.3 * i, 0.0, math.pi, 2.0, 0.0, False, 10.0, 0)
            for i in range(50)]
        claims = feed_seq(g, rows)
        self.assertEqual(len(claims), 46)
        self.assertEqual(claims[0][0], 77)
        self.assertEqual(claims[-1][0], 126)
        self.assertEqual(g.stats, [
            ("OPEN", 6.7, 0.0, (1.0, 0.0), 0),
            ("TRIGGER", 7.7, "A", None, None),
            ("LATCH", 9.7, None, None, None),
            ("UNLATCH-PROG", 9.8, None, None, None),
            ("TRIGGER", 9.9, "A", None, None),
            ("LATCH", 11.9, None, None, None),
            ("UNLATCH-PROG", 12.0, None, None, None),
            ("TRIGGER", 12.1, "A", None, None),
        ])

    def test_staleness_full_reset(self):
        g = dg.DirectionGuard(CFG)
        for i in range(6):
            g.feed(i * DT, 0.3 * i, 0.0, 0.0, 3.0, 0.0, False)
        g.feed(0.6, 1.8, 0.0, 0.0, 0.0, 0.0, True)      # maneuver: arm
        self.assertTrue(g.armed)
        self.assertEqual(g.conf_yaw, 0.0)
        self.assertEqual(len(g.trail), 7)
        # a 1.4 s feed gap > stale_timeout: full reset incl. the trail
        g.feed(2.0, 1.8, 0.0, math.pi, 2.0, 0.0, False)
        cmd = g.claim(2.0, 1.8, 0.0, math.pi, 2.0, 0.0, 10.0, 0, 0, 0)
        self.assertFalse(g.armed)
        self.assertEqual(g.conf_yaw, math.pi)
        self.assertEqual(len(g.trail), 1)
        self.assertIsNone(cmd)


# ---------------------------------------------------------------------------
# Config + reset semantics
# ---------------------------------------------------------------------------

class T4ConfigAndReset(unittest.TestCase):
    def test_config_values(self):
        cfg = dg.DirectionGuardConfig.from_params(core.ControllerParams())
        expected = {
            "trail_window_m": 100.0,
            "trail_decimate_m": 0.25,
            "arc_probe_m": 6.0,
            "match_tol_m": 0.34,
            "oppose_cos": 0.5,
            "direction_oppose_cos": 0.0,
            "min_forward_v": 0.08,
            "kmax": 0.35,
            "spin_rate": 1.6,
            "spin_step_s": 0.8,
            "clear_min_m": 0.44,
            "release_free_min": 0.90,
            "progress_rearm_m": 0.20,
            "stale_timeout_s": 0.6,
            "max_turn_rad": math.pi,
        }
        for key, val in expected.items():
            self.assertEqual(getattr(cfg, key), val, key)
        self.assertEqual(len(dataclasses.fields(
            dg.DirectionGuardConfig)), len(expected))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.trail_window_m = 1.0

    def test_debug_shape_fresh_guard(self):
        g = dg.DirectionGuard(CFG)
        self.assertEqual(g.debug(),
                         {"dg": 0, "dgd": 0, "dga": 0, "dgm": -1})

    def test_soft_reset_forgets_state_keeps_trail(self):
        g = dg.DirectionGuard(CFG)
        for i in range(20):
            g.feed(i * DT, 0.3 * i, 0.0, 0.0, 3.0, 0.0, False)
        g.feed(2.0, 5.7, 0.0, 0.0, -1.0, 0.0, True)    # reverse: OPEN
        self.assertTrue(g.armed)
        self.assertEqual(g.conf_yaw, 0.0)
        g.soft_reset()
        self.assertFalse(g.armed)
        self.assertIsNone(g.conf_yaw)
        self.assertIsNone(g.conf_dir)
        self.assertFalse(g.latched)
        self.assertIsNone(g.turn)
        self.assertEqual(len(g.trail), 20)              # trail kept
        self.assertEqual(g.epoch, 0)                     # epoch kept

    def test_controller_reset_soft_resets_guard(self):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            direction_guard=dg.DirectionGuard(CFG))
        self.assertIsNotNone(ctrl.direction_guard)
        ctrl.direction_guard.feed(0.0, 0.0, 0.0, 0.0, 3.0, 0.0, False)
        ctrl.direction_guard.feed(0.1, 0.3, 0.0, 0.0, -1.0, 0.0, True)
        self.assertTrue(ctrl.direction_guard.armed)
        ctrl.reset()
        self.assertFalse(ctrl.direction_guard.armed)
        self.assertEqual(len(ctrl.direction_guard.trail), 2)
        # a guard-less controller is untouched
        plain = core.ControllerCore(core.LidarMount(), core.ControllerParams())
        self.assertIsNone(plain.direction_guard)
        plain.reset()


# ---------------------------------------------------------------------------
# T4 (controller level): off-probe OFF byte-identical, ON dormant
# ---------------------------------------------------------------------------

class T5OffProbe(unittest.TestCase):
    FIXTURE = REPO / "test" / "fixtures" / "stillstand_off_probe.json"
    WALL = hold1.wall_cloud()
    DG_EXTRA = [["dg", "0"], ["dgd", "0"], ["dga", "0"], ["dgm", "-1"]]

    def _run(self, **ctrl_kwargs):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(), **ctrl_kwargs)
        return hold1.run_controller(
            ctrl, lambda t: hold1.scene_cloud(t, self.WALL),
            t_end=40.0, dt=0.1, path_distance=150.0)

    def test_off_path_bit_identical_to_base_fixture(self):
        fixture = json.loads(self.FIXTURE.read_text())
        meta = fixture["meta"]
        live = dataclasses.asdict(core.ControllerParams())
        self.assertEqual(len(live), 89,
                         "ControllerParams field count drifted (pinned: 89)")
        for key, val in meta["params"].items():
            self.assertIn(key, live)
            self.assertEqual(live[key], val, key)
        r = self._run()
        self.assertEqual(len(r.rows), 401)
        for i, fr in enumerate(fixture["frames"]):
            t, v, w, d, p = r.rows[i]
            self.assertEqual(repr(v), fr["v"], "frame %d: v" % i)
            self.assertEqual(repr(w), fr["w"], "frame %d: w" % i)
            self.assertEqual([[k, repr(x)] for k, x in d.items()],
                             fr["dbg"], "frame %d: dbg" % i)
            self.assertEqual(p if isinstance(p, str) else list(p),
                             fr["path"], "frame %d: path" % i)

    def test_on_guard_dormant(self):
        fixture = json.loads(self.FIXTURE.read_text())
        r = self._run(
            direction_guard=dg.DirectionGuard(
                dg.DirectionGuardConfig.from_params(core.ControllerParams())))
        for i, fr in enumerate(fixture["frames"]):
            t, v, w, d, p = r.rows[i]
            self.assertEqual(repr(v), fr["v"], "frame %d: v" % i)
            self.assertEqual(repr(w), fr["w"], "frame %d: w" % i)
            got = [[k, repr(x)] for k, x in d.items()]
            base = [[k, val] for k, val in fr["dbg"]]
            self.assertEqual(got[:len(base)], base,
                             "frame %d: base dbg keys" % i)
            self.assertEqual(got[len(base):], self.DG_EXTRA,
                             "frame %d: dg extras must be dormant "
                             "(0/0/0/-1)" % i)
            self.assertEqual(p if isinstance(p, str) else list(p),
                             fr["path"], "frame %d: path" % i)


# ---------------------------------------------------------------------------
# T5 (controller level): pose-driven integration
# ---------------------------------------------------------------------------

class T6PoseIntegration(unittest.TestCase):
    """Clear corridor (nose confirms) -> wall -> hold_short reverse cycle
    arms the guard -> pose yaw flipped to pi -> the guard claims the
    bounded turn back to the confirmed nose.  The OFF run (hold_short
    only) must not claim any dg_turn frame."""

    T_WALL = 8.0
    T_FLIP = 13.0
    T_END = 20.0
    WALL = hold1.wall_cloud()

    @classmethod
    def scene(cls, t):
        pts = [hold1.ground_cloud()]
        if t >= cls.T_WALL:
            pts.append(cls.WALL)
        return hold1.sensor_frame(np.vstack(pts))

    def _run(self, **ctrl_kwargs):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(), **ctrl_kwargs)

        def pose(t):
            return (0.0, 0.0, math.pi if t >= self.T_FLIP else 0.0)

        return hold1.run_controller(ctrl, self.scene, t_end=self.T_END,
                                    dt=0.1, pose=pose, path_distance=150.0)

    def test_off_run_reaches_reverse_before_flip(self):
        r = self._run(hold_short_enable=True)
        recs = hold1.frames_with_key(r, "rec")
        self.assertTrue(recs, "hold_short must reach a reverse attempt")
        self.assertLess(recs[0][0], self.T_FLIP,
                        "a reverse must arm the guard before the yaw flip")
        self.assertFalse(
            any(p == ("DRIVE", "dg_turn") for p in r.path),
            "OFF run must never claim a dg_turn frame")
        self.assertFalse(any("dg" in d for d in r.dbg),
                         "OFF run must not carry any dg debug key")

    def test_on_run_claims_bounded_turn(self):
        r = self._run(
            hold_short_enable=True,
            direction_guard=dg.DirectionGuard(
                dg.DirectionGuardConfig.from_params(core.ControllerParams())))
        dg_frames = [(t, i) for i, (t, v, w, d, p) in enumerate(r.rows)
                    if p == ("DRIVE", "dg_turn")]
        self.assertTrue(dg_frames, "the guard must claim a dg_turn frame")
        for t, i in dg_frames:
            v, w = r.rows[i][1], r.rows[i][2]
            self.assertEqual(v, 0.0, "dg_turn is a pure in-place turn")
            self.assertEqual(w, 1.6,
                             "nose 0.0, yaw pi -> +1.6 (antipode tie, "
                             "both rotational sectors free)")
        first_i = dg_frames[0][1]
        self.assertEqual(r.dbg[first_i].get("dg"), 1,
                         "the trigger frame must pulse dg")
        self.assertGreaterEqual(
            hold1.max_streak_s(r, "dgd", 1), 1.0,
            "the claim must last the bounded-turn budget")
        self.assertLessEqual(
            hold1.max_streak_s(r, "dgd", 1), 2.2,
            "the claim must be bounded (budget pi/1.6 ~ 1.96 s + dt)")
        for d in r.dbg:
            for key in ("dg", "dgd", "dga", "dgm"):
                self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main()
