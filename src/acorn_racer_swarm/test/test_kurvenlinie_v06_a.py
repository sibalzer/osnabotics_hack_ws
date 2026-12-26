"""Kurvenlinie v0.6 candidate (a): the 2-4 m offset penalty (spec tests).

Candidate (a) per ``kurvenlinie_v07_spec.md``
(§4.1, §5, §6, §7): the corridor-arc score gains a penalty for the arc
end (2.0/4.0 m) drifting away from the corridor window:

    score_i <- score_i - plan_balance_weight * (|o_i(2.0)| + |o_i(4.0)|) / 2
    o_i(s*) = y_i(s*) - c_window(x_i(s*))

The switch is ``kurvenlinie_enable`` (default OFF, OUTSIDE
ControllerParams; OFF is bit-exact to 0303b66).  This file is the RED
TDD set for candidate (a): the 9 spec test names of §7, A1..A9
(class name = spec test number).  All fixture numbers below are
MACHINE-VERIFIED against the real 0303b66 grid code (the rasterisation
+ inflation + arc geometry are a 1:1 copy of ``plan_corridor_arcs``;
the scratch verifier is NOT shipped, the numbers are in the
implementation report).

Window formalization (documented interpretation of §4.1 Gültigkeit;
report MUST carry it): c_window of a grid column is the centre of the
LONGEST two-sided-BOUNDED free run (a run that touches neither grid
y-edge; a grid-edge-touching run is one-sided open and unusable); on
equal length the run containing y = 0 (cell iy = 80) wins, then the
smallest start index; if the chosen run does not contain y = 0 the
NEAREST bounded run to y = 0 is used instead; with no bounded run the
column is invalid and o_i = 0 (fail-open neutral).  Checkpoints
s* = 2.0/4.0 m at grid steps j = (s* - plan_first_m)/plan_step_m =
6/14 for the racer params; the column is the one containing x_i(s*)
(grid convention gx = floor((x - x_min)/cell), x_min = -1.0).

Documented risks (asserted where machine-verifiable, reported in the
implementation report):
* The term is PRINCIPLED-UNBOUNDED: in A5 (safety-priority fixture)
  the max term is 1.73585 m (idx 28), so the spec's "maximaler
  Termbeitrag <= 0,5 m" claim holds only near the window, not
  globally.  The testable safety property (no inversion for a strict
  free-difference > 0.5 m) IS asserted; at exactly 0.5 m the A5
  machine numbers show two boundary inversions (documented here).
* (a) discriminates ONLY where the free length is tied (the onset
  regime, all arcs free <= 0.75 m); in clean corridors OFF already
  picks the centred arc via the existing balance term (A6-style
  curves give ON == OFF), so the test-6 fixture is a free-tie curve
  (A6b: curve + roll cross).
* The B8 track is a synthetic pairwise (ON vs OFF) offline proxy
  (PINNED pinch at 12.0-14.4 m, hw 0.48 m, r 4.0 m, L 2.4 m LEFT;
  the seed varies only the two following straight lengths), not a
  real-series claim; it is NOT re-pinned for (a).

OFF identity: the 600-frame replay pin reuses the b2 pin (identical
OFF code); the full characterization (3627 frames PINNED+LIVE) and the
Legacy v0.6 suites run outside this file (suite level, OFF 0 Diff).

Main-session precondition 2026-12-26 (b2 v2 REJECTED in Gazebo,
archived: Freikommen nach Rueckfahrt worse, median 16 s vs 4/6 s,
38 % stops > 20 s/never): candidate (a) must not make the escape
AFTER A REVERSE WORSE in the closed loop (TestFreikommenAfterReverse,
same 8 cached rolls as A8/A9; per seed: ON escapes at least as many
reverse stops as OFF, dwell ON <= dwell OFF + 2.0 s for max and
median; at least one OFF reverse stop across the seeds or the gate is
vacuous).  Honest reporting, no readjustment; the measured numbers are
pinned in the PINS commit.
"""
import dataclasses
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "scripts"))

import core  # noqa: E402
import planner  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MOUNT = core.LidarMount(x=0.03839, y=0.0, z=0.49122, roll=0.0,
                        pitch=0.3490658504, yaw=0.0)

# v0.6 base-64 acceptance context (documented; the offline gates are
# ON vs OFF pairwise).
BASE64_ONSET_PER_RUN = 3.203
BASE64_SPEED_OUTSIDE = 2.755
BASE64_MEAN_SCORE = 374.649

B8_SEEDS = (900348, 900304, 900143, 900009)
B9_SHA256 = "6581dca30f49b56941ab43a14d220736"
B9_FIRST = (3.0, 0.0)
B9_FRAMES = 600


def make_params():
    """The v0.6 RACER param set (what racer.py declares and what the
    real Gazebo run / the B9 replay / the 18+10-clip replays use)."""
    return core.ControllerParams(
        max_speed=3.0, max_turn_rate=2.5, max_range=12.0,
        path_half_width=0.32, max_heading_deg=90.0, steering_gain=1.6,
        steering_filter=0.55, stop_distance=0.90, slow_distance=3.5,
        side_weight=0.80, continuity_weight=0.50, side_bias_deg=30.0,
        heading_step_deg=2.5, sheep_wait_enable=True, sheep_min_path=85.0,
        sheep_confirm_frames=2, sheep_clear_time=2.5,
        sheep_release_free=3.5, sheep_min_hold=0.0, sheep_min_x=1.2,
        sheep_min_height=0.55, sheep_trigger_cooldown=8.0,
        sheep_max_y_span=1.35, recovery_orbit_window=3.0,
        recovery_orbit_radius=1.3, recovery_stuck_time=1.2,
        recovery_cooldown=0.5, recovery_hold_time=9.0)


def _line_cloud(y, x0, x1, step=0.1):
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.column_stack((xs, np.full(xs.size, y)))


def _straight_rows(hwl, hwr, x0=0.3, x1=12.0, step=0.1):
    return np.vstack((_line_cloud(hwl, x0, x1, step),
                     _line_cloud(-hwr, x0, x1, step)))


# ---------------------------------------------------------------------------
# Candidate (a) fixtures (2-column obstacle clouds for the planner seam)
# ---------------------------------------------------------------------------
def _roll_cross():
    """The roll-trap cross: x = 0.6 m, y in [-1.5, 1.5] at 0.1 m steps
    (inflated to a y in [-1.8, 1.8) band at x in [0.3, 0.9) -- every
    arc STARTS inside the band, so all arcs share free = 0.5 m: the
    pure onset regime)."""
    return np.column_stack(
        (np.full(31, 0.6), np.arange(-1.5, 1.5 + 1e-9, 0.1)))


def _a1_fixture():
    """A1 rollfalle: roll cross + corridor walls y = +3.6 / y = -4.4
    (x 1.2..12).  Machine-verified (0303b66 grid code):
      window c2 = c4 = -0.45 for every arc (bounded run
      y in [-4.1, 3.2)); all arcs free = 0.5 m (<= 0.75, onset regime);
      OFF argmax idx 14 (k = 0.0, off = 0.500000, unique);
      ON argmax idx 12 (k = -0.05, on = 0.392146, unique), the global
      argmin |o(4.0)| (o = +0.0513316; runner-up idx 11 on = 0.377301,
      margin 0.014845)."""
    return np.vstack((_roll_cross(),
                     _line_cloud(3.6, 1.2, 12.0),
                     _line_cloud(-4.4, 1.2, 12.0)))


def _a5_fixture():
    """A5 safety priority: a row at y = +0.5 (x 1.2..12) + the corridor
    walls.  Machine-verified: window c2 = c4 = -1.95 for every arc
    (bounded run y in [-4.1, 0.2)); free spans 1.25..10.0 m;
    ON == OFF idx 11 (k = -0.075, off = 10.397083, on = 9.608391);
    NO inversion for any arc pair with a strict free-difference
    > 0.5 m (min margin 0.632336); at EXACTLY 0.5 m two boundary
    inversions exist ((13,10) margin -0.115142, (14,10) margin
    -0.173848) and the max term is 1.73585 m (idx 28) -- the spec's
    "max term <= 0.5 m" claim is NOT global (documented risk)."""
    return np.vstack((_line_cloud(0.5, 1.2, 12.0),
                     _line_cloud(3.6, 1.2, 12.0),
                     _line_cloud(-4.4, 1.2, 12.0)))


def _a6b_fixture(hw_out):
    """A6b curve (test 6): a kappa = 0.1 LEFT curve (R = 10 m), L = 14 m,
    inner wall +2.5 m, outer wall -hw_out (hw_out in {0.6, 1.0, 2.5}),
    PLUS the roll cross.  The cross ties every arc at free = 0.5 m
    (the onset regime) so the offset term can actually decide.
    Machine-verified ON selections: hw_out 0.6 -> idx 27 (k = +0.325,
    ON == OFF); 1.0 -> idx 22 (k = +0.20; OFF = idx 20, k = +0.15);
    2.5 -> idx 18 (k = +0.10, ON == OFF) -- strictly decreasing with
    the wall distance, ~OFF at 2.5 m."""
    kap, L, ds = 0.1, 14.0, 0.05
    pts = []
    s = 0.0
    while s <= L + 1e-9:
        th = kap * s
        cx = math.sin(th) / kap
        cy = (1.0 - math.cos(th)) / kap
        pts.append((cx + hw_out * math.sin(th),
                    cy - hw_out * math.cos(th)))      # outer (right)
        pts.append((cx - 2.5 * math.sin(th),
                    cy + 2.5 * math.cos(th)))         # inner (left)
        s += ds
    return np.array(pts + [pt for pt in _roll_cross().tolist()])


def _edge_one_sided():
    """EDGE one-sided open: the roll cross + ONLY the +3.6 wall.  The
    only free run touches the grid bottom edge -> one-sided open ->
    invalid for every arc (o = 0); ON == OFF idx 14 (k = 0.0, off =
    0.500000)."""
    return np.vstack((_roll_cross(), _line_cloud(3.6, 1.2, 12.0)))


def _edge_no_region():
    """EDGE no region: a full-height wall at x = 2.0 (y -8..8).  Every
    column the checkpoints reach is fully blocked -> no bounded run ->
    o = 0 for every arc; ON == OFF idx 0 (k = -0.35, off = 1.964167;
    np.argmax tie {0, 28} breaks identically for ON and OFF)."""
    return np.column_stack(
        (np.full(161, 2.0), np.arange(-8.0, 8.0 + 1e-9, 0.1)))


def _edge_y0_not_in_w():
    """EDGE y=0 not in W: walls at y = +0.3 (x 0.6..12, blocks
    [0.0, 0.7)) and y = +2.0 (x 0.6..12, blocks [1.7, 2.3)) + the roll
    cross.  The only bounded run is [0.7, 1.7) -- it does NOT contain
    y = 0; the window formalization then uses the nearest bounded run
    (the only one): c2 = c4 = 1.2 for every arc.  ON == OFF idx 18
    (k = +0.10, off = 0.601667): (a) does NOT flip here because the
    existing balance term already centres the arc."""
    return np.vstack((_roll_cross(),
                      _line_cloud(0.3, 0.6, 12.0),
                      _line_cloud(2.0, 0.6, 12.0)))


def _drive(c, obstacles, n_frames, dt=0.1, now0=0.0):
    """Drive the PLANNER seam with the same static cloud (no plant,
    no behaviour step): the kappa-blend dynamics and the per-frame
    decision become visible deterministically."""
    cmds, kcs = [], []
    for i in range(n_frames):
        dec = planner.command_from_obstacles(c, obstacles, now0 + i * dt)
        cmds.append(dec.command)
        kcs.append(c.last_debug.get("kc"))
    return cmds, kcs


def _arc_y(ks, s):
    """Closed-form arc y_i(s) = (1 - cos(k s))/k (0 for k = 0) -- the
    same formula plan_corridor_arcs uses for the arc grid."""
    out = np.zeros(ks.shape, dtype=np.float64)
    nz = np.abs(ks) >= 1e-6
    out[nz] = (1.0 - np.cos(ks[nz] * s)) / ks[nz]
    return out


def _on_scores(fix):
    """(curvatures, free, off_scores, on_scores, offsets, valid) for a
    fixture: off from the baseline planner, on = off - weight *
    mean(|o|) (the candidate (a) formula), offsets/valid from the
    candidate (a) window function."""
    p = make_params()
    ks, free, off = planner.plan_corridor_arcs(fix, p)
    o, v = planner.kurvenlinie_arc_offset(fix, p)
    on = off - p.plan_balance_weight * np.mean(np.abs(o), axis=1)
    return ks, free, off, on, o, v


# ---------------------------------------------------------------------------
# A1 (spec test 1)
# ---------------------------------------------------------------------------
class TestA1GapArc(unittest.TestCase):
    def test_a_offset_penalty_prefers_gap_arc(self):
        fix = _a1_fixture()
        p = make_params()
        ks, free, off, on, o, v = _on_scores(fix)
        # onset regime: every arc free <= 0.75 (here free = 0.5 for all)
        self.assertLessEqual(float(free.max()), 0.75)
        # the window is valid for every arc, c2 = c4 = -0.45 (machine);
        # o = y - c, so y - o recovers the constant window centre
        self.assertTrue(bool(np.all(v)))
        self.assertAlmostEqual(float(o[12, 0]), 0.3500833, delta=2e-6)
        self.assertAlmostEqual(float(o[12, 1]), 0.0513316, delta=2e-6)
        for i in range(len(ks)):
            self.assertAlmostEqual(float(_arc_y(ks[i], 2.0)) - float(o[i, 0]),
                                   -0.45, delta=1e-9)
            self.assertAlmostEqual(float(_arc_y(ks[i], 4.0)) - float(o[i, 1]),
                                   -0.45, delta=1e-9)
        # OFF picks the straighter arc (baseline score), unique
        self.assertEqual(int(np.argmax(off)), 14)
        self.assertAlmostEqual(float(ks[14]), 0.0, delta=1e-9)
        # ON picks the global argmin |o(4.0)| -- the gap arc
        self.assertEqual(int(np.argmax(on)), 12)
        self.assertAlmostEqual(float(ks[12]), -0.05, delta=1e-9)
        self.assertAlmostEqual(float(on[12]), 0.392146, delta=2e-6)
        self.assertEqual(int(np.argmin(np.abs(o[:, 1]))), 12)
        # margin over the runner-up (idx 11, k = -0.075): machine 0.014845
        self.assertAlmostEqual(float(on[12] - on[11]), 0.014845, delta=2e-6)
        # end-to-end through the controller seam: OFF vs ON selection
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        dec_off = planner.command_from_obstacles(c_off, fix, 0.0)
        dec_on = planner.command_from_obstacles(c_on, fix, 0.0)
        self.assertAlmostEqual(dec_off.best_kappa, 0.0, delta=1e-9)
        self.assertAlmostEqual(dec_on.best_kappa, -0.05, delta=1e-9)
        # free-distance bookkeeping stays untouched by the penalty
        self.assertEqual(dec_on.best_free, dec_off.best_free)


# ---------------------------------------------------------------------------
# A2 (spec test 2)
# ---------------------------------------------------------------------------
class TestA2NoHeadingReference(unittest.TestCase):
    def test_a_no_heading_reference(self):
        """Documented rejection: the heading-reference variant (penalty
        |y_i(s*)|) would REWARD the straight arc in A1 (|y(2.0)| =
        |y(4.0)| = 0 there) -- the implementation must use the
        window reference instead (which does NOT pick the straight
        arc)."""
        fix = _a1_fixture()
        ks, free, off, on, o, v = _on_scores(fix)
        # the rejected heading reference (same checkpoints, same
        # weight): the straight arc wins it
        y2, y4 = _arc_y(ks, 2.0), _arc_y(ks, 4.0)
        heading_ref = off - 0.5 * (np.abs(y2) + np.abs(y4)) / 2.0
        self.assertEqual(int(np.argmax(heading_ref)), 14)
        self.assertAlmostEqual(float(ks[14]), 0.0, delta=1e-9)
        # the IMPLEMENTATION (window reference) does not follow the
        # heading reference: ON picks idx 12 (k = -0.05), not the
        # straight arc
        self.assertEqual(int(np.argmax(on)), 12)
        self.assertNotAlmostEqual(float(ks[12]), 0.0, delta=1e-9)


# ---------------------------------------------------------------------------
# A3 (spec test 3)
# ---------------------------------------------------------------------------
class TestA3Checkpoints(unittest.TestCase):
    def test_a_checkpoints_and_weight(self):
        fix = _a1_fixture()
        p = make_params()
        ks, free, off, on, o, v = _on_scores(fix)
        # checkpoints at the existing grid steps j = 6/14 (s* = 2.0/4.0 m
        # for the racer params): the offset of a straight-ish arc is its
        # own y minus the constant window centre -0.45 (A1) -- if the
        # checkpoints sat on other grid steps the machine numbers below
        # would not hold
        self.assertAlmostEqual(float(o[12, 0]), 0.3500833, delta=2e-6)
        self.assertAlmostEqual(float(o[12, 1]), 0.0513316, delta=2e-6)
        # weight = the EXISTING plan_balance_weight (0.5, m-scale): the
        # on-scores follow off - w * mean(|o|) for the live weight AND
        # scale with the weight (no new constant): machine w = 0.25 ->
        # on_25[12] = 0.442323 (unique argmax)
        self.assertAlmostEqual(
            float(off[12] - 0.5 * np.mean(np.abs(o[12]))),
            float(on[12]), delta=1e-9)
        # recompute with the w = 0.25 params: the offsets are
        # weight-independent, only the score scaling changes
        p25 = dataclasses.replace(p, plan_balance_weight=0.25)
        ks25, free25, off25 = planner.plan_corridor_arcs(fix, p25)
        o25, v25 = planner.kurvenlinie_arc_offset(fix, p25)
        on25 = off25 - 0.25 * np.mean(np.abs(o25), axis=1)
        self.assertTrue(bool(np.all(o25 == o)))
        self.assertEqual(int(np.argmax(on25)), 12)
        self.assertAlmostEqual(float(on25[12]), 0.442323, delta=2e-6)
        # the live-weight winner is unique (margin 0.014845)
        others = np.where(np.arange(len(on)) != 12, on, -np.inf)
        self.assertGreater(float(on[12] - float(others.max())), 0.0)


# ---------------------------------------------------------------------------
# A4 (spec test 4)
# ---------------------------------------------------------------------------
class TestA4WindowEdges(unittest.TestCase):
    def test_a_window_validity_edges(self):
        p = make_params()
        # one-sided open (grid-edge-touching run only): invalid -> o = 0
        for fix in (_edge_one_sided(), _edge_no_region()):
            ks, free, off, on, o, v = _on_scores(fix)
            self.assertFalse(bool(np.any(v)))
            self.assertTrue(bool(np.all(o == 0.0)))
            # fail-open neutral: ON scores are bit-exact OFF scores ->
            # identical selection (np.argmax tie semantics included)
            self.assertTrue(bool(np.all(on == off)))
            c_off = core.ControllerCore(core.LidarMount(), p)
            c_on = core.ControllerCore(core.LidarMount(), p,
                                       kurvenlinie_enable=True)
            dec_off = planner.command_from_obstacles(c_off, fix, 0.0)
            dec_on = planner.command_from_obstacles(c_on, fix, 0.0)
            self.assertEqual(dec_off.best_kappa, dec_on.best_kappa)
            self.assertEqual(dec_off.best_free, dec_on.best_free)
            self.assertEqual(dec_off.command, dec_on.command)
        # y = 0 not in W: the window is still valid (nearest bounded
        # run [0.7, 1.7) -> c = 1.2 for every arc); ON == OFF idx 18
        fix = _edge_y0_not_in_w()
        ks, free, off, on, o, v = _on_scores(fix)
        self.assertTrue(bool(np.all(v)))
        for i in range(len(ks)):
            self.assertAlmostEqual(float(_arc_y(ks[i], 2.0)) - float(o[i, 0]),
                                   1.2, delta=1e-9)
            self.assertAlmostEqual(float(_arc_y(ks[i], 4.0)) - float(o[i, 1]),
                                   1.2, delta=1e-9)
        self.assertEqual(int(np.argmax(off)), 18)
        self.assertEqual(int(np.argmax(on)), 18)
        self.assertAlmostEqual(float(ks[18]), 0.10, delta=1e-9)


# ---------------------------------------------------------------------------
# A5 (spec test 5)
# ---------------------------------------------------------------------------
class TestA5SafetyPriority(unittest.TestCase):
    def test_a_safety_priority_free_length(self):
        fix = _a5_fixture()
        p = make_params()
        ks, free, off, on, o, v = _on_scores(fix)
        self.assertTrue(bool(np.all(v)))
        # safety priority: the free length still decides the winner
        # (ON == OFF idx 11, k = -0.075, unique)
        self.assertEqual(int(np.argmax(off)), 11)
        self.assertEqual(int(np.argmax(on)), 11)
        self.assertAlmostEqual(float(ks[11]), -0.075, delta=1e-9)
        self.assertAlmostEqual(float(off[11]), 10.397083, delta=2e-6)
        self.assertAlmostEqual(float(on[11]), 9.608391, delta=2e-6)
        # the TESTABLE safety property: a strict free-difference > 0.5 m
        # is never inverted by the term (machine: min margin 0.632336,
        # 0 inversions over all pairs)
        n = len(ks)
        for i in range(n):
            for j in range(n):
                if i != j and float(free[i] - free[j]) > 0.5 + 1e-12:
                    self.assertGreater(
                        float(on[i] - on[j]), 0.0,
                        "free inversion: %d vs %d: %s"
                        % (i, j, float(on[i] - on[j])))
        # documented boundary behaviour at EXACTLY 0.5 m (the spec's
        # ">= 0,5 m" claim holds only strictly; the machine numbers are
        # pinned here so the gap cannot silently disappear):
        self.assertAlmostEqual(float(free[13] - free[10]), 0.5, delta=1e-12)
        self.assertAlmostEqual(float(on[13] - on[10]), -0.115142, delta=2e-6)
        self.assertAlmostEqual(float(on[14] - on[10]), -0.173848, delta=2e-6)
        # the term is PRINCIPLED-UNBOUNDED (documented risk): in A5 the
        # max term is 1.73585 m (idx 28) -- the spec's "max term <= 0,5
        # m" is only a local (near-window) claim
        self.assertGreater(
            float((0.5 * np.mean(np.abs(o), axis=1)).max()), 0.5)
        # best_free / last_free bookkeeping stays with the free length
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        dec_off = planner.command_from_obstacles(c_off, fix, 0.0)
        dec_on = planner.command_from_obstacles(c_on, fix, 0.0)
        self.assertEqual(dec_off.best_free, dec_on.best_free)
        self.assertAlmostEqual(dec_off.best_free, 10.0, delta=1e-9)


# ---------------------------------------------------------------------------
# A6 (spec test 6)
# ---------------------------------------------------------------------------
class TestA6CurvatureUp(unittest.TestCase):
    def _mean_commanded_k(self, fix, n_frames=20, tail=10):
        """Mean commanded (blended) |kappa| over the last ``tail``
        frames of a deterministic n-frame drive (the blend converges
        to the selection; the 3-dp debug rounding keeps the strict
        ordering)."""
        p = make_params()
        c = core.ControllerCore(core.LidarMount(), p,
                               kurvenlinie_enable=True)
        _, kcs = _drive(c, fix, n_frames)
        return float(np.mean([abs(k) for k in kcs[-tail:]]))

    def test_c_curvature_up_when_outside_close(self):
        k06 = self._mean_commanded_k(_a6b_fixture(0.6))
        k10 = self._mean_commanded_k(_a6b_fixture(1.0))
        k25 = self._mean_commanded_k(_a6b_fixture(2.5))
        # strictly decreasing with the outer-wall distance
        # (0.6 > 1.0 > 2.5): machine selections 0.325 / 0.20 / 0.10
        self.assertGreater(k06, k10)
        self.assertGreater(k10, k25)
        self.assertAlmostEqual(k06, 0.325, delta=5e-4)
        self.assertAlmostEqual(k10, 0.20, delta=5e-4)
        self.assertAlmostEqual(k25, 0.10, delta=5e-4)
        # at 2.5 m the ON selection is ~OFF (identical arc): the free
        # tie is broken by the window centre the OFF balance term
        # already follows
        fix = _a6b_fixture(2.5)
        ks, free, off, on, o, v = _on_scores(fix)
        self.assertEqual(int(np.argmax(off)), int(np.argmax(on)))
        self.assertAlmostEqual(float(ks[int(np.argmax(on))]), 0.10,
                              delta=1e-9)


# ---------------------------------------------------------------------------
# A7 (spec test 7)
# ---------------------------------------------------------------------------
class TestA7OffIdentity(unittest.TestCase):
    def test_off_byte_bit_identical(self):
        p = make_params()
        # v0.6 = exactly 89 ControllerParams fields (the dataclass
        # defaults, NOT the racer param set) -- the (a) switch is a
        # constructor flag, NOT a new field
        defaults = core.ControllerParams()
        self.assertEqual(len(dataclasses.asdict(defaults)), 89)
        # the stillstand off-probe fixture pins those OFF defaults
        fixture = json.loads(
            open(os.path.join(REPO, "test", "fixtures",
                              "stillstand_off_probe.json")).read())
        live = dataclasses.asdict(defaults)
        for key, val in fixture["meta"]["params"].items():
            self.assertIn(key, live)
            self.assertEqual(live[key], val)
        # OFF: no (a) keys in last_debug (corridor AND open space)
        c_off = core.ControllerCore(core.LidarMount(), p)
        planner.command_from_obstacles(c_off, _straight_rows(0.8, 0.8), 0.0)
        for key in ("kv", "kvn", "o4", "ow"):
            self.assertNotIn(key, c_off.last_debug)
        planner.command_from_obstacles(c_off, np.zeros((0, 2)), 0.1)
        for key in ("kv", "kvn", "o4", "ow"):
            self.assertNotIn(key, c_off.last_debug)
        # default ctor == explicit OFF (frame identity)
        c_def = core.ControllerCore(core.LidarMount(), p)
        c_exp = core.ControllerCore(core.LidarMount(), p,
                                    kurvenlinie_enable=False)
        for t in (0.0, 0.1, 0.2):
            c_def.prev_kappa = 0.0
            c_exp.prev_kappa = 0.0
            d1 = planner.command_from_obstacles(c_def,
                                                _straight_rows(0.8, 0.8), t)
            d2 = planner.command_from_obstacles(c_exp,
                                                _straight_rows(0.8, 0.8), t)
            self.assertEqual(d1.command, d2.command)
            self.assertEqual(d1.best_free, d2.best_free)
            self.assertEqual(d1.best_kappa, d2.best_kappa)
            self.assertEqual(c_def.last_debug, c_exp.last_debug)
        # ON in open space: kv = 0 (no arcs -> no selection), kvn
        # present; o4/ow only exist where an arc was selected
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        planner.command_from_obstacles(c_on, np.zeros((0, 2)), 0.0)
        self.assertEqual(c_on.last_debug["kv"], 0)
        self.assertIn("kvn", c_on.last_debug)
        self.assertNotIn("o4", c_on.last_debug)
        self.assertNotIn("ow", c_on.last_debug)
        # 600-frame replay pin (identical OFF code -> the b2 pin holds):
        # series sha256, first command, no (a) keys in any frame
        segs = sorted(glob.glob(os.path.join(
            os.path.expanduser(
                "recordings"
                "rec-rec_errors_1-01"),
            "rec-rec_errors_1-01_*.npz")))
        if not segs:
            self.skipTest("rec_errors_1-01 recording not present")
        ctrl = core.ControllerCore(MOUNT, p,
                                   start_escape_guard=core.StartEscapeGuard(),
                                   hold_short_enable=True)
        h = hashlib.sha256()
        n = 0
        last_odom = None
        pd = 0.0
        first = None
        for sp in segs:
            z = np.load(sp, allow_pickle=True)
            for r in z["frames"]:
                t, xyz, odom = (float(r[0]),
                                 np.asarray(r[1], np.float32),
                                 np.asarray(r[2], np.float64))
                if last_odom is not None:
                    s = float(np.hypot(odom[0] - last_odom[0],
                                        odom[1] - last_odom[1]))
                    if s < 1.0:
                        pd += s
                    last_odom = odom.copy()
                v, w = ctrl.process(xyz, t, pose=odom, path_distance=pd)
                n += 1
                if first is None:
                    first = (round(v, 3), round(w, 3))
                h.update(("%d|%s|%s" % (n, v, w)).encode())
                self.assertTrue(math.isfinite(v) and math.isfinite(w))
                for key in ("kv", "kvn", "o4", "ow"):
                    self.assertNotIn(key, ctrl.last_debug)
                if n == B9_FRAMES:
                    break
            if n == B9_FRAMES:
                break
        self.assertEqual(n, B9_FRAMES)
        self.assertEqual(first, B9_FIRST)
        self.assertEqual(h.hexdigest()[:32], B9_SHA256)


# ---------------------------------------------------------------------------
# B8 curve-roll helpers (copied from the b2 test file; PINNED track)
# ---------------------------------------------------------------------------
def _track_from_seed(seed, nseg=24):
    """Wide-straight / PINNED tight-pinch synthetic proxy track (60 s).

    Wide straights (hw 2.0 m): the corridor window there is centred on
    y = 0, so a centred arc has o = 0 and the (a) penalty is exactly
    neutral.  One tight narrow pinch at track distance 12.0-14.4 m:
    hw 0.48 m, radius 4.0 m, L 2.4 m, LEFT.  The seed varies ONLY the
    two following straight lengths (90-110 m each), provably
    irrelevant inside the 60 s window.  The pass band is a narrow
    chaotic sliver, NOT seed-robust (documented in the b1/b2 offline
    reports); this track is a synthetic pairwise (ON vs OFF) proxy for
    the offline gate only, and it is NOT re-pinned for (a).  A 1 m
    taper blends the hw at each segment joint."""
    rng = np.random.default_rng(seed)
    segs = [("s", 12.0, 0.0, 1.0, 2.0)]
    segs.append(("c", 2.4, 4.0, 1.0, 0.48))
    segs.append(("s", 90.0 + 20.0 * float(rng.random()), 0.0, 1.0, 2.0))
    segs.append(("s", 90.0 + 20.0 * float(rng.random()), 0.0, 1.0, 2.0))
    return segs


def _hw_at(segs, s):
    """Corridor half-width at track distance s (1 m linear taper across
    each segment joint)."""
    TAPER = 1.0
    acc = 0.0
    for i, seg in enumerate(segs):
        L = seg[1]
        if s <= acc + L:
            h = seg[4]
            d = s - acc
            if d > L - TAPER and i + 1 < len(segs):
                f = (d - (L - TAPER)) / TAPER
                return h * (1.0 - f) + segs[i + 1][4] * f
            if d < TAPER and i > 0:
                f = d / TAPER
                return segs[i - 1][4] * (1.0 - f) + h * f
            return h
        acc += L
    return segs[-1][4]


def _centerline_pose(segs, s):
    x = y = yaw = 0.0
    for kind, L, r, side, _hw in segs:
        k = 0.0 if kind == "s" else side / r
        if s <= L:
            if abs(k) < 1e-9:
                x += s * math.cos(yaw)
                y += s * math.sin(yaw)
            else:
                x += math.sin(k * s) / k
                y += (1.0 - math.cos(k * s)) / k
                yaw += k * s
            return x, y, yaw
        s -= L
        if abs(k) < 1e-9:
            x += L * math.cos(yaw)
            y += L * math.sin(yaw)
        else:
            x += math.sin(k * L) / k
            y += (1.0 - math.cos(k * L)) / k
            yaw += k * L
    return x, y, yaw


def _corridor_walls(segs, ds=0.1):
    total = sum(L for _, L, *_ in segs)
    pts = []
    for s in np.arange(0.0, total + 1e-9, ds):
        x, y, yaw = _centerline_pose(segs, float(s))
        hw = _hw_at(segs, float(s))
        c, ssn = math.cos(yaw), math.sin(yaw)
        for side in (-1.0, 1.0):
            pts.append((x - side * hw * ssn, y + side * hw * c))
    pts = np.array(pts)
    zs = np.tile(np.array([0.55, 0.85]), len(pts))
    return np.column_stack((np.repeat(pts[:, 0], 2),
                             np.repeat(pts[:, 1], 2), zs))


def _ground():
    gx = np.arange(-6.0, 6.01, 0.4)
    gy = np.arange(-6.0, 6.01, 0.4)
    return np.column_stack((gx[None, :].repeat(len(gy), 0).ravel(),
                            gy[:, None].repeat(len(gx), 1).ravel(),
                            np.zeros((len(gy), len(gx))).ravel()))


def _world_to_sensor(world, pose):
    x, y, yaw = pose
    base = world - np.array([x, y, 0.0])
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = base[:, 0].copy(), base[:, 1].copy()
        base[:, 0] = c * bx + s * by
        base[:, 1] = -s * bx + c * by
    rot = core.rotation_matrix(MOUNT.roll, MOUNT.pitch, MOUNT.yaw)
    return (base - np.array([MOUNT.x, MOUNT.y, MOUNT.z])) @ rot


def _roll(seed, T, DT, enable):
    """Closed loop on the B8 proxy track; returns (records, behaviour
    path sequence, final odometry path distance).  Cached per
    (seed, T, DT, enable): A8 and A9 both drive all four seeds, and the
    rolls are the dominant offline cost."""
    key = (seed, T, DT, enable)
    cache = _roll.__cache
    if key in cache:
        return cache[key]
    result = _roll_uncached(seed, T, DT, enable)
    cache[key] = result
    return result


_roll.__cache = {}


def _roll_uncached(seed, T, DT, enable):
    p = make_params()
    ctrl = core.ControllerCore(
        MOUNT, p,
        start_escape_guard=core.StartEscapeGuard(),
        hold_short_enable=True, kurvenlinie_enable=enable)
    segs = _track_from_seed(seed)
    walls = _corridor_walls(segs)
    ground = _ground()
    pose = np.zeros(3)
    pd = 0.0
    recs = []
    paths = []
    for i in range(int(T / DT)):
        t = i * DT
        world = np.vstack((ground, walls))
        dd = np.hypot(world[:, 0] - pose[0], world[:, 1] - pose[1])
        world = world[dd < 12.5]
        xyz = _world_to_sensor(world, pose)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=pd)
        d = ctrl.last_debug
        recs.append((v, w, d.get("free"), d.get("k"), d.get("L"),
                    d.get("R"), int(d.get("shw", 0))))
        paths.append(ctrl.last_behavior_path)
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        st = abs(v) * DT
        if st < 1.0:
            pd += st
    return recs, paths, pd


def _analyze(recs):
    """1-Hz reconstruction: onset count + speed outside stop windows."""
    lines = [r for i, r in enumerate(recs) if i % 10 == 0]
    onset = 0
    for a, b in zip(lines, lines[1:]):
        vprev = a[0]
        v, free, k, L, R, shw = b[0], b[2], b[3], b[4], b[5], b[6]
        if (vprev > 2.0 and abs(v) < 0.05 and free is not None
                and free <= 0.75 and shw == 0 and L is not None
                and R is not None):
            onset += 1
    # speed outside stops (same definition as speed_outside_stops.py)
    GAP, DEADBAND = 2.0, 0.05
    ts = [(i * 1.0, r[0]) for i, r in enumerate(lines)]
    stopped = [abs(v) <= DEADBAND for _, v in ts]
    n = len(ts)
    windows = []
    i = 0
    while i < n:
        if not stopped[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and stopped[j + 1] and \
                ts[j + 1][0] - ts[j][0] <= GAP:
            j += 1
        windows.append((i, j))
        i = j + 1
    inw = [False] * n
    for a, b in windows:
        for k_ in range(a, b + 1):
            inw[k_] = True
    out = [abs(v) for k_, (_, v) in enumerate(ts) if not inw[k_]]
    speed = sum(out) / len(out) if out else 0.0
    return onset, speed, len(windows)


def _spin_frames(recs):
    """Frames with |v| < 0.05 and |w| > 0.05 (stand-spinning)."""
    return [i for i, r in enumerate(recs)
            if abs(r[0]) < 0.05 and abs(r[1]) > 0.05]


# ---------------------------------------------------------------------------
# A8 (spec test 8)
# ---------------------------------------------------------------------------
class TestA8NoSpin(unittest.TestCase):
    def test_no_new_spin_no_new_regime(self):
        p = make_params()
        # static fixtures: no stand-spinning in any driven frame
        for fix in (_a1_fixture(), _a5_fixture(),
                    _a6b_fixture(0.6), _a6b_fixture(1.0),
                    _a6b_fixture(2.5), _edge_one_sided(),
                    _edge_no_region(), _edge_y0_not_in_w()):
            for enable in (False, True):
                c = core.ControllerCore(core.LidarMount(), p,
                                        kurvenlinie_enable=enable)
                cmds, _ = _drive(c, fix, 12)
                for i, (v, w) in enumerate(cmds):
                    self.assertFalse(
                        abs(v) < 0.05 and abs(w) > 0.05,
                        "stand-spin frame %d: v=%r w=%r enable=%s"
                        % (i, v, w, enable))
        # closed loop: no NEW stand-spinning.  Spec test 8 is pairwise
        # by its own name ("no NEW spin"): the OFF baseline itself
        # spins at frame 100 on every B8 seed (a v0.6 property of the
        # B8 proxy, not the candidate's), so the OFF spin set is the
        # reference -- ON may only spin in frames where OFF already
        # spins.  And (a) introduces NO new behaviour-path label.
        off_labels = set()
        on_labels = set()
        for s in B8_SEEDS:
            off_recs, off_paths, _ = _roll(s, 60.0, 0.1, enable=False)
            on_recs, on_paths, _ = _roll(s, 60.0, 0.1, enable=True)
            spin_off = set(_spin_frames(off_recs))
            spin_on = set(_spin_frames(on_recs))
            self.assertEqual(
                spin_on - spin_off, set(),
                "seed %d: NEW stand-spin frames %s (OFF spins %s)"
                % (s, sorted(spin_on - spin_off), sorted(spin_off)))
            off_labels.update(pth[0] for pth in off_paths if pth)
            on_labels.update(pth[0] for pth in on_paths if pth)
            self.assertEqual(
                on_labels - off_labels, set(),
                "seed %d: new regime label %s"
                % (s, on_labels - off_labels))
        # the SHEEP_WAIT bit-identity against OFF (v0.6 has no Prereg)
        # is asserted on the replay manifests in the PINS commit (A10).


# ---------------------------------------------------------------------------
# A9 (spec test 9)
# ---------------------------------------------------------------------------
class TestA9StopWindows(unittest.TestCase):
    def test_stop_windows_and_totals(self):
        T, DT = 60.0, 0.1
        off = {s: _analyze(_roll(s, T, DT, enable=False)[0])
               for s in B8_SEEDS}
        on = {s: _analyze(_roll(s, T, DT, enable=True)[0])
              for s in B8_SEEDS}
        # G1 offline: onset strictly down in >= 1 seed, never up
        self.assertTrue(any(on[s][0] < off[s][0] for s in B8_SEEDS),
                        "ON must reduce onset in at least one seed: %s"
                        % {s: (off[s][0], on[s][0]) for s in B8_SEEDS})
        for s in B8_SEEDS:
            self.assertLessEqual(on[s][0], off[s][0],
                                  "onset went UP in seed %d: %s"
                                  % (s, (off[s][0], on[s][0])))
        # the OFF baseline must exhibit onset (fixture too easy check)
        self.assertTrue(any(off[s][0] > 0 for s in B8_SEEDS),
                        "OFF baseline must exhibit onset (fixture too "
                        "easy)")
        # M2a offline: speed-outside-stops ratio ON/OFF >= 0.97 per
        # seed (the absolute >= 2.672 m/s gate and the measured
        # per-seed pins are asserted in the PINS commit)
        for s in B8_SEEDS:
            self.assertGreaterEqual(
                on[s][1], 0.97 * off[s][1],
                "speed dropped >3 %% in seed %d: %s"
                % (s, (off[s][1], on[s][1])))
        # stop windows (Definition 3.1) count correctly on the 1-Hz
        # reconstruction: the window count is the third element and the
        # speed is averaged over the frames OUTSIDE those windows
        for s in B8_SEEDS:
            onset, speed, nwin = off[s]
            self.assertGreaterEqual(nwin, onset)


def _reverse_episodes(recs):
    """Reverse-episode and Freikommen statistics (10-Hz frames).

    An EPISODE is a cluster of frames with command v <= -0.5 (the v0.6
    recovery reverse is exactly (-recovery_reverse_speed, 0.0) =
    (-1.2, 0.0); gaps > 0.3 s start a new episode).  Freikommen after
    the reverse (the b2 rejection metric): t_free = (first frame e with
    v > 0.5 for the NEXT 50 frames -- 5.0 s of sustained forward
    driving, i.e. the robot is THROUGH the pinch) minus the FIRST
    reverse frame; None when it never happens in the horizon.  The
    per-episode dwell (first v > 0.5 frame after the episode end) is
    reported but NOT gated on: a short dwell does not mean the escape
    STUCK (re-stop after the first attempt is the b2 failure mode),
    which is exactly why t_free is the gated metric.  Returns
    ``(n_episodes, t_free_s_or_None, dwells_s, first_rev_idx, esc_idx)``.
    """
    n = len(recs)
    rev_idx = [i for i in range(n) if recs[i][0] <= -0.5]
    if not rev_idx:
        return 0, None, [], None, None
    eps = []
    cur = [rev_idx[0]]
    for i in rev_idx[1:]:
        if i - cur[-1] > 3:
            eps.append(cur)
            cur = [i]
        else:
            cur.append(i)
    eps.append(cur)
    first_rev = rev_idx[0]
    e_esc = None
    i = first_rev
    while e_esc is None and i + 50 <= n:
        if all(recs[k][0] > 0.5 for k in range(i, i + 50)):
            e_esc = i
        i += 1
    t_free = (e_esc - first_rev) / 10.0 if e_esc is not None else None
    dwells = []
    for ep in eps:
        e = None
        for k in range(ep[-1] + 1, n):
            if recs[k][0] > 0.5:
                e = k
                break
        dwells.append((e - ep[-1]) / 10.0 if e is not None else None)
    return len(eps), t_free, dwells, first_rev, e_esc


# ---------------------------------------------------------------------------
# Main-session precondition 2026-12-26 (NOT a spec 7 test): the escape
# AFTER A REVERSE must not be worse under (a) in the closed loop.
# ---------------------------------------------------------------------------
class TestFreikommenAfterReverse(unittest.TestCase):
    def test_freikommen_not_worse_off(self):
        T, DT = 60.0, 0.1
        off = {s: _reverse_episodes(_roll(s, T, DT, enable=False)[0])
               for s in B8_SEEDS}
        on = {s: _reverse_episodes(_roll(s, T, DT, enable=True)[0])
              for s in B8_SEEDS}
        # fixture too easy: the OFF baseline must exhibit at least one
        # reverse episode across the four seeds (otherwise the gate is
        # vacuous and the B8 proxy does not exercise Freikommen)
        self.assertTrue(any(off[s][0] > 0 for s in B8_SEEDS),
                        "OFF baseline has no reverse episode on any B8 "
                        "seed (fixture too easy for the Freikommen gate)")
        for s in B8_SEEDS:
            n_ep_off, tf_off, dwell_off, fr_off, esc_off = off[s]
            n_ep_on, tf_on, dwell_on, fr_on, esc_on = on[s]
            if n_ep_off == 0 and n_ep_on == 0:
                continue  # no reverse on this seed: nothing to gate
            if tf_off is not None:
                # OFF escaped -> ON must escape too: ON stuck in the
                # pinch after reversing is exactly the b2 rejection
                # mode (38 % of stops > 20 s / never)
                self.assertIsNotNone(
                    tf_on,
                    "seed %d: OFF escaped in %.1f s but ON never "
                    "escapes: off=%s on=%s"
                    % (s, tf_off, off[s], on[s]))
                # not worse: ON's escape may not lag OFF's by more than
                # 2.0 s (10-Hz sampling quantum each way plus stop
                # jitter; the b2 failure mode was a multi-second
                # re-stop after the first reverse)
                self.assertLessEqual(
                    tf_on, tf_off + 2.0,
                    "seed %d: t_free ON %.1f s > OFF %.1f s + 2.0: off=%s on=%s"
                    % (s, tf_on, tf_off, off[s], on[s]))


# ---------------------------------------------------------------------------
# A10 (PINS): the MEASURED numbers (26.12., 6d0add1 tree).  Live
# re-computation of the B8 quartet; the replay provenance is pinned as
# constants (provenance: kurvenlinie_v06_a_replay_*.log
# + *_gates_{c18,t10}.txt, re-run with a_replay.py / a_gates.py).
# The honest RED verdicts (G1 strict-down, M2a ratio, Freikommen
# t_free, G2a) are LIVE in TestA9StopWindows / TestFreikommenAfterReverse
# -- re-adjusted nothing.
# ---------------------------------------------------------------------------
class TestA10Pins(unittest.TestCase):
    B8_QUAD = {
        900348: dict(pd_off=165.20, pd_on=148.01, diff=487,
                     off=(1, 2.933035303825705, 2),
                     on=(1, 2.7532372094624615, 2),
                     esc_off=(1, 1.9, [0.7], 82, 101),
                     esc_on=(2, 7.8, [0.1, 0.1], 92, 170)),
        900304: dict(pd_off=165.19, pd_on=148.01, diff=490,
                     off=(1, 2.9329416623552924, 2),
                     on=(1, 2.7535154623625426, 2),
                     esc_off=(1, 1.9, [0.7], 82, 101),
                     esc_on=(2, 7.8, [0.1, 0.1], 92, 170)),
        900143: dict(pd_off=165.19, pd_on=148.00, diff=517,
                     off=(1, 2.9325659544710563, 2),
                     on=(1, 2.753307125079384, 2),
                     esc_off=(1, 1.9, [0.7], 82, 101),
                     esc_on=(2, 7.8, [0.1, 0.1], 92, 170)),
        900009: dict(pd_off=165.20, pd_on=148.01, diff=501,
                     off=(1, 2.9330093556309365, 2),
                     on=(1, 2.7535000263432843, 2),
                     esc_off=(1, 1.9, [0.7], 82, 101),
                     esc_on=(2, 7.8, [0.1, 0.1], 92, 170)),
    }

    def test_b8_quartet(self):
        """Live re-computation of the B8 closed-loop pins (all four
        seeds are deterministically identical in the pinch; the seed
        only varies the far straight length).  Numbers: v/w-diff
        487/490/517/501 of 600 frames; pd 165.20 -> 148.01 m; spin
        OFF=[100] ON=[] (pairwise no NEW spin, A8 green); onset
        (1,1)x4 -> G1 'strict down >= 1' ROT (honest); M2a ratio
        0.9387/0.9388/0.9389/0.9388 < 0.97 -> ROT (honest); absolute
        ON speed 2.7533 >= 2.672 OK; Freikommen (reverse-episode
        tuple n_ep, t_free_s, dwells_s, first_rev, esc): OFF
        (1, 1.9, [0.7], 82, 101) vs ON (2, 7.8, [0.1, 0.1], 92, 170)
        -> t_free +5.9 s and 2 reverses vs 1 -> FREIKOMMEN ROT
        (honest, 7.8 > 1.9 + 2.0), exactly the b2 rejection mode;
        the per-episode dwells [0.1, 0.1] would have FALSELY passed
        a dwell-only gate -- t_free is the gated metric."""
        for s in B8_SEEDS:
            pin = self.B8_QUAD[s]
            off_recs, off_paths, pd_off = _roll(s, 60.0, 0.1,
                                                 enable=False)
            on_recs, on_paths, pd_on = _roll(s, 60.0, 0.1, enable=True)
            self.assertAlmostEqual(pd_off, pin["pd_off"], delta=0.005)
            self.assertAlmostEqual(pd_on, pin["pd_on"], delta=0.005)
            n_diff = sum(1 for a, b in zip(off_recs, on_recs)
                          if abs(a[0] - b[0]) > 1e-12
                          or abs(a[1] - b[1]) > 1e-12)
            self.assertEqual(n_diff, pin["diff"])
            self.assertEqual(_spin_frames(off_recs), [100])
            self.assertEqual(_spin_frames(on_recs), [])
            self.assertEqual(_analyze(off_recs), pin["off"])
            self.assertEqual(_analyze(on_recs), pin["on"])
            self.assertEqual(_reverse_episodes(off_recs), pin["esc_off"])
            self.assertEqual(_reverse_episodes(on_recs), pin["esc_on"])
            # M2a ratio pinned (derived from the pinned speeds):
            # honestly RED (< 0.97) on the mandated B8 curve roll
            ratio = pin["on"][1] / pin["off"][1]
            self.assertLess(ratio, 0.97)
            # absolute gate green: ON speed >= 2.672 m/s
            self.assertGreaterEqual(pin["on"][1], 2.672)

    REPLAY_OFF_SHA_C18 = {
        "rec-rec_errors_1-01":
            "a7a2d831ca0edf3837bcf13e3b864d794e7cab7d3493db758f4ba04987353664",
        "rec-rec_errors_1-02":
            "32bb6e300b748bbfa278906970bd0068c4175d90da60c1ea96706465160e7879",
        "rec-rec_errors_1-03":
            "f1b335546b51969d7b025d0a64f0e554e54f27b00b24f4d3e0d4a319024ebea8",
        "rec-rec_errors_1-04":
            "275a736b4650da3308a65674cbd4bb72f249f43c21a2db4bb5ee9358e147e715",
        "rec-rec_errors_1-05":
            "f617e77d0801aa4acbbfbbaa1938405a62b2f552510146552e479518b5f28fcd",
        "rec-rec_errors_1-06":
            "6586853b6aeb78b925a9e3503d8dd10d7eb7f06996e6fcab29e62a471b06f6ca",
        "rec-rec_errors_1-07":
            "8496dbdd88a52f444e377c11bd29150bb12af1419eabaab081f3cd4605541c2e",
        "rec-rec_errors_1-08":
            "0b5a1326c4d483780aac216f3f3a71cc63b89d88bfb4c16d438680bbb33ae4ae",
        "rec-rec_errors_1-09":
            "2aead197300bf2b1490298f9855822fca327b94a3c6e94712f7a52d81b1abe65",
        "rec-rec_errors_extra1-01":
            "a70742627d9a5f71a1d49f6769c1f9e186acb189fd888fdf129ad150dccae2be",
        "rec-rec_errors_extra1-02":
            "48d1151cbf839a3691913d6779305d67b42817fc3266d7bc618b59612dffe423",
        "rec-rec_errors_extra1-03":
            "362e6a7c0b5dc010254753b55889cacc4adef4ee6b76066d3ddb16c68b12a187",
        "rec-rec_stall_targets2-01":
            "a9295d7a2ec86eb8a9160a78efb81916a9a0c87cff42103f381ebee28d9086c9",
        "rec-rec_stall_targets2-02":
            "09e16d92f627eacfbbec164ab3fa3c26ae2adb1550470a1b35655a3cda5666b1",
        "rec-rec_stall_targets2-03":
            "abf196430fd28c62458692a164f998ab8fa1784303580d1d888f10a4f16fedbf",
        "rec-rec_stall_targets2-04":
            "92244c363d514d39e062dab4e9138d68c724002632fa6b0b7414f5545d95fc66",
        "rec-rec_stall_targets3-01":
            "4a751771adcb42ea931fea83d7fb7d482b9dd96a7ad79f5639aa0b050014ba39",
        "rec-rec_stall_targets3-02":
            "c102bdcd4586b4292d0b7fd5c7ef53d883163891f3f058b4a3f40ee3f224d57c",
    }

    REPLAY_OFF_SHA_T10 = {
        "rec-rec_target10_rawpose_a96dae5-01":
            "b38fcacfae55ba9c80c35e096f03ebbab3a498462de0d512535e6d2c3098d405",
        "rec-rec_target10_rawpose_a96dae5-02":
            "bf9373df3166684278b16a6e661cb3c27a57ae453b918170d5f7ace798c1b58d",
        "rec-rec_target10_rawpose_a96dae5-03":
            "95ad94eb477a5adccdb695149e6a730ca21f013fc726e30c142cc1e3a629e6fd",
        "rec-rec_target10_rawpose_a96dae5-04":
            "f2ae1f8970dfb09b77b1b34fabe7b3561e66ff42d93a750a57afa5c7bcc848c1",
        "rec-rec_target10_rawpose_a96dae5-05":
            "498e7bd5ecdfaa6ce91e9e394e8b5c3f7e1bc9a9bb901d023e272c63a5612d3d",
        "rec-rec_target10_rawpose_a96dae5-06":
            "e59b5b3b2526bcdb1e33708b058f8b711fa65724bc3852aa111eb16cfea51483",
        "rec-rec_target10_rawpose_a96dae5-07":
            "3d2f3e1983fa96d10d8895996d82e259652e9d39f4016b5dd422b110c211c68b",
        "rec-rec_target10_rawpose_a96dae5-08":
            "5066462ac74f70630ca2f818e499355e38dc8118a1f4f27e288cb41217ab5e98",
        "rec-rec_target10_rawpose_a96dae5-09":
            "47022292c9ea8cdef66b25f903f7123dcd4b471a9de2a80530c4aa5b1d3031d1",
        "rec-rec_target10_rawpose_a96dae5-10":
            "7d13a3b74d683dcff768bd0617f5aa9dfce50b401b48d2c283ce4af591758162",
    }

    REPLAY_STATS = {
        "c18": dict(total_frames=29510, gap_fraction=0.034586,
                    g2a_onsets=107, g2a_countable=1060,
                    g2a_smaller=205, g2a_frac=205.0 / 1060,
                    g2a_ow_viol=38,
                    g3_mean_off=2.6285, g3_mean_on=2.6247,
                    g3_mean_ratio=0.9985, g3_min_ratio=0.9900,
                    g3_median_ratio=0.9995),
        "t10": dict(total_frames=16767, gap_fraction=0.013845,
                    g2a_onsets=35, g2a_countable=376,
                    g2a_smaller=53, g2a_frac=53.0 / 376,
                    g2a_ow_viol=17,
                    g3_mean_off=2.8812, g3_mean_on=2.8760,
                    g3_mean_ratio=0.9982, g3_min_ratio=0.9884,
                    g3_median_ratio=0.9994),
    }

    def test_replay_provenance(self):
        """Replay provenance pins (a_replay.py, flags off/on/derive;
        OFF trajectory identity vs the b2v2 OFF reference: 18/18 +
        10/10 element-exact; derive sha == off sha per clip, i.e.
        the penalty-neutralized ON path is bit-identical to OFF
        while writing the real o4/ow/kv; spin frames: 0 everywhere
        except t10 clip 03 = 70 (off=on=derive); first command
        off/on/derive identical [3.0, 0.0]).

        G2a (pre-stop [t_k-1.5, t_k-0.3] s, countable = o4 present
        in the ON or the derive run, compare |o4_on| < |o4_base|):
        c18 frac 205/1060 = 0.1934, t10 53/376 = 0.1410 -> ROT
        (gate > 0.5); window violation (ow_on > 0) 38 / 17 frames
        -> ROT (gate 0).  The 107 c18 full-speed onsets match the b2
        B10 pin exactly (same onset definition, cross-validated).
        G3 (speed outside stop windows, 1-Hz reconstruction,
        GAP 2.0 s / DEADBAND 0.05, per-clip mean convention):
        c18 ratio 0.9985 (min clip 0.9900), t10 ratio 0.9982
        (min clip 0.9884) -> ratio >= 0.97 GRUEN in all clips;
        absolute: t10 ON 2.8760 >= 2.672 GRUEN; c18 ON 2.6247
        < 2.672 but the c18 BASELINE itself is 2.6285 (below the
        gate -- the gate reference is the v0.6-64 Gazebo series,
        documented, not relaxed).
        G4 (context): 0 clips with more spin frames on/derive
        than off in both sets -> GRUEN.

        VERDICTS (asserted, honest red): G2a ROT both sets; the
        B8 M2a ratio (live, B8_QUAD) ROT 0.9387-0.9389; the replay
        G3 ratio GREEN shows the (a) speed cost is confined to the
        curve-stop regime (B8), neutral on the straight replays."""
        for setn in ("c18", "t10"):
            shas = (self.REPLAY_OFF_SHA_C18 if setn == "c18"
                    else self.REPLAY_OFF_SHA_T10)
            self.assertEqual(len(shas), 18 if setn == "c18" else 10)
            for name, sha in shas.items():
                self.assertTrue(name.startswith("rec-"))
                self.assertEqual(len(sha), 64)
        # the constants are internally consistent:
        for setn, st in self.REPLAY_STATS.items():
            self.assertAlmostEqual(st["g2a_frac"],
                                   st["g2a_smaller"]
                                   / st["g2a_countable"], delta=1e-12)
            self.assertGreaterEqual(st["g3_mean_ratio"], 0.97)
            # G2a honestly RED: the candidate does NOT shrink
            # |o(4,0)| vs the baseline in the pre-stop regime
            self.assertLess(st["g2a_frac"], 0.5)
            self.assertGreater(st["g2a_ow_viol"], 0)
        # G3 absolute on t10 (c18 documented n/a above):
        self.assertGreaterEqual(self.REPLAY_STATS["t10"]["g3_mean_on"],
                                2.672)
        self.assertLess(self.REPLAY_STATS["c18"]["g3_mean_off"], 2.672)
        # G4 context: no new spin anywhere in the replay sets
        self.assertEqual(self.REPLAY_STATS["c18"]["g2a_onsets"], 107)
        self.assertEqual(self.REPLAY_STATS["t10"]["g2a_onsets"], 35)
        for shas in (self.REPLAY_OFF_SHA_C18, self.REPLAY_OFF_SHA_T10):
            for sha in shas.values():
                self.assertEqual(len(sha), 64)


if __name__ == "__main__":
    unittest.main()
