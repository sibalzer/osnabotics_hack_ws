#!/usr/bin/env python3
"""3a-v2 red/green tests: the lost-track trigger must require SUSTAINED
BOTH-SIDES-CLEAR breakthrough evidence.

run_23 (seed 990004, v0.5 3a v1 run) is a TRUE LEFT CURVE: the rows
stayed alongside the whole window (L <= 2.03 m, R <= 2.86 m, inside the
1.0-4.5 m rowok band) although the robot drove laterally off the
confirmed axis (the v1 log shows the odometry-only trigger firing at
dist ~20.0 - the fixture's cmd column carries the guard-issued return
from frame 7 on).  The v2 contract: a streak frame additionally needs
BOTH side sectors clear beyond ``rowok_dist_max_m`` (4.5 m, the rowok
band edge -- an existing guard threshold, no new parameter) for the
same 3-frame window: inside the corridor at least one side always
carries a row return, only a breakthrough into open ground clears both.

run_06 (seed 996006, v0.4 filler series) is the TRUE lost-track: the
corridor was confirmed at frame 0 (rowok=1), the robot broke out of
the rows and both side sectors went clear from frame 11 (dist 16.5:
L=7.97, R=11.16).  The v2 trigger must fire no earlier than the 3rd
consecutive both-clear frame (the v1 odometry-only trigger fires ~2 s
early, while one side still carries a row return), then take over with
the existing 0.5 m/s return along the confirmed pose (rowok=0) and
keep the last_command invariant.

Curve view (Kurvenblick): at trigger the last planned curvature
(``prev_kappa``, the planner's own blended kappa) latches into
``_seg_last_kappa``; the reacquire hold issues
``(0.0, clip(kappa * return speed, +/- escape_spin_rate))`` instead of
a dead stop, and every LOST-episode handback (heal, halt heal, halt
fail-open) seeds ``c.prev_kappa`` from the latch so the planner resumes
curved, not straight.

All tests are deterministic and offline (no Gazebo, no network): 1-Hz
log windows resampled to 10 Hz, side obstacles reconstructed from the
logged L/R distances (one plant per side at 70 deg and the logged
distance -- the 70 deg bearing sits inside the 15-100 deg side sector
and the forward gate x > 0.10 m keeps every reconstructed plant
in-sector -- plus a clear rear plant 5 m behind, out of the
stuck-recovery rear check limit), and pinned state-machine presets.
No ground truth, no track files, no seeds in the controller.

Run:
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_startfix_lost_v2.py -v
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "scripts"))

import core  # noqa: E402  (scripts/)
import behavior  # noqa: E402  (scripts/)

_DT = 0.1
_GATE_ANGLE_DEG = 70.0  # test-side reconstruction bearing (see _obs_from_side)
_CLEAR_SENTINEL = 12.0  # side_distances' empty-sector value = params.max_range
_C = math.cos(math.radians(_GATE_ANGLE_DEG))
_S = math.sin(math.radians(_GATE_ANGLE_DEG))


def _load_fixture(name):
    return json.loads((_HERE / "start_escape" / name).read_text())


def _resample_10hz(frames):
    """Resample a 1-Hz log window onto a clean 10 Hz grid.

    pose x/y and the logged side distances L/R interpolate LINEARLY
    between the log frames (at this scale the nearest-return distance
    is a smooth process); yaw unwraps and interpolates linearly too.
    cmd and rowok STEP-HOLD (a logged frame is a 1 s snapshot of the
    10-Hz loop).  A missing L/R ("-") is the empty-sector sentinel
    (params.max_range).  Returns a list with one dict per grid instant."""
    t0 = frames[0]["t"]
    n = int(round((frames[-1]["t"] - t0) / _DT))
    grid_t = [t0 + i * _DT for i in range(n + 1)]
    ts = [f["t"] for f in frames]
    xs = [f["pose"][0] for f in frames]
    ys = [f["pose"][1] for f in frames]
    uy = [frames[0]["pose"][2]]
    for i in range(1, len(frames)):
        uy.append(uy[-1] + math.atan2(
            math.sin(frames[i]["pose"][2] - uy[-1]),
            math.cos(frames[i]["pose"][2] - uy[-1])))
    Ls = [_CLEAR_SENTINEL if f.get("L") is None else float(f["L"])
          for f in frames]
    Rs = [_CLEAR_SENTINEL if f.get("R") is None else float(f["R"])
          for f in frames]

    def interp(vals, tau):
        if tau <= ts[0]:
            return vals[0]
        if tau >= ts[-1]:
            return vals[-1]
        lo, hi = 0, len(ts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ts[mid] <= tau:
                lo = mid
            else:
                hi = mid
        frac = (tau - ts[lo]) / (ts[hi] - ts[lo])
        return vals[lo] + frac * (vals[hi] - vals[lo])

    cmds = [tuple(f["cmd"]) for f in frames]
    rowoks = [int(f["rowok"]) for f in frames]

    def stephold(vals, tau):
        if tau >= ts[-1]:
            return vals[-1]
        for i in range(len(ts) - 1, -1, -1):
            if tau >= ts[i]:
                return vals[i]
        return vals[0]

    return [{
        "t": tau,
        "x": interp(xs, tau), "y": interp(ys, tau),
        "yaw": interp(uy, tau),
        "L": interp(Ls, tau), "R": interp(Rs, tau),
        "cmd": stephold(cmds, tau),
        "rowok": stephold(rowoks, tau),
        "dist": interp([f["dist"] for f in frames], tau),
    } for tau in grid_t]


def _obs_from_side(L, R):
    """Reconstruct the side sectors from the logged nearest distances:
    one plant per side at 70 deg and the logged distance (in-sector and
    in the forward gate for every value this window carries), plus a
    CLEAR rear plant 5 m behind (outside the stuck-recovery rear check
    limit -> fail-open).  A logged 12.0 m (empty-sector sentinel)
    reconstructs as nothing."""
    pts = [(-5.0, 0.0, 0.5)]
    if 0.0 < L < _CLEAR_SENTINEL:
        pts.append((L * _C, L * _S, 0.5))
    if 0.0 < R < _CLEAR_SENTINEL:
        pts.append((R * _C, -R * _S, 0.5))
    return np.array(pts, dtype=float)


def _replay(fixture_frames):
    """Drive ``behavior.behavior_step`` over the 10 Hz grid the way the
    real loop does: the perception latch (rowok + confirmed re-latch on
    rowok frames), the planner's last_command write (the fixture cmd),
    then the behaviour step.  Returns (core, guard, per-frame records)
    with the issued command, the published value (last_command) and the
    regime entry ("LOST" only while the guard OWNS the frame; a
    handback frame falls through to the chain's entry)."""
    g = core.StartEscapeGuard()
    c = core.ControllerCore(
        core.LidarMount(), core.ControllerParams(),
        start_escape_guard=g)
    grid = _resample_10hz(fixture_frames)
    out = []
    for i, fr in enumerate(grid):
        now = i * _DT
        cmd = (float(fr["cmd"][0]), float(fr["cmd"][1]))
        x, y, yaw = fr["x"], fr["y"], fr["yaw"]
        c._seg_rowok = fr["rowok"]
        if fr["rowok"]:
            c._seg_confirmed = (x, y, yaw)
        c.last_command = cmd  # the planner's per-frame write
        issued = behavior.behavior_step(
            c, cmd, _obs_from_side(fr["L"], fr["R"]),
            np.zeros((0, 3)), None, now, (x, y), yaw, fr["dist"])
        out.append({
            "i": i, "now": now,
            "issued": (float(issued[0]), float(issued[1])),
            "sent": (float(c.last_command[0]), float(c.last_command[1])),
            "entry": (c.last_behavior_path[0]
                      if c.last_behavior_path else None),
            "lost": c.last_debug.get("lost"),
            "ret": c.last_debug.get("ret"),
        })
    return c, g, out


def _fresh_guarded_core():
    g = core.StartEscapeGuard()
    p = core.ControllerParams()
    c = core.ControllerCore(
        core.LidarMount(), p, start_escape_guard=g)
    c._seg_confirmed = (0.0, 0.0, 0.0)
    c._seg_rowok = 0
    return c, g, p


def _step_guard(c, now, obs, cmd=(3.0, 0.0), pose=(0.0, 1.2), yaw=0.0):
    return behavior._start_escape_guard_step(c, cmd, obs, now, pose, yaw)


class StartfixLostV2Test(unittest.TestCase):
    # -- T1: the true curve never triggers ------------------------------
    def test_t1_run23_true_curve_does_not_trigger(self):
        """run_23 (seed 990004, v1 run): a true left curve.  The rows
        stayed alongside the whole window (L <= 2.03 m, R <= 2.86 m,
        inside the 1.0-4.5 m rowok band) although the robot drove off
        the confirmed axis -- the v1 odometry-only trigger fired (the
        fixture's cmd column carries the guard-issued return from
        frame 7 on, dist ~20.0).  The v2 contract: no sustained
        both-sides-clear breakthrough evidence, so no trigger and no
        guard-owned frame in the whole window."""
        frames = _load_fixture("run23_curve_window.json")["frames"]
        # fixture pins: the rows really stayed alongside (the v2 gate
        # evidence is never complete in this window), and the v1 run
        # really did false-alarm on this window.
        grid = _resample_10hz(frames)
        for fr in grid:
            self.assertLessEqual(fr["L"], 2.03 + 1e-9)
            self.assertLessEqual(fr["R"], 2.86 + 1e-9)
        self.assertTrue([f for f in frames if f["lost"] == 1],
                        "fixture: the v1 run must have fired in this "
                        "window (the false alarm v2 has to remove)")
        self.assertEqual(frames[7]["cmd"], [-0.5, -0.58],
                         "fixture: frame 7 carries the v1 guard-issued "
                         "return (the v1 trigger in the real run)")
        c, _g, out = _replay(frames)
        owned = [fr for fr in out if fr["entry"] == "LOST"]
        self.assertFalse(owned,
                         "run_23 is a true curve: the rows never left "
                         "the side sectors, so the v2 trigger (sustained "
                         "both-sides-clear breakthrough evidence) must "
                         "not fire -- guard-owned frames: %s" % owned[:3])
        self.assertFalse(c._seg_lost,
                         "the lost response must never arm on a curve")

    # -- T2: the true lost-track still triggers, no earlier -------------
    def test_t2_run06_true_lost_still_triggers_no_early(self):
        """run_06 (seed 996006, v0.4 filler): the TRUE lost-track.  The
        v2 trigger must exist and must not fire before the 3rd
        CONSECUTIVE both-sides-clear frame (sustained breakthrough
        evidence): the v1 odometry-only trigger fires ~2 s early, while
        one side still carries a row return (L = 3.65 m at dist 13.4)."""
        frames = _load_fixture("run06_lost_window.json")["frames"]
        # fixture pins: confirmed at frame 0 (rowok=1), rowok=0 for the
        # rest of the window, the rows on one side until frame 10,
        # both sectors clear from frame 11 (dist 16.5).
        self.assertEqual(frames[0]["rowok"], 1)
        self.assertEqual(frames[0]["pose"], [0.01, -0.0, -0.0])
        self.assertTrue(all(f["rowok"] == 0 for f in frames[1:]))
        self.assertLessEqual(frames[10]["L"], 4.5,
                             "fixture: at dist 13.4 one side still "
                             "carries a row return (L = 3.65 m)")
        self.assertGreater(frames[11]["L"], 4.5)
        self.assertGreater(frames[11]["R"], 4.5)
        self.assertEqual(frames[11]["dist"], 16.5)
        grid = _resample_10hz(frames)
        # the replay runs on a clean 0-based 10 Hz clock: t_gc is the
        # first both-clear instant ON THAT clock (index-based, so no
        # absolute-timestamp float residue shifts the grid)
        i_gc = next(i for i, fr in enumerate(grid)
                    if fr["L"] > 4.5 and fr["R"] > 4.5)
        t_gc = i_gc * _DT
        c, g, out = _replay(frames)
        owned = [fr for fr in out if fr["entry"] == "LOST"]
        self.assertTrue(owned,
                        "run_06 is the true lost-track: the v2 trigger "
                        "must fire")
        trig = owned[0]
        self.assertGreaterEqual(
            trig["now"], t_gc + 2 * _DT - 1e-9,
            "the v2 trigger must not fire before the 3rd consecutive "
            "both-sides-clear frame (sustained breakthrough evidence; "
            "the v1 odometry-only trigger fires early while L is still "
            "inside the rowok band)")
        self.assertEqual(trig["lost"], 1)
        self.assertEqual(trig["ret"], 0)
        self.assertAlmostEqual(
            trig["issued"][0], -g.return_speed_mps,
            "rowok=0 lost response is the 0.5 m/s return (not the "
            "1.2 m/s in-place reverse)", delta=1e-9)
        # every reversing owned frame runs exactly the 0.5 m/s return
        for fr in owned:
            if fr["issued"][0] < 0.0:
                self.assertAlmostEqual(
                    fr["issued"][0], -g.return_speed_mps, delta=1e-9)
        self.assertGreaterEqual(
            sum(1 for fr in owned if fr["issued"][0] < 0.0), 5,
            "a bounded 0.5 m/s return phase must actually run")
        # the 0a38d8c invariant + the spin budget on every owned frame
        p = core.ControllerParams()
        for fr in owned:
            self.assertEqual(
                fr["sent"], fr["issued"],
                "a guard-owned frame must publish what it issued "
                "(the node publishes last_command)")
            self.assertLessEqual(
                abs(fr["issued"][1]), p.escape_spin_rate + 1e-9)

    # -- T3: the trigger gate (unit, on the production state machine) --
    def test_t3a_gate_one_side_in_band_does_not_trigger(self):
        """One side inside the rowok band (1.06 m at 70 deg -- the
        run_06 geometry while the rows are still alongside) is NOT
        breakthrough evidence: the streak frame must not count and the
        streak must reset (the true-curve case)."""
        c, g, _p = _fresh_guarded_core()
        c._seg_lost_streak = 2  # this frame would be the 3rd moving > 1.0 m
        obs = np.array([[1.06 * _C, 1.06 * _S, 0.5], [-5.0, 0.0, 0.5]])
        cmd, owned = _step_guard(c, 0.0, obs)
        self.assertFalse(owned,
                         "one side inside the rowok band is not "
                         "breakthrough evidence: the rows are alongside "
                         "(the true-curve case must not trigger)")
        self.assertFalse(c._seg_lost)
        self.assertEqual(
            c._seg_lost_streak, 0,
            "a gate-blocking frame must reset the streak, not count it")
        self.assertEqual(cmd, (3.0, 0.0),
                         "the frame must hand back untouched")

    def test_t3b_gate_both_clear_empty_obs_triggers(self):
        """Both sectors empty (the pure breakthrough): the gate passes,
        the 3rd moving > 1.0 m frame triggers, rowok=0 -> the 0.5 m/s
        return."""
        c, g, _p = _fresh_guarded_core()
        c._seg_lost_streak = 2
        cmd, owned = _step_guard(
            c, 0.0, np.zeros((0, 3)))
        self.assertTrue(owned,
                        "both sectors clear for 3 moving frames is the "
                        "breakthrough evidence: the lost response must "
                        "arm")
        self.assertTrue(c._seg_lost)
        self.assertAlmostEqual(cmd[0], -g.return_speed_mps, delta=1e-9)

    def test_t3c_gate_both_clear_far_plant_triggers(self):
        """A 10 m in-sector plant on one side (well outside the 4.5 m
        band) keeps the sector 'clear' for the gate: the trigger and
        the 0.5 m/s return must fire as for the empty sector."""
        c, g, _p = _fresh_guarded_core()
        c._seg_lost_streak = 2
        obs = np.array([[10.0 * _C, 10.0 * _S, 0.5], [-5.0, 0.0, 0.5]])
        cmd, owned = _step_guard(c, 0.0, obs)
        self.assertTrue(owned)
        self.assertTrue(c._seg_lost)
        self.assertAlmostEqual(cmd[0], -g.return_speed_mps, delta=1e-9)

    # -- T4: the curve view (Kurvenblick) --------------------------------
    def test_t4_curve_view_latch_hold_seed_clamp(self):
        """(a) the trigger latches the last planned curvature into
        ``_seg_last_kappa``; (b) the reacquire hold curves at
        kappa * return speed (rate-clamped to the existing spin
        budget), not a dead stop; (c) the LOST-episode heal handback
        seeds ``c.prev_kappa`` from the latch (the planner resumes
        curved, not straight); (d) the curve-view omega is clamped to
        ``escape_spin_rate``."""
        c, g, p = _fresh_guarded_core()
        c._seg_lost_streak = 2
        c.prev_kappa = 0.35  # the planner's last blended curvature
        obs = np.zeros((0, 3))  # both sectors clear -> gate passes
        cmd, owned = _step_guard(c, 0.0, obs)
        self.assertTrue(owned)
        self.assertTrue(c._seg_lost)
        self.assertAlmostEqual(
            c._seg_last_kappa, 0.35,
            "the trigger must latch the last planned curvature "
            "(the planner's prev_kappa)", delta=1e-9)
        # (b) the reverse window expires -> the reacquire hold curves.
        # The planner overwrote prev_kappa during the episode:
        c.prev_kappa = 0.0
        cmd, owned = _step_guard(c, g.reverse_max_s + 0.1, obs)
        self.assertTrue(owned, "the reacquire hold owns the frame")
        self.assertEqual(c.last_debug.get("ret"), 0)
        self.assertAlmostEqual(cmd[0], 0.0, delta=1e-9)
        self.assertAlmostEqual(
            cmd[1], 0.35 * g.return_speed_mps,
            "the reacquire hold must curve at kappa * return speed "
            "(Kurvenblick), not hold dead", delta=1e-9)
        self.assertLessEqual(abs(cmd[1]), p.escape_spin_rate + 1e-9)
        # (c) the heal handback seeds prev_kappa from the latch
        c._seg_rowok = 1
        c.prev_kappa = 0.0  # the planner's write on the heal frame
        cmd, owned = _step_guard(c, g.reverse_max_s + 0.2, obs,
                                 pose=(0.0, 0.5))
        self.assertFalse(owned, "the heal frame must hand back")
        self.assertEqual(cmd, (3.0, 0.0))
        self.assertEqual(c.last_debug.get("ret"), 1)
        self.assertAlmostEqual(
            c.prev_kappa, 0.35,
            "the LOST-episode handback must seed the planner's "
            "curvature memory from the latch (resume curved, not "
            "straight)", delta=1e-9)
        # (d) the curve-view omega is rate-clamped to the spin budget
        c2, _g2, _p2 = _fresh_guarded_core()
        c2._seg_lost_streak = 2
        c2.prev_kappa = 4.0
        _cmd, owned2 = _step_guard(c2, 0.0, np.zeros((0, 3)))
        self.assertTrue(owned2)
        self.assertAlmostEqual(c2._seg_last_kappa, 4.0, delta=1e-9)
        c2.prev_kappa = 0.0
        cmd2, owned2 = _step_guard(c2, g.reverse_max_s + 0.1,
                                  np.zeros((0, 3)))
        self.assertTrue(owned2)
        self.assertAlmostEqual(
            abs(cmd2[1]), p.escape_spin_rate,
            "kappa * return speed must stay inside the existing "
            "spin budget", delta=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
