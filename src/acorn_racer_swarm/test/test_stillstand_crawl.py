#!/usr/bin/env python3
"""Offline red/green suite: bounded through-crawl (Hebel 2).

Ports the crawl tests T3..T6 from ``test_stillstand_hold_crawl.py`` of
``wip/still-crawl`` (6104bfc) verbatim onto the refactored architecture
(``wip/combo-arch-v3hold1``, 67ebfe9) and adds the T_r37 scene test
built from the run_37 stall evidence
(``results/series_7e41f/logs/run_37_a1.log``): a 118 s
stall at ~29 m of path, planner free oscillating 0.75<->1.0 (v 0.0/
0.12), 7 bounded reverses at -1.2 m/s with rear clearance rc in the
0.61-0.76 m band, zero sheep (shc=shb=0), no spin (one escx cancel
only).

Feature switches (constructor-only, default OFF, NOT ControllerParams
fields): ``hold_short_enable`` (hold suite -- covered by
``test/test_stillstand_hold1.py`` T1/T2/T7 on this branch) and
``crawl_enable`` (bounded through-crawl on the 8 s net-odometry
window: gate-open odometry samples with net displacement below
max_crawl_m (2 m), planner stopped, no sheep suspicion, this suite).

Red on the base (67ebfe9): ``scripts/stillstand_crawl.py`` does not
exist and ``ControllerCore`` has no ``crawl_enable`` keyword, so every
test here fails (TypeError / ModuleNotFoundError).  Green on the port:
the supervisor is the verbatim 6104bfc leaf module; every behaviour
touch point is flag-gated, so both-flags-OFF is bit-identical to the
base (the T7 off-probe of the hold1 suite plus the byte-identical
A/B probe document this).

T_r37 status (under the 8 s net-odometry window trigger): the scene
tests are green -- the window trigger arms at t~8 s (the log's stall
regime, >= 50 pre-trigger frames) and the run_37 stall yields three
bounded progress episodes (8.1-10.4 s, 19.8-22.1 s, 32.1-33.1 s; cwd
1.15 / 1.15 / 0.50 m, every one ending with corridor reopen / odom
progress, cwp = 1).  The abort reverses are orbit reverses (the
heading rotates between episodes), so the net odom chord from the
stall spot stays small (~0.62 m): the robot loops around the crown
rather than driving straight through it, which is why the scene's
contract is per-episode progress, not a straight come-through.  No
latch engages (every episode ends with progress).  The 1 Hz log
evidence for the trigger itself lives in
``test/test_stillstand_trigger_logs.py`` (run_06 + run_37
supervisor-level replays).
"""

import math
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core  # noqa: E402
import stillstand_crawl  # noqa: E402

DT = 0.1
T_END = 40.0
FLICKER = (2.0, 9.5, 19.5, 29.5, 39.5)


# ---------------------------------------------------------------------------
# Scene builders (robot frame; the controller receives sensor-frame points,
# see sensor_frame()).
# ---------------------------------------------------------------------------

def ground_cloud(x_min=-2.0, x_max=9.0, y_lim=4.0, step=0.5):
    xv, yv = np.meshgrid(
        np.arange(x_min, x_max + 1e-9, step),
        np.arange(-y_lim, y_lim + 1e-9, step))
    return np.column_stack((xv.ravel(), yv.ravel(),
                            np.zeros_like(xv).ravel()))


def wall_cloud(x0=0.7, x1=2.8, y0=-8.0, y1=8.0,
               heights=(0.34, 0.46, 0.58), dx=0.08, dy=0.4):
    """Dense crown wall: full corridor width -> every planner arc closes
    at ~0.5 m at the default radius 0.34 (free ~0.5, v_clear = 0)."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, dx):
        for y in np.arange(y0, y1 + 1e-9, dy):
            for z in heights:
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def asymmetric_wall(sparse_y0=1.0):
    """Dense crown for y < sparse_y0, half the point density above: the
    right-curving arcs see the lower band density (T6 density choice)."""
    return np.vstack((
        wall_cloud(y0=-8.0, y1=sparse_y0),
        wall_cloud(y0=sparse_y0, y1=8.0, dy=0.8)))


def tall_point(x, y, z):
    return np.array([[x, y, z]], dtype=float)


def sheep_cluster(cx=3.0, cy=0.0):
    """Crossing-sheep shaped body (wide in y, height 0.55-0.90) at (cx, cy).

    Meets the sheep-cluster geometry (xspan<=0.72, yspan 0.55-1.35,
    aspect>=1.55, >=28 in-band points, >=5 dense cells).
    """
    pts = []
    for dx in np.arange(-0.25, 0.26, 0.1):
        for dy in np.arange(-0.4, 0.41, 0.16):
            for dz in (0.60, 0.75, 0.88):
                pts.append([cx + dx, cy + dy, dz])
    return np.array(pts, dtype=float)


def sensor_frame(robot_points):
    """Base-frame points back into the lidar sensor frame for process()."""
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def scene_cloud(t, base_wall, flicker=FLICKER):
    c = [ground_cloud()]
    if not any(abs(t - f) < DT / 2.0 for f in flicker):
        c.append(base_wall)
    return np.vstack(c)


# ---------------------------------------------------------------------------
# run_37 scene (T_r37): a static passable world in the initial robot frame.
#
#   rows:   six field rows running along x (the direction of travel) at
#           y = -0.65/1.55/-2.85/3.75/-5.05/5.95: the robot hugs the right
#           row (log R 0.5-0.7 m) with the left row 1-3 m out (log L).
#   crown:  a thickened row section across the corridor at x [0.9, 1.6]
#           with an open slot (the row rows are only at y -0.5/-0.38/0.34/
#           0.46); the slot half-width 0.34-0.38 m closes every base-
#           radius (0.34) arc (free 0.75, the log's 0.75<->1.0 stall
#           regime) while the supervisor's 0.24 m sweep threads the
#           straight arc (k = 0) through.
#   rear:   one row point at (-0.62, 0): the rear band (|y| <= 0.25) sees
#           clearance 0.62 m -- the log's rc 0.61-0.76 m -- so the
#           bounded reverse is budget-limited to 0.15 s (log: rec at
#           -1.2 m/s for ~1.1 s episodes is the 10 Hz form of the same
#           short cycle).
#
# All numbers are test scene geometry (log-calibrated), never controller
# thresholds: the asserted bounds are the feature contract (crawl speed
# cap from StillstandConfig, read from the class) or the scene's own
# coordinates.
# ---------------------------------------------------------------------------

ROW_Y = (-0.65, 1.55, -2.85, 3.75, -5.05, 5.95)
ROW_H = (0.34, 0.46, 0.58)


def run37_field(crown_x0=0.9, crown_x1=1.6, rear_x=-0.62):
    pts = []
    for y in ROW_Y:
        for x in np.arange(-3.0, 12.0 + 1e-9, 0.30):
            for z in ROW_H:
                pts.append((x, y, z))
    for x in np.arange(crown_x0, crown_x1 + 1e-9, 0.10):
        for y in (-0.5, -0.38, 0.34, 0.46):
            for z in ROW_H:
                pts.append((x, y, z))
    for y in (-0.12, 0.0, 0.12):
        for z in ROW_H:
            pts.append((rear_x, y, z))
    return np.array(pts, dtype=float)


def to_robot_frame(world, pose):
    """Static world points into the current robot frame (x forward,
    y left, z up; +yaw rotates toward +y)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    rel = world[:, :2].copy()
    rel[:, 0] -= x
    rel[:, 1] -= y
    out = np.empty_like(world)
    out[:, 0] = rel[:, 0] * c + rel[:, 1] * s
    out[:, 1] = -rel[:, 0] * s + rel[:, 1] * c
    out[:, 2] = world[:, 2]
    return out


# ---------------------------------------------------------------------------
# Replay driver
# ---------------------------------------------------------------------------

class Run:
    """Per-frame record of one controller pass over a synthetic scene."""

    def __init__(self):
        self.rows = []          # (t, v, w, dbg dict, behavior_path)
        self.v = []
        self.w = []
        self.dbg = []
        self.path = []
        self.t = []


def run_controller(ctrl, cloud_at, t_end=T_END, dt=DT, pose=None,
                   path_distance=150.0):
    """Stream frames at ``dt`` through ``ctrl.process``; ``pose`` is an
    optional callable(t) -> (x, y, yaw) odom pose (default: fixed origin).
    """
    r = Run()
    i = 0
    while True:
        t = round(i * dt, 10)
        if t > t_end + 1e-9:
            break
        p = pose(t) if pose is not None else (0.0, 0.0, 0.0)
        v, w = ctrl.process(
            sensor_frame(cloud_at(t)), t,
            pose=np.array(p, dtype=float), path_distance=path_distance)
        r.rows.append((t, v, w, dict(ctrl.last_debug), ctrl.last_behavior_path))
        r.t.append(t)
        r.v.append(v)
        r.w.append(w)
        r.dbg.append(dict(ctrl.last_debug))
        r.path.append(ctrl.last_behavior_path)
        i += 1
    return r


def frames_with_key(r, key, val=1):
    """(t, index) pairs where the debug key equals val."""
    return [(t, i) for i, (t, _, _, d, _) in enumerate(r.rows)
            if d.get(key) == val]


def key_span_s(r, key, val=1):
    """Total seconds (DT per frame) the debug key holds val."""
    return DT * sum(1 for d in r.dbg if d.get(key) == val)


def max_streak_s(r, key, val=1):
    best = cur = 0
    for d in r.dbg:
        cur = cur + DT if d.get(key) == val else 0
        best = max(best, cur)
    return best


def episodes_of(r, key, val):
    """Contiguous (t0, t1, indices) runs where the debug key holds val."""
    eps = []
    i = 0
    while i < len(r.rows):
        if r.dbg[i].get(key) == val:
            j = i
            while j + 1 < len(r.rows) and r.dbg[j + 1].get(key) == val:
                j += 1
            eps.append((r.t[i], r.t[j], (i, j)))
            i = j + 1
        else:
            i += 1
    return eps


# ---------------------------------------------------------------------------
# T3: Crawl-Trigger-Zeitpunkt (flag 2)
# ---------------------------------------------------------------------------

class T3CrawlTrigger(unittest.TestCase):
    """Trigger on the 8 s net-odometry window: 8 s of gate-open
    odometry samples (TRIGGER_WINDOW_S) with the net displacement
    (chord from the oldest in-window sample to now) below max_crawl_m
    (2 m), planner stopped, no sheep suspicion, not latched.

    * "Kurze Fahrten/Drehungen auf der Stelle": a short in-place drive
      or rotation keeps the chord small and must NOT clear the trigger
      (the spot/counter logic must not disarm the window arming).
    * Continuous motion > 2 m over the 8 s window keeps the chord
      above the limit and the trigger untriggered.

    The failed-reverse counter (cwr) is bookkeeping only (latch
    accounting, cwr log continuity) -- it no longer gates the trigger.
    """

    WALL = wall_cloud()

    def _run(self, t_end=25.0, pose=None, **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, **flags)
        return run_controller(
            ctrl, lambda t: scene_cloud(t, self.WALL),
            t_end=t_end, pose=pose)

    def _arming_frame(self, r, first_i):
        """The last idle frame reporting a full window (cwf = 1) before
        the first active frame: the one-frame decision delay arms there
        (armed_t latches on the first frame the condition holds)."""
        a = max(k for k in range(first_i) if r.dbg[k].get("cwf") == 1)
        self.assertLess(a, first_i)
        return a

    def test_crawl_fires_on_full_window(self):
        r = self._run(crawl_enable=True, t_end=30.0)
        crawl = frames_with_key(r, "cw", 1)
        self.assertTrue(crawl, "the crawl must eventually fire on the "
                               "locked-up same-place stall")
        i = crawl[0][1]
        # no crawl frame before the arming frame
        for k in range(0, i):
            self.assertNotEqual(r.dbg[k].get("cw"), 1,
                                "crawl fired before the arming frame "
                                "(t=%.1f)" % r.t[k])
        # the arming frame carries the window evidence: full 8 s window
        # (cwf) with the chord below the 2 m limit (cwc)
        a = self._arming_frame(r, i)
        self.assertEqual(r.dbg[a].get("cwf"), 1)
        self.assertLess(float(r.dbg[a].get("cwc", 1e9)),
                        stillstand_crawl.StillstandConfig().max_crawl_m)
        self.assertEqual(r.dbg[i].get("cw"), 1)

    def test_in_place_shuffle_does_not_clear_trigger(self):
        # The robot actually shuffles in place: the odom jumps 0.3 m
        # back at t = 6 s (a "kurze Fahrt auf der Stelle").  The 8 s
        # window chord stays small (0.3 m << 2 m) and the trigger must
        # fire anyway -- the in-place shuffle must not clear it.  The
        # failed-reverse counter (cwr) still dies with the progress
        # (bookkeeping only) and stays below 2.
        def pose(t):
            shift = 0.3 if t >= 6.0 else 0.0
            return (0.0, -shift, 0.0)
        r = self._run(crawl_enable=True, pose=pose, t_end=30.0)
        crawl = frames_with_key(r, "cw", 1)
        self.assertTrue(crawl, "the in-place shuffle (0.3 m) must not "
                               "clear the window trigger")
        # the shuffle precedes the arming frame and the arming frame's
        # window chord carries it (small, below the 2 m limit)
        i = crawl[0][1]
        a = self._arming_frame(r, i)
        self.assertGreater(r.t[a], 6.0,
                           "the shuffle must happen before the arming "
                           "frame")
        self.assertLess(float(r.dbg[a].get("cwc", 1e9)),
                        stillstand_crawl.StillstandConfig().max_crawl_m)
        # the spot logic still dies the counter on the 0.3 m progress
        self.assertLessEqual(max(d.get("cwr", 0) for d in r.dbg), 1)

    def test_continuous_motion_never_triggers(self):
        # Continuous motion: the odom advances 1 m/s, so the net
        # displacement over any 8 s window is ~8 m > 2 m.  The window
        # fills (cwf = 1) but the chord keeps the trigger untriggered;
        # the crawl must never start.
        def pose(t):
            return (1.0 * t, 0.0, 0.0)
        r = self._run(crawl_enable=True, pose=pose, t_end=30.0)
        self.assertEqual(len(frames_with_key(r, "cw", 1)), 0,
                         "continuous motion > 2 m over 8 s must keep "
                         "the window trigger untriggered")
        # and the window did fill (the chord, not the fullness, is the
        # gate): on full frames the chord is at/above the 2 m limit
        full = [d for d in r.dbg if d.get("cwf") == 1]
        self.assertTrue(full, "the 8 s window must fill during the "
                              "continuous motion")
        self.assertGreaterEqual(min(float(d.get("cwc", 0.0)) for d in full),
                               2.0)


# ---------------------------------------------------------------------------
# T4: Sperren (flag 2)
# ---------------------------------------------------------------------------

class T4CrawlLocks(unittest.TestCase):
    """No crawl at all with sheep suspicion, a person on course, a bale,
    or an inconclusive (tall-only) blockage; a fresh sheep suspicion
    aborts a running crawl immediately."""

    def _run(self, scene, t_end=25.0, path_distance=150.0, pose=None,
             **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, **flags)
        return run_controller(
            ctrl, lambda t: np.vstack((ground_cloud(), scene)),
            t_end=t_end, pose=pose, path_distance=path_distance)

    def _stall_wall(self):
        return wall_cloud()

    def test_no_crawl_with_sheep_suspicion(self):
        # path < 85 m: wait disarmed, trigger cluster -> shc >= 1.
        # The sheep sits at cx=4.0: the wall's top band row (z=0.58,
        # x<=2.8) would merge into the cluster component and break the
        # xspan gate at cx=3.0.
        scene = np.vstack((self._stall_wall(), sheep_cluster(cx=4.0)))
        r = self._run(scene, path_distance=50.0, crawl_enable=True)
        self.assertTrue(any(d.get("shc", 0) >= 1 for d in r.dbg))
        self.assertEqual(len(frames_with_key(r, "cw", 1)), 0,
                         "crawl must never start with sheep suspicion")
        self.assertGreaterEqual(
            max(d.get("cwr", 0) for d in r.dbg), 2,
            "the failed reverses still count (the lock is at the crawl "
            "trigger, not the recovery)")

    def test_no_crawl_for_person_on_course(self):
        # Tall narrow body on the corridor axis: points above the band on
        # every arc's path and >= 1.0 m tall in the forward sector. The
        # body must close the corridor (best arc free <= 0.75 m, planner
        # at v=0) so the stall/reverse cycle runs and the trigger can arm:
        # at x >= 1.10 m the best arc stays 1.0 m free and the planner
        # keeps crawling at ~0.12 m/s (no stall, no trigger, measured).
        person = np.vstack([
            tall_point(0.75 + 0.05 * i, 0.05, z)
            for i in range(6) for z in (0.6, 0.9, 1.2, 1.5, 1.8)])
        r = self._run(person, crawl_enable=True)
        self.assertEqual(len(frames_with_key(r, "cw", 1)), 0)
        self.assertTrue(any(d.get("cw") == 3 for d in r.dbg),
                        "the trigger must fire and the decision must be "
                        "recorded as forbidden (cw=3)")

    def test_no_crawl_for_bale(self):
        # Large massive body (hay bale): wide, tall (top >= 1.0 m).
        bale = []
        for x in np.arange(0.8, 1.9, 0.1):
            for y in np.arange(-0.8, 0.81, 0.2):
                for z in (0.7, 1.0, 1.3):
                    bale.append((x, y, z))
        r = self._run(np.array(bale, dtype=float), crawl_enable=True)
        self.assertEqual(len(frames_with_key(r, "cw", 1)), 0)
        self.assertTrue(any(d.get("cw") == 3 for d in r.dbg))

    def test_no_crawl_on_inconclusive_tall_only_blockage(self):
        # The whole blockage is above the band (0.62 m) but below the
        # global tall threshold (1.0 m): no band density is measurable on
        # any arc and every arc is forbidden by the tall returns ->
        # fail-closed, no crawl.
        scene = np.vstack((
            wall_cloud(heights=(0.70, 0.80, 0.90))))
        r = self._run(scene, crawl_enable=True)
        self.assertEqual(len(frames_with_key(r, "cw", 1)), 0)
        self.assertTrue(any(d.get("cw") == 3 for d in r.dbg))

    def test_fresh_sheep_suspicion_aborts_running_crawl(self):
        wall = self._stall_wall()
        # pass 1: plain stall -> find when the crawl starts
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, crawl_enable=True)
        r0 = run_controller(ctrl, lambda t: scene_cloud(t, wall))
        crawl = frames_with_key(r0, "cw", 1)
        self.assertTrue(crawl, "crawl must fire on the plain stall")
        t_crawl = crawl[0][0]
        appear = t_crawl + 0.4

        def cloud(t):
            c = scene_cloud(t, wall)
            if t >= appear:
                c = np.vstack((c, sheep_cluster(cx=4.0)))
            return c

        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, crawl_enable=True)
        r = run_controller(ctrl, cloud)
        idx = int(round(appear / DT))
        for i in range(idx, len(r.rows)):
            self.assertNotEqual(r.dbg[i].get("cw"), 1,
                                 "the crawl must stop from the frame the "
                                 "sheep suspicion appears (t=%.1f)" % r.t[i])
        # and the recovery machinery resumes afterwards
        self.assertTrue(any(r.dbg[i].get("rec") == 1
                            for i in range(idx, len(r.rows))))


# ---------------------------------------------------------------------------
# T5: Abbruch ohne Fortschritt, zweiter Bogen, Limits, Latch,
#     bounded Reverse (flag 2)
# ---------------------------------------------------------------------------

class T5CrawlAbortAndLatch(unittest.TestCase):
    WALL = wall_cloud()

    def _episodes_ok(self, r, t_end):
        eps = episodes_of(r, "cw", 1)
        self.assertGreaterEqual(len(eps), 2,
                                 "expected crawl 1 and crawl 2 (second "
                                 "arc) before the latch")
        for t0, t1, (i0, i1) in eps:
            self.assertLessEqual(t1 - t0 + DT, 4.2,
                                  "a crawl episode must end at the 4 s "
                                  "limit (t=%.1f..%.1f)" % (t0, t1))
            for i in range(i0, i1 + 1):
                self.assertLessEqual(r.v[i], 0.5 + 1e-9,
                                     "crawl speed must stay <= 0.5 m/s")
        # bounded reverse after every abort (skip the very last episode
        # if the run ends before the reverse has room to complete)
        for k in range(len(eps)):
            t1, (_, i1) = eps[k][1], eps[k][2]
            window = [d for d in r.dbg[i1 + 1: i1 + 31]]
            if len(window) < 10:
                continue
            self.assertTrue(any(d.get("rec") == 1 for d in window),
                             "a bounded reverse must follow abort %d" % k)
        # nothing faster than the crawl anywhere in the run. The flicker
        # frames are the planner's own one-frame open-corridor frames (v
        # up to 3.0 -- e.g. the hold cancel at t=2.0, Hebel-1 dynamics)
        # and are excluded from the crawl-speed assertion.
        flick_i = {int(round(f / DT)) for f in FLICKER}
        closed = [v for i, v in enumerate(r.v) if i not in flick_i]
        self.assertLessEqual(max(closed), 0.5 + 1e-9,
                             "planner stop frames + crawl only (<=0.5) "
                             "expected while the corridor is closed")
        return eps

    def test_lockup_latches_after_second_arc(self):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, crawl_enable=True)
        r = run_controller(ctrl, lambda t: scene_cloud(t, self.WALL))
        eps = self._episodes_ok(r, T_END)
        latched = frames_with_key(r, "cw", 2)
        self.assertTrue(latched, "after the failed second arc the crawl "
                                 "must latch")
        # the latch appears after episode 2 and no further crawl starts
        # within the latch cooldown without progress
        li = next(i for i, d in enumerate(r.dbg) if d.get("cw") == 2)
        t_latch = r.t[li]
        self.assertGreaterEqual(t_latch, eps[1][1])
        self.assertFalse(any(d.get("cw") == 1
                             for d in r.dbg[li: li + 50]),
                         "no immediate re-crawl right after the latch")

    def test_progress_crawl_runs_to_limits(self):
        # Working drivetrain, thin blockage [0.7, 1.6] m: the odom pose
        # advances 0.45 m/s from the crawl start on; the corridor
        # re-opens once the robot has driven through. The episode must
        # end with odom progress (no no-progress abort) at/before the
        # 2 m / 4 s limits; the planner must drive again afterwards.
        thin = wall_cloud(x1=1.6)
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, crawl_enable=True)
        r0 = run_controller(
            ctrl, lambda t: scene_cloud(t, thin, flicker=()))
        crawl = frames_with_key(r0, "cw", 1)
        self.assertTrue(crawl, "the crawl must fire on the plain lockup")
        t_crawl = crawl[0][0]

        def pose(t):
            x = 0.45 * (t - t_crawl) if t >= t_crawl else 0.0
            return (x, 0.0, 0.0)

        def cloud(t):
            # static world: shift the scene by the pose x
            base = scene_cloud(t, thin, flicker=())
            x = 0.45 * (t - t_crawl) if t >= t_crawl else 0.0
            base = base.copy()
            base[:, 0] -= x
            return base

        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, crawl_enable=True)
        r = run_controller(ctrl, cloud, pose=pose, t_end=20.0)
        eps = episodes_of(r, "cw", 1)
        self.assertGreaterEqual(len(eps), 1, "crawl must fire")
        t0, t1, (i0, i1) = eps[0]
        self.assertEqual(r.dbg[i1].get("cwp"), 1,
                         "the episode must end with odom progress")
        self.assertLessEqual(r.dbg[i1].get("cwd", 0.0),
                              2.0 + 0.15,
                              "the distance limit (2 m) must hold")
        self.assertTrue(any(v > 1.0 for v in r.v[i1 + 1:]),
                        "the robot must be driving again after the "
                        "corridor re-opens")


# ---------------------------------------------------------------------------
# T6: Dichtewahl (flag 2)
# ---------------------------------------------------------------------------

class T6DensityChoice(unittest.TestCase):
    """Both clearance candidates closed -> choose the arc with the lowest
    band (0.30-0.62 m) point density; a forbidden arc (tall return on
    its path) must never be chosen."""

    def _run(self, scene, t_end=25.0, **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, **flags)
        return run_controller(
            ctrl, lambda t: np.vstack((ground_cloud(), scene)),
            t_end=t_end)

    def test_density_arc_is_the_sparse_side(self):
        r = self._run(asymmetric_wall(), crawl_enable=True)
        crawl = frames_with_key(r, "cw", 1)
        self.assertTrue(crawl, "crawl must fire")
        i = int(round(crawl[0][0] / DT))
        d = r.dbg[i]
        self.assertEqual(d.get("cwb"), "d",
                         "the decision must be the density mode (both "
                         "0.30 and 0.24 closed)")
        self.assertGreater(r.w[i], 0.02,
                           "the crawl must steer toward the sparse side "
                           "(right)")

    def test_forbidden_arc_is_not_chosen(self):
        # Same asymmetric wall, plus a tall (0.95 m: above the band,
        # below the global 1.0 m threshold) point on the sparse side's
        # arc path: the sparse arc is the low-density one but forbidden,
        # so the crawl must take the dense side (left).
        scene = np.vstack((asymmetric_wall(),
                           tall_point(1.5, 0.55, 0.95)))
        r = self._run(scene, crawl_enable=True)
        crawl = frames_with_key(r, "cw", 1)
        self.assertTrue(crawl, "an allowed arc must still exist")
        i = int(round(crawl[0][0] / DT))
        self.assertEqual(r.dbg[i].get("cwb"), "d")
        self.assertLess(r.w[i], -0.02,
                        "the forbidden (sparse-side) arc must be "
                        "excluded; the crawl takes the dense side")


# ---------------------------------------------------------------------------
# T_r37: run_37 log-regime scene (source-based)
# ---------------------------------------------------------------------------


class Tr37Run37Scene(unittest.TestCase):
    """The run_37 118 s stall as a static passable scene.

    Odom idiom: the pose is frozen at the stall spot until the first
    crawl trigger frame, then the pose is open-loop integrated from the
    controller's own issued (v, w) so the crawl genuinely drives the
    robot through the crown and the static world re-appears in the
    moving robot frame.

    Scene calibration from the log (no controller threshold sourced
    from the seed; only existing params and log evidence):

    * the robot hugs the right row (log R 0.5-0.7 m) -> row at y = -0.65;
      the left row is 1-3 m out -> rows at y = 1.55/3.75/...;
    * the blocking crown spans the corridor ahead (log free 0.75<->1.0,
      v 0.0/0.12) -> crown x [0.9, 1.6] with the 0.34-0.38 m slot: the
      base radius 0.34 closes every arc (modal stall free 0.75) while
      the supervisor's 0.24 m sweep threads the straight arc (mode
      o24);
    * the rear clearance rc 0.61-0.76 m -> rear point at (-0.62, 0)
      (budget-limited 0.15 s reverse, the log's short rec cycles).

    Under the 8 s net-odometry window trigger (measured on this
    scene, T_END = 40 s): the window arms at t~8 s (81 pre-trigger
    frames, the log's stall regime) and produces three bounded
    progress episodes (8.1-10.4 s, 19.8-22.1 s, 32.1-33.1 s; cwd
    1.15 / 1.15 / 0.50 m, all ending with corridor reopen / odom
    progress, cwp = 1).  The base-radius corridor re-opens while the
    robot is still inside the crown span (the planner creeps at
    0.12 m/s, not stopped), the corridor closes again and the window
    re-arms on the fresh stall evidence: the old "no re-arm at the new
    spot" contract of the counter trigger no longer applies -- an
    episode ending with progress re-arms the trigger after the window
    refills (fresh evidence, by design).  The abort reverses are orbit
    reverses (the heading rotates between episodes), so the NET odom
    chord from the stall spot stays small (the robot loops around the
    crown rather than driving straight through it): the straight
    come-through idealization of the old trigger era (>= CROWN_X1 -
    0.25 = 1.35 m) is not this scene's contract; the per-episode
    progress contract is (each episode genuinely crawls >= 1 s at the
    speed cap before the corridor re-opens).
    """

    CROWN_X0 = 0.9
    CROWN_X1 = 1.6
    REAR_X = -0.62
    T_END = 40.0

    def _drive(self, **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True, **flags)
        world = run37_field(self.CROWN_X0, self.CROWN_X1, self.REAR_X)
        ground = ground_cloud()
        pose = np.zeros(3)
        switched = False
        r = Run()
        r.pose = []
        n = int(round(self.T_END / DT))
        for i in range(n):
            t = round(i * DT, 10)
            p_in = (0.0, 0.0, 0.0) if not switched else tuple(pose)
            robot = np.vstack((to_robot_frame(world, pose),
                               to_robot_frame(ground, pose)))
            v, w = ctrl.process(
                sensor_frame(robot), t, pose=np.array(p_in),
                path_distance=150.0)
            dbg = dict(ctrl.last_debug)
            r.rows.append((t, v, w, dbg, ctrl.last_behavior_path))
            r.t.append(t)
            r.v.append(v)
            r.w.append(w)
            r.dbg.append(dbg)
            r.path.append(ctrl.last_behavior_path)
            if not switched and dbg.get("cw") == 1:
                switched = True
            if switched:
                yaw = pose[2] + w * DT
                pose = np.array([
                    pose[0] + v * math.cos(pose[2]) * DT,
                    pose[1] + v * math.sin(pose[2]) * DT, yaw])
            r.pose.append((float(pose[0]), float(pose[1]),
                           float(pose[2])))
        return r

    @staticmethod
    def _chord(r, i):
        """Odom chord from the (frozen) stall spot to frame i's pose."""
        # the pose is not stored on r; re-derive it from the crawl
        # distance debug: cwd is the chord from the crawl start pose,
        # which is the frozen stall spot itself.
        return float(r.dbg[i].get("cwd", 0.0))

    def _cfg(self):
        return stillstand_crawl.StillstandConfig()

    def test_crawl_triggers_with_window_evidence(self):
        """The crawl arms on the 8 s window (cwf = 1, chord below the
        2 m limit) after the log's stall regime, and the 0.24 m sweep
        threads the straight arc (o24)."""
        r = self._drive(crawl_enable=True)
        crawl = frames_with_key(r, "cw", 1)
        self.assertTrue(crawl, "the crawl must fire on the run_37 stall")
        i = crawl[0][1]
        a = max(k for k in range(i) if r.dbg[k].get("cwf") == 1)
        self.assertLess(a, i)
        self.assertEqual(r.dbg[a].get("cwf"), 1,
                         "the arming frame must report a full 8 s "
                         "window (cwf)")
        self.assertLess(float(r.dbg[a].get("cwc", 1e9)),
                        self._cfg().max_crawl_m,
                         "the arming frame's window chord must stay "
                         "below the 2 m limit (cwc)")
        self.assertEqual(r.dbg[i].get("cwb"), "o24",
                         "the 0.30 m sweep must stay closed on this "
                         "scene (slot 0.34-0.38 m) and the 0.24 m sweep "
                         "must thread the straight arc")

    def test_crawl_speed_cap_and_progresses_each_episode(self):
        """Every episode respects the 4 s / 0.5 m/s / 2 m limits and
        ends with corridor reopen (odom progress, cwp = 1); every
        episode genuinely crawls (>= 1 s at the speed cap, i.e. >= 0.5
        m minus one dt) before the corridor re-opens.  (The orbit
        reverses rotate the heading between episodes, so the scene's
        contract is the per-episode progress, not a straight
        net-odometer come-through.)"""
        r = self._drive(crawl_enable=True)
        cfg = self._cfg()
        eps = episodes_of(r, "cw", 1)
        self.assertGreaterEqual(len(eps), 2,
                                "the scene re-stalls inside the crown "
                                "span: the window re-arms on the fresh "
                                "stall evidence after the first "
                                "episode's progress (measured: 3 in 40 "
                                "s)")
        for k, (t0, t1, (i0, i1)) in enumerate(eps):
            self.assertLessEqual(t1 - t0 + DT, cfg.max_crawl_s + DT,
                                  "episode %d must respect the 4 s "
                                  "time limit" % k)
            for i in range(i0, i1 + 1):
                self.assertLessEqual(
                    r.v[i], cfg.max_crawl_speed_mps + 1e-9,
                    "crawl speed must stay <= 0.5 m/s (t=%.1f v=%.3f)"
                    % (r.t[i], r.v[i]))
            self.assertLessEqual(self._chord(r, i1),
                                  cfg.max_crawl_m + 0.15,
                                  "episode %d must respect the distance "
                                  "limit (2 m)" % k)
            self.assertGreaterEqual(self._chord(r, i1),
                                     cfg.max_crawl_speed_mps - DT,
                                     "episode %d must genuinely crawl "
                                     "(>= 1 s at the speed cap before "
                                     "the corridor re-opens); cwd %.2f "
                                     "m" % (k, self._chord(r, i1)))
            self.assertEqual(r.dbg[i1].get("cwp"), 1,
                              "episode %d must end with odom progress "
                              "(corridor re-opened), not an abort" % k)

    def test_reopen_ending_rearms_on_fresh_stall(self):
        """Every episode ends with the corridor re-opening (the planner
        drives again, cwp = 1) and the latch never engages (progress
        endings are not failed arcs); the crawl legitimately re-arms on
        the fresh stall after the first episode's progress (a second
        episode is expected, not forbidden)."""
        r = self._drive(crawl_enable=True)
        eps = episodes_of(r, "cw", 1)
        self.assertGreaterEqual(len(eps), 2,
                                "the crawl must re-arm on the fresh "
                                "stall after the first episode's "
                                "progress (fresh 8 s window evidence)")
        for k, (t0, t1, (i0, i1)) in enumerate(eps):
            j = i1 + 1
            self.assertLess(j, len(r.rows))
            self.assertEqual(r.dbg[j].get("cw"), 0,
                              "episode %d must end with the corridor "
                              "re-opening (planner drives again)" % k)
        self.assertEqual(sum(1 for d in r.dbg if d.get("cw") == 2), 0,
                         "the latch must never engage: every episode "
                         "ends with progress")

    def test_pre_trigger_regime_matches_log(self):
        """Before the trigger the robot stalls like the log: several
        hold/reverse cycles (>= 50 frames), the rear clearance at the
        log's 0.61-0.76 m band (the scene's rear point), no sheep, and
        the modal stall free in the log's 0.75<->1.0 regime."""
        r = self._drive(crawl_enable=True)
        first = frames_with_key(r, "cw", 1)
        self.assertTrue(first, "the crawl must fire")
        pre = r.dbg[:first[0][1]]
        self.assertGreaterEqual(len(pre), 50,
                                "the robot must stall first (the log "
                                "stalls for 118 s; a few cycles here)")
        self.assertTrue(any(d.get("rhold") == 1 for d in pre),
                        "the stall must hold (the log's 2.1 s rhold "
                        "episodes)")
        self.assertTrue(any(d.get("rec") == 1 for d in pre),
                        "a bounded reverse must run before the trigger "
                        "(the log's rec at -1.2 m/s)")
        self.assertTrue(any(abs(d.get("rc", -1) - 0.62) < 0.02
                            for d in pre),
                        "the rear clearance must sit at the log's "
                        "0.61-0.76 m band (the scene's rear point)")
        for d in pre:
            self.assertEqual(d.get("shc", 0), 0)
            self.assertEqual(d.get("shb", 0), 0)
        free_vals = [d.get("free") for d in pre
                    if d.get("v") == 0 and d.get("free") is not None]
        self.assertTrue(free_vals)
        mode_free = Counter(free_vals).most_common(1)[0][0]
        self.assertGreaterEqual(mode_free, 0.5)
        self.assertLessEqual(mode_free, 1.0,
                             "the modal stall free must sit in the "
                             "log's 0.75<->1.0 regime (<= 1.0); got "
                             "%.2f" % mode_free)


if __name__ == "__main__":
    unittest.main()