#!/usr/bin/env python3
"""Offline green suite: Stillstand Hebel(1) on the Startfix-V3 code.

T1/T2/T7 (short hold + re-arm invariant + off-probe) ported from
``test_stillstand_hold_crawl.py`` (swarm-still-crawl, 5f04805; red T3-T6
are Hebel(2)/through-crawl and are deliberately NOT ported here).  No
track files, ground truth, or seeds enter the controller under test;
all clouds are synthetic robot-frame geometry streamed through
``ControllerCore.process``.

Feature switch under test (constructor-only, default OFF, NOT a
ControllerParams field): ``hold_short_enable`` (short hold without sheep
suspicion + Hold-Re-Arm invariant).  The Startfix-V3 switch
(``start_escape_guard``) is left at its default (off) in every test here;
the two features' interaction is covered by the joint off/on probe.

T7 is byte-exact: with both feature switches OFF the (v, w) + last_debug
trajectory must reproduce the pinned off-probe fixture
(``test/fixtures/stillstand_off_probe.json``, generated with both flags
OFF against the regime-integration baseline 56e247b, whose default-off
path is bit-identical to the pinned 6ac3f0a sheep-contact-fix
characterization harness; see test/characterization/).
"""

import dataclasses
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core  # noqa: E402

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


# ---------------------------------------------------------------------------
# T1: Hold-Re-Arm-Leerlauf (Hebel 1)
# ---------------------------------------------------------------------------

class T1HoldReArm(unittest.TestCase):
    """Static front blockage, open rear, fixed odom (lock-up), corridor
    flickers open inside holds. Base: the cancelled hold re-arms a fresh
    9 s hold without a reverse in between (run_09 pattern: 34+ s rhold,
    0 rec). Hebel 1: the hold starts once per blockade episode (no odom
    progress between); expiry/cancel leads to the reverse attempt.
    """

    WALL = wall_cloud()

    def _run(self, **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(), **flags)
        return run_controller(
            ctrl, lambda t: scene_cloud(t, self.WALL))

    def test_base_control_reproduces_idle_rearm(self):
        r = self._run()
        self.assertEqual(
            len(frames_with_key(r, "rec")), 0,
            "base must show the re-arm bug: no reverse in 40 s "
            "(run_09 pattern)")
        self.assertGreaterEqual(
            key_span_s(r, "rhold"), 30.0,
            "base must idle in repeated 9 s holds (>=30 s rhold)")

    def test_flag1_no_idle_rearm_and_reverse_follows(self):
        r = self._run(hold_short_enable=True)
        self.assertGreaterEqual(
            len(frames_with_key(r, "hra")), 1,
            "the re-arm block (hra) must fire at least once on this "
            "scene (flicker cancels the first hold without progress)")
        first_rec = frames_with_key(r, "rec")
        self.assertTrue(first_rec, "a reverse attempt must follow")
        self.assertLessEqual(first_rec[0][0], 4.0,
                             "first reverse must start shortly after the "
                             "stuck detection (hold <= 1.5 s), not 9 s")
        self.assertLessEqual(
            key_span_s(r, "rhold"), 3.0,
            "no repeated 9 s idle holds (run_09 pattern) with Hebel 1")
        self.assertLessEqual(max_streak_s(r, "rhold"), 2.0)
        self.assertGreaterEqual(
            len(frames_with_key(r, "rec")), 8,
            "recovery must keep cycling (reverse ~1.4 s + cooldown), "
            "not idle in holds")


# ---------------------------------------------------------------------------
# T2: Holddauer ohne/mit Schafverdacht (Hebel 1)
# ---------------------------------------------------------------------------

class T2HoldDuration(unittest.TestCase):
    """No sheep suspicion: hold <= ~2 s (default
    params.recovery_hold_time_early = 1.5 s) instead of 9 s at
    path_distance >= 100 m; with sheep suspicion (shc/shb > 0, no wait
    yet) the hold keeps the 9 s duration."""

    WALL = wall_cloud()

    def _hold_span(self, r):
        starts = [(t, i) for (t, i) in frames_with_key(r, "rhold")
                  if r.path[i] == ("HOLD", "hold_start")]
        self.assertTrue(starts, "a hold must start")
        t0, i0 = starts[0]
        i = i0 + 1
        while i < len(r.rows) and r.dbg[i].get("rhold") == 1:
            i += 1
        return t0, r.t[i - 1]

    def test_no_sheep_hold_is_short(self):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True)
        # no flickers: the hold must run its full short duration
        r = run_controller(ctrl,
                           lambda t: scene_cloud(t, self.WALL, flicker=()))
        t0, t1 = self._hold_span(r)
        dur = t1 - t0 + DT
        self.assertGreaterEqual(dur, 1.0, "hold must last ~1.5 s")
        self.assertLessEqual(dur, 2.0,
                             "hold without sheep suspicion must be ~1.5 s "
                             "(recovery_hold_time_early), not 9 s")
        recs = frames_with_key(r, "rec")
        self.assertTrue(recs, "reverse must follow the short hold")
        self.assertLessEqual(recs[0][0] - t1, 0.6)

    def test_sheep_suspicion_hold_stays_long(self):
        scene = np.vstack((self.WALL, sheep_cluster(cx=4.0)))
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            hold_short_enable=True)
        # path_distance < sheep_min_path (85 m): the wait is disarmed
        # (shw stays 0) but the trigger cluster keeps shc >= 1 ->
        # sheep suspicion -> the 9 s hold is the correct duration.
        r = run_controller(ctrl,
                           lambda t: scene_cloud(t, scene, flicker=()),
                           t_end=14.0, path_distance=50.0)
        self.assertEqual(sum(1 for d in r.dbg if d.get("shw") == 1), 0,
                         "sheep wait must not latch at path 50 m")
        self.assertTrue(any(d.get("shc", 0) >= 1 for d in r.dbg),
                        "the scene must present a sheep trigger (shc>=1)")
        self.assertGreaterEqual(max_streak_s(r, "rhold"), 8.5,
                                "with sheep suspicion the hold stays 9 s")


# ---------------------------------------------------------------------------
# T7: Off-Probe bytegleich (beide Features OFF)
# ---------------------------------------------------------------------------

class T7OffProbe(unittest.TestCase):
    """Both feature switches OFF (start_escape_guard off by default,
    hold_short_enable off): (v, w) and the per-frame last_debug key list
    (order and value bits) plus the behavior path must be byte-identical
    to the pinned off-probe fixture."""

    WALL = wall_cloud()

    def test_off_path_bit_identical_to_base_fixture(self):
        fixture = json.loads(
            (REPO / "test" / "fixtures" /
             "stillstand_off_probe.json").read_text())
        # params drift guard: the fixture was generated with the
        # ControllerParams defaults of the regime-integration baseline
        # (56e247b, incl. the sheep-contact fix A1/B1 defaults)
        meta = fixture["meta"]
        live = dataclasses.asdict(core.ControllerParams())
        for key, val in meta["params"].items():
            self.assertIn(key, live, "ControllerParams lost field %s" % key)
            self.assertEqual(live[key], val,
                             "ControllerParams default drifted: %s" % key)
        ctrl = core.ControllerCore(core.LidarMount(),
                                   core.ControllerParams())
        r = run_controller(ctrl, lambda t: scene_cloud(t, self.WALL),
                          t_end=meta["t_end"], dt=meta["dt"],
                          path_distance=meta["path_distance"])
        self.assertEqual(len(r.rows), len(fixture["frames"]))
        for i, fr in enumerate(fixture["frames"]):
            t, v, w, d, p = r.rows[i]
            self.assertEqual(repr(v), fr["v"], "frame %d: v differs" % i)
            self.assertEqual(repr(w), fr["w"], "frame %d: w differs" % i)
            self.assertEqual([[k, repr(x)] for k, x in d.items()],
                              fr["dbg"],
                              "frame %d: last_debug differs" % i)
            self.assertEqual(
                p if isinstance(p, str) else list(p), fr["path"],
                "frame %d: behavior path differs" % i)


if __name__ == "__main__":
    unittest.main()
