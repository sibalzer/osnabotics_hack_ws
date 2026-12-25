#!/usr/bin/env python3
"""Offline red/green suite: Mindestfahrt 0.5 m/s (`min_drive_speed_enable`).

Scene model of the 48-series stall (BEFUND, run_06/run_07 pattern;
calibrated against the unmodified base, see
``minspeed_calib.py``): a corridor wall whose front flickers
between two positions so the planner's free distance oscillates
0.75 m (<= stop_distance -> planner v = 0) and 1.0 m (-> v = 0.115, the
0.12 m/s crawl).  No sheep, no person, no bale.  The OFF controller
reproduces the stall: v oscillates 0.0 / 0.115 m/s, never reaches
0.5 m/s, all frames stay in the DRIVE regime (the oscillation itself is
the stall; the fix must change the 0.115 leg to 0.5 m/s, not route
around it through holds/reverses).

Feature switch under test (constructor-only, default OFF, NOT a
ControllerParams field): ``min_drive_speed_enable``.  The floor applies
at the behaviour DRIVE tail (safeties SHEEP_WAIT / LOST / SPIN / REVERSE /
HOLD all claim frames before it) iff

* 0.05 < v_planner < 0.5 (the brake-law band: above the planner's own
  stop threshold -- planner.py: v_clear <= 0.05 -> stop, i.e.
  free > stop_distance + 0.05*(slow-stop)/max_speed = 0.9433 m -- and
  below the v = 0.5 crossing at free = 1.3333 m),
* no sheep suspicion (shc = shb = 0),
* no tall return (height > 0.62 m, the Hebel-2 band ceiling from the
  29-window log diagnosis) within path_half_width + plan_margin_m =
  0.34 m of the chosen arc (c.prev_kappa) up to the parameter-derived
  reach 1.3333 m -- the conservative Person/Ballen proxy.

T3 is byte-exact: with the switch OFF the pinned off-probe fixture
(``test/fixtures/stillstand_off_probe.json``) must be reproduced
unchanged.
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
FLOOR = 0.5
PLANNER_STOP_V = 0.05   # planner.py: v_clear <= 0.05 -> stop (stop band)
TALL_Z_MAX = 0.62       # Hebel-2 band ceiling (29-window blocker ceiling)

# --- calibrated stall scene (see module docstring) ------------------------
CLOSED_X0 = 0.90   # wall front -> free 0.75 m -> planner v = 0
OPEN_X0 = 1.15    # wall front -> free 1.00 m -> planner v = 0.115
WALL_X1 = 2.8
PHASE_S = 0.5     # closed/open phase length of the flicker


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


def wall_cloud(x0, x1=WALL_X1, y0=-8.0, y1=8.0,
               heights=(0.34, 0.46, 0.58), dx=0.08, dy=0.4):
    """Dense crown wall (all heights <= 0.62 m: clump class, no tall
    returns): full corridor width -> every planner arc closes at the
    wall front."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, dx):
        for y in np.arange(y0, y1 + 1e-9, dy):
            for z in heights:
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def sheep_cluster(cx=4.0, cy=0.0):
    """T1-shaped crossing-sheep body at (cx, cy): xspan 0.5 (<= 0.72),
    yspan 0.8 (0.55-1.35), aspect 1.6 (>= 1.55), 108 in-window points
    (>= 28), heights 0.60-0.88 (inside the sheep mask window
    0.55-0.90).  cx = 4.0 keeps the cluster's dense cells beyond the
    wall's (the wall's 0.58 m ring sits inside the mask height window
    and would otherwise merge the cluster into the wall's connected
    component, xspan 1.44 > 0.72) -- the same geometry as the run_07
    crossing event (shb cluster at 4.89 m).  The shc trigger gate
    (|cy| <= 0.85, cx >= 1.2) is lane-centric, not band-local."""
    pts = []
    for dx in np.arange(-0.25, 0.26, 0.1):
        for dy in np.arange(-0.4, 0.41, 0.16):
            for dz in (0.60, 0.75, 0.88):
                pts.append([cx + dx, cy + dy, dz])
    return np.array(pts, dtype=float)


def tall_post(x=1.15, y=0.15, zs=(0.95, 1.05, 1.15)):
    """Person-like tall body in the driving band (heights far above the
    0.62 m clump ceiling; 29-window person return: h ~ 1.7 m)."""
    return np.array([[x, y, z] for z in zs], dtype=float)


def bale(x0=1.15, x1=1.95, y0=-0.3, y1=0.5,
         heights=(0.35, 0.5, 0.65, 0.8, 0.95)):
    """Bale-shaped mass: wide (xspan 0.8) with tall rings (0.8/0.95 m)
    in the driving band."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, 0.05):
        for y in np.arange(y0, y1 + 1e-9, 0.1):
            for z in heights:
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def low_wide_mass(x0=1.15, x1=1.95, y0=-0.3, y1=0.3,
                 heights=(0.35, 0.5, 0.6)):
    """Wide but LOW mass (all returns <= 0.62 m): the stall-clump class
    itself -- documented boundary of the tall-return Person/Ballen proxy
    (a wide low mass is passable clump, not a bale)."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, 0.1):
        for y in np.arange(y0, y1 + 1e-9, 0.1):
            for z in heights:
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def sensor_frame(robot_points):
    """Base-frame points back into the lidar sensor frame for process()."""
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def flicker_wall(t, extra=()):
    """The stall scene: ground + flickering corridor wall (+ extras)."""
    x0 = CLOSED_X0 if (t % (2 * PHASE_S)) < PHASE_S else OPEN_X0
    c = [ground_cloud(), wall_cloud(x0)]
    c.extend(extra)
    return np.vstack(c)


# ---------------------------------------------------------------------------
# Replay driver (pattern: test_stillstand_hold1.py)
# ---------------------------------------------------------------------------

class Run:
    """Per-frame record of one controller pass over a synthetic scene."""

    def __init__(self):
        self.rows = []          # (t, v, w, dbg dict, behavior path)
        self.v = []
        self.dbg = []
        self.path = []
        self.t = []


def run_controller(ctrl, cloud_at, t_end=8.0, dt=DT, path_distance=150.0):
    r = Run()
    i = 0
    while True:
        t = round(i * dt, 10)
        if t > t_end + 1e-9:
            break
        v, w = ctrl.process(
            sensor_frame(cloud_at(t)), t,
            pose=np.array([0.0, 0.0, 0.0], dtype=float),
            path_distance=path_distance)
        r.rows.append((t, v, w, dict(ctrl.last_debug),
                      ctrl.last_behavior_path))
        r.t.append(t)
        r.v.append(v)
        r.dbg.append(dict(ctrl.last_debug))
        r.path.append(ctrl.last_behavior_path)
        i += 1
    return r


def crawl_frames(r, dbg_key="v"):
    """(index, planner v) pairs where the PLANNER issued a crawl
    (its own debug key, pre-floor rounding)."""
    return [(i, float(r.dbg[i].get(dbg_key, 0.0)))
            for i in range(len(r.rows))
            if 0.0 < float(r.dbg[i].get(dbg_key, 0.0)) < FLOOR]


# ---------------------------------------------------------------------------
# T1: the stall itself (flicker 0.75/1.0, no sheep/person/bale)
# ---------------------------------------------------------------------------

class T1Stall(unittest.TestCase):
    """Flicker corridor: free oscillates 0.75 m (planner stop) and 1.0 m
    (0.115 m/s crawl).  OFF: the 0.12 m/s stall.  ON: every crawl frame is
    floored to exactly 0.5 m/s, planner stops stay stops, no v in (0, 0.5)."""

    def _run(self, **flags):
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(), **flags)
        return run_controller(ctrl, lambda t: flicker_wall(t), t_end=8.0)

    def test_off_reproduces_crawl_stall(self):
        r = self._run()
        self.assertTrue(
            set(p[0] for p in r.path) == {"DRIVE"},
            "the stall is the pure 0/0.115 DRIVE oscillation (no "
            "hold/reverse detour), path=%s"
            % sorted(set(p[0] for p in r.path)))
        crawls = crawl_frames(r)
        self.assertGreaterEqual(len(crawls), 20,
                                "the scene must present crawl frames "
                                "(free 1.0 -> v 0.115)")
        self.assertTrue(any(d.get("v", 0.0) == 0.0 for d in r.dbg),
                        "planner stops (free 0.75) must occur too")
        self.assertLess(max(r.v), FLOOR,
                        "BEFUND: v never reaches 0.5 m/s (0.12 crawl "
                        "stall), max=%.4f" % max(r.v))
        self.assertGreater(max(r.v), PLANNER_STOP_V,
                           "BEFUND: the 0.115 m/s crawl leg is present")

    def test_on_floors_crawl_to_05(self):
        r_off = self._run()
        r = self._run(min_drive_speed_enable=True)
        crawls = crawl_frames(r)
        self.assertGreaterEqual(len(crawls), 20)
        # Every planner-crawl frame is floored to exactly 0.5 m/s.
        for i, pv in crawls:
            self.assertAlmostEqual(r.v[i], FLOOR, delta=1e-9,
                                    msg="frame %d (planner v=%.3f) must "
                                        "be floored to 0.5, got %.4f"
                                        % (i, pv, r.v[i]))
            self.assertEqual(r.dbg[i].get("msv"), 1,
                             "frame %d: floored frame must log msv=1" % i)
        # No v in (0, 0.5) anywhere: the 0.115 crawl value is gone
        # (no stop oscillation left in the band).
        self.assertFalse(any(0.0 < v < FLOOR for v in r.v),
                         "ON: no command may sit in (0, 0.5) -- the crawl "
                         "band must be empty, v=%s"
                         % sorted(set(round(v, 4) for v in r.v)))
        # Planner stops stay stops (the floor never overrides v = 0).
        for i, d in enumerate(r.dbg):
            if d.get("v", 0.0) == 0.0:
                self.assertEqual(r.v[i], 0.0,
                                 "frame %d: planner stop (free <= stop) "
                                 "must stay v = 0, got %.4f" % (i, r.v[i]))
                self.assertEqual(d.get("msv"), 0,
                                 "frame %d: stop frame must log msv=0" % i)
        # The open leg runs at 4x the old crawl speed (0.5 vs 0.115):
        # the stall clears >= 3x faster.
        self.assertGreaterEqual(
            float(np.mean(r.v)),
            3.0 * float(np.mean(r_off.v)),
            "ON mean speed must be >= 3x the OFF mean (0.25 vs ~0.058)")


# ---------------------------------------------------------------------------
# T2: Safeties -- each counter must keep the floor OFF (flag ON)
# ---------------------------------------------------------------------------

class T2Safeties(unittest.TestCase):
    """Flag ON; every scene below must present crawl frames (planner v
    0.115) yet the floor must never fire: v never reaches 0.5, msv never
    1."""

    def _assert_no_floor(self, r, note):
        crawls = crawl_frames(r)
        self.assertGreaterEqual(
            len(crawls), 10,
            "%s: the scene must still present crawl frames (planner v "
            "0.115), else the test is void" % note)
        self.assertFalse(any(abs(v - FLOOR) < 1e-9 for v in r.v),
                         "%s: the floor must NOT fire (no v == 0.5), "
                         "v=%s" % (note,
                                    sorted(set(round(v, 4) for v in r.v))))
        self.assertTrue(all(d.get("msv", 0) != 1 for d in r.dbg),
                        "%s: msv must never report a floored frame" % note)

    def test_person_like_tall_return_locks(self):
        """Tall return (0.95 m) in the driving band: person-like body
        (29-window person: h ~ 1.7 m) -- no floor."""
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            min_drive_speed_enable=True)
        r = run_controller(
            ctrl, lambda t: flicker_wall(t, extra=(tall_post(),)))
        self._assert_no_floor(r, "person-like tall return")

    def test_bale_mass_locks(self):
        """Wide mass with tall rings (0.8/0.95 m) in the band: bale-like
        body -- no floor."""
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            min_drive_speed_enable=True)
        r = run_controller(
            ctrl, lambda t: flicker_wall(t, extra=(bale(),)))
        self._assert_no_floor(r, "bale mass")

    def test_sheep_suspicion_locks(self):
        """Sheep-shaped cluster in the band (shc >= 1): no floor (the
        sheep gate is checked before the tall-return proxy)."""
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            min_drive_speed_enable=True)
        r = run_controller(
            ctrl, lambda t: flicker_wall(t, extra=(sheep_cluster(),)))
        self.assertTrue(any(d.get("shc", 0) >= 1 for d in r.dbg),
                        "the scene must present a sheep trigger (shc>=1)")
        self._assert_no_floor(r, "sheep suspicion")

    def test_planner_stop_never_floored(self):
        """free <= stop_distance (static wall, free 0.75): v = 0 must
        never be overridden, whatever the regime."""
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            min_drive_speed_enable=True)
        wall = wall_cloud(CLOSED_X0)
        r = run_controller(
            ctrl,
            lambda t: np.vstack((ground_cloud(), wall)),
            t_end=8.0)
        self.assertFalse(any(0.0 < v <= FLOOR for v in r.v),
                         "free <= stop: no forward speed above 0 may be "
                         "issued, v=%s" % sorted(set(round(v, 4) for v in r.v)))
        self.assertTrue(all(d.get("msv", 0) != 1 for d in r.dbg),
                        "free <= stop: msv must never report a floor")
        drive = [(i, d) for i, d in enumerate(r.dbg)
                if r.path[i][0] == "DRIVE"]
        self.assertTrue(drive, "DRIVE frames must occur")
        for i, d in drive:
            self.assertEqual(r.v[i], 0.0,
                              "DRIVE frame %d: planner stop must stay v=0"
                              % i)
            self.assertEqual(d.get("msv"), 0)

    def test_wide_low_mass_is_clump_class(self):
        """Documented boundary: wide but LOW (<= 0.62 m) mass is the
        stall-clump class, not a bale -- the floor stays active."""
        ctrl = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            min_drive_speed_enable=True)
        r = run_controller(
            ctrl, lambda t: flicker_wall(t, extra=(low_wide_mass(),)))
        crawls = crawl_frames(r)
        self.assertGreaterEqual(len(crawls), 10)
        for i, pv in crawls:
            self.assertAlmostEqual(r.v[i], FLOOR, delta=1e-9,
                                    msg="frame %d: wide-low mass is "
                                        "clump class, floor must apply"
                                        % i)


# ---------------------------------------------------------------------------
# T3: Off-Pfad -- switch OFF keeps the pinned off-probe byte-identical
# ---------------------------------------------------------------------------

class T3OffProbe(unittest.TestCase):
    """With min_drive_speed_enable at its default (OFF) the pinned
    off-probe fixture (wall x0 = 0.7, flickers, both baseline switches
    off) must be reproduced byte-identically: (v, w), the per-frame
    last_debug key list (order and value bits) and the behavior path.
    (Same fixture/scene as test_stillstand_hold1.py T7; copied so this
    file is a self-contained off-path proof.)"""

    FLICKER = (2.0, 9.5, 19.5, 29.5, 39.5)
    WALL = wall_cloud(0.7)

    def _scene(self, t):
        c = [ground_cloud()]
        if not any(abs(t - f) < DT / 2.0 for f in self.FLICKER):
            c.append(self.WALL)
        return np.vstack(c)

    def test_flag_off_bit_identical_to_base_fixture(self):
        fixture = json.loads(
            (REPO / "test" / "fixtures" /
             "stillstand_off_probe.json").read_text())
        # params drift guard: the fixture was generated with the
        # ControllerParams defaults of the regime-integration baseline
        meta = fixture["meta"]
        live = dataclasses.asdict(core.ControllerParams())
        for key, val in meta["params"].items():
            self.assertIn(key, live, "ControllerParams lost field %s" % key)
            self.assertEqual(live[key], val,
                             "ControllerParams default drifted: %s" % key)
        ctrl = core.ControllerCore(core.LidarMount(),
                                   core.ControllerParams())
        r = run_controller(ctrl, self._scene, t_end=meta["t_end"],
                          dt=meta["dt"], path_distance=meta["path_distance"])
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
