#!/usr/bin/env python3
"""Regression tests for two recovery gaps in the pure controller core.

1. Creep-orbit gap: the stuck rule only sees ``v <= 0.08`` and the fast
   orbit rules only see ``v > 0.3``, so a robot that keeps a slow forward
   command in the band ``0.08 < v <= 0.3`` while circling a hazard is never
   detected and circles forever. The detector must trigger on odometry
   alone (small net chord + sustained same-sign heading rotation + actual
   motion) without false-triggering on a slow straight creep.

2. Unbounded escape spin: in a static front+rear dead end the bounded
   escape spin repeats forever (alternating direction after
   ``escape_max_repeats``) because nothing caps the episode's total spin
   time. The total rotation time of one episode must stay within one spin
   of its budget; afterwards the episode degrades to the existing bounded
   static hold/retry cycle.

Both tests are written against the odometry-only public ``process()`` API
and run directly: ``python test_creep_orbit_and_escape_cap.py``.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core


def make_ground_cloud(xs, ys, slope_x=0.0, slope_y=0.0, noise=0.0, step=0.5):
    xv, yv = np.meshgrid(xs, ys)
    x = xv.ravel()
    y = yv.ravel()
    z = slope_x * x + slope_y * y
    if noise:
        rng = np.random.default_rng(7)
        z = z + rng.normal(0, noise, size=z.shape)
    return np.column_stack((x, y, z))


def inverse_mount_points(robot_points, mount):
    """Transform base-frame points back into the lidar frame for testing."""
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    origin = np.array([mount.x, mount.y, mount.z])
    return (robot_points - origin) @ rot


class CreepOrbitGapTests(unittest.TestCase):
    def setUp(self):
        self.mount = core.LidarMount()

    def _gap_scene(self):
        """Corridor blocked ~1.24-1.36 m ahead: the planner keeps a constant
        slow forward command of ~0.115 m/s, inside the 0.08 < v <= 0.3 band
        the fast orbit rules (v > 0.3) and the stuck rule (v <= 0.08)
        both ignore.
        """
        pts = []
        for ang in np.linspace(-math.radians(80), math.radians(80), 30,
                                endpoint=False):
            for radius in (1.24, 1.30, 1.36):
                pts.append([radius * math.cos(ang),
                            radius * math.sin(ang), 1.0])
        for x in np.arange(0.4, 8.0, 0.5):
            pts.append([x, 1.5, 1.0])
            pts.append([x, -1.5, 1.0])
        ground = make_ground_cloud(np.arange(0.5, 8.1, 0.5),
                                   np.arange(-2.0, 2.1, 0.5))
        return np.vstack((np.array(pts), ground))

    def test_creep_orbit_triggers_recovery_within_45s(self):
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False)
        ctrl = core.ControllerCore(self.mount, params)
        cloud = inverse_mount_points(self._gap_scene(), self.mount)
        # Tight creep orbit around the blockage: r = 1.0 m at the commanded
        # ~0.115 m/s (omega = v / r). The robot circles the hazard and makes
        # no net progress; odometry is the only signal the core may use.
        v_cmd = 0.115
        r_orbit = 1.0
        omega = v_cmd / r_orbit
        recovered = None
        for i in range(180):            # 0..45 s, dt = 0.25 s
            t = 0.25 * i
            theta = omega * t
            pose = np.array([r_orbit * math.sin(theta),
                             r_orbit - r_orbit * math.cos(theta),
                             theta])
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=50.0)
            if i == 0:
                # The scene must actually command inside the gap band the
                # old code never checked (planner command on a clean frame).
                self.assertGreater(v, params.recovery_zero_speed,
                                   "scene must command inside the gap band")
                self.assertLessEqual(v, 0.3,
                                     "scene must command inside the gap band")
            if (ctrl.last_debug.get("rec") == 1 and v < 0.0
                    or ctrl.last_debug.get("esc") == 1):
                recovered = t
                break
        self.assertIsNotNone(
            recovered,
            "creep orbit (0.08 < v <= 0.3) never recovered within 45 s: "
            "the robot circled the hazard forever instead of reversing")

    def test_slow_straight_creep_does_not_trigger(self):
        # Same band speed but the robot drives straight (no heading
        # rotation): a legitimate slow creep must not be misread as an
        # orbit. Feed a long straight pose track and expect no recovery.
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False)
        ctrl = core.ControllerCore(self.mount, params)
        cloud = inverse_mount_points(self._gap_scene(), self.mount)
        saw_recovery = False
        for i in range(180):            # 0..45 s, dt = 0.25 s
            t = 0.25 * i
            pose = np.array([0.115 * t, 0.0, 0.0])
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=50.0)
            if (ctrl.last_debug.get("rec") == 1 and v < 0.0
                    or ctrl.last_debug.get("esc") == 1):
                saw_recovery = True
                break
        self.assertFalse(
            saw_recovery,
            "a slow straight creep must not trigger the orbit recovery")


    def test_wedged_crawl_in_gap_band_triggers_recovery_within_40s(self):
        # Second gap in the same band (separate from the orbit case): the
        # corridor is blocked ~1.0 m ahead, so the planner keeps a small
        # forward command (0.08 < v <= 0.3, ~0.115 m/s here -- assert the
        # band, not the observed individual value), but the robot is wedged:
        # odometry shows no progress and (almost) no rotation. Neither the
        # stuck rule (v > 0.08) nor the orbit rules (no heading sweep) ever
        # arms, so the code creeps in place forever instead of using the
        # bounded hold/reverse recovery. A crawl that is really progressing
        # covers at least window x band-floor of chord in the band, so the
        # detector's threshold stays below that and must not
        # false-positive on normal slow driving.
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False)
        ctrl = core.ControllerCore(self.mount, params)
        cloud = inverse_mount_points(self._gap_scene(), self.mount)
        # Wedged robot: odometry-noise-level micro motion, no progress, no
        # rotation (path_distance = late race, as in the observation).
        recovered = None
        for i in range(160):            # 0..40 s, dt = 0.25 s
            t = 0.25 * i
            pose = np.array([0.005 * math.sin(2.0 * t),
                             0.005 * math.cos(1.7 * t),
                             0.004 * math.sin(0.5 * t)])
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=150.0)
            if i == 0:
                self.assertGreater(v, params.recovery_zero_speed,
                                   "scene must command inside the gap band")
                self.assertLessEqual(v, 0.3,
                                     "scene must command inside the gap band")
            if (ctrl.last_debug.get("rec") == 1 and v < 0.0
                    or ctrl.last_debug.get("esc") == 1):
                recovered = t
                break
        self.assertIsNotNone(
            recovered,
            "wedged crawl (0.08 < v <= 0.3, no odometry progress, "
            "straight/barely turning) never recovered within 40 s: the "
            "robot creeps in place forever instead of using the bounded "
            "hold/reverse recovery")


class EscapeSpinCapTests(unittest.TestCase):
    def setUp(self):
        self.mount = core.LidarMount()

    def test_hard_deadlock_spin_time_is_bounded(self):
        # Static front+rear dead end (the escape tests' ring scene): the
        # escape spin is bounded per window, but the old code restarts it
        # forever (alternating after escape_max_repeats) because nothing
        # caps the episode's total spin time. The total rotation time of
        # one episode must stay within one spin of its budget; after the
        # budget is spent the deadlock degrades to the bounded static
        # hold/retry cycle instead of an endless alternating spin.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang),
                             radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(np.arange(0.9, 8.1, 0.5),
                                   np.arange(-2.0, 2.1, 0.5))
        cloud = inverse_mount_points(
            np.vstack((np.array(ring + rear), ground)), self.mount)
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.4, recovery_hold_time_early=0.4,
            recovery_stuck_time=0.4, recovery_cooldown=0.1,
            recovery_rear_check=True,
            escape_spin_time=0.8, escape_after_rb=2)
        # Short budget so this test stays fast; a code version without the
        # cap simply ignores the attribute (no-op) and spins forever.
        budget = 3.0
        params.escape_max_spin_time = budget
        ctrl = core.ControllerCore(self.mount, params)
        dt = 0.25
        spin_frames = 0
        spins = 0
        prev_esc = False
        for i in range(240):            # 60 s of dead end
            t = dt * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=120.0)
            esc = ctrl.last_debug.get("esc") == 1 and abs(w) > 0.06
            if esc:
                spin_frames += 1
            if esc and not prev_esc:
                spins += 1
            prev_esc = esc
        total_spin = spin_frames * dt
        self.assertGreaterEqual(
            spins, 1, "escape must still start in the dead end")
        self.assertLess(
            total_spin, budget + 2 * params.escape_spin_time + dt,
            "escape spins rotated for %.2f s in the dead end; after the "
            "episode budget of %.1f s the deadlock must stop rotating "
            "(unbounded spin loop)" % (total_spin, budget))
        self.assertLessEqual(
            spins, int(budget // params.escape_spin_time) + 2,
            "the dead end started %d escape spins in 60 s; the episode "
            "must be capped, not alternate forever" % spins)


if __name__ == "__main__":
    unittest.main()
