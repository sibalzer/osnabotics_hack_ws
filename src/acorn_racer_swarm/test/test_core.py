#!/usr/bin/env python3
"""Offline unit tests for the pure ACORN racer controller core."""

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


class ControllerCoreTests(unittest.TestCase):
    def setUp(self):
        self.mount = core.LidarMount()
        self.params = core.ControllerParams()
        self.core = core.ControllerCore(self.mount, self.params)

    def test_mount_rotation_is_inverse(self):
        pts = np.array([[1.0, 0.2, -0.3], [2.0, -0.5, 0.1], [0.5, 0.0, 0.0]])
        base = core.transform_lidar_points(pts, self.mount)
        rot = core.rotation_matrix(self.mount.roll, self.mount.pitch, self.mount.yaw)
        origin = np.array([self.mount.x, self.mount.y, self.mount.z])
        back = (base - origin) @ rot
        np.testing.assert_allclose(back, pts, atol=1e-9)

    def test_flat_ground_removed(self):
        cloud = make_ground_cloud(np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25))
        robot = core.transform_lidar_points(inverse_mount_points(cloud, self.mount), self.mount)
        coeff = core.estimate_ground_plane(robot, 9.0, 0.5)
        self.assertIsNotNone(coeff)
        self.assertLess(abs(coeff[0]), 0.05)
        self.assertLess(abs(coeff[1]), 0.05)
        obstacles = core.extract_obstacles(robot, coeff)
        self.assertEqual(obstacles.shape[0], 0)

    def test_sloped_ground_removed(self):
        cloud = make_ground_cloud(
            np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25),
            slope_x=0.20, slope_y=0.08,
        )
        robot = core.transform_lidar_points(inverse_mount_points(cloud, self.mount), self.mount)
        coeff = core.estimate_ground_plane(robot, 9.0, 0.5)
        self.assertIsNotNone(coeff)
        obstacles = core.extract_obstacles(robot, coeff)
        self.assertEqual(obstacles.shape[0], 0)

    def test_obstacle_on_slope_detected(self):
        cloud = make_ground_cloud(
            np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25),
            slope_x=0.20,
        )
        cloud = np.vstack((cloud, [[2.0, 0.0, 0.20 * 2.0 + 0.6]]))
        robot = core.transform_lidar_points(inverse_mount_points(cloud, self.mount), self.mount)
        coeff = core.estimate_ground_plane(robot, 9.0, 0.5)
        obstacles = core.extract_obstacles(robot, coeff)
        self.assertGreater(obstacles.shape[0], 0)

    def test_open_space_full_speed_straight(self):
        v, w = self.core.process(np.empty((0, 3)), 1.0)
        self.assertEqual(v, 0.0)
        self.assertEqual(w, 0.0)

    def test_symmetric_corridor_drives_straight(self):
        pts = np.vstack((
            [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5)),
        ))
        v, w = self.core.process(inverse_mount_points(pts, self.mount), 1.0)
        self.assertGreater(v, 1.0)
        self.assertAlmostEqual(w, 0.0, delta=0.35)

    def test_closer_left_wall_steers_right(self):
        pts = np.vstack((
            [[x, 1.0, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -2.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-3.0, 3.1, 0.5)),
        ))
        v, w = self.core.process(inverse_mount_points(pts, self.mount), 1.0)
        self.assertGreater(v, 0.5)
        self.assertLess(w, 0.0)

    def test_ground_only_drives_straight(self):
        cloud = make_ground_cloud(np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25))
        v, w = self.core.process(inverse_mount_points(cloud, self.mount), 1.0)
        self.assertGreater(v, 1.0)
        self.assertAlmostEqual(w, 0.0, delta=0.1)

    def test_closely_surrounded_stops(self):
        # Obstacles surrounding the robot on all forward directions (including
        # side/back of the ±90° candidate fan) make every clearance < stop.
        ring = []
        for ang in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        pts = np.vstack((
            np.array(ring),
            make_ground_cloud(np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5)),
        ))
        v, w = self.core.process(inverse_mount_points(pts, self.mount), 1.0)
        self.assertGreaterEqual(v, 0.0)
        self.assertAlmostEqual(v, 0.0, delta=0.05)

    def test_curved_corridor_steers_toward_inside_of_left_bend(self):
        # Left wall bends toward +y ahead, right wall edges away; robot should
        # prefer a positive (left) heading at lookahead.
        pts = []
        for x in np.arange(1.0, 7.1, 0.5):
            bend = 0.12 * x * x
            pts.append([x, 1.5 + bend, 1.0])
            pts.append([x, -1.5 + bend, 1.0])
        pts = np.array(pts)
        ground = make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-3.0, 6.1, 0.5))
        cloud = np.vstack((pts, ground))
        v, w = self.core.process(inverse_mount_points(cloud, self.mount), 1.0)
        self.assertGreater(v, 0.0)
        self.assertGreater(w, 0.0)

    def test_sheep_cluster_latch_hold_and_clear(self):
        # A crossing sheep proxy seen side-on in robot frame: ~0.52 m thick
        # along x, ~1.0 m across y, dense beyond 0.30-0.90 m.
        xs = np.arange(-0.25, 0.26, 0.1)
        ys = np.arange(-0.5, 0.51, 0.1)
        grid = np.array([[x + 5.5, y, 0.70] for x in xs for y in ys])
        params = core.ControllerParams(
            sheep_min_path=0.0, sheep_min_hold=8.8, sheep_clear_time=0.6,
        )
        ctrl = core.ControllerCore(self.mount, params)
        plane = np.array([0.0, 0.0, 0.0])
        clusters = ctrl._find_sheep_clusters(grid, plane)
        self.assertTrue(clusters)
        # A wall/foliage strip much wider than a sheep (y-span > bound) must be
        # rejected even if its centre and thickness look similar.
        wall = np.array([
            [5.5 + x, y, 0.70]
            for x in np.arange(-0.2, 0.21, 0.1)
            for y in np.arange(-1.5, 1.51, 0.1)
        ])
        self.assertFalse(ctrl._find_sheep_clusters(wall, plane))
        best = max(clusters, key=lambda c: c["n"])
        self.assertLess(best["xspan"], 0.72)
        self.assertGreater(best["yspan"], 0.55)
        self.assertAlmostEqual(best["cy"], 0.0, delta=0.12)

        # Two confirm frames latch the hold.
        self.assertFalse(ctrl._update_sheep_wait(grid, plane, 0.0, 100.0))
        self.assertTrue(ctrl._update_sheep_wait(grid, plane, 0.1, 100.0))
        # Detection drops, but the latched hold must persist through the
        # minimum hold window.
        self.assertTrue(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 3.0, 100.0))
        self.assertTrue(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 8.0, 100.0))
        # After the hold, a clear-lane confirmation releases the wait.
        self.assertTrue(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 9.0, 100.0))
        self.assertFalse(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 9.7, 100.0))

    def test_sheep_wait_times_out_and_does_not_relatch_static_lookalike(self):
        xs = np.arange(-0.25, 0.26, 0.1)
        ys = np.arange(-0.5, 0.51, 0.1)
        grid = np.array([[x + 5.5, y, 0.70] for x in xs for y in ys])
        params = core.ControllerParams(
            sheep_min_path=0.0, sheep_min_hold=8.8, sheep_wait_timeout=15.0,
            sheep_trigger_cooldown=8.0,
        )
        ctrl = core.ControllerCore(self.mount, params)
        plane = np.array([0.0, 0.0, 0.0])
        ctrl._update_sheep_wait(grid, plane, 0.0, 100.0)
        self.assertTrue(ctrl._update_sheep_wait(grid, plane, 0.1, 100.0))
        # Persistently blocking static candidate eventually times out...
        self.assertTrue(ctrl._update_sheep_wait(grid, plane, 6.0, 100.0))
        self.assertFalse(ctrl._update_sheep_wait(grid, plane, 16.0, 100.0))
        # ...and cannot immediately re-latch during the cooldown.
        self.assertFalse(ctrl._update_sheep_wait(grid, plane, 16.2, 100.0))
        self.assertFalse(ctrl._update_sheep_wait(grid, plane, 17.0, 100.0))

    def test_orbit_stuck_triggers_reverse_recovery(self):
        # Symmetric corridor keeps commanding forward speed while odometry
        # stays inside a tiny circle: after ~3.5 s recovery must reverse.
        pts = np.vstack((
            [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5)),
        ))
        cloud = inverse_mount_points(pts, self.mount)
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_orbit_window=3.5, recovery_orbit_radius=0.8,
        )
        ctrl = core.ControllerCore(self.mount, params)
        triggered = False
        for i in range(12):
            t = 0.5 * i
            v, w = ctrl.process(cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
            if ctrl.last_debug.get("rec") == 1 and v < 0.0:
                triggered = True
                self.assertAlmostEqual(v, -params.recovery_reverse_speed, delta=1e-6)
                break
        self.assertTrue(triggered)

    def test_blocked_hold_delays_reverse_for_crossing_obstacle(self):
        # A corridor blocked closer than stop_distance holds zero first so a
        # crossing sheep can clear; only after the hold does it reverse.
        ring = []
        for ang in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        pts = np.vstack((
            np.array(ring),
            make_ground_cloud(np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5)),
        ))
        cloud = inverse_mount_points(pts, self.mount)
        params = core.ControllerParams(
            recovery_enable=True, recovery_hold_time=4.0,
            recovery_stuck_time=1.0, recovery_reverse_time=1.4,
            sheep_wait_enable=False,
        )
        ctrl = core.ControllerCore(self.mount, params)
        saw_hold = False
        saw_reverse = False
        for i in range(22):
            t = 0.5 * i
            v, w = ctrl.process(cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
            if ctrl.last_debug.get("rhold") == 1:
                saw_hold = True
                self.assertEqual(v, 0.0)
            if v < 0.0 and ctrl.last_debug.get("rec") == 1:
                saw_reverse = True
                break
        self.assertTrue(saw_hold)
        self.assertTrue(saw_reverse)

    def test_commands_bounded_for_extreme_heading(self):
        pts = np.vstack((
            [[x, 1.0, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -8.0, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-8.0, 2.0, 0.5)),
        ))
        v, w = self.core.process(inverse_mount_points(pts, self.mount), 1.0)
        self.assertLessEqual(abs(v), self.params.max_speed + 1e-9)
        self.assertLessEqual(abs(w), self.params.max_turn_rate + 1e-9)
        self.assertLessEqual(v + self.params.k_outer_wheel * abs(w), self.params.max_speed + 1e-6)


if __name__ == "__main__":
    unittest.main()
