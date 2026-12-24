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
            sheep_min_path=0.0, sheep_min_hold=0.0, sheep_clear_time=0.6,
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

        # Two confirm frames latch the wait.
        self.assertFalse(ctrl._update_sheep_wait(grid, plane, 0.0, 100.0))
        self.assertTrue(ctrl._update_sheep_wait(grid, plane, 0.1, 100.0))
        # Still visible at 0.5 s: hold stays latched while a blocking body is seen.
        self.assertTrue(ctrl._update_sheep_wait(grid, plane, 0.5, 100.0))
        # Body absent: dynamic release requires only the 0.6 s clear proof,
        # not a fixed minimum hold (old 9.5 s minimum delayed resume).
        self.assertTrue(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 3.0, 100.0))
        self.assertTrue(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 3.4, 100.0))
        self.assertFalse(ctrl._update_sheep_wait(np.empty((0, 3)), plane, 3.7, 100.0))

    def test_sheep_wait_times_out_and_does_not_relatch_static_lookalike(self):
        xs = np.arange(-0.25, 0.26, 0.1)
        ys = np.arange(-0.5, 0.51, 0.1)
        grid = np.array([[x + 5.5, y, 0.70] for x in xs for y in ys])
        params = core.ControllerParams(
            sheep_min_path=0.0, sheep_min_hold=0.0, sheep_wait_timeout=15.0,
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
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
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


    def test_hairpin_left_and_right_radius_45_follow_curve(self):
        # Synthetic circular corridor (R=4.5 m) centered ahead of the robot;
        # left/right mirrors must choose the matching curvature (no reversal).
        for width in (1.0, 0.8):
            for side in (1.0, -1.0):
                pts = []
                phi = np.arange(0.02, 2.41, 0.12)
                for rad in (4.5 - width / 2.0, 4.5 + width / 2.0):
                    x = rad * np.sin(phi)
                    y = side * (4.5 - rad * np.cos(phi))
                    pts.extend(np.column_stack([x, y, np.full_like(x, 1.0)]))
                obs_xy = np.array(pts)[:, :2]
                curv, free, scores = core.plan_corridor_arcs(
                    obs_xy, core.ControllerParams())
                idx = int(np.argmax(scores))
                self.assertAlmostEqual(
                    float(curv[idx]) * side, 1.0 / 4.5, delta=0.05)
                self.assertGreaterEqual(free[idx], self.params.slow_distance)
                # End-to-end controller direction matches the bend.
                ground = make_ground_cloud(
                    np.arange(0.5, 8.1, 0.5), np.arange(-6.0, 6.1, 0.5))
                cloud = np.vstack((np.array(pts), ground))
                ctrl = core.ControllerCore(self.mount, core.ControllerParams())
                v, w = ctrl.process(
                    inverse_mount_points(cloud, self.mount), 1.0)
                self.assertGreater(v, 0.5)
                self.assertGreater(float(w) * side, 0.0)

    def test_maize_row_gap_does_not_block_or_swerve_corridor(self):
        # A missing stretch of plants on one side is a row gap, not a wall:
        # the corridor must remain traversable and continue nearly straight.
        xs = np.arange(0.8, 10.1, 0.15)
        left = [[x, 0.8, 1.0] for x in xs if not (2.1 <= x <= 4.4)]
        right = [[x, -0.8, 1.0] for x in xs]
        wall_xy = np.array([row[:2] for row in left + right])
        curv, free, scores = core.plan_corridor_arcs(
            wall_xy, self.params)
        idx = int(np.argmax(scores))
        self.assertGreaterEqual(free[idx], self.params.slow_distance)
        self.assertLess(abs(float(curv[idx])), 0.15)
        ground = make_ground_cloud(
            np.arange(0.5, 10.1, 0.5), np.arange(-3.0, 3.1, 0.5))
        cloud = np.vstack((np.array(left + right), ground))
        ctrl = core.ControllerCore(self.mount, core.ControllerParams())
        v, w = ctrl.process(inverse_mount_points(cloud, self.mount), 1.0)
        self.assertGreater(v, self.params.max_speed * 0.8)
        self.assertLess(abs(w), 0.5)

    def test_sheep_in_curve_waits_and_dynamically_releases(self):
        xs_c = np.arange(-0.25, 0.26, 0.1)
        ys_c = np.arange(-0.5, 0.51, 0.1)
        sheep = np.array([[x + 5.5, y, 0.70] for x in xs_c for y in ys_c])
        walls = []
        for x in np.arange(1.0, 7.1, 0.5):
            bend = 0.12 * x * x
            walls.append([x, 1.5 + bend, 1.0])
            walls.append([x, -1.5 + bend, 1.0])
        ground = make_ground_cloud(
            np.arange(0.5, 8.1, 0.5), np.arange(-3.0, 7.0, 0.5))
        cloud_sheep = np.vstack((np.array(walls), ground, sheep))
        cloud_clear = np.vstack((np.array(walls), ground))
        params = core.ControllerParams(
            sheep_min_path=0.0, sheep_wait_enable=True,
            sheep_min_hold=0.0, sheep_clear_time=0.6,
        )
        ctrl = core.ControllerCore(self.mount, params)
        pose = np.array([0.0, 0.0, 0.0])
        ctrl.process(inverse_mount_points(cloud_sheep, self.mount), 0.0,
                     pose=pose, path_distance=100.0)
        v, _ = ctrl.process(inverse_mount_points(cloud_sheep, self.mount),
                            0.1, pose=pose, path_distance=100.0)
        self.assertEqual(ctrl.last_debug.get("shw"), 1)
        self.assertEqual(v, 0.0)
        # Body gone: release after the 0.6 s clear proof; horizon curve steering
        # must then resume leftward (w > 0) rather than staying latched.
        ctrl.process(inverse_mount_points(cloud_clear, self.mount), 0.4,
                     pose=pose, path_distance=100.0)
        self.assertEqual(ctrl.last_debug.get("shw"), 1)
        ctrl.process(inverse_mount_points(cloud_clear, self.mount), 0.9,
                     pose=pose, path_distance=100.0)
        self.assertEqual(ctrl.last_debug.get("shw"), 1)
        v, w = ctrl.process(inverse_mount_points(cloud_clear, self.mount),
                            1.2, pose=pose, path_distance=100.0)
        self.assertEqual(ctrl.last_debug.get("shw"), 0)
        self.assertGreater(v, 0.5)
        self.assertGreater(w, 0.0)

    def test_sheep_side_wall_false_alarm_does_not_latch(self):
        # A_practice180_v5.log showed dense wall/hay side clusters at y=1.34
        # and 1.31 m (x ~1.5 m). With trigger_y=0.65 m these must not trigger
        # even though the trigger gate was previously widened to close_y.
        xs_c = np.arange(-0.25, 0.26, 0.1)
        ys_c = np.arange(-0.5, 0.51, 0.1)
        plane = np.array([0.0, 0.0, 0.0])
        for cy in (1.34, 1.31, -1.34, -1.31):
            grid = np.array([[x + 5.5, y + cy, 0.70]
                             for x in xs_c for y in ys_c])
            params = core.ControllerParams(
                sheep_min_path=0.0, sheep_trigger_cooldown=0.0)
            ctrl = core.ControllerCore(self.mount, params)
            clusters = ctrl._find_sheep_clusters(grid, plane)
            self.assertTrue(clusters)
            self.assertFalse(
                ctrl._update_sheep_wait(grid, plane, 0.0, 100.0))
            self.assertFalse(
                ctrl._update_sheep_wait(grid, plane, 0.1, 100.0))
            self.assertEqual(ctrl.last_debug.get("shw"), 0)
            self.assertEqual(ctrl.last_debug.get("shc"), 0)

    def test_rear_lidar_obstacle_blocks_reverse_recovery(self):
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.18, 0.0, 0.6], [-0.20, 0.12, 0.6], [-0.5, -0.15, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        pts = np.vstack((np.array(ring), np.array(rear), ground))
        cloud = inverse_mount_points(pts, self.mount)
        params = core.ControllerParams(
            recovery_enable=True, recovery_hold_time=4.0,
            recovery_hold_time_early=1.5, recovery_stuck_time=1.0,
            recovery_reverse_time=1.4, sheep_wait_enable=False,
            recovery_rear_check=True,
        )
        ctrl = core.ControllerCore(self.mount, params)
        saw_block = False
        for i in range(26):
            t = 0.5 * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
            self.assertFalse(v < 0.0, "must not reverse into rear lidar obstacle")
            if ctrl.last_debug.get("rb") == 1:
                saw_block = True
        self.assertTrue(saw_block)

    def test_rear_lidar_limits_reverse_to_available_clearance(self):
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        # 1.0 m of lidar clearance behind: after 0.29 m rear extent and
        # 0.15 m margin only 0.56 m (0.467 s) of 1.4 s reverse is permitted.
        rear = [[-1.0, 0.0, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        cloud = inverse_mount_points(
            np.vstack((np.array(ring), np.array(rear), ground)), self.mount)
        params = core.ControllerParams(
            recovery_enable=True, recovery_hold_time_early=1.5,
            recovery_stuck_time=1.0, recovery_reverse_time=1.4,
            sheep_wait_enable=False, recovery_rear_check=True)
        ctrl = core.ControllerCore(self.mount, params)
        budget = None
        for i in range(12):
            t = 0.5 * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
            if v < 0.0 and ctrl.last_debug.get("rec") == 1:
                budget = ctrl._recovery_until - t
                break
        self.assertIsNotNone(budget)
        self.assertGreater(budget, 0.3)
        self.assertLess(budget, 0.6)
        self.assertAlmostEqual(budget, (1.0 - 0.29 - 0.15) / 1.2, delta=0.06)

    def test_recovery_hold_shorter_before_100m(self):
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        cloud = inverse_mount_points(
            np.vstack((np.array(ring), ground)), self.mount)
        for path, expected in ((0.0, 1.5), (120.0, 9.0)):
            params = core.ControllerParams(
                recovery_enable=True, recovery_hold_time=9.0,
                recovery_hold_time_early=1.5, recovery_stuck_time=1.0,
                sheep_wait_enable=False)
            ctrl = core.ControllerCore(self.mount, params)
            observed = None
            for i in range(8):
                t = 0.5 * i
                ctrl.process(cloud, t, pose=np.array([0.0, 0.0, 0.0]),
                             path_distance=path)
                if ctrl.last_debug.get("rhold") == 1:
                    observed = ctrl._recovery_hold_until - t
                    break
            self.assertIsNotNone(observed)
            self.assertAlmostEqual(observed, expected, delta=0.6)

    def test_full_speed_two_meter_orbit_triggers_yaw_recovery(self):
        pts = np.vstack((
            [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5)),
        ))
        cloud = inverse_mount_points(pts, self.mount)
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_orbit_window=3.0, recovery_orbit_radius=1.3,
            recovery_orbit_yaw_enable=True, recovery_orbit_yaw_window=6.0,
        )
        ctrl = core.ControllerCore(self.mount, params)
        rel_triggered = False
        for i in range(20):
            t = 0.5 * i
            theta = 1.25 * t
            pose = np.array([2.0 * math.sin(theta), 2.0 - 2.0 * math.cos(theta), theta])
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=2.5 * t)
            if ctrl.last_debug.get("rec") == 1 and v < 0.0:
                self.assertAlmostEqual(v, -params.recovery_reverse_speed, delta=1e-6)
                self.assertEqual(ctrl.last_debug.get("roy"), 1)
                rel_triggered = True
                break
        self.assertTrue(rel_triggered)


    def test_three_m_per_s_straight_reduced_in_curves_and_free_sight(self):
        p = core.ControllerParams(max_speed=3.0, max_turn_rate=2.5)
        pts = np.vstack((
            [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5),
                              np.arange(-2.0, 2.1, 0.5)),
        ))
        ctrl = core.ControllerCore(self.mount, p)
        v, w = ctrl.process(inverse_mount_points(pts, self.mount), 1.0)
        self.assertGreater(v, 2.9)
        self.assertLessEqual(v + p.k_outer_wheel * abs(w), 3.0 + 1e-6)
        # Tight left curve R=4.5 m: curvature reduces speed below 3.0 m/s.
        walls = []
        phi = np.arange(0.02, 2.41, 0.12)
        for rad in (4.0, 5.0):
            x = rad * np.sin(phi)
            y = 4.5 - rad * np.cos(phi)
            walls.append(np.column_stack([x, y, np.full_like(x, 1.0)]))
        ground = make_ground_cloud(np.arange(0.5, 8.1, 0.5),
                                   np.arange(-6.0, 6.1, 0.5))
        curve_cloud = np.vstack((np.vstack(walls), ground))
        ctrl_c = core.ControllerCore(self.mount, p)
        vc, wc = ctrl_c.process(
            inverse_mount_points(curve_cloud, self.mount), 1.0)
        self.assertGreater(vc, 2.6)
        self.assertLess(vc, 2.97)
        self.assertGreater(wc, 0.0)
        self.assertLessEqual(vc + p.k_outer_wheel * abs(wc), 3.0 + 1e-6)
        # Free sight window (obstacle ~1.5 m ahead) reduces speed further.
        block = [[1.5, yy, 0.8] for yy in np.arange(-0.55, 0.56, 0.1)]
        pts_b = np.vstack((
            np.array(block),
            [[x, 1.5, 1.0] for x in np.arange(2.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(2.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5),
                              np.arange(-2.0, 2.1, 0.5)),
        ))
        ctrl_b = core.ControllerCore(self.mount, p)
        vb, wb = ctrl_b.process(inverse_mount_points(pts_b, self.mount), 1.0)
        self.assertGreater(vb, 0.1)
        self.assertLess(vb, 1.3)
        self.assertLessEqual(vb + p.k_outer_wheel * abs(wb), 3.0 + 1e-6)


    def test_front_and_rear_blocked_static_scene_attempts_escape(self):
        # Static corridor blocked ahead and close behind: current hold ->
        # abort -> hold loop has no exit (rb=1 every cycle, rec=0). The
        # controller must attempt a bounded escape motion instead.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        cloud = inverse_mount_points(
            np.vstack((np.array(ring), np.array(rear), ground)), self.mount)
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.8, recovery_hold_time_early=0.8,
            recovery_stuck_time=0.8, recovery_reverse_time=1.4,
            recovery_cooldown=0.2, recovery_rear_check=True)
        ctrl = core.ControllerCore(self.mount, params)
        first_motion = None
        motion = None
        for i in range(60):
            t = 0.2 * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=120.0)
            if abs(v) > 0.06 or abs(w) > 0.06:
                first_motion = t
                motion = (v, w)
                break
        self.assertIsNotNone(first_motion, "static front+rear block deadlocked")
        self.assertLessEqual(first_motion, 6.0)
        self.assertIsNotNone(motion)
        self.assertEqual(ctrl.last_debug.get("esc"), 1)

    def test_spin_escape_direction_prefers_freer_side_and_alternates_ties(self):
        # Same static front+rear deadlock as the escape test; a near side
        # wall makes one side tighter. The bounded spin must turn toward the
        # freer side, and in a symmetric (tie) scene successive spins must
        # alternate direction instead of repeating.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.8, recovery_hold_time_early=0.8,
            recovery_stuck_time=0.8, recovery_reverse_time=1.4,
            recovery_cooldown=0.2, recovery_rear_check=True)

        def spins_for(extra):
            pts = ring + rear + extra
            ctrl = core.ControllerCore(self.mount, params)
            cloud = inverse_mount_points(
                np.vstack((np.array(pts), ground)), self.mount)
            spins = []
            prev_esc = False
            for i in range(60):
                t = 0.2 * i
                v, w = ctrl.process(
                    cloud, t, pose=np.array([0.0, 0.0, 0.0]),
                    path_distance=120.0)
                esc = ctrl.last_debug.get("esc") == 1 and abs(w) > 0.06
                if esc and not prev_esc:  # first frame of a spin window
                    spins.append((t, v, w))
                    if len(spins) == 2:
                        break
                prev_esc = esc
            return spins

        # Right side tighter (strip at 0.46 m vs left ring at 0.5 m):
        # freer side is left, first spin must turn left (w > 0).
        right_wall = [[x, -0.35, 0.6] for x in np.arange(0.3, 6.1, 0.5)]
        spins = spins_for(right_wall)
        self.assertGreaterEqual(len(spins), 1)
        _t, v, w = spins[0]
        self.assertEqual(v, 0.0)
        self.assertGreater(w, 0.0)
        # Left side tighter: freer side is right, first spin turns right.
        left_wall = [[x, 0.35, 0.6] for x in np.arange(0.3, 6.1, 0.5)]
        spins = spins_for(left_wall)
        self.assertGreaterEqual(len(spins), 1)
        _t, v, w = spins[0]
        self.assertEqual(v, 0.0)
        self.assertLess(w, 0.0)
        # Symmetric scene: clearance ties, spins alternate in equal magnitude.
        spins = spins_for([])
        self.assertGreaterEqual(len(spins), 2)
        self.assertGreater(spins[0][2], 0.0)
        self.assertLess(spins[1][2], 0.0)
        self.assertAlmostEqual(
            spins[0][2], -spins[1][2], delta=1e-9)
        self.assertAlmostEqual(
            abs(spins[0][2]), params.escape_spin_rate, delta=1e-9)


    def test_escape_spin_gap_cancel_returns_forward_command(self):
        # Static front+rear deadlock starts a bounded spin; when the planner
        # then finds a forward gap this frame, the spin must be cancelled
        # immediately (escx) and the forward command handed back, with the
        # hold/reverse/escape state cleared so driving resumes cleanly.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        blocked = np.vstack((np.array(ring), np.array(rear), ground))
        # Same scene without the forward ring: a traversable corridor.
        open_ = np.vstack((np.array(rear), ground))
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.8, recovery_hold_time_early=0.8,
            recovery_stuck_time=0.8, recovery_reverse_time=1.4,
            recovery_cooldown=0.2, recovery_rear_check=True)
        ctrl = core.ControllerCore(self.mount, params)
        pose = np.array([0.0, 0.0, 0.0])
        blocked_cloud = inverse_mount_points(blocked, self.mount)
        open_cloud = inverse_mount_points(open_, self.mount)
        spinning = False
        cancelled = None
        for i in range(80):
            t = 0.2 * i
            cloud = blocked_cloud if not spinning else open_cloud
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=120.0)
            if ctrl.last_debug.get("esc") == 1 and abs(w) > 0.06:
                spinning = True
            if ctrl.last_debug.get("escx") == 1:
                cancelled = (t, v, w)
                break
        self.assertIsNotNone(cancelled, "planner gap never cancelled the spin")
        _t, v, w = cancelled
        self.assertGreater(v, 0.0, "forward command must be handed back")
        self.assertEqual(ctrl._escape_until, None)
        self.assertEqual(ctrl._escape_omega, 0.0)
        self.assertEqual(ctrl._rb_streak, 0)
        # Follow-up frames: plain corridor driving, no leftover spin/hold.
        for i in range(3):
            t2 = _t + 0.2 * (i + 1)
            v2, w2 = ctrl.process(open_cloud, t2, pose=pose, path_distance=120.0)
            self.assertGreater(v2, 0.0)
            self.assertLessEqual(v2 + self.params.k_outer_wheel * abs(w2),
                                 self.params.max_speed + 1e-6)
            self.assertEqual(ctrl.last_debug.get("esc", 0), 0)
            self.assertEqual(ctrl.last_debug.get("escx", 0), 0)

    def test_spin_escape_sees_rear_sector_obstacles_101_180(self):
        # The old spin-side check (side_distances: 15-100 deg, x > 0.10)
        # ignored obstacles at 101-180 deg. With a 105 deg / 0.4 m obstacle
        # on the left and a 0.5 m wall on the right, the freer sweep side is
        # the right one (right sector min 0.5 m vs left 0.4 m): the bounded
        # spin must turn right. The mirrored scene must spin left.
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.8, recovery_hold_time_early=0.8,
            recovery_stuck_time=0.8, recovery_reverse_time=1.4,
            recovery_cooldown=0.2, recovery_rear_check=True)

        def first_spin(ring_angs, extra):
            pts = rear + extra
            for ang in ring_angs:
                for radius in (0.5, 0.7, 0.85):
                    pts.append([radius * math.cos(ang),
                                radius * math.sin(ang), 0.6])
            ctrl = core.ControllerCore(self.mount, params)
            cloud = inverse_mount_points(
                np.vstack((np.array(pts), ground)), self.mount)
            prev_esc = False
            for i in range(80):
                t = 0.2 * i
                v, w = ctrl.process(
                    cloud, t, pose=np.array([0.0, 0.0, 0.0]),
                    path_distance=120.0)
                esc = ctrl.last_debug.get("esc") == 1 and abs(w) > 0.06
                if esc and not prev_esc:
                    return v, w
                prev_esc = esc
            raise AssertionError("no escape spin observed")

        # 105 deg obstacle 0.4 m out (left rear sector): right sector min is
        # 0.5 m, so the sweep must prefer the right side (w < 0).
        left_rear = [[0.4 * math.cos(math.radians(105)),
                     0.4 * math.sin(math.radians(105)), 0.6]]
        v, w = first_spin(np.linspace(-math.pi / 2, 0.0, 18, endpoint=False),
                         left_rear)
        self.assertEqual(v, 0.0)
        self.assertLess(w, 0.0, "105 deg obstacle must count as left clearance")
        # Mirrored: -105 deg obstacle on the right -> spin left (w > 0).
        right_rear = [[0.4 * math.cos(math.radians(-105)),
                      0.4 * math.sin(math.radians(-105)), 0.6]]
        v, w = first_spin(np.linspace(0.0, math.pi / 2, 18, endpoint=False),
                          right_rear)
        self.assertEqual(v, 0.0)
        self.assertGreater(w, 0.0, "-105 deg obstacle must count as right")

    def test_repeated_escapes_alternate_in_hard_deadlock(self):
        # True hard deadlock: the same static front+rear block with a clearly
        # freer left side. The first escapes chase the freer side, but after
        # escape_max_repeats consecutive spins no orientation wins, so further
        # escapes must alternate direction instead of repeating the identical
        # freer-side spin forever.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        right_wall = [[x, -0.35, 0.6] for x in np.arange(0.3, 6.1, 0.5)]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.4, recovery_hold_time_early=0.4,
            recovery_stuck_time=0.4, recovery_reverse_time=1.4,
            recovery_cooldown=0.1, recovery_rear_check=True,
            escape_spin_time=0.4, escape_after_rb=2,
            escape_max_repeats=3)
        ctrl = core.ControllerCore(self.mount, params)
        cloud = inverse_mount_points(
            np.vstack((np.array(ring + rear + right_wall), ground)),
            self.mount)
        spins = []
        prev_esc = False
        for i in range(80):
            t = 0.2 * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=120.0)
            esc = ctrl.last_debug.get("esc") == 1 and abs(w) > 0.06
            if esc and not prev_esc:
                spins.append((t, v, w))
                if len(spins) == 6:
                    break
            prev_esc = esc
        self.assertEqual(len(spins), 6, "hard deadlock never cycled enough")
        # Escapes 1-3 chase the freer (left) side, then alternate:
        # + + + - + -
        self.assertGreater(spins[0][2], 0.0)
        self.assertGreater(spins[1][2], 0.0)
        self.assertGreater(spins[2][2], 0.0)
        self.assertLess(spins[3][2], 0.0,
                       "escape after the cap must flip direction")
        self.assertGreater(spins[4][2], 0.0)
        self.assertLess(spins[5][2], 0.0)
        for _t, _v, w in spins:
            self.assertAlmostEqual(abs(w), params.escape_spin_rate, delta=1e-9)

    def test_sheep_wait_resets_rb_streak(self):
        # The blocked scene aborts one reverse (rb, streak 1) before a crossing
        # sheep latches the wait early-return. The wait stop is not a
        # front+rear dead end: the streak must be cleared there, otherwise it
        # survives the wait and fires the spin escape one cycle early.
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang), radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        blocked = np.vstack((np.array(ring), np.array(rear), ground))
        xs = np.arange(-0.25, 0.26, 0.1)
        ys = np.arange(-0.5, 0.51, 0.1)
        sheep = np.array([[x + 5.5, y, 0.70] for x in xs for y in ys])
        with_sheep = np.vstack((blocked, sheep))
        blocked_cloud = inverse_mount_points(blocked, self.mount)
        sheep_cloud = inverse_mount_points(with_sheep, self.mount)
        params = core.ControllerParams(
            recovery_enable=True, recovery_hold_time=0.8,
            recovery_hold_time_early=0.8, recovery_stuck_time=0.8,
            recovery_cooldown=0.2, recovery_rear_check=True,
            escape_enable=True, escape_after_rb=2,
            sheep_min_path=0.0, sheep_wait_enable=True,
            sheep_min_hold=0.0, sheep_clear_time=0.6)
        ctrl = core.ControllerCore(self.mount, params)
        pose = np.array([0.0, 0.0, 0.0])
        saw_rb = False
        for i in range(40):
            t = 0.2 * i
            cloud = blocked_cloud if not saw_rb else sheep_cloud
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=100.0)
            if ctrl.last_debug.get("rb") == 1:
                saw_rb = True
            if ctrl.last_debug.get("shw") == 1:
                self.assertLessEqual(ctrl._rb_streak, 0,
                                     "streak must not survive the sheep wait")
                break
        self.assertTrue(saw_rb, "no rear-abort cycle before the sheep latch")
        self.assertEqual(ctrl.last_debug.get("shw"), 1)
        self.assertEqual(v, 0.0)
        self.assertEqual(ctrl._rb_streak, 0)

    def test_orbit_reverse_path_resets_and_accumulates_escape_streak(self):
        # Orbit-stuck detection feeds the same reverse path as the blocked
        # corridor. A rear-checked reverse that actually runs must reset the
        # escape streak (no escape); rear-lidar aborts must accumulate it
        # until the bounded spin fires.
        corridor = np.vstack((
            [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            [[x, -1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)],
            make_ground_cloud(np.arange(0.5, 8.1, 0.5),
                               np.arange(-2.0, 2.1, 0.5)),
        ))
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_orbit_window=3.0, recovery_orbit_radius=1.3,
            recovery_orbit_yaw_enable=True, recovery_orbit_yaw_window=6.0,
            recovery_cooldown=0.5, recovery_reverse_time=1.4,
            recovery_rear_check=True)

        def orbit_pose(t):
            theta = 1.25 * t
            return np.array(
                [2.0 * math.sin(theta), 2.0 - 2.0 * math.cos(theta), theta])

        # (a) Clear rear: reverses complete, streak stays 0, no escape.
        open_cloud = inverse_mount_points(corridor, self.mount)
        ctrl = core.ControllerCore(self.mount, params)
        saw_reverse = False
        for i in range(60):
            t = 0.5 * i
            v, w = ctrl.process(
                open_cloud, t, pose=orbit_pose(t), path_distance=2.5 * t)
            if ctrl.last_debug.get("rec") == 1 and v < 0.0:
                saw_reverse = True
            self.assertNotEqual(
                ctrl.last_debug.get("esc"), 1,
                "completed reverses on the orbit path must not escape")
        self.assertTrue(saw_reverse)
        self.assertEqual(ctrl._rb_streak, 0)
        # (b) Rear blocked: every orbit reverse aborts (rb) and the streak
        # accumulates until the bounded spin escape fires.
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        blocked_cloud = inverse_mount_points(
            np.vstack((corridor, np.array(rear))), self.mount)
        ctrl2 = core.ControllerCore(self.mount, params)
        saw_rb = False
        for i in range(60):
            t = 0.5 * i
            v, w = ctrl2.process(
                blocked_cloud, t, pose=orbit_pose(t), path_distance=2.5 * t)
            if ctrl2.last_debug.get("rb") == 1:
                saw_rb = True
            if ctrl2.last_debug.get("esc") == 1:
                self.assertEqual(v, 0.0)
                self.assertGreater(abs(w), 0.06)
                self.assertGreaterEqual(ctrl2._rb_streak, 2)
                break
        self.assertTrue(saw_rb)
        self.assertEqual(ctrl2.last_debug.get("esc"), 1)


class LocalGroundModelTests(unittest.TestCase):
    """Regression tests for the local 2.5D ground model.

    A single 9 m plane misfits rolling terrain by metres and turns the
    ground itself into a phantom obstacle floor; the per-cell min-z
    envelope (``estimate_local_ground``) must suppress the terrain while
    keeping real low obstacles (post, sheep, maize, bale) at their true
    LOCAL height. The builders are self-contained duplicates of the
    offline diag scenarios (robot frame, 0.35-9 m annulus, seed 20261223).
    """

    SEED = 20261223

    # --- self-contained builders (robot frame) ---------------------------

    @classmethod
    def _rng(cls):
        return np.random.default_rng(cls.SEED)

    @classmethod
    def _ground(cls, f=None, r_min=0.35, r_max=9.0, n_r=48, n_th=260,
                noise=0.004):
        """Annular ground returns radius r_min..r_max, z = f(x, y) or 0."""
        rng = cls._rng()
        rr = np.linspace(r_min, r_max, n_r)
        th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
        r, t = np.meshgrid(rr, th)
        x = r * np.cos(t)
        y = r * np.sin(t)
        z = np.zeros_like(x) if f is None else f(x, y)
        z = z + rng.normal(0.0, noise, size=x.shape)
        return np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    @staticmethod
    def _hill(x, y, cx, cy, amp, s):
        return amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (s * s))

    @staticmethod
    def _rolling(x, y, amp):
        return (
            amp * 0.35 * np.sin(x * 1.1) * np.cos(y * 0.9)
            + amp * 0.25 * np.cos(x + 1.3) * np.sin(1.4 * y + 0.7)
            + amp * 0.30 * np.exp(-((x - 3.0) ** 2 + y ** 2) / 10.0)
            - amp * 0.35 * np.exp(-((x + 4.0) ** 2 + (y - 2.0) ** 2) / 14.0))

    @classmethod
    def _post(cls, cloud, x, y, h, base=0.0, r=0.03, n=48):
        """n disc returns rising 5 cm..h above ``base`` (absolute z)."""
        rng = cls._rng()
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        rad = r * np.sqrt(rng.uniform(0.0, 1.0, n))
        zz = rng.uniform(0.05, h, n) + base
        return np.vstack([
            cloud, np.column_stack([x + rad * np.cos(ang),
                                    y + rad * np.sin(ang), zz])])

    @classmethod
    def _sheep(cls, cloud, ground, cx=2.5, cy=0.0, h0=0.55, h1=0.90,
               xspan=0.6, yspan=0.7, n=500):
        """Shell returns of a crossing body at (cx, cy): heights above the
        local ground surface ``ground(x, y)``, not absolute z."""
        rng = cls._rng()
        u = rng.uniform(-1.0, 1.0, n)
        v = rng.uniform(-1.0, 1.0, n)
        keep = u * u + v * v <= 1.0
        u, v = u[keep], v[keep]
        n = u.size
        rad = np.sqrt(rng.uniform(0.35, 1.0, n))
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        x = cx + 0.5 * xspan * rad * np.cos(ang)
        y = cy + 0.5 * yspan * rad * np.sin(ang)
        z = rng.uniform(h0, h1, n) + ground(x, y)
        return np.vstack([cloud, np.column_stack([x, y, z])])

    @classmethod
    def _band(cls, cloud, ground, x0, x1, y0, y1, h0, h1, n=1200):
        """Dense vertical returns in [x0, x1] x [y0, y1], heights above the
        local ground surface ``ground(x, y)``."""
        rng = cls._rng()
        x = rng.uniform(x0, x1, n)
        y = rng.uniform(y0, y1, n)
        z = rng.uniform(h0, h1, n) + ground(x, y)
        return np.vstack([cloud, np.column_stack([x, y, z])])

    @classmethod
    def _local_stats(cls, cloud):
        """(gnd, h, obs): local model, per-point heights, obstacle (x, y)."""
        gnd = core.estimate_local_ground(cloud)
        if gnd is None:
            return None, None, None
        h = core.local_ground_heights(
            cloud, gnd, core.ControllerParams().local_ground_surface_band)
        x, y = cloud[:, 0], cloud[:, 1]
        d = np.hypot(x, y)
        m = (d >= 0.25) & (d <= 12.0) & (h >= 0.30) & (h <= 3.0)
        obs = np.column_stack([x[m], y[m]])
        return gnd, h, obs

    # --- tests ------------------------------------------------------------

    def test_flat_stays_clean(self):
        cloud = self._ground()
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        self.assertGreaterEqual(gnd["n_support"], 500)
        self.assertLess(float(np.max(np.abs(h))), 0.30)
        self.assertEqual(obs.shape[0], 0)

    def test_misfit_selection_boundary(self):
        # Flat terrain: the per-cell minima agree with the fitted plane, so
        # the selection must keep the (bit-identical) plane path.
        flat = self._ground()
        cf = core.estimate_ground_plane(flat)
        self.assertIsNotNone(cf)
        self.assertLess(
            core.plane_terrain_misfit(flat, cf),
            core.ControllerParams().local_ground_planar_tol)
        # Rolling 4 m terrain: the plane misfits far beyond the tolerance,
        # so the local envelope must take over.
        roll = self._ground(f=lambda x, y: self._rolling(x, y, 4.0))
        cr = core.estimate_ground_plane(roll)
        self.assertIsNotNone(cr)
        self.assertGreater(
            core.plane_terrain_misfit(roll, cr),
            core.ControllerParams().local_ground_planar_tol)

    def test_rolling_4m_terrain_suppressed(self):
        cloud = self._ground(f=lambda x, y: self._rolling(x, y, 4.0))
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        # The plane path flags 60%+ of this worst-case field as phantom
        # obstacles; the local model must reduce that to a single-digit
        # fraction (steep-crest residuals), and what survives must stay low.
        frac = float(np.mean(h >= 0.30))
        self.assertLess(frac, 0.08, "terrain still phantoms: %.1f%%" %
                        (100.0 * frac))
        if obs.shape[0]:
            x, y = cloud[:, 0], cloud[:, 1]
            m = (np.hypot(x, y) >= 0.25) & (h >= 0.30) & (h <= 3.0)
            self.assertLess(float(np.percentile(h[m], 50)), 0.8)

    def test_kuppe_post_detected_on_slope(self):
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        base = float(ground(np.array([3.0]), np.array([0.0]))[0])
        cloud = self._ground(f=ground)
        cloud = self._post(cloud, 3.0, 0.0, 0.5, base=base)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        # terrain away from the post is suppressed
        self.assertLess(float(np.mean(h[:-48] >= 0.30)), 0.05)
        # the post is detected at its true local height (0.05..0.5 m)
        ph = h[-48:]
        self.assertGreaterEqual(int(np.sum(ph >= 0.30)), 8)
        self.assertGreaterEqual(float(np.max(ph)), 0.45)
        self.assertLessEqual(float(np.max(ph)), 0.55)

    def test_senke_1_2m_clean(self):
        cloud = self._ground(
            f=lambda x, y: -self._hill(x, y, 5.0, 0.0, 1.2, 2.5))
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        self.assertLess(float(np.mean(h >= 0.30)), 0.02)

    def test_hilltop_3m_clean(self):
        cloud = self._ground(f=lambda x, y: self._hill(x, y, 0.0, 0.0, 3.0, 2.0))
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        self.assertLess(float(np.mean(h >= 0.30)), 0.02)

    def test_sheep_on_slope_detected(self):
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        cloud = self._ground(f=ground)
        cloud = self._sheep(cloud, ground)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        x, y = cloud[:, 0], cloud[:, 1]
        near = (np.abs(x - 2.5) <= 0.4) & (np.abs(y) <= 0.45) & (h >= 0.30)
        self.assertGreaterEqual(int(np.sum(near)), 100)
        med = float(np.median(h[near]))
        self.assertGreaterEqual(med, 0.55)
        self.assertLessEqual(med, 0.95)

    def test_static_low_clutter_not_sheep_cluster(self):
        # Real 1000 m capture evidence: two fixed-in-world clusters
        # (cx~1.42/1.50, cy~0.40/-0.84, yspan~0.86-1.02 m, 51-56 pts,
        # local heights 0.26-0.55 m) sat ~38 s without moving and without
        # ever triggering shw/shsw; they were low static obstacles/maize
        # fragments that the biased plane lifted to 0.49-0.85 m. With true
        # local heights the crossing-sheep floor stays 0.55 m and these
        # low clutter clusters must not fire a false crossing-sheep wait.
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        cloud = self._ground(f=ground)
        cloud = self._sheep(cloud, ground, cx=1.42, cy=0.40,
                            h0=0.26, h1=0.55, xspan=0.44, yspan=0.86,
                            n=500)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        ctrl = core.ControllerCore(core.LidarMount(),
                                   core.ControllerParams())
        clusters = ctrl._find_sheep_clusters(cloud, None, h)
        self.assertEqual(clusters, [])

    def test_real_sheep_proxy_geometry_detected_on_terrain(self):
        # Sheep model/proxy: 0.55 m wide x 1.0 m long across the lane,
        # body returns 0.34-0.80 m above ground. The upper 0.55-0.80 m band
        # is enough for the crossing-sheep cluster (>=28 pts, 5 cells,
        # aspect >=1.55) when measured against the true local surface; the
        # old plane path misses it on the Kuppe.
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        cloud = self._ground(f=ground)
        cloud = self._sheep(cloud, ground, cx=2.5, cy=0.0,
                            h0=0.34, h1=0.80, xspan=0.55, yspan=1.0,
                            n=500)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        ctrl = core.ControllerCore(core.LidarMount(),
                                   core.ControllerParams())
        clusters = ctrl._find_sheep_clusters(cloud, None, h)
        self.assertGreaterEqual(len(clusters), 1)
        self.assertGreaterEqual(clusters[0]["n"], 150)
        self.assertLessEqual(abs(clusters[0]["cx"] - 2.5), 0.25)
        self.assertLessEqual(abs(clusters[0]["cy"]), 0.25)

    def test_bare_rolling_hills_no_false_sheep_clusters(self):
        # Terrain alone (no crossing body) must not form dense low sheep
        # clusters under the local model, otherwise wait logic stalls hills.
        cloud = self._ground(f=lambda x, y: self._rolling(x, y, 4.0))
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        ctrl = core.ControllerCore(core.LidarMount(),
                                   core.ControllerParams())
        clusters = ctrl._find_sheep_clusters(cloud, None, h)
        self.assertEqual(clusters, [])

    def test_maize_row_on_slope_detected(self):
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        cloud = self._ground(f=ground)
        cloud = self._band(cloud, ground, 2.5, 4.5, -0.4, 0.4, 0.8, 2.3,
                           n=1500)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        x, y = cloud[:, 0], cloud[:, 1]
        near = (x >= 2.4) & (x <= 4.6) & (np.abs(y) <= 0.45) & (h >= 0.30)
        self.assertGreaterEqual(int(np.sum(near)), 500)
        self.assertGreaterEqual(float(np.median(h[near])), 1.2)
        self.assertGreaterEqual(float(np.max(h[near])), 2.0)

    def test_bale_on_slope_top_detected(self):
        ground = lambda x, y: self._hill(x, y, 5.0, 0.0, 1.2, 2.5)
        cloud = self._ground(f=ground)
        cloud = self._band(cloud, ground, 3.1, 4.0, 1.1, 1.9, 0.05, 1.2,
                           n=700)
        gnd, h, obs = self._local_stats(cloud)
        self.assertIsNotNone(gnd)
        x, y = cloud[:, 0], cloud[:, 1]
        near = (x >= 3.0) & (x <= 4.1) & (y >= 1.0) & (y <= 2.0) \
            & (h >= 0.30)
        self.assertGreaterEqual(int(np.sum(near)), 300)
        self.assertGreaterEqual(float(np.max(h[near])), 1.1)

    def test_insufficient_support_falls_back_to_plane(self):
        # Coarse 0.5 m grid: one return per cell, so no cell reaches the
        # support threshold. The local model must refuse and the plane path
        # (bit-identical to pre-local-model behaviour) must keep detecting
        # the post at its true height.
        cloud = make_ground_cloud(
            np.arange(0.5, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        cloud = self._post(cloud, 3.0, 0.0, 0.5)
        self.assertIsNone(core.estimate_local_ground(cloud))
        coeff = core.estimate_ground_plane(cloud)
        self.assertIsNotNone(coeff)
        obs = core.extract_obstacles(cloud, coeff, 12.0, 0.30, 3.0)
        self.assertGreaterEqual(obs.shape[0], 8)

    def test_nan_and_empty_rows_reject_or_mask(self):
        self.assertIsNone(core.estimate_local_ground(np.empty((0, 3))))
        nan_cloud = np.full((60, 3), np.nan)
        self.assertIsNone(core.estimate_local_ground(nan_cloud))
        # NaN rows must be masked, not poison the model: heights are finite
        # everywhere and the clean flat ground stays clean.
        mixed = np.vstack([self._ground(), np.full((37, 3), np.nan)])
        gnd, h, obs = self._local_stats(mixed)
        self.assertIsNotNone(gnd)
        self.assertTrue(np.isfinite(h).all())
        self.assertLess(float(np.max(np.abs(h))), 0.30)
        self.assertEqual(obs.shape[0], 0)

    def test_process_uses_local_model_on_rolling_terrain(self):
        # Full controller path on rolling terrain:
        # (a) even on the extreme 4 m field the local model is active
        #     (last_debug["lgs"] > 0) and floods far less of the frame with
        #     phantom returns than the plane path;
        # (b) on the 2 m field (borderline, real-track-like) the local model
        #     unblocks driving that the plane path stops dead on.
        mount = core.LidarMount()
        params = core.ControllerParams()
        lidar4 = inverse_mount_points(
            self._ground(f=lambda x, y: self._rolling(x, y, 4.0)), mount)
        ctrl4 = core.ControllerCore(mount, params)
        ctrl4.process(lidar4, 0.0, path_distance=50.0)
        self.assertGreater(ctrl4.last_debug.get("lgs", 0), 0,
                          "local model must be active on rolling terrain")
        plane4 = core.ControllerCore(
            mount, core.ControllerParams(local_ground_enable=False))
        plane4.process(lidar4, 0.0, path_distance=50.0)
        self.assertGreaterEqual(plane4.last_debug.get("n", 0), 2000,
                                "plane path must flood the frame")
        self.assertLess(ctrl4.last_debug.get("n", 10 ** 9),
                        0.2 * plane4.last_debug.get("n", 1))

        lidar2 = inverse_mount_points(
            self._ground(f=lambda x, y: self._rolling(x, y, 2.0)), mount)
        ctrl2 = core.ControllerCore(mount, params)
        v, w = ctrl2.process(lidar2, 0.0, path_distance=50.0)
        self.assertGreater(ctrl2.last_debug.get("lgs", 0), 0)
        self.assertGreater(v, 0.0, "terrain phantoms must not block driving")
        self.assertTrue(np.isfinite(w))
        plane2 = core.ControllerCore(
            mount, core.ControllerParams(local_ground_enable=False))
        v_p, _ = plane2.process(lidar2, 0.0, path_distance=50.0)
        self.assertEqual(v_p, 0.0,
                         "plane path must still stop on the same field")


class LocalGroundObjectBottomTests(unittest.TestCase):
    """Regression tests for the object-underside guard of the local 2.5D
    ground model (port of correction 174cc50 onto the behavior structure).

    A crossing body (sheep 0.34-0.80 m, hay bale, maize wall) occludes the
    ground under it: in the cells its footprint covers, the lowest lidar
    return is the OBJECT UNDERSIDE, ~0.34 m above the true ground, not the
    ground.  While such a cell is trusted as its ground reference, the
    surface band swallows the object's own returns as terrain (the body
    drops out of the 0.30 m obstacle band and of the 0.55 m sheep band,
    round-1 run_07 collision) and the fill lifts the envelope under
    multi-cell objects.  The guard must flag exactly the footprint cells
    (``gnd["ground_ok"]`` false) and report their returns at the true
    local height, while terrain suppression and the insufficient-support
    plane fallback stay unchanged.

    Self-contained builders (robot frame, 0.35-9 m annulus, seed
    20261224), analogous to ``LocalGroundModelTests``.
    """

    SEED = 20261224
    # The 2x2-cell block (0.5 m cells) the body sits on, plus the shell
    # geometry: flat underside 0.35 m, top 0.80 m above the flat ground.
    PATCH_X = (2.0, 3.0)
    PATCH_Y = (-0.5, 0.5)
    BODY_X = (2.05, 2.95)
    BODY_Y = (-0.44, 0.44)
    BODY_Z = (0.35, 0.80)
    N_BODY = 600

    @classmethod
    def _rng(cls):
        return np.random.default_rng(cls.SEED)

    @classmethod
    def _cloud(cls):
        """Flat annulus ground with the 2x2-cell block occluded (no ground
        returns under the body) + the body shell on it.  The body points
        are the last N_BODY rows of the stack."""
        rng = cls._rng()
        rr = np.linspace(0.35, 9.0, 48)
        th = np.linspace(0.0, 2.0 * np.pi, 260, endpoint=False)
        r, t = np.meshgrid(rr, th)
        x = r * np.cos(t)
        y = r * np.sin(t)
        z = rng.normal(0.0, 0.004, size=x.shape)
        g = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        keep = ~((g[:, 0] >= cls.PATCH_X[0]) & (g[:, 0] < cls.PATCH_X[1])
                 & (g[:, 1] >= cls.PATCH_Y[0]) & (g[:, 1] < cls.PATCH_Y[1]))
        g = g[keep]
        n = cls.N_BODY
        xb = rng.uniform(cls.BODY_X[0], cls.BODY_X[1], n)
        yb = rng.uniform(cls.BODY_Y[0], cls.BODY_Y[1], n)
        zb = rng.uniform(cls.BODY_Z[0], cls.BODY_Z[1], n)
        return np.vstack([g, np.column_stack([xb, yb, zb])])

    @staticmethod
    def _cells(gnd, x, y):
        """Grid indices (iy, ix) of the points for the model of ``gnd``."""
        ix = np.clip(((x - gnd["x0"]) / gnd["cell"]).astype(np.int64),
                      0, gnd["nx"] - 1)
        iy = np.clip(((y - gnd["y0"]) / gnd["cell"]).astype(np.int64),
                      0, gnd["ny"] - 1)
        return iy, ix

    def test_underside_cells_flagged_and_body_kept_at_true_height(self):
        cloud = self._cloud()
        gnd = core.estimate_local_ground(cloud)
        self.assertIsNotNone(gnd)
        h = core.local_ground_heights(
            cloud, gnd, core.ControllerParams().local_ground_surface_band)
        n = self.N_BODY
        # (a) The body's own returns keep their true local height (flat
        # ground: z itself).  Pre-guard, the underside cells were trusted
        # and ~two-thirds of the body points were reported at 0..0.30 m
        # above the underside (swallowed by the surface band).
        hb = h[-n:]
        frac = float(np.mean(hb >= 0.30))
        self.assertGreaterEqual(
            frac, 0.95,
            "body returns suppressed into the surface band: %.1f%% above "
            "the 0.30 m band" % (100.0 * frac))
        self.assertGreaterEqual(float(np.min(hb)), 0.32)
        self.assertLessEqual(float(np.max(hb)), 0.85)
        # (b) The guard exposes the trusted cells; exactly the body's
        # footprint cells are untrusted (flagged) -- no more, no less.
        self.assertIn("ground_ok", gnd)
        ok = gnd["ground_ok"]
        body = cloud[-n:]
        iy, ix = self._cells(gnd, body[:, 0], body[:, 1])
        cells = set(map(tuple, zip(iy.tolist(), ix.tolist())))
        self.assertEqual(len(cells), 4, "body must span exactly 2x2 cells")
        sup = (gnd["cnt"] >= gnd["min_pts"]) & np.isfinite(gnd["gmin"])
        flagged = set(map(tuple, np.argwhere(sup & ~ok)))
        self.assertEqual(flagged, cells)
        self.assertTrue((~ok[iy, ix]).all(),
                        "every footprint cell must be untrusted")
        # (c) Terrain suppression is unchanged: the open ground stays
        # clean (suppressed as surface, no phantom obstacles).
        self.assertLess(float(np.mean(h[:-n] >= 0.30)), 0.01)

    def test_process_keeps_underside_body_in_obstacle_band(self):
        # Full controller path with the local model forced active
        # (planar_tol=0.0): the body on the underside patch must stay in
        # the obstacle band; with the guard disabled
        # (object_bottom_tol=0.0) it is swallowed again.  Pins the
        # ControllerCore.process wiring of local_ground_object_bottom_tol.
        cloud = self._cloud()
        mount = core.LidarMount()
        lidar = inverse_mount_points(cloud, mount)
        c_on = core.ControllerCore(
            mount, core.ControllerParams(local_ground_planar_tol=0.0))
        c_on.process(lidar, 0.0, path_distance=50.0)
        c_off = core.ControllerCore(
            mount, core.ControllerParams(
                local_ground_planar_tol=0.0,
                local_ground_object_bottom_tol=0.0))
        c_off.process(lidar, 0.0, path_distance=50.0)
        # precondition: the local 2.5D model is active on both paths
        self.assertGreater(c_on.last_debug.get("lgs", 0), 0)
        self.assertGreater(c_off.last_debug.get("lgs", 0), 0)
        n_on = int(c_on.last_debug.get("n", 0))
        n_off = int(c_off.last_debug.get("n", 0))
        self.assertGreaterEqual(n_on, 550,
                                "body must stay in the obstacle band")
        self.assertLess(n_off, 0.5 * n_on,
                        "guard off: the lower body must be swallowed "
                        "again (n_off=%d, n_on=%d)" % (n_off, n_on))


if __name__ == "__main__":
    unittest.main()
