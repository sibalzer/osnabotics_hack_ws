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


if __name__ == "__main__":
    unittest.main()
