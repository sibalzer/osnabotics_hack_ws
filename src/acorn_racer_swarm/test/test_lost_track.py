#!/usr/bin/env python3
"""Lost-track ("Strecke verlassen") TDD regression tests for the ACORN racer.

The failure pinned down here: the corridor planner treats *open space* as
free travel, so a robot that leaves the maize-row corridor (corner cut,
yaw drift at a stall, orbit escape) cruises the open field at full speed
for minutes -- the dev logs show 145-500 m of straight ``cmd=(3.00, 0.00)``
with ``n~9-13, L=R=12.0, free=10.0`` (counted over all older runs by
``test/analyze_open_field_logs.py``: 2/65 affected runs, 7 state-S
segments, plus long n=0 tails in the same two runs).

Desired behaviour (to be implemented in ``scripts/lost_track.py`` and wired
into ``ControllerCore.process``):

* DETECTION  : both side sectors empty (L=R=max_range) AND a sparse cloud
               (``n < lost_n_max``), sustained for ``lost_time_s`` while the
               planner still commands forward motion, after bilateral row
               evidence was seen (or, if rows were never seen at all, after
               a sustained heading deviation from the remembered initial
               track direction).
* REACTION   : the full-speed field cruise is broken; the robot backs up
               toward the last pose with bilateral row evidence (own
               odometry only), realigns to the remembered corridor heading,
               waits for the rows to reappear, and only then hands the
               planner back -- capped at ``lost_cap_speed`` for a bounded
               window (gap gate) so it cannot immediately re-cut the same
               corner at full speed.
* PREVENTION : the remembered corridor direction survives the excursion
               (the robot realigns to it, not to its own drifted heading)
               and a full controller reset clears the memory.

Every threshold is generic (no coordinates, seeds or track files anywhere
in the controller). All reaction stages are time-bounded, so no
configuration can deadlock the robot (bounded holds, then fail open).

Direct run:  python test/test_lost_track.py
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import core  # noqa: E402

DT = 0.1  # frame period used for the synthetic odometry integration

# Monitor state codes (see scripts/lost_track.py LostTrackMonitor):
STATE_RETURN = 1
STATE_REALIGN = 2
STATE_REACQUIRE = 3
STATE_GATED = 4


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


def corridor_cloud(mount, half_width=1.5):
    """Symmetric maize-row corridor: two plant rows plus dense ground.

    The rows sit in the 15..100 deg side sectors (so both side minima are
    small) and the ground grid gives the plane fit solid support.
    """
    pts = []
    for x in np.arange(1.0, 8.0, 0.5):
        pts.append([x, half_width, 1.0])
        pts.append([x, -half_width, 1.0])
    ground = make_ground_cloud(
        np.arange(0.5, 8.1, 0.5),
        np.arange(-half_width - 0.5, half_width + 0.6, 0.5),
    )
    return inverse_mount_points(
        np.vstack((np.array(pts), ground)), mount)


def single_row_cloud(mount):
    """Only the left row present (row gap on the right side)."""
    pts = [[x, 1.5, 1.0] for x in np.arange(1.0, 8.0, 0.5)]
    ground = make_ground_cloud(
        np.arange(0.5, 8.1, 0.5), np.arange(-2.5, 2.1, 0.5))
    return inverse_mount_points(
        np.vstack((np.array(pts), ground)), mount)


def field_cloud(mount, n_speckle=12):
    """Open field: dense ground plus sparse speckle just inside max_range.

    The speckle lives in the forward band (|angle| < 15 deg) so both side
    sectors stay empty (L=R=max_range) while ``n`` is small -- exactly the
    signature seen in the failing logs (n~9-13, L=R=12.0, free=10.0).
    """
    ground = make_ground_cloud(
        np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25))
    rng = np.random.default_rng(7)
    xs = rng.uniform(10.4, 11.6, n_speckle)
    ys = rng.uniform(-0.3, 0.3, n_speckle)
    zs = rng.uniform(0.45, 0.65, n_speckle)
    return inverse_mount_points(
        np.vstack((ground, np.column_stack((xs, ys, zs)))), mount)


def hay_bale_cloud(mount, n_speckle=12):
    """Open field plus a hay bale (dense cluster) ahead: keeps n >= lost_n_max."""
    ground = make_ground_cloud(
        np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25))
    rng = np.random.default_rng(7)
    xs = rng.uniform(10.4, 11.6, n_speckle)
    ys = rng.uniform(-0.3, 0.3, n_speckle)
    zs = rng.uniform(0.45, 0.65, n_speckle)
    bale = []
    for bx in np.arange(3.4, 4.61, 0.2):
        for by in np.arange(-0.45, 0.46, 0.3):
            for bz in np.arange(0.35, 0.96, 0.2):
                bale.append([bx, by, bz])
    return inverse_mount_points(
        np.vstack((ground, np.column_stack((xs, ys, zs)), np.array(bale))),
        mount)


def sheep_field_cloud(mount, n_speckle=12):
    """Open field plus a standing sheep proxy at 5.5 m (dense body cluster)."""
    ground = make_ground_cloud(
        np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25))
    rng = np.random.default_rng(7)
    xs = rng.uniform(10.4, 11.6, n_speckle)
    ys = rng.uniform(-0.3, 0.3, n_speckle)
    zs = rng.uniform(0.45, 0.65, n_speckle)
    bx, by = np.arange(-0.25, 0.26, 0.1), np.arange(-0.5, 0.51, 0.1)
    sheep = np.array([[x + 5.5, y, 0.70] for x in bx for y in by])
    return inverse_mount_points(
        np.vstack((ground, np.column_stack((xs, ys, zs)), sheep)), mount)


def run_seq(ctrl, cloud, n, pose0=None, t0=0.0, path0=0.0):
    """Feed exactly ``n`` frames of ``cloud``.

    Returns ``(frame_log, t_end, path_end)``; the frame log is
    ``[(t, v, w, debug_copy, pose_copy), ...]`` and the odometry pose is
    integrated in place from the commanded velocity, so the pose of frame
    ``i + 1`` reflects the command of frame ``i``. The clock starts at
    ``t0`` so consecutive runs chain on one continuous time base.
    """
    if pose0 is None:
        pose0 = np.zeros(3)
    out = []
    t = t0
    path = path0
    for _ in range(n):
        v, w = ctrl.process(cloud, t, pose=pose0, path_distance=path)
        out.append((t, v, w, dict(ctrl.last_debug), pose0.copy()))
        yaw = pose0[2]
        pose0[0] += math.cos(yaw) * v * DT
        pose0[1] += math.sin(yaw) * v * DT
        pose0[2] = yaw + w * DT
        path += abs(v) * DT
        t += DT
    return out, t, path


def run_seq_until(ctrl, cloud, n_max, state_code, pose0=None,
                  t0=0.0, path0=0.0):
    """Feed frames of ``cloud`` until the monitor reaches ``state_code``.

    Returns ``(frame_log, t_end, path_end)`` like :func:`run_seq`.
    """
    if pose0 is None:
        pose0 = np.zeros(3)
    out = []
    t = t0
    path = path0
    for _ in range(n_max):
        v, w = ctrl.process(cloud, t, pose=pose0, path_distance=path)
        dbg = dict(ctrl.last_debug)
        out.append((t, v, w, dbg, pose0.copy()))
        yaw = pose0[2]
        pose0[0] += math.cos(yaw) * v * DT
        pose0[1] += math.sin(yaw) * v * DT
        pose0[2] = yaw + w * DT
        path += abs(v) * DT
        t += DT
        if dbg.get("lt", 0) == state_code:
            break
    return out, t, path


class LostTrackDetectionTests(unittest.TestCase):
    """The core regression: open-field cruise (L=R=12.0, n~9-13) must stop."""

    def setUp(self):
        self.mount = core.LidarMount()
        self.params = core.ControllerParams()
        self.ctrl = core.ControllerCore(self.mount, self.params)

    def _drive_corridor_then_field(self, field, n_field):
        pose = np.zeros(3)
        corridor = corridor_cloud(self.mount)
        t = 0.0
        path = 0.0
        log = []
        for i in range(20 + n_field):
            cloud = corridor if i < 20 else field
            v, w = self.ctrl.process(cloud, t, pose=pose, path_distance=path)
            log.append((t, v, w, dict(self.ctrl.last_debug), pose.copy()))
            yaw = pose[2]
            pose[0] += math.cos(yaw) * v * DT
            pose[1] += math.sin(yaw) * v * DT
            pose[2] = yaw + w * DT
            path += abs(v) * DT
            t += DT
        return log

    def _assert_cruise_broken(self, log, field_start_idx=20):
        field_start = log[field_start_idx][0]
        lost_seen = any(
            d.get("lt", 0) >= STATE_RETURN
            for (_, _, _, d, _) in log[field_start_idx:])
        reversed_at = None
        for (t, v, _, _, _) in log[field_start_idx:]:
            if v < 0.0:
                reversed_at = t
                break
        cruise_run = 0
        max_cruise_run = 0
        for (t, v, _, d, _) in log[field_start_idx:]:
            if v > 2.0:
                cruise_run += 1
                max_cruise_run = max(max_cruise_run, cruise_run)
            else:
                cruise_run = 0
        self.assertTrue(
            lost_seen,
            "lost-track state must be declared after 2 s of open field")
        self.assertIsNotNone(
            reversed_at,
            "robot must back up instead of cruising the open field")
        self.assertLessEqual(
            reversed_at - field_start, 5.0,
            "reverse must start within 5 s of the excursion")
        self.assertLessEqual(
            max_cruise_run * DT, 2.5,
            "the full-speed field cruise must be bounded by the detection")

    def test_open_field_cruise_is_broken(self):
        # 2 s in the corridor (bilateral rows), then open field.
        log = self._drive_corridor_then_field(field_cloud(self.mount), 50)
        self._assert_cruise_broken(log)

    def test_empty_obstacle_cruise_is_broken(self):
        # The n=0 variant (zero-obstacle branch): ground-only cloud.
        field = inverse_mount_points(
            make_ground_cloud(
                np.arange(0.5, 8.1, 0.25), np.arange(-4.0, 4.1, 0.25)),
            self.mount)
        log = self._drive_corridor_then_field(field, 50)
        self._assert_cruise_broken(log)

    def test_monitor_exposes_lost_track_state(self):
        log = self._drive_corridor_then_field(field_cloud(self.mount), 30)
        last_dbg = log[-1][3]
        self.assertIn("lt", last_dbg, "monitor state must be visible in debug")
        self.assertGreaterEqual(last_dbg["lt"], STATE_RETURN)


class LostTrackFalseAlarmTests(unittest.TestCase):
    """Scenes that must NOT trigger the lost-track reaction."""

    def setUp(self):
        self.mount = core.LidarMount()
        self.params = core.ControllerParams()
        self.ctrl = core.ControllerCore(self.mount, self.params)

    def _stream(self, clouds, pose0=None):
        if pose0 is None:
            pose0 = np.zeros(3)
        log = []
        t = 0.0
        path = 0.0
        for cloud in clouds:
            v, w = self.ctrl.process(cloud, t, pose=pose0, path_distance=path)
            log.append((t, v, w, dict(self.ctrl.last_debug), pose0.copy()))
            yaw = pose0[2]
            pose0[0] += math.cos(yaw) * v * DT
            pose0[1] += math.sin(yaw) * v * DT
            pose0[2] = yaw + w * DT
            path += abs(v) * DT
            t += DT
        return log, pose0

    def test_short_blindness_does_not_trigger(self):
        # A sub-2 s stretch without rows (short lidar blindness / hill top)
        # must not be a lost-track event.
        corridor = corridor_cloud(self.mount)
        field = field_cloud(self.mount)
        log, _ = self._stream(
            [corridor] * 20 + [field] * 15 + [corridor] * 10)
        self.assertFalse(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "a 1.5 s row-less gap is below the sustained threshold")
        self.assertGreater(log[-1][1], 1.0,
                            "normal corridor driving must resume")

    def test_dense_terrain_field_does_not_trigger(self):
        # Hilly ground keeps returning terrain points (n >= lost_n_max):
        # "both sides empty" with a DENSE cloud is terrain, not open field.
        corridor = corridor_cloud(self.mount)
        dense = field_cloud(self.mount, n_speckle=60)
        log, _ = self._stream(
            [corridor] * 20 + [dense] * 35 + [corridor] * 10)
        self.assertFalse(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "a dense cloud in row-less space must not declare lost-track")
        self.assertGreater(log[-1][1], 1.0)

    def test_one_sided_row_does_not_trigger(self):
        # A gap in one row (only the left wall visible) is a row gap, not an
        # excursion: the corridor stays traversable and no reaction must fire.
        log, _ = self._stream([single_row_cloud(self.mount)] * 35)
        self.assertFalse(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "one side empty (L<max, R=max) is not the lost-track signature")
        self.assertGreater(log[-1][1], 0.5)

    def test_hay_bale_in_field_does_not_trigger(self):
        # A bale ahead is a dense cluster (n >= lost_n_max): the forward
        # planner slows/stops for it, but the lost-track detector stays out.
        corridor = corridor_cloud(self.mount)
        bale = hay_bale_cloud(self.mount)
        log, _ = self._stream(
            [corridor] * 20 + [bale] * 35 + [corridor] * 10)
        self.assertFalse(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "hay-bale clutter must not declare lost-track")

    def test_sheep_in_field_does_not_trigger(self):
        params = core.ControllerParams(sheep_wait_enable=False)
        self.ctrl = core.ControllerCore(self.mount, params)
        corridor = corridor_cloud(self.mount)
        sheep = sheep_field_cloud(self.mount)
        log, _ = self._stream(
            [corridor] * 20 + [sheep] * 35 + [corridor] * 10)
        self.assertFalse(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "a standing sheep must not declare lost-track")

    def test_wide_track_still_detected(self):
        # Positive control: on a 1.8 m wide track the detection must still
        # fire for a genuine open-field excursion (rows at +/-0.9 m).
        corridor = corridor_cloud(self.mount, half_width=0.9)
        field = field_cloud(self.mount)
        log, _ = self._stream([corridor] * 20 + [field] * 30)
        self.assertTrue(
            any(d.get("lt", 0) >= STATE_RETURN for (_, _, _, d, _) in log),
            "detection must work on a 1.8 m wide track too")


class LostTrackReactionTests(unittest.TestCase):
    """Back up to the last bilateral pose; gap-gate the replan."""

    def setUp(self):
        self.mount = core.LidarMount()
        self.params = core.ControllerParams()
        self.ctrl = core.ControllerCore(self.mount, self.params)

    def drive_to_gated(self, half_width=1.5):
        """Corridor -> field -> RETURN -> REALIGN -> REACQUIRE -> GATED.

        Returns ``(ctrl, log, pose0, corridor, field, t_end, path_end)`` on
        one continuous clock (the corridor prefix and the field run chain).
        """
        pose0 = np.zeros(3)
        corridor = corridor_cloud(self.mount, half_width)
        field = field_cloud(self.mount)
        _, t1, path1 = run_seq(self.ctrl, corridor, 20, pose0)
        log, t2, path2 = run_seq_until(
            self.ctrl, field, 200, STATE_GATED, pose0, t1, path1)
        return self.ctrl, log, pose0, corridor, field, t2, path2

    def test_return_goes_to_last_bilateral_pose(self):
        ctrl, log, _, _, _, t2, path2 = self.drive_to_gated()
        self.assertLess(len(log), 200)
        # Every RETURN frame is a clean reverse at the configured speed.
        ret = [(t, v, w) for (t, v, w, d, _) in log
               if d.get("lt", 0) == STATE_RETURN]
        self.assertGreater(len(ret), 5)
        for (t, v, w) in ret:
            self.assertAlmostEqual(
                v, -self.params.lost_return_speed, delta=1e-6)
            self.assertEqual(w, 0.0)
        # The last reverse frame ends at the remembered rows pose (within the
        # tolerance plus one integrated odometry step).
        mon = ctrl._lost_track
        i_last = max(i for i, (t, v, w, d, _) in enumerate(log)
                     if d.get("lt", 0) == STATE_RETURN)
        t_last, v_last, w_last, d_last, p_last = log[i_last]
        self.assertEqual(d_last.get("lt", 0), STATE_RETURN)
        self.assertLessEqual(
            math.hypot(p_last[0] - mon.target[0],
                       p_last[1] - mon.target[1]),
            self.params.lost_return_tol_m + 0.12 + 1e-6,
            "the return must stop AT the last bilateral-row pose")
        # The REALIGN transition frame is a clean stop, not a full-speed blip.
        t_r, v_r, w_r, d_r, p_r = log[i_last + 1]
        self.assertEqual(d_r.get("lt", 0), STATE_REALIGN)
        self.assertEqual(v_r, 0.0)

    def test_gate_caps_speed_then_full_speed(self):
        # After reacquire, the planner runs capped for the bounded gate
        # window, then full corridor speed is restored (no permanent cap).
        ctrl, log, pose0, corridor, field, t2, path2 = self.drive_to_gated()
        log2 = run_seq(ctrl, corridor, 150, pose0, t2, path2)[0]
        gated = [(t, v, w) for (t, v, w, d, _) in log2
                 if d.get("lt", 0) == STATE_GATED]
        self.assertGreater(len(gated), 10)
        for (t, v, w) in gated:
            self.assertGreater(v, 0.0)
            self.assertLessEqual(v, self.params.lost_cap_speed + 1e-6,
                                 "gap gate must cap the replan speed")
        self.assertTrue(
            any(d.get("lt", 0) == 0 for (_, _, _, d, _) in log2),
            "the gate window must expire back to IDLE (bounded)")
        v_end = log2[-1][1]
        self.assertEqual(log2[-1][3].get("lt", 0), 0)
        self.assertGreater(v_end, self.params.max_speed * 0.8,
                           "full speed must be restored after the window")

    def test_gate_blocks_immediate_reentry(self):
        # Immediately after reacquire the robot must not be able to re-cut
        # the same corner at full speed: forward into row-less space is
        # held, and the reaction resumes (bounded, no deadlock).
        ctrl, log, pose0, corridor, field, t2, path2 = self.drive_to_gated()
        log2 = run_seq(ctrl, field, 60, pose0, t2, path2)[0]
        t0, v0, w0, d0, p0 = log2[0]
        self.assertEqual(d0.get("lt", 0), STATE_GATED)
        self.assertEqual(v0, 0.0,
                         "the gap gate must hold forward re-entry")
        rev = [i for i, (t, v, w, d, _) in enumerate(log2) if v < 0.0]
        self.assertTrue(rev, "the reaction must resume after the gate hold")
        self.assertLess(rev[0] * DT, 5.0,
                        "the hold is bounded; no deadlock in open field")


class LostTrackPreventionTests(unittest.TestCase):
    """Remembered track direction; reset clears the memory."""

    def setUp(self):
        self.mount = core.LidarMount()
        self.params = core.ControllerParams()
        self.ctrl = core.ControllerCore(self.mount, self.params)

    def test_realign_uses_remembered_corridor_direction(self):
        # Corridor heading drifts gently to ~0.285 rad; the excursion then
        # adds a hard drift to ~1.2 rad (the run_04 yaw-drift signature).
        # The return target must keep the CORRIDOR direction, and REALIGN
        # must turn back toward it (not straighten the drifted heading).
        ctrl = self.ctrl
        corridor = corridor_cloud(self.mount)
        field = field_cloud(self.mount)
        pose = np.zeros(3)
        log = []
        t = 0.0
        for i in range(100):
            if i < 20:
                cloud = corridor
                pose[2] = 0.15 * t
            else:
                cloud = field
                pose[2] = 0.3 + min(0.9, 0.09 * (i - 20))
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=3.0 * t)
            log.append((t, v, w, dict(ctrl.last_debug), pose.copy()))
            yaw = pose[2]
            pose[0] += math.cos(yaw) * v * DT
            pose[1] += math.sin(yaw) * v * DT
            pose[2] = yaw + w * DT
            t += DT
            dbg = dict(ctrl.last_debug)
            if dbg.get("lt", 0) == STATE_REALIGN and w < -1.0:
                break
        self.assertLess(len(log), 100, "must reach the realign turn")
        mon = ctrl._lost_track
        self.assertAlmostEqual(
            mon.target[2], 0.15 * 1.9, delta=0.02,
            msg="the target yaw is the remembered corridor direction")
        self.assertGreater(mon.target[2], 0.2,
                           "... not the spawn heading (0) or the drift (1.2)")
        (t, v, w, d, p) = log[-1]
        self.assertEqual(d.get("lt", 0), STATE_REALIGN)
        self.assertEqual(v, 0.0)
        self.assertLess(w, -1.0,
                        "REALIGN must turn back toward the remembered yaw")

    def test_spawn_field_drift_triggers(self):
        # No bilateral rows ever seen (degenerate spawn in open ground): the
        # detector falls back to the remembered initial track direction and
        # reacts only to a sustained heading deviation from it.
        ctrl = self.ctrl
        field = field_cloud(self.mount)
        pose = np.zeros(3)
        t = 0.0
        triggered_at = None
        for i in range(50):
            pose[2] = 0.0 if i < 20 else 0.6 * (i - 20) * DT
            v, w = ctrl.process(field, t, pose=pose, path_distance=3.0 * t)
            if triggered_at is None and dict(
                    ctrl.last_debug).get("lt", 0) >= STATE_RETURN:
                triggered_at = t
            yaw = pose[2]
            pose[0] += math.cos(yaw) * v * DT
            pose[1] += math.sin(yaw) * v * DT
            pose[2] = yaw + w * DT
            t += DT
        self.assertIsNotNone(
            triggered_at,
            "a sustained drift from the initial track direction must trigger")
        self.assertLessEqual(triggered_at, 4.0)
        mon = ctrl._lost_track
        self.assertAlmostEqual(
            mon.target[2], 0.0, delta=0.05,
            msg="the realign target is the remembered initial direction")

    def test_spawn_field_no_drift_no_trigger(self):
        # Without rows ever seen AND without a heading deviation there is no
        # evidence of an excursion: the detector stays silent (conservative).
        ctrl = self.ctrl
        field = field_cloud(self.mount)
        pose = np.zeros(3)
        t = 0.0
        for i in range(40):
            v, w = ctrl.process(field, t, pose=pose, path_distance=3.0 * t)
            self.assertLess(dict(ctrl.last_debug).get("lt", 0), STATE_RETURN)
            yaw = pose[2]
            pose[0] += math.cos(yaw) * v * DT
            pose[1] += math.sin(yaw) * v * DT
            pose[2] = yaw + w * DT
            t += DT
        self.assertEqual(v, self.params.max_speed)

    def test_reset_clears_memory(self):
        ctrl = core.ControllerCore(self.mount, self.params)
        pose0 = np.zeros(3)
        corridor = corridor_cloud(self.mount)
        field = field_cloud(self.mount)
        _, t1, path1 = run_seq(ctrl, corridor, 20, pose0)
        run_seq_until(ctrl, field, 200, STATE_GATED, pose0, t1, path1)
        mon = ctrl._lost_track
        self.assertGreaterEqual(mon.lost_count, 1)
        self.assertIsNotNone(mon.rows_pose)
        ctrl.reset()
        self.assertEqual(mon.state, 0)
        self.assertIsNone(mon.rows_pose)
        self.assertIsNone(mon.init_yaw)
        self.assertEqual(mon.lost_count, 0)


class LostTrackMonitorDirectTests(unittest.TestCase):
    """Unit-level state machine checks (module must exist and behave)."""

    def test_state_transitions_direct(self):
        import lost_track
        m = lost_track.LostTrackMonitor()
        p = core.ControllerParams()
        IDLE = lost_track.LostTrackMonitor.IDLE
        # Corridor frame: bilateral row evidence is remembered.
        m.update(0.0, 30, 1.5, 1.5, (0.0, 0.0, 0.0), 3.0, p)
        self.assertEqual(m.state, IDLE)
        self.assertEqual(m.rows_pose, (0.0, 0.0, 0.0))
        # 3 s of open field while driving forward: lost-track declared.
        for i in range(30):
            m.update(0.1 * (i + 1), 12, 12.0, 12.0,
                      (3.0 * (i + 1), 0.0, 0.0), 3.0, p)
        self.assertEqual(m.state, lost_track.LostTrackMonitor.RETURN)
        self.assertEqual(m.target, (0.0, 0.0, 0.0))
        # Back up toward the remembered pose ...
        c = m.cmd(3.1, (0.5, 0.0, 0.0), (3.0, 0.0), p)
        self.assertEqual(c, (-p.lost_return_speed, 0.0))
        # ... and stop once inside the return tolerance.
        c = m.cmd(3.2, (0.29, 0.0, 0.0), (3.0, 0.0), p)
        self.assertEqual(m.state, lost_track.LostTrackMonitor.REALIGN)
        self.assertEqual(c, (0.0, 0.0))
        # Already aligned with the remembered yaw: go to reacquire.
        c = m.cmd(3.3, (0.0, 0.0, 0.0), (3.0, 0.0), p)
        self.assertEqual(m.state, lost_track.LostTrackMonitor.REACQUIRE)
        self.assertEqual(c, (0.0, 0.0))
        # Rows still gone: hold still (no field cruise).
        m.update(3.4, 12, 12.0, 12.0, (0.0, 0.0, 0.0), 0.0, p)
        self.assertEqual(m.cmd(3.4, (0.0, 0.0, 0.0), (3.0, 0.0), p),
                         (0.0, 0.0))
        # Rows reappear: enter the gated replan with a capped speed.
        m.update(3.5, 30, 1.5, 1.5, (0.0, 0.0, 0.0), 0.0, p)
        self.assertEqual(m.state, lost_track.LostTrackMonitor.GATED)
        self.assertEqual(m.cmd(3.5, (0.0, 0.0, 0.0), (3.0, 0.1), p),
                         (p.lost_cap_speed, 0.1))
        # The gate window is bounded: it expires back to IDLE.
        t = 3.6
        while m.state == lost_track.LostTrackMonitor.GATED:
            m.update(t, 30, 1.5, 1.5, (0.0, 0.0, 0.0), 0.0, p)
            t += 0.1
        self.assertEqual(m.state, IDLE)
        self.assertIsNone(m.cmd(t, (0.0, 0.0, 0.0), (3.0, 0.0), p))
        # A full reset clears the memory.
        m.reset()
        self.assertEqual(m.state, IDLE)
        self.assertIsNone(m.rows_pose)


if __name__ == "__main__":
    unittest.main(verbosity=2)
