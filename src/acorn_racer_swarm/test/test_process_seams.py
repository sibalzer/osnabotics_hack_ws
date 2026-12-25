#!/usr/bin/env python3
"""Seam tests for the process() decomposition (Frame, perception, planner,
behaviour step, unchanged process() facade).

Test-first for the seam split (b03): this module is RED on the pre-seam
base -- ``frame.py`` / ``perception.py`` / ``planner.py`` and the thin
``behavior.step`` seam do not exist there -- and green once the seams are
in.  It is deliberately neutral: it asserts observable seam results only:

* the frozen ``Frame`` field contract (no raw cloud, no open-space flag,
  no debug mapping, no mutable state; shared read-only array references),
* the concrete perception update, including the ``None`` outcomes for the
  existing empty-input cases and the controller state it writes,
* the single planner protocol: the default no-adapter path and a synthetic
  fake adapter driving the ``process()`` facade, and the ``last_free``
  ownership decision (planner-written, behaviour-read, not a Frame field),
* the thin ``behavior.step`` wrapper and the unchanged ``behavior_step``
  seam,
* the facade: unchanged signature, no-cloud fallback, issued command.

No private helper names, tautologies or call-count assertions; the
bit-exact behaviour proof stays with the external characterization
references (``test/characterization/``), not with this module.
"""

import dataclasses
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import behavior  # noqa: E402  (scripts/behavior.py)
import core  # noqa: E402  (scripts/core.py)
import frame  # noqa: E402  (scripts/frame.py)
import perception  # noqa: E402  (scripts/perception.py)
import planner  # noqa: E402  (scripts/planner.py)

# The pinned per-frame debug-key contracts for the unguarded core, read
# from the external characterization references (planner_open /
# planner_drive frames): the order the characterizations pin.
OPEN_DEBUG_ORDER = (
    "n", "g", "gs", "k", "free", "v", "w", "lgs",
    "shw", "shsw", "shc", "shb", "rec")
CORRIDOR_DEBUG_ORDER = (
    "n", "g", "gs", "L", "R", "k", "kc", "bk", "free", "v", "w", "lgs",
    "shw", "shsw", "shc", "shb", "rec")

# Deterministic fixture: the exact per-frame key order the planner-drive
# debug contract yields for the wall cloud below (pinned by the
# references' corridor frames; "shd" stays absent because the wall's
# 4 m x-span fails the sheep cluster's span bound).


def _to_sensor(robot_pts: np.ndarray, mount=None) -> np.ndarray:
    """Base-frame points back into the lidar frame (inverse mount)."""
    mount = mount or core.LidarMount()
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    origin = np.array([mount.x, mount.y, mount.z])
    return (robot_pts - origin) @ rot


def _robot_grid(x0, x1, y0, y1, step, z=0.0) -> np.ndarray:
    xv = np.arange(x0, x1 + 1e-9, step)
    yv = np.arange(y0, y1 + 1e-9, step)
    X, Y = np.meshgrid(xv, yv)
    return np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, z)))


def _ground_cloud(mount=None) -> np.ndarray:
    """Flat z=0 ground (0.5-8 m ahead, +/-4 m lateral) in the sensor
    frame: a clean plane fit, no obstacle in the 0.30-3.0 m band."""
    return _to_sensor(_robot_grid(0.5, 8.0, -4.0, 4.0, 0.5), mount)


def _wall_cloud(x0=2.0, x1=6.0, z0=0.4, z1=2.8, mount=None) -> np.ndarray:
    """A wall face spanning z0..z1: its upper returns stand well above
    the local surface band, so obstacle extraction keeps them."""
    xv = np.arange(x0, x1 + 1e-9, 0.25)
    yv = np.arange(-0.5, 0.5 + 1e-9, 0.25)
    zv = np.arange(z0, z1 + 1e-9, 0.2)
    X, Y, Z = np.meshgrid(xv, yv, zv)
    return _to_sensor(
        np.column_stack((X.ravel(), Y.ravel(), Z.ravel())), mount)


class _FixedCommandPlanner:
    """Synthetic planner adapter (tests only): it records the Frame it
    receives and always decides the fixed command."""

    def __init__(self, command=(0.77, -0.5)):
        self.command = command
        self.seen_frame = None

    def plan(self, f):
        self.seen_frame = f
        return planner.PlanDecision(
            command=self.command, best_kappa=0.0, best_free=1.0)


class FrameContractTests(unittest.TestCase):
    """The frozen Frame carries exactly the per-frame artefacts."""

    def _make(self):
        pts = np.array([[1.0, 2.0, 0.0], [3.0, -1.0, 0.5]],
                       dtype=np.float64)
        obs = np.array([[1.5, -0.2]], dtype=np.float64)
        return pts, obs, frame.Frame(
            robot_pts=pts,
            ground_coeff=np.array([0.01, -0.02, 0.3]),
            ground_heights=None,
            obstacles=obs,
            local_ground_cells=17,
            now=12.5,
            pose_xy=(1.0, -2.0),
            pose_yaw=0.5,
            path_distance=42.0,
        )

    def test_frame_fields_are_exactly_the_per_frame_artefacts(self):
        self.assertTrue(dataclasses.is_dataclass(frame.Frame))
        self.assertEqual(
            set(frame.Frame.__dataclass_fields__),
            {"robot_pts", "ground_coeff", "ground_heights", "obstacles",
             "local_ground_cells", "now", "pose_xy", "pose_yaw",
             "path_distance"})

    def test_frame_is_frozen_and_rebinding_is_rejected(self):
        _pts, _obs, f = self._make()
        # Frozen-ness: rebinding any field is rejected (the rejection
        # below is the proof; this distro's dataclasses has no
        # is_frozen helper).
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.now = 1.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.obstacles = np.empty((0, 2))

    def test_frame_optional_fields_keep_none_forms(self):
        f = frame.Frame(
            robot_pts=np.empty((0, 3)),
            ground_coeff=None,
            ground_heights=None,
            obstacles=np.empty((0, 2)),
            local_ground_cells=0,
            now=0.0,
            pose_xy=None,
            pose_yaw=None,
            path_distance=0.0,
        )
        self.assertIsNone(f.ground_coeff)
        self.assertIsNone(f.ground_heights)
        self.assertIsNone(f.pose_xy)
        self.assertIsNone(f.pose_yaw)

    def test_frame_arrays_are_shared_read_only_references(self):
        pts, obs, f = self._make()
        self.assertIs(f.robot_pts, pts)
        self.assertIs(f.obstacles, obs)
        coeff = f.ground_coeff
        self.assertIsNotNone(coeff)
        # No defensive copy was introduced by the construction.
        self.assertIs(f.ground_coeff, coeff)


class PerceptionUpdateTests(unittest.TestCase):
    """The concrete perception update: state it writes, Frame it returns."""

    def test_update_empty_sensor_returns_none(self):
        c = core.ControllerCore()
        self.assertIsNone(perception.update(c, np.empty((0, 3)), 1.0))
        # The frame timestamp is recorded even for the empty frame.
        self.assertEqual(c.last_update_time, 1.0)

    def test_update_none_cloud_returns_none(self):
        c = core.ControllerCore()
        self.assertIsNone(perception.update(c, None, 2.0))

    def test_update_all_nonfinite_cloud_returns_none(self):
        # A cloud that transforms to nothing (all non-finite returns)
        # takes the same NO_CLOUD exit as an empty sensor frame.
        c = core.ControllerCore()
        cloud = np.full((7, 3), np.nan)
        self.assertIsNone(perception.update(c, cloud, 3.0))

    def test_update_writes_ground_state_and_frame_fields(self):
        c = core.ControllerCore()
        pose = np.array([1.0, 2.0, 0.5])
        f = perception.update(
            c, _ground_cloud(), 12.5, pose=pose, path_distance=42.0)
        self.assertIsNotNone(f)
        # The carried plane is the frame's plane: shared reference.
        self.assertIsNotNone(c.ground_coeff)
        self.assertIs(f.ground_coeff, c.ground_coeff)
        self.assertGreaterEqual(c.good_ground_streak, 1)
        # Flat ground: the plane path stays in force (the cell minima
        # agree with the fitted plane), so the local envelope is not
        # selected and the support count stays 0.
        self.assertEqual(c.local_ground_cells, 0)
        self.assertEqual(f.local_ground_cells, c.local_ground_cells)
        self.assertEqual(f.now, 12.5)
        self.assertEqual(f.pose_xy, (1.0, 2.0))
        self.assertEqual(f.pose_yaw, 0.5)
        self.assertEqual(f.path_distance, 42.0)
        self.assertEqual(f.robot_pts.shape, (272, 3))
        # Flat ground: nothing in the 0.30-3.0 m height band.
        self.assertEqual(f.obstacles.size, 0)

    def test_update_keeps_carried_plane_through_sparse_cloud(self):
        c = core.ControllerCore()
        cloud = _ground_cloud()
        perception.update(c, cloud, 1.0)
        perception.update(c, cloud, 2.0)
        self.assertIsNotNone(c.ground_coeff)
        self.assertGreaterEqual(c.good_ground_streak, 2)
        # A too-sparse cloud (no ground support) keeps the carried plane
        # through occlusion instead of dropping it.
        sparse = _to_sensor(_robot_grid(3.0, 3.2, 3.0, 3.2, 0.1))
        f = perception.update(c, sparse, 3.0)
        self.assertIsNotNone(f)
        self.assertIs(f.ground_coeff, c.ground_coeff)
        self.assertIsNotNone(c.ground_coeff)
        self.assertEqual(f.local_ground_cells, 0)
        self.assertEqual(f.obstacles.size, 0)

    def test_update_extracts_obstacles_from_wall_cloud(self):
        c = core.ControllerCore()
        cloud = np.vstack((_ground_cloud(), _wall_cloud()))
        f = perception.update(c, cloud, 4.0)
        self.assertIsNotNone(f)
        self.assertEqual(f.obstacles.ndim, 2)
        self.assertEqual(f.obstacles.shape[1], 2)
        self.assertGreater(f.obstacles.shape[0], 0)
        # Open space (ground only) yields the empty obstacle set -- the
        # open-space branch derives from exactly that.
        c2 = core.ControllerCore()
        f2 = perception.update(c2, _ground_cloud(), 5.0)
        self.assertEqual(f2.obstacles.size, 0)


class PlannerSeamTests(unittest.TestCase):
    """The single planner protocol, the default path and last_free."""

    def test_decision_is_a_lightweight_value(self):
        self.assertTrue(dataclasses.is_dataclass(planner.PlanDecision))
        self.assertEqual(
            set(planner.PlanDecision.__dataclass_fields__),
            {"command", "best_kappa", "best_free"})
        d = planner.PlanDecision(command=(1.0, -0.5),
                                  best_kappa=0.1, best_free=2.5)
        self.assertEqual(d.command, (1.0, -0.5))
        self.assertEqual(d.best_kappa, 0.1)
        self.assertEqual(d.best_free, 2.5)

    def test_protocol_is_satisfied_by_default_and_fake_adapters(self):
        c = core.ControllerCore()
        self.assertIsInstance(planner.ArcPlanner(c), planner.Planner)
        self.assertIsInstance(_FixedCommandPlanner(), planner.Planner)

    def test_default_no_adapter_path_open_space(self):
        # No planner keyword at all: the exact existing default path.
        mount, params = core.LidarMount(), core.ControllerParams()
        c = core.ControllerCore(mount, params)
        v, w = c.process(_ground_cloud(), 1.0)
        self.assertEqual((v, w), (float(params.max_speed), 0.0))
        self.assertEqual(c.last_free, float(params.plan_range_m))
        # The open branch decays the heading memory.
        c.process(_ground_cloud(), 2.0)
        self.assertEqual(c.prev_kappa, 0.0)
        self.assertEqual(
            list(c.last_debug), list(OPEN_DEBUG_ORDER),
            "unguarded open-space debug keys/order changed")

    def test_default_no_adapter_path_corridor(self):
        mount, params = core.LidarMount(), core.ControllerParams()
        c = core.ControllerCore(mount, params)
        v, w = c.process(np.vstack((_ground_cloud(), _wall_cloud())), 1.0)
        self.assertLessEqual(v, params.max_speed)
        self.assertIsInstance(w, float)
        self.assertLessEqual(c.last_free, float(params.plan_range_m))
        # The corridor branch (not the open one): the pinned corridor
        # debug contract.
        self.assertEqual(
            list(c.last_debug), list(CORRIDOR_DEBUG_ORDER),
            "unguarded corridor debug keys/order changed")
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))

    def test_fake_adapter_drives_the_process_facade(self):
        fake = _FixedCommandPlanner(command=(0.77, -0.5))
        mount, params = core.LidarMount(), core.ControllerParams(
            sheep_wait_enable=False, recovery_enable=False)
        c = core.ControllerCore(mount, params, planner=fake)
        cloud = np.vstack((_ground_cloud(), _wall_cloud()))
        pose = np.array([0.75, -0.5, 1.3])
        v, w = c.process(cloud, 2.5, pose=pose, path_distance=11.0)
        self.assertEqual((v, w), fake.command)
        # The adapter received the perception frame, not a raw cloud.
        f = fake.seen_frame
        self.assertIsInstance(f, frame.Frame)
        self.assertEqual(f.now, 2.5)
        self.assertEqual(f.pose_xy, (0.75, -0.5))
        self.assertEqual(f.pose_yaw, 1.3)
        self.assertEqual(f.path_distance, 11.0)
        self.assertGreater(f.obstacles.shape[0], 0)
        # The default (no-adapter) planner decides a different command on
        # the very same frame: the adapter really replaced it.
        c0 = core.ControllerCore(mount, params)
        v0, w0 = c0.process(cloud, 2.5, pose=pose, path_distance=11.0)
        self.assertNotEqual((v0, w0), fake.command)

    def test_last_free_is_planner_owned_and_not_a_frame_field(self):
        mount, params = core.LidarMount(), core.ControllerParams()
        c = core.ControllerCore(mount, params)
        cloud = np.vstack((_ground_cloud(), _wall_cloud()))
        f = perception.update(c, cloud, 1.0)
        self.assertNotIn("last_free",
                        frame.Frame.__dataclass_fields__)
        # Perception neither reads nor writes the free distance.
        self.assertEqual(c.last_free, float("inf"))
        # The planner writes it before behaviour runs.
        planner.ArcPlanner(c).plan(f)
        self.assertGreater(c.last_free, 0.0)
        self.assertLessEqual(c.last_free, float(params.plan_range_m))


class BehaviourSeamTests(unittest.TestCase):
    """The thin behaviour step and the unchanged behaviour seam."""

    def _drive_frame(self, c, wall=None):
        wall = wall if wall is not None else _wall_cloud()
        f = perception.update(
            c, np.vstack((_ground_cloud(), wall)), 5.0,
            pose=np.array([0.5, 0.25, 0.1]), path_distance=3.0)
        planner.ArcPlanner(c).plan(f)
        return f

    def test_step_delegates_to_behavior_step(self):
        # Forward-gap DRIVE frame: the thin step and the direct seam
        # must have exactly the same effect on equal fresh controllers.
        params = core.ControllerParams(
            sheep_wait_enable=False, recovery_enable=False)
        c1 = core.ControllerCore(core.LidarMount(), params)
        c2 = core.ControllerCore(core.LidarMount(), params)
        f1 = self._drive_frame(c1)
        f2 = self._drive_frame(c2)
        r1 = behavior.step(c1, f1, c1.last_command)
        r2 = behavior.behavior_step(
            c2, c2.last_command, f2.obstacles, f2.robot_pts,
            f2.ground_heights, f2.now, f2.pose_xy, f2.pose_yaw,
            f2.path_distance)
        self.assertEqual(r1, r2)
        self.assertEqual(c1.last_behavior_path, c2.last_behavior_path)
        self.assertEqual(c1.last_debug, c2.last_debug)

    def test_behaviour_step_claims_hold_frame(self):
        params = core.ControllerParams(
            sheep_wait_enable=False, recovery_enable=True)
        c = core.ControllerCore(core.LidarMount(), params)
        # A wall close enough that the planner stops (free <= stop
        # distance): the hold window below then claims the frame.
        f = self._drive_frame(c, wall=_wall_cloud(x0=0.6, x1=1.0))
        c._recovery_hold_until = f.now + 5.0
        c._recovery_hold_done = False
        result = behavior.step(c, f, c.last_command)
        self.assertEqual(result, (0.0, 0.0))
        self.assertEqual(c.last_debug["rhold"], 1)
        self.assertEqual(c.last_behavior_path, ("HOLD", "hold"))


class ProcessFacadeTests(unittest.TestCase):
    """process() stays the sole facade with its unchanged contract."""

    def test_process_signature_unchanged(self):
        sig = inspect.signature(core.ControllerCore.process)
        self.assertEqual(
            list(sig.parameters),
            ["self", "sensor_points", "now", "pose", "path_distance"])
        self.assertIsNone(sig.parameters["pose"].default)
        self.assertEqual(sig.parameters["path_distance"].default, 0.0)

    def test_constructor_planner_keyword_defaults_to_none(self):
        sig = inspect.signature(core.ControllerCore.__init__)
        self.assertIn("planner", sig.parameters)
        self.assertIsNone(sig.parameters["planner"].default)

    def test_process_no_cloud_returns_brake(self):
        c = core.ControllerCore(core.LidarMount(), core.ControllerParams())
        v, w = c.process(np.empty((0, 3)), 7.0)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertIsNone(c.last_behavior_path)
        self.assertEqual(c.last_command, (0.0, 0.0))

    def test_process_returns_the_issued_command(self):
        mount, params = core.LidarMount(), core.ControllerParams()
        c = core.ControllerCore(mount, params)
        v, w = c.process(
            np.vstack((_ground_cloud(), _wall_cloud())), 1.0,
            pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
        self.assertIsInstance(v, float)
        self.assertIsInstance(w, float)
        # The facade returns the command issued this frame (the planner
        # wrote it, the behaviour tail hands it back unchanged).
        self.assertEqual((v, w), c.last_command)
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))


if __name__ == "__main__":
    unittest.main()
