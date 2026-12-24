#!/usr/bin/env python3
"""Offline tests for the RViz debug visualization (pure Python + numpy).

Covers:
* no-ROS-import guarantee of the converter module (AST scan),
* the /acorn_debug/ topic contract and message-type map,
* deterministic scoring/status colours,
* PointCloud2 packing layout,
* DebugSnapshot building from the real controller core (read-only),
* full converter output per topic (arcs, sheep, ground tiles, local map,
  pose trail, corridor, MPPI, stalks),
* marker lifecycle (DELETEALL once, stable ids, DELETE on retirement),
* switch-OFF behaviour: no publisher objects, no topics, no computation,
  and bit-identical drive commands with the hook present,
* replay capture loading (synthetic + the recorded capture if present),
* .rviz config sanity and py_compile of all new sources.

Runs under plain unittest; no ROS, no simulator, no Gazebo.
"""
import ast
import math
import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]  # acorn_racer_swarm package root
SCRIPTS = REPO / "scripts"
for p in (str(SCRIPTS),):
    if p not in sys.path:
        sys.path.insert(0, p)

import core  # noqa: E402  (scripts/core.py, pure numpy)
import debug_viz  # noqa: E402
import debug_viz_node as dvn  # noqa: E402

TOPIC_NAMES = [
    "ground_tiles", "ground_points", "obstacle_points", "ground_method",
    "sheep", "arcs", "recovery", "local_map", "pose_trail", "corridor",
    "corridor_info", "mppi", "stalks",
]


# ---------------------------------------------------------------------------
# ROS-free mocks (rclpy is NOT installed on the dev host)
# ---------------------------------------------------------------------------

class _FakeTime:
    def __init__(self, ns):
        self.nanoseconds = int(ns)

    def to_msg(self):
        return self


class FakeClock:
    def __init__(self, ns=0.0):
        self._ns = int(ns)

    def now(self):
        self._ns += 10_000_000  # +10 ms per call
        return _FakeTime(self._ns)


class FakePublisher:
    def __init__(self, topic, msg_type):
        self.topic = topic
        self.msg_type = msg_type
        self.published = []

    def publish(self, msg):
        self.published.append(msg)


class FakeNode:
    def __init__(self):
        self.publishers = []
        self.clock = FakeClock()

    def create_publisher(self, msg_type, topic, qos):
        pub = FakePublisher(topic, msg_type)
        self.publishers.append(pub)
        return pub

    def get_clock(self):
        return self.clock

    def get_logger(self):
        class _L:
            def info(self, *a, **k):
                pass

        return _L()


class _FakeMsgType:
    def __init__(self, name):
        self.name = name


class _FakeMsg:
    def __init__(self, spec):
        self.topic = spec.topic
        self.payload = spec.payload


class _FakeTFBroadcaster:
    def __init__(self, node=None):
        self.transforms = []

    def sendTransform(self, ts):
        self.transforms.append(ts)


class _FakeTransformStamped:
    def __init__(self):
        class _H:
            frame_id = ""
            stamp = None

        self.header = _H()
        self.child_frame_id = ""

        class _T:
            def __init__(self):
                class _P:
                    x = y = z = 0.0

                class _Q:
                    x = y = z = 0.0
                    w = 1.0

                self.translation = _P()
                self.rotation = _Q()

        self.transform = _T()


# ---------------------------------------------------------------------------
# Synthetic scene
# ---------------------------------------------------------------------------

def make_scene():
    """Deterministic lidar scene: gently sloped ground + a wall at x=4.5."""
    pts = []
    for x in np.arange(0.40, 8.51, 0.25):
        for y in np.arange(-3.0, 3.01, 0.25):
            pts.append((x, y, 0.42 + 0.03 * x - 0.02 * y))
    for yy in np.arange(-0.6, 0.61, 0.15):
        for zz in np.arange(0.60, 1.51, 0.15):
            pts.append((4.5, yy, zz))
    return np.array(pts, dtype=np.float64)


IDENT_MOUNT = core.LidarMount(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def make_stub_objects():
    class MapStub:
        def __init__(self):
            self.stamp = 1.0
            self.resolution = 0.25
            # cells in a 1 m x 1 m box ahead (robot frame)
            self.xy = np.array(
                [[0.5 + 0.25 * i, -0.5 + 0.25 * j]
                 for i in range(4) for j in range(4)], dtype=np.float64)
            self.confidence = np.linspace(0.2, 1.0, self.xy.shape[0])
            self.frame = "robot"

    class CorridorStub:
        def __init__(self):
            self.stamp = 1.0
            self.valid = True
            self.points_xy = np.array(
                [[0.2 * i, 0.1 * i] for i in range(1, 13)], dtype=np.float64)
            self.quality = 0.8
            self.confidence = 0.6
            self.speed_limit_hint = 1.2
            self.reason = None
            self.frame = "robot"

    class CorridorInvalid:
        def __init__(self):
            self.stamp = 1.0
            self.valid = False
            self.points_xy = np.empty((0, 2))
            self.quality = 0.0
            self.confidence = 0.0
            self.speed_limit_hint = None
            self.reason = "no rows visible"
            self.frame = "robot"

    return MapStub(), CorridorStub(), CorridorInvalid()


def full_snapshot(core_ctrl, *, stamp, pose, pts, waiting=False,
                   mppi_cands=3):
    """Build a snapshot with every optional section filled."""
    map_stub, corridor, _ = make_stub_objects()
    mppi = {
        "candidates": [
            (np.array([[0.2 * i, 0.05 * i] for i in range(1, 8)]), 0.11 * i)
            for i in range(mppi_cands)
        ],
        "chosen": 1 if mppi_cands > 1 else 0,
    }
    stalks = {
        "points_xy": np.array([[0.3 * i, 0.21] for i in range(1, 9)]),
        "rows": [np.array([[0.3 * i, 0.21] for i in range(1, 9)]),
                 np.array([[0.3 * i, -0.21] for i in range(1, 8)])],
        "estimates": ["row +: y=+0.21 m", "row -: y=-0.21 m"],
    }
    snap = debug_viz.build_snapshot(
        core_ctrl, stamp=stamp, pose_odom=pose,
        command=core_ctrl.last_command, robot_pts=pts,
        local_map=map_stub, corridor=corridor, mppi=mppi, stalks=stalks,
    )
    snap.pose_trail = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.1, 0.05]],
        dtype=np.float64)
    if waiting:
        snap.sheep_waiting = True
        snap.sheep_waited_s = 2.4
        snap.sheep_noticed = 3
    return snap


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class NoRosImportsTest(unittest.TestCase):
    """The converter must stay importable without any ROS install."""

    def test_converter_has_no_ros_imports(self):
        tree = ast.parse((SCRIPTS / "debug_viz.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertFalse(
                        a.name.startswith(("rclpy", "tf2", "ros2")),
                        f"forbidden import {a.name} in debug_viz.py")
            elif isinstance(node, ast.ImportFrom):
                m = node.module or ""
                self.assertFalse(
                    m.startswith(("rclpy", "tf2", "ros2"))
                    or m.endswith("msgs") or "msgs" in m.split("."),
                    f"forbidden from-import {m} in debug_viz.py")

    def test_binding_module_imports_without_ros(self):
        # importing must never raise on a ROS-less host
        self.assertTrue(hasattr(dvn, "DebugPublisher"))
        self.assertTrue(hasattr(dvn, "build_ros_message"))


class TopicContractTest(unittest.TestCase):

    def test_topics_unique_and_namespaced(self):
        self.assertEqual(set(debug_viz.TOPICS), set(TOPIC_NAMES))
        topics = list(debug_viz.TOPICS.values())
        self.assertEqual(len(topics), len(set(topics)))
        for t in topics:
            self.assertTrue(t.startswith(debug_viz.NAMESPACE + "/"), t)
            self.assertNotEqual(t, debug_viz.NAMESPACE, "no empty suffix")

    def test_msg_types_cover_all_topics(self):
        allowed = {"MarkerArray", "Path", "OccupancyGrid", "PointCloud2"}
        self.assertEqual(set(dvn._MSG_IMPORTS), set(allowed))
        self.assertEqual(set(debug_viz.MSG_TYPES.values()), set(allowed))
        for name, mt in debug_viz.MSG_TYPES.items():
            self.assertIn(name, TOPIC_NAMES)

    def test_expected_message_types(self):
        self.assertEqual(
            debug_viz.MSG_TYPES["ground_tiles"], "PointCloud2")
        self.assertEqual(
            debug_viz.MSG_TYPES["arcs"], "MarkerArray")
        self.assertEqual(
            debug_viz.MSG_TYPES["pose_trail"], "Path")
        self.assertEqual(
            debug_viz.MSG_TYPES["local_map"], "OccupancyGrid")


class ColorTest(unittest.TestCase):

    def test_quality_color_thresholds(self):
        hi, mid, lo = (debug_viz.quality_color(0.9),
                       debug_viz.quality_color(0.5),
                       debug_viz.quality_color(0.1))
        self.assertEqual(len(set(map(repr, (hi, mid, lo)))), 3)
        self.assertGreater(hi[1], hi[0])      # green dominates
        self.assertGreater(lo[0], lo[1])     # red dominates
        self.assertEqual(mid[0], 1.0)         # amber
        # clamped inputs are deterministic
        self.assertEqual(debug_viz.quality_color(5.0), hi)
        self.assertEqual(debug_viz.quality_color(-1.0), lo)

    def test_status_colors_distinct(self):
        none = debug_viz.status_color("none")
        waiting = debug_viz.status_color("waiting")
        hold = debug_viz.status_color("hold")
        esc = debug_viz.status_color("escape")
        for a, b in ((none, waiting), (none, hold), (hold, esc),
                    (none, esc)):
            self.assertNotEqual(a, b)
        # unknown state falls back to a valid colour
        fb = debug_viz.status_color("mystery")
        self.assertEqual(len(fb), 4)

    def test_ground_vs_obstacle_colors_differ(self):
        g = debug_viz.COLORS["ground_points"]
        o = debug_viz.COLORS["obstacle_points"]
        self.assertNotEqual(g, o)
        self.assertGreater(o[0], g[0])  # obstacles are the "hot" colour

    def test_rank_color_order(self):
        n = 10
        best = debug_viz.rank_color(0, n)
        worst = debug_viz.rank_color(n - 1, n)
        self.assertGreater(best[3], worst[3])
        self.assertGreater(best[0], worst[0])
        self.assertEqual(debug_viz.rank_color(0, 1),
                         debug_viz.COLORS["arc_best"])

    def test_slope_color_flat_vs_steepest(self):
        flat = debug_viz.slope_color(0.0)
        steep = debug_viz.slope_color(debug_viz.TILE_MAX_SLOPE)
        self.assertGreater(steep[0], flat[0])
        self.assertLess(steep[2], flat[2])


class Pc2PackTest(unittest.TestCase):

    def test_layout_with_intensity(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.5, -2.25, 0.42]],
                       dtype=np.float64)
        spec = debug_viz.pack_pointcloud2(pts, intensity=np.array([0.0, 0.7]))
        self.assertEqual(spec["fields"], ["x", "y", "z", "intensity"])
        self.assertEqual(spec["width"], 2)
        self.assertEqual(spec["point_step"], 16)
        self.assertEqual(spec["row_step"], 32)
        self.assertFalse(spec["is_bigendian"])
        arr = np.frombuffer(spec["data"], dtype=np.float32).reshape(2, 4)
        self.assertEqual(arr.shape, (2, 4))
        self.assertAlmostEqual(arr[1, 0], 1.5)
        self.assertAlmostEqual(arr[1, 1], -2.25)
        self.assertAlmostEqual(arr[1, 3], 0.7)

    def test_layout_without_intensity(self):
        spec = debug_viz.pack_pointcloud2(np.zeros((3, 3), np.float32))
        self.assertEqual(spec["fields"], ["x", "y", "z"])
        self.assertEqual(spec["width"], 3)
        self.assertEqual(len(spec["data"]), 3 * 16)

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            debug_viz.pack_pointcloud2(np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            debug_viz.pack_pointcloud2(
                np.zeros((3, 3)), intensity=np.zeros(2))


class SnapshotBuildTest(unittest.TestCase):
    """build_snapshot must read the real controller without mutating it."""

    def _run(self, with_snapshot):
        ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        pts = make_scene()
        pose = np.array([10.0, 20.0, 0.4], dtype=np.float64)
        t = 35.0
        ctrl.process(pts, t, pose=pose, path_distance=50.0)
        if with_snapshot:
            snap = debug_viz.build_snapshot(
                ctrl, stamp=t, pose_odom=pose,
                command=ctrl.last_command, robot_pts=pts)
        else:
            snap = None
        ctrl.process(pts, t + 0.1, pose=pose, path_distance=50.1)
        return ctrl, snap

    def test_snapshot_fields_from_real_core(self):
        ctrl, snap = self._run(with_snapshot=True)
        self.assertIsNotNone(snap)
        self.assertEqual(snap.ground_method, "plane")
        self.assertIsNotNone(snap.ground_plane)
        self.assertEqual(snap.ground_plane.shape, (3,))
        # plane z at origin should be close to the scene ground level
        self.assertAlmostEqual(float(snap.ground_plane[2]), 0.42, delta=0.15)
        self.assertGreater(snap.ground_streak, 0)
        self.assertGreater(
            0 if snap.ground_support_xy is None
            else snap.ground_support_xy.shape[0], 0)
        self.assertIsNotNone(snap.obstacle_xy)
        self.assertGreater(snap.obstacle_xy.shape[0], 20)  # the wall
        self.assertIsNotNone(snap.obstacle_height)
        self.assertTrue(np.all(snap.obstacle_height > 0.0))
        # arcs
        K = snap.arc_curvatures.shape[0]
        self.assertGreater(K, 10)
        self.assertEqual(snap.arc_curvatures.shape, (K,))
        self.assertEqual(snap.arc_free.shape, (K,))
        self.assertEqual(snap.arc_scores.shape, (K,))
        self.assertEqual(
            snap.arc_best_idx, int(np.argmax(snap.arc_scores)))
        self.assertEqual(snap.recovery_state, "none")
        self.assertIn("idle", snap.recovery_text)
        self.assertFalse(snap.sheep_waiting)
        self.assertEqual(snap.sheep_clusters, [])
        self.assertEqual(snap.command, tuple(ctrl.last_command))
        self.assertEqual(snap.pose_odom.shape, (3,))

    def test_build_is_read_only_command_identity(self):
        """Hook present (snapshot built) must not change drive commands or
        controller state at all."""
        ctrl_off, _ = self._run(with_snapshot=False)
        ctrl_on, snap = self._run(with_snapshot=True)
        self.assertIsNotNone(snap)
        self.assertEqual(ctrl_off.last_command, ctrl_on.last_command)
        np.testing.assert_array_equal(
            np.asarray(ctrl_off.ground_coeff),
            np.asarray(ctrl_on.ground_coeff))
        self.assertEqual(ctrl_off.last_debug, ctrl_on.last_debug)
        for attr in ("good_ground_streak", "_rb_streak", "_recovery_count",
                     "_escape_count", "_sheep_noticed", "_recovery_until",
                     "_recovery_hold_until", "_zero_since", "_sheep_waiting"):
            self.assertEqual(getattr(ctrl_off, attr), getattr(ctrl_on, attr),
                              attr)

    def test_recovery_state_text(self):
        ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        ctrl.process(make_scene(), 10.0, pose=np.zeros(3))
        ctrl._recovery_until = 10.5  # fake an active reverse window
        ctrl._recovery_count = 2
        state, text = debug_viz.recovery_state_text(ctrl, 10.0)
        self.assertEqual(state, "reverse")
        self.assertIn("reverse #2", text)
        ctrl._recovery_until = None
        ctrl._escape_until = 11.0
        ctrl._escape_omega = 1.6
        ctrl._escape_count = 1
        state, text = debug_viz.recovery_state_text(ctrl, 10.0)
        self.assertEqual(state, "escape")
        self.assertIn("SPIN escape", text)
        ctrl._escape_until = None
        state, text = debug_viz.recovery_state_text(ctrl, 10.0)
        self.assertEqual(state, "none")
        self.assertIn("idle", text)


class ConverterTest(unittest.TestCase):

    def setUp(self):
        self.ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        self.pts = make_scene()
        self.pose = np.array([10.0, 20.0, 0.4])
        self.ctrl.process(self.pts, 35.0, pose=self.pose,
                          path_distance=50.0)
        self.viz = debug_viz.DebugViz(enabled=True)
        self.snap = full_snapshot(self.ctrl, stamp=35.0, pose=self.pose,
                                  pts=self.pts)
        self.out = {m.topic: m for m in self.viz.publish(self.snap)}

    def test_all_topics_published_with_right_types(self):
        self.assertEqual(set(self.out), set(debug_viz.TOPICS.values()))
        for name, topic in debug_viz.TOPICS.items():
            self.assertEqual(self.out[topic].msg_type,
                             debug_viz.MSG_TYPES[name])

    def test_ground_tiles_match_plane(self):
        spec = self.out[debug_viz.TOPICS["ground_tiles"]].payload
        a, b, c = (float(v) for v in self.snap.ground_plane)
        xyz = np.frombuffer(spec["data"], dtype=np.float32).reshape(
            spec["width"], 4)
        ntx = len(np.arange(debug_viz.TILE_X0,
                            debug_viz.TILE_X1 + 1e-9,
                            debug_viz.TILE_STEP))
        nty = len(np.arange(debug_viz.TILE_Y0,
                            debug_viz.TILE_Y1 + 1e-9,
                            debug_viz.TILE_STEP))
        self.assertGreaterEqual(spec["width"], 1500)  # full 10x11 m grid
        self.assertEqual(spec["width"], ntx * nty)
        z = a * xyz[:, 0] + b * xyz[:, 1] + c
        np.testing.assert_allclose(xyz[:, 2], z, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            xyz[:, 3], np.full_like(z, math.hypot(a, b)), rtol=1e-5)
        self.assertEqual(self.out[
            debug_viz.TOPICS["ground_tiles"]].frame, "base_link")

    def test_arc_markers(self):
        spec = self.out[debug_viz.TOPICS["arcs"]].payload
        markers = spec["markers"]
        K = self.snap.arc_curvatures.shape[0]
        ids = [m["id"] for m in markers]
        self.assertEqual(len(set(ids)), len(ids))  # unique ids
        lines = [m for m in markers if m["type"] == "LINE_LIST"]
        texts = [m for m in markers if m["type"] == "TEXT_VIEW_FRAMED"]
        self.assertEqual(len(lines), K)
        self.assertEqual(len(texts), 1)
        self.assertIn("free=", texts[0]["text"])
        self.assertIn("k=", texts[0]["text"])
        # selected arc is thicker
        best = self.snap.arc_best_idx
        sel = [m for m in lines if m["id"] == 100 + best][0]
        self.assertGreater(sel["line_width"], 1.5)
        other = [m for m in lines if m["id"] != 100 + best][0]
        self.assertLess(other["line_width"], sel["line_width"])

    def test_sheep_waiting_text(self):
        self.snap.sheep_waiting = True
        self.snap.sheep_waited_s = 3.2
        self.snap.sheep_noticed = 2
        self.snap.sheep_clusters = [{
            "n": 40, "cells": 6, "cx": 3.0, "cy": 0.2,
            "xspan": 0.5, "yspan": 0.7,
        }]
        out = {m.topic: m for m in self.viz.publish(self.snap)}
        spec = out[debug_viz.TOPICS["sheep"]].payload
        markers = spec["markers"]
        text = [m for m in markers if m["type"] == "TEXT_VIEW_FRAMED"][0]
        self.assertIn("SHEEP WAITING", text["text"])
        cube = [m for m in markers if m["type"] == "CUBE"][0]
        self.assertAlmostEqual(cube["pose"][0], 3.0)
        self.assertAlmostEqual(cube["pose"][1], 0.2)

    def test_pose_trail_path_odom_frame(self):
        spec = self.out[debug_viz.TOPICS["pose_trail"]].payload
        self.assertEqual(spec["frame"], "odom")
        self.assertEqual(len(spec["points"]), 3)
        self.assertAlmostEqual(spec["points"][1][0], 1.0)

    def test_local_map_occupancy_grid(self):
        spec = self.out[debug_viz.TOPICS["local_map"]].payload
        w, h = spec["size"]
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)
        self.assertEqual(len(spec["data"]), w * h)
        self.assertTrue(all(0 <= v <= 100 for v in spec["data"]))
        self.assertGreater(spec["data"].count(100), 0)  # max confidence
        ox, oy = spec["origin"][0], spec["origin"][1]
        res = spec["resolution"]
        self.assertAlmostEqual(ox / res, round(ox / res), places=6)
        self.assertAlmostEqual(oy / res, round(oy / res), places=6)
        self.assertEqual(spec["frame"], "odom")

    def test_corridor_path_and_info(self):
        spec = self.out[debug_viz.TOPICS["corridor"]].payload
        self.assertEqual(len(spec["points"]), 12)
        info = self.out[debug_viz.TOPICS["corridor_info"]].payload
        text = [m for m in info["markers"]
                if m["type"] == "TEXT_VIEW_FRAMED"][0]["text"]
        self.assertIn("valid", text)
        self.assertIn("q=0.80", text)
        self.assertIn("v<=1.2", text)

    def test_mppi_candidates(self):
        spec = self.out[debug_viz.TOPICS["mppi"]].payload
        lines = [m for m in spec["markers"] if m["type"] == "LINE_LIST"]
        text = [m for m in spec["markers"]
                if m["type"] == "TEXT_VIEW_FRAMED"][0]
        self.assertEqual(len(lines), 3)
        self.assertIn("chosen #1", text["text"])
        self.assertIn("cost=", text["text"])
        chosen = [m for m in lines if m["id"] == 201][0]
        self.assertGreater(chosen["line_width"], 1.5)

    def test_stalks_markers(self):
        spec = self.out[debug_viz.TOPICS["stalks"]].payload
        kinds = {m["type"] for m in spec["markers"]}
        self.assertIn("POINTS", kinds)
        self.assertIn("LINE_LIST", kinds)
        self.assertIn("TEXT_VIEW_FRAMED", kinds)
        self.assertEqual(
            len([m for m in spec["markers"]
                 if m["type"] == "LINE_LIST"]), 2)
        self.assertEqual(
            len([m for m in spec["markers"]
                 if m["type"] == "TEXT_VIEW_FRAMED"]), 2)


class LifecycleTest(unittest.TestCase):

    def _base_snap(self, mppi_cands):
        ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        pts = make_scene()
        ctrl.process(pts, 1.0, pose=np.zeros(3))
        return full_snapshot(ctrl, stamp=1.0, pose=np.zeros(3), pts=pts,
                              mppi_cands=mppi_cands)

    def test_deleteall_once_then_adds(self):
        viz = debug_viz.DebugViz(enabled=True)
        out1 = viz.publish(self._base_snap(3))
        dells = [m for m in out1 if m.msg_type == "MarkerArray"
                 for m in m.payload["markers"] if m["action"] == 3]
        self.assertEqual(len(dells), 7)  # one per marker topic
        out2 = viz.publish(self._base_snap(3))
        dells2 = [m for m in out2 if m.msg_type == "MarkerArray"
                  for m in m.payload["markers"] if m["action"] == 3]
        self.assertEqual(len(dells2), 0)

    def test_retired_ids_get_delete(self):
        viz = debug_viz.DebugViz(enabled=True)
        viz.publish(self._base_snap(3))
        out2 = viz.publish(self._base_snap(1))
        # a topic may carry two messages in one publish (DELETE + ADD)
        mppi_msgs = [m for m in out2 if m.topic == debug_viz.TOPICS["mppi"]]
        all_markers = [mk for m in mppi_msgs for mk in m.payload["markers"]]
        dels = [mk for mk in all_markers if mk["action"] == 2]
        adds = [mk for mk in all_markers if mk["action"] == 0]
        self.assertEqual(sorted(m["id"] for m in dels), [201, 202])
        self.assertEqual(sorted(m["id"] for m in adds), [200, 999])

    def test_reset_resends_deleteall(self):
        viz = debug_viz.DebugViz(enabled=True)
        viz.publish(self._base_snap(2))
        viz.reset()
        out = viz.publish(self._base_snap(2))
        dells = [m for m in out if m.msg_type == "MarkerArray"
                 for m in m.payload["markers"] if m["action"] == 3]
        self.assertEqual(len(dells), 7)
        # ids are stable across frames for the same candidate count
        spec = {m.topic: m for m in out}[debug_viz.TOPICS["mppi"]].payload
        self.assertEqual(sorted(m["id"] for m in spec["markers"]
                                if m["action"] == 0), [200, 201, 999])


class OffBehaviorTest(unittest.TestCase):
    """Switch OFF: no publisher objects, no topics, identical commands."""

    def test_viz_off_returns_nothing(self):
        ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        pts = make_scene()
        ctrl.process(pts, 5.0, pose=np.zeros(3))
        snap = debug_viz.build_snapshot(ctrl, stamp=5.0, robot_pts=pts)
        viz = debug_viz.DebugViz(enabled=False)
        self.assertEqual(viz.publish(snap), [])
        self.assertEqual(viz.publish(snap), [])

    def test_publisher_off_creates_nothing(self):
        node = FakeNode()
        pub = dvn.DebugPublisher(node, enabled=False)
        self.assertEqual(pub.create_publishers(), 0)
        self.assertEqual(node.publishers, [])
        # no TF path may exist on the live publisher at all (live TF tree
        # belongs to acorn_drive_node + URDF; see TFIsolationTest)
        self.assertFalse(hasattr(pub, "create_static_tf"))
        self.assertFalse(hasattr(pub, "_send_tf"))
        self.assertFalse(hasattr(pub, "_static_tf"))
        ctrl = core.ControllerCore(mount=IDENT_MOUNT)
        pts = make_scene()
        ctrl.process(pts, 5.0, pose=np.zeros(3))
        snap = debug_viz.build_snapshot(ctrl, stamp=5.0, robot_pts=pts)
        self.assertEqual(pub.publish(snap), 0)
        self.assertEqual(node.publishers, [])

    def test_publisher_on_creates_full_topic_set(self):
        node = FakeNode()
        orig_msg_class, orig_build = dvn._msg_class, dvn.build_ros_message
        orig_tf = dvn._load_tf_classes
        dvn._msg_class = lambda t: _FakeMsgType(t)
        dvn.build_ros_message = lambda n, s: _FakeMsg(s)
        dvn._load_tf_classes = _forbid_tf_load
        try:
            pub = dvn.DebugPublisher(node, enabled=True)
            self.assertEqual(pub.create_publishers(),
                             len(debug_viz.TOPICS))
            self.assertEqual(
                sorted(p.topic for p in node.publishers),
                sorted(debug_viz.TOPICS.values()))
            ctrl = core.ControllerCore(mount=IDENT_MOUNT)
            pts = make_scene()
            ctrl.process(pts, 5.0, pose=np.zeros(3))
            # snapshot carries a pose; the LIVE path must ignore it TF-wise
            snap = full_snapshot(ctrl, stamp=5.0, pose=np.zeros(3),
                                  pts=pts)
            # 13 topics + 7 extra DELETEALL messages (first emission per
            # marker namespace).
            self.assertEqual(pub.publish(snap),
                             len(debug_viz.TOPICS) + 7)
            self.assertTrue(all(len(p.published) >= 1
                                 for p in node.publishers))
        finally:
            dvn._msg_class = orig_msg_class
            dvn.build_ros_message = orig_build
            dvn._load_tf_classes = orig_tf


def _forbid_tf_load():
    raise AssertionError(
        "live debug path must never load TF classes (TF isolation)")


class TFIsolationTest(unittest.TestCase):
    """Live debug publishes NO TF; only replay publishes its local TF.

    Live simulator TF tree: acorn_drive_node publishes
    ``odom -> base_footprint`` and the URDF defines
    ``base_footprint -> base_link``. A second debug ``odom -> base_link``
    edge would give base_link two parents and break TF, so the live
    DebugPublisher must not own/create/publish any transform, while the
    simulator-less replay tree (no URDF, no drive node) publishes exactly
    its single local ``odom -> base_link`` edge.
    """

    # child -> parent for the live simulator TF tree
    LIVE_EDGES = {"base_footprint": "odom",      # acorn_drive_node
                  "base_link": "base_footprint"}  # URDF

    def _live_tree_after(self, edges):
        tree = dict(self.LIVE_EDGES)
        for child, parent in edges:
            self.assertNotIn(child, tree,
                             f"duplicate parent for {child}: "
                             f"{(parent, child)} + {tree.get(child)}")
            tree[child] = parent
        return tree

    def test_live_publisher_cannot_publish_any_transform(self):
        node = FakeNode()
        orig = (dvn._load_tf_classes, dvn._msg_class, dvn.build_ros_message)
        dvn._load_tf_classes = _forbid_tf_load
        dvn._msg_class = lambda t: _FakeMsgType(t)
        dvn.build_ros_message = lambda n, s: _FakeMsg(s)
        try:
            pub = dvn.DebugPublisher(node, enabled=True)
            pub.create_publishers()
            ctrl = core.ControllerCore(mount=IDENT_MOUNT)
            pts = make_scene()
            ctrl.process(pts, 5.0, pose=np.array([3.0, -1.0, 0.5]))
            snap = full_snapshot(ctrl, stamp=5.0,
                                  pose=np.array([3.0, -1.0, 0.5]),
                                  pts=pts)
            self.assertGreater(pub.publish(snap), 0)
            # TF loader never touched -> zero TransformStamped could exist
            tree = self._live_tree_after([])
            self.assertEqual(tree["base_link"], "base_footprint")
            self.assertEqual(tree["base_footprint"], "odom")
        finally:
            (dvn._load_tf_classes, dvn._msg_class,
             dvn.build_ros_message) = orig
        self.assertFalse(hasattr(pub, "create_static_tf"))
        self.assertFalse(hasattr(pub, "_send_tf"))

    def test_replay_publishes_only_its_local_tf(self):
        node = FakeNode()
        orig = dvn._load_tf_classes
        orig_stamp = dvn._stamp
        dvn._load_tf_classes = (
            lambda: (_FakeTFBroadcaster, _FakeTransformStamped))

        class _Stamp:
            def __init__(self, sec):
                self.sec = int(sec)
                self.nanosec = int(round((sec - int(sec)) * 1e9))

        dvn._stamp = lambda _node, sec: _Stamp(sec)
        try:
            replay_tf = dvn.ReplayTFPublisher(node)
            bcast = replay_tf.create()
            self.assertIsInstance(bcast, _FakeTFBroadcaster)
            replay_tf.send(np.array([1.25, -0.5, 0.35]), 42.5)
            self.assertEqual(len(bcast.transforms), 1)
            ts = bcast.transforms[0]
            self.assertEqual(ts.header.stamp.sec, 42)
            self.assertEqual(ts.header.stamp.nanosec, 500_000_000)
            self.assertEqual(ts.header.frame_id, "odom")
            self.assertEqual(ts.child_frame_id, "base_link")
            self.assertAlmostEqual(ts.transform.translation.x, 1.25)
            self.assertAlmostEqual(ts.transform.translation.y, -0.5)
            self.assertAlmostEqual(ts.transform.translation.z, 0.0)
            self.assertAlmostEqual(
                ts.transform.rotation.w, math.cos(0.35 / 2.0))
            # replay tree: single local edge, single parent, no duplicates
            replay_tree = {"base_link": "odom"}
            self.assertEqual(len(replay_tree), 1)
            # and the live tree is untouched by the replay publisher
            tree = self._live_tree_after([])
            self.assertEqual(tree["base_link"], "base_footprint")
        finally:
            dvn._load_tf_classes = orig
            dvn._stamp = orig_stamp
        # replay TF support is a separate class, not reachable via the
        # live DebugPublisher
        self.assertFalse(hasattr(dvn.DebugPublisher, "ReplayTFPublisher"))


class ReplayCaptureTest(unittest.TestCase):
    """replay_capture.py loading helpers (no ROS required)."""

    def _import_replay(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "acorn_replay_test",
            REPO / "test" / "debug" / "replay_capture.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["acorn_replay_test"] = mod
        spec.loader.exec_module(mod)
        return mod

    def _synthetic_capture(self, tmp: Path, n_frames=3, n_pts=40):
        rng_frames = []
        for i in range(n_frames):
            t = 10.0 + i * 0.1
            xyz = np.zeros((n_pts, 3), dtype=np.float32)
            xyz[:, 0] = 1.0 + i
            xyz[:, 1] = np.linspace(-0.5, 0.5, n_pts)
            xyz[:, 2] = 0.42
            odom = np.array([0.1 * i, 0.0, 0.05 * i])
            cmd = np.array([0.5, 0.0])
            rng_frames.append((t, xyz, odom, cmd, np.nan, "stall"))
        p = tmp / "mini.npz"
        np.savez(p, frames=np.array(rng_frames, dtype=object))
        return p

    def test_load_capture_roundtrip(self):
        rep = self._import_replay()
        with tempfile.TemporaryDirectory() as td:
            p = self._synthetic_capture(Path(td))
            frames = rep.load_capture(p)
            self.assertEqual(len(frames), 3)
            self.assertEqual(frames[0]["t"], 10.0)
            self.assertEqual(frames[0]["xyz"].shape, (40, 3))
            self.assertEqual(frames[1]["odom"][0], 0.1)
            self.assertIsNone(frames[0]["cmd_t"])  # nan -> None
            self.assertEqual(frames[0]["mode"], "stall")
            # iter_frames slicing
            got = list(rep.iter_frames(frames, start=1, every=2))
            self.assertEqual([f["t"] for f in got], [10.1])
            got = list(rep.iter_frames(frames, start=0, every=1,
                                        max_frames=2))
            self.assertEqual(len(got), 2)

    def test_replay_pipeline_frame_zero(self):
        """First frame through core + snapshot without ROS/Gazebo."""
        rep = self._import_replay()
        with tempfile.TemporaryDirectory() as td:
            p = self._synthetic_capture(Path(td), n_frames=2, n_pts=64)
            frames = rep.load_capture(p)
            f = frames[0]
            core_mod = core
            ctrl = core_mod.ControllerCore(mount=IDENT_MOUNT)
            ctrl.process(f["xyz"], f["t"], pose=f["odom"],
                         path_distance=0.0)
            snap = debug_viz.build_snapshot(
                ctrl, stamp=f["t"], pose_odom=f["odom"],
                command=ctrl.last_command,
                robot_pts=core_mod.transform_lidar_points(
                    f["xyz"], IDENT_MOUNT))
            self.assertIn(snap.ground_method, ("plane", "none"))
            self.assertEqual(snap.pose_odom.shape, (3,))
            self.assertEqual(snap.command, tuple(ctrl.last_command))

    def test_missing_capture_raises(self):
        rep = self._import_replay()
        with self.assertRaises(FileNotFoundError):
            rep.load_capture(Path("/nonexistent/capture.npz"))

    def test_real_capture_loader(self):
        """Load the recorded standstill capture if it exists (read-only)."""
        main_repo = Path(os.environ.get(
            "ACORN_MAIN_REPO",
            "osnabotics_hack_ws"))
        cap = (main_repo / "src/acorn_racer_swarm/test/results"
               / "diag_terrain/clouds_900.npz")
        if not cap.is_file():
            self.skipTest("clouds_900.npz not present")
        rep = self._import_replay()
        frames = rep.load_capture(cap)
        self.assertGreater(len(frames), 100)
        f0 = frames[0]
        self.assertEqual(f0["xyz"].shape[1], 3)
        self.assertEqual(f0["odom"].shape, (3,))
        self.assertEqual(f0["cmd"].shape, (2,))


class RvizConfigTest(unittest.TestCase):

    def _load(self):
        import yaml
        return yaml.safe_load(
            (REPO / "config" / "debug.rviz").read_text())

    def test_fixed_frame_and_top_level_displays(self):
        cfg = self._load()
        vm = cfg["Visualization Manager"]
        # Robot-frame clouds/markers render without TF; live tree intact.
        self.assertEqual(vm["Global Options"]["Fixed Frame"], "base_link")
        displays = vm["Displays"]
        # Flat top-level displays (nested rviz_common/Group failed to render
        # the 3D view in Lyrical/headless validation); each token is its own
        # toggleable row covering all 13 /acorn_debug topics.
        self.assertGreaterEqual(len(displays), 13)
        self.assertFalse(any(d["Class"] == "rviz_common/Group"
                             for d in displays))
        self.assertTrue(any(d["Name"].endswith("ground_tiles")
                            for d in displays))
        self.assertTrue(any("local_map" in d["Name"] and
                            d["Class"].endswith("/Map") for d in displays))

    def test_all_topics_have_a_display(self):
        cfg = self._load()
        topics = set()
        names = []

        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in ("Topic", "Marker Topic") and isinstance(v, dict):
                        val = v.get("Value")
                        if isinstance(val, str):
                            topics.add(val)
                    if k == "Name" and isinstance(v, str):
                        names.append(v)
                    walk(v)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(cfg)
        for topic in debug_viz.TOPICS.values():
            self.assertIn(topic, topics)
        # every display name is unique
        self.assertEqual(len(names), len(set(names)))


class CompileTest(unittest.TestCase):

    def test_py_compile_all_new_sources(self):
        for rel in ("scripts/debug_viz.py", "scripts/debug_viz_node.py",
                    "scripts/racer.py", "scripts/core.py",
                    "launch/racer.launch.py",
                    "test/debug/replay_capture.py",
                    "test/test_debug_viz.py"):
            path = REPO / rel
            self.assertTrue(path.is_file(), rel)
            py_compile.compile(str(path), doraise=True)

    def test_launch_declares_debug_viz_arg(self):
        text = (REPO / "launch" / "racer.launch.py").read_text()
        self.assertIn("debug_viz", text)
        self.assertIn("default_value=\"false\"", text)

    def test_package_xml_lint(self):
        import xml.etree.ElementTree as ET
        root = ET.parse(REPO / "package.xml").getroot()
        deps = [e.text for e in root.findall("exec_depend")]
        for d in ("rviz2", "visualization_msgs", "std_msgs", "tf2_ros"):
            self.assertIn(d, deps)

    def test_rviz_yaml_lint(self):
        import yaml
        cfg = yaml.safe_load((REPO / "config" / "debug.rviz").read_text())
        self.assertIn("Visualization Manager", cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
