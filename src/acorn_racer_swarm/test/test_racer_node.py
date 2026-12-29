#!/usr/bin/env python3
"""Offline (no ROS, no docker) tests for scripts/racer.py node behaviour.

The 2026-12-23 startup-hang incident: the node runs with ``use_sim_time=True``
and its publish loop was a sim-clock timer.  When Gazebo published sensors
but no ``/clock`` messages, the timer (and the ``get_clock()``-throttled log)
froze after the very first cmd line and the run never published again.

These tests pin the fix:
* the publish timer is created with a STEADY_TIME (wall) clock;
* ``/cmd_vel`` is published (20 Hz wall) while clouds+odom flow and NO
  ``/clock`` exists;
* nothing is published before the warmup clouds arrive;
* log throttling, the stale-brake, the startup watchdog and the parse/stall
  diagnostics all use ``time.monotonic``, so they work with a frozen sim
  clock;
* silent exception swallowing in the cloud callback is gone: parse errors,
  drops and conversions are counted and the first failures are logged
  (throttled on wall clock).

ROS modules are replaced by fakes injected into ``sys.modules`` before
``racer`` is imported, so the file runs with plain CPython + numpy only.

Run: python3 test/test_racer_node.py  (or under pytest)
"""

from __future__ import annotations

import enum
import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "test"))

import numpy as np  # noqa: E402

import test_core  # noqa: E402  (reuse ground-cloud helpers, pure core)

DECODE_CONTROL = {
    # "decoder"(msg) -> ndarray (N, 3) in the lidar frame, or "raises".
    "decoder": lambda msg: None,
    "raises": None,
}


# -- fake ROS layer -----------------------------------------------------------

class ClockType(enum.Enum):
    UNSPECIFIED = 0
    SYSTEM_TIME = 1
    STEADY_TIME = 2
    ROS_TIME = 3


class ReliabilityPolicy(enum.Enum):
    RELIABLE = 1
    BEST_EFFORT = 2


class HistoryPolicy(enum.Enum):
    KEEP_LAST = 1
    KEEP_ALL = 2


class DurabilityPolicy(enum.Enum):
    VOLATILE = 1
    TRANSIENT_LOCAL = 2


class QoSProfile:
    def __init__(self, depth=10, history=None, reliability=None,
                 durability=None):
        self.depth = depth
        self.history = history
        self.reliability = reliability
        self.durability = durability


SENSOR_QOS = QoSProfile(
    depth=5, history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE)


class Clock:
    def __init__(self, clock_type=ClockType.STEADY_TIME):
        self.clock_type = clock_type


class Timer:
    """Stands in for rclpy.timer.Timer (callback, period, *, clock, context)."""

    def __init__(self, callback, period, *, clock=None, context=None):
        self.callback = callback
        self.period = period
        self.clock = clock
        self.context = context
        self.clock_type = getattr(clock, "clock_type", None)


class FakeLogger:
    def __init__(self):
        self.records = []  # (level, message)

    def info(self, message):
        self.records.append(("info", message))

    def warning(self, message):
        self.records.append(("warning", message))

    def error(self, message):
        self.records.append(("error", message))

    def debug(self, message):
        self.records.append(("debug", message))

    def count(self, level=None, contains=None):
        return sum(
            1 for lv, msg in self.records
            if (level is None or lv == level)
            and (contains is None or contains in msg)
        )


class FakePublisher:
    def __init__(self, topic):
        self.topic = topic
        self.published = []  # (wall_time, Twist)

    def publish(self, message):
        self.published.append((time.monotonic(), message))


class _NodeClock:
    """The node's ROS clock: frozen unless the test advances _sim_time_s."""

    def __init__(self, node):
        self._node = node

    def now(self):
        return int(self._node._sim_time_s * 1e9)


class FakeNode:
    """Minimal stand-in for rclpy.node.Node (the parts racer.py uses)."""

    def __init__(self, name, *args, **kwargs):
        self._name = name
        if not hasattr(self, "_timers"):
            self._timers = []
        if not hasattr(self, "_subs"):
            self._subs = []
        if not hasattr(self, "_pubs"):
            self._pubs = {}
        if not hasattr(self, "_log"):
            self._log = FakeLogger()
        if not hasattr(self, "_params"):
            self._params = {}
        if not hasattr(self, "_sim_time_s"):
            self._sim_time_s = 1798024695.0
        if not hasattr(self, "_context"):
            self._context = SimpleNamespace()
        if not hasattr(self, "_pub_infos"):
            self._pub_infos = [SimpleNamespace(qos_profile=SimpleNamespace(
                reliability=ReliabilityPolicy.RELIABLE))]

    # -- introspection helpers used by the tests ---------------------------
    @property
    def timers(self):
        return self._timers

    @property
    def subs(self):
        return self._subs

    @property
    def pubs(self):
        return self._pubs

    @property
    def logger(self):
        return self._log

    # -- rclpy.node.Node API surface used by racer.py ----------------------
    def get_logger(self):
        return self._log

    def get_clock(self):
        return _NodeClock(self)

    def declare_parameter(self, name, default=None):
        return SimpleNamespace(value=self._params.get(name, default))

    def create_publisher(self, msg_type, topic, depth=10):
        pub = FakePublisher(topic)
        self._pubs[topic] = pub
        return pub

    def create_subscription(self, msg_type, topic, callback, qos=None):
        sub = SimpleNamespace(topic=topic, callback=callback, qos=qos)
        self._subs.append(sub)
        return sub

    def destroy_subscription(self, sub):
        if sub in self._subs:
            self._subs.remove(sub)

    def get_publishers_info_by_topic(self, topic):
        return list(self._pub_infos)

    def create_timer(self, period, callback, callback_group=None,
                     clock=None, autostart=True):
        timer = Timer(callback, period, clock=clock)
        self._timers.append(timer)
        return timer

    def add_timer(self, timer):
        self._timers.append(timer)

    def get_context(self):
        return self._context

    def destroy_node(self):
        pass


class Twist:
    def __init__(self):
        self.linear = SimpleNamespace(x=0.0)
        self.angular = SimpleNamespace(z=0.0)


class Odometry:
    def __init__(self, x=0.0, y=0.0, w=1.0):
        self.pose = SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=x, y=y, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=w),
            )
        )


class Imu:
    pass


class PointCloud2:
    def __init__(self, stamp_s=1798024700.0):
        sec = int(stamp_s)
        ns = int(round((stamp_s - sec) * 1e9))
        self.header = SimpleNamespace(
            stamp=SimpleNamespace(sec=sec, nanosec=ns)
        )


def _read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=False,
                       **kwargs):
    if DECODE_CONTROL["raises"] is not None:
        raise DECODE_CONTROL["raises"]
    return DECODE_CONTROL["decoder"](msg)


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def install_fakes():
    """Put the fake ROS modules into sys.modules; return (saved, fakes)."""
    saved = {}
    fakes = {}

    rclpy_mod = _module(
        "rclpy",
        init=lambda args=None: None,
        ok=lambda: True,
        shutdown=lambda: None,
        spin=lambda node: None,
    )
    fakes["rclpy"] = rclpy_mod
    fakes["rclpy.clock"] = _module("rclpy.clock", ClockType=ClockType, Clock=Clock)
    fakes["rclpy.node"] = _module("rclpy.node", Node=FakeNode)
    fakes["rclpy.qos"] = _module(
        "rclpy.qos",
        qos_profile_sensor_data=SENSOR_QOS,
        QoSProfile=QoSProfile,
        ReliabilityPolicy=ReliabilityPolicy,
        HistoryPolicy=HistoryPolicy,
        DurabilityPolicy=DurabilityPolicy,
    )
    fakes["rclpy.timer"] = _module("rclpy.timer", Timer=Timer)
    fakes["rclpy.executors"] = _module(
        "rclpy.executors",
        ExternalShutdownException=type("ExternalShutdownException",
                                       (Exception,), {}),
    )
    fakes["geometry_msgs"] = _module("geometry_msgs")
    fakes["geometry_msgs.msg"] = _module("geometry_msgs.msg", Twist=Twist)
    fakes["nav_msgs"] = _module("nav_msgs")
    fakes["nav_msgs.msg"] = _module("nav_msgs.msg", Odometry=Odometry)
    fakes["sensor_msgs"] = _module("sensor_msgs")
    fakes["sensor_msgs.msg"] = _module(
        "sensor_msgs.msg", Imu=Imu, PointCloud2=PointCloud2
    )
    fakes["sensor_msgs_py"] = _module("sensor_msgs_py")
    fakes["sensor_msgs_py.point_cloud2"] = _module(
        "sensor_msgs_py.point_cloud2", read_points_numpy=_read_points_numpy
    )

    # attribute links so `import rclpy; rclpy.clock` style access also works
    for parent, child in (
        ("rclpy", "rclpy.clock"), ("rclpy", "rclpy.node"),
        ("rclpy", "rclpy.qos"), ("rclpy", "rclpy.timer"),
        ("rclpy", "rclpy.executors"),
        ("geometry_msgs", "geometry_msgs.msg"),
        ("nav_msgs", "nav_msgs.msg"),
        ("sensor_msgs", "sensor_msgs.msg"),
        ("sensor_msgs_py", "sensor_msgs_py.point_cloud2"),
    ):
        setattr(fakes[parent], child.rsplit(".", 1)[-1], fakes[child])

    for name in list(fakes):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = fakes[name]
    return saved, fakes


def uninstall_fakes(saved, fakes):
    for name in fakes:
        if saved.get(name) is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved[name]
    sys.modules.pop("racer", None)


def open_space_cloud():
    """Lidar-frame flat-ground cloud -> controller drives full speed."""
    import core as _core  # real controller core (scripts dir on sys.path)

    robot_ground = test_core.make_ground_cloud(
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [-2.0, -1.0, 0.0, 1.0, 2.0],
    )
    return test_core.inverse_mount_points(robot_ground, _core.LidarMount())


SAVED = None
RACER_MODULE = None


def setUpModule():
    global SAVED, RACER_MODULE
    SAVED, _ = install_fakes()
    RACER_MODULE = __import__("racer")


def tearDownModule():
    global SAVED
    if SAVED is not None:
        uninstall_fakes(SAVED, {
            name: sys.modules[name] for name in list(sys.modules)
            if name in (
                "rclpy", "rclpy.clock", "rclpy.node", "rclpy.qos",
                "rclpy.timer", "rclpy.executors",
                "geometry_msgs", "geometry_msgs.msg",
                "nav_msgs", "nav_msgs.msg",
                "sensor_msgs", "sensor_msgs.msg",
                "sensor_msgs_py", "sensor_msgs_py.point_cloud2",
            )
        })
        SAVED = None


def make_racer(overrides=None):
    """Construct SwarmRacer; optionally override parameters first."""
    node = RACER_MODULE.SwarmRacer.__new__(RACER_MODULE.SwarmRacer)
    FakeNode.__init__(node, "acorn_racer_swarm")
    if overrides:
        node._params = dict(overrides)
    RACER_MODULE.SwarmRacer.__init__(node)
    return node


def feed(node, clouds=None, odom=None):
    """Deliver messages straight to the node's callbacks (as DDS would)."""
    for sub in node.subs:
        if sub.topic == "/ouster/points":
            for stamp in (clouds or []):
                sub.callback(PointCloud2(stamp_s=stamp))
        elif sub.topic == "/odom":
            for x, y in (odom or []):
                sub.callback(Odometry(x=x, y=y))


def fire_timer(node, times=1):
    """Simulate the executor firing the (single) publish timer."""
    assert len(node.timers) == 1, f"expected 1 timer, got {len(node.timers)}"
    for _ in range(times):
        node.timers[0].callback()


def good_cloud_decoder(stamp_base=1798024700.0):
    DECODE_CONTROL["raises"] = None
    DECODE_CONTROL["decoder"] = lambda msg: open_space_cloud()


# -- tests --------------------------------------------------------------------

class SteadyTimerTests(unittest.TestCase):
    def test_publish_timer_uses_steady_clock(self):
        node = make_racer()
        (timer,) = node.timers
        self.assertEqual(timer.clock_type, ClockType.STEADY_TIME)
        self.assertAlmostEqual(timer.period, 0.05)
        self.assertIs(timer.callback.__self__, node)
        self.assertEqual(timer.callback.__name__, "_publish_command")

    def test_explicit_steady_clock_passed_to_create_timer(self):
        # Lyrical API: Node.create_timer(..., clock=Clock(clock_type=...)).
        node = make_racer()
        (timer,) = node.timers
        self.assertIsInstance(timer.clock, Clock)
        self.assertEqual(timer.clock.clock_type, ClockType.STEADY_TIME)

    def test_debug_viz_off_by_default_no_extra_publishers(self):
        node = make_racer()
        self.assertFalse(node._debug_enabled)
        self.assertIsNone(node._debug_pub)
        self.assertIsNone(node._debug_viz)
        self.assertEqual(sorted(node.pubs.keys()), ["/cmd_vel"])

    def test_exactly_one_timer_and_expected_subscriptions(self):
        node = make_racer()
        self.assertEqual(len(node.timers), 1)
        topics = sorted(sub.topic for sub in node.subs)
        self.assertEqual(topics, ["/imu/data", "/odom", "/ouster/points"])
        self.assertIn("/cmd_vel", node.pubs)


class ClocklessOperationTests(unittest.TestCase):
    """The incident scenario: clouds+odom flow, /clock never advances."""

    def setUp(self):
        good_cloud_decoder()
        self.node = make_racer()
        self.frozen_clock = self.node._sim_time_s
        self.pub = self.node.pubs["/cmd_vel"]

    def test_publishes_cmd_vel_without_clock(self):
        feed(self.node, clouds=[self.frozen_clock + i * 0.1 for i in range(3)],
             odom=[(0.0, 0.0), (0.5, 0.0)])
        fire_timer(self.node, times=5)
        self.assertGreaterEqual(len(self.pub.published), 5)
        v, w = self.node.controller.last_command
        last = self.pub.published[-1][1]
        self.assertGreater(v, 1.0)  # open space: controller wants to drive
        self.assertEqual(last.linear.x, float(v))
        self.assertEqual(last.angular.z, float(w))
        # The sim clock never moved ...
        self.assertEqual(self.node._sim_time_s, self.frozen_clock)

    def test_no_publish_before_warmup(self):
        fire_timer(self.node, times=20)
        self.assertEqual(len(self.pub.published), 0)
        feed(self.node, clouds=[self.frozen_clock + 0.1,
                               self.frozen_clock + 0.2])
        fire_timer(self.node, times=10)
        self.assertEqual(len(self.pub.published), 0)  # still only 2 clouds

    def test_warmup_opens_publish(self):
        feed(self.node, clouds=[self.frozen_clock + 0.1])
        fire_timer(self.node, times=3)
        self.assertEqual(len(self.pub.published), 0)
        feed(self.node, clouds=[self.frozen_clock + 0.2,
                                self.frozen_clock + 0.3])
        fire_timer(self.node, times=3)
        self.assertEqual(len(self.pub.published), 3)

    def test_publish_rate_follows_wall_clock(self):
        feed(self.node, clouds=[self.frozen_clock + i * 0.1 for i in range(3)])
        start = time.monotonic()
        fired = 0
        while time.monotonic() - start < 0.4:
            fire_timer(self.node)
            fired += 1
            time.sleep(0.05)
        # 0.4 s wall at ~20 Hz: every fire publishes, rate is wall-bound.
        self.assertGreaterEqual(fired, 6)
        self.assertLessEqual(fired, 10)
        self.assertEqual(len(self.pub.published), fired)


class StaleBrakeTests(unittest.TestCase):
    def setUp(self):
        good_cloud_decoder()
        self.node = make_racer()
        self.pub = self.node.pubs["/cmd_vel"]
        self.t0 = self.node._sim_time_s

    def test_stale_brake_publishes_zero_with_frozen_clock(self):
        feed(self.node, clouds=[self.t0 + i * 0.1 for i in range(3)],
             odom=[(0.0, 0.0)])
        fire_timer(self.node, times=1)
        drive = self.pub.published[-1][1].linear.x
        self.assertGreater(drive, 0.0)
        # Cloud stream stopped: simulate it (wall clock only).
        self.node._last_cloud_wall = time.monotonic() - 999.0
        fire_timer(self.node, times=1)
        brake = self.pub.published[-1][1]
        self.assertEqual(brake.linear.x, 0.0)
        self.assertEqual(brake.angular.z, 0.0)

    def test_stale_limit_comes_from_params(self):
        self.assertGreaterEqual(self.node._stale_limit, 0.8)


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.node = make_racer(overrides={"error_log_interval_s": 0.5,
                                          "status_log_interval_s": 5.0})
        self.pub = self.node.pubs["/cmd_vel"]

    def test_parse_errors_counted_and_logged_throttled(self):
        DECODE_CONTROL["raises"] = ValueError("unrecognized field type")
        DECODE_CONTROL["decoder"] = lambda msg: None
        t0 = 1798024700.0
        feed(self.node, clouds=[t0 + i * 0.1 for i in range(10)])
        self.assertEqual(self.node._received, 10)
        self.assertEqual(self.node._parse_errors, 10)
        self.assertEqual(self.node._converted, 0)
        self.assertEqual(self.node._dropped, 0)
        self.assertFalse(self.node._have_cloud)
        fire_timer(self.node, times=5)
        self.assertEqual(len(self.pub.published), 0)
        warnings = self.node.logger.count(
            level="warning", contains="cloud decode failed"
        )
        self.assertGreaterEqual(warnings, 1)
        self.assertLessEqual(warnings, 2)  # first + at most one retry window

    def test_empty_and_malformed_clouds_counted_as_dropped(self):
        t0 = 1798024700.0
        DECODE_CONTROL["raises"] = None
        DECODE_CONTROL["decoder"] = lambda msg: None  # empty
        feed(self.node, clouds=[t0, t0 + 0.1])
        self.assertEqual(self.node._dropped, 2)
        # 1-D array: malformed (read_points_numpy always yields an ndarray)
        DECODE_CONTROL["decoder"] = lambda msg: np.asarray([1.0, 2.0])
        feed(self.node, clouds=[t0 + 0.2])
        self.assertEqual(self.node._dropped, 3)
        self.assertFalse(self.node._have_cloud)

    def test_counters_consistent_after_mixed_stream(self):
        DECODE_CONTROL["raises"] = None
        DECODE_CONTROL["decoder"] = lambda msg: open_space_cloud()
        t0 = 1798024700.0
        feed(self.node, clouds=[t0, t0 + 0.1])
        DECODE_CONTROL["raises"] = RuntimeError("buffer overrun")
        feed(self.node, clouds=[t0 + 0.2])
        DECODE_CONTROL["raises"] = None
        DECODE_CONTROL["decoder"] = lambda msg: None
        feed(self.node, clouds=[t0 + 0.3])
        DECODE_CONTROL["decoder"] = lambda msg: open_space_cloud()
        feed(self.node, clouds=[t0 + 0.4, t0 + 0.5])
        self.assertEqual(
            (self.node._received, self.node._converted,
             self.node._parse_errors, self.node._dropped),
            (6, 4, 1, 1),  # 2+2 good clouds reach the controller
        )
        self.assertTrue(self.node._have_cloud)

    def test_startup_watchdog_warns_when_no_cloud_arrives(self):
        node = make_racer(overrides={"cloud_start_timeout_s": 0.1,
                                     "status_log_interval_s": 0.2})
        time.sleep(0.15)
        fire_timer(node, times=3)
        warned = node.logger.count(
            level="warning", contains="startup watch: no valid cloud"
        )
        self.assertGreaterEqual(warned, 1)
        self.assertEqual(len(node.pubs["/cmd_vel"].published), 0)
        # ... and it stays diagnostic: no restart, no publish, node alive.
        self.assertFalse(node._have_cloud)

    def test_publish_stall_check_warns_when_timer_never_fires(self):
        node = make_racer(overrides={"status_log_interval_s": 0.1})
        good_cloud_decoder()
        t0 = 1798024700.0
        feed(node, clouds=[t0 + i * 0.1 for i in range(3)])
        fire_timer(node, times=1)  # one healthy publish
        self.assertGreater(len(node.pubs["/cmd_vel"].published), 0)
        # Timer dies: pretend no publish for a long wall time ...
        node._last_publish_wall = time.monotonic() - 999.0
        feed(node, clouds=[t0 + 1.0])  # ... but clouds keep arriving.
        warned = node.logger.count(
            level="warning", contains="publish loop stalled"
        )
        self.assertGreaterEqual(warned, 1)

    def test_cmd_log_throttled_on_wall_clock(self):
        node = make_racer()
        good_cloud_decoder()
        t0 = 1798024700.0
        feed(node, clouds=[t0 + i * 0.01 for i in range(6)])
        logged = node.logger.count(level="info", contains="cmd=(")
        self.assertEqual(logged, 1)  # first always, rest throttled at 1 s


class LogThrottleUsesMonotonicTests(unittest.TestCase):
    def test_logging_survives_frozen_clock(self):
        node = make_racer()
        good_cloud_decoder()
        frozen = node._sim_time_s
        feed(node, clouds=[frozen + i * 0.01 for i in range(4)])
        self.assertEqual(node._sim_time_s, frozen)  # clock never advanced
        self.assertGreaterEqual(
            node.logger.count(level="info", contains="cmd=("), 1
        )


class CloudQoSReliableDepth1Tests(unittest.TestCase):
    """The Gazebo bridge offers RELIABLE; best effort loses clouds."""

    def test_cloud_subscription_is_reliable_depth1_volatile(self):
        node = make_racer()
        sub = node.cloud_sub
        self.assertEqual(sub.topic, "/ouster/points")
        self.assertEqual(sub.qos.depth, 1)
        self.assertEqual(sub.qos.history, HistoryPolicy.KEEP_LAST)
        self.assertEqual(sub.qos.reliability, ReliabilityPolicy.RELIABLE)
        self.assertEqual(sub.qos.durability, DurabilityPolicy.VOLATILE)
        self.assertEqual(node._cloud_qos_mode, "reliable")

    def test_reliable_publisher_keeps_reliable_subscription(self):
        node = make_racer()
        fire_timer(node, times=2)
        self.assertEqual(node._cloud_qos_mode, "reliable")
        cloud_subs = [s for s in node.subs if s.topic == "/ouster/points"]
        self.assertEqual(len(cloud_subs), 1)

    def test_best_effort_publisher_falls_back_to_one_best_effort_sub(self):
        node = make_racer(overrides={"cloud_qos_fallback_s": 0.01})
        node._pub_infos = [SimpleNamespace(qos_profile=SimpleNamespace(
            reliability=ReliabilityPolicy.BEST_EFFORT))]
        old = node.cloud_sub
        old_cb = old.callback
        fire_timer(node, times=1)
        self.assertEqual(node._cloud_qos_mode, "best_effort")
        cloud_subs = [s for s in node.subs if s.topic == "/ouster/points"]
        self.assertEqual(len(cloud_subs), 1)
        self.assertIsNot(cloud_subs[0], old)
        self.assertEqual(cloud_subs[0].qos.reliability,
                         ReliabilityPolicy.BEST_EFFORT)
        # A stale callback queued on the removed reliable subscription is
        # dropped (epoch guard): never two cloud subscribers process.
        before = node._received
        old_cb(PointCloud2(stamp_s=1798024700.0))
        self.assertEqual(node._received, before)

    def test_silent_reliable_stream_also_falls_back(self):
        node = make_racer(overrides={"cloud_qos_fallback_s": 0.01})
        good_cloud_decoder()
        t0 = 1798024700.0
        feed(node, clouds=[t0])
        self.assertEqual(node._received, 1)
        node._last_cloud_wall = time.monotonic() - 999.0
        node._qos_check_wall = 0.0
        fire_timer(node, times=1)
        self.assertEqual(node._cloud_qos_mode, "best_effort")
        self.assertEqual(
            len([s for s in node.subs if s.topic == "/ouster/points"]), 1)


class CmdLogSuffixTests(unittest.TestCase):
    """B1-v2: the ON-only telemetry blocks in the 1 Hz cmd log line.

    The line keeps the legacy core format byte-identical; the one-shot
    and cumulative tokens are appended as an ``extra`` suffix in a
    fixed order: the start-escape guard block, the anchor-static block
    (shas/shag/shagc/shasc), then the early-boundary block
    (eg/eb/ebf/ebc/egc/ebac/ebcc), and finally the ON-only ``ncf``
    marker (only present on NO_CLOUD fallback frames).  A node with
    every switch OFF logs the byte-identical pre-B1-v2 line (no
    suffix), even when the debug dict carries the telemetry keys --
    the blocks are gated on the NODE switches, not on dict presence."""

    BASE_LINE = ("cmd=(0.10, 0.20) pose=(0.00, 0.00, 0.00) dbg "
                 "n=- L=- R=- k=- kc=- free=- v=- w=- gs=- "
                 "shw=- shsw=- shc=- shb=- rec=- rn=- rhold=- rb=- "
                 "rc=- roy=- esc=- escx=- shd=- dist=0.0")

    @staticmethod
    def _log_line(node, debug):
        node.controller.last_command = (0.10, 0.20)
        node.controller.last_debug = dict(debug)
        node._maybe_log()
        infos = [msg for (level, msg) in node.logger.records
                 if level == "info"]
        assert infos, "no info record emitted"
        return infos[-1]

    def test_anchor_block_carries_cumulative_counters(self):
        # The default node: guard ON, anchor ON, EB OFF.
        node = make_racer()
        debug = {"gg": 1, "mr": 0, "sg": 1, "rowok": 2, "lost": 0,
                 "ret": -1, "cb": 0, "sd": 0,
                 "shas": 1, "shag": 0, "shagc": 3, "shasc": 2}
        line = self._log_line(node, debug)
        self.assertEqual(
            line,
            self.BASE_LINE
            + " gg=1 mr=0 sg=1 rowok=2 lost=0 ret=-1 cb=0 sd=0"
            + " shas=1 shag=0 shagc=3 shasc=2",
            "anchor-ON node: the anchor block must carry the "
            "cumulative shagc/shasc counters after shas/shag")
        self.assertNotIn(" eg=", line,
                         "anchor-ON node: no EB block without the "
                         "early_boundary_enable switch")

    def test_eb_block_between_anchor_and_ncf(self):
        node = make_racer(overrides={"early_boundary_enable": True})
        debug = {"gg": 0, "mr": 1, "sg": 1, "rowok": 3, "lost": 1,
                 "ret": 0, "cb": 1, "sd": 1,
                 "shas": 0, "shag": 1, "shagc": 1, "shasc": 4,
                 "eg": 1, "eb": 1, "ebf": 3.0, "ebc": 1,
                 "egc": 9, "ebac": 2, "ebcc": 1,
                 "ncf": 1}
        line = self._log_line(node, debug)
        expected_extra = (" gg=0 mr=1 sg=1 rowok=3 lost=1 ret=0 cb=1 sd=1"
                          " shas=0 shag=1 shagc=1 shasc=4"
                          " eg=1 eb=1 ebf=3.0 ebc=1 egc=9 ebac=2 ebcc=1"
                          " ncf=1")
        self.assertEqual(line, self.BASE_LINE + expected_extra,
                         "EB-ON node: the EB block (eg/eb/ebf/ebc/"
                         "egc/ebac/ebcc) must sit between the anchor "
                         "block and the ncf marker")
        self.assertLess(line.index("shasc=4"), line.index(" eg=1"))
        self.assertLess(line.index("ebcc=1"), line.index(" ncf=1"))

    def test_fully_off_line_stays_byte_identical(self):
        node = make_racer(overrides={
            "start_escape_guard_enable": False,
            "sheep_anchor_static_enable": False,
            "early_boundary_enable": False})
        # The debug dict carries every telemetry key -- the line must
        # still be the plain pre-B1-v2 format (gated on the node
        # switches, not on dict presence).
        debug = {"shas": 1, "shag": 1, "shagc": 5, "shasc": 6,
                 "eg": 1, "eb": 1, "ebf": 4.0, "ebc": 1,
                 "egc": 9, "ebac": 2, "ebcc": 3}
        line = self._log_line(node, debug)
        self.assertEqual(line, self.BASE_LINE,
                         "all-OFF node: the cmd log line must stay "
                         "byte-identical (no gg/anchor/EB suffix, no "
                         "ncf marker)")


if __name__ == "__main__":
    unittest.main()
