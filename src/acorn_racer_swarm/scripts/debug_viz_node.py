#!/usr/bin/env python3
"""ROS binding for the /acorn_debug/* visualization display.

Turns the plain message specs produced by :mod:`debug_viz` into real ROS
messages and publishes them on the given (duck-typed) node. This module is
safe to import without ROS installed (all message imports are lazy); only
``main``-time use needs ``rclpy``.

Usage in the controller (proposed minimal hook, see package README):

    self._debug_enabled = bool(self.declare_parameter("debug_viz", False).value)
    ...
    if self._debug_enabled:                      # OFF in every scored run
        self._debug = debug_viz_node.DebugPublisher(self, enabled=True)
        self._debug.create_publishers()          # NO TF, ever (live path)
    ...
    # after each controller.process(...) frame:
    if self._debug is not None:
        snap = debug_viz.build_snapshot(self.controller, stamp=now, ...)
        self._debug.publish(snap)

Guarantees (unit-tested with a mock node):
* ``enabled=False`` (or ``DebugPublisher`` never constructed): no publisher
  objects are created, nothing is ever published.
* TF isolation: the LIVE :class:`DebugPublisher` publishes no
  ``TransformStamped`` and owns no TF broadcaster -- the live TF tree
  (``acorn_drive_node`` odom -> base_footprint + URDF base_footprint ->
  base_link) is used as-is and must never gain a second parent. Only
  :class:`ReplayTFPublisher` (the simulator-less capture replay) publishes
  its single local ``odom -> base_link`` edge.
* The display is one-way: the publishers never feed the controller.
"""

from __future__ import annotations

import math
from typing import Any, Optional

try:  # same-directory layout (installed scripts live in one prefix)
    from . import debug_viz  # type: ignore
except ImportError:  # pragma: no cover - direct script mode
    import debug_viz  # type: ignore


# ---------------------------------------------------------------------------
# Message type registry (lazy imports; no ROS needed to import this module)
# ---------------------------------------------------------------------------

_MSG_IMPORTS: dict[str, tuple[str, str]] = {
    "MarkerArray": ("visualization_msgs.msg", "MarkerArray"),
    "Path": ("nav_msgs.msg", "Path"),
    "OccupancyGrid": ("nav_msgs.msg", "OccupancyGrid"),
    "PointCloud2": ("sensor_msgs.msg", "PointCloud2"),
}

_MARKER_TYPES = {
    "SPHERE": 2,
    "LINE_LIST": 5,
    "POINTS": 0,
    "CUBE": 1,
    "TEXT_VIEW_FRAMED": 8,
}

_PC2_DTYPES = {"FLOAT32": 7}


def _msg_class(msg_type: str):
    mod_name, cls_name = _MSG_IMPORTS[msg_type]
    import importlib
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def _stamp(node: Any, sec: float):
    """Build a builtin_interfaces/Time from a fractional second."""
    from builtin_interfaces.msg import Time
    t = Time()
    t.sec = int(sec)
    t.nanosec = int(round((sec - int(sec)) * 1e9))
    if t.nanosec >= 1_000_000_000:
        t.sec += 1
        t.nanosec -= 1_000_000_000
    return t


def _header(node: Any, frame: str, sec: float) -> Any:
    from std_msgs.msg import Header
    h = Header()
    h.stamp = _stamp(node, sec)
    h.frame_id = frame
    return h


def _point(p: tuple[float, float, float]) -> Any:
    from geometry_msgs.msg import Point
    out = Point()
    out.x, out.y, out.z = float(p[0]), float(p[1]), float(p[2])
    return out


def _quat(q: tuple[float, float, float, float]) -> Any:
    from geometry_msgs.msg import Quaternion
    out = Quaternion()
    out.x, out.y, out.z, out.w = (float(v) for v in q)
    return out


def _vec3(v: tuple[float, float, float]) -> Any:
    from geometry_msgs.msg import Vector3
    out = Vector3()
    out.x, out.y, out.z = float(v[0]), float(v[1]), float(v[2])
    return out


def _color(c: tuple[float, float, float, float]) -> Any:
    # visualization_msgs Marker.color uses std_msgs/ColorRGBA (Lyrical).
    from std_msgs.msg import ColorRGBA
    out = ColorRGBA()
    out.r, out.g, out.b, out.a = (float(x) for x in c)
    return out


def build_ros_message(node: Any, spec: "debug_viz.TopicMessage") -> Any:
    """Convert one plain :class:`debug_viz.TopicMessage` spec into the
    corresponding ROS message object (header stamped, frame set)."""
    cls = _msg_class(spec.msg_type)
    payload = spec.payload

    if spec.msg_type == "MarkerArray":
        from visualization_msgs.msg import Marker
        msg = cls()
        sec = payload.get("stamp", None)
        if sec is None:
            sec = node.get_clock().now().nanoseconds * 1e-9
        sec = float(sec)
        for m in payload["markers"]:
            mk = Marker()
            mk.header = _header(node, spec.frame, sec)
            mk.action = int(m.get("action", 0))
            mk.ns = str(m.get("ns", ""))
            mk.id = int(m.get("id", 0))
            mk.type = _MARKER_TYPES.get(str(m.get("type", "SPHERE")), 2)
            mk.pose.position = _point(m.get("pose", (0.0, 0.0, 0.0)))
            mk.pose.orientation = _quat(m.get("pose_quat", (0.0, 0.0, 0.0, 1.0)))
            mk.scale = _vec3(m.get("scale", (1.0, 1.0, 1.0)))
            mk.color = _color(m.get("color", (0.0, 0.0, 0.0, 0.0)))
            mk.text = str(m.get("text", ""))
            if "points" in m and m["points"]:
                for p in m["points"]:
                    mk.points.append(_point(p))
            if "line_width" in m:
                # visualization_msgs/Marker has no lineWidth (ROS1/legacy
                # property): line-strip thickness is scale.x in metres.
                mk.scale.x = float(m["line_width"]) * 0.02
            msg.markers.append(mk)
        return msg

    if spec.msg_type == "Path":
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path as _Path
        msg = _Path()
        sec = payload.get("stamp", None)
        if sec is None:
            sec = node.get_clock().now().nanoseconds * 1e-9
        sec = float(sec)
        msg.header = _header(node, spec.frame, sec)
        for p in payload["points"]:
            ps = PoseStamped()
            ps.header = _header(node, spec.frame, sec)
            ps.pose.position = _point((float(p[0]), float(p[1]),
                                       float(p[2] if len(p) > 2 else 0.0)))
            ps.pose.orientation = _quat((0.0, 0.0, 0.0, 1.0))
            msg.poses.append(ps)
        return msg

    if spec.msg_type == "OccupancyGrid":
        from nav_msgs.msg import OccupancyGrid
        msg = OccupancyGrid()
        sec = node.get_clock().now().nanoseconds * 1e-9
        msg.header = _header(node, spec.frame, sec)
        msg.info.map_load_time = _stamp(node, sec)
        from geometry_msgs.msg import Pose
        origin = Pose()
        origin.position = _point(payload["origin"])
        origin.orientation = _quat((0.0, 0.0, 0.0, 1.0))
        msg.info.origin = origin
        msg.info.width = int(payload["size"][0])
        msg.info.height = int(payload["size"][1])
        msg.info.resolution = float(payload["resolution"])
        msg.data = [int(v) for v in payload["data"]]
        return msg

    if spec.msg_type == "PointCloud2":
        from sensor_msgs.msg import PointCloud2, PointField
        msg = PointCloud2()
        sec = node.get_clock().now().nanoseconds * 1e-9
        msg.header = _header(node, spec.frame, sec)
        msg.height = int(payload["height"])
        msg.width = int(payload["width"])
        msg.is_bigendian = bool(payload.get("is_bigendian", False))
        msg.point_step = int(payload["point_step"])
        msg.row_step = int(payload["row_step"])
        msg.data = bytes(payload["data"])
        for name, offset in zip(payload["fields"], payload["offsets"]):
            f = PointField()
            f.name = str(name)
            f.offset = int(offset)
            f.datatype = _PC2_DTYPES["FLOAT32"]
            f.count = 1
            msg.fields.append(f)
        return msg

    raise ValueError(f"unknown debug message type: {spec.msg_type}")


# ---------------------------------------------------------------------------
# Node attachment
# ---------------------------------------------------------------------------

class DebugPublisher:
    """Owns the debug publishers for one node (LIVE debug path).

    ``enabled=False`` creates nothing (no publisher objects, no TF of any
    kind) and :meth:`publish` is a no-op. With ``enabled=True`` the full
    :data:`debug_viz.TOPICS` set is created.

    TF ISOLATION (important): this class deliberately has NO TF
    broadcaster and :meth:`publish` never publishes transforms. In the
    live tree ``acorn_drive_node`` already publishes
    ``odom -> base_footprint`` and the URDF defines
    ``base_footprint -> base_link``; a second debug ``odom -> base_link``
    edge would give ``base_link`` two parents and break TF in live/scored
    operation. The display frames (``base_link``, ``odom``) therefore ride
    on the EXISTING TF tree untouched. Only the simulator-less capture
    replay may publish its own local TF (see :class:`ReplayTFPublisher`).
    """

    def __init__(self, node: Any, *, enabled: bool = True,
                 frame: str = "base_link", odom_frame: str = "odom"):
        self._node = node
        self.enabled = bool(enabled)
        self._viz = debug_viz.DebugViz(
            enabled=self.enabled, frame=frame, odom_frame=odom_frame)
        self._pubs: dict[str, Any] = {}

    # -- setup (call once, after node creation) -----------------------------
    def create_publishers(self) -> int:
        if not self.enabled:
            return 0
        for name, topic in debug_viz.TOPICS.items():
            cls = _msg_class(debug_viz.MSG_TYPES[name])
            self._pubs[topic] = self._node.create_publisher(cls, topic, 10)
        return len(self._pubs)

    # -- per-frame ------------------------------------------------------------
    def publish(self, snap: "debug_viz.DebugSnapshot") -> int:
        """Convert and publish one snapshot; returns #messages published.

        Never publishes TF (see class docstring).
        """
        if not self.enabled:
            return 0
        specs = self._viz.publish(snap)
        for spec in specs:
            self._pubs[spec.topic].publish(
                build_ros_message(self._node, spec))
        return len(specs)


def _load_tf_classes():
    """Lazily load TF/geometry message classes (ROS only; replay path)."""
    # Dynamic TF broadcaster: the capture replay pose changes every frame,
    # so RViz must resolve the transform at each frame's message timestamp.
    from tf2_ros import TransformBroadcaster
    # ROS 2 TF messages: TFMessage lives in tf2_msgs; the per-transform
    # stamped message lives in geometry_msgs.msg (Lyrical).
    from geometry_msgs.msg import TransformStamped
    return TransformBroadcaster, TransformStamped


class ReplayTFPublisher:
    """Capture-replay-only static TF (simulator-less replay tree).

    The replay tree loads no URDF and runs no ``acorn_drive_node``, so the
    display frame ``base_link`` has no parent there: this class publishes
    the single LOCAL edge ``odom -> base_link`` needed by the replay
    display. It must NEVER be attached to a live debug node -- in the live
    tree that same edge would duplicate the parent of ``base_link``
    (``odom -> base_footprint`` + URDF ``base_footprint -> base_link``) and
    break TF. OFF in live; the live :class:`DebugPublisher` has no TF code
    at all.
    """

    PARENT_FRAME = "odom"
    CHILD_FRAME = "base_link"

    def __init__(self, node: Any):
        self._node = node
        self._broadcaster: Any = None

    def create(self) -> Any:
        broadcaster_cls, _ = _load_tf_classes()
        self._broadcaster = broadcaster_cls(self._node)
        return self._broadcaster

    def send(self, pose_odom: Any, stamp: float | None = None) -> None:
        """Publish the single local odom -> base_link edge for the pose.

        ``stamp`` (seconds) must match the capture/message time when given;
        otherwise RViz cannot resolve the replay TF at the point-cloud
        message timestamp.
        """
        if self._broadcaster is None:
            return
        _, TransformStamped = _load_tf_classes()
        x, y, yaw = (float(v) for v in pose_odom)
        ts = TransformStamped()
        ts.header.frame_id = self.PARENT_FRAME
        if stamp is not None:
            ts.header.stamp = _stamp(self._node, float(stamp))
        else:
            # Header.stamp is builtin_interfaces/Time; rclpy Time needs to_msg().
            ts.header.stamp = self._node.get_clock().now().to_msg()
        ts.child_frame_id = self.CHILD_FRAME
        ts.transform.translation.x = x
        ts.transform.translation.y = y
        ts.transform.translation.z = 0.0
        ts.transform.rotation.x = math.sin(yaw / 2.0)
        ts.transform.rotation.y = 0.0
        ts.transform.rotation.z = 0.0
        ts.transform.rotation.w = math.cos(yaw / 2.0)
        self._broadcaster.sendTransform(ts)


def main() -> None:  # pragma: no cover - dev entry point only
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Debug viz binding module; use "
        "test/debug/replay_capture.py to drive it offline.")
    parser.parse_args(sys.argv[1:])
    print("debug_viz_node: no standalone main; attach DebugPublisher to an "
          "rclpy node (see package README) or run test/debug/replay_capture.py",
          file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":  # pragma: no cover
    main()
