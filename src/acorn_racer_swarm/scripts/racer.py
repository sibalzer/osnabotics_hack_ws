#!/usr/bin/env python3
"""ROS 2 node wrapper for the ACORN race controller core."""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2

try:
    from . import core  # type: ignore
except ImportError:  # pragma: no cover - installed script mode
    import core  # type: ignore


class SwarmRacer(Node):
    def __init__(self):
        super().__init__("acorn_racer_swarm")

        self.mount = core.LidarMount(
            x=float(self.declare_parameter("lidar_x", 0.03839).value),
            y=float(self.declare_parameter("lidar_y", 0.0).value),
            z=float(self.declare_parameter("lidar_z", 0.49122).value),
            roll=float(self.declare_parameter("lidar_roll", 0.0).value),
            pitch=float(self.declare_parameter("lidar_pitch", 0.0872664626).value),
            yaw=float(self.declare_parameter("lidar_yaw", 0.0).value),
        )
        self.params = core.ControllerParams(
            max_speed=float(self.declare_parameter("max_speed", 3.0).value),
            max_turn_rate=float(self.declare_parameter("max_turn_rate", 3.5).value),
            max_range=float(self.declare_parameter("max_range", 12.0).value),
            path_half_width=float(self.declare_parameter("path_half_width", 0.32).value),
            max_heading_deg=float(self.declare_parameter("max_heading_deg", 110.0).value),
            steering_gain=float(self.declare_parameter("steering_gain", 3.5).value),
            stop_distance=float(self.declare_parameter("stop_distance", 0.90).value),
            slow_distance=float(self.declare_parameter("slow_distance", 3.5).value),
        )
        self.controller = core.ControllerCore(self.mount, self.params)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.cloud_sub = self.create_subscription(
            PointCloud2, "/ouster/points", self._cloud_callback, qos_profile_sensor_data
        )
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self._odom_callback, qos_profile_sensor_data
        )
        self.imu_sub = self.create_subscription(
            Imu, "/imu/data", self._imu_callback, qos_profile_sensor_data
        )

        self.pose = np.zeros(3)  # x, y, yaw (odom is planar, no z)
        self.last_cloud_time = None
        self._last_cloud_wall = None
        self._have_cloud = False
        self._stale_limit = max(0.8, self.params.stale_timeout)

        self.timer = self.create_timer(0.05, self._publish_command)
        self.get_logger().info(
            "Swarm racer ready (speed<=%.2f m/s, lidar range %.1f m)"
            % (self.params.max_speed, self.params.max_range)
        )

    def _odom_callback(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.pose[0] = msg.pose.pose.position.x
        self.pose[1] = msg.pose.pose.position.y
        self.pose[2] = math.atan2(siny, cosy)

    def _imu_callback(self, msg: Imu) -> None:
        # Retained for tilt/staleness-aware perception; orientation channels are
        # device-specific, so no hard assumption is made here yet.
        _ = msg

    def _cloud_callback(self, msg: PointCloud2) -> None:
        try:
            pts = point_cloud2.read_points_numpy(
                msg, field_names=("x", "y", "z"), skip_nans=False
            )
        except Exception:
            return
        if pts is None or pts.size == 0:
            return
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if now <= 0.0:
            now = self.get_clock().now().nanoseconds * 1e-9
        self.last_cloud_time = now
        self._last_cloud_wall = time.monotonic()
        sensor_points = np.asarray(pts, dtype=np.float64)
        if sensor_points.ndim != 2 or sensor_points.shape[1] < 3:
            return
        sensor_points = sensor_points[:, :3]
        self.controller.process(
            sensor_points,
            now,
            pose=(float(self.pose[0]), float(self.pose[1]), float(self.pose[2])),
        )
        self._have_cloud = True
        self._maybe_log()

    def _publish_command(self) -> None:
        if not self._have_cloud:
            # Avoid starting the evaluator's clock before sensor data arrives.
            return
        twist = Twist()
        if self._last_cloud_wall is None or (
            time.monotonic() - self._last_cloud_wall > self._stale_limit
        ):
            # Sensor stream stalled: brake rather than coast on a stale command.
            self.cmd_pub.publish(twist)
            return
        v, w = self.controller.last_command
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.cmd_pub.publish(twist)

    def _maybe_log(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if not hasattr(self, "_last_log"):
            self._last_log = now - 10.0
        if now - self._last_log < 1.0:
            return
        self._last_log = now
        v, w = self.controller.last_command
        d = self.controller.debug
        haz = d.get("haz")
        haz_txt = "-" if haz is None else "(%.2f,%.2f)" % haz
        hi = self.controller._hazard_info
        hi_txt = "-" if hi is None else "n%d,s%.2f" % (hi["count"], hi["span"])
        self.get_logger().info(
            "cmd=(%.2f, %.2f) pose=(%.2f, %.2f, %.2f) dbg obs=%s haz=%s hz=%s hi=%s wait=%s cclr=%.2f hd=%.2f bclr=%.2f L=%.1f R=%.1f"
            % (
                v,
                w,
                self.pose[0],
                self.pose[1],
                self.pose[2],
                d.get("obstacles", "-"),
                d.get("hazard", "-"),
                haz_txt,
                hi_txt,
                d.get("waiting", "-"),
                d.get("center_clear", 0.0),
                d.get("best_heading", 0.0),
                d.get("best_clear", 0.0),
                d.get("left", 0.0),
                d.get("right", 0.0),
            )
        )

    def stop(self) -> None:
        twist = Twist()
        self.cmd_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = SwarmRacer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
