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
            pitch=float(self.declare_parameter("lidar_pitch", 0.3490658504).value),
            yaw=float(self.declare_parameter("lidar_yaw", 0.0).value),
        )
        self.params = core.ControllerParams(
            max_speed=float(self.declare_parameter("max_speed", 3.0).value),
            max_turn_rate=float(self.declare_parameter("max_turn_rate", 2.5).value),
            max_range=float(self.declare_parameter("max_range", 12.0).value),
            path_half_width=float(self.declare_parameter("path_half_width", 0.32).value),
            max_heading_deg=float(self.declare_parameter("max_heading_deg", 90.0).value),
            steering_gain=float(self.declare_parameter("steering_gain", 1.6).value),
            steering_filter=float(self.declare_parameter("steering_filter", 0.55).value),
            stop_distance=float(self.declare_parameter("stop_distance", 0.90).value),
            slow_distance=float(self.declare_parameter("slow_distance", 3.5).value),
            side_weight=float(self.declare_parameter("side_weight", 0.80).value),
            continuity_weight=float(self.declare_parameter("continuity_weight", 0.50).value),
            side_bias_deg=float(self.declare_parameter("side_bias_deg", 30.0).value),
            heading_step_deg=float(self.declare_parameter("heading_step_deg", 2.5).value),
            sheep_wait_enable=bool(self.declare_parameter("sheep_wait_enable", True).value),
            sheep_min_path=float(self.declare_parameter("sheep_min_path", 85.0).value),
            sheep_confirm_frames=int(self.declare_parameter("sheep_confirm_frames", 2).value),
            sheep_clear_time=float(self.declare_parameter("sheep_clear_time", 0.6).value),
            sheep_min_hold=float(self.declare_parameter("sheep_min_hold", 0.0).value),
            sheep_min_x=float(self.declare_parameter("sheep_min_x", 1.2).value),
            sheep_min_height=float(self.declare_parameter("sheep_min_height", 0.55).value),
            sheep_trigger_cooldown=float(self.declare_parameter("sheep_trigger_cooldown", 8.0).value),
            sheep_max_y_span=float(self.declare_parameter("sheep_max_y_span", 1.35).value),
            recovery_orbit_window=float(self.declare_parameter("recovery_orbit_window", 3.0).value),
            recovery_orbit_radius=float(self.declare_parameter("recovery_orbit_radius", 1.3).value),
            recovery_stuck_time=float(self.declare_parameter("recovery_stuck_time", 1.2).value),
            recovery_cooldown=float(self.declare_parameter("recovery_cooldown", 0.5).value),
            recovery_hold_time=float(self.declare_parameter("recovery_hold_time", 9.0).value),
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
        self.path_distance = 0.0
        self._last_odom_xy = None
        self.last_cloud_time = None
        self._last_cloud_wall = None
        self._have_cloud = False
        self._stale_limit = max(0.8, self.params.stale_timeout)

        self._cloud_count = 0
        self._warmup_clouds = int(self.declare_parameter("warmup_clouds", 3).value)
        self.timer = self.create_timer(0.05, self._publish_command)
        self.get_logger().info(
            "Swarm racer ready (speed<=%.2f m/s, lidar range %.1f m, filter %.2f, sheep_wait=%s)"
            % (self.params.max_speed, self.params.max_range,
               self.params.steering_filter, self.params.sheep_wait_enable)
        )

    def _odom_callback(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        if self._last_odom_xy is not None:
            step = math.hypot(x - self._last_odom_xy[0], y - self._last_odom_xy[1])
            if step < 1.0:
                self.path_distance += step
        self._last_odom_xy = (x, y)
        self.pose[0] = x
        self.pose[1] = y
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
            sensor_points, now, pose=self.pose, path_distance=self.path_distance
        )
        self._cloud_count += 1
        if self._cloud_count >= self._warmup_clouds:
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
        d = self.controller.last_debug
        self.get_logger().info(
            "cmd=(%.2f, %.2f) pose=(%.2f, %.2f, %.2f) dbg n=%s L=%s R=%s k=%s kc=%s free=%s v=%s w=%s gs=%s shw=%s shsw=%s shc=%s shb=%s rec=%s rn=%s rhold=%s rb=%s rc=%s roy=%s esc=%s escx=%s shd=%s dist=%.1f"
            % (v, w, self.pose[0], self.pose[1], self.pose[2],
               d.get("n", "-"), d.get("L", "-"), d.get("R", "-"),
               d.get("k", "-"), d.get("kc", "-"), d.get("free", "-"),
               d.get("v", "-"), d.get("w", "-"),
               d.get("gs", "-"), d.get("shw", "-"), d.get("shsw", "-"),
               d.get("shc", "-"), d.get("shb", "-"), d.get("rec", "-"),
               d.get("rn", "-"), d.get("rhold", "-"), d.get("rb", "-"),
               d.get("rc", "-"), d.get("roy", "-"), d.get("esc", "-"),
               d.get("escx", "-"), d.get("shd", "-"),
               self.path_distance)
        )

    def stop(self) -> None:
        try:
            self.cmd_pub.publish(Twist())
        except Exception:
            pass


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
