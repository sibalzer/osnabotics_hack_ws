#!/usr/bin/env python3
"""ROS 2 node wrapper for the ACORN race controller core."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy, qos_profile_sensor_data)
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
            sheep_clear_time=float(self.declare_parameter("sheep_clear_time", 2.5).value),
            sheep_release_free=float(self.declare_parameter("sheep_release_free", 3.5).value),
            sheep_min_hold=float(self.declare_parameter("sheep_min_hold", 0.0).value),
            sheep_min_x=float(self.declare_parameter("sheep_min_x", 1.2).value),
            sheep_min_height=float(self.declare_parameter("sheep_min_height", 0.55).value),
            sheep_trigger_cooldown=float(self.declare_parameter("sheep_trigger_cooldown", 8.0).value),
            sheep_max_y_span=float(self.declare_parameter("sheep_max_y_span", 1.35).value),
            sheep_clear_edge=float(self.declare_parameter("sheep_clear_edge", 1.0).value),
            sheep_clear_time_fast=float(self.declare_parameter("sheep_clear_time_fast", 0.3).value),
            recovery_orbit_window=float(self.declare_parameter("recovery_orbit_window", 3.0).value),
            recovery_orbit_radius=float(self.declare_parameter("recovery_orbit_radius", 1.3).value),
            recovery_stuck_time=float(self.declare_parameter("recovery_stuck_time", 1.2).value),
            recovery_cooldown=float(self.declare_parameter("recovery_cooldown", 0.5).value),
            recovery_hold_time=float(self.declare_parameter("recovery_hold_time", 9.0).value),
        )
        # Candidate-only start-escape guard switch (NOT a ControllerParams
        # field: the pinned characterization asdict block must not grow
        # with the guard; the regime-integration baseline is 89-field
        # incl. the sheep-contact fix's sheep_release_free), declared
        # outside the ControllerParams(...) call.
        self.start_escape_guard_enable = bool(
            self.declare_parameter("start_escape_guard_enable",
                                    True).value)
        # v0.7 default ON: the sheep pre-alert switch (preregistration on
        # a single dense in-band frame; NOT a ControllerParams field).
        # The pre-v0.7 candidate default was OFF (bit-identical baseline).
        # The measurement copy's ON-only ready token is not part of the
        # production ready line (see below).
        self.sheep_prereg_enable = bool(
            self.declare_parameter("sheep_prereg_enable", True).value)
        # v0.7 default ON: the run_16 re-hold suppression switch (a
        # candidate that timed out the sheep wait anchors its world spot
        # and suppresses a second same-spot wait inside the window; NOT a
        # ControllerParams field; see
        # behavior._sheep_static_rehold_suppress).  The pre-v0.7 candidate
        # default was OFF (bit-identical baseline).
        self.sheep_static_rehold_enable = bool(
            self.declare_parameter("sheep_static_rehold_enable",
                                    True).value)
        self.sheep_static_rehold_window = float(
            self.declare_parameter("sheep_static_rehold_window",
                                    90.0).value)
        self.sheep_static_rehold_radius = float(
            self.declare_parameter("sheep_static_rehold_radius",
                                    1.0).value)
        # v0.7 default ON: the run_16 pre-hold rest-match switch (when
        # the re-hold latch would fire, the object's world point set is
        # matched against the anchored blocking cluster's world point
        # set by one-direction retained fraction (>= 80 % of the
        # current points within 5 cm of the reference; robust to the
        # robot's pose) plus point count ratio (>= 50 % of the
        # reference's count); a same-spot static look-alike suppresses,
        # a moving sheep re-latches; NOT a ControllerParams field; the
        # pre-v0.7 candidate default was OFF (the legacy 1e-6 m
        # world-point identity, bit-identical)).
        self.sheep_static_rehold_rest_enable = bool(
            self.declare_parameter("sheep_static_rehold_rest_enable",
                                    True).value)
        # v0.7 default ON: the band-edge tier-1 confirm switch (NOT a
        # ControllerParams field: the pinned characterization asdict block
        # must not grow; same convention as start_escape_guard_enable).
        # The pre-v0.7 candidate default was OFF (the legacy two-frame
        # confirm, bit-identical).
        self.sheep_edge_confirm_enable = bool(
            self.declare_parameter("sheep_edge_confirm_enable",
                                    True).value)
        # v0.7 default ON: the timeout-stagger switch (Fix C: a timeout
        # release halves the NEXT wait's limit; the full limit returns on
        # a normal release or >= sheep_timeout_decay_reset_path m of own
        # odom since the last hold release; NOT a ControllerParams field;
        # see behavior._update_sheep_wait).  The pre-v0.7 candidate default
        # was OFF (bit-identical legacy path).
        self.sheep_timeout_decay_enable = bool(
            self.declare_parameter("sheep_timeout_decay_enable",
                                    True).value)
        self.sheep_timeout_decay_reset_path = float(
            self.declare_parameter("sheep_timeout_decay_reset_path",
                                    20.0).value)
        # Return-to-track guard (v0.6 spec, productionized on v0.7.1;
        # NOT a ControllerParams field: the pinned characterization
        # asdict block must not grow; same convention as
        # start_escape_guard_enable).  Default OFF (bit-identical
        # baseline).  The guard also needs the start guard: it reuses
        # the confirmed corridor pose and the start guard's return
        # thresholds (return_speed_mps / return_kp / lost_lat_m), so
        # return-track ON with start-escape OFF stays inactive with a
        # warning instead of a silent no-op.
        self.return_track_enable = bool(
            self.declare_parameter("return_track_enable", False).value)
        self._return_track_active = (
            self.return_track_enable and self.start_escape_guard_enable)
        if (self.return_track_enable
                and not self.start_escape_guard_enable):
            self.get_logger().warning(
                "return_track_enable is ON but start_escape_guard_enable "
                "is OFF: the return-to-track guard needs the start "
                "guard (confirmed corridor pose) and stays inactive")
        # Wedge-return guard (Gate W, v0.7.1; NOT a ControllerParams
        # field: the pinned characterization asdict block must not grow;
        # same convention as start_escape_guard_enable /
        # return_track_enable).  Default OFF (bit-identical baseline);
        # active only when the return-track and start-escape switches
        # are ON as well: the wedge reuses the return guard's 20 m /
        # 40 s caps and own-odometry trace ring and the start guard's
        # return thresholds / 4.5 m rowok band edge, and leaves Gate C
        # untouched.  Switched ON without them it stays inactive with a
        # warning instead of a silent no-op.
        self.wedge_return_enable = bool(
            self.declare_parameter("wedge_return_enable", False).value)
        self._wedge_return_active = (
            self.wedge_return_enable and self._return_track_active)
        if self.wedge_return_enable and not self._wedge_return_active:
            self.get_logger().warning(
                "wedge_return_enable is ON but return_track_enable "
                "and/or start_escape_guard_enable is OFF: the "
                "wedge-return guard needs both (return caps/own-odometry "
                "trace, start guard return thresholds) and stays inactive")
        self.controller = core.ControllerCore(
            self.mount, self.params,
            start_escape_guard=(core.StartEscapeGuard()
                                if self.start_escape_guard_enable else None),
            hold_short_enable=True,
            sheep_prereg_enable=self.sheep_prereg_enable,
            sheep_static_rehold_enable=self.sheep_static_rehold_enable,
            sheep_static_rehold_window=self.sheep_static_rehold_window,
            sheep_static_rehold_radius=self.sheep_static_rehold_radius,
            sheep_static_rehold_rest_enable=self.sheep_static_rehold_rest_enable,
            sheep_edge_confirm_enable=self.sheep_edge_confirm_enable,
            sheep_timeout_decay_enable=self.sheep_timeout_decay_enable,
            sheep_timeout_decay_reset_path=self.sheep_timeout_decay_reset_path,
            return_track_guard=(core.ReturnTrackGuard()
                                if self._return_track_active else None),
            wedge_return_guard=(core.WedgeReturnGuard()
                                if self._wedge_return_active else None))

        # RViz debug visualization (dev only; OFF in every scored run).
        # When OFF no module is imported, no publisher is created and no
        # snapshot/recompute work happens; commands stay bit-identical.
        self._debug_enabled = bool(
            self.declare_parameter("debug_viz", False).value)
        if not self._debug_enabled and os.environ.get(
                "ACORN_DEBUG_VIZ", "").strip().lower() in ("1", "true", "yes"):
            self._debug_enabled = True
        self._debug_pub = None
        self._debug_viz = None
        if self._debug_enabled:
            try:
                from . import debug_viz, debug_viz_node  # type: ignore
            except ImportError:  # pragma: no cover - installed script mode
                import debug_viz  # type: ignore
                import debug_viz_node  # type: ignore
            self._debug_viz = debug_viz
            self._debug_pub = debug_viz_node.DebugPublisher(
                self, enabled=True)
            self._debug_pub.create_publishers()  # NO TF, never live

        # Cloud subscription QoS: the Gazebo bridge publisher offers RELIABLE,
        # KEEP_LAST depth 10.  Best effort loses large (multi-fragment) cloud
        # messages under load; reliable depth 1 receives the stream.  A
        # reliable subscriber receives nothing from a best-effort publisher,
        # so a guarded watchdog switches to best effort when the discovered
        # publisher is not reliable (or the reliable stream goes silent).
        # The epoch closure drops any stale queued callback from the removed
        # subscription: two cloud subscriptions never process at once.
        self._cloud_qos_fallback_s = float(
            self.declare_parameter("cloud_qos_fallback_s", 2.0).value)
        self._cloud_qos_mode = "reliable"
        self._cloud_sub_epoch = 0
        self._qos_check_wall = 0.0
        self._qos_no_rel_wall = None
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.cloud_sub = self._create_cloud_subscription(reliable=True)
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
        # Diagnostic counters: make silent drops/parse errors visible.
        #   received      - total _cloud_callback invocations
        #   converted     - clouds that reached controller.process()
        #   parse_errors  - read_points_numpy raised
        #   dropped       - valid decode but empty/malformed point array
        self._received = 0
        self._converted = 0
        self._parse_errors = 0
        self._dropped = 0
        # Wall-clock (time.monotonic) bookkeeping.  With use_sim_time=True the
        # node's ROS clock only advances when /clock messages arrive, so any
        # timing that must work even when /clock is absent/frozen (publish
        # loop, log throttling, startup watchdog) uses monotonic instead.
        self._ready_wall = time.monotonic()
        self._last_publish_wall = None
        self._warmup_wall = None  # set when the warmup gate opens
        self._cloud_start_timeout_s = float(
            self.declare_parameter("cloud_start_timeout_s", 10.0).value
        )
        self._status_log_interval_s = float(
            self.declare_parameter("status_log_interval_s", 5.0).value
        )
        self._error_log_interval_s = float(
            self.declare_parameter("error_log_interval_s", 0.5).value
        )
        self._throttle_wall = {}
        # The publish/brake loop runs on a steady (wall-clock) timer, NOT on
        # the node's sim clock: a Gazebo that publishes sensors before /clock
        # ticks (or never) would leave a sim-time timer frozen, so no
        # /cmd_vel would ever be published (observed 2026-12-23: single cmd
        # line at dist=0.0, then silence while clouds/odom flowed).
        self.timer = self._create_steady_timer(0.05, self._publish_command)
        # The production ready line is byte-identical to the pre-v0.7
        # baseline: the measurement copy's ON-only tokens (sheep_prereg=ON,
        # sheep_static_rehold=ON, sheep_edge_confirm=ON,
        # sheep_timeout_decay=ON) served switch-control verification only
        # and are not part of the production message.  The switch state is
        # declared above and covered by the v0.7 test pins; the ready line
        # itself carries no per-switch token in either ON or OFF
        # configuration.
        self.get_logger().info(
            "Swarm racer ready (speed<=%.2f m/s, lidar range %.1f m, filter %.2f, sheep_wait=%s)"
            % (self.params.max_speed, self.params.max_range,
               self.params.steering_filter, self.params.sheep_wait_enable)
        )

    def _create_steady_timer(self, period: float, callback):
        """Create a timer that ticks on steady (wall) time.

        The node runs with ``use_sim_time=True``, so timers created with the
        default node clock follow the (possibly absent or frozen) ``/clock``
        topic and may never fire.  ROS 2 Lyrical's
        ``Node.create_timer(timer_period_sec, callback, callback_group=None,
        clock=None, autostart=True)`` takes an explicit ``rclpy.clock.Clock``;
        passing a steady-time clock keeps the 20 Hz publish loop, the
        stale-brake and the startup status log running in real time.  The
        controller's rule time still comes from the lidar message stamp.
        """
        steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        return self.create_timer(period, callback, clock=steady_clock)

    def _create_cloud_subscription(self, *, reliable: bool):
        """Create (or re-create) the single cloud subscription.

        The callback closure carries the epoch; callbacks queued on the
        destroyed subscription are dropped after a mode switch, so two cloud
        subscriptions never process concurrently.
        """
        if reliable:
            qos = QoSProfile(
                depth=1,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
        else:
            qos = qos_profile_sensor_data
        self._cloud_sub_epoch += 1
        epoch = self._cloud_sub_epoch

        def _guarded_cloud(msg, _epoch=epoch):
            if _epoch != self._cloud_sub_epoch:
                return
            self._cloud_callback(msg)

        return self.create_subscription(
            PointCloud2, "/ouster/points", _guarded_cloud, qos)

    def _switch_cloud_to_best_effort(self, reason: str) -> None:
        if self._cloud_qos_mode == "best_effort":
            return
        old = self.cloud_sub
        # Bump the epoch first so any queued old callback can no longer
        # reach controller.process(); then destroy the old subscription
        # before creating the replacement (never two active subscribers).
        self._cloud_sub_epoch += 1
        try:
            self.destroy_subscription(old)
        except Exception:
            pass
        self._cloud_qos_mode = "best_effort"
        self.cloud_sub = self._create_cloud_subscription(reliable=False)
        if self._throttled("cloud_qos_fallback", self._status_log_interval_s):
            self.get_logger().warning(
                "cloud subscriber switched RELIABLE depth1 -> BEST_EFFORT "
                "(%s; only one subscription is active)" % reason)

    def _check_cloud_qos_fallback(self) -> None:
        """Guarded fallback for the reliable cloud subscription.

        A reliable subscriber receives nothing from a best-effort publisher.
        If the discovered publisher is not reliable, switch immediately; if
        the discovered publisher offers RELIABLE but the stream has started
        and then stays silent for the fallback window, switch too.  Startup
        before the simulation clock has started is intentionally not treated
        as silence (Gazebo boot is tens of seconds), and a RELIABLE publisher
        that has not yet sent data is not misclassified as best effort.
        """
        if self._cloud_qos_mode != "reliable":
            return
        wall = time.monotonic()
        if wall - self._qos_check_wall < 0.25:
            return
        self._qos_check_wall = wall
        infos = None
        try:
            infos = self.get_publishers_info_by_topic("/ouster/points")
        except Exception:
            infos = None
        reliable_offer = False
        nonreliable_offer = False
        unknown_offer = False
        if infos:
            for info in infos:
                q = getattr(info, "qos_profile", None)
                rel = getattr(q, "reliability", None) if q is not None else None
                if rel == ReliabilityPolicy.RELIABLE:
                    reliable_offer = True
                elif rel is None:
                    unknown_offer = True
                else:
                    nonreliable_offer = True
        if nonreliable_offer and not reliable_offer:
            self._switch_cloud_to_best_effort(
                "publisher offers best effort only")
            return
        # Timeout safety net: only once the reliable stream was established
        # (or a publisher with unknown QoS has been discovered).
        if self._received > 0:
            last = self._last_cloud_wall
            if last is not None and wall - last >= self._cloud_qos_fallback_s:
                self._switch_cloud_to_best_effort(
                    "no cloud for %.1f s on reliable subscriber"
                    % (wall - last))
                return
        elif unknown_offer:
            if self._qos_no_rel_wall is None:
                self._qos_no_rel_wall = wall
            elif wall - self._qos_no_rel_wall >= self._cloud_qos_fallback_s:
                self._switch_cloud_to_best_effort(
                    "publisher QoS unknown and no cloud for %.1f s"
                    % (wall - self._qos_no_rel_wall))

    def _throttled(self, key: str, interval_s: float) -> bool:
        """Wall-clock rate limiter; True at most once per interval."""
        wall = time.monotonic()
        if wall - self._throttle_wall.get(key, 0.0) < interval_s:
            return False
        self._throttle_wall[key] = wall
        return True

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
        self._received += 1
        try:
            pts = point_cloud2.read_points_numpy(
                msg, field_names=("x", "y", "z"), skip_nans=False
            )
        except Exception as exc:
            # Never swallow decode failures silently: count them and log the
            # first ones (throttled on wall clock so a bad stream cannot
            # flood the log).
            self._parse_errors += 1
            if self._throttled("parse_error", self._error_log_interval_s):
                self.get_logger().warning(
                    "cloud decode failed: %s: %s (parse_errors=%d/%d)"
                    % (type(exc).__name__, exc,
                       self._parse_errors, self._received)
                )
            return
        if pts is None or pts.size == 0:
            self._dropped += 1
            return
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if now <= 0.0:
            # Stamp is the controller's time base; fall back to the node
            # clock only for a (malformed) zero/missing stamp.  Note this
            # branch needs a working sim clock by construction and is
            # expected to be hit at most a few times per run.
            now = self.get_clock().now().nanoseconds * 1e-9
        self.last_cloud_time = now
        self._last_cloud_wall = time.monotonic()
        sensor_points = np.asarray(pts, dtype=np.float64)
        if sensor_points.ndim != 2 or sensor_points.shape[1] < 3:
            self._dropped += 1
            return
        sensor_points = sensor_points[:, :3]
        self.controller.process(
            sensor_points, now, pose=self.pose, path_distance=self.path_distance
        )
        if self._debug_pub is not None:
            try:
                robot_pts = core.transform_lidar_points(
                    sensor_points, self.mount)
                snap = self._debug_viz.build_snapshot(
                    self.controller, stamp=now, pose_odom=self.pose,
                    command=self.controller.last_command,
                    robot_pts=robot_pts)
                self._debug_pub.publish(snap)
            except Exception as exc:  # display must never break driving
                if self._throttled("debug_viz_error",
                                   self._error_log_interval_s):
                    self.get_logger().warning(
                        "debug_viz publish failed: %s: %s"
                        % (type(exc).__name__, exc))
        self._converted += 1
        self._cloud_count += 1
        if self._cloud_count >= self._warmup_clouds:
            if not self._have_cloud:
                self._warmup_wall = time.monotonic()
            self._have_cloud = True
        self._publish_stall_check()
        self._maybe_log()

    def _publish_stall_check(self) -> None:
        """Safety net: if clouds flow but /cmd_vel stopped, say so.

        Catches the failure mode where the publish timer itself never fires
        (e.g. a steady-timer API that silently fell back to the sim clock):
        clouds keep arriving, warmup opens, yet nothing is published.
        """
        if not self._have_cloud or self._warmup_wall is None:
            return
        last = self._last_publish_wall if self._last_publish_wall is not None \
            else self._warmup_wall
        stalled = time.monotonic() - last
        if stalled > 2.0 * self._stale_limit and self._throttled(
            "publish_stall", self._status_log_interval_s
        ):
            self.get_logger().warning(
                "publish loop stalled: no /cmd_vel for %.1f s wall since "
                "warmup (received=%d converted=%d parse_errors=%d dropped=%d)"
                % (stalled, self._received, self._converted,
                   self._parse_errors, self._dropped)
            )

    def _publish_command(self) -> None:
        self._check_cloud_qos_fallback()
        if not self._have_cloud:
            # Avoid starting the evaluator's clock before sensor data arrives.
            self._startup_status()
            return
        twist = Twist()
        if self._last_cloud_wall is None or (
            time.monotonic() - self._last_cloud_wall > self._stale_limit
        ):
            # Sensor stream stalled: brake rather than coast on a stale command.
            self.cmd_pub.publish(twist)
            self._last_publish_wall = time.monotonic()
            return
        v, w = self.controller.last_command
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.cmd_pub.publish(twist)
        self._last_publish_wall = time.monotonic()

    def _startup_status(self) -> None:
        """Wall-clock startup watchdog (diagnostic only; no restart).

        After the node is ready but before warmup, a run that would have
        hung silently (absent /clock) now leaves a throttled warning that
        states exactly which stage is stuck: zero callbacks at all means the
        subscription/DDS layer never delivered a cloud; parse_errors/dropped
        counters mean clouds arrive but are unusable.
        """
        elapsed = time.monotonic() - self._ready_wall
        if elapsed < self._cloud_start_timeout_s:
            return
        if self._throttled("startup_status", self._status_log_interval_s):
            self.get_logger().warning(
                "startup watch: no valid cloud after %.1f s wall "
                "(received=%d converted=%d parse_errors=%d dropped=%d); "
                "waiting, no /cmd_vel before warmup"
                % (elapsed, self._received, self._converted,
                   self._parse_errors, self._dropped)
            )

    def _maybe_log(self) -> None:
        if not self._throttled("cmd_log", 1.0):
            return
        v, w = self.controller.last_command
        d = self.controller.last_debug
        extra = ""
        if self.start_escape_guard_enable:
            extra = (" gg=%s mr=%s sg=%s rowok=%s lost=%s ret=%s cb=%s sd=%s"
                      % (d.get("gg", "-"), d.get("mr", "-"),
                         d.get("sg", "-"), d.get("rowok", "-"),
                         d.get("lost", "-"), d.get("ret", "-"),
                         d.get("cb", "-"), d.get("sd", "-")))
        if self._return_track_active:
            # The return switch's live state (the guard is ON only when
            # both switches are on; OFF lines stay bit-identical).
            extra += (" rt=%s rtd=%s rta=%s"
                      % (d.get("rt", "-"), d.get("rtd", "-"),
                         d.get("rta", "-")))
        if self._wedge_return_active:
            # The wedge switch's live state (ON only when the wedge,
            # return and start switches are all on; appended behind the
            # return suffix so OFF and Return-ON/Wedge-OFF lines stay
            # bit-identical).
            extra += (" wr=%s wrd=%s wra=%s wrn=%s"
                      % (d.get("wr", "-"), d.get("wrd", "-"),
                         d.get("wra", "-"), d.get("wrn", "-")))
        self.get_logger().info(
            "cmd=(%.2f, %.2f) pose=(%.2f, %.2f, %.2f) dbg n=%s L=%s R=%s k=%s kc=%s free=%s v=%s w=%s gs=%s shw=%s shsw=%s shc=%s shb=%s rec=%s rn=%s rhold=%s rb=%s rc=%s roy=%s esc=%s escx=%s shd=%s dist=%.1f%s"
            % (v, w, self.pose[0], self.pose[1], self.pose[2],
               d.get("n", "-"), d.get("L", "-"), d.get("R", "-"),
               d.get("k", "-"), d.get("kc", "-"), d.get("free", "-"),
               d.get("v", "-"), d.get("w", "-"),
               d.get("gs", "-"), d.get("shw", "-"), d.get("shsw", "-"),
               d.get("shc", "-"), d.get("shb", "-"), d.get("rec", "-"),
               d.get("rn", "-"), d.get("rhold", "-"), d.get("rb", "-"),
               d.get("rc", "-"), d.get("roy", "-"), d.get("esc", "-"),
               d.get("escx", "-"), d.get("shd", "-"),
               self.path_distance, extra)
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
