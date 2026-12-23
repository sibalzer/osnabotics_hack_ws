#!/usr/bin/env python3
"""Synthetic no-/clock repro for the swarm startup-hang fix (container only).

Runs WITHOUT Gazebo and WITHOUT a /clock publisher: it starts the real
installed ``racer.py`` (exactly like ``launch/racer.launch.py``:
``use_sim_time:=true``), feeds it a synthetic /ouster/points (~10 Hz,
lidar-frame flat ground) and /odom (50 Hz), and checks that /cmd_vel is
published at ~20 Hz wall rate with a non-zero drive command.

Before the fix (sim-clock timer), this harness FAILS with 0 cmd messages
- which is precisely the incident signature (run_06 attempt 1: one cmd line
at dist=0.0, then silence while clouds/odom flowed and /clock was absent).
After the fix it must PASS.  A ``--with-clock`` control run publishes
/clock too and must PASS as well (healthy behaviour unchanged).

Usage (inside the sim container, after ``colcon build`` of the worktree
package):

    python3 src/acorn_racer_swarm/test/repro_no_clock_harness.py \
        [--duration 15] [--with-clock] [--racer-cmd CMD]

``--racer-cmd`` defaults to the installed racer executable; the default for
the ROS domain is 42.  Exit code: 0 PASS, 1 FAIL, 2 setup error.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

DOMAIN = 42


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--with-clock", action="store_true",
                        help="also publish /clock (control run)")
    parser.add_argument("--min-rate", type=float, default=12.0,
                        help="min acceptable cmd_vel rate in Hz (default 12)")
    parser.add_argument("--racer-cmd", default=None,
                        help="racer launch command (default: installed racer)")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist  # noqa: F401  (sub only)
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import Header

    os.environ["ROS_DOMAIN_ID"] = str(DOMAIN)
    rclpy.init()
    node = Node("no_clock_harness")

    # --- synthetic lidar: flat ground in the lidar frame ------------------
    # LidarMount defaults from scripts/racer.py (must stay in sync with the
    # installed node's parameter defaults):
    mount_x, mount_y, mount_z = 0.03839, 0.0, 0.49122
    roll, pitch, yaw = 0.0, 0.3490658504, 0.0
    c = lambda a: np.array([[math.cos(a), -math.sin(a), 0.0],
                            [math.sin(a), math.cos(a), 0.0],
                            [0.0, 0.0, 1.0]])
    rot = c(yaw) @ c(pitch) @ c(roll)
    origin = np.array([mount_x, mount_y, mount_z])

    def ground_cloud_lidar():
        # ground plane in the robot base frame, z = -0.40 m under the base
        xs, ys = np.meshgrid(np.arange(0.5, 8.1, 0.5),
                            np.arange(-2.0, 2.1, 0.5))
        pts = np.column_stack((xs.ravel(), ys.ravel(),
                               np.full(xs.size, -0.40)))
        return ((pts - origin) @ rot.T).astype(np.float32)

    wall = time.monotonic()

    def make_cloud() -> PointCloud2:
        header = Header()
        header.stamp.sec = int(wall)
        header.stamp.nanosec = int((wall - int(wall)) * 1e9)
        header.frame_id = "acorn_ouster_base"
        return point_cloud2.create_cloud_xyz32(header, ground_cloud_lidar())

    def make_odom() -> Odometry:
        msg = Odometry()
        msg.header.stamp.sec = int(wall)
        msg.header.stamp.nanosec = int((wall - int(wall)) * 1e9)
        msg.header.frame_id = "odom"
        return msg

    def make_clock() -> Clock:
        msg = Clock()
        msg.clock.sec = int(wall)
        msg.clock.nanosec = int((wall - int(wall)) * 1e9)
        return msg

    cloud_pub = node.create_publisher(PointCloud2, "/ouster/points", 10)
    odom_pub = node.create_publisher(Odometry, "/odom", 10)
    clock_pub = (node.create_publisher(Clock, "/clock", 10)
                 if args.with_clock else None)

    cmd_count = 0
    cmd_samples = []

    def on_cmd(msg):
        nonlocal cmd_count
        cmd_count += 1
        cmd_samples.append((msg.linear.x, msg.angular.z))

    clock_count = 0

    def on_clock(msg):
        nonlocal clock_count
        clock_count += 1

    node.create_subscription(Twist, "/cmd_vel", on_cmd, 10)
    node.create_subscription(Clock, "/clock", on_clock, 10)

    # --- start the real racer exactly like racer.launch.py does -----------
    if args.racer_cmd:
        racer = args.racer_cmd.split()
    else:
        racer = ["ros2", "run", "acorn_racer_swarm", "racer.py",
                 "--ros-args", "-p", "use_sim_time:=true"]
    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN))
    proc = subprocess.Popen(racer, env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    time.sleep(2.0)  # let the node come up (subscription discovery)

    # --- run the feed for --duration seconds -------------------------------
    end = time.monotonic() + args.duration
    last_cloud = last_odom = last_clock = 0.0
    while time.monotonic() < end:
        now = time.monotonic()
        if now - last_cloud >= 0.1:
            cloud_pub.publish(make_cloud())
            last_cloud = now
        if now - last_odom >= 0.02:
            odom_pub.publish(make_odom())
            last_odom = now
        if clock_pub is not None and now - last_clock >= 0.01:
            clock_pub.publish(make_clock())
            last_clock = now
        rclpy.spin_once(node, timeout_sec=0.01)
        time.sleep(0.005)

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()

    # --- verdict ------------------------------------------------------------
    rate = cmd_count / args.duration
    max_v = max((abs(v) for v, _ in cmd_samples), default=0.0)
    ok = (cmd_count >= args.min_rate * args.duration) and (max_v > 0.5)
    verdict = "PASS" if ok else "FAIL"
    print(f"[{verdict}] cmd_vel: {cmd_count} messages in {args.duration:.0f} s "
          f"({rate:.1f} Hz, min required {args.min_rate:.0f} Hz)")
    print(f"       max |linear.x| = {max_v:.2f} m/s (must be > 0.5)")
    print(f"       /clock messages observed: {clock_count} "
          f"({'control run' if args.with_clock else 'must be 0'})")
    if not args.with_clock:
        ok = ok and clock_count == 0
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
