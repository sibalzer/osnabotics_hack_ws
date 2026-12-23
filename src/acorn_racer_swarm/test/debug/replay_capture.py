#!/usr/bin/env python3
"""Offline RViz debug replay for recorded lidar captures (no Gazebo).

Dev-only tool. Loads an npz capture written by
``test/results/diag_tools/record_standstill.py`` -- frames are an object
array of ``(t, xyz float32 in the LIDAR sensor frame, odom (x, y, yaw),
cmd (v, w), cmd_t, mode)`` tuples -- feeds each frame through the package
``scripts/core.py`` controller (read-only), and publishes the
``/acorn_debug/*`` display topics plus the ``odom -> base_link`` transform
so the ground model is immediately visible in RViz.

Ground-truth isolation: only the recorded sensor/odometry payload and the
controller's own state are used. No Gazebo topics, no generated track
files, no network. rclpy is imported only in :func:`run` so the module
and the frame-loading helpers stay importable without ROS.

Usage (inside the sim container, workspace built):

    ros2 run rviz2 rviz2 -d <pkg>/share/acorn_racer_swarm/config/debug.rviz &
    python3 src/acorn_racer_swarm/test/debug/replay_capture.py \
        --capture src/acorn_racer_swarm/test/results/diag_terrain/clouds_900.npz \
        --frame-start 40 --every 2 --rate 0.25
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parents[1]  # acorn_racer_swarm package root


def _load_package_module(name: str, rel: str) -> Any:
    """Load a package module from the source tree (read-only)."""
    path = _PKG / rel
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Capture loading (pure; no ROS required)
# ---------------------------------------------------------------------------

def load_capture(path: str | Path) -> list[dict]:
    """Load a record_standstill.py npz capture into a plain frame list.

    Each frame: ``{"t": float, "xyz": (N,3) f64 sensor frame,
    "odom": (x,y,yaw) f64, "cmd": (v,w) f64, "cmd_t": float|None,
    "mode": str}``. Raises FileNotFoundError for missing captures.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"recorded capture not found: {p}")
    z = np.load(p, allow_pickle=True)
    if "frames" not in z.files:
        raise ValueError(f"capture {p} has no 'frames' array")
    frames: list[dict] = []
    for i, f in enumerate(z["frames"]):
        f = tuple(f)
        if len(f) < 5:
            raise ValueError(f"frame {i} of {p} is malformed")
        t = float(f[0])
        xyz = np.asarray(f[1], dtype=np.float64).reshape(-1, 3)
        odom = np.asarray(f[2], dtype=np.float64).reshape(3)
        cmd = np.asarray(f[3], dtype=np.float64).reshape(2)
        cmd_t = float(f[4]) if f[4] == f[4] else None
        mode = str(f[5]) if len(f) > 5 else "?"
        frames.append({"t": t, "xyz": xyz, "odom": odom,
                       "cmd": cmd, "cmd_t": cmd_t, "mode": mode})
    return frames


def iter_frames(frames: list[dict], *, start: int = 0,
                every: int = 1, max_frames: int | None = None):
    """Yield frames ``start, start+every, ...`` (bounded by max_frames)."""
    n = 0
    for i in range(start, len(frames)):
        if (i - start) % max(1, int(every)):
            continue
        yield frames[i]
        n += 1
        if max_frames is not None and n >= max_frames:
            return


# ---------------------------------------------------------------------------
# ROS replay node (rclpy required at run time only)
# ---------------------------------------------------------------------------

def run(capture_path: str | Path, *, frame_start: int = 0,
        every: int = 1, max_frames: int | None = None,
        rate: float = 0.25, mount: Any = None) -> None:
    """Spawn the replay node and publish debug snapshots for the capture.

    ``rate`` scales playback against the captured timestamps
    (0 = as fast as possible). ``max_frames=1`` emits a single frame
    (useful for screenshots / smoke checks).
    """  # pragma: no cover - needs rclpy
    import rclpy
    from rclpy.node import Node

    # Make the source-tree scripts importable by name (debug_viz_node's
    # fallback `import debug_viz` / `import core` resolves against this).
    scripts_dir = str(_PKG / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    core = _load_package_module("acorn_replay_core", "scripts/core.py")
    debug_viz = _load_package_module("acorn_replay_dv", "scripts/debug_viz.py")
    debug_viz_node = _load_package_module(
        "acorn_replay_dvn", "scripts/debug_viz_node.py")

    mount = mount or core.LidarMount()
    frames = load_capture(capture_path)
    if not frames:
        raise ValueError("capture contains no frames")

    rclpy.init()
    node = Node("acorn_debug_replay")
    pub = debug_viz_node.DebugPublisher(node, enabled=True)
    if pub.create_publishers() != len(debug_viz.TOPICS):
        raise RuntimeError("debug publisher setup failed")
    # Replay tree only: no URDF / no acorn_drive_node, so the display frame
    # needs its single local odom -> base_link edge (never used in live).
    replay_tf = debug_viz_node.ReplayTFPublisher(node)
    replay_tf.create()

    controller = core.ControllerCore(mount=mount)
    path_distance = 0.0
    last_xy: tuple[float, float] | None = None
    t_prev: float | None = None
    emitted = 0
    for fr in iter_frames(frames, start=frame_start, every=every,
                           max_frames=max_frames):
        t = fr["t"]
        xyz = fr["xyz"]
        odom = fr["odom"]
        if last_xy is not None:
            path_distance += float(np.hypot(odom[0] - last_xy[0],
                                            odom[1] - last_xy[1]))
        last_xy = (float(odom[0]), float(odom[1]))
        robot_pts = core.transform_lidar_points(xyz, mount)
        controller.process(xyz, t, pose=odom, path_distance=path_distance)
        snap = debug_viz.build_snapshot(
            controller,
            stamp=t,
            pose_odom=odom,
            command=controller.last_command,
            robot_pts=robot_pts,
        )
        pub.publish(snap)
        replay_tf.send(odom, t)  # local replay TF only; match capture time
        emitted += 1
        # Pace playback (rate 0 = as fast as possible).
        if rate > 0.0:
            dt = (t - t_prev) if t_prev is not None else 0.0
            time.sleep(max(0.0, dt * rate - 0.002))
        t_prev = t
    node.get_logger().info(
        "replay: published %d debug snapshots from %s (start=%d every=%d "
        "rate=%.2f)" % (emitted, capture_path, frame_start, every, rate))
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def main() -> None:  # pragma: no cover - dev entry point
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True,
                    help="path to clouds_*.npz (record_standstill.py format)")
    ap.add_argument("--frame-start", type=int, default=0)
    ap.add_argument("--every", type=int, default=1,
                    help="publish every Nth frame from --frame-start")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--rate", type=float, default=0.25,
                    help="playback rate factor (0 = as fast as possible)")
    ap.add_argument("--once", action="store_true",
                    help="publish the first selected frame and exit")
    args = ap.parse_args()
    run(args.capture, frame_start=args.frame_start, every=args.every,
        max_frames=1 if args.once else args.max_frames, rate=args.rate)


if __name__ == "__main__":  # pragma: no cover
    main()
