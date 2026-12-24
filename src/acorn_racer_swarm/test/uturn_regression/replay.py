#!/usr/bin/env python3
"""Offline replay harness for the umkehr/curvature-cap regression (Paket B).

Two replay modes, both feeding ``core.ControllerCore.process`` frames and
collecting ``logparse.DbgSample``-shaped rows (one per simulated second)
that :func:`uturn_regression.pose_metrics.compute_trail_metrics` consumes:

* :func:`replay_scene` -- closed loop on a synthetic corridor scene
  (``s_curve_scene.CurveScene``): a deterministic per-frame sensor cloud
  (the exact inverse of ``core.transform_lidar_points``), point-kinematics
  integration of the returned command, and three pose modes:

  - integrate the controller's own command (default),
  - ``lock_pose=True``: hold one pose constant (exercises the controller's
    low-speed / stall regime -- its odometry speed source then reads ~0),
  - ``drive_speed > 0``: impose a constant odometry speed along the corridor
    centreline (command recorded but not integrated) to exercise the
    controller at a known high speed.

* :func:`replay_capture` -- open loop over a REAL recorded capture
  (``test/debug/replay_capture.load_capture`` format, e.g.
  ``results/diag_terrain/clouds_run11.npz`` from the 980 m terrain run,
  base 7443d8a): the robot pose follows the RECORDED odometry (the measured
  trajectory of the old run), the recorded sensor-frame clouds are fed as
  captured, and the collected rows are the OLD code's decisions on those
  observations (recorded odom = measured trajectory, replayed cmd/debug =
  old-code decisions).  The recorded capture is read-only input; nothing
  here is ground truth about the track, and no track data or seed is
  embedded anywhere in the controller.

Only the source-tree ``core.py`` module is imported (read-only); no ROS,
no Gazebo, no network.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .logparse import DbgSample
from .s_curve_scene import sensor_frame_cloud

#: Row rate for scene replays (rows/s).
ROW_RATE = 1.0


def _dbg_row(t: float, pose, cmd, dbg: dict, dist: float) -> DbgSample:
    return DbgSample(
        t=round(float(t), 3),
        x=float(pose[0]), y=float(pose[1]), yaw=float(pose[2]),
        v=float(cmd[0]), w=float(cmd[1]),
        rec=int(dbg.get("rec", 0)), rn=int(dbg.get("rn", 0)),
        rhold=int(dbg.get("rhold", 0)), rb=int(dbg.get("rb", 0)),
        esc=int(dbg.get("esc", 0)), L=float(dbg.get("L", 0.0)),
        R=float(dbg.get("R", 0.0)), free=float(dbg.get("free", 0.0)),
        dist=round(float(dist), 3),
    )


def replay_scene(core_mod, scene, mount, *, dt: float = 0.1, max_t: float = 60.0,
                 start_arc: float = 0.0, lock_pose: bool = False,
                 drive_speed: float = 0.0):
    """Replay ``core_mod.ControllerCore`` on a synthetic corridor scene.

    Returns ``(rows, info)`` where ``rows`` is a 1 Hz ``DbgSample`` list
    (t relative to the replay start) and ``info`` carries
    ``goal_reached`` / ``final_pose`` / ``arc_m`` / ``ctrl``.
    """
    ctrl = core_mod.ControllerCore(mount=mount)
    pose = np.asarray(scene.pose_at_arc(start_arc), dtype=np.float64)
    x, y, yaw = (float(pose[0]), float(pose[1]), float(pose[2]))
    goal = np.asarray(scene.goal, dtype=np.float64)
    max_arc = float(scene.arc_s[-1])
    drive_s = 0.0
    dist = 0.0
    goal_reached = False
    row_every = max(1, int(round(1.0 / (dt * ROW_RATE))))
    n_frames = int(round(max_t / dt)) + 1
    rows: list[DbgSample] = []
    for n in range(n_frames):
        t = n * dt
        cur_pose = np.array([x, y, yaw], dtype=np.float64)
        cloud = sensor_frame_cloud(scene, cur_pose, mount)
        cmd = ctrl.process(cloud, t, pose=cur_pose, path_distance=dist)
        if n % row_every == 0:
            rows.append(_dbg_row(t, cur_pose, cmd, ctrl.last_debug, dist))
        if n + 1 == n_frames:
            break
        if math.hypot(x - goal[0], y - goal[1]) < 0.5:
            goal_reached = True
        if lock_pose:
            pass
        elif drive_speed > 0.0:
            drive_s = min(drive_s + drive_speed * dt, max_arc)
            p = np.asarray(scene.pose_at_arc(start_arc + drive_s),
                           dtype=np.float64)
            x, y, yaw = (float(p[0]), float(p[1]), float(p[2]))
        else:
            x += math.cos(yaw) * float(cmd[0]) * dt
            y += math.sin(yaw) * float(cmd[0]) * dt
            yaw = math.atan2(math.sin(yaw + float(cmd[1]) * dt),
                              math.cos(yaw + float(cmd[1]) * dt))
            dist += abs(float(cmd[0])) * dt
    return rows, {
        "goal_reached": goal_reached,
        "final_pose": np.array([x, y, yaw], dtype=np.float64),
        "arc_m": float(dist),
        "ctrl": ctrl,
    }


def replay_capture(core_mod, frames, *, max_t: float | None = None,
                   t0: float | None = None):
    """Replay a REAL recorded capture through the controller, open loop.

    ``frames`` is a list as produced by
    ``test/debug/replay_capture.load_capture``: dicts with ``t`` (sim s),
    ``xyz`` ((N,3) sensor-frame float), ``odom`` ((x, y, yaw) f64).  The
    recorded odom is the measured trajectory of the old run: poses are NOT
    re-integrated from the replayed command.  The first frame with a
    NaN odom (recorder warm-up) is skipped.  Rows are collected at the
    capture rate (>= 1 Hz), which is fine for the trail metrics.

    ``max_t`` bounds the replay to the first ``max_t`` simulated seconds
    after the first finite frame; ``t0`` additionally drops everything
    before that.  Both are ``None`` by default (full capture).
    """
    ctrl = core_mod.ControllerCore(mount=core_mod.LidarMount())
    rows: list[DbgSample] = []
    dist = 0.0
    prev_xy: tuple[float, float] | None = None
    t_base: float | None = None
    for fr in frames:
        odom = np.asarray(fr["odom"], dtype=np.float64)
        if not np.isfinite(odom).all():
            continue
        t = float(fr["t"])
        if t_base is None:
            t_base = t
        if t0 is not None and t - t_base < t0:
            continue
        if max_t is not None and t - t_base > max_t:
            break
        if prev_xy is not None:
            dist += float(math.hypot(odom[0] - prev_xy[0],
                                      odom[1] - prev_xy[1]))
        prev_xy = (float(odom[0]), float(odom[1]))
        cmd = ctrl.process(fr["xyz"], t, pose=odom, path_distance=dist)
        rows.append(_dbg_row(t - t_base, odom, cmd, ctrl.last_debug, dist))
    return rows
