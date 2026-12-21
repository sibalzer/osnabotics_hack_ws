#!/usr/bin/env python3
"""Pure, ROS-independent perception and control core for the ACORN racer.

All geometry assumes the robot frame: x forward, y left, z up, origin at
base_footprint. Lidar points arrive in the sensor frame (`os_lidar`) mounted at
`lidar_origin` with `roll/pitch/yaw` relative to base_footprint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class LidarMount:
    x: float = 0.03839
    y: float = 0.0
    z: float = 0.49122
    roll: float = 0.0
    pitch: float = 0.3490658504
    yaw: float = 0.0


@dataclass
class ControllerParams:
    max_speed: float = 3.0
    max_turn_rate: float = 3.5
    k_outer_wheel: float = 0.35 / (2.0 * 0.94)  # 0.18617 s*m/rad
    max_range: float = 12.0
    ground_range: float = 9.0
    ground_cell_size: float = 0.5
    min_height: float = 0.30
    max_height: float = 3.0
    path_half_width: float = 0.32
    max_heading_deg: float = 90.0
    heading_step_deg: float = 2.5
    side_weight: float = 0.60
    continuity_weight: float = 0.35
    side_angle_deg: float = 15.0
    side_fov_deg: float = 100.0
    side_bias_deg: float = 40.0
    steering_gain: float = 2.2
    stop_distance: float = 0.90
    slow_distance: float = 3.5
    lookahead_m: float = 6.0
    stale_timeout: float = 0.6
    wait_resume_distance: float = 4.0
    wait_clear_time: float = 1.5
    wait_timeout: float = 10.0
    hazard_speed_threshold: float = 0.45
    hazard_min_disp: float = 0.12
    hazard_max_lateral: float = 2.6
    hazard_mask_radius: float = 1.20
    sheep_stop_distance: float = 7.5
    sheep_stop_lateral: float = 0.75
    hazard_clear_lateral: float = 1.80
    hazard_clear_time: float = 0.9
    hazard_max_time: float = 14.0


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) mapping sensor -> base frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def transform_lidar_points(points: np.ndarray, mount: LidarMount) -> np.ndarray:
    """Transform Nx3 sensor-frame points into base_footprint frame."""
    if points.size == 0:
        return np.empty((0, 3))
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.size == 0:
        return np.empty((0, 3))
    rot = rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    out = pts @ rot.T
    out[:, 0] += mount.x
    out[:, 1] += mount.y
    out[:, 2] += mount.z
    return out


def estimate_ground_plane(
    points: np.ndarray,
    ground_range: float = 9.0,
    cell_size: float = 0.5,
) -> np.ndarray | None:
    """Fit z = a*x + b*y + c to the lower envelope of local lidar points.

    Uses the lowest point in each horizontal cell so vegetation cells keep the
    ground return when it exists, then trims high residuals. Returns None when
    there is not enough reliable ground support.
    """
    if points.size == 0:
        return None
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    dist = np.hypot(x, y)
    valid = (dist >= 0.35) & (dist <= ground_range) & (z > -1.5) & (z < 2.0)
    if np.count_nonzero(valid) < 16:
        return None
    x = x[valid]
    y = y[valid]
    z = z[valid]
    ix = np.floor(x / cell_size).astype(np.int64)
    iy = np.floor(y / cell_size).astype(np.int64)
    key = ix * 100000 + (iy + 50000)
    order = np.lexsort((z, key))
    sorted_keys = key[order]
    _, first = np.unique(sorted_keys, return_index=True)
    ground_idx = order[first]
    if ground_idx.size < 6:
        return None
    gx = x[ground_idx]
    gy = y[ground_idx]
    gz = z[ground_idx]
    design = np.column_stack((gx, gy, np.ones_like(gx)))
    try:
        coeff, *_ = np.linalg.lstsq(design, gz, rcond=None)
    except np.linalg.LinAlgError:
        return None
    for _ in range(2):
        residual = gz - design @ coeff
        keep = residual <= np.percentile(residual, 65)
        if np.count_nonzero(keep) < 5:
            break
        try:
            coeff, *_ = np.linalg.lstsq(design[keep], gz[keep], rcond=None)
        except np.linalg.LinAlgError:
            break
    if not np.isfinite(coeff).all():
        return None
    if abs(coeff[0]) > 1.2 or abs(coeff[1]) > 1.2:
        return None
    return coeff


def extract_obstacles(
    points: np.ndarray,
    plane_coeff: np.ndarray | None,
    max_range: float = 12.0,
    min_height: float = 0.30,
    max_height: float = 3.0,
) -> np.ndarray:
    """Return obstacle points (x, y) in the robot frame above local ground."""
    if points.size == 0:
        return np.empty((0, 2))
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    dist = np.hypot(x, y)
    if plane_coeff is None:
        ground_z = np.zeros_like(z)
    else:
        ground_z = plane_coeff[0] * x + plane_coeff[1] * y + plane_coeff[2]
    height = z - ground_z
    mask = (
        (dist >= 0.25)
        & (dist <= max_range)
        & (height >= min_height)
        & (height <= max_height)
    )
    if not np.any(mask):
        return np.empty((0, 3))
    return np.column_stack((x[mask], y[mask], height[mask]))


def cluster_compact_obstacles(
    obstacles: np.ndarray,
    max_height: float = 0.90,
    max_x: float = 14.0,
    max_abs_y: float = 4.5,
    cell_size: float = 0.24,
    min_cells: int = 2,
    max_cells: int = 72,
    max_extent: float = 3.0,
) -> list[dict]:
    """Find compact low clusters in robot frame from occupied grid cells.

    Large connected foliage walls are deliberately rejected by cell-count and
    extent limits; sheep, hay bales and stray foliage clumps stay compact.
    """
    if obstacles.size == 0 or obstacles.shape[1] < 3:
        return []
    mask = (
        (obstacles[:, 2] <= max_height)
        & (obstacles[:, 0] >= 0.4)
        & (obstacles[:, 0] <= max_x)
        & (np.abs(obstacles[:, 1]) <= max_abs_y)
    )
    sel = obstacles[mask]
    if sel.shape[0] < min_cells:
        return []
    ix = np.floor(sel[:, 0] / cell_size).astype(np.int64)
    iy = np.floor(sel[:, 1] / cell_size).astype(np.int64)
    cells = {}
    for a, b in zip(ix, iy):
        cells[(int(a), int(b))] = None
    visited = set()
    clusters = []
    for start in cells:
        if start in visited:
            continue
        visited.add(start)
        stack = [start]
        comp = []
        while stack:
            c = stack.pop()
            comp.append(c)
            cx, cy = c
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in cells and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        n = len(comp)
        if n < min_cells or n > max_cells:
            continue
        xs = [c[0] * cell_size for c in comp]
        ys = [c[1] * cell_size for c in comp]
        xmin, xmax = min(xs), max(xs) + cell_size
        ymin, ymax = min(ys), max(ys) + cell_size
        if (xmax - xmin) > max_extent or (ymax - ymin) > max_extent:
            continue
        ccx = float(np.mean([(c[0] + 0.5) * cell_size for c in comp]))
        ccy = float(np.mean([(c[1] + 0.5) * cell_size for c in comp]))
        clusters.append({
            "cx": ccx,
            "cy": ccy,
            "n": n,
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
            "cells": comp,
        })
    return clusters


def detect_sheep_window(
    obstacles: np.ndarray,
    max_height: float = 0.90,
    max_x: float = 12.0,
    min_count: int = 18,
    min_span: float = 0.85,
    max_centre_lat: float = 1.30,
    cell_size: float = 0.20,
) -> dict | None:
    """Detect the crossing sheep proxy: a short-in-x, wide-in-y low curtain."""
    if obstacles.size == 0 or obstacles.shape[1] < 3:
        return None
    mask = (
        (obstacles[:, 2] <= max_height)
        & (obstacles[:, 0] >= 0.55)
        & (obstacles[:, 0] <= max_x)
        & (np.abs(obstacles[:, 1]) <= 3.5)
    )
    pts = obstacles[mask]
    if pts.shape[0] < min_count:
        return None
    ix = np.floor(pts[:, 0] / cell_size).astype(np.int64)
    cols = np.unique(ix)
    for col in cols:
        sel = pts[(ix >= col) & (ix <= col + 2)]
        if sel.shape[0] < min_count:
            continue
        ys = sel[:, 1]
        y_lo = float(np.percentile(ys, 5.0))
        y_hi = float(np.percentile(ys, 95.0))
        span = y_hi - y_lo
        if span < min_span:
            continue
        mid = 0.5 * (y_lo + y_hi)
        if abs(mid) > max_centre_lat:
            continue
        pos_count = int(np.count_nonzero(ys > 0.05))
        neg_count = int(np.count_nonzero(ys < -0.05))
        if pos_count < 3 and neg_count < 3 and span < 1.0:
            continue
        if np.unique(np.floor(ys / cell_size)).size < 4:
            continue
        return {
            "cx": float(np.median(sel[:, 0])),
            "cy": mid,
            "count": int(sel.shape[0]),
            "span": span,
        }
    return None


def corridor_headings(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> np.ndarray:
    """Discrete heading grid in radians."""
    n = int(round(2.0 * params.max_heading_deg / params.heading_step_deg))
    angles = np.linspace(
        -math.radians(params.max_heading_deg),
        math.radians(params.max_heading_deg),
        n + 1,
        dtype=np.float64,
    )
    return angles


def heading_clearances(
    obstacles: np.ndarray,
    headings: np.ndarray,
    params: ControllerParams,
) -> np.ndarray:
    """Nearest corridor-blocking distance for each candidate heading."""
    max_range = params.max_range
    if obstacles.size == 0:
        return np.full(headings.shape, max_range, dtype=np.float64)
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    cos_h = np.cos(headings)[:, None]
    sin_h = np.sin(headings)[:, None]
    along = cos_h * ox[None, :] + sin_h * oy[None, :]
    lateral = np.abs(-sin_h * ox[None, :] + cos_h * oy[None, :])
    blocked = (along > 0.05) & (lateral <= params.path_half_width)
    masked = np.where(blocked, along, max_range)
    clear = masked.min(axis=1)
    return np.minimum(clear, max_range)


def side_distances(
    obstacles: np.ndarray,
    params: ControllerParams,
) -> tuple[float, float]:
    """Nearest obstacle distances in left/right side sectors of the robot."""
    if obstacles.size == 0:
        return params.max_range, params.max_range
    ox = obstacles[:, 0]
    oy = obstacles[:, 1]
    dist = np.hypot(ox, oy)
    ang = np.degrees(np.arctan2(oy, ox))
    forward = (ox > 0.10) & (np.abs(ang) <= params.side_fov_deg)
    left_mask = forward & (ang >= params.side_angle_deg)
    right_mask = forward & (ang <= -params.side_angle_deg)
    left = float(dist[left_mask].min()) if np.any(left_mask) else params.max_range
    right = float(dist[right_mask].min()) if np.any(right_mask) else params.max_range
    return left, right


class ControllerCore:
    """Stateful pure controller: feed sensor snapshots, get commands."""

    def __init__(
        self,
        mount: LidarMount | None = None,
        params: ControllerParams | None = None,
    ):
        self.mount = mount or LidarMount()
        self.params = params or ControllerParams()
        self.ground_coeff: np.ndarray | None = None
        self.prev_heading = 0.0
        self.last_command = (0.0, 0.0)
        self.last_update_time: float | None = None
        self.good_ground_streak = 0
        self._waiting = False
        self._wait_started: float | None = None
        self._clear_since: float | None = None
        self._tracks: list[dict] = []
        self._hazard_active = False
        self._hazard_world: tuple[float, float] | None = None
        self._hazard_robot: tuple[float, float] | None = None
        self._hazard_present = False
        self._hazard_started_t: float | None = None
        self._hazard_clear_since: float | None = None
        self._sheep_waiting = False
        self.debug: dict = {}

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.last_command = (0.0, 0.0)
        self.last_update_time = None
        self.good_ground_streak = 0
        self._waiting = False
        self._wait_started = None
        self._clear_since = None
        self._tracks = []
        self._hazard_active = False
        self._hazard_world = None
        self._hazard_robot = None
        self._hazard_present = False
        self._hazard_started_t = None
        self._hazard_clear_since = None
        self._sheep_waiting = False
        self.debug = {}

    def _update_hazards(self, obstacles: np.ndarray, now: float, pose) -> None:
        """Detect the wide low sheep proxy crossing the corridor and latch it."""
        p = self.params
        det = detect_sheep_window(obstacles)
        if det is not None:
            self._hazard_active = True
            self._hazard_present = True
            self._hazard_robot = (det["cx"], det["cy"])
            if self._hazard_started_t is None:
                self._hazard_started_t = now
            self._hazard_clear_since = None
            return
        if not self._hazard_active:
            return
        self._hazard_present = False
        if self._hazard_started_t is not None and (
            now - self._hazard_started_t >= p.hazard_max_time
        ):
            cleared = True
        else:
            cleared = False
        if self._hazard_robot is not None and abs(self._hazard_robot[1]) > p.hazard_clear_lateral:
            cleared = True
        if cleared:
            if self._hazard_clear_since is None:
                self._hazard_clear_since = now
            if (
                now - self._hazard_clear_since >= p.hazard_clear_time
                or (self._hazard_started_t is not None
                    and now - self._hazard_started_t >= p.hazard_max_time)
            ):
                self._hazard_active = False
                self._hazard_present = False
                self._hazard_robot = None
                self._hazard_started_t = None
                self._hazard_clear_since = None
                self._sheep_waiting = False
        else:
            if self._hazard_clear_since is None:
                self._hazard_clear_since = now
            if self._hazard_started_t is not None and (
                now - self._hazard_started_t >= p.hazard_max_time
            ):
                self._hazard_active = False
                self._hazard_present = False
                self._hazard_robot = None
                self._hazard_started_t = None
                self._hazard_clear_since = None
                self._sheep_waiting = False
        return
        clusters = cluster_compact_obstacles(obstacles)
        try:
            px, py, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        except Exception:
            px = py = yaw = 0.0
        c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
        world = []
        for cl in clusters:
            wx = px + c_yaw * cl["cx"] - s_yaw * cl["cy"]
            wy = py + s_yaw * cl["cx"] + c_yaw * cl["cy"]
            world.append((wx, wy))
        # Match compact clusters to previous world tracks.
        used = set()
        current = []
        for cl, (wx, wy) in zip(clusters, world):
            best_i = -1
            best_d = 0.75
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                lx, ly = tr["hist"][-1][1], tr["hist"][-1][2]
                d = math.hypot(wx - lx, wy - ly)
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                used.add(best_i)
                hist = list(self._tracks[best_i]["hist"])
                hist.append((now, wx, wy))
                while hist and now - hist[0][0] > 1.2:
                    hist.pop(0)
                if len(hist) < 2:
                    speed = 0.0
                    disp = 0.0
                else:
                    t0, x0, y0 = hist[0]
                    dt = now - t0
                    disp = math.hypot(wx - x0, wy - y0)
                    speed = disp / dt if dt > 0.12 else 0.0
                current.append((cl, {"hist": hist}, speed, disp))
            else:
                current.append((cl, {"hist": [(now, wx, wy)]}, 0.0, 0.0))

        # Detect a compact moving cluster inside the forward corridor region.
        dynamic = None
        for cl, _tr, speed, disp in current:
            if (
                speed >= p.hazard_speed_threshold
                and disp >= p.hazard_min_disp
                and cl["cx"] > 0.4
                and abs(cl["cy"]) <= p.hazard_max_lateral
                and 3 <= cl["n"] <= 60
            ):
                dynamic = cl
                self._hazard_world = (
                    float(px + c_yaw * cl["cx"] - s_yaw * cl["cy"]),
                    float(py + s_yaw * cl["cx"] + c_yaw * cl["cy"]),
                )
                self._hazard_robot = (float(cl["cx"]), float(cl["cy"]))
                self._hazard_present = True
                self._hazard_active = True
                if self._hazard_started_t is None:
                    self._hazard_started_t = now
                self._hazard_clear_since = None
                break

        self._tracks = [tr for _cl, tr, _s, _d in current]
        if self._tracks:
            # Drop tracks not seen recently.
            self._tracks = [
                tr for tr in self._tracks if now - tr["hist"][-1][0] <= 1.2
            ]

        if not self._hazard_active:
            return

        if dynamic is None and self._hazard_world is not None:
            # Follow the previously flagged hazard cluster by nearest world
            # centroid to know whether it still sits in the corridor.
            hx, hy = self._hazard_world
            best = None
            best_d = 0.95
            for cl, (wx, wy) in zip(clusters, world):
                d = math.hypot(wx - hx, wy - hy)
                if d < best_d:
                    best_d = d
                    best = (cl, wx, wy)
            if best is not None:
                cl, wx, wy = best
                self._hazard_world = (float(wx), float(wy))
                self._hazard_robot = (float(cl["cx"]), float(cl["cy"]))
                self._hazard_present = True
            else:
                self._hazard_present = False
        elif dynamic is not None:
            self._hazard_present = True

        cleared = True
        if self._hazard_present and self._hazard_robot is not None:
            hcx, hcy = self._hazard_robot
            cleared = (abs(hcy) > p.hazard_clear_lateral) or (hcx < -0.5)
        if cleared:
            if self._hazard_clear_since is None:
                self._hazard_clear_since = now
        else:
            self._hazard_clear_since = None

        timed_out = (
            self._hazard_started_t is not None
            and now - self._hazard_started_t >= p.hazard_max_time
        )
        clear_done = (
            self._hazard_clear_since is not None
            and now - self._hazard_clear_since >= p.hazard_clear_time
        )
        if (not self._hazard_present and self._hazard_clear_since is not None
                and now - self._hazard_clear_since >= p.hazard_clear_time) \
                or clear_done or timed_out:
            self._hazard_active = False
            self._hazard_present = False
            self._hazard_world = None
            self._hazard_robot = None
            self._hazard_started_t = None
            self._hazard_clear_since = None
            self._sheep_waiting = False

    def process(
        self, sensor_points: np.ndarray, now: float, pose=None
    ) -> tuple[float, float]:
        """Process one lidar frame and return (linear_x, angular_z)."""
        p = self.params
        self.last_update_time = now
        if sensor_points is None or sensor_points.size == 0:
            return self._fallback(now)

        robot_pts = transform_lidar_points(sensor_points, self.mount)
        if robot_pts.size == 0:
            return self._fallback(now)

        coeff = estimate_ground_plane(
            robot_pts,
            ground_range=p.ground_range,
            cell_size=p.ground_cell_size,
        )
        if coeff is not None:
            self.ground_coeff = coeff
            self.good_ground_streak = min(self.good_ground_streak + 1, 10)
        elif self.ground_coeff is not None and self.good_ground_streak >= 2:
            # Keep the previous local plane for a short time through occlusions.
            pass
        else:
            self.ground_coeff = None

        obstacles = extract_obstacles(
            robot_pts,
            self.ground_coeff,
            max_range=p.max_range,
            min_height=p.min_height,
            max_height=p.max_height,
        )
        if pose is not None:
            self._update_hazards(obstacles, now, pose)
        return self._command_from_obstacles(obstacles, now)

    def _fallback(self, now: float) -> tuple[float, float]:
        if (
            self.last_update_time is not None
            and now - self.last_update_time > self.params.stale_timeout
        ):
            self.last_command = (0.0, 0.0)
        else:
            self.last_command = (0.0, 0.0)
        return self.last_command

    def _command_from_obstacles(
        self, obstacles: np.ndarray, now: float
    ) -> tuple[float, float]:
        p = self.params
        # Dynamic crossing hazard (sheep): while it is identified in the
        # corridor, keep its points out of the avoidance scorer so the robot
        # holds its lane; stop and wait when it reaches the forward lane.
        haz_override = False
        if self._hazard_active and self._hazard_robot is not None:
            hcx, hcy = self._hazard_robot
            if (hcx <= p.sheep_stop_distance
                    and abs(hcy) <= p.sheep_stop_lateral):
                self._sheep_waiting = True
            if self._sheep_waiting:
                haz_override = True
            else:
                keep = np.hypot(
                    obstacles[:, 0] - hcx, obstacles[:, 1] - hcy
                ) > p.hazard_mask_radius
                obstacles = obstacles[keep]
        if self._sheep_waiting:
            self.prev_heading *= 0.82
            self.last_command = (0.0, 0.0)
            self.debug = {
                "obstacles": int(obstacles.shape[0]),
                "hazard": True,
                "waiting": True,
                "haz": self._hazard_robot,
                "center_clear": 0.0,
                "best_heading": 0.0,
                "best_clear": 0.0,
            }
            return self.last_command

        if obstacles.size == 0 or obstacles.shape[0] == 0:
            # Open space (e.g. start/finish clear zone): keep heading and drive.
            self.prev_heading *= 0.8
            self._waiting = False
            self._clear_since = None
            self.debug = {
                "obstacles": 0,
                "hazard": self._hazard_active,
                "waiting": False,
                "best_heading": 0.0,
                "best_clear": p.max_range,
            }
            self.last_command = (float(p.max_speed), 0.0)
            return self.last_command

        headings = corridor_headings(obstacles, p)
        clear = heading_clearances(obstacles, headings, p)
        center_idx = int(np.argmin(np.abs(headings)))
        center_clear = float(clear[center_idx])

        # If the forward corridor is blocked at short range (e.g. a crossing
        # sheep), wait with zero steer instead of spinning through the border.
        # Resume only after the corridor has stayed clear for a moment.
        best_clear_now = float(clear.max())
        if self._waiting:
            if best_clear_now >= p.wait_resume_distance:
                if self._clear_since is None:
                    self._clear_since = now
                timed_out = (
                    self._wait_started is not None
                    and now - self._wait_started >= p.wait_timeout
                )
                if (now - self._clear_since >= p.wait_clear_time) or timed_out:
                    self._waiting = False
                    self._clear_since = None
                else:
                    self.prev_heading *= 0.82
                    self.last_command = (0.0, 0.0)
                    self.debug = {
                        "obstacles": int(obstacles.shape[0]),
                        "waiting": True,
                        "center_clear": center_clear,
                        "best_heading": 0.0,
                        "best_clear": 0.0,
                    }
                    return self.last_command
            elif (
                self._wait_started is not None
                and now - self._wait_started >= p.wait_timeout
            ):
                # Static blocker: give up waiting and fall back to bypass logic.
                self._waiting = False
                self._clear_since = None
            else:
                self._clear_since = None
                self.prev_heading *= 0.82
                self.last_command = (0.0, 0.0)
                self.debug = {
                    "obstacles": int(obstacles.shape[0]),
                    "waiting": True,
                    "center_clear": center_clear,
                    "best_heading": 0.0,
                    "best_clear": 0.0,
                }
                return self.last_command

        if best_clear_now <= p.stop_distance:
            self._waiting = True
            self._wait_started = now
            self._clear_since = None
            self.prev_heading *= 0.82
            self.last_command = (0.0, 0.0)
            self.debug = {
                "obstacles": int(obstacles.shape[0]),
                "waiting": True,
                "center_clear": center_clear,
                "best_heading": 0.0,
                "best_clear": 0.0,
            }
            return self.last_command

        left, right = side_distances(obstacles, p)
        denom = max(left, right, 1e-6)
        side_error = (left - right) / denom
        side_error = float(np.clip(side_error, -1.0, 1.0))
        desired_heading = side_error * math.radians(p.side_bias_deg)
        continuity_heading = self.prev_heading

        score = (
            clear
            - p.side_weight * np.abs(headings - desired_heading)
            - p.continuity_weight * np.abs(headings - continuity_heading)
        )
        best_idx = int(np.argmax(score))
        best_heading = float(headings[best_idx])
        best_clear = float(clear[best_idx])

        # Longitudinal speed from free distance along the chosen corridor.
        if best_clear <= p.stop_distance:
            v_clear = 0.0
        elif best_clear >= p.slow_distance:
            v_clear = p.max_speed
        else:
            frac = (best_clear - p.stop_distance) / (p.slow_distance - p.stop_distance)
            v_clear = p.max_speed * frac

        # Steering: proportional to desired heading; pure pursuit style gain.
        omega = p.steering_gain * best_heading
        omega = float(np.clip(omega, -p.max_turn_rate, p.max_turn_rate))

        # Respect the outer-wheel clamp: v + k*|omega| <= 3.0 m/s.
        max_speed_cmd = p.max_speed
        v_cap = max_speed_cmd - p.k_outer_wheel * abs(omega)
        v = min(v_clear, max(0.0, v_cap))

        # Update memory with a damped heading to avoid sudden reversals.
        self.prev_heading = 0.7 * self.prev_heading + 0.3 * best_heading
        self.debug = {
            "obstacles": int(obstacles.shape[0]),
            "hazard": self._hazard_active,
            "waiting": False,
            "haz": self._hazard_robot,
            "center_clear": center_clear,
            "best_heading": best_heading,
            "best_clear": best_clear,
            "left": left,
            "right": right,
        }
        # Fail-safe: a commanded forward speed with too little free distance
        # collapses to zero; keep small steering to turn away from a blocker.
        if v <= 0.05:
            self.last_command = (0.0, float(omega))
            return self.last_command
        self.last_command = (float(v), float(omega))
        return self.last_command
