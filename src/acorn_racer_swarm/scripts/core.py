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
    central_block_half_width: float = 0.38
    central_block_range: float = 9.0
    central_block_min_points: int = 6
    central_block_min_bin: int = 8
    central_block_span: float = 0.65
    central_block_side_min: int = 3
    central_block_max_height: float = 0.95
    block_resume_delay: float = 3.0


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
        self._blocked = False
        self._blocked_last = None
        self.debug: dict = {}

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.last_command = (0.0, 0.0)
        self.last_update_time = None
        self.good_ground_streak = 0
        self._blocked = False
        self._blocked_last = None
        self.debug = {}

    def process(self, sensor_points: np.ndarray, now: float) -> tuple[float, float]:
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
        if obstacles.size == 0 or obstacles.shape[0] == 0:
            # Open space (e.g. start/finish clear zone): keep heading and drive.
            self.prev_heading *= 0.8
            self._blocked = False
            self._blocked_last = None
            self.debug = {
                "obstacles": 0,
                "blocked": False,
                "best_heading": 0.0,
                "best_clear": p.max_range,
            }
            self.last_command = (float(p.max_speed), 0.0)
            return self.last_command

        # A wide obstacle sitting on the corridor centre (crossing sheep) is
        # waited out, not bypassed: the differential robot can spin into the
        # border while trying to squeeze past. Hay bales sit off-centre.
        ox = obstacles[:, 0]
        oy = obstacles[:, 1]
        central_mask = (
            (ox > 0.35)
            & (ox <= p.central_block_range)
            & (np.abs(oy) <= p.central_block_half_width)
        )
        central_count = int(np.count_nonzero(central_mask))
        central_y = oy[central_mask]
        central_pos = int(np.count_nonzero(central_y > 0.06)) if central_count else 0
        central_neg = int(np.count_nonzero(central_y < -0.06)) if central_count else 0
        if central_count >= 2:
            yspan = float(central_y.max() - central_y.min())
            ymid = float(np.median(central_y))
        else:
            yspan = 0.0
            ymid = 0.0
        # Maximum number of central-band points in any 1 m longitudinal slab;
        # compact hazards (sheep/bales) concentrate in one slab, foliage is
        # spread along the border.
        if central_count:
            cx = ox[central_mask]
            bins = np.floor((cx - 0.35) / 1.0).astype(np.int64)
            binmax = int(np.max(np.bincount(bins - bins.min())))
        else:
            binmax = 0
        if central_count:
            cz = obstacles[central_mask, 2]
            zmin = float(cz.min())
            zmax = float(cz.max())
            zmean = float(cz.mean())
        else:
            zmin = zmax = zmean = 0.0
        # A crossing sheep spans both sides of the centre, is wide across the
        # corridor, is compact along/track-forward (dense 1 m slab), and its
        # proxy body is low (~0.34-0.80 m). Foliage overhang is thinner, spread
        # along the border, and extends to higher leaves.
        central_block = (
            central_count >= p.central_block_min_points
            and central_pos >= p.central_block_side_min
            and central_neg >= p.central_block_side_min
            and yspan >= p.central_block_span
            and abs(ymid) <= 0.30
            and binmax >= p.central_block_min_bin
            and zmean <= p.central_block_max_height
        )
        if central_block:
            self._blocked = True
            self._blocked_last = now
        if self._blocked:
            if (
                self._blocked_last is not None
                and now - self._blocked_last < p.block_resume_delay
            ):
                self.prev_heading *= 0.82
                self.last_command = (0.0, 0.0)
                self.debug = {
                    "obstacles": int(obstacles.shape[0]),
                    "central": central_count,
                    "central_pos": central_pos,
                    "central_neg": central_neg,
                    "yspan": round(yspan, 3),
                    "ymid": round(ymid, 3),
                    "binmax": binmax,
                    "zmean": round(zmean, 3),
                    "zmin": round(zmin, 3),
                    "zmax": round(zmax, 3),
                    "blocked": True,
                    "best_heading": 0.0,
                    "best_clear": 0.0,
                }
                return self.last_command
            self._blocked = False
            self._blocked_last = None

        headings = corridor_headings(obstacles, p)
        clear = heading_clearances(obstacles, headings, p)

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
            "central": central_count,
            "central_pos": central_pos,
            "central_neg": central_neg,
            "yspan": round(yspan, 3),
            "ymid": round(ymid, 3),
            "binmax": binmax,
            "zmean": round(zmean, 3),
            "zmin": round(zmin, 3),
            "zmax": round(zmax, 3),
            "blocked": False,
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
