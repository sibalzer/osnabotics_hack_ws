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
    pitch: float = 0.1745329252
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
    # --- wall-centreline follower ---
    wall_min_height: float = 0.45
    wall_max_height: float = 2.2
    wall_x_min: float = 0.65
    wall_x_max: float = 7.5
    wall_slice: float = 0.30
    wall_min_width: float = 2.65
    wall_max_width: float = 5.30
    wall_min_support: int = 4
    pursuit_lookahead: float = 3.0
    a_lat_max: float = 2.5
    curvature_blend: float = 0.20
    steering_filter: float = 0.65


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
        return np.empty((0, 2))
    return np.column_stack((x[mask], y[mask]))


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


@dataclass
class WallCenterline:
    """Robust local corridor centreline fitted from the lidar walls."""

    valid: bool = False
    center: float = 0.0        # corridor centre lateral offset at robot x=0
    look_y: float = 0.0        # centre lateral position at pursuit lookahead
    heading: float = 0.0       # centreline heading at lookahead (rad)
    curvature: float = 0.0     # curvature (+ = left bend)
    width: float = 0.0         # median wall-to-wall separation (m)
    support: int = 0           # slices used


def _slice_peak(vals: np.ndarray, bin_w: float = 0.15, win_bins: int = 3,
                min_count: int = 3) -> tuple[float, int] | None:
    """Return (median, support) of the densest lateral cluster in a slice."""
    if vals.size < min_count:
        return None
    lo = math.floor(float(vals.min()) / bin_w) * bin_w
    hi = math.ceil(float(vals.max()) / bin_w) * bin_w + bin_w
    nb = max(3, int(round((hi - lo) / bin_w)))
    edges = lo + np.arange(nb + 1) * bin_w
    hist, _ = np.histogram(vals, bins=edges)
    smooth = np.convolve(hist.astype(float), np.ones(win_bins), mode="same")
    best = int(np.argmax(smooth))
    if smooth[best] < min_count:
        return None
    c = (edges[best] + edges[best + 1]) * 0.5
    half = 0.5 * win_bins * bin_w
    inside = vals[(vals >= c - half) & (vals <= c + half)]
    if inside.size == 0:
        return None
    return float(np.median(inside)), int(round(smooth[best]))


def estimate_wall_centerline(
    robot_points: np.ndarray,
    plane: np.ndarray | None,
    params: ControllerParams | None = None,
) -> WallCenterline:
    """Fit the corridor centreline as the midpoint between both maize walls.

    Only returns at lower-wall height are used (>=0.45 m), which excludes hay
    bales (<=0.50 m high on all but their top edge and thinner), terrain
    residual bumps and most overhanging foliage.  Each forward slice picks
    the densest lateral cluster on either side as the wall; the pair must
    have a plausible wall-to-wall separation, which rejects one-sided bales
    or stray leaves.  A robust quadratic fit gives the local centreline.
    """
    p = params or ControllerParams()
    out = WallCenterline()
    if robot_points is None or robot_points.size == 0:
        return out
    pts = np.asarray(robot_points, dtype=np.float64)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    if plane is not None:
        ground_z = plane[0] * x + plane[1] * y + plane[2]
    else:
        ground_z = np.zeros_like(z)
    height = z - ground_z
    dist = np.hypot(x, y)
    mask = (
        (x >= p.wall_x_min - 0.1)
        & (x <= p.wall_x_max + 0.1)
        & (height >= p.wall_min_height)
        & (height <= p.wall_max_height)
        & (dist <= 12.2)
    )
    if np.count_nonzero(mask) < 12:
        return out
    xm, ym = x[mask], y[mask]
    centers = np.arange(p.wall_x_min, p.wall_x_max + 1e-9, p.wall_slice)
    half = p.wall_slice * 0.5
    xs, mids, weights, widths = [], [], [], []
    for c in centers:
        sel = (xm >= c - half) & (xm <= c + half)
        if np.count_nonzero(sel) < 4:
            continue
        yv = ym[sel]
        left = _slice_peak(yv[yv > 0.10], min_count=3)
        right = _slice_peak(yv[yv < -0.10], min_count=3)
        if left is None or right is None:
            continue
        yl, cl = left
        yr, cr = right
        width = yl - yr
        if not (p.wall_min_width <= width <= p.wall_max_width):
            continue
        xs.append(float(c))
        mids.append(0.5 * (yl + yr))
        widths.append(width)
        weights.append(max(1.0, min(cl, cr)) ** 0.5)
    out.support = len(xs)
    if len(xs) < p.wall_min_support:
        return out
    xa = np.asarray(xs, dtype=np.float64)
    ma = np.asarray(mids, dtype=np.float64)
    wa = np.asarray(weights, dtype=np.float64)
    # Nearby slices matter more for the lateral offset; far ones stabilise
    # curvature without letting distant foliage dominate.
    wa = wa * np.clip(1.0 - 0.06 * xa, 0.55, 1.0)
    deg = 2 if len(xs) >= 5 else 1
    coeff = None
    keep = np.ones(len(xs), dtype=bool)
    for _ in range(2):
        xf, yf, wf = xa[keep], ma[keep], wa[keep]
        if xf.size <= deg:
            break
        if deg == 2:
            design = np.column_stack((xf * xf, xf, np.ones_like(xf)))
        else:
            design = np.column_stack((xf, np.ones_like(xf)))
        sw = np.sqrt(wf)
        try:
            coeff, *_ = np.linalg.lstsq(
                design * sw[:, None], yf * sw, rcond=None
            )
        except np.linalg.LinAlgError:
            coeff = None
            break
        pred = np.polyval(coeff, xa)
        resid = np.abs(pred - ma)
        keep = resid <= 0.35
        if np.count_nonzero(keep) < max(3, deg + 1):
            order = np.argsort(resid)
            keep = np.zeros(len(xs), dtype=bool)
            keep[order[:max(3, deg + 1)]] = True
    if coeff is None or not np.isfinite(coeff).all():
        return out
    pred = np.polyval(coeff, xa)
    inliers = int(np.count_nonzero(np.abs(pred - ma) <= 0.45))
    if inliers < max(4, int(math.ceil(0.5 * len(xs)))):
        return out
    out.width = float(np.median(widths))
    out.center = float(np.polyval(coeff, 0.0))
    out.look_y = float(np.polyval(coeff, p.pursuit_lookahead))
    if not (math.isfinite(out.center) and math.isfinite(out.look_y)):
        return out
    if abs(out.center) > 1.85 or abs(out.look_y) > 3.0:
        return out
    out.curvature = float(
        2.0 * coeff[0] / (1.0 + coeff[1] ** 2) ** 1.5
    )
    out.heading = float(math.atan2(out.look_y, p.pursuit_lookahead))
    out.valid = True
    return out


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
        self.prev_omega = 0.0
        self.last_command = (0.0, 0.0)
        self.last_update_time: float | None = None
        self.good_ground_streak = 0
        self.last_debug: dict = {}
        self._target_world: np.ndarray | None = None
        self._last_fit_time: float | None = None
        self._kappa_est = 0.0
        self._y_offset_est = 0.0

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.prev_omega = 0.0
        self.last_command = (0.0, 0.0)
        self.last_update_time = None
        self.good_ground_streak = 0
        self.last_debug = {}
        self._target_world = None
        self._last_fit_time = None
        self._kappa_est = 0.0
        self._y_offset_est = 0.0

    def process(
        self,
        sensor_points: np.ndarray,
        now: float,
        pose: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Process one lidar frame and return (linear_x, angular_z).

        ``pose`` is the planar odometry ``[x, y, yaw]`` in the world frame when
        available; it is used only to hold the last local centreline target
        through brief occlusions.  Without odometry the controller works in
        the robot frame and may be tested as a pure function.
        """
        p = self.params
        prev_time = self.last_update_time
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
        est = estimate_wall_centerline(robot_pts, self.ground_coeff, p)
        dt = 0.1 if prev_time is None else min(max(now - prev_time, 0.02), 0.3)
        return self._command_from_centerline(est, obstacles, now, pose, dt)

    def _fallback(self, now: float) -> tuple[float, float]:
        if (
            self.last_update_time is not None
            and now - self.last_update_time > self.params.stale_timeout
        ):
            self.last_command = (0.0, 0.0)
        else:
            self.last_command = (0.0, 0.0)
        return self.last_command

    def _command_from_centerline(
        self,
        est: WallCenterline,
        obstacles: np.ndarray,
        now: float,
        pose: np.ndarray | None,
        dt: float,
    ) -> tuple[float, float]:
        p = self.params
        look = p.pursuit_lookahead
        cy = sy = 1.0
        if pose is not None:
            cy = math.cos(float(pose[2]))
            sy = math.sin(float(pose[2]))

        if est.valid:
            # Place the fitted centreline point at lookahead into the world.
            target = np.array(
                [
                    float(pose[0]) + cy * look - sy * est.look_y,
                    float(pose[1]) + sy * look + cy * est.look_y,
                ],
                dtype=np.float64,
            ) if pose is not None else np.array([look, est.look_y], dtype=np.float64)
            if (pose is not None and self._target_world is not None
                    and self._last_fit_time is not None
                    and 0.0 <= now - self._last_fit_time < 0.5):
                target = 0.70 * target + 0.30 * self._target_world
            self._target_world = target
            self._last_fit_time = now
            kval = float(np.clip(est.curvature, -1.2, 1.2))
            self._kappa_est = 0.5 * self._kappa_est + 0.5 * kval
            self._y_offset_est = float(np.clip(est.center, -1.8, 1.8))
        else:
            # Brief occlusion: hold the last world target; prolonged loss falls
            # back to straight-ahead driving along the current heading.
            stale = (self._last_fit_time is None
                     or now - self._last_fit_time > 1.2)
            if self._target_world is None or stale:
                if pose is not None:
                    self._target_world = np.array(
                        [float(pose[0]) + cy * look, float(pose[1]) + sy * look],
                        dtype=np.float64,
                    )
                else:
                    self._target_world = np.array([look, 0.0], dtype=np.float64)
            self._kappa_est *= 0.90
            self._y_offset_est *= 0.90

        if pose is not None:
            dx = float(self._target_world[0]) - float(pose[0])
            dy = float(self._target_world[1]) - float(pose[1])
            tx = cy * dx + sy * dy
            ty = -sy * dx + cy * dy
        else:
            tx = float(self._target_world[0])
            ty = float(self._target_world[1])

        target_dist = math.hypot(tx, ty)
        if tx < 0.25 or target_dist < 1.0:
            # The held target is beside/behind us; re-anchor ahead.
            if pose is not None:
                tx = look
                ty = 0.0
                self._target_world = np.array(
                    [float(pose[0]) + cy * look, float(pose[1]) + sy * look],
                    dtype=np.float64,
                )
            else:
                tx, ty = look, 0.0
            target_dist = math.hypot(tx, ty)

        # Pure-pursuit curvature toward the centreline lookahead point.
        k_pp = 2.0 * ty / max(target_dist * target_dist, 1.0)
        k_pp = float(np.clip(k_pp, -1.0, 1.0))
        k_use = (1.0 - p.curvature_blend) * k_pp + p.curvature_blend * self._kappa_est
        k_use = float(np.clip(k_use, -1.0, 1.0))

        # Slow only when the bend is genuinely sharper than cruising allows;
        # straight and normal hidden curves (radius >= ~4.5 m) stay near 3 m/s.
        v_curve = math.sqrt(p.a_lat_max / max(abs(k_use), 0.03))
        v_target = min(p.max_speed, v_curve)
        w_des = float(np.clip(v_target * k_use, -p.max_turn_rate, p.max_turn_rate))
        v_cap = p.max_speed - p.k_outer_wheel * abs(w_des)
        v = min(v_target, max(0.0, v_cap))

        alpha = p.steering_filter
        w = self.prev_omega + alpha * (w_des - self.prev_omega)
        w = float(np.clip(w, -p.max_turn_rate, p.max_turn_rate))
        v = min(v, max(0.0, p.max_speed - p.k_outer_wheel * abs(w)))

        heading = math.atan2(ty, max(tx, 1e-6))
        self.prev_heading = 0.5 * self.prev_heading + 0.5 * heading
        self.prev_omega = w
        self.last_debug = {
            "n": int(obstacles.shape[0]),
            "g": None if self.ground_coeff is None else round(float(self.ground_coeff[2]), 3),
            "gs": self.good_ground_streak,
            "fit": int(est.valid), "sup": int(est.support),
            "y0": round(est.center if est.valid else self._y_offset_est, 2),
            "y3": round(est.look_y if est.valid else 0.0, 2),
            "hd": round(math.degrees(heading), 1),
            "k": round(k_use, 3), "kp": round(k_pp, 3),
            "ke": round(self._kappa_est, 3),
            "w": round(est.width if est.valid else 0.0, 2),
            "L": round(target_dist, 2),
        }
        if v <= 0.05:
            self.last_command = (0.0, float(w))
            return self.last_command
        self.last_command = (float(v), float(w))
        return self.last_command
