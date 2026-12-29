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

try:
    from . import behavior, perception, planner  # type: ignore
except ImportError:
    import behavior, perception, planner  # type: ignore

# Moved to behavior.py (bit-exact extraction); re-exported so the public
# API stays unchanged without a circular import.
rotational_clearances = behavior.rotational_clearances

# Moved to perception.py (bit-exact extraction); re-exported so the
# public API stays unchanged without a circular import.
rotation_matrix = perception.rotation_matrix
transform_lidar_points = perception.transform_lidar_points
estimate_ground_plane = perception.estimate_ground_plane
estimate_local_ground = perception.estimate_local_ground
local_ground_heights = perception.local_ground_heights
plane_terrain_misfit = perception.plane_terrain_misfit
plane_terrain_far_gate = perception.plane_terrain_far_gate
rows_visible = perception.rows_visible
extract_obstacles = perception.extract_obstacles

# Moved to planner.py (bit-exact extraction); re-exported so the public
# API stays unchanged without a circular import.
corridor_headings = planner.corridor_headings
heading_clearances = planner.heading_clearances
side_distances = planner.side_distances
plan_corridor_arcs = planner.plan_corridor_arcs
ArcPlanner = planner.ArcPlanner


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
    steering_filter: float = 0.0
    stop_distance: float = 0.90
    slow_distance: float = 3.5
    lookahead_m: float = 6.0
    stale_timeout: float = 0.6
    # --- curvature dynamic-window corridor planner (lidar + odometry only) ---
    plan_k_max: float = 0.35
    plan_k_step: float = 0.025
    plan_range_m: float = 10.0
    plan_step_m: float = 0.25
    plan_first_m: float = 0.5
    plan_cell_m: float = 0.10
    plan_margin_m: float = 0.02
    plan_curvature_penalty: float = 0.15
    plan_balance_weight: float = 0.5
    # --- lidar sheep-crossing wait (uses only robot lidar + odometry) ---
    sheep_wait_enable: bool = True
    sheep_min_path: float = 85.0
    sheep_min_height: float = 0.55
    sheep_max_height: float = 0.90
    sheep_cell: float = 0.30
    sheep_min_cell_points: int = 3
    sheep_min_points: int = 28
    sheep_min_cells: int = 5
    sheep_max_x_span: float = 0.72
    sheep_min_y_span: float = 0.55
    sheep_max_y_span: float = 1.35
    sheep_min_aspect: float = 1.55
    # A2: 0.85 (A1) still missed the measured graze offsets 0.87-1.15 m
    # (F1 band miss, 8 of 14 unrecognised contacts).  1.2 covers the largest
    # tested offset (1.13 m + 0.06 m grid tolerance = 1.19 m) and stays
    # strictly inside the blocking band (sheep_close_y 1.35), so every
    # triggered body is a potential blocker.  The close band still decides
    # blocking; the trigger band only starts the wait.
    sheep_trigger_y: float = 1.2
    sheep_close_y: float = 1.35
    sheep_confirm_frames: int = 2
    sheep_min_x: float = 1.2
    # B1: measured lidar-return flicker gaps were 0.31-0.6 s; releasing after
    # 0.6 s of cluster absence let the wait end while the lane was still
    # blocked and the generic law re-crept the robot into the contact zone.
    sheep_clear_time: float = 2.5
    # Motion-coupled release tail, trend-keyed: the full 2.5 s absence
    # tail above applies by default.  It shortens to
    # sheep_clear_time_fast = 3 x dt (one frame more than the tier-1
    # confirm latency) only when the body is measurably leaving the lane:
    # the last two blocking sightings show strictly growing |cy|
    # (magnitude -- the lane is symmetric, so a body leaving at +cy or -cy
    # both show growing |cy|; a body running inward past the edge shows a
    # decreasing trend and never takes the fast tail) and the last is
    # at/near the band edge (|cy| >= sheep_clear_edge).  A single sighting
    # or a decreasing trend keeps the conservative tail (flicker gaps
    # 0.31-0.6 s must be held).  A body leaving the blocking band while
    # moving outward cannot re-enter it within the fast tail, and if it
    # did, the trigger re-arms immediately (no cooldown after a
    # non-timeout release) and re-latches on the next in-band frame.  No
    # release condition references a sheep speed or crossing duration; the
    # lane-free decision stays the planner's measured free distance
    # (sheep_release_free).
    sheep_clear_edge: float = 1.0
    sheep_clear_time_fast: float = 0.3
    sheep_min_hold: float = 0.0
    sheep_wait_timeout: float = 15.0
    sheep_trigger_cooldown: float = 8.0
    # B1: a NON-timeout release additionally requires the planner's free
    # distance along the chosen corridor arc (this frame) to be at least
    # this far, i.e. the stopped robot must not be able to re-creep into a
    # still-blocked lane.  Set to slow_distance so "clear" means "full speed
    # ahead is available again".  The 15 s timeout path is unaffected (a
    # static look-alike still costs exactly one timeout).
    sheep_release_free: float = 3.5
    # --- blocked-ahead reverse recovery (no ground truth; odom/lidar only) ---
    recovery_enable: bool = True
    recovery_zero_speed: float = 0.08
    recovery_stuck_time: float = 1.0
    recovery_reverse_speed: float = 1.2
    recovery_reverse_time: float = 1.4
    recovery_cooldown: float = 0.5
    recovery_hold_time: float = 9.0
    recovery_hold_time_early: float = 1.5
    recovery_early_path: float = 100.0
    recovery_orbit_window: float = 3.0
    recovery_orbit_radius: float = 1.3
    # Check lidar returns behind the robot before starting or continuing a reverse.
    recovery_rear_check: bool = True
    recovery_rear_extent_m: float = 0.29
    recovery_rear_margin_m: float = 0.15
    recovery_rear_half_width_m: float = 0.25
    recovery_rear_min_move_m: float = 0.15
    # Multi-scale full-speed orbit detector (odom yaw sweep over ~6 s).
    recovery_orbit_yaw_enable: bool = True
    recovery_orbit_yaw_window: float = 6.0
    recovery_orbit_yaw_min: float = 2.4
    recovery_orbit_yaw_min_radius: float = 1.2
    recovery_orbit_yaw_max_radius: float = 4.0
    recovery_orbit_yaw_min_speed: float = 0.5
    recovery_orbit_yaw_chord_tol: float = 0.15
    # --- in-place spin escape after repeated front+rear blocked holds ---
    # A static dead end (corridor blocked ahead AND lidar obstacle behind the
    # safe reverse margin) deadlocks the hold -> abort loop. After
    # ``escape_after_rb`` such aborted cycles, spin in place for a bounded
    # time toward the side with the larger clearance instead of holding.
    escape_enable: bool = True
    escape_after_rb: int = 2
    escape_spin_time: float = 0.8
    escape_spin_rate: float = 1.6
    # True hard deadlock cap: after this many consecutive bounded spins the
    # dead end is clearly not escapable by orientation alone (the robot
    # never drove forward or reversed between spins), so further escapes
    # alternate the spin direction instead of always chasing the freer
    # side, which would repeat the identical spin forever. The counter
    # resets whenever the robot drives forward again or starts a reverse.
    escape_max_repeats: int = 3
    # --- local 2.5D ground model (sensor cloud only). On hilly terrain a
    #     single 9 m plane misfits the surface by metres and turns the
    #     terrain itself into a phantom obstacle floor; the per-cell
    #     min-z envelope below measures heights against the true local
    #     surface instead. The plane path stays as fallback. ---
    local_ground_enable: bool = True
    local_ground_range: float = 12.0
    local_ground_cell: float = 0.5
    local_ground_z_min: float = -12.0
    local_ground_min_support_cells: int = 16
    local_ground_support_points: int = 2
    local_ground_fill_iters: int = 128
    # A return within this vertical band above the lowest return of its own
    # grid cell is terrain surface (slope top / roughness), not an obstacle.
    local_ground_surface_band: float = 0.30
    # The plane path (bit-identical to the single-plane behaviour) is kept
    # while the terrain's per-cell ground minima agree with the fitted
    # plane within this band (median |residual|, see
    # plane_terrain_misfit). On flat ground the minima sit on the plane to
    # within ~2 cm of sensor noise; on a sustained slope the min-in-cell fit
    # biases the plane down-slope and the terrain surface rides 0.1-0.3 m
    # above it (phantom floor). 0.08 m is 4-16x the flat noise floor and
    # below the smallest measured slope misfit (0.09 m on real stall
    # frames). Beyond it, the local envelope takes over.
    local_ground_planar_tol: float = 0.08


@dataclass
class StartEscapeGuard:
    """Candidate-only start-escape guard (switch, NOT a ControllerParams
    field: a new params field would shift the pinned characterization
    asdict block).  ``ControllerCore(..., start_escape_guard=None)`` keeps
    the bit-identical baseline; the guard instance enables the four
    candidate branches (far-field ground gate, start/corridor gate,
    lost-track reacquire, fresh ``_fallback`` debug).  All thresholds are
    candidate-side; see test/plans/start_escape_ground_gate.md.

    3a-v2: ``rowok_dist_max_m`` doubles as the lost-track trigger's
    breakthrough-gate threshold - a streak frame needs BOTH side sectors
    clear beyond it (``side_distances`` vs the planner's own sector
    geometry), so inside the corridor (at least one side always carries
    a row return) the odometry-only deviation never triggers."""
    # (b) start/corridor gate: no confirmed pose, within the start window,
    # no bilateral rows, corridor still free ahead -> clamp |k|.
    start_gate_max_dist_m: float = 6.0
    start_gate_max_curv: float = 0.1
    start_gate_free_straight_min_m: float = 6.0
    # (a) far-field ground gate: far-band [lo, hi] residual/phantom test
    # that may additionally switch the ground model to the local envelope.
    far_gate_lo_factor: float = 0.75  # times params.ground_range (6.75 m)
    far_gate_hi_m: float = 10.0  # = params.plan_range_m
    far_gate_phantom_min_cells: int = 2
    # rowok: bilateral maize-row evidence from obstacle line returns.
    rowok_min_pts: int = 4
    rowok_x_span_m: float = 2.5
    rowok_dist_min_m: float = 1.0
    rowok_dist_max_m: float = 4.5
    rowok_lat_max_m: float = 2.0
    rowok_sector_min_deg: float = 15.0
    rowok_sector_max_deg: float = 100.0
    # (c) lost track: lateral odometry deviation from the confirmed line.
    lost_lat_m: float = 1.0
    lost_streak_frames: int = 3
    reverse_speed_mps: float = 1.2
    reverse_max_s: float = 2.0
    reacquire_window_s: float = 3.0
    # run_06 fix (test/plans/startfix_lost_return_fix.md): the lost
    # response must be a bounded RETURN along the last confirmed odom
    # pose, not an in-place reverse -- and with rowok=0 (no row
    # evidence) it is capped below the 1.2 m/s reverse speed.  The P
    # heading gain (1/s, ~0.5 s heading time constant) converges the
    # heading onto the confirmed-axis-perpendicular target inside the
    # 2.0 s reverse budget for any initial heading error; the angular
    # rate is clamped to the EXISTING spin budget
    # (params.escape_spin_rate).  No new ControllerParams fields, no
    # GT/track/seed values.
    return_speed_mps: float = 0.5
    return_kp: float = 2.0


@dataclass
class ReturnTrackGuard:
    """Return-to-track guard (v0.6 spec; productionized on v0.7.1).

    Candidate-only switch, NOT a ControllerParams field (the pinned
    characterization asdict block must not grow; same convention as
    ``start_escape_guard``): ``ControllerCore(...,
    return_track_guard=None)`` keeps the bit-identical baseline, and an
    instance activates the post-start-region breakout gate (start region
    done, no bilateral rows, both side sectors clear beyond the existing
    4.5 m rowok band edge, planner moving), the 1.0 s confirmation, and
    the bounded reverse on the own odometry trace toward the last
    confirmed pose.

    Deliberately only three fields: every other threshold is REUSED, not
    re-declared -- the start guard's ``lost_lat_m`` /
    ``return_speed_mps`` / ``return_kp``, ControllerParams'
    ``escape_spin_rate`` / recovery-rear envelope / ``stale_timeout``.
    Only the return-specific bounds are new (the 1.0 s confirmation
    window, the 20 m / 40 s return caps).  ``lost_confirm_s`` equals the
    existing 1.0 s stuck-time value by design.
    """
    lost_confirm_s: float = 1.0
    return_max_s: float = 40.0
    return_max_m: float = 20.0


@dataclass
class WedgeReturnGuard:
    """Wedge/in-row stall guard (Gate W, v0.7.1; default OFF).

    Candidate-only switch, NOT a ControllerParams field (the pinned
    characterization asdict block must not grow; same convention as
    ``start_escape_guard`` / ``return_track_guard``): ``ControllerCore(...,
    wedge_return_guard=None)`` keeps the bit-identical baseline, and an
    instance activates the second error guard for the in-row wedge
    (rowok lost between the border rows for a long dwell without
    progress and with the recovery budget exhausted).  The guard only
    runs while the return and start guards are set as well (its action
    reuses the start guard's ``lost_lat_m`` / ``return_speed_mps`` /
    ``return_kp`` and the return guard's 20 m / 40 s caps and
    own-odometry trace ring, read only; Gate C is untouched).

    Deliberately only four fields: the dwell threshold (30-45 s band,
    chosen 35 s), the 10 s progress-slide window and chord cap (no
    progress), and the recovery-budget axis (freeze into a local gate:
    delta recovery_count + observed spin windows since the loss onset,
    never a global ControllerParams recovery cap).  Every other bound is
    REUSED: ControllerParams' ``escape_spin_rate`` / recovery-rear
    envelope / ``stale_timeout``, the start guard's ``rowok_dist_max_m``
    (the 4.5 m side band edge, complement to Gate C), and the return
    guard's ``lost_confirm_s`` / ``reacquire_window_s`` /
    ``return_max_m`` / ``return_max_s``.
    """
    loss_min_s: float = 35.0
    progress_window_s: float = 10.0
    progress_max_m: float = 1.5
    recovery_attempts_min: int = 3


class ControllerCore:
    """Stateful pure controller: feed sensor snapshots, get commands."""

    def __init__(
        self,
        mount: LidarMount | None = None,
        params: ControllerParams | None = None,
        start_escape_guard: StartEscapeGuard | None = None,
        hold_short_enable: bool = False,
        planner: planner.Planner | None = None,
        sheep_prereg_enable: bool = False,
        sheep_static_rehold_enable: bool = False,
        sheep_static_rehold_window: float = 90.0,
        sheep_static_rehold_radius: float = 1.0,
        sheep_static_rehold_rest_enable: bool = False,
        sheep_edge_confirm_enable: bool = False,
        sheep_timeout_decay_enable: bool = False,
        sheep_timeout_decay_reset_path: float = 20.0,
        return_track_guard: ReturnTrackGuard | None = None,
        wedge_return_guard: WedgeReturnGuard | None = None,
    ):
        self.mount = mount or LidarMount()
        self.params = params or ControllerParams()
        self.ground_coeff: np.ndarray | None = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
        # Planner's free distance along the chosen corridor arc this frame
        # (inf until the first planner run); read by the sheep-release gate
        # (see sheep_release_free).
        self.last_free = float("inf")
        self.last_update_time: float | None = None
        self.good_ground_streak = 0
        self.local_ground_cells = 0
        self.last_debug: dict = {}
        self._sheep_streak = 0
        self._sheep_waiting = False
        self._sheep_wait_start: float | None = None
        self._sheep_clear_start: float | None = None
        self._sheep_noticed = 0
        self._sheep_cooldown_until = 0.0
        # |cy| of the last (and the one before the last) blocking cluster
        # sighting (the release tail is coupled to the |cy| *trend* across
        # them: growing magnitude = leaving the lane; see sheep_clear_edge).
        # -1.0 = "no previous sighting yet".
        self._sheep_prev_block_cy = -1.0
        self._sheep_last_block_cy = 0.0
        # Sheep pre-alert (preregistration) candidate state: constructor-
        # only switch (no ControllerParams field; the characterization
        # structure gate pins the dataclass asdict).  Default OFF: no
        # state, no debug key, bit-identical baseline.  When on, a dense
        # single in-band frame arms ``_sheep_prereg`` (frame counter of
        # the sensor window) and holds v=0 at the existing clear line
        # while armed; it never latches a wait by itself (tier-1
        # 2-frame confirm only); see behavior._update_sheep_wait.
        self._sheep_prereg_enable = bool(sheep_prereg_enable)
        self._sheep_prereg: int | None = None
        # run_16 re-hold suppression (constructor-only switch, see
        # behavior._update_sheep_wait): a candidate that ran a timeout
        # (the FULL sheep_wait_timeout or the halved staggered limit --
        # EVERY timeout release anchors, Fix B run_09 Ep3+Ep4) is a
        # static look-alike, not a sheep -- anchor
        # it at its WORLD position (odometry pose transform of the last
        # blocking cluster; fail-open: no pose -> no anchor) with the
        # release time, and inside the window a NEW latch whose trigger
        # cluster is within the radius of the anchor is the same spot:
        # suppress it.  Default OFF: no state, no debug key,
        # bit-identical baseline (no ControllerParams field; the
        # characterization structure gate pins the dataclass asdict).
        self._sheep_static_enable = bool(sheep_static_rehold_enable)
        self._sheep_static_window = float(sheep_static_rehold_window)
        self._sheep_static_radius = float(sheep_static_rehold_radius)
        # (wx, wy, t_release) world anchor of the last timed-out static
        # candidate (None until a timeout release sets it; never set with
        # the switch OFF).
        self._sheep_static_anchor: tuple[float, float, float] | None = None
        # Last blocking-cluster centre (cx, cy, robot frame) seen while
        # waiting: the timeout-release anchor transform source (None until
        # the first waiting frame with a blocking cluster).
        self._sheep_static_block_xy: tuple[float, float] | None = None
        # Moving detection for the anchor gate (switch-ON only):
        # _sheep_static_obs_pts is the previous streak frame's anchor-near
        # trigger cluster WORLD point sets; _sheep_static_obs_moving is
        # set when any current cluster has a world point without an
        # identity-matching previous point / newly appeared (not the
        # identical stationary rest object) -> the moving detection
        # latches and is never suppressed (safety-first, CLAUDE-Vorgabe C).
        self._sheep_static_obs_pts: list[np.ndarray] | None = None
        self._sheep_static_obs_moving = False
        # v0.7.1 rest-object re-hold (constructor-only switch, NOT a
        # ControllerParams field -- the pinned characterization asdict
        # block must not grow; same convention as
        # sheep_static_rehold_enable).  The re-hold gate's "same
        # stationary object" test: every current anchor-near trigger
        # cluster's WORLD point set vs the anchor-time reference
        # (_sheep_static_rest_ref, captured from _sheep_static_block_pts
        # at the timeout release) by one-direction retained fraction
        # (>= 80 % of the current points within 5 cm of the reference;
        # pose-robust, see behavior._SHEEP_STATIC_REST_*) plus point
        # count ratio (>= 50 % of the reference's count; catches a
        # small moving object sitting on an old look-alike's footprint
        # -- a real sheep on the old box footprint keeps 0.938 of the
        # retained fraction but only 25 % of the points).  A jittered
        # static look-alike keeps ~99 % of its visible points matched
        # and >= 58 % of its points at every pose the trigger can latch
        # at (measured Gazebo lidar noise floor plus the x >= 1.2 m
        # window approach clip) -> suppressed; a moving sheep is
        # below a gate -> never suppressed (the wait latches,
        # safety-first).  Default OFF:
        # the legacy 1e-6 frame-to-frame identity observation runs
        # (bit-identical); with it on the gate reads only the rest
        # state (the legacy observation branches out before running).
        self._sheep_static_rest_enable = bool(
            sheep_static_rehold_rest_enable)
        self._sheep_static_rest_ref: np.ndarray | None = None
        self._sheep_static_rest_moving = False
        # Raw robot-frame points of the top blocking cluster seen while
        # waiting: the timeout-release rest-reference transform source
        # (None until the first waiting frame with a blocking cluster;
        # written only with the rest switch ON, like the anchor
        # transform source _sheep_static_block_xy beside it).
        self._sheep_static_block_pts: np.ndarray | None = None
        # Max |cy| over the trigger clusters of the last (and the one
        # before the last) streak-counted trigger frame -- the "confirm
        # pair" read by the band-edge tier-1 boundary
        # (_sheep_edge_confirm_enable; boundary sheep_clear_edge).
        # -1.0 = "no trigger frame yet".
        self._sheep_prev_edge_cy = -1.0
        self._sheep_last_edge_cy = -1.0
        self._zero_since: float | None = None
        self._recovery_until: float | None = None
        self._recovery_hold_until: float | None = None
        self._recovery_hold_done = False
        self._recovery_cooldown_until = 0.0
        self._recovery_count = 0
        self._pos_hist: list[tuple[float, float, float]] = []
        self._yaw_hist: list[tuple[float, float, float, float]] = []
        self._rb_streak = 0
        self._escape_until: float | None = None
        self._escape_omega = 0.0
        self._escape_count = 0
        # Stillstand P1 short hold + re-arm invariant: default OFF,
        # constructor-only flag (no ControllerParams field; the
        # characterization structure gate pins the dataclass asdict). When
        # on, a hold without sheep suspicion lasts
        # ``recovery_hold_time_early`` regardless of path distance, and a
        # cancelled or expired hold re-arms only after odom progress from
        # its anchor (``_hold_spot``) -- otherwise the reverse attempt
        # takes over immediately (additive ``hra`` debug).
        self._hold_short_enable = bool(hold_short_enable)
        self._hold_spot: tuple[float, float] | None = None
        # Band-edge tier-1 confirm boundary (blockerfix, default OFF).
        # Constructor-only flag, NOT a ControllerParams field (the pinned
        # characterization asdict block must not grow; same convention as
        # start_escape_guard_enable / hold_short_enable).  When on, a
        # tier-1 confirm pair that touches the band edge (|cy| >
        # sheep_clear_edge on either of the last two trigger frames) needs
        # one extra consecutive in-band frame before the latch (spec:
        # reports/issues/sheep_blockerfix_spec.md).  Off: bit-identical
        # legacy two-frame confirm.
        self._sheep_edge_confirm_enable = bool(
            sheep_edge_confirm_enable)
        # Timeout stagger (Fix C, default OFF; constructor-only switch,
        # NOT a ControllerParams field -- the pinned characterization
        # asdict block must not grow; same convention as
        # sheep_edge_confirm_enable).  A timeout release (at whatever
        # limit was in effect) arms the halved limit for the NEXT wait:
        # ``_sheep_wait_timeout_eff`` = half of sheep_wait_timeout, set
        # at the next latch; further timeouts stay halved (never
        # quartered).  The full limit returns on a NORMAL release or
        # >= ``_sheep_timeout_decay_reset_path`` (default 20.0 m, see
        # behavior.SHEEP_TIMEOUT_DECAY_RESET_M) of own path_distance
        # since the last hold release -- checked only while NOT waiting
        # (no reset during an active hold).  OFF: bit-identical legacy
        # path (the eff value is never read, no shdh debug key).
        self._sheep_timeout_decay_enable = bool(
            sheep_timeout_decay_enable)
        self._sheep_timeout_decay_reset_path = float(
            sheep_timeout_decay_reset_path)
        # armed by a timeout release, disarmed by a normal release or
        # the odom reset above (False = full limit in effect)
        self._sheep_timeout_decay_active = False
        # own path_distance at the last hold release (0.0 = the odom
        # start; the reset-path reference)
        self._sheep_timeout_decay_progress_m = 0.0
        # the limit actually in effect for the current wait (None until
        # the first latch with the switch ON)
        self._sheep_wait_timeout_eff: float | None = None
        self.start_escape_guard = start_escape_guard
        # Start-escape guard state (candidate-only; inert when the guard
        # switch is off -> bit-identical baseline).
        self._seg_confirmed: tuple[float, float, float] | None = None
        self._seg_rowok = 0
        self._seg_lost = False
        self._seg_lost_streak = 0
        self._seg_reverse_ok = False
        self._seg_reverse_v = 0.0
        self._seg_reverse_until: float | None = None
        self._seg_reacquire_until: float | None = None
        # run_06 fix (test/plans/startfix_lost_return_fix.md): the
        # rowok=0 lost response is a RETURN along the last confirmed
        # odom pose (0.5 m/s straight back along the confirmed axis),
        # not an in-place reverse; latched at trigger, cleared
        # whenever the episode ends (heal / halt / fail-open / disarm).
        self._seg_return = False
        self._seg_halt = False
        # 48-series: the halt is time-limited (_seg_halt_since = entry
        # time) and the guard is a start-region guard (_seg_start_done
        # latches once the corridor was stably tracked; see
        # behavior._start_escape_guard_step).
        self._seg_halt_since: float | None = None
        # 48-series v2 / review F1: cumulative rowok time for the
        # flicker-tolerant start latch (see
        # behavior._start_escape_guard_step).
        self._seg_rowok_time: float = 0.0
        self._seg_rowok_last_t: float | None = None
        self._seg_start_done = False
        # 3a-v2 curve view (Kurvenblick): the last planned curvature
        # (the planner's blended prev_kappa), latched at trigger and used
        # by the reacquire hold + seeded onto prev_kappa at every
        # LOST-episode handback (see behavior._start_escape_guard_step).
        self._seg_last_kappa: float = 0.0
        self._gg = 0
        # Inert trace hook (see behavior.behavior_step): None on NO_CLOUD
        # frames, else the frame's (entry, issuing) regime pair.
        self.last_behavior_path = None
        # Return-to-track guard (candidate-only switch, v0.6 spec): the
        # guard instance (None = OFF, bit-identical baseline) plus the
        # guard's per-episode state, all reset() to these same values.
        # Inert unless the guard AND the start-escape guard are both set
        # (the return reuses the start guard's thresholds).
        self.return_track_guard = return_track_guard
        # The own-odometry trace RING (x, y, yaw, path_distance), last
        # <= 20 m, kept by behavior._return_track_observe on every raw
        # frame -- it keeps moving during the return as well (the path
        # distance is odometry and counts the reverse travel too).
        self._rt_trace: list = []
        # The FROZEN return path [(x, y), ...] (confirmed -> trigger),
        # snapshotted from the ring at trigger and untouched afterwards
        # (spec 4.1: "eingefrorene Spur confirmed->Trigger"); the
        # cursor walks it, the ring must not trim it out from under
        # the return.
        self._rt_path: list = []
        self._rt_loss_since: float | None = None  # gate C latch (now)
        self._rt_active = False  # a return episode is running
        self._rt_halt_rta: int | None = None  # terminal halt code latch
        self._rt_start_t: float | None = None  # trigger time (40 s bound)
        self._rt_last_kappa = 0.0  # curvature memory latched at trigger
        self._rt_travel = 0.0  # return travel since trigger (m)
        self._rt_prev_xy: tuple[float, float] | None = None  # chord base
        self._rt_last_pose: tuple[float, float, float] | None = None
        self._rt_odom_bad = False  # non-finite pose / > 1.0 m jump latch
        self._rt_handback = False  # per-frame heal handback marker
        # Wedge-return guard (Gate W, candidate-only switch, v0.7.1,
        # default OFF): the guard instance (None = OFF, bit-identical
        # baseline) plus its own per-episode state, all reset() to these
        # same values.  Inert unless the wedge, return and start guards
        # are all set (the action reuses their bounds and the return
        # guard's own-odometry trace ring, read only).
        self.wedge_return_guard = wedge_return_guard
        # Cumulative rowok=0 dwell of the current loss episode (s).
        self._wr_loss_accum_s = 0.0
        # Time base of the dwell accumulator (None = no episode open).
        self._wr_last_t: float | None = None
        # Pose at the episode onset (informational; never a return target).
        self._wr_loss_start_pose: tuple[float, float, float] | None = None
        # Progress ring [(t, x, y)] over the last progress_window_s,
        # finite poses only (the slide-chord gate; fail-closed if the
        # window is not covered).
        self._wr_prog_hist: list = []
        # The wedge guard's own odometry trace ring (x, y, yaw,
        # path_distance), last <= return_max_m (20 m) / <= 512 entries,
        # fed by _wedge_return_observe on every raw frame with finite
        # points (same structure and trimming as the return guard's
        # ring; the frozen wedge path is snapshotted from it at trigger).
        self._wr_trace: list = []
        # _recovery_count at the episode onset (the recovery-budget
        # axis is local: delta + observed spin windows, no global cap).
        self._wr_rn_at_loss = 0
        # Observed spin windows inside the episode (transitions of
        # _escape_until from None/expired to active).
        self._wr_spin_episodes = 0
        # Effective active state of _escape_until on the previous frame.
        self._wr_spin_prev = False
        # Start time of the current rowok=1 stretch (heal/reset timer).
        self._wr_ok_since: float | None = None
        # One-attempt-per-episode latch (cleared only by sustained
        # rowok=1 >= lost_confirm_s, a sheep wait claim, a start-guard /
        # Gate C claim, a NO_CLOUD frame (pre-attempt only), or reset()).
        self._wr_done = False
        # A bounded reverse on the frozen own-odometry path is running.
        self._wr_active = False
        # Terminal halt code latch (wra; None = no halt).
        self._wr_halt_code: int | None = None
        # Entry time of the halt (the reacquire_window_s bound).
        self._wr_halt_since: float | None = None
        # Trigger time (the return_max_s bound) and accumulated reverse
        # travel (m, odometry chord; the trigger frame counts 0).
        self._wr_start_t: float | None = None
        self._wr_travel = 0.0
        self._wr_prev_xy: tuple[float, float] | None = None
        # FROZEN own-odometry path [(x, y), ...] snapshotted from the
        # wedge's own trace ring at trigger (oldest -> trigger pose).
        self._wr_path: list = []
        # Curvature memory latched at trigger (prev_kappa seed on heal).
        self._wr_last_kappa = 0.0
        # Non-finite / > 1.0 m odometry jump latch (while reactive or
        # while a pre-attempt episode is open; cleared by episode reset
        # only -- fail-closed, plan revision R1).
        self._wr_odom_bad = False
        # Raw-message gap / no-message latch (pre-perception).
        self._wr_no_message = False
        # Per-frame heal handback marker.
        self._wr_handback = False
        # Cumulative trigger count (debug key wrn; reset() only).
        self._wr_count = 0
        # Last finite odometry pose (the NO_CLOUD fallback pose and the
        # jump-check base).
        self._wr_last_pose: tuple[float, float, float] | None = None
        # Planner seam (b03 process() decomposition): the single protocol
        # and the default corridor-arc decision.  The constructor keyword
        # is the only injection point (no ROS parameter or flag); with no
        # adapter the unchanged default path runs.
        self._planner = (
            planner if planner is not None else ArcPlanner(self))

    def reset(self) -> None:
        self.ground_coeff = None
        self.prev_heading = 0.0
        self.prev_kappa = 0.0
        self.filtered_omega = 0.0
        self._omega_initialized = False
        self.last_command = (0.0, 0.0)
        self.last_free = float("inf")
        self.last_update_time = None
        self.good_ground_streak = 0
        self.local_ground_cells = 0
        self.last_debug = {}
        self._sheep_streak = 0
        self._sheep_waiting = False
        self._sheep_wait_start = None
        self._sheep_clear_start = None
        self._sheep_noticed = 0
        self._sheep_cooldown_until = 0.0
        # |cy| of the last (and the one before the last) blocking cluster
        # sighting (the release tail is coupled to the |cy| *trend* across
        # them: growing magnitude = leaving the lane; see sheep_clear_edge).
        # -1.0 = "no previous sighting yet".
        self._sheep_prev_block_cy = -1.0
        self._sheep_last_block_cy = 0.0
        self._sheep_prereg = None
        # run_16 re-hold suppression state (switch-ON only in effect).
        self._sheep_static_anchor = None
        self._sheep_static_block_xy = None
        self._sheep_static_obs_pts = None
        self._sheep_static_obs_moving = False
        # Rest-object re-hold state (v0.7.1): no reference, not
        # moving, no remembered blocked point set.
        self._sheep_static_rest_ref = None
        self._sheep_static_rest_moving = False
        self._sheep_static_block_pts = None
        # Blockerfix band-edge confirm-pair state (switch-ON only in effect).
        self._sheep_prev_edge_cy = -1.0
        self._sheep_last_edge_cy = -1.0
        # Timeout stagger state (switch-ON only in effect): disarmed, the
        # reference back at the odom start, no limit in effect.
        self._sheep_timeout_decay_active = False
        self._sheep_timeout_decay_progress_m = 0.0
        self._sheep_wait_timeout_eff = None
        self._zero_since = None
        self._recovery_until = None
        self._recovery_hold_until = None
        self._recovery_hold_done = False
        self._recovery_cooldown_until = 0.0
        self._recovery_count = 0
        self._pos_hist = []
        self._yaw_hist = []
        self._rb_streak = 0
        self._escape_until = None
        self._escape_omega = 0.0
        self._escape_count = 0
        self._hold_spot = None
        self._seg_confirmed = None
        self._seg_rowok = 0
        self._seg_lost = False
        self._seg_lost_streak = 0
        self._seg_reverse_ok = False
        self._seg_reverse_v = 0.0
        self._seg_reverse_until = None
        self._seg_reacquire_until = None
        self._seg_return = False
        self._seg_halt = False
        self._seg_halt_since = None
        self._seg_rowok_time = 0.0
        self._seg_rowok_last_t = None
        self._seg_start_done = False
        self._seg_last_kappa = 0.0
        self._gg = 0
        self.last_behavior_path = None
        # Return-to-track guard state: re-armed to the fresh values (the
        # guard instance itself is constructor state, untouched).
        self._rt_trace = []
        self._rt_path = []
        self._rt_loss_since = None
        self._rt_active = False
        self._rt_halt_rta = None
        self._rt_start_t = None
        self._rt_last_kappa = 0.0
        self._rt_travel = 0.0
        self._rt_prev_xy = None
        self._rt_last_pose = None
        self._rt_odom_bad = False
        self._rt_handback = False
        # Wedge-return guard state: re-armed to the fresh values (the
        # guard instance itself is constructor state, untouched; the
        # cumulative trigger count wrn is per-run telemetry and resets
        # with the core).
        self._wr_loss_accum_s = 0.0
        self._wr_last_t = None
        self._wr_loss_start_pose = None
        self._wr_prog_hist = []
        self._wr_trace = []
        self._wr_rn_at_loss = 0
        self._wr_spin_episodes = 0
        self._wr_spin_prev = False
        self._wr_ok_since = None
        self._wr_done = False
        self._wr_active = False
        self._wr_halt_code = None
        self._wr_halt_since = None
        self._wr_start_t = None
        self._wr_travel = 0.0
        self._wr_prev_xy = None
        self._wr_path = []
        self._wr_last_kappa = 0.0
        self._wr_odom_bad = False
        self._wr_no_message = False
        self._wr_handback = False
        self._wr_count = 0
        self._wr_last_pose = None

    def _rear_clearance(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._rear_clearance(self, obstacles, p)

    def _reverse_budget(self, obstacles: np.ndarray, p: ControllerParams) -> float:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._reverse_budget(self, obstacles, p)

    def _multi_scale_orbit(self, now: float) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._multi_scale_orbit(self, now)

    def _maybe_start_escape(
        self, obstacles: np.ndarray, now: float, p: ControllerParams
    ) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._maybe_start_escape(self, obstacles, now, p)

    def process(
        self,
        sensor_points: np.ndarray,
        now: float,
        pose: np.ndarray | None = None,
        path_distance: float = 0.0,
    ) -> tuple[float, float]:
        """Process one lidar frame and return (linear_x, angular_z).

        ``pose`` is planar odometry ``[x, y, yaw]`` and ``path_distance`` is
        the accumulated odometry distance (both optional, used only for the
        sheep hold/wait safety rule and anti-trap; no ground truth is used).

        Sole facade of the process() decomposition: the perception phase
        (:func:`perception.update`) produces the frame (or ``None`` for the
        existing NO_CLOUD cases, which take the existing fallback), the
        planner seam (``self._planner``, default :class:`ArcPlanner`)
        decides the command, and the behaviour step
        (:func:`behavior.step`) runs the regime chain.  No state is written
        here: every write belongs to one of the three phases, under the
        existing names.  One guarded exception (return switch ON only):
        the return guard's no-message/stale pre-set (rta=5) and its
        own-odometry trace feed (:func:`behavior._return_track_observe`)
        run on the raw frame BEFORE perception.update -- the trace is
        odometry-only and must see frames the perception phase would
        drop (the all-NaN captures).
        """
        # Return-to-track guard (switch ON only): two pre-perception
        # phases, both guarded so OFF cores run the bit-identical path.
        #
        # (1) The no-message / stale pre-set: a MISSING or STALE sensor
        # message (gap > params.stale_timeout against the last processed
        # frame, kept by perception.update in self.last_update_time)
        # aborts an in-flight or confirming return with rta=5.  A message
        # WITHOUT finite points (all-NaN) is NOT an abort: that is the
        # free-field case where the return continues on the own trace.
        # The terminal branch latches, so a latched halt is never
        # re-stamped (idle cores never reach this at all).
        _rt_no_message = (sensor_points is None or sensor_points.size == 0)
        if (
            self.return_track_guard is not None
            and self.start_escape_guard is not None
            and self._rt_halt_rta is None
            and (self._rt_loss_since is not None or self._rt_active)
            and (
                _rt_no_message
                or (self.last_update_time is not None
                    and now - self.last_update_time
                    > self.params.stale_timeout)
            )
        ):
            self._rt_halt_rta = 5
            self._rt_loss_since = None
        # (2) The own-odometry trace feed: observed on the RAW frame
        # (before perception.update can turn it into None), from the
        # caller's pose -- odometry only, never any world reference.
        # Spec 4.1: recorded while BOTH guards are set (the return
        # reuses the start guard's confirmed corridor pose).
        if (self.return_track_guard is not None
                and self.start_escape_guard is not None):
            _rt_has_finite = (not _rt_no_message
                              and bool(np.isfinite(sensor_points).any()))
            behavior._return_track_observe(
                self, pose, path_distance, now, _rt_has_finite)
        # Wedge-return guard (switch ON only): the same pre-perception
        # seam as the return guard's trace feed.  The progress ring and
        # the odom bad-pose latch must see every raw frame, and the
        # no-message / stale gap is latched here because perception.update
        # has already consumed last_update_time by the time the behaviour
        # step runs.  A stale frame never triggers: the no-message latch
        # blocks the trigger frame and the dwell is the elapsed wall-clock
        # span, so capture holes bridge across (plan revision R1); a
        # running wedge action aborts with wra=5.
        if (self.wedge_return_guard is not None
                and self.return_track_guard is not None
                and self.start_escape_guard is not None):
            _wr_has_finite = (not _rt_no_message
                              and bool(np.isfinite(sensor_points).any()))
            behavior._wedge_return_observe(
                self, pose, path_distance, now, _wr_has_finite)
        f = perception.update(
            self, sensor_points, now,
            pose=pose, path_distance=path_distance)
        if f is None:
            return self._fallback(now)
        decision = self._planner.plan(f)
        return behavior.step(self, f, decision.command)

    def _find_sheep_clusters(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        ground_heights: np.ndarray | None = None,
    ) -> list[dict]:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._find_sheep_clusters(
            self, robot_pts, plane, ground_heights)

    def _update_sheep_wait(
        self,
        robot_pts: np.ndarray,
        plane: np.ndarray | None,
        now: float,
        path_distance: float,
        ground_heights: np.ndarray | None = None,
        pose_xy: tuple[float, float] | None = None,
        pose_yaw: float | None = None,
    ) -> bool:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._update_sheep_wait(
            self, robot_pts, plane, now, path_distance,
            ground_heights=ground_heights,
            pose_xy=pose_xy, pose_yaw=pose_yaw)

    def _fallback(self, now: float) -> tuple[float, float]:
        # Moved to behavior.py (bit-exact extraction).
        return behavior._fallback(self, now)

    def _start_gate_active(
        self, path_distance: float, straight_free: float
    ) -> int:
        """Candidate-only start/corridor gate (0/1).  Active while no
        corridor pose is confirmed yet, the robot is still inside the start
        window, no bilateral rows are visible, and the straight corridor
        ahead is still free -- i.e. exactly the situation where an
        extreme-curvature escape arc (phantom-wall driven) would steer the
        robot off the track.  Returns 0 when the guard switch is off, and
        also once ``_seg_start_done`` latches (start-region gate, same
        condition as the far ground gate)."""
        # Moved to planner.py (bit-exact extraction); thin delegate.
        return planner._start_gate_active(
            self, path_distance, straight_free)

    def _command_from_obstacles(
        self, obstacles: np.ndarray, now: float,
        path_distance: float = 0.0,
    ) -> tuple[float, float]:
        # Moved to planner.py (bit-exact extraction); thin delegate:
        # returns the command value of the :class:`planner.PlanDecision`
        # (the same value the inlined code wrote to ``self.last_command``
        # and returned).
        return planner.command_from_obstacles(
            self, obstacles, now, path_distance=path_distance).command
