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
class EarlyBoundaryGate:
    """Candidate-only early-boundary gate (switch, NOT a
    ControllerParams field: a new params field would shift the pinned
    characterization asdict block).  ``ControllerCore(...,
    early_boundary_gate=None)`` keeps the bit-identical baseline; a
    gate instance re-gates the three recovery reverse starts
    (hold-end, orbit/stuck, stuck-after-hold) on context: an episode
    that begins early in the run (path distance below
    ``params.recovery_early_path``), at a curved position
    (``|prev_kappa|`` at/above ``kappa_min``), or close to a rear
    boundary (rear clearance below the full reverse travel) answers
    the would-be reverse with either a bounded forward-only realign
    window (the sharper probe arc free at least
    ``realign_min_free_m``) or the shared bounded spin/zero abort.
    Mid-row, straight, far-boundary episodes are untouched; no
    GT/track/seed values.
    """
    # curved term: |prev_kappa| at/above this (1/m) gates the reverse.
    kappa_min: float = 0.2
    # realign probe curvature (1/m); signed by the last planned
    # curvature when known (the probe re-scans the row arc).
    kappa_probe: float = 0.45
    # the probe arc must be free at least this far (planner-quantised
    # metres) to arm the forward-only realign window; below it the
    # gate falls back to the shared bounded spin/zero abort.
    realign_min_free_m: float = 1.8
    # window speed (m/s): a slow re-scan, always below the reverse
    # speed so a misjudged gap cannot overshoot the boundary.
    realign_speed: float = 0.5
    # window duration cap (s) before the chain takes ownership back.
    realign_max_s: float = 3.0
    # planner-quantised fail-close threshold: the free values rise in
    # params.plan_step_m steps from params.plan_first_m, so a free at/
    # below this value means the probe arc is blocked at the first
    # probe step (the tightest fail-close test the raster supports).
    realign_stop_margin_m: float = 0.5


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
        sheep_edge_confirm_enable: bool = False,
        sheep_timeout_decay_enable: bool = False,
        sheep_timeout_decay_reset_path: float = 20.0,
        sheep_anchor_static_enable: bool = False,
        no_cloud_freeze_enable: bool = False,
        early_boundary_gate: EarlyBoundaryGate | None = None,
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
        # Anchor-static (Q-OUTAGE2-05, Class-B, default OFF;
        # constructor-only switch, NOT a ControllerParams field -- the
        # pinned characterization asdict block must not grow; same
        # convention as sheep_edge_confirm_enable).  After >= 2
        # sheep-wait timeouts at the SAME world anchor (within
        # ``_sheep_static_radius`` of the registered spot, inside the
        # ``_sheep_static_window``), the re-hold gate no longer defers
        # to the eps-identity moving flag: the same-spot re-latch is
        # suppressed anyway.  State: _anchor_static_pos = (wx, wy, t)
        # of the registered spot (None until the first timeout);
        # _anchor_static_count = timeouts registered at that spot;
        # _anchor_static_wait_confirmed = the current wait latched at
        # the confirmed spot (set at latch, cleared at release/reset)
        # so its SHEEP_WAIT frames keep the _rb_streak.  The ENABLE
        # flag is ctor-constant: reset() must NOT touch it.  OFF:
        # bit-identical legacy path (no state read, no debug key).
        self._anchor_static_enable = bool(sheep_anchor_static_enable)
        self._anchor_static_pos: tuple[float, float, float] | None = None
        self._anchor_static_count = 0
        self._anchor_static_wait_confirmed = False
        # B1-v2 cumulative event telemetry (ON-only counters: a zero
        # counter writes no debug key, so the all-OFF stream stays
        # bit-identical; the event sites write the fresh value on the
        # event frame itself and behavior_step rewrites it on every
        # following valid frame; reset() clears all five).  egc:
        # early-boundary gate events (eg); ebac: realign window arms
        # (REALIGN/realign_start -- the eb=1 key also marks the hold
        # frames, so the COUNTER is the arm count); ebcc: realign
        # window cancels (DRIVE/eb_cancel); shagc: anchor spin-guard
        # blocks; shasc: anchor confirmations (1 -> 2 timeout
        # transitions, shas).
        self._eb_eg_count = 0
        self._eb_arm_count = 0
        self._eb_cancel_count = 0
        self._shag_count = 0
        self._shas_count = 0
        # NO_CLOUD freeze guard (Bugfix-Paket B1, default OFF; constructor-
        # only switch, NOT a ControllerParams field -- the pinned
        # characterization asdict block must not grow; same convention as
        # hold_short_enable).  A NO_CLOUD frame (the existing empty-cloud
        # branch of perception.update) is a sensor outage, not robot
        # evidence: the wall-clock recovery / row-loss timers must not
        # burn through it, or a long dropout ends in a false recovery
        # episode (the b80 class: a 70 s freeze counted as no progress and
        # a reverse into the obstacle).  When on, ``_ncf_prev_t`` anchors
        # the last processed frame time (any kind) and every fallback
        # frame shifts the frozen timers by the gap since that anchor
        # (behavior._fallback), so the deadlines age only on valid frames;
        # the behavior step re-anchors it on every valid frame.  Total
        # shift across a dropout = t_last_valid_after - t_first_valid_before.
        # Deliberately NOT frozen: the sheep wait timers (courtesy layer,
        # fail-open) and the orbit/yaw odom histories (physical odometry
        # evidence; long dropouts self-clean via the window pop).  Off:
        # the anchor is never written and the fallback is bit-identical.
        self._no_cloud_freeze_enable = bool(no_cloud_freeze_enable)
        self._ncf_prev_t: float | None = None
        self.start_escape_guard = start_escape_guard
        # Early-boundary gate (candidate-only; inert when the gate
        # switch is off -> bit-identical baseline).  _eb_until is the
        # active realign window's deadline (None = no window);
        # _eb_kappa its signed probe curvature.
        self.early_boundary_gate = early_boundary_gate
        self._eb_until: float | None = None
        self._eb_kappa = 0.0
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
        # Blockerfix band-edge confirm-pair state (switch-ON only in effect).
        self._sheep_prev_edge_cy = -1.0
        self._sheep_last_edge_cy = -1.0
        # Timeout stagger state (switch-ON only in effect): disarmed, the
        # reference back at the odom start, no limit in effect.
        self._sheep_timeout_decay_active = False
        self._sheep_timeout_decay_progress_m = 0.0
        self._sheep_wait_timeout_eff = None
        # Anchor-static spot state (the ctor-constant enable flag
        # survives reset(): it is not spot state).
        self._anchor_static_pos = None
        self._anchor_static_count = 0
        self._anchor_static_wait_confirmed = False
        # NO_CLOUD freeze guard: the anchor is per-run state (never the
        # switch itself) -- clear it so a post-reset dropout starts clean.
        self._ncf_prev_t = None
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
        # Early-boundary gate state (see __init__).
        self._eb_until = None
        self._eb_kappa = 0.0
        # B1-v2 cumulative telemetry counters (see __init__).
        self._eb_eg_count = 0
        self._eb_arm_count = 0
        self._eb_cancel_count = 0
        self._shag_count = 0
        self._shas_count = 0
        self._gg = 0
        self.last_behavior_path = None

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
        existing names.
        """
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
