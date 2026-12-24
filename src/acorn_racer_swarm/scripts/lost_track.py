#!/usr/bin/env python3
"""Lost-track ("Strecke verlassen") monitor for the ACORN corridor racer.

Problem
-------
The corridor planner treats open space as free travel: a robot that leaves
the maize-row corridor (corner cut, yaw drift at a stall, orbit escape)
cruises the open field at full speed for minutes. The dev logs show
145-500 m of straight ``cmd=(3.00, 0.00)`` with ``n~9-13, L=R=12.0,
free=10.0`` -- the open-field signature is *both side sectors empty AND a
sparse cloud* (a hay bale or a standing sheep ahead keeps ``n`` high, so it
is terrain/obstacle, not open field; dense hilly terrain returns ground
points the same way).

Behaviour
---------
* DETECTION  : both side sectors empty (L=R=max_range) AND a sparse cloud
  (``n < lost_n_max``), sustained for ``lost_time_s`` while the planner
  still commands forward motion. That is sufficient once bilateral row
  evidence was seen (``rows_pose`` is remembered). If rows were NEVER seen
  (degenerate open-ground spawn) the detector additionally requires a
  heading deviation of at least ``lost_init_yaw_dev_deg`` from the
  remembered initial track direction, so a drift-free robot idling in open
  ground does not declare a lost track.
* REACTION   : RETURN backs up at ``lost_return_speed`` toward the last
  bilateral-row pose (own odometry only -- no ground truth) and stops once
  within ``lost_return_tol_m`` when the return started roughly toward the
  target (bearing gate below), or as soon as the reversed odometry path
  matches the overshoot distance. REALIGN turns the heading back to the
  REMEMBERED corridor direction (not the drifted one). REACQUIRE holds
  still until the rows reappear (bounded by ``lost_reacquire_timeout_s``).
* GAP GATE   : only then does the planner get the corridor back, capped at
  ``lost_cap_speed`` for a bounded ``lost_gate_window_s``. Immediately
  after reacquire, forward-into-both-empty is held at standstill for a
  bounded ``lost_gate_hold_s`` so the robot cannot re-cut the same corner
  at full speed; when the hold expires the reaction resumes (bounded,
  fail-open -- no configuration can deadlock the robot).

Bearing gate (``lost_return_bearing_deg``): if the bearing from the last
row pose to the excursion point deviates from the robot's heading by more
than the gate, a straight reverse cannot spot-land within the tolerance;
the stop-at-tolerance exit is disabled and the bounded path-length exit
(reverse the overshoot distance) applies instead.

Every stage is time-bounded (RETURN ``lost_return_max_s``, REALIGN
``lost_return_max_s``, REACQUIRE ``lost_reacquire_timeout_s``, GATED
window ``lost_gate_window_s`` / hold ``lost_gate_hold_s``), so the monitor
always fails open to the planner in the worst case -- which is exactly the
pre-fix behaviour the reaction exists to replace.

The monitor is deliberately a pure function of (now, sensor summary,
pose, commanded velocity): ``ControllerCore.process`` feeds it once per
lidar frame and may override the planner command with the monitor's.
"""

from __future__ import annotations

import math

#: REALIGN in-place-turn gain (rad/s per rad of heading error).
_ALIGN_GAIN = 3.0


def _wrap_angle(angle: float) -> float:
    """Wrap an angle difference into [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class LostTrackMonitor:
    """Stateful lost-track detector / return-to-corridor reaction.

    Call :meth:`update` once per lidar frame with the sensor summary
    (obstacle count + left/right side distances + odometry pose + planner
    command), then :meth:`cmd` for the (optional) command override. All
    thresholds come from the ``lost_*`` fields of ``ControllerParams``.
    """

    IDLE = 0
    RETURN = 1
    REALIGN = 2
    REACQUIRE = 3
    GATED = 4

    def __init__(self) -> None:
        self.state: int = self.IDLE
        #: Last pose with bilateral row evidence, or None.
        self.rows_pose: tuple[float, float, float] | None = None
        #: Initial track direction (first odometry frame), or None.
        self.init_yaw: float | None = None
        #: Return target (rows_pose, else the initial pose), set at RETURN.
        self.target: tuple[float, float, float] | None = None
        #: Number of lost-track reactions so far.
        self.lost_count: int = 0
        self._init_pose: tuple[float, float, float] | None = None
        self._state_t: float | None = None
        self._gate_hold_since: float | None = None
        self._empty_since: float | None = None
        self._return_path: float = 0.0
        self._return_entry_dist: float = 0.0
        self._return_aligned: bool = False
        self._open_sig: bool = False
        self._last_cmd_t: float | None = None
        self._last_issued_v: float | None = None

    # -- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        """Clear all memory (called from a full controller reset)."""
        self.state = self.IDLE
        self.rows_pose = None
        self.init_yaw = None
        self._init_pose = None
        self.target = None
        self.lost_count = 0
        self._state_t = None
        self._gate_hold_since = None
        self._empty_since = None
        self._return_path = 0.0
        self._return_entry_dist = 0.0
        self._return_aligned = False
        self._open_sig = False
        self._last_cmd_t = None
        self._last_issued_v = None

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _pose3(pose) -> tuple[float, float, float] | None:
        if pose is None:
            return None
        return (float(pose[0]), float(pose[1]), float(pose[2]))

    @staticmethod
    def _rows_present(left: float, right: float, p) -> bool:
        """Bilateral row evidence: both side sectors return something."""
        return (left < p.max_range) and (right < p.max_range)

    def _enter_return(self, now: float, pose3, p) -> None:
        self.state = self.RETURN
        self._state_t = now
        self.lost_count += 1
        self.target = (self.rows_pose if self.rows_pose is not None
                       else self._init_pose)
        self._return_path = 0.0
        self._return_aligned = False
        self._last_cmd_t = None
        self._last_issued_v = None
        if pose3 is not None and self.target is not None:
            self._return_entry_dist = math.hypot(
                pose3[0] - self.target[0], pose3[1] - self.target[1])
            away = math.atan2(pose3[1] - self.target[1],
                              pose3[0] - self.target[0])
            self._return_aligned = (
                abs(_wrap_angle(pose3[2] - away))
                <= math.radians(p.lost_return_bearing_deg))

    def _enter_realign(self, now: float) -> None:
        self.state = self.REALIGN
        self._state_t = now
        self._last_cmd_t = None
        self._last_issued_v = None

    def _enter_reacquire(self, now: float) -> None:
        self.state = self.REACQUIRE
        self._state_t = now
        self._last_cmd_t = None
        self._last_issued_v = None

    def _enter_gated(self, now: float) -> None:
        self.state = self.GATED
        self._state_t = now
        self._gate_hold_since = now
        self._last_cmd_t = None
        self._last_issued_v = None

    def _to_idle(self, now: float) -> None:
        self.state = self.IDLE
        self._state_t = now
        self._gate_hold_since = None
        self._empty_since = None
        self._last_cmd_t = None
        self._last_issued_v = None

    # -- per-frame update --------------------------------------------------

    def update(self, now: float, n: int, left: float, right: float,
               pose, v_cmd: float, p) -> None:
        """Feed one lidar frame's summary (see module docstring)."""
        pose3 = self._pose3(pose)
        self._open_sig = ((left >= p.max_range) and (right >= p.max_range)
                         and (n < p.lost_n_max))
        moving = v_cmd >= p.lost_move_speed
        if self.state == self.IDLE:
            if pose3 is not None:
                if self._init_pose is None:
                    self._init_pose = pose3
                    self.init_yaw = pose3[2]
                if self._rows_present(left, right, p):
                    self.rows_pose = pose3
            if self._open_sig and moving:
                if self._empty_since is None:
                    self._empty_since = now
                elif (now - self._empty_since >= p.lost_time_s
                      and (self.rows_pose is not None
                           or (self.init_yaw is not None
                               and pose3 is not None
                               and abs(_wrap_angle(pose3[2] - self.init_yaw))
                               >= math.radians(p.lost_init_yaw_dev_deg)))):
                    self._enter_return(now, pose3, p)
            else:
                self._empty_since = None
        elif self.state == self.RETURN:
            if self._rows_present(left, right, p):
                # Rows came back while reversing: corridor recovered, gate
                # the replan instead of finishing the return.
                self._enter_gated(now)
            elif now - self._state_t >= p.lost_return_max_s:
                self._enter_gated(now)
        elif self.state == self.REALIGN:
            if now - self._state_t >= p.lost_return_max_s:
                self._enter_reacquire(now)
        elif self.state == self.REACQUIRE:
            if self._rows_present(left, right, p):
                self._enter_gated(now)
            elif now - self._state_t >= p.lost_reacquire_timeout_s:
                self._enter_gated(now)
        elif self.state == self.GATED:
            if self._rows_present(left, right, p):
                if now - self._gate_hold_since >= p.lost_gate_window_s:
                    self._to_idle(now)
            elif self._open_sig and moving:
                if now - self._gate_hold_since >= p.lost_gate_hold_s:
                    # Bounded hold expired while still facing open field:
                    # resume the reaction (re-RETURN), fail open afterwards.
                    self._enter_return(now, pose3, p)
            elif now - self._gate_hold_since >= p.lost_gate_window_s:
                self._to_idle(now)

    # -- command override --------------------------------------------------

    def cmd(self, now: float, pose, command, p):
        """Command override for the current state; None = planner decides.

        ``command`` is the planner's (v, w) for this frame; ``pose`` is the
        odometry [x, y, yaw].
        """
        if self.state == self.IDLE:
            return None
        pose3 = self._pose3(pose)
        if pose3 is None:
            self._last_cmd_t = now
            self._last_issued_v = 0.0
            return (0.0, 0.0)
        px, py, pyaw = pose3
        if self.state == self.RETURN:
            tx, ty, _tyaw = self.target
            if (self._last_cmd_t is not None
                    and self._last_issued_v is not None
                    and self._last_issued_v < 0.0):
                self._return_path += -self._last_issued_v * max(
                    0.0, now - self._last_cmd_t)
            dist = math.hypot(px - tx, py - ty)
            if ((dist <= p.lost_return_tol_m and self._return_path > 0.0
                    and self._return_aligned)
                    or self._return_path >= self._return_entry_dist):
                self._enter_realign(now)
                return (0.0, 0.0)
            self._last_cmd_t = now
            self._last_issued_v = -p.lost_return_speed
            return (-p.lost_return_speed, 0.0)
        if self.state == self.REALIGN:
            err = _wrap_angle(self.target[2] - pyaw)
            if abs(err) <= math.radians(p.lost_align_tol_deg):
                self._enter_reacquire(now)
                self._last_cmd_t = now
                self._last_issued_v = 0.0
                return (0.0, 0.0)
            w = max(-p.max_turn_rate,
                    min(p.max_turn_rate, _ALIGN_GAIN * err))
            self._last_cmd_t = now
            self._last_issued_v = 0.0
            return (0.0, w)
        if self.state == self.REACQUIRE:
            self._last_cmd_t = now
            self._last_issued_v = 0.0
            return (0.0, 0.0)
        # GATED
        held = (self._open_sig and command[0] > 0.0
                and now - self._gate_hold_since < p.lost_gate_hold_s)
        if held:
            self._last_cmd_t = now
            self._last_issued_v = 0.0
            return (0.0, 0.0)
        v = min(float(command[0]), p.lost_cap_speed)
        self._last_cmd_t = now
        self._last_issued_v = v
        return (v, float(command[1]))
