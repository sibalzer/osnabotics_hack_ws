#!/usr/bin/env python3
"""Direction guard (Richtungsprüfung): remember the last confirmed
forward direction, turn the robot back when a commanded motion is >90 deg
off it or arcs back onto the robot's own strictly-older odometry trail.

Owns no perception: it is fed the planar odometry pose and the planner
command from ``ControllerCore.process`` and claims frames from
``behavior.behavior_step`` (after the recovery regimes, before
orbit/stuck).  A claim is a bounded in-place turn ``(0.0, +/-spin_rate)``
toward the confirmed nose (Test A) or toward the freer rotational side
(Test B only), re-checked every ``spin_step_s`` and released when both
tests are false and the forward gap exceeds ``release_free_min``; after a
full ``max_turn_rad`` of turning the guard latches (inert) until the robot
has progressed ``progress_rearm_m`` in the latch direction or the next
maneuver.

State (all own odometry only -- no track data, ground truth, or seeds):

  * trail   decimated odometry trail (<= ``trail_window_m``), each point
            tagged with the arming epoch at insert time.
  * arming window: opens on a maneuver frame (reverse/hold/spin window,
            in-place turn, or crawl) and closes when the NET odometry
            progress projected onto the frozen motion direction D reaches
            ``progress_rearm_m`` (epoch increments at close).
  * confirmed nose: pose yaw of the last forward frame (planner v >
            ``min_forward_v``) while the window is closed; frozen at open.
  * D: robot motion direction over the last ~10 m of trail while the
            window is closed (frozen at open) -- used only for the close
            progress, so pocket drift along D does not keep re-opening.
  * Test A: armed + nose set + cos(yaw - nose) <= direction_oppose_cos.
  * Test B: the planned ``arc_probe_m`` arc (kappa = clip(w/v, +/-kmax),
            only v > min_forward_v) passes within ``match_tol_m`` of a
            strictly-older trail segment (epoch < base_epoch) with
            opposing tangents (dot <= -oppose_cos).

  * staleness: a feed gap > ``stale_timeout_s`` is a full reset (trail
            included); the sheep-wait latch, a spin cancel, and
            ``ControllerCore.reset`` do a soft reset (trail + epoch kept).

Only the constructor kwarg / ROS param ``direction_guard_enable`` (default
OFF) switches the feature; OFF is bit-identical to the baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def wrap(a: float, b: float) -> float:
    """Shortest signed angle from ``b`` to ``a`` (in [-pi, pi])."""
    d = (a - b) % (2 * math.pi)
    return d - 2 * math.pi if d > math.pi else d


def unit(vx: float, vy: float):
    n = math.hypot(vx, vy)
    return (vx / n, vy / n) if n > 1e-9 else None


@dataclass(frozen=True)
class DirectionGuardConfig:
    """Guard tuning.  NOT a ControllerParams field: the pinned
    characterization asdict block must not grow with the guard."""

    trail_window_m: float = 100.0
    trail_decimate_m: float = 0.25
    arc_probe_m: float = 6.0
    match_tol_m: float = 0.34
    oppose_cos: float = 0.5
    direction_oppose_cos: float = 0.0
    min_forward_v: float = 0.08
    kmax: float = 0.35
    spin_rate: float = 1.6
    spin_step_s: float = 0.8
    clear_min_m: float = 0.44
    release_free_min: float = 0.90
    progress_rearm_m: float = 0.20
    stale_timeout_s: float = 0.6
    max_turn_rad: float = math.pi

    @classmethod
    def from_params(cls, p) -> "DirectionGuardConfig":
        """Duck-typed mapping from a ``ControllerParams``-like object:
        only ``stop_distance`` is sourced (the release-gap threshold
        tracks the planner's stop distance)."""
        return cls(release_free_min=float(p.stop_distance))


class DirectionGuard:
    """Stateful direction guard.  Pure odometry/planner input; no ROS."""

    def __init__(self, cfg: DirectionGuardConfig):
        self.cfg = cfg
        self.reset()
        self.stats: list = []

    # -- state ----------------------------------------------------------------
    def reset(self) -> None:
        """Full reset (staleness gap): forget everything incl. the trail."""
        self.trail: list = []        # (epoch, t, x, y, yaw)
        self.epoch = 0
        self.armed = False
        self.anchor = None
        self.base_epoch = 0
        self.conf_yaw = None
        self.conf_dir = None
        self.latched = False
        self.latch_anchor = None
        self.latch_dir = None
        self.turn = None             # (until_t, omega, checked_t)
        self.last_t = None
        self.last_bmin = None        # last evaluated arc/trail min distance
        self.dg_pulse = False        # trigger-frame pulse
        self.abort_pulse = False

    def soft_reset(self) -> None:
        """Sheep-wait latch / spin cancel / ControllerCore.reset(): forget
        the turn, the latch, the arming window and the confirmed
        directions; keep the odometry trail and its epoch."""
        self.armed = False
        self.anchor = None
        self.base_epoch = 0
        self.conf_yaw = None
        self.conf_dir = None
        self.latched = False
        self.latch_anchor = None
        self.latch_dir = None
        self.turn = None
        self.dg_pulse = False
        self.abort_pulse = False

    # -- feed -------------------------------------------------------------------
    def feed(self, t: float, x: float, y: float, yaw: float,
             pv: float, pw: float, maneuver: bool) -> None:
        cfg = self.cfg
        if self.last_t is not None and t - self.last_t > cfg.stale_timeout_s:
            self.reset()
        self.last_t = t
        if not self.trail or math.hypot(
                x - self.trail[-1][2], y - self.trail[-1][3]) \
                >= cfg.trail_decimate_m:
            self.trail.append((self.epoch, t, x, y, yaw))
            while len(self.trail) > 2:
                tot = 0.0
                for i in range(1, len(self.trail)):
                    tot += math.hypot(self.trail[i][2] - self.trail[i - 1][2],
                                      self.trail[i][3] - self.trail[i - 1][3])
                if tot <= cfg.trail_window_m:
                    break
                self.trail.pop(0)
        if not self.armed and pv > cfg.min_forward_v:
            self.conf_yaw = yaw
            acc, start = 0.0, None
            for i in range(len(self.trail) - 1, 0, -1):
                acc += math.hypot(self.trail[i][2] - self.trail[i - 1][2],
                                  self.trail[i][3] - self.trail[i - 1][3])
                if acc >= 10.0:
                    start = (self.trail[i - 1][2], self.trail[i - 1][3])
                    break
            if start is not None:
                self.conf_dir = unit(x - start[0], y - start[1])
        if maneuver:
            if not self.armed:
                self.armed = True
                self.anchor = (x, y)
                self.base_epoch = self.epoch
                self.stats.append(
                    ("OPEN", round(t, 1),
                     round(self.conf_yaw, 3) if self.conf_yaw is not None
                     else None,
                     tuple(round(c, 3) for c in self.conf_dir)
                     if self.conf_dir else None, self.epoch))
            if self.armed and self.conf_dir is not None:
                prog = ((x - self.anchor[0]) * self.conf_dir[0]
                        + (y - self.anchor[1]) * self.conf_dir[1])
                if prog >= cfg.progress_rearm_m:
                    self.armed = False
                    self.epoch += 1
                    self.stats.append(
                        ("CLOSE", round(t, 1), round(prog, 3),
                         None, self.epoch))
        if self.latched and maneuver:
            self.latched = False
            self.stats.append(("UNLATCH", round(t, 1), None, None, None))

    # -- tests ------------------------------------------------------------------
    def test_a(self, yaw: float) -> bool:
        """Commanded heading >90 deg off the confirmed forward nose."""
        return (self.armed and self.conf_yaw is not None
                and math.cos(yaw - self.conf_yaw)
                <= self.cfg.direction_oppose_cos)

    def test_b(self, x: float, y: float, yaw: float,
               v: float, w: float):
        """Planned arc passes a strictly-older trail segment against its
        driving direction.  Returns (hit, min_distance)."""
        cfg = self.cfg
        if not self.armed or v <= cfg.min_forward_v:
            return False, None
        k = max(-cfg.kmax, min(cfg.kmax, w / v))
        ds = 0.125
        nsteps = int(cfg.arc_probe_m // ds)
        pos = [(x, y, math.cos(yaw), math.sin(yaw))]
        for i in range(1, nsteps + 1):
            a0 = yaw + k * (i - 1) * ds
            a1 = yaw + k * i * ds
            am = (a0 + a1) / 2
            pos.append((pos[-1][0] + math.cos(am) * ds,
                        pos[-1][1] + math.sin(am) * ds,
                        math.cos(a1), math.sin(a1)))
        min_d = None
        for i in range(1, len(pos)):
            px, py, tx, ty = pos[i]
            for j in range(len(self.trail) - 1):
                if self.trail[j][0] >= self.base_epoch or \
                        self.trail[j + 1][0] >= self.base_epoch:
                    continue
                qx, qy = self.trail[j][2], self.trail[j][3]
                vx, vy = (self.trail[j + 1][2] - qx,
                          self.trail[j + 1][3] - qy)
                n2 = vx * vx + vy * vy
                if n2 < 1e-9:
                    continue
                sseg = ((px - qx) * vx + (py - qy) * vy) / n2
                sseg = max(0.0, min(1.0, sseg))
                d = math.hypot(px - (qx + sseg * vx),
                               py - (qy + sseg * vy))
                if min_d is None or d < min_d:
                    min_d = d
                if d <= cfg.match_tol_m and \
                        (tx * vx + ty * vy) <= -cfg.oppose_cos * math.sqrt(n2):
                    self.last_bmin = min_d
                    return True, min_d
        self.last_bmin = min_d
        return False, min_d

    # -- claim (the behavior_step hook) ------------------------------------------
    def claim(self, t: float, x: float, y: float, yaw: float,
              pv: float, pw: float, free: float, shw: bool, shc: int, shb: int,
              clear_cw: float = 9.0, clear_ccw: float = 9.0):
        """Claim this frame with a bounded in-place turn, or None."""
        cfg = self.cfg
        sheep = bool(shw or shc or shb)
        if self.turn is not None:
            until, omega, checked = self.turn
            if sheep or \
                    ((clear_ccw if omega > 0 else clear_cw) < cfg.clear_min_m):
                self.stats.append(("ABORT", round(t, 1)))
                self.turn = None
                self.abort_pulse = True
                return None
            if t - checked >= cfg.spin_step_s:
                a = self.test_a(yaw)
                b, _ = self.test_b(x, y, yaw, pv, pw)
                if not a and not b and free > cfg.release_free_min:
                    self.stats.append(("RELEASE", round(t, 1)))
                    self.turn = None
                    return None
                self.turn = (until, omega, t)
            if t >= until:
                self.stats.append(("LATCH", round(t, 1),
                                   None, None, None))
                self.turn = None
                self.latched = True
                self.latch_anchor = (x, y)
                self.latch_dir = unit(math.cos(yaw), math.sin(yaw))
                return None
            return (0.0, omega)
        if self.latched:
            if (self.latch_dir is not None
                    and ((x - self.latch_anchor[0]) * self.latch_dir[0]
                         + (y - self.latch_anchor[1]) * self.latch_dir[1])
                    >= cfg.progress_rearm_m):
                self.latched = False
                self.stats.append(("UNLATCH-PROG", round(t, 1),
                                   None, None, None))
            return None
        if not self.armed or self.conf_yaw is None:
            return None
        if sheep:
            return None
        a = self.test_a(yaw)
        b, bmin = self.test_b(x, y, yaw, pv, pw)
        if a or b:
            if a:
                d = wrap(self.conf_yaw, yaw)
                pref = 1 if d >= 0 else -1
                if (clear_ccw if pref > 0 else clear_cw) >= cfg.clear_min_m:
                    omega = cfg.spin_rate * pref
                elif (clear_cw if pref > 0 else clear_ccw) >= cfg.clear_min_m:
                    omega = -cfg.spin_rate * pref
                else:
                    self.stats.append(
                        ("NOSECTOR", round(t, 1), "A", None, None))
                    return None
            else:
                if max(clear_cw, clear_ccw) < cfg.clear_min_m:
                    self.stats.append(
                        ("NOSECTOR", round(t, 1), "B", None, None))
                    return None
                omega = cfg.spin_rate if clear_ccw >= clear_cw else -cfg.spin_rate
            until = t + cfg.max_turn_rad / cfg.spin_rate
            self.stats.append(("TRIGGER", round(t, 1),
                                "A" if a else "B",
                                round(bmin, 3) if bmin is not None else None,
                                None))
            self.turn = (until, omega, t)
            self.dg_pulse = True
            self.abort_pulse = False
            return (0.0, omega)
        self.dg_pulse = False
        return None

    # -- debug (additive, only meaningful when the flag is ON) -----------------
    def debug(self) -> dict:
        dgm = -1
        if self.armed and self.last_bmin is not None:
            dgm = round(self.last_bmin, 1)
        return {
            "dg": 1 if self.dg_pulse else 0,
            "dgd": 1 if self.turn is not None else 0,
            "dga": 1 if (self.latched or self.abort_pulse) else 0,
            "dgm": dgm,
        }
