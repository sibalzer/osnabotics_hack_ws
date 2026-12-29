#!/usr/bin/env python3
"""Seam-level contract for the in-row recovery escalation (Q-OUTAGE2-01).

Candidate-only, default-OFF behaviour (switch ``core.InRowRecoveryEscalation``
through the ``ControllerCore(..., inrow_recovery_escalation=...)``
constructor keyword -- a new ``ControllerParams`` field is forbidden: the
pinned characterization asdict block must not grow):

* after repeated failed base-recovery cycles (>= ``trigger_min_cycles``,
  the reverse-counter deltas observed since the row last healed) in a TRUE
  in-row stall -- rowok=0, start region done, a confirmed corridor pose
  exists, obstacles present, no sheep wait/confirm/block, recovery cooldown
  elapsed, finite odometry pose, and the progress chord from the confirmed
  pose at or below ``max_progress_m`` -- ONE bounded reverse-breadcrumb
  maneuver runs instead of the base chain:
  ``(-recovery_reverse_speed, clamp(return_kp * sin(yaw_confirmed - yaw),
  +-escape_spin_rate))``, rear-gated EVERY frame (the same
  extent + margin vs minimum-move stop envelope as the base reverse
  budget), bounded by ``max_travel_m`` / ``max_time_s``, healed by
  ``heal_frames`` consecutive rowok==1 frames (release code 1), released to
  the base chain on rear (code 2) / budget (code 3) / no-cloud or invalid
  pose (code 4).  No retry storm (one maneuver per episode, the latch only
  resets on rowok==1), no infinite halt (every release re-arms the recovery
  cooldown), fail-closed (any doubt aborts to the base chain).

* default OFF (``inrow_recovery_escalation=None``): inert, bit-identical --
  no telemetry key, no regime pair, no state touched.

This module characterizes the seam only: it seeds the controller state an
episode starts from, feeds ONE frame at
``behavior.behavior_step(c, command, obstacles, robot_pts, ground_heights,
now, pose_xy, pose_yaw, path_distance)`` (the same entry point
``ControllerCore.process()`` uses) or the full ``process()`` facade for the
NO_CLOUD abort, and asserts observable results -- the issued command, the
``(entry, issuing)`` regime pair (``last_behavior_path``), the per-frame
debug key set and INSERTION ORDER (``last_debug``), and the controller state
attributes the debug tooling reads.  It never calls a private helper
directly.  All frames are synthetic test frames (no track geometry, no seed
or capture provenance).

RED-first (TDD): this module is RED on the baseline
(``AttributeError: core.InRowRecoveryEscalation``; the constructor keyword
and the ON-state attributes do not exist yet) and GREEN on the candidate.

Run (plain python3 + numpy, no ROS, no Gazebo, single-threaded):

    python3 test/test_inrow_recovery_unit.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported (the
# characterization suite does the same; see replay_reference.py).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import behavior  # noqa: E402  (scripts/behavior.py)
import core  # noqa: E402  (scripts/core.py)


# Rear returns for the gate: REAR_FAR leaves a 2.0 m rear gap (well above
# extent + margin + min move = 0.59 m -> gate passes, budget nonzero);
# REAR_NEAR leaves 0.4 m (allowed 0.01 m < min move 0.15 m -> gate aborts);
# REAR_EDGE leaves 0.6 m (allowed 0.16 m >= min move -> gate passes, the
# boundary case).  All sit inside the rear band (x <= -0.08, |y| <= 0.25 m).
REAR_FAR = np.array([[-2.0, 0.0]])
REAR_NEAR = np.array([[-0.4, 0.0]])
REAR_EDGE = np.array([[-0.6, 0.0]])
EMPTY = np.empty((0, 2))


class InRowRecoveryEscalationTests(unittest.TestCase):
    """One-frame-per-transition characterizations at the behavior_step seam."""

    # ------------------------------------------------------------------
    # Construction / switch surface
    # ------------------------------------------------------------------

    def test_dataclass_defaults(self):
        esc = core.InRowRecoveryEscalation()
        self.assertEqual(esc.trigger_min_cycles, 3)
        self.assertEqual(esc.max_progress_m, 6.0)
        self.assertEqual(esc.max_travel_m, 20.0)
        self.assertEqual(esc.max_time_s, 40.0)
        self.assertEqual(esc.heal_frames, 3)
        self.assertEqual(esc.return_kp, 2.0)

    def test_ctor_default_off_is_none(self):
        # Legacy constructor call (no keyword) stays valid: OFF by default.
        c = core.ControllerCore(core.LidarMount(), core.ControllerParams())
        self.assertIsNone(c._inrow_esc)

    def test_ctor_on_and_reset_mirror(self):
        esc = core.InRowRecoveryEscalation()
        c = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            inrow_recovery_escalation=esc)
        self.assertIs(c._inrow_esc, esc)
        # Episode-scoped state, fresh.
        self.assertEqual(c._ire_cycles, 0)
        self.assertEqual(c._ire_last_rn, 0)
        self.assertFalse(c._ire_done)
        self.assertFalse(c._ire_active)
        self.assertIsNone(c._ire_last_t)
        self.assertEqual(c._ire_travel_m, 0.0)
        self.assertEqual(c._ire_elapsed_s, 0.0)
        self.assertEqual(c._ire_heal, 0)
        self.assertEqual(c._ire_release_code, 0)
        self.assertEqual(c._ire_total, 0)
        # reset() mirrors the episode state, not the switch itself
        # (constructor-only, like _hold_short_enable / start_escape_guard).
        c._ire_done = True
        c._ire_active = True
        c._ire_cycles = 5
        c._ire_travel_m = 7.0
        c._ire_total = 2
        c._zero_since = 1.0
        c._pos_hist = [(0.5, 0.1, 0.1)]
        c.reset()
        self.assertIs(c._inrow_esc, esc,
                      "the switch is constructor-only and must survive reset")
        self.assertFalse(c._ire_done)
        self.assertFalse(c._ire_active)
        self.assertEqual(c._ire_cycles, 0)
        self.assertEqual(c._ire_travel_m, 0.0)
        self.assertIsNone(c._ire_last_t)
        self.assertEqual(c._ire_total, 2,
                         "the cumulative trigger count survives reset")
        self.assertIsNone(c._zero_since)
        self.assertEqual(c._pos_hist, [])

    # ------------------------------------------------------------------
    # Seam plumbing
    # ------------------------------------------------------------------

    def _ctrl(self, escalation=None, **params) -> core.ControllerCore:
        """Fresh controller with the behaviour layer isolated (no sheep
        wait, recovery on) and a fresh per-frame debug dict, exactly the
        state ``ControllerCore.process()`` hands the seam."""
        p = core.ControllerParams(sheep_wait_enable=False,
                                 recovery_enable=True, **params)
        c = core.ControllerCore(
            core.LidarMount(), p, inrow_recovery_escalation=escalation)
        c.last_debug = {}
        c.last_command = (0.0, 0.0)
        return c

    def _ctrl_off(self) -> core.ControllerCore:
        """OFF baseline construction: the LEGACY constructor call (no
        keyword at all), so the released signature stays valid."""
        p = core.ControllerParams(sheep_wait_enable=False,
                                  recovery_enable=True)
        c = core.ControllerCore(core.LidarMount(), p)
        c.last_debug = {}
        c.last_command = (0.0, 0.0)
        return c

    def _step(self, c, command, obstacles, now, pose_xy=(10.0, 5.0),
              pose_yaw=0.2, path_distance=120.0):
        # The planner seam stores the command it decided (the behaviour
        # layer may overwrite it only by claiming the frame).
        c.last_command = command
        return behavior.behavior_step(
            c, command, obstacles, np.empty((0, 3)), None,
            now, pose_xy, pose_yaw, path_distance)

    def _seed_stall(self, c, cycles=3, pose_xy=(10.1, 5.0),
                    pose_yaw=0.2, confirmed=(10.0, 5.0, 0.7)):
        """The true in-row stall the trigger must see: rowok=0, start
        region done, a confirmed corridor pose, N failed recovery cycles
        since the row last healed (the reverse counter has advanced N
        from the bookkeeping reference, so the seam's per-frame
        bookkeeping counts exactly N), no sheep, cooldown elapsed."""
        c._seg_rowok = 0
        c._seg_start_done = True
        c._seg_confirmed = confirmed
        c._ire_cycles = 0
        c._ire_last_rn = 0
        c._recovery_count = cycles
        c._recovery_cooldown_until = 0.0
        c.last_debug = {"rowok": 0, "sd": 1, "n": 42}
        return c

    # ------------------------------------------------------------------
    # OFF (default): inert, bit-identical
    # ------------------------------------------------------------------

    def test_off_inert_tail_frame(self):
        c = self._ctrl_off()
        c._seg_rowok = 0
        c._seg_start_done = True
        c._seg_confirmed = (10.0, 5.0, 0.7)
        c._recovery_count = 9
        c.last_debug = {"rowok": 0, "sd": 1, "n": 42}

        out = self._step(c, (0.5, 0.1), REAR_FAR, 10.0)

        # OFF: the base chain owns the frame, no escalation trace at all.
        self.assertEqual(out, (0.5, 0.1))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))
        self.assertEqual(list(c.last_debug), ["rowok", "sd", "n", "shw",
                                               "rec"])
        for key in ("ire", "ired", "iren", "irea", "irrc"):
            self.assertNotIn(key, c.last_debug,
                              "OFF must write no escalation telemetry key")

    def test_off_process_no_cloud_keyset_untouched(self):
        # OFF + NO_CLOUD: the guarded fresh-fallback dict stays exactly
        # the released 13-key set (no escalation keys appended).
        p = core.ControllerParams()
        c = core.ControllerCore(
            core.LidarMount(), p,
            start_escape_guard=core.StartEscapeGuard())
        v, w = c.process(np.empty((0, 3)), 10.0,
                         pose=np.array([10.0, 5.0, 0.2]),
                         path_distance=120.0)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertIsNone(c.last_behavior_path)
        self.assertEqual(list(c.last_debug),
                         ["n", "g", "gs", "k", "free", "v", "w", "lgs",
                          "rowok", "cb", "lost", "ret", "sd"])

    # ------------------------------------------------------------------
    # Trigger
    # ------------------------------------------------------------------

    def test_trigger_issues_bounded_reverse(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c)
        now = 10.0

        out = self._step(c, (0.0, 0.0), REAR_FAR, now,
                         pose_xy=(10.1, 5.0), pose_yaw=0.2)

        # Bounded reverse breadcrumb: the reused reverse speed, the P
        # heading gain onto the confirmed axis, rate-clamped to the spin
        # budget.
        p = c.params
        self.assertAlmostEqual(out[0], -p.recovery_reverse_speed, delta=1e-12)
        self.assertAlmostEqual(out[1], 2.0 * math.sin(0.7 - 0.2), delta=1e-9)
        self.assertEqual(c.last_behavior_path, ("INROW", "inrow_reverse"))
        # Per-frame telemetry, ON-only, pinned key set and insertion order.
        self.assertEqual(list(c.last_debug),
                         ["rowok", "sd", "n", "shw", "ire", "ired", "iren",
                          "irea", "irrc"])
        self.assertEqual(c.last_debug["ire"], 1)
        self.assertEqual(c.last_debug["ired"], 0.0)
        self.assertEqual(c.last_debug["iren"], 1)
        self.assertEqual(c.last_debug["irea"], 0,
                         "release code is 0 while the maneuver is active")
        self.assertEqual(c.last_debug["irrc"], 2.0)
        # The maneuver opened: the once-per-episode latch is set and the
        # travel/elapsed bookkeeping starts on THIS frame.
        self.assertTrue(c._ire_done)
        self.assertTrue(c._ire_active)
        self.assertEqual(c._ire_total, 1)
        self.assertEqual(c._ire_travel_m, 0.0)
        self.assertEqual(c._ire_elapsed_s, 0.0)
        self.assertEqual(c._ire_heal, 0)
        self.assertEqual(c._ire_last_t, now)
        self.assertEqual(c.last_command, out)

    def test_trigger_omega_clamp(self):
        # 2.0 * sin(2.0) = 1.82 > escape_spin_rate 1.6 -> clamped (both
        # signs).
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c, confirmed=(10.0, 5.0, 2.0))
        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0,
                         pose_xy=(10.1, 5.0), pose_yaw=0.0)
        p = c.params
        self.assertAlmostEqual(out[0], -p.recovery_reverse_speed, delta=1e-12)
        self.assertAlmostEqual(out[1], p.escape_spin_rate, delta=1e-12)

        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c, confirmed=(10.0, 5.0, -2.0))
        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0,
                         pose_xy=(10.1, 5.0), pose_yaw=0.0)
        self.assertAlmostEqual(out[1], -p.escape_spin_rate, delta=1e-12)

    def test_trigger_housekeeping(self):
        # The trigger opens a fresh reverse episode: zero-speed timestamp
        # and movement histories clear (like the base reverse starts);
        # the recovery cooldown is NOT the trigger's to re-arm (it is the
        # release that sets it).
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c)
        c._zero_since = 5.0
        c._pos_hist = [(9.0, 1.0, 1.0), (9.5, 1.1, 1.0)]
        c._yaw_hist = [(9.0, 0.0, 1.0, 1.0), (9.5, 0.1, 1.1, 1.0)]
        c._recovery_cooldown_until = 3.3

        self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertIsNone(c._zero_since)
        self.assertEqual(c._pos_hist, [])
        self.assertEqual(c._yaw_hist, [])
        self.assertEqual(c._recovery_cooldown_until, 3.3)

    # ------------------------------------------------------------------
    # Trigger gates (each one keeps the base chain in charge)
    # ------------------------------------------------------------------

    def test_trigger_requires_three_cycles(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c, cycles=2)

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_stop"))
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertEqual(c.last_debug["ired"], 0.0)
        self.assertEqual(c.last_debug["iren"], 0)
        self.assertEqual(c.last_debug["irea"], 0)
        self.assertNotIn("irrc", c.last_debug)
        self.assertFalse(c._ire_done)
        self.assertFalse(c._ire_active)

    def test_trigger_chord_cap(self):
        # 7.0 m from the confirmed pose > max_progress_m 6.0: the robot
        # made real progress, this is not the in-row dead end.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c, pose_xy=(17.0, 5.0))

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0,
                         pose_xy=(17.0, 5.0))

        self.assertEqual(out, (0.0, 0.0))
        self.assertFalse(c._ire_done)

    def test_trigger_blocked_by_sheep_flags(self):
        for flag in ("shw", "shc", "shb"):
            c = self._ctrl(core.InRowRecoveryEscalation())
            self._seed_stall(c)
            c.last_debug[flag] = 1

            out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

            self.assertEqual(out, (0.0, 0.0),
                             "%s must block the trigger" % flag)
            self.assertFalse(c._ire_done, "%s must block the trigger" % flag)
            self.assertFalse(c._ire_active)

    def test_trigger_blocked_by_start_not_done(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c)
        c._seg_start_done = False

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertEqual(out, (0.0, 0.0))
        self.assertFalse(c._ire_done)

    def test_trigger_blocked_by_cooldown(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c)
        c._recovery_cooldown_until = 10.1   # the base chain is cooling down

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertEqual(out, (0.0, 0.0))
        self.assertFalse(c._ire_done)

    def test_trigger_blocked_by_invalid_pose(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c)

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0, pose_xy=None,
                         pose_yaw=None)

        self.assertEqual(out, (0.0, 0.0))
        self.assertFalse(c._ire_done)

    def test_rowok1_resets_bookkeeping(self):
        # A rowok==1 inrow-running frame ends the episode: the cycle
        # count, the latch and the reverse-reference all reset, and the
        # trigger must not fire even with every other gate true.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_stall(c, cycles=7)
        c._seg_rowok = 1
        c._ire_done = True
        c._recovery_count = 5

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c._ire_cycles, 0)
        self.assertFalse(c._ire_done)
        self.assertEqual(c._ire_last_rn, 5)
        self.assertFalse(c._ire_active)

    # ------------------------------------------------------------------
    # The maneuver frame: rear gate, heal, budget
    # ------------------------------------------------------------------

    def _seed_active(self, c, now, clearance_obs=REAR_FAR, travel=0.0,
                     elapsed=0.0, last_t=None):
        """A maneuver in progress (triggered at ``last_t``)."""
        c._seg_rowok = 0
        c._seg_start_done = True
        c._seg_confirmed = (10.0, 5.0, 0.7)
        c._ire_done = True
        c._ire_active = True
        c._ire_travel_m = travel
        c._ire_elapsed_s = elapsed
        c._ire_last_t = last_t
        c.last_debug = {"rowok": 0, "sd": 1, "n": 42}
        return clearance_obs

    def test_rear_gate_aborts_code2(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, clearance_obs=REAR_NEAR, travel=1.2,
                          last_t=9.9)

        out = self._step(c, (0.5, 0.1), REAR_NEAR, 10.0)

        # Fail-closed: the frame is handed back to the base chain (here the
        # planner tail) with the rear-abort code latched.
        self.assertEqual(out, (0.5, 0.1))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))
        self.assertEqual(c.last_debug["irea"], 2)
        self.assertEqual(c.last_debug["irrc"], 0.4)
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertEqual(c.last_debug["ired"], 1.2,
                         "the release frame reports the travel reached")
        self.assertFalse(c._ire_active)
        self.assertTrue(c._ire_done,
                        "the once-per-episode latch survives the abort")
        self.assertEqual(c._ire_release_code, 2)
        self.assertEqual(c._recovery_cooldown_until,
                         10.0 + c.params.recovery_cooldown,
                         "the release re-arms the recovery cooldown")
        self.assertEqual(c._ire_travel_m, 0.0)
        self.assertIsNone(c._ire_last_t)

    def test_rear_gate_boundary_passes(self):
        # 0.6 m rear gap: allowed 0.16 m >= min move 0.15 m -> the gate
        # passes and the breadcrumb is issued (the boundary case).
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, clearance_obs=REAR_EDGE, last_t=9.9)

        out = self._step(c, (0.0, 0.0), REAR_EDGE, 10.0)

        self.assertAlmostEqual(out[0], -1.2, delta=1e-12)
        self.assertEqual(c.last_behavior_path, ("INROW", "inrow_reverse"))
        self.assertEqual(c.last_debug["irrc"], 0.6)
        self.assertEqual(c.last_debug["ire"], 1)
        self.assertTrue(c._ire_active)

    def test_heal_release_code1(self):
        # Third consecutive rowok==1 maneuver frame: sustained row evidence
        # -> release with code 1 back to the base chain.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=1.2, last_t=9.9)
        c._seg_rowok = 1
        c._ire_heal = 2          # two consecutive rowok==1 frames already

        out = self._step(c, (0.5, 0.1), REAR_FAR, 10.0)

        self.assertEqual(out, (0.5, 0.1))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))
        self.assertEqual(c.last_debug["irea"], 1)
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertEqual(c.last_debug["ired"], 1.2)
        self.assertFalse(c._ire_active)
        self.assertFalse(c._ire_done,
                         "the heal release is a rowok==1 frame: the episode "
                         "resets (one maneuver per episode)")
        self.assertEqual(c._ire_cycles, 0)
        self.assertEqual(c._ire_release_code, 1)
        self.assertEqual(c._recovery_cooldown_until,
                         10.0 + c.params.recovery_cooldown)

    def test_heal_needs_three_consecutive_frames(self):
        # A single rowok==1 frame heals the counter, does not release.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=1.2, last_t=9.9)
        c._seg_rowok = 1
        c._ire_heal = 1

        out = self._step(c, (0.0, 0.0), REAR_FAR, 10.0)

        self.assertAlmostEqual(out[0], -1.2, delta=1e-12)
        self.assertEqual(c.last_behavior_path, ("INROW", "inrow_reverse"))
        self.assertTrue(c._ire_active)
        self.assertEqual(c._ire_heal, 2)
        self.assertEqual(c.last_debug["irea"], 0)

    def test_budget_travel_aborts_code3(self):
        # 19.98 m + 0.1 s * 1.2 m/s = 20.10 m >= max_travel_m 20.0.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=19.98, last_t=9.9)

        out = self._step(c, (0.5, 0.1), REAR_FAR, 10.0)

        self.assertEqual(c.last_debug["irea"], 3)
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertFalse(c._ire_active)
        self.assertTrue(c._ire_done)
        self.assertEqual(c._recovery_cooldown_until,
                         10.0 + c.params.recovery_cooldown)

    def test_budget_time_aborts_code3(self):
        # 39.95 s + 0.1 s = 40.05 s >= max_time_s 40.0.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=5.0, elapsed=39.95, last_t=9.9)

        out = self._step(c, (0.5, 0.1), REAR_FAR, 10.0)

        self.assertEqual(c.last_debug["irea"], 3)
        self.assertFalse(c._ire_active)
        self.assertTrue(c._ire_done)

    def test_no_obstacles_aborts_code4(self):
        # An active maneuver with an EMPTY obstacle set cannot be rear-gated
        # (no lidar evidence at all) -> abort code 4, no irrc possible.
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=1.2, last_t=9.9)

        out = self._step(c, (0.5, 0.1), EMPTY, 10.0)

        self.assertEqual(c.last_debug["irea"], 4)
        self.assertNotIn("irrc", c.last_debug)
        self.assertFalse(c._ire_active)
        self.assertTrue(c._ire_done)
        self.assertEqual(out, (0.5, 0.1))

    def test_invalid_pose_aborts_code4(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        self._seed_active(c, 10.0, travel=1.2, last_t=9.9)

        out = self._step(c, (0.5, 0.1), REAR_FAR, 10.0, pose_xy=None,
                         pose_yaw=None)

        self.assertEqual(c.last_debug["irea"], 4)
        self.assertNotIn("irrc", c.last_debug)
        self.assertFalse(c._ire_active)
        self.assertEqual(out, (0.5, 0.1))

    # ------------------------------------------------------------------
    # Episode discipline: no retry storm, no infinite halt
    # ------------------------------------------------------------------

    def test_no_retry_storm_and_second_episode(self):
        c = self._ctrl(core.InRowRecoveryEscalation())
        # 1) trigger (t=10.0)
        self._seed_stall(c)
        self._step(c, (0.0, 0.0), REAR_FAR, 10.0)
        self.assertTrue(c._ire_active)
        # 2) rear-gate abort on the very next frame (t=10.1)
        c.last_debug = {"rowok": 0, "sd": 1, "n": 42}
        self._step(c, (0.0, 0.0), REAR_NEAR, 10.1)
        self.assertFalse(c._ire_active)
        self.assertEqual(c.last_debug["irea"], 2)
        # 3) the stall is still going (rowok=0, cycles still >= 3): the
        #    latch must NOT re-trigger a second maneuver (no retry storm).
        self._step(c, (0.0, 0.0), REAR_FAR, 10.2)
        self.assertFalse(c._ire_active)
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertEqual(c.last_debug["irea"], 2,
                         "the release code stays latched until the next "
                         "trigger")
        self.assertEqual(c.last_debug["iren"], 1)
        # 4) the row heals (t=10.3): the episode resets.
        c._seg_rowok = 1
        c._recovery_count = 3
        c.last_debug = {"rowok": 1, "sd": 1, "n": 42}
        self._step(c, (0.0, 0.0), REAR_FAR, 10.3)
        self.assertFalse(c._ire_done)
        self.assertEqual(c._ire_cycles, 0)
        # 5) a NEW stall with three fresh failed cycles since the heal
        #    (recovery count 3 -> 6) may trigger exactly one more time.
        c._seg_rowok = 0
        c._recovery_count = 6
        c.last_debug = {"rowok": 0, "sd": 1, "n": 42}
        self._step(c, (0.0, 0.0), REAR_FAR, 11.0)
        self.assertTrue(c._ire_active,
                        "a new episode after a heal may run one more "
                        "bounded maneuver")
        self.assertEqual(c.last_debug["iren"], 2)
        self.assertEqual(c._ire_total, 2)

    def test_no_infinite_halt_after_release(self):
        # After every release the frame is handed back to the base chain
        # (the planner tail here) with the recovery cooldown re-armed: the
        # robot can never sit v=0 because of the escalation.
        for obs, code in ((REAR_NEAR, 2),):
            c = self._ctrl(core.InRowRecoveryEscalation())
            self._seed_active(c, 10.0, clearance_obs=obs, travel=1.2,
                               last_t=9.9)
            out = self._step(c, (0.9, 0.0), obs, 10.0)
            self.assertEqual(out, (0.9, 0.0),
                              "the release must hand the frame back to the "
                              "base chain (no v=0 dead end)")
            self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_drive"))
            self.assertAlmostEqual(
                c._recovery_cooldown_until,
                10.0 + c.params.recovery_cooldown)

    # ------------------------------------------------------------------
    # NO_CLOUD abort through the process() facade (code 4)
    # ------------------------------------------------------------------

    def _process_no_cloud(self, escalation):
        p = core.ControllerParams()
        kwargs = {"start_escape_guard": core.StartEscapeGuard()}
        if escalation is not None:
            kwargs["inrow_recovery_escalation"] = escalation
        c = core.ControllerCore(core.LidarMount(), p, **kwargs)
        c._ire_done = True
        c._ire_active = True
        c._ire_travel_m = 5.0
        c._ire_last_t = 9.0
        c._recovery_cooldown_until = 0.0
        v, w = c.process(np.empty((0, 3)), 10.0,
                         pose=np.array([10.0, 5.0, 0.2]),
                         path_distance=120.0)
        return c, v, w

    def test_process_no_cloud_aborts_code4_on(self):
        c, v, w = self._process_no_cloud(core.InRowRecoveryEscalation())
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertIsNone(c.last_behavior_path)
        # The guarded fresh-fallback dict gets the escalation keys appended
        # AFTER the 13 released keys (no irrc: there are no obstacles to
        # rear-gate on a NO_CLOUD frame).
        self.assertEqual(list(c.last_debug),
                         ["n", "g", "gs", "k", "free", "v", "w", "lgs",
                          "rowok", "cb", "lost", "ret", "sd", "ire", "ired",
                          "iren", "irea"])
        self.assertEqual(c.last_debug["irea"], 4)
        self.assertEqual(c.last_debug["ire"], 0)
        self.assertEqual(c.last_debug["ired"], 5.0)
        self.assertEqual(c.last_debug["iren"], 0)
        self.assertFalse(c._ire_active)
        self.assertTrue(c._ire_done)
        self.assertEqual(c._recovery_cooldown_until, 10.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
