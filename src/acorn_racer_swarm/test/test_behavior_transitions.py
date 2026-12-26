#!/usr/bin/env python3
"""Seam-level characterization of the regime transitions in the behaviour layer.

Ticket #8 (regime-transition consolidation, Stage 1 / candidate A): the
copied reverse-start, recovery-abort and window-expiry transitions in
``scripts/behavior.py`` are consolidated into private helpers behind the
UNCHANGED public seam ``behavior.behavior_step(c, command, obstacles,
robot_pts, ground_heights, now, pose_xy, pose_yaw, path_distance)`` -- the
same entry point ``ControllerCore.process()`` uses.  This module characterizes
the preserved branch outcomes through that seam only: it seeds the controller
state a transition starts from, feeds one frame at the seam, and asserts on
observable results -- the issued command, the ``(entry, issuing)`` regime
pair (trace hook ``last_behavior_path``), the per-frame debug key set and
INSERTION ORDER (``last_debug``), and the controller state attributes the
debug tooling reads.  It never calls a private helper directly and asserts
no helper name, call count or source structure.

Characterization discipline (Q8): the module is GREEN on the baseline
(e4fa2ad) AND on the candidate -- it documents existing behaviour, it does
not engineer an artificial red-first expectation.  A baseline-or-candidate
failure here means the consolidation changed an observable branch outcome.

Recovery-abort divergence classification (Stage-1 product decision,
repeated in the helper documentation and in the package docs):

======  ===============  ==========================================  =========
Variant Starting regime  Explicit operations of the abort            Class.
======  ===============  ==========================================  =========
AB1     active REVERSE   clear reverse deadline, clear zero-speed    deliberate
                    window  timestamp, clear movement histories
AB2     hold ended,      clear zero-speed timestamp, mark hold-not-   deliberate
                    budget   finished false, clear hold debug value
                    exhausted
AB3     orbit/stuck      no additional state operation beyond the    unclear /
                    in DRIVE       common abort core                     artifact
                    budget
                    exhausted
AB4     stuck, hold      mark hold-not-finished false                  deliberate
                    done, budget
                    exhausted
======  ===============  ==========================================  =========

AB1, AB2 and AB4 are deliberate behaviour: their differences must not be
normalized casually.  AB3 is classified unclear/artifact and is LEFT UNCHANGED
in Stage 1; any cleanup is a later-stage decision with its own proof.  No
variant is silently aligned by the consolidation.

Also characterized as separate, non-shared branches:

* reverse-run (continuing an open reverse window) is NOT a reverse start:
  it clamps the deadline instead of opening a window, does not increment the
  reverse counter, does not update the cooldown, does not clear the
  zero-speed timestamp and does not clear the movement histories;
* the turning-escape CANCEL branch returns the planner command and
  deliberately leaves the movement histories and the heading / curvature /
  filter / angular-init state untouched (unlike the window expiries).

Run (plain python3 + numpy, no ROS, no Gazebo, single-threaded like the
characterization suite):

    python3 test/test_behavior_transitions.py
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
import perception  # noqa: E402  (scripts/perception.py)
import test_shoulder_return_v06 as _sr_v06  # noqa: E402  (frozen clouds)


# One lidar return at 0.2 m dead behind: inside the rear band (x <= -0.08,
# |y| <= 0.25 m), well inside the reverse limit, so the safe reverse budget
# is 0.0 s -- every budget check in this module aborts.
REAR = np.array([[-0.2, 0.0]])        # budget -> 0.0 (abort trigger)
EMPTY = np.empty((0, 2))              # no rear return: budget = full 1.4 s

def _seam_obstacles(extra_params, cloud, pose, t=0.0, path_distance=120.0):
    """Run the frozen scene cloud through the perception phase once on a
    fresh node-equivalent controller (exactly what the closed-loop scene
    does per frame) and return the resulting 2-column obstacle array --
    the same artefact the closed-loop scene feeds the behaviour seam
    (the behaviour layer never sees the raw robot-frame cloud)."""
    ctrl, _p = _sr_v06.make_controller(extra_params=extra_params)
    ctrl._seg_start_done = True
    fr = perception.update(ctrl, cloud, t,
                           pose=np.asarray(pose, dtype=float),
                           path_distance=path_distance)
    return np.asarray(fr.obstacles)


# Shoulder-return frozen cloud material (test_shoulder_return_v06): the
# sealed box (robot at the origin, yaw 0; last_free == 0.75 exactly,
# offset ~0.4405 m, every 9x5 sweep cell face-limited below
# last_free + 0.5 -> the search runs and fails) and the S1 wall scene
# (ground + wall, robot-framed at the measured trigger pose
# (3.194, -1.218, -0.79); the sweep qualifies the (dy=0, dth=-11 deg)
# cell there).  Both are the perception-phase artefacts of the
# closed-loop scene clouds, not the raw clouds.
BOX = _seam_obstacles(
    None, _sr_v06.sensor_frame(_sr_v06.box_cloud()), (0.0, 0.0, 0.0))
S1WALL = _seam_obstacles(
    {"stop_distance": 0.7},
    _sr_v06.sensor_frame(np.vstack(
        (_sr_v06.ground_cloud(),
         _sr_v06.world_to_robot(
             _sr_v06.s1_wall(0.0, 3.194, -1.218, -0.79),
             3.194, -1.218, -0.79)))),
    (3.194, -1.218, -0.79), t=2.4)


class BehaviorTransitionTests(unittest.TestCase):
    """One-frame-per-transition characterizations at the behavior_step seam."""

    def _ctrl(self, **params) -> core.ControllerCore:
        """Fresh controller with the behaviour layer isolated (no sheep
        wait, recovery on) and a fresh per-frame debug dict, exactly the
        state ``ControllerCore.process()`` hands the seam."""
        p = core.ControllerParams(sheep_wait_enable=False,
                                  recovery_enable=True, **params)
        c = core.ControllerCore(core.LidarMount(), p)
        c.last_debug = {}
        c.last_command = (0.0, 0.0)
        return c

    def _step(self, c, command, obstacles, now, pose_xy=None, pose_yaw=None,
              path_distance=120.0):
        return behavior.behavior_step(
            c, command, obstacles, np.empty((0, 3)), None,
            now, pose_xy, pose_yaw, path_distance)

    # ------------------------------------------------------------------
    # AB1: active REVERSE window, budget exhausted (rear clearance
    # exhaustion mid-reverse).  Deliberate ops: clear the reverse
    # deadline, the zero-speed timestamp and the movement histories.
    # ------------------------------------------------------------------

    def test_ab1_zero_exit_active_reverse(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._recovery_until = now + 0.5          # active reverse window
        c._recovery_cooldown_until = 0.0
        c._recovery_count = 3
        c._rb_streak = 0
        c._escape_count = 2                    # sentinel: abort must not touch
        c._zero_since = now - 3.0             # AB1 clears
        c._recovery_hold_until = now + 5.0    # sentinel: AB1 must not touch
        c._recovery_hold_done = True          # sentinel: AB1 must not touch
        c._pos_hist = [(now - 2.9, 0.1, 0.0),
                       (now - 2.8, 0.2, 0.0)]   # AB1 clears
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]  # AB1 clears

        out = self._step(c, (0.5, 0.0), REAR, now)

        self.assertEqual(out, (0.0, 0.0),
                         "AB1 cooldown exit must issue a zero command")
        self.assertEqual(c.last_command, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "abort_ab1"),
                         "AB1 regime pair changed")
        # Debug contract: per-frame key set and insertion order pinned.
        self.assertEqual(list(c.last_debug), ["shw", "rc", "rec", "rb"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["rb"], 1)
        self.assertNotIn("esc", c.last_debug)
        self.assertAlmostEqual(c.last_debug["rc"], 0.2, delta=1e-9)
        # AB1's explicit state operations.
        self.assertIsNone(c._recovery_until,
                          "AB1 must clear the reverse deadline")
        self.assertIsNone(c._zero_since, "AB1 must clear the zero-speed "
                                         "timestamp")
        self.assertEqual(c._pos_hist, [], "AB1 must clear the position "
                                         "history")
        self.assertEqual(c._yaw_hist, [], "AB1 must clear the yaw history")
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)
        # The escape attempt did not arm (first abort of the streak).
        self.assertEqual(c._rb_streak, 1)
        self.assertEqual(c._escape_count, 2,
                         "AB1 must not touch the escape counter")
        # AB1 must not touch the hold state.
        self.assertEqual(c._recovery_hold_until, now + 5.0)
        self.assertTrue(c._recovery_hold_done)

    def test_ab1_spin_exit_active_reverse(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._recovery_until = now + 0.5          # active reverse window
        c._rb_streak = 1                      # second abort arms the escape
        c._zero_since = now - 3.0

        out = self._step(c, (0.5, 0.0), REAR, now)

        # Symmetric scene (rear-only return) -> freer-side tie -> the spin
        # direction from the counter parity, magnitude escape_spin_rate.
        self.assertEqual(out, (0.0, p.escape_spin_rate),
                         "AB1 spin exit must issue the bounded spin")
        self.assertEqual(c.last_behavior_path, ("SPIN", "abort_ab1_spin"),
                         "AB1 spin regime pair changed")
        self.assertEqual(list(c.last_debug),
                         ["shw", "rc", "rec", "rb", "esc"])
        self.assertEqual(c.last_debug["esc"], 1)
        self.assertIsNotNone(c._escape_until,
                             "AB1 spin exit must arm the escape window")
        self.assertIsNone(c._recovery_until,
                          "AB1 must clear the reverse deadline also on the "
                          "spin exit")
        self.assertIsNone(c._zero_since)
        self.assertEqual(c._rb_streak, 2)

    # ------------------------------------------------------------------
    # AB2: hold ended, budget exhausted.  Deliberate ops: clear the
    # zero-speed timestamp, mark hold-not-finished false, clear the hold
    # debug value (``rhold`` = 0 sits between ``rec`` and ``rb`` in the
    # per-frame insertion order -- AB1/AB3/AB4 have no such key).
    # ------------------------------------------------------------------

    def test_ab2_zero_exit_hold_end(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._recovery_hold_until = now - 1.0     # hold has ended
        c._recovery_hold_done = False
        c._recovery_until = None
        c._recovery_cooldown_until = 0.0
        c._recovery_count = 1
        c._rb_streak = 0
        c._escape_count = 2                    # sentinel: abort must not touch
        c._zero_since = now - 3.0             # AB2 clears
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]   # AB2 must NOT clear
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]  # AB2 must NOT clear

        out = self._step(c, (0.0, 0.0), REAR, now)

        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "abort_ab2"),
                         "AB2 regime pair changed")
        self.assertEqual(list(c.last_debug),
                         ["shw", "rc", "rec", "rhold", "rb"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["rhold"], 0,
                         "AB2 must clear the hold debug value")
        self.assertEqual(c.last_debug["rb"], 1)
        self.assertNotIn("esc", c.last_debug)
        # AB2's explicit state operations.
        self.assertIsNone(c._recovery_hold_until)
        self.assertFalse(c._recovery_hold_done,
                         "AB2 must mark hold-not-finished false")
        self.assertIsNone(c._zero_since, "AB2 must clear the zero-speed "
                                         "timestamp")
        # AB2 must NOT touch these.
        self.assertEqual(len(c._pos_hist), 1,
                         "AB2 must not clear the position history")
        self.assertEqual(len(c._yaw_hist), 1,
                         "AB2 must not clear the yaw history")
        self.assertEqual(c._recovery_count, 1,
                         "AB2 must not increment the reverse counter")
        self.assertEqual(c._escape_count, 2)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)
        self.assertEqual(c._rb_streak, 1)

    def test_ab2_spin_exit_hold_end(self):
        now = 10.0
        c = self._ctrl()
        c._recovery_hold_until = now - 1.0     # hold has ended
        c._recovery_until = None
        c._rb_streak = 1                      # second abort arms the escape

        out = self._step(c, (0.0, 0.0), REAR, now)

        self.assertEqual(out, (0.0, c.params.escape_spin_rate))
        self.assertEqual(c.last_behavior_path, ("SPIN", "abort_ab2_spin"))
        self.assertEqual(list(c.last_debug),
                         ["shw", "rc", "rec", "rhold", "rb", "esc"])
        self.assertEqual(c.last_debug["rhold"], 0)
        self.assertEqual(c.last_debug["esc"], 1)
        self.assertFalse(c._recovery_hold_done,
                         "AB2 must mark hold-not-finished false also on the "
                         "spin exit")
        self.assertIsNone(c._zero_since)

    # ------------------------------------------------------------------
    # AB3: orbit/stuck in DRIVE, budget exhausted.  Classified
    # unclear/artifact: NO additional state operation beyond the common
    # abort core -- left unchanged in Stage 1.  The movement histories
    # survive the frame (the orbit bookkeeping appended to them), unlike
    # AB1.
    # ------------------------------------------------------------------

    def test_ab3_zero_exit_orbit_stuck(self):
        now = 12.0
        c = self._ctrl()
        p = c.params
        # Orbit chord detection via the seeded position history: span
        # 2.9 s (>= window - 0.15) inside the 1.3 m orbit radius while the
        # planner keeps commanding forward.
        c._pos_hist = [(now - 2.9, 0.0, 0.0)]
        c._yaw_hist = []
        c._recovery_cooldown_until = 0.0
        c._recovery_until = None
        c._recovery_count = 1                 # sentinel: AB3 must not touch
        c._escape_count = 2                  # sentinel: AB3 must not touch
        c._rb_streak = 0

        out = self._step(c, (0.5, 0.0), REAR, now,
                          pose_xy=(0.0, 0.0), pose_yaw=0.0)

        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "abort_ab3"),
                         "AB3 regime pair changed")
        self.assertEqual(list(c.last_debug), ["shw", "rc", "rec", "rb"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["rb"], 1)
        self.assertNotIn("rhold", c.last_debug)
        self.assertNotIn("esc", c.last_debug)
        # AB3 performs no additional state operation: the histories are
        # only what the orbit bookkeeping appended (seed + one frame),
        # never cleared.
        self.assertEqual(c._pos_hist, [(now - 2.9, 0.0, 0.0), (now, 0.0, 0.0)],
                         "AB3 must not clear the position history")
        self.assertEqual(c._yaw_hist, [(now, 0.0, 0.0, 0.0)],
                         "AB3 must not clear the yaw history")
        self.assertEqual(c._recovery_count, 1)
        self.assertEqual(c._escape_count, 2)
        self.assertEqual(c._rb_streak, 1)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)

    def test_ab3_spin_exit_orbit_stuck(self):
        now = 12.0
        c = self._ctrl()
        c._pos_hist = [(now - 2.9, 0.0, 0.0)]
        c._yaw_hist = []
        c._recovery_cooldown_until = 0.0
        c._recovery_until = None
        c._rb_streak = 1                     # second abort arms the escape

        out = self._step(c, (0.5, 0.0), REAR, now,
                          pose_xy=(0.0, 0.0), pose_yaw=0.0)

        self.assertEqual(out, (0.0, c.params.escape_spin_rate))
        self.assertEqual(c.last_behavior_path, ("SPIN", "abort_ab3_spin"))
        self.assertEqual(list(c.last_debug), ["shw", "rc", "rec", "rb", "esc"])
        self.assertEqual(c.last_debug["esc"], 1)
        self.assertIsNotNone(c._escape_until)

    # ------------------------------------------------------------------
    # AB4: stuck after the hold already finished, budget exhausted.
    # Deliberate op: mark hold-not-finished false (so the next stuck frame
    # re-enters the hold first).  It does NOT clear the zero-speed
    # timestamp or the movement histories -- unlike AB1.
    # ------------------------------------------------------------------

    def test_ab4_zero_exit_stuck_after_hold(self):
        now = 12.0
        c = self._ctrl()
        p = c.params
        c._recovery_hold_done = True          # hold already finished
        c._zero_since = now - 0.4            # >= 0.35 s limit -> stuck
        c._recovery_cooldown_until = 0.0
        c._recovery_until = None
        c._recovery_count = 1
        c._escape_count = 2
        c._rb_streak = 0
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]   # AB4 must NOT clear
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]  # AB4 must NOT clear

        out = self._step(c, (0.0, 0.0), REAR, now)

        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "abort_ab4"),
                         "AB4 regime pair changed")
        self.assertEqual(list(c.last_debug), ["shw", "rc", "rec", "rb"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["rb"], 1)
        self.assertNotIn("rhold", c.last_debug)
        self.assertNotIn("esc", c.last_debug)
        # AB4's explicit state operation.
        self.assertFalse(c._recovery_hold_done,
                         "AB4 must mark hold-not-finished false")
        # AB4 must NOT clear the zero-speed timestamp or the histories.
        self.assertEqual(c._zero_since, now - 0.4,
                         "AB4 must not clear the zero-speed timestamp")
        self.assertEqual(len(c._pos_hist), 1)
        self.assertEqual(len(c._yaw_hist), 1)
        self.assertEqual(c._recovery_count, 1)
        self.assertEqual(c._escape_count, 2)
        self.assertEqual(c._rb_streak, 1)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)

    def test_ab4_spin_exit_stuck_after_hold(self):
        now = 12.0
        c = self._ctrl()
        c._recovery_hold_done = True
        c._zero_since = now - 0.4
        c._recovery_cooldown_until = 0.0
        c._recovery_until = None
        c._rb_streak = 1                     # second abort arms the escape

        out = self._step(c, (0.0, 0.0), REAR, now)

        self.assertEqual(out, (0.0, c.params.escape_spin_rate))
        self.assertEqual(c.last_behavior_path, ("SPIN", "abort_ab4_spin"))
        self.assertEqual(list(c.last_debug), ["shw", "rc", "rec", "rb", "esc"])
        self.assertEqual(c.last_debug["esc"], 1)
        self.assertFalse(c._recovery_hold_done)
        self.assertIsNotNone(c._escape_until)

    # ------------------------------------------------------------------
    # Reverse-run: continuing an open reverse window is NOT a start.
    # ------------------------------------------------------------------

    def test_reverse_run_is_not_a_start(self):
        now = 10.0
        c = self._ctrl()
        c._recovery_until = now + 0.5        # open reverse window
        c._recovery_count = 3
        c._rb_streak = 2                     # run resets it
        c._escape_count = 2                 # run resets it
        c._recovery_cooldown_until = now - 5.0   # run must NOT update
        c._zero_since = now - 3.0           # run must NOT clear
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]     # run must NOT clear
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]  # run must NOT clear

        out = self._step(c, (0.5, 0.0), EMPTY, now)

        self.assertEqual(out, (-1.2, 0.0),
                         "reverse-run must keep the reverse command")
        self.assertEqual(out, (-c.params.recovery_reverse_speed, 0.0))
        self.assertEqual(c.last_behavior_path, ("REVERSE", "reverse_run"))
        self.assertEqual(list(c.last_debug), ["shw", "rec", "rn"])
        self.assertEqual(c.last_debug["rec"], 1)
        self.assertEqual(c.last_debug["rn"], c._recovery_count,
                         "reverse-run must report the unchanged counter")
        # Not a start: no new window, no counter increment, no cooldown
        # update, no timestamp/history clears.
        self.assertEqual(c._recovery_until, now + 0.5,
                         "reverse-run must clamp, not reopen, the deadline")
        self.assertEqual(c._recovery_count, 3,
                         "reverse-run must not increment the reverse counter")
        self.assertEqual(c._recovery_cooldown_until, now - 5.0,
                         "reverse-run must not update the cooldown")
        self.assertEqual(c._zero_since, now - 3.0,
                         "reverse-run must not clear the zero-speed "
                         "timestamp")
        self.assertEqual(len(c._pos_hist), 1)
        self.assertEqual(len(c._yaw_hist), 1)
        # A run DOES reset the abort streak and the escape counter.
        self.assertEqual(c._rb_streak, 0)
        self.assertEqual(c._escape_count, 0)

    # ------------------------------------------------------------------
    # The three start-identical reverse starts: one shared bookkeeping,
    # the issuing label is the only per-trigger difference (pinned pairs).
    # ------------------------------------------------------------------

    def test_reverse_starts_open_window_with_issuing_label(self):
        now = 10.0
        # (label, state seed, planner command, pose).  The base seed below
        # already places the position history one window-span (2.9 s) back,
        # so the orbit case triggers the chord test with no extra seeding.
        cases = (
            ("reverse_start_holdend",
             lambda c: setattr(c, "_recovery_hold_until", now - 1.0),
             (0.0, 0.0), None),
            ("reverse_start_orbit",
             lambda c: None,
             (0.5, 0.0), (0.0, 0.0)),
            ("reverse_start_stuck",
             lambda c: (setattr(c, "_recovery_hold_done", True),
                        setattr(c, "_zero_since", now - 0.4)),
             (0.0, 0.0), None),
        )
        for label, seed, command, pose in cases:
            with self.subTest(issuing=label):
                c = self._ctrl()
                c._recovery_cooldown_until = 0.0
                c._recovery_until = None
                c._recovery_count = 0
                c._rb_streak = 2
                c._escape_count = 2
                c._zero_since = now - 3.0
                c._pos_hist = [(now - 2.9, 0.3, 0.0)]
                c._yaw_hist = [(now - 2.9, 0.0, 0.3, 0.0)]
                seed(c)

                out = self._step(c, command, EMPTY, now, pose_xy=pose)

                self.assertEqual(out, (-c.params.recovery_reverse_speed, 0.0))
                self.assertEqual(c.last_behavior_path, ("REVERSE", label),
                                 "reverse-start issuing label changed")
                self.assertEqual(list(c.last_debug), ["shw", "rec", "rn"])
                self.assertEqual(c.last_debug["rn"], 1)
                # The shared start bookkeeping.
                self.assertEqual(c._recovery_until, now + c.params
                                 .recovery_reverse_time,
                                 "reverse-start must open a fresh window")
                self.assertEqual(c._recovery_count, 1,
                                 "reverse-start must increment the counter")
                self.assertEqual(c._recovery_cooldown_until,
                                 c._recovery_until + c.params.recovery_cooldown)
                self.assertIsNone(c._zero_since)
                self.assertEqual(c._pos_hist, [])
                self.assertEqual(c._yaw_hist, [])
                self.assertEqual(c._rb_streak, 0)
                self.assertEqual(c._escape_count, 0)
        # hold-end start: the hold state is left as the hold-end branch set
        # it (the start itself does not touch it).
        c = self._ctrl()
        c._recovery_hold_until = now - 1.0
        out = self._step(c, (0.0, 0.0), EMPTY, now)
        self.assertEqual(out, (-1.2, 0.0))
        self.assertEqual(c.last_behavior_path, ("REVERSE",
                                               "reverse_start_holdend"))
        self.assertIsNone(c._recovery_hold_until)
        self.assertTrue(c._recovery_hold_done,
                        "the start must not undo the hold-done mark (AB2 "
                        "does; a start does not)")

    # ------------------------------------------------------------------
    # Window expiries: the two pure expiries share the cleanup fields;
    # neither claims the frame -- the chain continues to the DRIVE tail.
    # ------------------------------------------------------------------

    def test_escape_window_expiry_clears_and_chain_continues(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._escape_until = now                # now < until is False -> expiry
        c._escape_omega = 1.6
        c._rb_streak = 3
        c._zero_since = now - 2.0
        c._recovery_hold_until = now + 5.0
        c._recovery_hold_done = True
        c._recovery_until = None
        c._recovery_cooldown_until = now - 5.0   # expiry restarts it
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]
        c.prev_heading = 0.7
        c.prev_kappa = 0.3
        c.filtered_omega = 1.1
        c._omega_initialized = True
        c.last_command = (0.5, 0.0)          # planner command this frame

        out = self._step(c, (0.5, 0.0), EMPTY, now)

        # The expiry does not claim the frame: the chain falls through to
        # the DRIVE tail and hands the planner command back.
        self.assertEqual(out, (0.5, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        self.assertEqual(list(c.last_debug), ["shw", "esc", "rec"],
                        "escape expiry must write esc before the tail rec")
        self.assertEqual(c.last_debug["esc"], 0)
        self.assertEqual(c.last_debug["rec"], 0)
        # The shared expiry cleanup (plus the escape window's own fields).
        self.assertIsNone(c._escape_until)
        self.assertEqual(c._escape_omega, 0.0)
        self.assertEqual(c._rb_streak, 0)
        self.assertIsNone(c._zero_since)
        self.assertIsNone(c._recovery_hold_until)
        self.assertFalse(c._recovery_hold_done)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)
        self.assertEqual(c._pos_hist, [])
        self.assertEqual(c._yaw_hist, [])
        self.assertEqual(c.prev_heading, 0.0)
        self.assertEqual(c.prev_kappa, 0.0)
        self.assertEqual(c.filtered_omega, 0.0)
        self.assertFalse(c._omega_initialized)
        # The reverse window field is the reverse expiry's, not this one's.
        self.assertIsNone(c._recovery_until)

    def test_reverse_window_expiry_clears_and_chain_continues(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._recovery_until = now            # now < until is False -> expiry
        c._zero_since = now - 2.0
        c._recovery_cooldown_until = now - 5.0   # expiry restarts it
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]
        c.prev_heading = 0.7
        c.prev_kappa = 0.3
        c.filtered_omega = 1.1
        c._omega_initialized = True
        c._escape_until = None
        c._escape_omega = 2.2             # sentinel: reverse expiry must
                                          # not touch the escape window
        c.last_command = (0.5, 0.0)

        out = self._step(c, (0.5, 0.0), EMPTY, now)

        self.assertEqual(out, (0.5, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        # The reverse expiry writes NO debug key of its own (unlike the
        # escape expiry's esc): only the tail's rec.
        self.assertEqual(list(c.last_debug), ["shw", "rec"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertNotIn("esc", c.last_debug)
        # The shared expiry cleanup.
        self.assertIsNone(c._recovery_until)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)
        self.assertIsNone(c._zero_since)
        self.assertEqual(c._pos_hist, [])
        self.assertEqual(c._yaw_hist, [])
        self.assertEqual(c.prev_heading, 0.0)
        self.assertEqual(c.prev_kappa, 0.0)
        self.assertEqual(c.filtered_omega, 0.0)
        self.assertFalse(c._omega_initialized)
        # The escape window fields stay exactly as the reverse expiry found
        # them (the escape expiry, not this one, owns them).
        self.assertIsNone(c._escape_until)
        self.assertEqual(c._escape_omega, 2.2)

    # ------------------------------------------------------------------
    # Spin cancel: separate branch -- returns the planner command and
    # leaves the movement histories and the angular state untouched.
    # ------------------------------------------------------------------

    def test_spin_cancel_returns_planner_command_and_keeps_history(self):
        now = 10.0
        c = self._ctrl()
        p = c.params
        c._escape_until = now + 0.5        # active spin window
        c._escape_omega = 1.6
        c._rb_streak = 3
        c._escape_count = 2
        c._zero_since = now - 2.0
        c._recovery_hold_until = now + 5.0
        c._recovery_hold_done = True
        c._recovery_cooldown_until = now - 5.0
        c._recovery_until = now + 4.0     # sentinel: cancel must not touch
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]     # cancel must NOT clear
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]  # cancel must NOT clear
        c.prev_heading = 0.7               # cancel must NOT touch
        c.prev_kappa = 0.3
        c.filtered_omega = 1.1
        c._omega_initialized = True
        c.last_command = (0.5, 0.0)        # the planner found a forward gap

        out = self._step(c, (0.5, 0.0), EMPTY, now)

        # The cancel hands the PLANNER command back, not a zero command.
        self.assertEqual(out, (0.5, 0.0),
                         "spin cancel must return the planner command")
        self.assertEqual(c.last_command, (0.5, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "spin_cancel"))
        self.assertEqual(list(c.last_debug), ["shw", "rec", "esc", "escx"])
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["esc"], 0)
        self.assertEqual(c.last_debug["escx"], 1)
        # The cancel's own state operations.
        self.assertIsNone(c._escape_until)
        self.assertEqual(c._escape_omega, 0.0)
        self.assertEqual(c._rb_streak, 0)
        self.assertEqual(c._escape_count, 0)
        self.assertIsNone(c._zero_since)
        self.assertIsNone(c._recovery_hold_until)
        self.assertFalse(c._recovery_hold_done)
        self.assertEqual(c._recovery_cooldown_until, now + p.recovery_cooldown)
        # ...and what the cancel deliberately leaves alone (unlike the
        # window expiries).
        self.assertEqual(c._recovery_until, now + 4.0,
                         "spin cancel must not touch the reverse window")
        self.assertEqual(len(c._pos_hist), 1,
                         "spin cancel must not clear the position history")
        self.assertEqual(len(c._yaw_hist), 1)
        self.assertEqual(c.prev_heading, 0.7)
        self.assertEqual(c.prev_kappa, 0.3)
        self.assertEqual(c.filtered_omega, 1.1)
        self.assertTrue(c._omega_initialized)


class ShoulderReturnSeamTests(unittest.TestCase):
    """One-frame-per-outcome characterizations of the shoulder-return
    regime at the same behavior_step seam (the constructor switch ON).

    The shoulder-return port adds the claiming chain position 5.5 (the
    bounded, lidar-validated reverse arc at the hold-start entry frame)
    and the per-frame sr/srx/srn status write behind the start-escape
    guard.  These tests seed the controller state a shoulder frame
    starts from, feed one frame at the seam, and assert on the issued
    command, the (entry, issuing) regime pair, the per-frame debug key
    set and INSERTION ORDER, and the _sr_* stage state -- mirroring the
    discipline of BehaviorTransitionTests.  The frozen cloud material
    (BOX, S1WALL) comes from test_shoulder_return_v06: the sealed box
    (lf == 0.75 exactly, offset ~0.4405 m, every 9x5 sweep cell
    face-limited -> the search runs and fails) and the S1 wall
    robot-framed at the measured trigger pose (3.194, -1.218, -0.79)
    (the sweep qualifies the (dy=0, dth=-11 deg) cell there).
    """

    def _ctrl_sr(self, hold_short=False, **params) -> core.ControllerCore:
        """Fresh controller with the shoulder switch ON (the constructor
        kwarg OUTSIDE the pinned 89-field ControllerParams), the
        behaviour layer isolated (no sheep wait, recovery on) and a
        fresh per-frame debug dict -- the state ``ControllerCore.process()``
        hands the seam."""
        p = core.ControllerParams(sheep_wait_enable=False,
                                  recovery_enable=True, **params)
        c = core.ControllerCore(core.LidarMount(), p,
                                shoulder_return_enable=True,
                                hold_short_enable=hold_short)
        c.last_debug = {}
        c.last_command = (0.0, 0.0)
        return c

    def _step(self, c, command, obstacles, now, pose_xy=None, pose_yaw=None,
              path_distance=120.0):
        return behavior.behavior_step(
            c, command, obstacles, np.empty((0, 3)), None,
            now, pose_xy, pose_yaw, path_distance)

    # ------------------------------------------------------------------
    # The per-frame status write: position and OFF invariance
    # ------------------------------------------------------------------

    def test_status_write_position_and_off_invariance(self):
        now = 5.0
        c = self._ctrl_sr()
        c.last_debug = {"free": 10.0}   # the planner keys run first
        out = self._step(c, (0.0, 0.0), EMPTY, now)
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        # The status write sits after the planner keys and before every
        # other behaviour key; the tail appends rec last.
        self.assertEqual(list(c.last_debug),
                         ["free", "sr", "srx", "srn", "shw", "rec"])
        for k in ("sr", "srx", "srn", "shw", "rec"):
            self.assertEqual(c.last_debug[k], 0)
        # OFF: the same frame carries no sr keys at all (the baseline
        # debug dict is untouched by the switch).
        p = core.ControllerParams(sheep_wait_enable=False,
                                  recovery_enable=True)
        d = core.ControllerCore(core.LidarMount(), p)
        d.last_debug = {"free": 10.0}
        d.last_command = (0.0, 0.0)
        out = self._step(d, (0.0, 0.0), EMPTY, now)
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(list(d.last_debug), ["free", "shw", "rec"])
        for k in ("sr", "srx", "srn"):
            self.assertNotIn(k, d.last_debug)

    # ------------------------------------------------------------------
    # Re-arm (a) reverse start / (b) forward gap / latch persistence
    # ------------------------------------------------------------------

    def test_rearm_a_reverse_start(self):
        now = 7.0
        c = self._ctrl_sr()
        c._sr_latch = True
        c._sr_stage_rn = 2
        c._sr_srx = 4
        c._sr_n = 3
        c._sr_until = None
        c._sr_target = (0.0, -math.radians(11.0), 10.0)
        c._sr_anchor = (1.0, -0.5, 0.2)
        c._recovery_count = 5      # the reverse counter moved on
        out = self._step(c, (0.0, 0.0), EMPTY, now)
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        # (a): the reverse counter moved on -> the stage releases at the
        # status write (before the chain); srn (the stage counter) is
        # frozen -- re-arm never decreases it.
        self.assertEqual(c.last_debug["sr"], 0)
        self.assertEqual(c.last_debug["srx"], 0)
        self.assertEqual(c.last_debug["srn"], 3)
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec"])
        self.assertFalse(c._sr_latch)
        self.assertEqual(c._sr_srx, 0)
        self.assertEqual(c._sr_stage_rn, 0)
        self.assertIsNone(c._sr_until)
        self.assertIsNone(c._sr_target)
        self.assertIsNone(c._sr_anchor)

    def test_rearm_b_forward_gap(self):
        now = 8.0
        c = self._ctrl_sr()
        c._sr_latch = True
        c._sr_stage_rn = 0
        c._sr_srx = 4
        c._sr_n = 1
        c._sr_until = None
        c._sr_target = (0.0, -math.radians(11.0), 10.0)
        c._sr_anchor = (1.0, -0.5, 0.2)
        c._recovery_count = 0       # (a) must not fire
        c.last_command = (1.5, 0.2)  # the planner's forward command
        out = self._step(c, (1.5, 0.2), EMPTY, now)
        self.assertEqual(out, (1.5, 0.2))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        # (b): a forward gap with no active arc window releases the
        # latch; srn stays frozen.
        self.assertEqual(c.last_debug["sr"], 0)
        self.assertEqual(c.last_debug["srx"], 0)
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec"])
        self.assertFalse(c._sr_latch)
        self.assertEqual(c._sr_srx, 0)
        self.assertIsNone(c._sr_anchor)

    def test_latch_holds_without_gap_or_start(self):
        now = 9.0
        c = self._ctrl_sr()
        c._sr_latch = True
        c._sr_stage_rn = 0
        c._sr_srx = 4
        c._sr_n = 2
        c._sr_until = None
        c._recovery_count = 0       # (a): counter unchanged
        out = self._step(c, (0.0, 0.0), EMPTY, now)
        # No re-arm: a zero command and an unchanged reverse counter --
        # the timeout code persists until (b)/(c)/(d) or a reverse start.
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_open"))
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 4)
        self.assertEqual(c.last_debug["srn"], 2)
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec"])
        self.assertTrue(c._sr_latch)
        self.assertEqual(c._sr_srx, 4)

    # ------------------------------------------------------------------
    # Role B: the trigger gates and the static 9x5 sweep
    # ------------------------------------------------------------------

    def test_search_fail_not_claimed(self):
        now = 11.0
        c = self._ctrl_sr()
        c._seg_start_done = True
        c.last_free = 0.75           # the lf gate: exactly the band max
        c._zero_since = now - 2.0   # stuck: 2.0 s > recovery_stuck_time
        out = self._step(c, (0.0, 0.0), BOX, now,
                         pose_xy=(0.0, 0.0), pose_yaw=0.0)
        # Every gate passes (the offset is ~0.4405 m), the sweep runs
        # and finds no qualified cell (every 9x5 cell is face-limited
        # below last_free + 0.5): the search fail records srx=1 and is
        # NOT claimed -- the baseline hold-start claims the frame.
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("HOLD", "hold_start"))
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 1)
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rhold"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec", "rhold"])
        self.assertTrue(c._sr_latch)
        self.assertEqual(c._sr_srx, 1, "persists until the re-arm")
        self.assertEqual(c._sr_n, 1)
        self.assertEqual(c._sr_stage_rn, 0)
        self.assertIsNone(c._sr_target)
        self.assertIsNone(c._sr_anchor)
        self.assertIsNotNone(c._recovery_hold_until)

    def test_trigger_claim(self):
        now = 12.0
        x, y, yaw = 3.194, -1.218, -0.79
        c = self._ctrl_sr()
        c._seg_start_done = True
        c.last_free = 0.75
        c._zero_since = now - 2.0   # stuck
        c.last_debug = {"free": 0.75}   # the planner's own key first
        out = self._step(c, (0.0, 0.0), S1WALL, now,
                         pose_xy=(x, y), pose_yaw=yaw)
        # The gates all pass and the sweep qualifies the (dy=0,
        # dth=-11 deg) cell (fmax >= last_free + 0.5): the frame is
        # claimed with the bounded reverse arc (srx=2, frame-local).
        self.assertEqual(c.last_behavior_path, ("REVERSE", "shoulder_arc"))
        dy_t, dth_t, fmax_t = c._sr_target
        self.assertAlmostEqual(dy_t, 0.0, delta=1e-12)
        self.assertAlmostEqual(dth_t, math.radians(-11.0), delta=1e-12)
        self.assertGreaterEqual(fmax_t, 1.25,
                               "the cell qualifies at last_free + 0.5")
        # The arc law at the anchor: v is the lateral error over the
        # 0.40 m sweep span (0.0 -- the robot sits at the cell's y), w
        # is the constant rate completing the cell's dth over
        # recovery_reverse_time.
        w_exp = -dth_t / c.params.recovery_reverse_time
        self.assertEqual(out, (0.0, w_exp))
        self.assertEqual(c.last_command, (0.0, w_exp))
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 2,
                         "frame-local: the state code stays 0")
        self.assertEqual(c._sr_srx, 0)
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 1)
        self.assertEqual(list(c.last_debug),
                         ["free", "sr", "srx", "srn", "shw", "rec"],
                         "the trigger claim writes no rn (no reverse "
                         "start): the arc replaces the hold entry")
        self.assertTrue(c._sr_latch)
        self.assertEqual(c._sr_n, 1)
        self.assertEqual(c._sr_stage_rn, 0)
        self.assertEqual(c._recovery_count, 0)
        self.assertIsNone(c._recovery_until,
                         "the arc opens no reverse window")
        self.assertIsNone(c._recovery_hold_until)
        self.assertFalse(c._recovery_hold_done)
        self.assertEqual(c._sr_anchor, (x, y, yaw))
        self.assertEqual(c._sr_until, now + c.params.recovery_reverse_time)

    # ------------------------------------------------------------------
    # Role A: the active-arc frames
    # ------------------------------------------------------------------

    def test_mid_arc_issue(self):
        now = 13.0
        c = self._ctrl_sr()
        c._seg_start_done = True
        c._sr_latch = True
        c._sr_srx = 0
        c._sr_n = 1
        c._sr_stage_rn = 0
        c._sr_target = (0.0, math.radians(-11.0), 10.0)
        c._sr_anchor = (3.194, -1.218, -0.79)
        c._sr_until = now + 0.5       # mid-arc: the nominal deadline
        c.last_free = 0.8             # below the success floor 1.25
        c._zero_since = now - 2.0     # still stuck
        w_exp = -math.radians(-11.0) / c.params.recovery_reverse_time
        yaw = -0.79 + 0.1 * w_exp     # one frame rotated at the arc rate
        out = self._step(c, (0.0, 0.0), EMPTY, now,
                         pose_xy=(3.194, -1.218), pose_yaw=yaw)
        # The arc law is anchor-fixed: the constant rate completes the
        # cell's dth over recovery_reverse_time (|dth| <= 20 deg over
        # 1.4 s stays under max_turn_rate); v is 0.0 on a pure rotation
        # about the anchor (the lateral error is 0).
        self.assertEqual(out, (0.0, w_exp))
        self.assertEqual(c.last_command, (0.0, w_exp))
        self.assertEqual(c.last_behavior_path, ("REVERSE", "shoulder_arc"))
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 0, "the state code")
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 1)
        # The per-frame rear budget (the full 1.4 s on the EMPTY rear)
        # does not shrink the deadline: it only rear-aborts at <= 0.
        self.assertEqual(c._sr_until, now + 0.5)
        self.assertEqual(c._sr_anchor, (3.194, -1.218, -0.79))

    def test_rear_abort_ab1_verbatim(self):
        now = 14.0
        c = self._ctrl_sr()
        c._seg_start_done = True
        c._sr_latch = True
        c._sr_srx = 0
        c._sr_n = 1
        c._sr_stage_rn = 0
        c._sr_target = (0.0, math.radians(-11.0), 10.0)
        c._sr_anchor = (3.194, -1.218, -0.79)
        c._sr_until = now + 0.5
        c._rb_streak = 0
        c._escape_count = 2           # sentinel: the abort must not touch
        c._zero_since = now - 3.0    # the abort clears
        # The arc opens no hold window (the trigger replaces the hold
        # entry): the hold bookkeeping stays in its arc state, and the
        # hold-done flag is a sentinel the AB1 abort must not touch.
        c._recovery_hold_until = None
        c._recovery_hold_done = True
        c._pos_hist = [(now - 2.9, 0.1, 0.0),
                       (now - 2.8, 0.2, 0.0)]
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]
        out = self._step(c, (0.0, 0.0), REAR, now,
                         pose_xy=(3.194, -1.218), pose_yaw=-0.79)
        # The rear budget (the dead-behind return) is <= 0: the abort
        # owns the frame, AB1 verbatim -- and the stage spends its arc
        # (the latch stays armed, srx=3 persists until the re-arm).
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_command, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "abort_ab1"))
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rc", "rec", "rb"])
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 3,
                         "persists until the next re-arm")
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c.last_debug["rb"], 1)
        self.assertNotIn("esc", c.last_debug)
        self.assertAlmostEqual(c.last_debug["rc"], 0.2, delta=1e-9)
        # AB1-verbatim state operations (mirroring the AB1 pin).
        self.assertIsNone(c._recovery_until,
                         "the arc opens no reverse window; the abort "
                         "clears one anyway")
        self.assertIsNone(c._zero_since)
        self.assertEqual(c._pos_hist, [])
        self.assertEqual(c._yaw_hist, [])
        self.assertEqual(c._recovery_cooldown_until,
                         now + c.params.recovery_cooldown)
        self.assertEqual(c._rb_streak, 1)
        self.assertEqual(c._escape_count, 2,
                         "the rear abort must not touch the escape counter")
        self.assertIsNone(c._recovery_hold_until)
        self.assertTrue(c._recovery_hold_done,
                       "the AB1 abort must not touch the hold-done flag")
        # The shoulder stage: spent, but the latch stays armed.
        self.assertEqual(c._sr_srx, 3)
        self.assertTrue(c._sr_latch)
        self.assertIsNone(c._sr_until)
        self.assertIsNone(c._sr_target)
        self.assertIsNone(c._sr_anchor)
        self.assertEqual(c._sr_n, 1)

    def test_deadline_timeout(self):
        now = 15.0
        c = self._ctrl_sr()
        c._seg_start_done = True
        c._sr_latch = True
        c._sr_srx = 0
        c._sr_n = 1
        c._sr_stage_rn = 0
        c._sr_target = (0.0, math.radians(-11.0), 10.0)
        c._sr_anchor = (3.194, -1.218, -0.79)
        c._sr_until = now - 0.1      # the nominal deadline passed
        c.last_free = 0.8
        c._zero_since = now - 2.0    # still stuck
        out = self._step(c, (0.0, 0.0), np.array([[0.5, 0.0]]), now,
                         pose_xy=(3.194, -1.218), pose_yaw=-0.79)
        # Fail-open: the timeout writes srx=4 and the cooldown, the
        # stage clears, and the frame falls through to the baseline --
        # the timeout's own cooldown gates the hold start on this frame.
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "planner_stop"))
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec"])
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 4)
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c._sr_srx, 4, "persists until the re-arm")
        self.assertTrue(c._sr_latch)
        self.assertIsNone(c._sr_until)
        self.assertIsNone(c._sr_target)
        self.assertIsNone(c._sr_anchor)
        self.assertEqual(c._recovery_cooldown_until,
                         now + c.params.recovery_cooldown)

    def test_pose_lost_expiry(self):
        now = 16.0
        c = self._ctrl_sr(recovery_cooldown=0.0)
        c._seg_start_done = True
        c._sr_latch = True
        c._sr_srx = 0
        c._sr_n = 1
        c._sr_stage_rn = 0
        c._sr_target = (0.0, math.radians(-11.0), 10.0)
        c._sr_anchor = (3.194, -1.218, -0.79)
        c._sr_until = now + 1.0      # still in the future
        c.last_free = 0.8
        c._zero_since = now - 2.0    # still stuck
        out = self._step(c, (0.0, 0.0), np.array([[0.5, 0.0]]), now,
                         pose_xy=None, pose_yaw=None)
        # Odometry lost mid-arc: the deadline branch is fail-open on the
        # pose-lost condition too, and with a zeroed recovery cooldown
        # the baseline hold-start claims the very same frame.
        self.assertEqual(out, (0.0, 0.0))
        self.assertEqual(c.last_behavior_path, ("HOLD", "hold_start"))
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec", "rhold"])
        self.assertEqual(c.last_debug["sr"], 1)
        self.assertEqual(c.last_debug["srx"], 4)
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rhold"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertEqual(c._sr_srx, 4, "persists until the re-arm")
        self.assertTrue(c._sr_latch)
        self.assertIsNone(c._sr_until)
        self.assertIsNone(c._sr_target)
        self.assertEqual(c._recovery_cooldown_until, now)
        self.assertIsNotNone(c._recovery_hold_until)

    def test_success_claim(self):
        now = 17.0
        c = self._ctrl_sr()
        c._seg_start_done = True
        c._sr_latch = True
        c._sr_srx = 0
        c._sr_n = 1
        c._sr_stage_rn = 0
        c._sr_target = (0.0, math.radians(-11.0), 10.0)
        c._sr_anchor = (3.194, -1.218, -0.79)
        c._sr_until = now + 0.5
        c.last_free = 2.0               # above the success floor 1.25
        c.last_command = (1.5, 0.2)    # the planner's forward command
        c._rb_streak = 3               # the forward gap resets it (below)
        c._escape_count = 2
        c._pos_hist = [(now - 2.9, 0.1, 0.0)]
        c._yaw_hist = [(now - 2.9, 0.0, 0.1, 0.0)]
        w_exp = -math.radians(-11.0) / c.params.recovery_reverse_time
        yaw = -0.79 + 0.1 * w_exp     # one frame rotated at the arc rate
        out = self._step(c, (1.5, 0.2), EMPTY, now,
                         pose_xy=(3.194, -1.218), pose_yaw=yaw)
        # The recovered forward gap clears the success floor: the
        # planner command is handed back (the spin-cancel shape) and
        # the stage clears behind it.
        self.assertEqual(out, (1.5, 0.2))
        self.assertEqual(c.last_behavior_path, ("DRIVE", "shoulder_cancel"))
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec"])
        self.assertEqual(c.last_debug["sr"], 1,
                         "the claim frame keeps the pre-clear latch code")
        self.assertEqual(c.last_debug["srx"], 5,
                         "srx=5 on the success frame only")
        self.assertEqual(c.last_debug["srn"], 1)
        self.assertEqual(c.last_debug["rec"], 0)
        self.assertFalse(c._sr_latch)
        self.assertEqual(c._sr_srx, 0)
        self.assertIsNone(c._sr_until)
        self.assertIsNone(c._sr_target)
        self.assertIsNone(c._sr_anchor)
        # The success does no abort/expiry bookkeeping: the movement
        # histories carry the baseline per-frame odom append (the
        # frame's pose record) but no clear (the forward gap's own
        # baseline reset zeroed the streak).
        self.assertEqual(c._pos_hist,
                         [(now - 2.9, 0.1, 0.0), (now, 3.194, -1.218)])
        self.assertEqual(c._yaw_hist,
                         [(now - 2.9, 0.0, 0.1, 0.0),
                          (now, yaw, 3.194, -1.218)])
        self.assertEqual(c._rb_streak, 0,
                         "the forward gap resets the abort streak; the "
                         "success adds nothing")
        self.assertEqual(c._escape_count, 0)
        self.assertIsNone(c._recovery_until)
        self.assertEqual(c._recovery_cooldown_until, 0.0)
        self.assertEqual(c.last_command, (1.5, 0.2))

    # ------------------------------------------------------------------
    # Invariant 2: the hold-spot exclusion (the position-7 reverse
    # frame is not a trigger frame)
    # ------------------------------------------------------------------

    def test_hold_spot_exclusion(self):
        now = 18.0
        c = self._ctrl_sr(hold_short=True)
        c._seg_start_done = True
        c._hold_spot = (0.0, 0.0)
        c._recovery_hold_done = True
        c.last_free = 0.75
        c._zero_since = now - 2.0   # stuck
        out = self._step(c, (0.0, 0.0), BOX, now,
                         pose_xy=(0.0, 0.0), pose_yaw=0.0)
        # Invariant 2: the pose is frozen at the hold anchor (progress
        # 0 < the re-arm minimum), so the trigger gate's hold-spot
        # exclusion keeps the sweep off the hold entry frame -- the
        # baseline position-7 reverse start claims instead.
        self.assertEqual(out, (-c.params.recovery_reverse_speed, 0.0))
        self.assertEqual(c.last_command,
                         (-c.params.recovery_reverse_speed, 0.0))
        self.assertEqual(c.last_behavior_path,
                         ("REVERSE", "reverse_start_stuck"))
        self.assertEqual(list(c.last_debug),
                         ["sr", "srx", "srn", "shw", "rec", "rn"])
        self.assertEqual(c.last_debug["sr"], 0)
        self.assertEqual(c.last_debug["srx"], 0)
        self.assertEqual(c.last_debug["srn"], 0)
        self.assertEqual(c.last_debug["rec"], 1)
        self.assertEqual(c.last_debug["rn"], 1)
        self.assertFalse(c._sr_latch,
                         "the exclusion keeps the sweep off: no stage")
        self.assertEqual(c._sr_n, 0, "the sweep never ran")
        self.assertEqual(c._sr_srx, 0)
        self.assertIsNone(c._sr_anchor)
        # The baseline reverse start opened its window (re-arm (a) will
        # see the moved counter on the next frame).
        self.assertEqual(c._recovery_count, 1)
        self.assertIsNotNone(c._recovery_until)
        self.assertIsNone(c._zero_since,
                         "_start_reverse clears the zero-speed timestamp")
        self.assertEqual(c._hold_spot, (0.0, 0.0),
                         "no odom progress: the hold anchor survives")
        self.assertTrue(c._recovery_hold_done)


if __name__ == "__main__":
    unittest.main(verbosity=2)
