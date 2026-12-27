#!/usr/bin/env python3
"""Startfix lost-return red/green tests (plan: test/plans/
startfix_lost_return_fix.md).

run_06 (a recorded filler series, score 4.901 m) failed
because the lost-track Guard's bounded response was COMPUTED but never
SENT: ``behavior._start_escape_guard_step`` returns the guard command,
``behavior_step`` returns it, but no guard branch ever writes
``c.last_command`` -- and the node publishes ``last_command``
(``racer._publish_command``), not the ``process()`` return value (which
``_cloud_callback`` discards).  The planner's forward value (written to
``last_command`` every frame) therefore kept getting published: run_06
logs show ``lost=1 ret=0`` on guard-owned frames next to
``cmd=(2.96,-0.21) ... (3.00,0.00)`` (log lines 231-274), i.e. 3.0 m/s
into the open field while the guard "gives up" cosmetically.

Second half of the fix: with ``rowok=0`` the lost response must not
exceed 0.5 m/s and must RETURN along the last confirmed odom pose
(cross the confirmed axis while reversing, steering to the
axis-perpendicular heading), not an in-place 1.2 m/s reverse; the
existing paths (rowok=1 or on the confirmed axis) stay untouched.

All tests are deterministic, offline (no Gazebo, no network) and use
only the controller's own inputs: the recorded start-escape fixture cloud (V3 suite),
odometry poses reconstructed from the run_06 log geometry, and pinned
state-machine presets.  No ground truth, no track files, no seeds.

Run:
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_startfix_lost_return.py -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "scripts"))
sys.path.insert(0, str(_HERE / "start_escape"))

import core  # noqa: E402  (scripts/)
import behavior  # noqa: E402  (scripts/)
import test_start_escape_ground_gate as v3  # noqa: E402  (V3 replay helpers)

_DT = 0.1


def _replay_sent(mount, params, world, make_core, frames, offset=None):
    """V3-style open-loop kinematic replay that ALSO records what the
    node would publish: ``sent`` = ``ctrl.last_command`` right after
    each ``process()`` (the value ``racer._publish_command`` sends)."""
    ctrl = make_core(mount, params)
    pose = [0.0, 0.0, 0.0]
    dist = 0.0
    out = []
    for i in range(frames):
        now = i * _DT
        p = np.asarray(pose, dtype=float)
        if offset is not None:
            p = p + np.asarray(offset(i), dtype=float)
        sensor = v3.fg.to_sensor_frame(
            v3.fg.world_to_base(world, p), mount)
        cmd = ctrl.process(sensor, now, pose=p, path_distance=dist)
        out.append({
            "i": i, "t": now, "pose": p.copy(),
            "cmd": (float(cmd[0]), float(cmd[1])),
            "sent": (float(ctrl.last_command[0]),
                     float(ctrl.last_command[1])),
            "debug": dict(ctrl.last_debug),
            "confirmed": ctrl._seg_confirmed,
        })
        my = pose[2] + 0.5 * cmd[1] * _DT
        pose = [pose[0] + cmd[0] * math.cos(my) * _DT,
                pose[1] + cmd[0] * math.sin(my) * _DT,
                pose[2] + cmd[1] * _DT]
        dist += abs(cmd[0]) * _DT
    return out


def _wrap(ang):
    return math.atan2(math.sin(ang), math.cos(ang))


def _offset_plan(world):
    """The V3-test-3 lateral offset: ramp to 7.05 m along the confirmed
    corridor normal at ic+8, hold until ic+33, ramp back.  7.05 m puts
    both corridor rows (1.55 m off the axis) beyond the 4.5 m rowok band,
    so the v2 breakthrough gate (both side sectors clear) passes at full
    offset while the original 1.2 m amplitude leaves a row inside the
    band (the true-curve case the v2 gate must keep untriggered).
    Returns the offset callable plus (ic, f1, f2, nconf)."""
    mount, params = v3._mount(), v3._params()
    clean = v3._replay(mount, params, world, v3._make_core_on, 70)
    rowok_frames = [fr["i"] for fr in clean
                    if fr["debug"].get("rowok") == 1]
    assert rowok_frames, "a confirmed pose must latch in the corridor"
    ic = min(rowok_frames)
    yaw_c = float(clean[ic]["pose"][2])
    nconf = np.array([-math.sin(yaw_c), math.cos(yaw_c), 0.0])
    f1 = ic + 8
    f2 = f1 + 25

    def offset(i):
        ramp_up = min(1.0, max(0.0, (i - f1 + 1) / 2.0))
        hold = 1.0 if f1 <= i < f2 else 0.0
        ramp_dn = (min(1.0, max(0.0, (f2 + 2 - i) / 2.0))
                   if f2 <= i < f2 + 2 else 0.0)
        a = 7.05 * (ramp_up if i < f2 else hold) \
            if i < f2 else 7.05 * ramp_dn
        return a * nconf

    return offset, ic, f1, f2


def _make_ctrl(g, confirmed=(0.0, 0.0, 0.0), rear_clear=True):
    mount, params = v3._mount(), v3._params()
    c = core.ControllerCore(mount, params, start_escape_guard=g)
    c._seg_confirmed = confirmed
    c._seg_rowok = 0
    c._seg_halt = False
    # the side plant sits 10 m out at 70 deg (L=10.0, R=12.0): clear of
    # the v2 both-sides-clear breakthrough gate, so the unit trigger
    # paths below arm on the rear clearance alone (the rear plants are
    # the review-F1 rear-block fixtures, kept as before)
    obs = (np.array([[-5.0, 0.0, 0.5], [3.420, 9.397, 0.5]]) if rear_clear
           else np.array([[-0.40, 0.0, 0.5], [3.420, 9.397, 0.5]]))
    return c, obs


class StartfixLostReturnTest(unittest.TestCase):
    # -- 1: the node publishes last_command, not the return value ----
    def test_guard_owned_frame_writes_last_command(self):
        """Unit-level (run_06 line 231 geometry): mid-reverse, rear
        clear, rowok=0, laterally offset -- the guard owns the frame.
        The planner had written its forward value to last_command (the
        node would publish it); the guard's issued command must be the
        one in last_command afterwards."""
        g = core.StartEscapeGuard()
        c, obs = _make_ctrl(g)
        c._seg_lost = True
        c._seg_lost_streak = 3
        c._seg_reverse_ok = True
        c._seg_reverse_v = -g.reverse_speed_mps
        c._seg_reverse_until = 0.0 + g.reverse_max_s
        c._seg_reacquire_until = None
        planner_cmd = (2.96, -0.21)  # run_06: planner's forward value
        c.last_command = planner_cmd
        cmd = behavior.behavior_step(
            c, planner_cmd, obs, np.zeros((0, 3)), None,
            0.0, (2.0, -1.5), -0.5, 0.0)
        self.assertLess(cmd[0], 0.0,
                        "the lost response must reverse (v < 0)")
        self.assertEqual(
            (float(c.last_command[0]), float(c.last_command[1])),
            (float(cmd[0]), float(cmd[1])),
            "run_06 bug: the node publishes last_command, not the "
            "process() return value -- a guard-owned frame must write "
            "the issued command to last_command")

    # -- 2: end-to-end invariant on every frame -----------------------
    def test_sent_equals_returned_all_frames_replay(self):
        """Recorded start-escape replay with the V3-test-3 offset (lost event fires):
        on EVERY frame the published value (last_command) must equal
        the process() return value -- the node's only source is
        last_command (racer._publish_command)."""
        mount, params = v3._mount(), v3._params()
        world = v3.fg.make_cloud(v3._manifest("990014"))
        offset, ic, _f1, _f2 = _offset_plan(world)
        on = _replay_sent(mount, params, world, v3._make_core_on, 70,
                          offset=offset)
        # the offset must have produced a lost event to own frames
        self.assertTrue(any(fr["debug"].get("lost") == 1
                            for fr in on),
                        "the replay must contain a lost event")
        bad = [fr for fr in on
               if (abs(fr["sent"][0] - fr["cmd"][0]) > 1e-9
                   or abs(fr["sent"][1] - fr["cmd"][1]) > 1e-9)]
        self.assertFalse(
            bad, "sent (last_command) must equal the process() return "
            "on every frame; first divergence at frame %s (sent=%s, "
            "returned=%s)" % (bad[0]["i"], bad[0]["sent"],
                              bad[0]["cmd"]) if bad else "")

    # -- 3: rowok=0 cap 0.5 m/s + return band spend -------------------
    def test_lost_response_capped_at_0p5_when_rowok0(self):
        """Unit-level on the production state machine:

        (a) trigger with rowok=0 + 1.2 m lateral deviation + clear
            rear -> the issued reverse is the RETURN at 0.5 m/s (not
            the in-place 1.2 m/s);
        (b) mid-return, still outside the lateral band (|lat| >= 1.0)
            -> return continues at 0.5 m/s;
        (c) mid-return back inside the band (|lat| < lost_lat_m) ->
            the reverse window is spent, the reacquire hold (0,0)
            takes over (the rows must re-confirm, rowok + band)."""
        g = core.StartEscapeGuard()
        c, obs = _make_ctrl(g)
        c._seg_lost_streak = 2  # this frame is the 3rd moving > 1.0 m
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (0.0, 1.2), 0.0)
        self.assertTrue(owned)
        self.assertTrue(c._seg_lost, "the lost response must arm")
        self.assertLess(cmd[0], 0.0, "rowok=0 lost response reverses")
        self.assertAlmostEqual(
            abs(cmd[0]), g.return_speed_mps, delta=1e-6,
            msg="rowok=0 + lost + return direction is capped at "
            "0.5 m/s (the in-place 1.2 m/s reverse stays for the "
            "existing paths only)")
        self.assertAlmostEqual(c._seg_reverse_v, -g.return_speed_mps,
                               delta=1e-6,
                               msg="the stored reverse speed must be the return speed")

        c, obs = _make_ctrl(g)
        c._seg_lost = True
        c._seg_reverse_ok = True
        c._seg_return = True
        c._seg_reverse_v = -g.return_speed_mps
        c._seg_reverse_until = 0.0 + g.reverse_max_s
        c._seg_reacquire_until = None
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (0.0, 1.5), 0.0)
        self.assertTrue(owned)
        self.assertAlmostEqual(cmd[0], -g.return_speed_mps, delta=1e-6,
                               msg="mid-return outside the band: the "
                               "0.5 m/s return continues")

        c, obs = _make_ctrl(g)
        c._seg_lost = True
        c._seg_reverse_ok = True
        c._seg_return = True
        c._seg_reverse_v = -g.return_speed_mps
        c._seg_reverse_until = 0.0 + g.reverse_max_s
        c._seg_reacquire_until = None
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (0.0, 0.8), 0.0)
        self.assertTrue(owned)
        self.assertEqual(cmd, (0.0, 0.0),
                        "back inside the lateral band: spend the "
                        "reverse window and hold for the reacquire")
        self.assertIsNone(c._seg_reverse_until,
                          "the reverse window must be spent")
        self.assertIsNotNone(c._seg_reacquire_until,
                             "the reacquire window must hold")
        self.assertEqual(c.last_debug.get("ret"), 0)
        self.assertEqual(c.last_debug.get("lost"), 0)

    # -- 4: return along the last confirmed odom pose -----------------
    def test_lost_response_returns_along_confirmed_pose(self):
        """Recorded start-escape replay, lost episodes: the rowok=0 return runs along
        the LAST CONFIRMED ODOM POSE (odometry only): it steers the
        heading back onto the confirmed yaw (P gain inside the existing
        spin budget, rate-clamped -> the heading error to the confirmed
        yaw never grows) and moves the robot BACKWARD along the
        confirmed axis line (no crossing), capped at 0.5 m/s."""
        mount, params = v3._mount(), v3._params()
        p = params
        world = v3.fg.make_cloud(v3._manifest("990014"))
        offset, ic, _f1, _f2 = _offset_plan(world)
        on = _replay_sent(mount, params, world, v3._make_core_on, 70,
                          offset=offset)
        lost = [fr for fr in on if fr["debug"].get("lost") == 1
                and fr["debug"].get("ret") == 0]
        self.assertTrue(lost, "the lost response must fire")
        # group consecutive lost frames into episodes (the trigger
        # frame's rowok decides the episode's mode: return-mode iff
        # rowok=0 there -- "else keep the existing paths")
        episodes, cur = [], []
        for fr in lost:
            if cur and fr["i"] != cur[-1]["i"] + 1:
                episodes.append(cur)
                cur = []
            cur.append(fr)
        if cur:
            episodes.append(cur)
        self.assertTrue(episodes, "at least one lost episode")
        g = core.StartEscapeGuard()
        for ep in episodes:
            start_rowok = ep[0]["debug"].get("rowok", 0)
            cap = (g.return_speed_mps if start_rowok == 0
                   else g.reverse_speed_mps)
            for fr in ep:
                v, w = fr["cmd"]
                self.assertLess(v, 0.0,
                                "lost frames reverse (v < 0)")
                self.assertLessEqual(
                    abs(v), cap + 1e-6,
                    "frame %d: rowok=%d episode speed cap violated "
                    "(v=%r)" % (fr["i"], start_rowok, v))
                self.assertLessEqual(
                    abs(w), p.escape_spin_rate + 1e-6,
                    "frame %d: steering stays inside the existing "
                    "spin budget" % fr["i"])
            if start_rowok == 0:
                conf = ep[-1]["confirmed"]
                self.assertIsNotNone(conf,
                                     "the confirmed pose must latch "
                                     "before the lost episode")
                yc = float(conf[2])
                # the return steers ALONG the confirmed pose: the
                # heading tracks the confirmed yaw and the P term
                # with a rate clamp never grows the error
                errs = []
                for fr in ep:
                    e = abs(_wrap(yc - fr["pose"][2]))
                    errs.append(e)
                    if e > 1e-3:
                        self.assertGreater(
                            abs(fr["cmd"][1]), 1e-6,
                            "frame %d: the return must steer toward "
                            "the confirmed yaw" % fr["i"])
                for a, b in zip(errs, errs[1:]):
                    self.assertLessEqual(b, a + 1e-9,
                                         "heading error to the "
                                         "confirmed yaw must not grow "
                                         "during the return")
                # and the motion runs backward along the confirmed
                # axis line (the displacement of the episode is
                # antiparallel to the confirmed heading)
                disp = (np.asarray(ep[-1]["pose"])
                        - np.asarray(ep[0]["pose"]))[:2]
                hd = np.array([math.cos(yc), math.sin(yc)])
                self.assertLess(float(disp @ hd), -0.5,
                                "the return must move BACKWARD along "
                                "the confirmed axis (odometry only)")

    # -- 5: rear block preserved for the return -----------------------
    def test_rear_block_aborts_return(self):
        """The return keeps the Review-F1 protections: a blocked rear
        (inside the stuck-recovery stop envelope) blocks the reverse
        at trigger and aborts a running return to the reacquire hold."""
        g = core.StartEscapeGuard()
        # blocked AT trigger (run_06 geometry: 1.2 m off, rowok=0)
        c, obs = _make_ctrl(g, rear_clear=False)
        c._seg_lost_streak = 2
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (0.0, 1.2), 0.0)
        self.assertTrue(owned)
        self.assertFalse(c._seg_reverse_ok,
                         "rear inside the stop envelope must block "
                         "the return at trigger")
        self.assertFalse(c._seg_return,
                         "no return without a rear budget")
        self.assertEqual(cmd, (0.0, 0.0),
                         "blocked rear must hold, not reverse")
        # blocked MID return
        c, obs = _make_ctrl(g, rear_clear=False)
        c._seg_lost = True
        c._seg_reverse_ok = True
        c._seg_return = True
        c._seg_reverse_v = -g.return_speed_mps
        c._seg_reverse_until = 0.0 + g.reverse_max_s
        c._seg_reacquire_until = None
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (0.0, 1.2), 0.0)
        self.assertTrue(owned)
        self.assertEqual(cmd, (0.0, 0.0),
                         "mid-return: a closing rear gap aborts to "
                         "the reacquire hold")
        self.assertIsNone(c._seg_reverse_until)
        self.assertIsNotNone(c._seg_reacquire_until)
        self.assertEqual(c.last_debug.get("ret"), 0)
        self.assertEqual(c.last_debug.get("lost"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
