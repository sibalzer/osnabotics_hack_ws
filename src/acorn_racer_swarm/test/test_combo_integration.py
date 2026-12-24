#!/usr/bin/env python3
"""Combined integration tests for the five-part combo candidate
(K1 object-underside guard + K2 lost-track monitor + K3 creep-orbit /
wedged-crawl / escape-spin-cap + K4 adaptive low-speed curvature cap +
K5 sheep-contact fix A1+B1) on base 0190a6a.

Companion to the five single-part regression suites already in this
directory (test_core.py LocalGroundObjectBottomTests, test_lost_track.py,
test_creep_orbit_and_escape_cap.py, the uturn_regression suite, and
test_sheep_contact_fix.py).  The scenes and every assertion number are
reused from those sources; no new threshold is invented here.  The tests
drive only the public ControllerCore.process(...) / reset() API plus
last_debug (and, in the uturn replay, the packaged replay harness), so
they stay valid when the perception layer is later replaced by the
shared semantic lidar classification (see the combo plan, section 6.2).

Expected RED on the unported base 0190a6a (five failures, zero green):
  1. the sheep wait releases at the first 0.7 s flicker gap instead of
     holding to the 15 s timeout (old clear_time 0.6 s, no free gate);
  2. the lost-track monitor is absent (no "lt" key, no reverse reaction)
     and the creep band never recovers (no "rcr" trigger);
  3. the wedged crawl never recovers and the adaptive curvature cap
     ("kcap") is absent from the debug dict;
  4. the 60 s double-S corridor replay violates the bounded-recovery
     invariants (the uturn headline red->green detector);
  5. the escape spin is unbounded in the static dead end (total spin
     time far beyond the 3.0 s episode budget).

Expected GREEN after the full combo port: 5/5.

Run (plain python3 + numpy, no ROS, no Gazebo, no network):

    python3 test/test_combo_integration.py -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported (the
# same convention as test_sheep_contact_fix.py / the characterization
# suite).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_TEST = Path(__file__).resolve().parent          # test/
_PKG = _TEST.parent                              # acorn_racer_swarm/
for _p in (str(_TEST), str(_PKG / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core  # noqa: E402  (scripts/core.py)
import test_creep_orbit_and_escape_cap as _creep  # noqa: E402
import test_lost_track as _lost  # noqa: E402
import test_sheep_contact_fix as _sheep  # noqa: E402
from uturn_regression import pose_metrics  # noqa: E402
from uturn_regression import replay  # noqa: E402
from uturn_regression import s_curve_scene  # noqa: E402


def _run_sheep_scene(scen: dict, **param_overrides) -> list:
    """test_sheep_contact_fix.run_scenario with explicit ControllerParams.

    Same closed-loop 10 Hz convention (pose integrated from the ISSUED
    command, world-frame clouds, lane walls, pose copied per frame), but
    the controller is built with the given parameter overrides so the
    combo under test (here: the K1 ground model forced active via
    local_ground_planar_tol=0.0) can be exercised on the same scenes.
    """
    mount = core.LidarMount()
    params = core.ControllerParams(**param_overrides)
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)
    path_distance = 0.0
    walls = _sheep.lane_walls_world()
    records = []
    for i in range(scen["n_frames"]):
        t = i * _sheep.DT
        world = np.vstack((_sheep.ground_world(pose), walls))
        sheep = scen["sheep_fn"](t)
        if sheep is not None:
            world = np.vstack((world, sheep))
        xyz = _sheep.world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        regime = ctrl.last_behavior_path
        dbg = dict(ctrl.last_debug)
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "regime": None if regime is None else tuple(regime),
            "free": dbg.get("free"),
            "shw": int(dbg.get("shw", 0)),
            "lt": dbg.get("lt"),
            "pose": pose.copy(),
        })
        # Integrate the odometry from the command that was just issued.
        pose[0] += v * _sheep.DT * math.cos(pose[2])
        pose[1] += v * _sheep.DT * math.sin(pose[2])
        pose[2] += w * _sheep.DT
        step = math.hypot(v * _sheep.DT, 0.0)
        if step < 1.0:
            path_distance += step
    return records


def _gap_cloud(mount) -> np.ndarray:
    """The K3 source gap scene (corridor blocked ~1.24-1.36 m ahead),
    transformed into the lidar frame (K3 source: CreepOrbitGapTests)."""
    gap = _creep.CreepOrbitGapTests("run")
    gap.setUp()
    return _lost.inverse_mount_points(gap._gap_scene(), mount)


class ComboIntegrationTests(unittest.TestCase):
    """The five combined scenarios (see the module docstring for the
    red-on-base / green-after-port expectation)."""

    def test_sheep_wait_flicker_with_ground_guard(self):
        """K1 + sheep: with the object-underside ground guard ACTIVE
        (local_ground_planar_tol=0.0 forces the local 2.5D model), the
        flickering crossing sheep (SCEN_B) must still latch from frame 1
        and only release on the 15 s timeout with the lane still >= ~1 m
        clear; the wait frames must not feed the lost-track tail (no
        "lt" key on those frames)."""
        # B: flicker hold -- the 980 m story, closed loop.
        recs = _run_sheep_scene(
            _sheep.SCEN_B, local_ground_planar_tol=0.0)
        wf = _sheep.wait_frames(recs)
        self.assertTrue(wf, "B: the sheep wait never latched")
        # The source expectation (latch at frame 1) holds on the plane
        # path (default planar_tol).  With the local 2.5D model FORCED
        # active, B's sheep starts OUTSIDE the 9 m ground grid (near edge
        # 9.675 m at t = 0), so the underside guard's provisional envelope
        # converges from the real ground cells one frame later (measured:
        # frame-0 max sheep height 0.592 m < the 0.62 m layer, first
        # trigger frame 1); the latch lands on frame 2 = first-trigger +
        # sheep_confirm_frames.  SCEN_A (sheep inside the grid) still
        # latches at frame 1 under the forced model.  The hold and the
        # 15 s timeout release below are unchanged source expectations.
        self.assertEqual(wf[0], 2, "B: latch at frame %d, expected 2 "
                         "(forced local model, grid-edge convergence)"
                         % wf[0])
        rel = _sheep.release_frame(recs)
        self.assertIsNotNone(rel, "B: the wait never released inside the capture")
        self.assertGreaterEqual(
            rel, 148,
            "B: wait released at frame %d (t=%.1f s) -- early release "
            "after a 0.7 s flicker gap; the hold must survive until the "
            "15 s timeout (frames 148-154)" % (rel, recs[rel]["t"]))
        self.assertLessEqual(
            rel, 154,
            "B: wait released at frame %d -- expected the 15 s timeout "
            "(frames 148-154)" % rel)
        mf, mfi = _sheep.min_free(recs)
        self.assertGreaterEqual(
            mf, 0.9,
            "B: robot re-crept to free %.2f m at i=%d while the lane "
            "was still blocked (contact zone <= %.2f m)"
            % (mf, mfi, _sheep.STOP_ZONE))
        for r in recs[wf[0]:rel]:
            self.assertLessEqual(
                r["v"], 0.05,
                "B: issued v=%.2f during the wait at i=%d" % (r["v"], r["i"]))
            self.assertIsNone(
                r["lt"],
                "B: wait frame %d carried a lost-track state (the sheep "
                "wait must precede the lost-track tail)" % r["i"])
        # A: the measured 780 m graze offset (cy = -0.75) on the same
        # combined controller (same test block, K3/K4/K2 fields active).
        recs_a = _run_sheep_scene(
            _sheep.SCEN_A, local_ground_planar_tol=0.0)
        wf_a = _sheep.wait_frames(recs_a)
        self.assertTrue(wf_a, "A: the sheep wait never latched")
        self.assertEqual(wf_a[0], 1,
                         "A: latch at frame %d, expected frame 1" % wf_a[0])
        mf_a, _ = _sheep.min_free(recs_a)
        self.assertGreaterEqual(
            mf_a, 2.5,
            "A: robot closed to free %.2f m of the sheep (contact zone "
            "is <= %.2f m) without the wait holding" % (mf_a, _sheep.STOP_ZONE))
        for r in recs_a[wf_a[0]:]:
            self.assertLessEqual(
                r["v"], 0.05,
                "A: issued v=%.2f while waiting at i=%d" % (r["v"], r["i"]))
            self.assertIsNone(
                r["lt"],
                "A: wait frame %d carried a lost-track state" % r["i"])

    def test_lost_track_and_creep_coexist(self):
        """K2 + K3: the lost-track reaction breaks the open-field cruise
        (and never conflicts with the recovery outputs), and after a full
        controller reset the 0.08 < v <= 0.3 creep band recovers a
        circling robot while the lost-track monitor stays out of the gap
        scene (side sectors occupied -> never the open-field signature)."""
        mount = core.LidarMount()
        ctrl = core.ControllerCore(mount, core.ControllerParams())
        # Phase I: 2 s of bilateral-row corridor, then 3 s of open field
        # (K2 source scene, DT = 0.1 s pose integration).
        corridor = _lost.corridor_cloud(mount, 1.5)
        field = _lost.field_cloud(mount)
        pose = np.zeros(3)
        t, path = 0.0, 0.0
        log = []
        for i in range(20 + 30):
            cloud = corridor if i < 20 else field
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=path)
            log.append((t, v, w, dict(ctrl.last_debug), pose.copy()))
            yaw = pose[2]
            pose[0] += math.cos(yaw) * v * _lost.DT
            pose[1] += math.sin(yaw) * v * _lost.DT
            pose[2] = yaw + w * _lost.DT
            path += abs(v) * _lost.DT
            t += _lost.DT
        field_start = log[20][0]
        lost_seen = any(d.get("lt", 0) >= _lost.STATE_RETURN
                       for (_, _, _, d, _) in log[20:])
        self.assertTrue(
            lost_seen,
            "lost-track state must be declared after 2 s of open field")
        reversed_at = None
        for (tt, v, _, _, _) in log[20:]:
            if v < 0.0:
                reversed_at = tt
                break
        self.assertIsNotNone(
            reversed_at,
            "robot must back up instead of cruising the open field")
        self.assertLessEqual(
            reversed_at - field_start, 5.0,
            "reverse must start within 5 s of the excursion")
        cruise_run = max_cruise_run = 0
        for (tt, v, _, d, _) in log[20:]:
            if v > 2.0:
                cruise_run += 1
                max_cruise_run = max(max_cruise_run, cruise_run)
            else:
                cruise_run = 0
        self.assertLessEqual(
            max_cruise_run * _lost.DT, 2.5,
            "the full-speed field cruise must be bounded by the detection")
        for (tt, v, w, d, _) in log[20:]:
            if d.get("lt", 0) >= _lost.STATE_RETURN:
                self.assertEqual(
                    d.get("rec", 0), 0,
                    "recovery output (rec) must not conflict with the "
                    "lost-track reaction at t=%.1f" % tt)
        # Phase II: full controller reset, then the K3 gap scene (180
        # frames, dt = 0.25 s) with a tight creep orbit around the
        # blockage (K3 source: v_cmd = 0.115 m/s, r = 1.0 m); sheep wait
        # disabled as in the K3 source.  The monitor must stay idle.
        ctrl.reset()
        ctrl.params.sheep_wait_enable = False
        cloud = _gap_cloud(mount)
        v_cmd, r_orbit = 0.115, 1.0
        omega = v_cmd / r_orbit
        recovered = None
        rcr_frames = []
        for i in range(180):            # 0..45 s, dt = 0.25 s
            tt = 0.25 * i
            theta = omega * tt
            pose2 = np.array([r_orbit * math.sin(theta),
                              r_orbit - r_orbit * math.cos(theta),
                              theta])
            v, w = ctrl.process(cloud, tt, pose=pose2, path_distance=50.0)
            dbg = dict(ctrl.last_debug)
            if i == 0:
                self.assertGreater(
                    v, core.ControllerParams().recovery_zero_speed,
                    "scene must command inside the gap band")
                self.assertLessEqual(
                    v, 0.3, "scene must command inside the gap band")
            if dbg.get("rcr") == 1:
                rcr_frames.append(i)
            if (dbg.get("rec") == 1 and v < 0.0) or dbg.get("esc") == 1:
                recovered = i
                break
        self.assertIsNotNone(
            recovered,
            "creep orbit (0.08 < v <= 0.3) never recovered within 45 s: "
            "the robot circled the hazard forever instead of reversing")
        self.assertTrue(
            rcr_frames,
            "the creep trigger frame must set rcr=1 (K3 debug key)")
        self.assertLessEqual(
            rcr_frames[0], recovered,
            "rcr must be set on/before the recovery frame")
        self.assertEqual(
            dict(ctrl.last_debug).get("lt", 0), 0,
            "the lost-track monitor must not be an active override in "
            "the creep band")

    def test_wedged_crawl_with_adaptive_cap(self):
        """K3 + K4: the wedged crawl (no odometry progress, no rotation)
        recovers within 40 s, and while the robot crawls in the gap the
        adaptive low-speed curvature cap is active (kcap > plan_k_max,
        from plan_slow_speed / max_turn_rate = 1.5 / 3.5 = 0.4286)."""
        mount = core.LidarMount()
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False)
        ctrl = core.ControllerCore(mount, params)
        cloud = _gap_cloud(mount)
        recovered = None
        kcap_frames = []
        for i in range(160):            # 0..40 s, dt = 0.25 s
            t = 0.25 * i
            pose = np.array([0.005 * math.sin(2.0 * t),
                             0.005 * math.cos(1.7 * t),
                             0.004 * math.sin(0.5 * t)])
            v, w = ctrl.process(cloud, t, pose=pose, path_distance=150.0)
            dbg = dict(ctrl.last_debug)
            if i == 0:
                self.assertGreater(
                    v, params.recovery_zero_speed,
                    "scene must command inside the gap band")
                self.assertLessEqual(
                    v, 0.3, "scene must command inside the gap band")
            # Frame 0 has no second pose sample yet, so _adaptive_k_cap
            # returns the default there; the low-speed cap is asserted
            # from frame >= 2 (K4 source: plan value 1.5/3.5 = 0.4286).
            if i >= 2 and recovered is None and "kcap" in dbg:
                kcap_frames.append((float(dbg["kcap"]), t))
            if (dbg.get("rec") == 1 and v < 0.0) or dbg.get("esc") == 1:
                recovered = t
                break
        self.assertIsNotNone(
            recovered,
            "wedged crawl (0.08 < v <= 0.3, no odometry progress, "
            "straight/barely turning) never recovered within 40 s: the "
            "robot creeps in place forever instead of using the bounded "
            "hold/reverse recovery")
        self.assertTrue(
            kcap_frames,
            "the adaptive low-speed curvature cap never became active "
            "while the robot crawled (no kcap > plan_k_max frame)")
        kcap, _t = min(kcap_frames, key=lambda kf: kf[1])
        self.assertGreater(
            kcap, params.plan_k_max,
            "kcap %.4f must exceed the default cap %.2f while crawling "
            "(low-speed cap plan_slow_speed / max_turn_rate)"
            % (kcap, params.plan_k_max))

    def test_uturn_scurve_under_all_fixes(self):
        """K4 (+ K1/K2/K3/sheep all active on the combined controller):
        the 60 s closed loop on the clean double-S corridor must show no
        bounded-recovery cycling (the uturn suite's headline red->green
        detector, run here through the packaged replay harness)."""
        scene = s_curve_scene.ss_curve()
        rows, _info = replay.replay_scene(core, scene,
                                          core.LidarMount(),
                                          max_t=60.0)
        self.assertGreaterEqual(len(rows), 50)
        m = pose_metrics.compute_trail_metrics(rows)
        viol = m.violations()
        self.assertEqual(
            viol, [],
            "ss_curve 60 s closed loop on the combined controller: "
            "bounded-recovery invariants violated [%s] [rn max %d, bwd "
            "%.1f m, episodes %d, return-visited %.1f m, stall %.1f s]"
            % ("; ".join(viol), m.max_rn, m.bwd_dist_m,
               len(m.reverse_episodes), m.return_visited_m, m.max_stall_s))

    def test_spin_cap_with_combined_controller(self):
        """K3: in the static front+rear dead end the total escape spin
        time of one episode stays within one spin of its 3.0 s budget
        even with all other combined fields/debug hooks active; after
        the budget is spent the bounded hold/retry cycle stays active
        and the lost-track monitor never overrides (sealed scene)."""
        mount = core.LidarMount()
        # Static front+rear dead end (K3 source: EscapeSpinCapTests ring).
        ring = []
        for ang in np.linspace(-math.pi / 2, math.pi / 2, 36, endpoint=False):
            for radius in (0.5, 0.7, 0.85):
                ring.append([radius * math.cos(ang),
                             radius * math.sin(ang), 0.6])
        rear = [[-0.30, 0.0, 0.6], [-0.32, 0.12, 0.6]]
        ground = _creep.make_ground_cloud(
            np.arange(0.9, 8.1, 0.5), np.arange(-2.0, 2.1, 0.5))
        cloud = _lost.inverse_mount_points(
            np.vstack((np.array(ring + rear), ground)), mount)
        params = core.ControllerParams(
            recovery_enable=True, sheep_wait_enable=False,
            recovery_hold_time=0.4, recovery_hold_time_early=0.4,
            recovery_stuck_time=0.4, recovery_cooldown=0.1,
            recovery_rear_check=True,
            escape_spin_time=0.8, escape_after_rb=2)
        # Short budget so this test stays fast; a code version without
        # the cap simply ignores the attribute and spins forever.
        budget = 3.0
        params.escape_max_spin_time = budget
        ctrl = core.ControllerCore(mount, params)
        dt = 0.25
        spin_frames = 0
        spins = 0
        prev_esc = False
        last_esc_i = -1
        frame_dbg = []
        for i in range(240):            # 60 s of dead end
            t = dt * i
            v, w = ctrl.process(
                cloud, t, pose=np.array([0.0, 0.0, 0.0]), path_distance=120.0)
            dbg = dict(ctrl.last_debug)
            frame_dbg.append(dbg)
            esc = dbg.get("esc") == 1 and abs(w) > 0.06
            if esc:
                spin_frames += 1
                last_esc_i = i
            if esc and not prev_esc:
                spins += 1
            prev_esc = esc
        total_spin = spin_frames * dt
        self.assertGreaterEqual(
            spins, 1, "escape must still start in the dead end")
        self.assertLess(
            total_spin, budget + 2 * params.escape_spin_time + dt,
            "escape spins rotated for %.2f s in the dead end; after the "
            "episode budget of %.1f s the deadlock must stop rotating "
            "(unbounded spin loop)" % (total_spin, budget))
        self.assertLessEqual(
            spins, int(budget // params.escape_spin_time) + 2,
            "the dead end started %d escape spins in 60 s; the episode "
            "must be capped, not alternate forever" % spins)
        # The sealed scene keeps the cloud dense (ring ahead + rear
        # points): the lost-track open-field signature never holds, so
        # no "lt" state above IDLE may appear anywhere in the run.
        self.assertGreater(last_esc_i, 0)
        for i, dbg in enumerate(frame_dbg):
            self.assertLess(
                dbg.get("lt", 0), 1,
                "lost-track override (lt) in the sealed dead end at "
                "frame %d" % i)
        # After the last escape burst the bounded static hold/retry cycle
        # stays active (no endless alternating spin).
        self.assertTrue(
            any(d.get("rhold") == 1 for d in frame_dbg[last_esc_i + 1:]),
            "the bounded static hold/retry cycle must continue after "
            "the spin budget is spent")


if __name__ == "__main__":
    unittest.main()
