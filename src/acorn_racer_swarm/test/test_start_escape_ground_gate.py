#!/usr/bin/env python3
"""Start-escape ground-gate candidate tests (plan: test/plans/
start_escape_ground_gate.md, red/green contract from the plan + task).

Tests 1-5 replay the deterministic start-window fixtures from
``test/start_escape/`` (manifests + seeded generator, see
``fixture_gen.py``); each of them first replays the BASELINE (guard
switch OFF; construction ``core.ControllerCore(mount, params)``) and
asserts the logged start-frame signatures.  Test 11 (review F1/F3)
replays a synthetic 10-Hz rowok-flicker corridor through the NATURAL
``core.process -> behavior`` path (no preset) — these assertions must hold before AND
after the candidate change (they pin the fixtures).  The candidate
part(s) construct the guarded core
(``core.ControllerCore(mount, params, start_escape_guard=core.StartEscapeGuard())``)
and assert the new behaviour; they FAIL while the candidate is absent
(this is the intended red state on the base commit) and must pass once
the gated implementation exists.

Pinned run (single-thread BLAS, isolated cores; no Gazebo, no network):
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_start_escape_ground_gate.py -v
"""

import json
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
import fixture_gen as fg  # noqa: E402  (start_escape/)

_DT = 0.1
_SEEDS = ("990014", "990026", "990045", "990054")
# The seed labels above are the logical fixture identifiers; the manifest
# files themselves carry neutral names (manifest_01..04.json).
_MANIFEST_FILES = {
    "990014": "manifest_01.json",
    "990026": "manifest_02.json",
    "990045": "manifest_03.json",
    "990054": "manifest_04.json",
}


def _mount():
    return core.LidarMount(x=0.03839, y=0.0, z=0.49122, roll=0.0,
                            pitch=0.3490658504, yaw=0.0)


def _params():
    return fg.extract_node_params(_HERE.parent / "scripts" / "racer.py")


def _manifest(label):
    return json.loads((_HERE / "start_escape"
                       / _MANIFEST_FILES[label]).read_text())


def _make_core_off(mount, params):
    return core.ControllerCore(mount, params)


def _make_core_on(mount, params):
    # Candidate construction; TypeError/AttributeError on the base commit
    # (this is what makes the candidate parts red).
    return core.ControllerCore(
        mount, params, start_escape_guard=core.StartEscapeGuard())


def _t0_signature(mount, params, sensor):
    """Raw planner signature on one sensor frame (like the probe):
    returns (k0, free_straight, n_obstacles)."""
    p = params
    pts = core.transform_lidar_points(sensor, mount)
    coeff = core.estimate_ground_plane(
        pts, p.ground_range, p.ground_cell_size)
    gh = None
    if p.local_ground_enable and coeff is not None:
        misf = core.plane_terrain_misfit(
            pts, coeff, p.ground_range, p.ground_cell_size)
        if misf is None or misf > p.local_ground_planar_tol:
            gnd = core.estimate_local_ground(
                pts, p.local_ground_range, p.local_ground_cell,
                p.local_ground_z_min, p.local_ground_min_support_cells,
                p.local_ground_support_points, p.local_ground_fill_iters)
            if gnd is not None:
                gh = core.local_ground_heights(
                    pts, gnd, p.local_ground_surface_band)
    obs = core.extract_obstacles(
        pts, coeff, p.max_range, p.min_height, p.max_height,
        ground_heights=gh)
    if obs.size == 0 or obs.shape[0] == 0:
        return 0.0, float(p.plan_range_m), 0
    curv, free, scores = core.plan_corridor_arcs(obs, p)
    return (float(curv[int(np.argmax(scores))]),
            float(free[len(curv) // 2]), int(obs.shape[0]))


def _replay(mount, params, world, make_core, frames, offset=None):
    """Open-loop kinematic replay.  ``offset`` (optional callable
    i -> [dx, dy, dz]) injects a pose perturbation (test-only, simulates a
    disturbance the controller cannot see; the controller only ever sees
    sensor cloud + odometry pose)."""
    ctrl = make_core(mount, params)
    pose = [0.0, 0.0, 0.0]
    dist = 0.0
    out = []
    for i in range(frames):
        now = i * _DT
        p = np.asarray(pose, dtype=float)
        if offset is not None:
            p = p + np.asarray(offset(i), dtype=float)
        sensor = fg.to_sensor_frame(fg.world_to_base(world, p), mount)
        cmd = ctrl.process(sensor, now, pose=p, path_distance=dist)
        v, w = float(cmd[0]), float(cmd[1])
        out.append({"i": i, "t": now, "pose": p.copy(), "cmd": (v, w),
                    "dist": dist, "debug": dict(ctrl.last_debug)})
        my = pose[2] + 0.5 * w * _DT
        pose = [pose[0] + v * math.cos(my) * _DT,
                pose[1] + v * math.sin(my) * _DT,
                pose[2] + w * _DT]
        dist += abs(v) * _DT
    return out


def _y_at(frames, t_s):
    return abs(frames[int(round(t_s / _DT))]["pose"][1])


def _baseline_mr(sensor, params, mount):
    """The baseline local-ground-model state (misfit-only trigger, no
    far gate) for one sensor frame: the honest ``mr`` value the latched
    guard-ON core must report (tests 10/11)."""
    pp = params
    pts = core.transform_lidar_points(sensor, mount)
    coeff = core.estimate_ground_plane(
        pts, pp.ground_range, pp.ground_cell_size)
    if coeff is not None:
        misf = core.plane_terrain_misfit(
            pts, coeff, pp.ground_range, pp.ground_cell_size)
        use_local = (misf is None or misf > pp.local_ground_planar_tol)
    else:
        use_local = True
    if not use_local:
        return 0
    gnd = core.estimate_local_ground(
        pts, pp.local_ground_range, pp.local_ground_cell,
        pp.local_ground_z_min, pp.local_ground_min_support_cells,
        pp.local_ground_support_points, pp.local_ground_fill_iters)
    return 1 if gnd is not None else 0


class StartEscapeGroundGateTest(unittest.TestCase):
    def _assert_t0_signature(self, mount, params, label, sensor0):
        """Baseline fixture-vs-log signature (must hold in red and green)."""
        sig = _manifest(label)["log_signature"]
        k0, free_straight, n = _t0_signature(mount, params, sensor0)
        lo, hi = sig["k0_window"]
        self.assertTrue(lo <= k0 <= hi,
                        "%s: k0 %.3f outside %s" % (label, k0,
                                                    sig["k0_window"]))
        flo, fhi = sig["free_straight_window"]
        self.assertTrue(flo <= free_straight <= fhi,
                        "%s: free_straight %.2f outside %s"
                        % (label, free_straight, sig["free_straight_window"]))
        self.assertGreater(n, 0, "%s: no obstacles at t0" % label)
        self.assertLessEqual(n, sig["n_window"][1])
        self.assertGreaterEqual(n, sig["n_window"][0])
        return k0, free_straight, n

    # -- 1 ------------------------------------------------------------
    def test_ground_gate_start_phantom_manifest_01(self):
        """Far-field ground gate fires on the 990014 start phantom wall
        (local model active where the plane path would keep the wall as
        'obstacles') and the escape drift is suppressed."""
        mount, params = _mount(), _params()
        world = fg.make_cloud(_manifest("990014"))
        off = _replay(mount, params, world, _make_core_off, 45)
        self._assert_t0_signature(mount, params, "990014",
                                   fg.to_sensor_frame(
                                       fg.world_to_base(world, [0.0, 0.0, 0.0]),
                                       mount))
        self.assertGreaterEqual(_y_at(off, 3.0), 0.5,
                                "baseline 990014 must escape laterally")
        # -- candidate part (red while the guard is absent) -------------
        on = _replay(mount, params, world, _make_core_on, 45)
        d0 = on[0]["debug"]
        self.assertEqual(d0.get("gg"), 1,
                         "far gate must fire at t0 on the phantom wall")
        self.assertEqual(d0.get("mr"), 1,
                         "local ground model must be active at t0")
        self.assertLess(_y_at(on, 3.0), 0.5 * _y_at(off, 3.0),
                        "guard must suppress the start escape drift")

    # -- 2 ------------------------------------------------------------
    def test_start_gate_no_bilateral_rows_all_manifests(self):
        """While no pose is confirmed (no bilateral rows yet), the start
        gate clamps |k| to the start-gate bound and switches off once the
        conditions fail.  990026 rows sit outside the |y| <= 2.0 band, so
        rowok is 0 there for the whole replay (never a confirmed pose)."""
        mount, params = _mount(), _params()
        for label in _SEEDS:
            world = fg.make_cloud(_manifest(label))
            off = _replay(mount, params, world, _make_core_off, 45)
            self._assert_t0_signature(
                mount, params, label,
                fg.to_sensor_frame(fg.world_to_base(world, [0.0, 0.0, 0.0]),
                                  mount))
            on = _replay(mount, params, world, _make_core_on, 45)
            # t < 0.5 s: corridor still free ahead, nothing confirmed.
            for fr in on[:5]:
                self.assertEqual(fr["debug"].get("sg"), 1,
                                 "%s: start gate must be active at t %.1f"
                                 % (label, fr["t"]))
                self.assertLessEqual(abs(fr["debug"].get("k", 0.0)),
                                     0.1 + 1e-9,
                                     "%s: |k| must be clamped by the gate"
                                     % label)
            self.assertTrue(any(fr["debug"].get("sg", 0) == 0
                                for fr in on[6:]),
                            "%s: gate must switch off once the window "
                            "conditions fail" % label)
            if label == "990026":
                self.assertTrue(all(fr["debug"].get("rowok", 1) == 0
                                    for fr in on),
                                "990026 rows are outside the rowok band; "
                                "rowok must never latch")

    # -- 3 ------------------------------------------------------------
    def test_lost_track_reacquire_confirmed_corridor(self):
        """With a confirmed pose, a >1.0 m lateral odometry deviation for
        3 frames triggers a bounded reverse; removing the deviation inside
        the reacquire window heals the state (rowok + |lat| < 1.0)."""
        mount, params = _mount(), _params()
        label = "990014"
        world = fg.make_cloud(_manifest(label))
        off = _replay(mount, params, world, _make_core_off, 31)
        self._assert_t0_signature(
            mount, params, label,
            fg.to_sensor_frame(fg.world_to_base(world, [0.0, 0.0, 0.0]),
                              mount))
        self.assertNotIn("lost", off[-1]["debug"])
        self.assertNotIn("rowok", off[-1]["debug"])
        self.assertGreaterEqual(_y_at(off, 3.0), 0.5)
        # -- candidate part ---------------------------------------------
        clean = _replay(mount, params, world, _make_core_on, 70)
        rowok_frames = [fr["i"] for fr in clean if fr["debug"].get("rowok") == 1]
        self.assertTrue(rowok_frames,
                        "a confirmed pose must latch (rowok) in the "
                        "corridor rows")
        ic = min(rowok_frames)
        self.assertLess(ic, 30, "confirmation should happen early")
        yaw_c = float(clean[ic]["pose"][2])
        nconf = np.array([-math.sin(yaw_c), math.cos(yaw_c), 0.0])
        f1 = ic + 8
        f2 = f1 + 25

        def offset(i):
            # 7.05 m full offset: both corridor rows (1.55 m off the
            # axis) then sit > 4.5 m from the robot, i.e. clear of the
            # rowok band -- the v2 breakthrough gate (both side sectors
            # clear beyond rowok_dist_max_m) passes only at full offset.
            # A smaller amplitude (the original 1.2 m) leaves a row
            # inside the band and the v2 gate keeps the streak at 0
            # (the true-curve case must not trigger).
            ramp_up = min(1.0, max(0.0, (i - f1 + 1) / 2.0))
            hold = 1.0 if f1 <= i < f2 else 0.0
            ramp_dn = min(1.0, max(0.0, (f2 + 2 - i) / 2.0)) \
                if f2 <= i < f2 + 2 else 0.0
            a = 7.05 * (ramp_up if i < f2 else hold) \
                if i < f2 else 7.05 * ramp_dn
            return a * nconf

        on = _replay(mount, params, world, _make_core_on, 70, offset=offset)
        lost_rev = [fr for fr in on if fr["debug"].get("lost") == 1
                    and fr["debug"].get("ret") == 0]
        self.assertTrue(lost_rev,
                        "lost track must be detected (lost=1, ret=0)")
        for fr in lost_rev:
            self.assertLess(fr["cmd"][0], 0.0,
                            "lost track must reverse (v < 0)")
            self.assertLessEqual(abs(fr["cmd"][0]), 1.2 + 1e-6,
                                 "reverse speed is bounded (1.2 m/s)")
        reacq = [fr for fr in on if fr["i"] > f2
                 and fr["debug"].get("ret") == 1
                 and fr["debug"].get("lost") == 0]
        self.assertTrue(reacq,
                        "the state must heal inside the reacquire window "
                        "(ret=1, lost=0)")
        self.assertNotIn(2, [fr["debug"].get("ret") for fr in on],
                         "terminal halt must not be reached in this "
                         "scenario")

    # -- 4 ------------------------------------------------------------
    def test_fallback_debug_fresh_not_stale(self):
        """On empty (NO_CLOUD) frames the guarded core writes a FRESH
        last_debug (n=0, k=0, v=w=0, free=plan_range, rowok=0, cb=1);
        the unguarded core keeps the previous frame's dict (stale),
        bit-identical to the base behaviour."""
        mount, params = _mount(), _params()
        sensor0 = fg.to_sensor_frame(
            fg.world_to_base(fg.make_cloud(_manifest("990014")),
                             [0.0, 0.0, 0.0]), mount)
        empty = np.zeros((0, 3))
        off = core.ControllerCore(mount, params)
        off.process(sensor0, 0.0, pose=np.array([0.0, 0.0, 0.0]),
                    path_distance=0.0)
        d_off1 = dict(off.last_debug)
        self.assertGreater(d_off1.get("n", 0), 0)
        off.process(empty, 0.05, pose=np.array([0.0, 0.0, 0.0]),
                    path_distance=0.0)
        self.assertEqual(dict(off.last_debug), d_off1,
                         "unguarded fallback must leave the debug dict "
                         "stale (base behaviour)")
        self.assertNotIn("cb", off.last_debug)
        self.assertNotIn("lost", off.last_debug)
        # -- candidate part ---------------------------------------------
        on = _make_core_on(mount, params)
        on.process(sensor0, 0.0, pose=np.array([0.0, 0.0, 0.0]),
                   path_distance=0.0)
        self.assertEqual(on.last_debug.get("cb"), 0,
                         "normal frames carry cb=0")
        on.process(empty, 0.05, pose=np.array([0.0, 0.0, 0.0]),
                   path_distance=0.0)
        d = on.last_debug
        self.assertEqual(d.get("n"), 0)
        self.assertEqual(d.get("k"), 0.0)
        self.assertEqual(d.get("v"), 0.0)
        self.assertEqual(d.get("w"), 0.0)
        self.assertEqual(d.get("free"), round(params.plan_range_m, 2))
        self.assertEqual(d.get("rowok"), 0)
        self.assertEqual(d.get("cb"), 1,
                         "fresh fallback must carry the cb=1 marker")
        self.assertEqual(d.get("lost"), 0)
        self.assertEqual(d.get("ret"), -1)
        for key in ("g", "gs", "lgs"):
            self.assertIn(key, d, "fresh fallback must keep %s" % key)
        self.assertNotIn("L", d,
                         "fresh fallback must not carry side distances")

    # -- 5 ------------------------------------------------------------
    def test_four_startbreak_regressions(self):
        """All seven start-escape runs (4 historical + 3 repro; the 990014
        manifest covers run_34 and repro run_04/06/08, identical seed and
        therefore identical start cloud) replay with the logged start
        signature, and the guard suppresses the lateral escape in every
        one of them."""
        mount, params = _mount(), _params()
        runs = []
        for label in _SEEDS:
            runs.extend(_manifest(label)["runs"])
        self.assertEqual(len(runs), 7,
                         "the fixtures must cover the seven runs "
                         "(4 historical + 3 repro)")
        for label in _SEEDS:
            m = _manifest(label)
            world = fg.make_cloud(m)
            off = _replay(mount, params, world, _make_core_off, 40)
            sig = m["log_signature"]
            k0, free_straight, n = _t0_signature(
                mount, params,
                fg.to_sensor_frame(
                    fg.world_to_base(world, [0.0, 0.0, 0.0]), mount))
            lo, hi = sig["k0_window"]
            self.assertTrue(lo <= k0 <= hi,
                            "%s: k0 %.3f outside %s" % (label, k0,
                                                        sig["k0_window"]))
            flo, fhi = sig["free_straight_window"]
            self.assertTrue(flo <= free_straight <= fhi,
                            "%s: free_straight %.2f" % (label,
                                                        free_straight))
            self.assertEqual(sig["lgs"], 0)
            for key, val in (("L", off[0]["debug"].get("L")),
                             ("R", off[0]["debug"].get("R"))):
                self.assertIsNotNone(val, "%s: missing %s at t0" % (label, key))
                self.assertLessEqual(abs(val - sig["lr_target"]),
                                     sig["lr_tol"],
                                     "%s: %s %.2f vs %.2f"
                                     % (label, key, val, sig["lr_target"]))
            self.assertGreaterEqual(n, sig["n_window"][0])
            self.assertLessEqual(n, sig["n_window"][1])
            self.assertGreaterEqual(_y_at(off, 3.0), 0.5,
                                    "%s: baseline must escape laterally"
                                    % label)
            # -- candidate part (red while the guard is absent) ---------
            on = _replay(mount, params, world, _make_core_on, 40)
            self.assertLess(_y_at(on, 3.0), 0.5 * _y_at(off, 3.0),
                            "%s: guard must suppress the escape" % label)

    # -- 6 (review F1) -----------------------------------------------------
    def test_f1_reverse_rear_budget_aborts_on_blockade(self):
        """Review F1: the lost-track reverse must re-check the rear
        clearance EVERY frame and abort (hold, reacquire window) when the
        gap falls to the stuck-recovery stop envelope (extent + margin);
        a clear rear keeps the bounded reverse.  Unit-level on the
        production state machine (no fixture change needed)."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()

        def make_ctrl(reverse_until=True):
            c = core.ControllerCore(
                mount, params, start_escape_guard=g)
            c._seg_confirmed = (0.0, 0.0, 0.0)
            c._seg_rowok = 0
            c._seg_lost = True
            c._seg_lost_streak = 3
            c._seg_reverse_ok = True
            c._seg_reverse_v = -g.reverse_speed_mps
            c._seg_reverse_until = g.reverse_max_s if reverse_until else None
            c._seg_reacquire_until = None
            c._seg_halt = False
            return c

        def step(c, now, rear_x):
            obstacles = (np.array([[-rear_x, 0.0, 0.5],
                                   [1.0, 0.5, 0.5]])
                         if rear_x else np.array([[1.0, 0.5, 0.5]]))
            return behavior._start_escape_guard_step(
                c, (3.0, 0.0), obstacles, now, (0.0, 0.0), 0.0)

        # baseline: a clear rear keeps the bounded reverse (pre- and
        # post-fix; pins that the fix does not over-block).
        c = make_ctrl()
        cmd, owned = step(c, 0.0, 5.0)
        self.assertTrue(owned)
        self.assertAlmostEqual(cmd[0], -g.reverse_speed_mps)
        self.assertEqual(c._seg_reverse_until, g.reverse_max_s)
        # blocked mid-reverse (gap inside the stop envelope): abort to the
        # reacquire hold instead of ploughing into the obstacle.
        c = make_ctrl()
        cmd, owned = step(c, 0.0, 0.40)
        self.assertTrue(owned)
        self.assertEqual(cmd[0], 0.0,
                         "F1: reverse must abort at a blocked rear")
        self.assertIsNone(c._seg_reverse_until,
                          "F1: the reverse window must be spent on abort")
        self.assertIsNotNone(c._seg_reacquire_until,
                             "F1: abort must hold the reacquire window")
        self.assertEqual(c.last_debug.get("ret"), 0)
        self.assertEqual(c.last_debug.get("lost"), 0)
        # blocked AT trigger: the budget check must hold, never reverse.
        c = core.ControllerCore(mount, params, start_escape_guard=g)
        c._seg_confirmed = (0.0, 0.0, 0.0)
        c._seg_rowok = 0
        c._seg_lost = False
        c._seg_lost_streak = 2  # this frame is the 3rd moving > 1.0 m
        c._seg_reverse_until = None
        c._seg_reacquire_until = None
        c._seg_halt = False
        # the side plant sits 10 m out at 70 deg (L=10.0, R=12.0): clear
        # of the v2 both-sides-clear breakthrough gate, so the blocked
        # rear below is the only thing left to hold the trigger
        obstacles = np.array([[-0.40, 0.0, 0.5], [3.420, 9.397, 0.5]])
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obstacles, 0.0, (0.0, 1.2), 0.0)
        self.assertTrue(owned)
        self.assertFalse(c._seg_reverse_ok,
                        "F1: rear inside the stop envelope must block the "
                        "reverse at trigger")
        self.assertEqual(cmd[0], 0.0,
                         "F1: blocked rear must hold, not reverse")

    # -- 7 (review F2) -----------------------------------------------------
    def test_f2_halt_lifts_on_rowok_reconfirmation(self):
        """Review F2: a halt (reacquire window expired) must NOT be
        permanent — a bilateral-rowok frame inside the lateral band
        re-confirms the corridor (the core re-latches the confirmed pose
        on rowok frames) and lifts the halt; without rowok it holds."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()

        def make_ctrl():
            c = core.ControllerCore(
                mount, params, start_escape_guard=g)
            c._seg_confirmed = (2.0, 0.0, 0.0)  # re-latched by the core
            c._seg_lost = False
            c._seg_lost_streak = 0
            c._seg_reverse_ok = True
            c._seg_reverse_v = -g.reverse_speed_mps
            c._seg_reverse_until = None
            c._seg_reacquire_until = None
            c._seg_halt = True
            return c

        obs = np.array([[1.0, 0.5, 0.5]])
        # baseline: no rowok -> the halt holds (pre- and post-fix).
        c = make_ctrl()
        c._seg_rowok = 0
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (2.0, 0.0), 0.0)
        self.assertTrue(owned)
        self.assertEqual(cmd, (0.0, 0.0))
        self.assertEqual(c.last_debug.get("ret"), 2)
        self.assertTrue(c._seg_halt)
        # rowok frame inside the band: the halt lifts (ret=1) and the
        # frame hands back to the planner (sheep/recovery keep working).
        c = make_ctrl()
        c._seg_rowok = 1
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 0.0, (2.0, 0.0), 0.0)
        self.assertFalse(owned,
                         "F2: a healed frame must not own the command")
        self.assertFalse(c._seg_halt, "F2: the halt must lift on rowok")
        self.assertEqual(cmd, (3.0, 0.0),
                         "F2: the planner command must resume")
        self.assertEqual(c.last_debug.get("ret"), 1)
        self.assertEqual(c.last_debug.get("lost"), 0)
        self.assertEqual(c._seg_reacquire_until, None)



    # -- 8 (48-series fix: start region) -------------------------------
    def test_guard_disarms_after_stable_rowok_confirmation(self):
        """48-series (9375251) fix, flicker-tolerant per deviation 11: the
        bounded lost-track response is a START-REGION response.  A
        corridor tracked stably - rowok present for ``reacquire_window_s``
        in TOTAL (cumulative; the same budget the response uses to wait
        for a reacquire; no fixed meter value) - permanently disarms the
        guard: every later frame is handed back untouched (exactly the
        old behaviour: planner, sheep-wait, stuck recovery).  Before that
        stable confirmation the response must still arm (the start escape
        happens while the rows are only just appearing)."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()
        dt = 0.1

        def make_ctrl():
            c = core.ControllerCore(
                mount, params, start_escape_guard=g)
            c._seg_confirmed = (0.0, 0.0, 0.0)
            c._seg_rowok = 0
            c._seg_lost = False
            c._seg_lost_streak = 0
            return c

        # 10 m side plant at 70 deg (L=10.0, R=12.0): clear of the v2
        # both-sides-clear gate; the rear stays clear -> reverse allowed
        obs = np.array([[3.420, 9.397, 0.5]])
        pose = (0.0, 1.2)  # lateral deviation (lat axis is y for yaw 0)
        # armed: rowok tracked for only 2.9 s (< the stable budget)
        c = make_ctrl()
        for i in range(29):  # t = 0.0 .. 2.8 s, on the line (lat 0)
            c._seg_rowok = 1
            behavior._start_escape_guard_step(
                c, (3.0, 0.0), obs, i * dt, (0.0, 0.0), 0.0)
        self.assertFalse(c._seg_start_done)
        c._seg_rowok = 0  # rows drop as the robot leaves the band
        c._seg_lost_streak = 2  # this frame is the 3rd moving > 1.0 m
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 2.9, pose, 0.0)
        self.assertTrue(owned)
        self.assertFalse(c._seg_start_done,
                        "2.9 s of stable rows is below the 3.0 s budget")
        self.assertLess(cmd[0], 0.0,
                        "the response must arm before the corridor has "
                        "been stably tracked for a full window")
        # disarmed: rowok=1 for the full stable budget
        c = make_ctrl()
        for i in range(31):  # t = 0.0 .. 3.0 s, on the line
            c._seg_rowok = 1
            behavior._start_escape_guard_step(
                c, (3.0, 0.0), obs, i * dt, (0.0, 0.0), 0.0)
        self.assertTrue(c._seg_start_done,
                        "a full window of stable rows must disarm the "
                        "guard")
        # a late deviation (rowok=0, like the 48-series damage runs) must
        # NOT re-arm the response: the frame is handed back untouched.
        c._seg_rowok = 0
        c._seg_lost_streak = 2
        cmd, owned = behavior._start_escape_guard_step(
            c, (3.0, 0.0), obs, 3.1, pose, 0.0)
        self.assertFalse(owned,
                         "the disarmed guard must hand the frame back")
        self.assertEqual(cmd, (3.0, 0.0))
        self.assertFalse(c._seg_lost, "the response must not re-arm")
        self.assertEqual(c.last_debug.get("ret"), -1)

    # -- 9 (48-series fix: time-limited halt, run_20) --------------------
    def test_run20_halt_time_limited_fail_open(self):
        """48-series (9375251) run_20: after the corridor was confirmed
        (rowok=1 at x=8.84/11.96) the robot escaped on a curve, rowok
        dropped to 0 and stayed 0 (free=0.5, blocked) - the guard halt
        (ret=2, pose frozen, v=0) then persisted to the end of the run
        (span 171.6 s, fixture extracted from the real log).  The halt
        must be time-limited: after one more reacquire budget without
        rowok the frame is handed back (fail-open - not a rowok heal),
        so the robot drives again within a few seconds, never
        permanently v=0."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()
        fx = json.loads((_HERE / "start_escape"
                        / "run20_halt_window.json").read_text())
        frames = fx["frames"]
        halt = [fr for fr in frames if fr["ret"] == 2]
        self.assertGreaterEqual(len(halt), 5,
                                "fixture must carry the halt window")
        first_t, last_t = halt[0]["t"], halt[-1]["t"]
        # the 9375251 halt was effectively permanent:
        self.assertGreater(last_t - first_t, 10 * g.reacquire_window_s)
        for fr in halt:
            self.assertEqual(fr["rowok"], 0,
                             "run_20 never saw rows again after the "
                             "escape")
            self.assertAlmostEqual(fr["free"], 0.5, delta=0.05)
            self.assertEqual(fr["lost"], 0)
        # the robot sat at v=0: pose frozen over the whole halt
        self.assertEqual((halt[-1]["x"], halt[-1]["y"], halt[-1]["yaw"]),
                         (halt[0]["x"], halt[0]["y"], halt[0]["yaw"]))
        pre = [fr for fr in frames if fr["ret"] != 2 and fr["rowok"] == 1]
        self.assertTrue(pre,
                        "run_20 confirmed the corridor before the halt")
        # rebuild the state machine as it entered the halt
        c = core.ControllerCore(
            mount, params, start_escape_guard=g)
        c._seg_confirmed = (pre[-1]["x"], pre[-1]["y"], pre[-1]["yaw"])
        c._seg_halt = True
        c._seg_halt_since = first_t
        # drive it at 0.1 s steps from the halt entry, rowok=0 (the
        # fixture value) for the whole window, pose frozen:
        released = None
        dt = 0.1
        for k in range(61):  # first_t .. first_t + 6.0 s
            now = first_t + k * dt
            c._seg_rowok = 0
            cmd, owned = behavior._start_escape_guard_step(
                c, (3.0, 0.0), np.zeros((0, 3)), now,
                (halt[0]["x"], halt[0]["y"]), halt[0]["yaw"])
            if owned:
                self.assertEqual(cmd, (0.0, 0.0))
                self.assertEqual(c.last_debug.get("ret"), 2)
            else:
                released = (now, cmd)
                break
        self.assertIsNotNone(released,
                             "the guard must fail open - the 9375251 "
                             "halt ran to the end of the run")
        t_rel, cmd = released
        self.assertLessEqual(t_rel - first_t,
                             g.reacquire_window_s + dt,
                             "the robot must drive again within a few "
                             "seconds of the halt")
        self.assertEqual(cmd, (3.0, 0.0),
                         "the planner command must resume")
        self.assertEqual(c.last_debug.get("ret"), 1)
        self.assertEqual(c.last_debug.get("lost"), 0)
        self.assertFalse(c._seg_halt)
        self.assertIsNone(c._seg_halt_since)
        self.assertFalse(c._seg_lost)

    # -- 10 (48-series v2 fix: far gate start region) ------------------
    def test_far_gate_start_region_only(self):
        """48-series v2 (74d11f7) fix: the far-field ground gate
        (gg/mr, the ground-model choice) is a START-REGION gate with the
        same condition as the start guard (``_seg_start_done``; no fixed
        meter value, no seed, no new parameter).

        (a) Start region unchanged: on the fresh guard-ON core the far
        gate still fires on the 990014 t0 phantom wall (gg=1, mr=1) and
        the start gate is active (sg=1).

        (b) After start-Done: with ``_seg_start_done`` latched, every
        frame is identical to the guard-OFF/baseline core - at minimum
        the commands, and the debug-key order/behaviour (the same
        shared keys in the same order with the same values; the
        candidate keys are the fixed appended set with
        baseline-equivalent values: gg=0 - the far gate no longer
        authorises the ground model -, mr = the baseline local-model
        state, sg=0 - the start gate is off after the start region -,
        rowok live, lost=0, ret=-1)."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()
        world = fg.make_cloud(_manifest("990014"))
        p0 = np.array([0.0, 0.0, 0.0])
        sensor0 = fg.to_sensor_frame(
            fg.world_to_base(world, [0.0, 0.0, 0.0]), mount)

        # (a) start region: far-gate behaviour at the t0 phantom wall
        # must be unchanged (the 990014 start escape it suppresses).
        c0 = core.ControllerCore(mount, params, start_escape_guard=g)
        c0.process(sensor0, 0.0, pose=p0, path_distance=0.0)
        d0 = c0.last_debug
        self.assertEqual(d0.get("gg"), 1,
                         "start region: the far gate must fire at t0 "
                         "(behaviour unchanged)")
        self.assertEqual(d0.get("mr"), 1,
                         "start region: the local model must be active "
                         "at t0 (behaviour unchanged)")
        self.assertEqual(d0.get("sg"), 1,
                         "start region: the start gate must be active "
                         "at t0 (behaviour unchanged)")

        # (b) after start-Done: identical to guard-OFF/baseline.
        def baseline_mr(sensor):
            """The baseline local-model state (misfit-only trigger, no
            far gate): the honest mr value the latched core must report
            after the start region."""
            pp = params
            pts = core.transform_lidar_points(sensor, mount)
            coeff = core.estimate_ground_plane(
                pts, pp.ground_range, pp.ground_cell_size)
            if coeff is not None:
                misf = core.plane_terrain_misfit(
                    pts, coeff, pp.ground_range, pp.ground_cell_size)
                use_local = (misf is None
                             or misf > pp.local_ground_planar_tol)
            else:
                use_local = True
            if not use_local:
                return 0
            gnd = core.estimate_local_ground(
                pts, pp.local_ground_range, pp.local_ground_cell,
                pp.local_ground_z_min, pp.local_ground_min_support_cells,
                pp.local_ground_support_points, pp.local_ground_fill_iters)
            return 1 if gnd is not None else 0

        cand = {"sg", "rowok", "cb", "gg", "mr", "lost", "ret", "sd"}
        n_frames = 25
        ctrl_off = core.ControllerCore(mount, params)
        ctrl_on = core.ControllerCore(
            mount, params, start_escape_guard=g)
        ctrl_on._seg_start_done = True  # latch preset (deterministic)
        pose = [0.0, 0.0, 0.0]
        dist = 0.0
        for i in range(n_frames):
            now = i * _DT
            p = np.asarray(pose, dtype=float)
            sensor = fg.to_sensor_frame(fg.world_to_base(world, p), mount)
            cmd_off = ctrl_off.process(
                sensor, now, pose=p, path_distance=dist)
            cmd_on = ctrl_on.process(
                sensor, now, pose=p, path_distance=dist)
            self.assertEqual(
                (float(cmd_on[0]), float(cmd_on[1])),
                (float(cmd_off[0]), float(cmd_off[1])),
                "frame %d: commands must be identical to the baseline "
                "after the start region" % i)
            d_off = dict(ctrl_off.last_debug)
            d_on = dict(ctrl_on.last_debug)
            self.assertEqual(set(d_on) - set(d_off), cand,
                             "frame %d: candidate debug keys are the "
                             "fixed appended set (key contract)" % i)
            self.assertEqual([k for k in d_on if k in d_off],
                             list(d_off),
                             "frame %d: shared debug keys keep the "
                             "baseline order" % i)
            for key, val in d_off.items():
                self.assertEqual(d_on[key], val,
                                 "frame %d: shared debug key %r must be "
                                 "baseline-identical" % (i, key))
            self.assertEqual(d_on["gg"], 0,
                             "frame %d: the far gate must not authorise "
                             "the ground model after the start region"
                             % i)
            self.assertEqual(d_on["mr"], baseline_mr(sensor),
                             "frame %d: mr must report the baseline "
                             "local-model state" % i)
            self.assertEqual(d_on["sg"], 0,
                             "frame %d: the start gate must be off "
                             "after the start region" % i)
            self.assertIn(d_on["rowok"], (0, 1),
                          "frame %d: rowok keeps its live value" % i)
            self.assertEqual(d_on["lost"], 0)
            self.assertEqual(d_on["ret"], -1)
            v, w = float(cmd_off[0]), float(cmd_off[1])
            my = pose[2] + 0.5 * w * _DT
            pose = [pose[0] + v * math.cos(my) * _DT,
                    pose[1] + v * math.sin(my) * _DT,
                    pose[2] + w * _DT]
            dist += abs(v) * _DT

    # -- 11 (review F1/F3: natural latch under 10-Hz rowok flicker) --
    def test_natural_latch_10hz_rowok_flicker(self):
        """Review F1/F3 (48-series v2, 990004): at 10 Hz the rowok
        evidence flickers - bursts of 4-5 samples, then a short
        rowok=0 - so the strict 3.0 s UNBROKEN streak never completes
        and the latch never fired on 990004 (all seven log windows show
        guard frames far past 20 m, e.g. 90-107 frames per run).  The
        latch must be flicker-tolerant: the corridor counts as tracked
        once rowok has been present for reacquire_window_s in TOTAL
        (cumulative, no continuity; the same existing budget, no new
        parameter, no meter value, no seed).  Natural path test
        (core.process -> behavior, no preset): a synthetic straight
        corridor whose row returns appear in 5-frame / 2-frame bursts -
        no unbroken run reaches the 3.0 s budget, so the old strict-
        streak rule never latches (this test is red on 5952763).  After
        the natural latch the core is identical to the guard-OFF/
        baseline core (commands, shared debug keys, gg=0, mr = the
        baseline local-model state, sg=0) and the latch is visible in
        the 1-Hz log as sd=1."""
        mount, params = _mount(), _params()
        g = core.StartEscapeGuard()
        n_frames = 90

        def burst_visible(i):
            # 10-Hz flicker stand-in: 5 rowok frames on, 2 off - the
            # 990004 logs show 4-5 sample bursts at the 1-Hz logging.
            return (i % 7) < 5

        def world_frame(i):
            # flat ground + the two corridor rows at |y| = 1.5 m
            # (world x 1.0..31.0, 0.4 m spacing); the row returns are
            # present only in the visible (burst) frames - the 10-Hz
            # flicker of the row evidence.
            pts = []
            for gx in np.arange(-0.5, 31.0, 0.5):
                for gy in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
                    pts.append((gx, gy, 0.0))
            if burst_visible(i):
                for rx in np.arange(1.0, 31.0, 0.4):
                    pts.append((rx, 1.5, 0.4))
                    pts.append((rx, -1.5, 0.4))
            return np.array(pts)

        def max_run(seq):
            best = cur = 0
            for val in seq:
                cur = cur + 1 if val else 0
                best = max(best, cur)
            return best

        world = [world_frame(i) for i in range(n_frames)]

        def replay(make_core):
            ctrl = make_core()
            pose = [0.0, 0.0, 0.0]
            dist = 0.0
            out = []
            for i in range(n_frames):
                now = i * _DT
                p = np.asarray(pose, dtype=float)
                sensor = fg.to_sensor_frame(
                    fg.world_to_base(world[i], p), mount)
                cmd = ctrl.process(sensor, now, pose=p,
                                   path_distance=dist)
                out.append({"i": i, "pose": p.copy(),
                            "cmd": (float(cmd[0]), float(cmd[1])),
                            "debug": dict(ctrl.last_debug),
                            "sensor": sensor, "dist": dist})
                v, w = float(cmd[0]), float(cmd[1])
                my = pose[2] + 0.5 * w * _DT
                pose = [pose[0] + v * math.cos(my) * _DT,
                        pose[1] + v * math.sin(my) * _DT,
                        pose[2] + w * _DT]
                dist += abs(v) * _DT
            return out

        # fixture pin: rowok follows the burst pattern, and no unbroken
        # run reaches the strict 3.0 s budget (what broke the old rule).
        probe = replay(lambda: core.ControllerCore(
            mount, params, start_escape_guard=g))
        expect = [1 if burst_visible(i) else 0
                  for i in range(n_frames)]
        self.assertEqual([fr["debug"].get("rowok") for fr in probe],
                         expect,
                         "fixture: rowok must follow the 5/2 burst "
                         "pattern (10-Hz flicker stand-in)")
        self.assertGreaterEqual(sum(expect), 30,
                                 "fixture: enough rowok evidence for "
                                 "the cumulative budget")
        self.assertLess(max_run(expect) * _DT, g.reacquire_window_s,
                        "fixture: no unbroken rowok run reaches the "
                        "strict-streak budget (the old rule never "
                        "latched on this pattern)")

        # natural path: the latch must happen without any preset
        on = replay(lambda: core.ControllerCore(
            mount, params, start_escape_guard=g))
        first_sd = next((fr["i"] for fr in on
                        if fr["debug"].get("sd") == 1), None)
        self.assertIsNotNone(first_sd,
                            "the natural latch must happen and be "
                            "visible in the 1-Hz log as sd=1 (review "
                            "F1: the strict-streak latch never fired "
                            "on 990004)")
        self.assertGreaterEqual(first_sd, 30,
                                "no early latch: below the cumulative "
                                "budget the guard must stay armed")
        self.assertLess(on[first_sd]["pose"][0], 15.0,
                        "the latch must happen inside the start "
                        "region (it follows from the rowok time "
                        "budget, not from a meter value)")
        for fr in on[:first_sd]:
            self.assertEqual(fr["debug"].get("sd"), 0)
        for fr in on[first_sd:]:
            self.assertEqual(fr["debug"]["sd"], 1,
                             "the latch must be permanent")
        # the guard never owned a frame (no lost-track arcs at all)
        for fr in on:
            self.assertEqual(fr["debug"].get("lost"), 0)
            self.assertEqual(fr["debug"].get("ret"), -1)

        # after the natural latch: identical to the guard-OFF/baseline
        # core replaying the SAME frame sequence.
        cand = {"sg", "rowok", "cb", "gg", "mr", "lost", "ret", "sd"}
        off_ctrl = core.ControllerCore(mount, params)
        for k in range(n_frames):
            fr = on[k]
            cmd_off = off_ctrl.process(
                fr["sensor"], k * _DT, pose=fr["pose"],
                path_distance=fr["dist"])
            if k < first_sd:
                continue
            d_off = dict(off_ctrl.last_debug)
            d_on = fr["debug"]
            self.assertEqual(fr["cmd"], (float(cmd_off[0]),
                                         float(cmd_off[1])),
                             "frame %d: commands must be identical to "
                             "the baseline after the natural latch" % k)
            self.assertEqual(set(d_on) - set(d_off), cand,
                             "frame %d: candidate debug keys are the "
                             "fixed appended set (key contract)" % k)
            self.assertEqual([key for key in d_on if key in d_off],
                             list(d_off),
                             "frame %d: shared debug keys keep the "
                             "baseline order" % k)
            for key, val in d_off.items():
                self.assertEqual(d_on[key], val,
                                 "frame %d: shared debug key %r must "
                                 "be baseline-identical" % (k, key))
            self.assertEqual(d_on["gg"], 0)
            self.assertEqual(d_on["mr"],
                             _baseline_mr(fr["sensor"], params, mount))
            self.assertEqual(d_on["sg"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
