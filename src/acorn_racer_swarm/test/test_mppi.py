#!/usr/bin/env python3
"""Offline unit tests for the vectorized MPPI local planner (mppi_planner.py).

Style follows ``test_core.py``.  Everything runs headless on numpy only:
no Gazebo, no ROS, no network.  The shared offline harness (SkidSim,
windowed centreline progress, command bounds) is the package-local
``offline_compare.py`` (ported read-only from the swarm-scenes work
package; no sibling-worktree imports).

Covered: deterministic seed repeat, reset / warm start, open-space fast
path, API conformance (PlannerLike/PlannerOutput), fallback (0.6 m
corridor), collision-free rollout per returned reason (brute-force true
clearance, full horizon for ``ok``, executed window for
``partial_horizon``), outer-wheel bound over many plans, ``min_valid``
semantics, the 5 required scene simulations (with arc-planner takeover on
fallback), ring-grid soundness vs brute force, exact hash-distance
guarantee, and a light time-budget check.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import mppi_planner as M  # noqa: E402
from offline_api import (  # noqa: E402
    Obstacles,
    PlannerOutput,
    PoseTrailSnapshot,
)
from offline_scenes import build, robot_frame_obstacles  # noqa: E402

# Shared read-only harness (package-local copy of the swarm-scenes
# offline comparison module).
import offline_compare as OC  # noqa: E402


def _corridor(half_width: float, x0=0.5, x1=8.0, step=0.25) -> np.ndarray:
    """Symmetric straight corridor walls at y = +/-half_width (robot frame)."""
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.column_stack([
        np.concatenate((xs, xs)),
        np.concatenate((np.full_like(xs, half_width),
                        -np.full_like(xs, half_width))),
    ])


def _trajectory_clearance(planner: "M.MppiPlanner", ctrl: np.ndarray,
                          obs: np.ndarray) -> np.ndarray:
    """Brute-force TRUE clearance (m) of a (K, 2) control sequence.

    Returns (3, n_steps): base / nose / rear over the rollout, exact L2
    against the obstacle points (the same footprint construction as
    ``plan()``: projected controls, midpoint integration, no t=0 state).
    """
    mp = planner.mp
    v = np.asarray(ctrl[:, 0], dtype=np.float64)
    w = np.asarray(ctrl[:, 1], dtype=np.float64)
    vp, wp = planner._project(v, w)
    ctrl_p = np.stack((vp, wp), axis=1).reshape(1, mp.n_ctrl, 2)
    pos, yaw = planner._rollout(ctrl_p)
    cos_t, sin_t = np.cos(yaw[0]), np.sin(yaw[0])
    bx, by = pos[0, :, 0], pos[0, :, 1]
    pts_x = np.stack((bx, bx + mp.nose_m * cos_t, bx - mp.rear_m * cos_t))
    pts_y = np.stack((by, by + mp.nose_m * sin_t, by - mp.rear_m * sin_t))
    pts = np.stack((pts_x.ravel(), pts_y.ravel()), axis=1)   # (3*S, 2)
    obs = np.asarray(obs, dtype=np.float64)
    d2 = np.full(len(pts), np.inf)
    for i in range(0, obs.shape[0], 64):
        ch = obs[i:i + 64]
        d2 = np.minimum(d2, ((pts[:, None, :] - ch[None, :, :]) ** 2)
                        .sum(axis=2).min(axis=1))
    clr = np.sqrt(d2).reshape(3, -1)
    return clr


def _run_scene(scene_name: str, max_steps: int = 300, dt: float = 0.1,
               n_candidates: int = 480) -> dict:
    """One MPPI-driven scene simulation.

    Fallback semantics: the arc planner takes over -- the command comes
    from ``core.ControllerCore._command_from_obstacles`` (robot-frame
    obstacle points).  Every output is clipped by the shared
    ``CommandBounds`` before integration; slip uses the scene factor.
    Clearance/collision are scored against the scene's obstacle points
    (point robot, obstacle radii subtracted).
    """
    scene = build(scene_name)
    pose = scene.start_pose.copy()
    slip = scene.slip
    bounds = OC.CommandBounds()
    mp = M.MppiParams(n_candidates=n_candidates,
                      n_keep=n_candidates // 2)
    planner = M.MppiPlanner(core.ControllerParams(), mp)
    planner.reset()
    arc = core.ControllerCore(core.LidarMount(), core.ControllerParams())
    trail = [pose.copy()]
    min_clear = float("inf")
    collided = False
    fallbacks = 0
    last_idx = 0
    prog = 0.0
    steps = 0
    for i in range(max_steps):
        t = i * dt
        xy_obs, h = robot_frame_obstacles(scene, pose)
        obs = Obstacles(t, xy_obs, height=h, source="synthetic")
        out = planner.compute(
            t, obs, None, None, pose,
            PoseTrailSnapshot(t, np.asarray(trail)), None)
        if out.fallback:
            fallbacks += 1
            v, w = arc._command_from_obstacles(
                np.asarray(obs.xy, dtype=np.float64), t)
        else:
            v, w = float(out.v), float(out.omega)
        v, w = bounds.clip(v, w)
        yaw = pose[2]
        psi = float(np.clip(slip * w, -0.5, 0.5))
        pose = np.array([
            pose[0] + v * math.cos(yaw + psi) * dt,
            pose[1] + v * math.sin(yaw + psi) * dt,
            math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt)),
        ])
        d2 = ((scene.obstacle_points[:, :2] - pose[:2]) ** 2).sum(axis=1)
        clear = float((np.sqrt(d2) - scene.obstacle_r).min())
        min_clear = min(min_clear, clear)
        if clear < 0.0:
            collided = True
            break
        trail.append(pose.copy())
        prog, last_idx = OC._progress(scene.centerline, scene.arc_s,
                                      pose[:2], last_idx)
        steps = i + 1
    return {
        "scene": scene_name,
        "steps": steps,
        "progress_m": prog,
        "min_clear": min_clear,
        "collided": collided,
        "fallbacks": fallbacks,
        "final_pose": pose,
    }


class MppiUnitTests(unittest.TestCase):
    def setUp(self):
        self.p = core.ControllerParams()
        self.mp = M.MppiParams()
        self.margin = self.p.path_half_width      # 0.32 m body half-width
        self.exec_steps = max(1, int(round(0.1 / self.mp.dt_s))) + 1

    # -- determinism / reset / warm start --------------------------------
    def test_deterministic_seed_repeat(self):
        scene = build("s_curve")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        res_a = M.MppiPlanner(self.p, self.mp).plan(obs)
        res_b = M.MppiPlanner(self.p, M.MppiParams()).plan(obs)
        self.assertEqual(res_a["reason"], res_b["reason"])
        self.assertEqual(res_a["fallback"], res_b["fallback"])
        self.assertTrue(np.isclose(res_a["v"], res_b["v"], rtol=0, atol=1e-12))
        self.assertTrue(np.isclose(res_a["omega"], res_b["omega"],
                                   rtol=0, atol=1e-12))
        if res_a["solution"] is not None:
            self.assertTrue(np.array_equal(res_a["solution"],
                                           res_b["solution"]))

    def test_reset_and_warm_start(self):
        obs = _corridor(1.2)                      # wide corridor: many valid
        mp = M.MppiParams(n_candidates=10, n_keep=2, arc_kappas=(0.0,))
        pl = M.MppiPlanner(self.p, mp)
        pl.reset()
        r1 = pl.plan(obs)
        self.assertFalse(r1["fallback"])
        self.assertEqual(r1["diag"]["n_warm"], 0)
        r2 = pl.plan(obs)
        # The two guaranteed-valid straight arcs carry a full warm population.
        self.assertEqual(r2["diag"]["n_warm"], mp.n_keep)
        self.assertFalse(r2["fallback"])
        pl.reset()
        r3 = pl.plan(obs)
        self.assertEqual(r3["diag"]["n_warm"], 0)
        # A reset planner reproduces the first scan exactly (same seed,
        # same input, same deterministic slots).
        self.assertEqual(r3["reason"], r1["reason"])
        self.assertTrue(np.array_equal(r3["solution"], r1["solution"]))

    # -- open space / API conformance ------------------------------------
    def test_open_space_fast_path(self):
        pl = M.MppiPlanner(self.p, self.mp)
        res = pl.plan(np.empty((0, 2)))
        self.assertEqual(res["reason"], "open")
        self.assertEqual(res["v"], self.mp.v_max)
        self.assertEqual(res["omega"], 0.0)
        self.assertFalse(res["fallback"])

    def test_compute_api_conformance(self):
        scene = build("s_curve")
        obs, h = robot_frame_obstacles(scene, scene.start_pose)
        ob = Obstacles(0.0, obs, height=h, source="synthetic")
        pl = M.MppiPlanner(self.p, self.mp)
        out = pl.compute(0.0, ob, None, None, scene.start_pose,
                         PoseTrailSnapshot(0.0, np.array([[0.0, 0.0, 0.0]])),
                         None)
        self.assertIsInstance(out, PlannerOutput)
        for attr in ("stamp", "v", "omega", "source", "valid", "cost",
                     "runtime_ms", "fallback", "debug"):
            self.assertTrue(hasattr(out, attr))
        self.assertEqual(out.source, "mppi")
        self.assertEqual(out.valid, not out.fallback)
        self.assertIn("reason", out.debug)
        self.assertIn("n_valid", out.debug)
        self.assertGreater(out.runtime_ms, 0.0)
        # Fallback path: 0.6 m corridor is narrower than the body margin.
        pl2 = M.MppiPlanner(self.p, self.mp)
        out2 = pl2.compute(0.0, Obstacles(0.0, _corridor(0.30)), None, None,
                           np.array([0.0, 0.0, 0.0]), None, None)
        self.assertTrue(out2.fallback)
        self.assertFalse(out2.valid)
        self.assertEqual(out2.v, 0.0)
        self.assertEqual(out2.omega, 0.0)
        self.assertEqual(out2.debug["reason"], "no_valid")
        self.assertIsNone(out2.cost)   # inf cost maps to None

    # -- collision-free rollout per returned reason -----------------------
    def test_narrow_corridor_fallback_no_valid(self):
        # 0.6 m corridor: no point can hold >= body margin (0.32 m) from
        # both walls -> every candidate invalid -> fallback, zero command.
        obs = _corridor(0.30)
        res = M.MppiPlanner(self.p, self.mp).plan(obs)
        self.assertTrue(res["fallback"])
        self.assertEqual(res["reason"], "no_valid")
        self.assertEqual(res["diag"]["n_valid"], 0)
        self.assertEqual(res["v"], 0.0)
        self.assertEqual(res["omega"], 0.0)
        self.assertIsNone(res["solution"])

    def test_straight_corridor_ok_reason_full_horizon_clear(self):
        # 0.8 m corridor, robot centred: the straight arc of the
        # deterministic sweep is body-clear end to end -> reason "ok", and
        # the returned solution must be truly clear over the FULL horizon.
        obs = _corridor(0.40)
        res = M.MppiPlanner(self.p, self.mp).plan(obs)
        self.assertFalse(res["fallback"])
        self.assertEqual(res["reason"], "ok")
        self.assertGreaterEqual(res["diag"]["n_valid"], 1)
        clr = _trajectory_clearance(M.MppiPlanner(self.p, self.mp),
                                    res["solution"], obs)
        self.assertGreaterEqual(clr.min(), self.margin - 1e-9)

    def test_yawed_entry_window_guarantee(self):
        # s_curve start: yawed ~36 deg across the corridor, the nose sits
        # inside the body margin in the CURRENT pose.  The executed window
        # must be hard-clear whatever reason is returned; the full horizon
        # additionally whenever reason is "ok".
        scene = build("s_curve")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        pl = M.MppiPlanner(self.p, self.mp)
        res = pl.plan(obs)
        self.assertFalse(res["fallback"])
        self.assertIn(res["reason"], ("ok", "partial_horizon"))
        self.assertIsNotNone(res["solution"])
        clr = _trajectory_clearance(pl, res["solution"], obs)
        self.assertGreaterEqual(clr[:, :self.exec_steps].min(),
                                self.margin - 1e-9)
        if res["reason"] == "ok":
            self.assertGreaterEqual(clr.min(), self.margin - 1e-9)

    # -- command bounds ---------------------------------------------------
    def test_outer_wheel_bound_over_many_plans(self):
        scene = build("straight_0p8")
        pose = scene.start_pose.copy()
        slip = scene.slip
        pl = M.MppiPlanner(self.p, self.mp)
        p, mp = self.p, self.mp
        k_outer = p.k_outer_wheel
        n_checked = 0
        fallbacks = 0
        for i in range(120):
            obs, _ = robot_frame_obstacles(scene, pose)
            out = pl.compute(float(i * 0.1),
                              Obstacles(float(i * 0.1), obs), None, None,
                              pose, None, None)
            v, w = float(out.v), float(out.omega)
            self.assertTrue(math.isfinite(v) and math.isfinite(w))
            self.assertLessEqual(abs(w), mp.omega_max + 1e-9)
            cap = mp.v_max - k_outer * abs(w)
            self.assertLessEqual(v, cap + 1e-6)
            self.assertGreaterEqual(v, -cap - 1e-6)
            n_checked += 1
            if out.fallback:
                fallbacks += 1
            yaw = pose[2]
            psi = float(np.clip(slip * w, -0.5, 0.5))
            pose = np.array([
                pose[0] + v * math.cos(yaw + psi) * 0.1,
                pose[1] + v * math.sin(yaw + psi) * 0.1,
                math.atan2(math.sin(yaw + w * 0.1), math.cos(yaw + w * 0.1)),
            ])
        self.assertEqual(n_checked, 120)
        self.assertEqual(fallbacks, 0)
        prog, _ = OC._progress(scene.centerline, scene.arc_s, pose[:2], 0)
        self.assertGreater(prog, 25.0)

    # -- min_valid semantics ----------------------------------------------
    def test_min_valid_semantics(self):
        # At the yawed s_curve entry the full-horizon tier has zero
        # survivors; the executed-window tier provides exactly k >= 1.
        # Default min_valid = 1: one window-valid candidate is the safety
        # condition -> no fallback.  min_valid is a gate on BOTH tiers:
        # raising it past the survivor count must fall back with
        # "too_few_valid" (zero command, population kept alive).
        scene = build("s_curve")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        res_a = M.MppiPlanner(self.p, self.mp).plan(obs)
        self.assertFalse(res_a["fallback"])
        k = res_a["diag"]["n_valid"]
        self.assertGreaterEqual(k, 1)
        mp2 = M.MppiParams(min_valid=k + 1)
        res_b = M.MppiPlanner(self.p, mp2).plan(obs)
        self.assertTrue(res_b["fallback"])
        self.assertEqual(res_b["reason"], "too_few_valid")
        self.assertEqual(res_b["diag"]["n_valid"], k)
        self.assertEqual(res_b["v"], 0.0)
        self.assertEqual(res_b["omega"], 0.0)

    # -- distance-field invariants ----------------------------------------
    def _grid_invariant_check(self, tag, obs, seed):
        p, mp = self.p, self.mp
        ring = M.build_exact_grid(obs, mp.map_x0, mp.map_x1, mp.map_y_lim,
                                  mp.ring_cell_m, self.margin)
        rng = np.random.default_rng(seed)
        nx = int(math.ceil((mp.map_x1 - mp.map_x0) / mp.ring_cell_m)) + 1
        ny = int(math.ceil(2 * mp.map_y_lim / mp.ring_cell_m)) + 1
        X = rng.uniform(mp.map_x0, mp.map_x0 + (nx - 1) * mp.ring_cell_m,
                        size=4000)
        Y = rng.uniform(-mp.map_y_lim, mp.map_y_lim, size=4000)
        # Boundary-grid stress: every 0.2 m grid line (cell corners/edges).
        gx = np.arange(mp.map_x0, mp.map_x1 + 1e-9, 0.2)
        gy = np.arange(-mp.map_y_lim, mp.map_y_lim + 1e-9, 0.2)
        Gx, Gy = np.meshgrid(gx, gy)
        X = np.concatenate((X, Gx.ravel()))
        Y = np.concatenate((Y, Gy.ravel()))
        reads = M.query_exact_grid(ring, X, Y)
        band = math.sqrt(2.0) * mp.ring_cell_m
        false_acc = 0
        overband = 0.0
        for c0 in range(0, X.shape[0], 2000):
            c = slice(c0, c0 + 2000)
            d = np.hypot(X[c, None] - obs[None, :, 0],
                         Y[c, None] - obs[None, :, 1]).min(axis=1)
            acc = reads[c] >= self.margin
            if acc.any():
                false_acc += int(((d[acc] < self.margin - 1e-9)).sum())
            rej = d < self.margin
            if rej.any():
                overband = max(overband, float(
                    (reads[c][rej] - (self.margin + band + 1e-9)).max()))
        self.assertEqual(false_acc, 0, tag)
        self.assertLessEqual(overband, 1e-9, tag)

    def test_ring_grid_soundness_vs_brute_force(self):
        rng = np.random.default_rng(7)
        obs_sparse = np.column_stack(
            (rng.uniform(self.mp.map_x0, self.mp.map_x1, 96),
             rng.uniform(-self.mp.map_y_lim, self.mp.map_y_lim, 96)))
        obs_dense = np.column_stack(
            (rng.uniform(self.mp.map_x0, self.mp.map_x1, 400),
             rng.uniform(-self.mp.map_y_lim, self.mp.map_y_lim, 400)))
        xs = np.arange(self.mp.map_x0 + 0.2, self.mp.map_x1, 0.25)
        obs_walls = np.array(
            [[x, y] for x in xs for y in (-1.0, 0.0, 1.0)
             if np.random.default_rng(11).random() < 0.7])
        self._grid_invariant_check("sparse", obs_sparse, 101)
        self._grid_invariant_check("dense", obs_dense, 102)
        self._grid_invariant_check("walls", obs_walls, 103)

    def test_exact_hash_distance(self):
        mp = self.mp
        rng = np.random.default_rng(21)
        low, high = np.array([-1.0, -2.0]), np.array([5.0, 2.0])
        q = rng.uniform(low, high, size=(2500, 2))
        obs = rng.uniform(low, high, size=(350, 2))
        d2 = M._min_dist2_grid(q[:, 0], q[:, 1], obs[:, 0], obs[:, 1],
                               mp.exact_bin_m)
        d_res = np.sqrt(d2)
        d_true = np.hypot(q[:, 0, None] - obs[None, :, 0],
                          q[:, 1, None] - obs[None, :, 1]).min(axis=1)
        near = d_true < mp.exact_bin_m
        self.assertGreater(int(near.sum()), 0)
        self.assertGreater(int((~near).sum()), 0)
        # Near regime (< bin size): the result is the exact minimum.
        self.assertLessEqual(np.abs(d_res[near] - d_true[near]).max(), 1e-9)
        # Far regime: lower bound (decision-relevant side).
        self.assertLessEqual((d_true[~near] - d_res[~near]).max(), 1e-9)
        # Decision equivalence at the body margin: indistinguishable from
        # the fully exact minimum test.
        self.assertTrue(np.array_equal(
            d_res >= self.margin - 1e-9, d_true >= self.margin - 1e-9))

    # -- time budget (light, host-independent upper bound) -----------------
    def test_time_budget_light(self):
        scene = build("s_curve")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        res = M.MppiPlanner(self.p, self.mp).plan(obs)
        self.assertGreater(res["diag"]["elapsed_ms"], 0.0)
        self.assertLess(res["diag"]["elapsed_ms"], 200.0)


class MppiSceneSimTests(unittest.TestCase):
    """The 5 required shared-scene simulations (fallback -> arc takeover)."""

    def test_scene_s_curve(self):
        r = _run_scene("s_curve")
        self.assertFalse(r["collided"])
        self.assertGreater(r["progress_m"], 5.0)

    def test_scene_straight_0p8(self):
        r = _run_scene("straight_0p8")
        self.assertFalse(r["collided"])
        self.assertLessEqual(r["steps"], 300)
        self.assertGreater(r["progress_m"], 15.0)

    def test_scene_staggered_bales(self):
        r = _run_scene("staggered_bales")
        self.assertFalse(r["collided"])
        self.assertGreater(r["progress_m"], 10.0)

    def test_scene_row_gap_left(self):
        r = _run_scene("row_gap_left")
        self.assertFalse(r["collided"])
        self.assertGreater(r["progress_m"], 10.0)

    def test_scene_drift_slip(self):
        r = _run_scene("drift_slip")
        self.assertFalse(r["collided"])
        self.assertGreater(r["progress_m"], 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
