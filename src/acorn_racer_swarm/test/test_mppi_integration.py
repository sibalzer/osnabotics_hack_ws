#!/usr/bin/env python3
"""MPPI integration tests: planner switch + safety invariants (offline).

Three layers, all headless numpy (no Gazebo, no ROS, no network):

1. ``PlannerSwitchTests`` -- the swappable planner lives in
   ``core.ControllerCore(planner_name=...)`` (default ``"arc"`` = the
   shipped
   curvature-arc planner; ``"mppi"`` = the ported MPPI planner).  Unknown
   names raise ``ValueError`` at construction; ``reset()`` clears the MPPI
   trace hooks and the planner's own warm-start state; in arc mode the
   hooks stay inert (``None`` / 0).

2. ``RealCaptureMppiTests`` -- the four real captures (2564 lidar frames,
   same loader/discovery as the characterization tools) replayed through a
   fresh ``ControllerCore(planner_name="mppi")`` with the LIVE node params
   (the scripts/racer.py ``declare_parameter`` defaults, AST-extracted).
   Per-frame invariants:

   * every issued command respects the outer-wheel bound
     ``|w| <= max_turn_rate`` and ``|v| <= max_speed - k_outer_wheel*|w|``;
   * the ``last_mppi`` trace hook exists on every cloud frame with the
     documented keys;
   * SHEEP_WAIT frames issue exactly ``(0.0, 0.0)``;
   * DRIVE pass-through frames (planner_open / planner_stop /
     planner_drive / hold_cancel) issue the RAW planner command
     bit-exact: the MPPI first segment when MPPI issued, else the arc
     planner's raw output (reproduced with the frame's pre prev_kappa);
   * every MPPI-issued trajectory keeps the brute-force TRUE clearance
     (base/nose/rear, exact L2) >= ``path_half_width`` over the full
     horizon for ``ok`` and over the executed window (one lidar period +
     one rollout step) for ``partial_horizon``;
   * the whole replay is bit-exact deterministic (second fresh replay);
   * the per-cloud planner p95 stays below 60 ms (the full report is
     ``benchmark_mppi_runtime.py``).

3. ``SyntheticSceneMppiTests`` -- the synthetic corridor scenes driven
   through the FULL ``core.process()`` pipeline (synthetic sensor cloud
   + ground model + MPPI planner + behaviour layer + skid-steer
   integrator with the production command bounds): progress per scene,
   no collisions, the tight hairpin 180-degree turn cleared, and the
   dead end recovered (REVERSE regime + a negative-speed frame).

Shared read-only pieces: the offline harness (``offline_compare.py``)
and the characterization tools (capture loader/discovery from v1,
snapshot/perception mirror/scratch planner and the live node-config AST
extractor from v2).  No sibling-worktree imports.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
import unittest
from pathlib import Path

# Determinism: single-threaded BLAS.  Must be set before numpy loads (the
# characterization tools make the same contract).
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _k in _THREAD_ENV:
    os.environ.setdefault(_k, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import mppi_planner as M  # noqa: E402

from offline_api import Obstacles  # noqa: E402
import offline_compare as OC  # noqa: E402
from offline_scenes import build, robot_frame_obstacles  # noqa: E402

# The characterization tools (v2 loads v1 itself; the pinned d3aeda6
# harness is materialised once and cached in sys.modules).
_CHAR_DIR = REPO / "test" / "characterization"


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_V2 = _load_char("acorn_mppi_int_v2",
                 _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER

# MPPI trace hook contract (core.ControllerCore.last_mppi, one dict per
# cloud frame in mppi mode; None in arc mode).
MPII_HOOK_KEYS = frozenset({
    "issued", "reason", "fallback", "n_valid", "min_dist",
    "elapsed_ms", "degraded", "solution",
})
KNOWN_REASONS = frozenset({
    "open", "ok", "partial_horizon", "no_valid", "too_few_valid",
})
# Executed window: one 10 Hz lidar period + one rollout step of margin
# (the planner's tier-2 guarantee window; mirrors plan()'s exec_steps).
EXEC_STEPS = max(1, int(round(0.1 / M.MppiParams().dt_s))) + 1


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


def _live_config():
    """(mount, params) exactly as the node declares them (live AST)."""
    return _V2._extract_live_config(core)


def _odom_step(odom, last_odom):
    """The node's literal path_distance rule (shared with the v1 replay)."""
    if np.isfinite(odom).all():
        if last_odom is not None:
            step = math.hypot(odom[0] - last_odom[0],
                              odom[1] - last_odom[1])
            if step < 1.0:
                return step, (float(odom[0]), float(odom[1]))
        return 0.0, (float(odom[0]), float(odom[1]))
    return 0.0, last_odom


def _replay_commands(mount, params, cdir):
    """Plain (v, w) stream of one fresh mppi core over all captures.

    The two-replay determinism check needs each replay to be a pure
    function of (captures, seed): the planner's 40 ms wall-clock time
    budget is its only load-dependent path (three consecutive slow plans
    shrink the sample population, see MPII_PORT_PLAN.md "Known risks"),
    so it is pinned off for these replays.
    """
    ctrl = core.ControllerCore(mount, params, planner_name="mppi")
    ctrl._mppi_planner.mp.time_budget_ms = float("inf")
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    commands: list[tuple[float, float]] = []
    for name in _CAPTURE_ORDER:
        frames = _CAPTURE_LOADER.load_capture(cdir / name)
        for fr in frames:
            inc, last_odom = _odom_step(fr["odom"], last_odom)
            path_distance += inc
            if np.isfinite(fr["odom"]).all():
                pose = fr["odom"]
            v, w = ctrl.process(fr["xyz"], float(fr["t"]),
                                 pose=pose, path_distance=path_distance)
            commands.append((float(v), float(w)))
    return commands


def _replay_checked(mount, params, cdir, say=print):
    """One fresh mppi core over all captures, with the per-frame asserts.

    Returns ``(stats, errors)``; ``errors`` is a dict of per-category
    violation lists (empty = green).
    """
    p = params
    ctrl = core.ControllerCore(mount, params, planner_name="mppi")
    planner = ctrl._mppi_planner
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    errors = {
        "bounds": [],
        "hook": [],
        "sheep": [],
        "passthrough": [],
        "clearance": [],
    }
    stats = {
        "n_frames": 0, "n_cloud": 0, "n_issued": 0, "n_fallback": 0,
        "n_open": 0, "n_sheep": 0, "n_drive": 0, "n_no_cloud": 0,
        "elapsed_ms": [], "per_capture": {},
    }
    for name in _CAPTURE_ORDER:
        t_start = time.perf_counter()
        frames = _CAPTURE_LOADER.load_capture(cdir / name)
        stats["per_capture"][name] = len(frames)
        for fr in frames:
            inc, last_odom = _odom_step(fr["odom"], last_odom)
            path_distance += inc
            if np.isfinite(fr["odom"]).all():
                pose = fr["odom"]
            t = float(fr["t"])
            pre = _V2._snapshot(ctrl)
            v, w = ctrl.process(fr["xyz"], t, pose=pose,
                                path_distance=path_distance)
            v, w = float(v), float(w)
            stats["n_frames"] += 1

            # (1) command bounds -- every issued frame, any regime.
            if abs(w) > p.max_turn_rate + 1e-6 or \
                    abs(v) > p.max_speed - p.k_outer_wheel * abs(w) + 1e-6:
                errors["bounds"].append(
                    "%s t=%.3f: (v, w) = (%r, %r) violates the outer-wheel "
                    "bound" % (name, t, v, w))
                continue

            bp = ctrl.last_behavior_path
            lm = ctrl.last_mppi
            if bp is None:
                # NO_CLOUD frame: _fallback() issued, no planner ran.
                stats["n_no_cloud"] += 1
                continue
            stats["n_cloud"] += 1
            if lm is None or not isinstance(lm, dict) \
                    or set(lm) != MPII_HOOK_KEYS:
                errors["hook"].append(
                    "%s t=%.3f: last_mppi hook missing or malformed: %r"
                    % (name, t, lm))
                continue
            if lm["reason"] not in KNOWN_REASONS:
                errors["hook"].append(
                    "%s t=%.3f: unknown MPPI reason %r" % (name, t,
                                                           lm["reason"]))
                continue
            stats["elapsed_ms"].append(lm["elapsed_ms"])
            if lm["reason"] == "open":
                stats["n_open"] += 1
            elif lm["issued"]:
                stats["n_issued"] += 1
            elif lm["fallback"]:
                stats["n_fallback"] += 1
            else:
                errors["hook"].append(
                    "%s t=%.3f: hook says neither issued, fallback nor "
                    "open: %r" % (name, t, lm))
                continue

            entry, issuing = bp
            if entry == "SHEEP_WAIT":
                # (2) the sheep gate always wins: exactly (0.0, 0.0).
                stats["n_sheep"] += 1
                if v != 0.0 or w != 0.0:
                    errors["sheep"].append(
                        "%s t=%.3f: SHEEP_WAIT issued (%r, %r), not "
                        "(0.0, 0.0)" % (name, t, v, w))
                continue
            if entry == "DRIVE" and issuing in (
                    "planner_open", "planner_stop", "planner_drive",
                    "hold_cancel"):
                # (3) the behaviour layer passes the RAW planner command
                # through bit-exact.
                stats["n_drive"] += 1
                if lm["issued"]:
                    sol = np.asarray(lm["solution"], dtype=np.float64)
                    rv, rw = float(sol[0, 0]), float(sol[0, 1])
                else:
                    (rv, rw), _scratch = _V2._scratch_planner(
                        core, ctrl, pre["prev_kappa"],
                        _V2._perception_mirror(core, ctrl, fr["xyz"],
                                                pre)["obstacles"], t)
                if v.hex() != rv.hex() or w.hex() != rw.hex():
                    errors["passthrough"].append(
                        "%s t=%.3f: DRIVE/%s issued (%r, %r) != raw (%r, "
                        "%r)" % (name, t, issuing, v, w, rv, rw))
                continue

            # (4) MPPI-issued frames: brute-force TRUE clearance of the
            # executed trajectory (the hard body margin guarantee).
            if lm["issued"]:
                sol = np.asarray(lm["solution"], dtype=np.float64)
                obstacles = _V2._perception_mirror(
                    core, ctrl, fr["xyz"], pre)["obstacles"]
                clr = _trajectory_clearance(planner, sol, obstacles)
                margin = p.path_half_width - 1e-9
                if lm["reason"] == "ok":
                    min_clr = float(clr.min())
                    if min_clr < margin:
                        errors["clearance"].append(
                            "%s t=%.3f: full-horizon clearance %.4f m < "
                            "path_half_width %.4f m"
                            % (name, t, min_clr, p.path_half_width))
                elif lm["reason"] == "partial_horizon":
                    min_clr = float(clr[:, :EXEC_STEPS].min())
                    if min_clr < margin:
                        errors["clearance"].append(
                            "%s t=%.3f: executed-window clearance %.4f m < "
                            "path_half_width %.4f m"
                            % (name, t, min_clr, p.path_half_width))
        say("  %-18s %4d frames  %.1f s"
            % (name, len(frames), time.perf_counter() - t_start),
            flush=True)
    return stats, errors


class MppiCoreAdapter:
    """The full ``core.ControllerCore(planner_name="mppi")`` as a scene step.

    Feeds the core the same synthetic sensor cloud the arc baseline
    adapter builds (flat-ground returns + obstacle points at their
    heights, sensor frame) and reads back the behaviour-layer command
    -- i.e. MPPI planner + ground model + sheep/recovery layer, exactly
    the production pipeline.
    """

    def __init__(self, mount, params):
        self.mount = mount
        self.params = params
        self.core = core.ControllerCore(mount, params, planner_name="mppi")
        self._helper = OC.CoreArcAdapter(core_mod=core, mount=mount,
                                         params=params)
        self._dist = 0.0
        self._last_pose = None

    def reset(self):
        self.core.reset()
        self._dist = 0.0
        self._last_pose = None

    def compute(self, stamp, obstacles, pose):
        pose = np.asarray(pose, dtype=np.float64)
        if self._last_pose is not None:
            self._dist += float(np.linalg.norm(pose[:2]
                                               - self._last_pose[:2]))
        self._last_pose = pose.copy()
        cloud = self._helper._synthetic_cloud(obstacles)
        v, w = self.core.process(cloud, float(stamp), pose=pose,
                                 path_distance=self._dist)
        return float(v), float(w)


def _run_scene(scene_name: str, max_steps: int = 400, dt: float = 0.1) -> dict:
    """One MPPI-core scene simulation (skid-steer + production bounds).

    Mirrors the offline_compare.simulate() scoring (windowed centreline
    progress, collision events, command-bounds clipping) and additionally
    records the per-frame issued commands, behaviour regimes and MPPI
    hook reasons.
    """
    mount, params = _live_config()
    scene = build(scene_name)
    adapter = MppiCoreAdapter(mount, params)
    adapter.reset()
    sim = OC.SkidSim(scene.start_pose, scene.slip)
    bounds = OC.CommandBounds(max_speed=params.max_speed,
                              max_turn_rate=params.max_turn_rate)
    obs_w = scene.obstacle_points
    obs_r = scene.obstacle_r
    goal = scene.goal
    cl = scene.centerline
    arcs = scene.arc_s
    last_idx = 0
    prog = 0.0
    min_clear = float("inf")
    prev_clear = float("inf")
    collided = 0
    cmds: list[tuple[float, float]] = []
    regimes: list = []
    reasons: list = []
    i = 0
    for i in range(1, max_steps + 1):
        t = (i - 1) * dt
        xy_obs, h = robot_frame_obstacles(scene, sim.pose)
        obstacles = Obstacles(t, xy_obs, height=h, source="synthetic")
        v, w = adapter.compute(t, obstacles, sim.pose)
        v, w = bounds.clip(v, w)
        sim.step(v, w, dt)

        d2 = ((obs_w[:, :2] - sim.pose[:2]) ** 2).sum(axis=1)
        clear = float((np.sqrt(d2) - obs_r).min())
        min_clear = min(min_clear, clear)
        if clear < 0.0 and prev_clear >= 0.0:
            collided += 1
            break
        prev_clear = clear
        prog, last_idx = OC._progress(cl, arcs, sim.pose[:2], last_idx)

        cmds.append((v, w))
        regimes.append(adapter.core.last_behavior_path)
        lm = adapter.core.last_mppi
        reasons.append(lm["reason"] if isinstance(lm, dict) else None)
        if float(np.linalg.norm(sim.pose[:2] - goal)) <= 0.5:
            break
    return {
        "scene": scene_name, "steps": i, "progress": prog,
        "min_clear": min_clear, "collisions": collided, "cmds": cmds,
        "regimes": regimes, "reasons": reasons,
        "reached_goal": float(np.linalg.norm(sim.pose[:2] - goal)) <= 0.5,
    }


class PlannerSwitchTests(unittest.TestCase):
    """The planner selection: ControllerCore(planner_name=...), validated."""

    def setUp(self):
        self.mount, self.params = _live_config()

    def _cloud(self, t):
        adapter = OC.CoreArcAdapter(core_mod=core, mount=self.mount,
                                    params=self.params)
        wall = np.column_stack((np.linspace(1.0, 8.0, 120),
                                np.full(120, 0.4)))
        return adapter._synthetic_cloud(Obstacles(t, wall))

    def test_default_is_arc(self):
        c = core.ControllerCore(self.mount, self.params)
        self.assertEqual(getattr(c, "planner_name", None), "arc")

    def test_mppi_selection(self):
        c = core.ControllerCore(self.mount, self.params, planner_name="mppi")
        self.assertEqual(c.planner_name, "mppi")
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)
        self.assertIsNotNone(c._mppi_planner)

    def test_unknown_planner_rejected(self):
        with self.assertRaises(ValueError):
            core.ControllerCore(self.mount, self.params, planner_name="bogus")

    def test_reset_clears_mppi_hooks(self):
        c = core.ControllerCore(self.mount, self.params, planner_name="mppi")
        for i in range(3):
            c.process(self._cloud(i * 0.1), i * 0.1)
        c.last_mppi = {"issued": True}
        c._mppi_fallbacks = 3
        c.reset()
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)
        self.assertIsNone(c._mppi_planner._pop)

    def test_arc_mode_hooks_stay_inert(self):
        c = core.ControllerCore(self.mount, self.params)
        for i in range(3):
            c.process(self._cloud(i * 0.1), i * 0.1)
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)


class RealCaptureMppiTests(unittest.TestCase):
    """Planner ON: the four real captures through the full pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.mount, cls.params = _live_config()
        cls.cdir = _V2._V1.find_captures_dir()
        cls.commands = _replay_commands(cls.mount, cls.params, cls.cdir)
        print("checked replay (mppi) over %s" % cls.cdir, flush=True)
        cls.stats, cls.errors = _replay_checked(cls.mount, cls.params,
                                                 cls.cdir)

    def test_frame_count_matches_captures(self):
        self.assertEqual(
            self.stats["n_frames"],
            sum(self.stats["per_capture"].values()))
        self.assertEqual(set(self.stats["per_capture"]),
                         set(_CAPTURE_ORDER))

    def test_command_bounds_every_frame(self):
        self.assertEqual(self.errors["bounds"], [])

    def test_mppi_hook_shape(self):
        self.assertEqual(self.errors["hook"], [])
        self.assertGreater(self.stats["n_cloud"], 0)
        # every cloud frame is exactly one of issued / fallback / open
        self.assertEqual(self.stats["n_cloud"],
                         self.stats["n_issued"]
                         + self.stats["n_fallback"]
                         + self.stats["n_open"])

    def test_mppi_actually_plans(self):
        self.assertGreater(self.stats["n_issued"], 0)
        # the arc takeover is the documented degenerate path, not the
        # norm: most cloud frames are MPPI-issued
        self.assertGreater(self.stats["n_issued"],
                           self.stats["n_fallback"])

    def test_sheep_wait_issues_exact_zero(self):
        self.assertEqual(self.errors["sheep"], [])

    def test_drive_passthrough_bitexact(self):
        self.assertEqual(self.errors["passthrough"], [])
        self.assertGreater(self.stats["n_drive"], 0)

    def test_mppi_issued_clearance(self):
        self.assertEqual(self.errors["clearance"], [])

    def test_replay_is_deterministic_bitexact(self):
        # Both replays run with the time budget disabled (see
        # _replay_commands): a fresh mppi core is bit-identical across
        # replays for the same capture sequence.
        ref = _replay_commands(self.mount, self.params, self.cdir)
        got = self.commands
        self.assertEqual(len(ref), len(got))
        bad = [i for i in range(len(ref))
               if ref[i][0].hex() != got[i][0].hex()
               or ref[i][1].hex() != got[i][1].hex()]
        self.assertEqual(bad, [])

    def test_runtime_p95_under_60_ms(self):
        ms = np.asarray(self.stats["elapsed_ms"], dtype=np.float64)
        self.assertGreater(ms.size, 0)
        p95 = float(np.percentile(ms, 95))
        self.assertLess(p95, 60.0)
        print("  capture per-cloud planner: n=%d median=%.2f ms "
              "p95=%.2f ms max=%.2f ms"
              % (ms.size, float(np.median(ms)), p95, float(ms.max())),
              flush=True)


class SyntheticSceneMppiTests(unittest.TestCase):
    """Planner ON: the synthetic scenes through the full process()."""

    def test_straight_0p8_progress(self):
        r = _run_scene("straight_0p8")
        self.assertEqual(r["collisions"], 0)
        self.assertGreater(r["progress"], 15.0)

    def test_s_curve_progress(self):
        r = _run_scene("s_curve")
        self.assertEqual(r["collisions"], 0)
        self.assertGreater(r["progress"], 5.0)

    def test_staggered_bales_progress(self):
        r = _run_scene("staggered_bales")
        self.assertEqual(r["collisions"], 0)
        self.assertGreater(r["progress"], 10.0)

    def test_row_gap_left_progress(self):
        r = _run_scene("row_gap_left")
        self.assertEqual(r["collisions"], 0)
        self.assertGreater(r["progress"], 10.0)

    def test_drift_slip_progress(self):
        r = _run_scene("drift_slip")
        self.assertEqual(r["collisions"], 0)
        self.assertGreater(r["progress"], 10.0)

    def test_tight_hairpin_no_collision(self):
        r = _run_scene("tight_hairpin")
        self.assertEqual(r["collisions"], 0)
        # the centreline is ~20 m approach + 180-degree turn + ~12 m out:
        # being past the turn (progress > 24 m) is what "cleared it" means
        self.assertGreater(r["progress"], 24.0)

    def test_dead_end_recovery(self):
        r = _run_scene("dead_end", max_steps=500)
        self.assertEqual(r["collisions"], 0)
        entries = {e for e, _i in r["regimes"] if e is not None}
        self.assertIn("REVERSE", entries)
        self.assertTrue(any(v < 0.0 for v, _w in r["cmds"]))

    def test_mppi_hook_on_every_scene_frame(self):
        r = _run_scene("straight_1p0", max_steps=120)
        self.assertGreater(len(r["reasons"]), 0)
        self.assertTrue(all(x is not None for x in r["reasons"]))
        self.assertTrue(all(x in KNOWN_REASONS for x in r["reasons"]))


if __name__ == "__main__":
    unittest.main()
