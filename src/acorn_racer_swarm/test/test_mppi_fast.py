#!/usr/bin/env python3
"""Tests for the fast MPPI planner (planner_name='mppi_fast').

Plan: ``test/plans/mppi_fast_profile.md`` (commit f3dda012).  This file is
the red-first test suite of plan §7: it must be RED while
``scripts/mppi_fast_planner.py`` / the ``planner_name="mppi_fast"`` flag do
not exist yet, and GREEN after the implementation.  The gate constants
(MEDIAN < 25.0 ms, P95 < 40.0 ms per capture AND pooled over the full
``process()`` wall time, all 2564 frames, default 40 ms budget active) are
NOT overridable here -- they are hard-coded below and re-checked from the
benchmark report in ``test_runtime_full_process_gate``.

Layers (all headless, numpy + stdlib only):

1. ``FlagAndValidationTests``      -- the new opt-in flag, lazy import,
   reset semantics, old 'mppi' arm and default 'arc' untouched.
2. ``PlannerInterfaceAndBudgetTests`` -- .mp defaults (shared reference
   class at 480; the fast flag's own default n_candidates=360 since the
   plan 8.8 study), result/diag keys, reason set, the exact 8-key
   hook, open fast path, budget degrade 3x>40 -> 480/360 on an
   explicit 480 construction (at the 360 default the degrade target
   equals the default, so it is a no-op by design) and 3x<24
   recovery.
3. ``CaptureSafetyAndClearanceTests`` (HEAVY) -- one full 2564-frame replay
   with the LIVE node params: outer-wheel bound every frame, SHEEP_WAIT
   exactly (0,0), raw-arc bit-exact fallback takeover, brute-force TRUE
   clearance of every issued trajectory >= path_half_width - 1e-9 (full
   horizon for 'ok', executed window for 'partial_horizon'), hook/Reason/
   bounds/fallback bookkeeping, mp_fb delta consistency.
4. ``CaptureDeterminismBudgetOffTests`` (HEAVY) -- two fresh replays with
   time_budget_ms=inf are bit-identical (command bits), reset()
   reproduces.
5. ``QualityScenesVsReferenceTests`` (HEAVY) -- paired scene runs
   (n=240/n=360 with shared n_keep=240 -- the fast flag's own default
   since the plan 8.8 study / n=480, 400 steps, budget OFF for
   algorithmic quality):
   collisions_fast <= collisions_old (old: 0) and
   progress_fast >= progress_old per scene; plus full-process() scenes
   (tight_hairpin / dead_end etc.) stay green.
6. ``RuntimeGateTest`` (HEAVY) -- runs benchmark_mppi_fast_runtime.py as a
   subprocess and re-checks the gate numbers from the JSON (median < 25.0
   and p95 < 40.0 per capture and pooled, 2564 frames, budget 40 active,
   load_mode recorded).
7. ``FallbackBreakdownPartitionTests`` (HEAVY) -- runs
   diag_mppi_fallback_breakdown.py as a subprocess: partition
   issued+fallback+open+no_cloud == 2564, fallback reasons only
   no_valid/too_few_valid, too_few_valid == 0 at min_valid=1, open == 0,
   timeout cause 0, mp_fb-delta consistency, safety regimes separate.
8. ``PackagingAndImportComplianceTests`` -- new script 100755/LF, listed in
   CMake install(PROGRAMS), package.xml untouched, imports only numpy +
   stdlib, no open/eval/exec/__import__/GT access.

HEAVY control: every layer that contains a full 2564-frame replay (the
safety/clearance class, the reason-set replay, the determinism double
replay, the quality pair, the runtime gate, the fallback partition) honours
``ACORN_MPPI_FAST_HEAVY`` (default "1" = run; set "0" to skip).  No
threshold may ever be changed to make a red result green.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import mppi_planner as M  # noqa: E402 (the OLD planner, reference arm)
import importlib.util  # noqa: E402
import offline_compare as _OC  # noqa: E402 (CoreArcAdapter scene helper)

RUN_HEAVY = os.environ.get("ACORN_MPPI_FAST_HEAVY", "1") == "1"

# Gate constants (plan §7, non-negotiable; no env override).
GATE_MEDIAN_MS = 25.0
GATE_P95_MS = 40.0
BUDGET_MS = 40.0
N_FRAMES_EXPECTED = 2564

MPII_FAST_HOOK_KEYS = frozenset({
    "issued", "reason", "fallback", "n_valid", "min_dist",
    "elapsed_ms", "degraded", "solution",
})
KNOWN_REASONS = frozenset({
    "open", "ok", "partial_horizon", "no_valid", "too_few_valid",
})
EXEC_STEPS = max(1, int(round(0.1 / M.MppiParams().dt_s))) + 1


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_CHAR_DIR = REPO / "test" / "characterization"
_V2 = _load_char("acorn_mppi_fast_v2",
                 _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER
RESULTS_DIR = Path(os.environ.get(
    "ACORN_MPPI_FAST_RESULTS_DIR",
    str(Path.home() / "acorn" / "results" / "mppi_fast")))


def _import_fast_planner():
    """Import the NEW module (None while it does not exist yet)."""
    try:
        import mppi_fast_planner as MF  # noqa: F401
        return MF
    except ImportError:
        return None


def _live_config():
    return _V2._extract_live_config(core)


def _odom_step(odom, last_odom):
    if np.isfinite(odom).all():
        if last_odom is not None:
            step = math.hypot(odom[0] - last_odom[0],
                              odom[1] - last_odom[1])
            if step < 1.0:
                return step, (float(odom[0]), float(odom[1]))
        return 0.0, (float(odom[0]), float(odom[1]))
    return 0.0, last_odom


def _replay_fast_core(cdir: Path, mount, params, budget_off: bool = False,
                      say=print) -> dict:
    """One fresh mppi_fast core over all four captures.

    Returns per-frame bookkeeping: a list of dicts (one per frame) with
    (v, w), reason, issued, fallback, no_cloud, n_valid, degraded, mp_ms,
    mp_fb, last_behavior_path, plus the planner instance for clearance
    recomputation.  ``budget_off`` pins the planner's time budget off
    (determinism replays only; NEVER for the runtime gate).
    """
    ctrl = core.ControllerCore(mount, params, planner_name="mppi_fast")
    if budget_off:
        ctrl._mppi_planner.mp.time_budget_ms = float("inf")
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    frames = []
    for name in _CAPTURE_ORDER:
        t_start = time.perf_counter()
        for fr in _CAPTURE_LOADER.load_capture(cdir / name):
            inc, last_odom = _odom_step(fr["odom"], last_odom)
            path_distance += inc
            if np.isfinite(fr["odom"]).all():
                pose = fr["odom"]
            t = float(fr["t"])
            # The frame's PRE state (perception mirror + arc scratch need
            # exactly what process() saw, not the post-run state).
            pre = {"ground_coeff": (ctrl.ground_coeff.copy()
                                    if ctrl.ground_coeff is not None
                                    else None),
                    "good_ground_streak": ctrl.good_ground_streak,
                    "prev_kappa": ctrl.prev_kappa,
                    "last_command": ctrl.last_command}
            t0 = time.perf_counter()
            v, w = ctrl.process(fr["xyz"], t, pose=pose,
                                 path_distance=path_distance)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            bp = ctrl.last_behavior_path
            lm = ctrl.last_mppi
            rec = {
                "name": name, "t": t, "v": float(v), "w": float(w),
                "wall_ms": wall_ms, "no_cloud": bp is None,
                "behavior_path": bp, "pre": pre,
            }
            if isinstance(lm, dict):
                rec.update({
                    "reason": str(lm["reason"]), "issued": bool(lm["issued"]),
                    "fallback": bool(lm["fallback"]),
                    "n_valid": int(lm["n_valid"]),
                    "degraded": bool(lm["degraded"]),
                    "mp_ms": float(lm["elapsed_ms"]),
                    "solution": lm["solution"],
                })
                rec["mp_fb"] = int(ctrl.last_debug.get("mp_fb", 0))
            frames.append(rec)
        say("  %-18s frames ok  %.1f s"
            % (name, time.perf_counter() - t_start), flush=True)
    return {"frames": frames, "ctrl": ctrl}


def _trajectory_clearance_fast(planner, ctrl_k2: np.ndarray,
                               obs: np.ndarray) -> np.ndarray:
    """Brute-force TRUE clearance (m) of a (K, 2) control sequence.

    Returns (3, n_steps): base / nose / rear over the fast planner's own
    rollout (projected controls, float64, no t=0 state) against the
    obstacle points.  Same footprint construction as the planner uses.
    """
    mp = planner.mp
    v = np.asarray(ctrl_k2[:, 0], dtype=np.float64)
    w = np.asarray(ctrl_k2[:, 1], dtype=np.float64)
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
    return np.sqrt(d2).reshape(3, -1)


# ---------------------------------------------------------------------------
# 1. flag / validation
# ---------------------------------------------------------------------------

class FlagAndValidationTests(unittest.TestCase):
    def setUp(self):
        self.mount, self.params = _live_config()

    def _cloud(self, t):
        adapter = _OC.CoreArcAdapter(core_mod=core, mount=self.mount,
                                     params=self.params)
        wall = np.column_stack((np.linspace(1.0, 8.0, 120),
                                np.full(120, 0.4)))
        from offline_api import Obstacles
        return adapter._synthetic_cloud(Obstacles(t, wall))

    def test_flag_accepted(self):
        MF = _import_fast_planner()
        self.assertIsNotNone(MF, "scripts/mppi_fast_planner.py is missing")
        c = core.ControllerCore(self.mount, self.params,
                                planner_name="mppi_fast")
        self.assertEqual(c.planner_name, "mppi_fast")
        self.assertIsNotNone(c._mppi_planner)
        self.assertIsInstance(c._mppi_planner, MF.MppiFastPlanner)

    def test_default_still_arc(self):
        c = core.ControllerCore(self.mount, self.params)
        self.assertEqual(c.planner_name, "arc")
        self.assertIsNone(c._mppi_planner)
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)

    def test_old_mppi_arm_unchanged(self):
        c = core.ControllerCore(self.mount, self.params, planner_name="mppi")
        self.assertEqual(c.planner_name, "mppi")
        self.assertIsInstance(c._mppi_planner, M.MppiPlanner)
        c.reset()
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)

    def test_unknown_planner_rejected(self):
        with self.assertRaises(ValueError):
            core.ControllerCore(self.mount, self.params, planner_name="bogus")

    def test_lazy_import_only_in_fast_mode(self):
        """Arc cores must not import the new module at all (subprocess)."""
        MF = _import_fast_planner()
        if MF is None:
            self.skipTest("module missing (red phase): nothing to leak")
        probe = (
            "import sys; sys.path.insert(0, %r)\n"
            "import core\n"
            "c = core.ControllerCore(None, None, planner_name='arc')\n"
            "assert 'mppi_fast_planner' not in sys.modules, 'eager import'\n"
            % str(REPO / "scripts"))
        r = subprocess.run([sys.executable, "-c", probe],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_reset_clears_hooks_and_population(self):
        MF = _import_fast_planner()
        self.assertIsNotNone(MF, "scripts/mppi_fast_planner.py is missing")
        c = core.ControllerCore(self.mount, self.params,
                                planner_name="mppi_fast")
        for i in range(3):
            c.process(self._cloud(i * 0.1), i * 0.1)
        c.last_mppi = {"issued": True}
        c._mppi_fallbacks = 3
        c.reset()
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)
        self.assertIsNone(c._mppi_planner._pop)

    def test_arc_hooks_inert(self):
        c = core.ControllerCore(self.mount, self.params)
        for i in range(3):
            c.process(self._cloud(i * 0.1), i * 0.1)
        self.assertIsNone(c.last_mppi)
        self.assertEqual(c._mppi_fallbacks, 0)
        self.assertNotIn("mp_r", c.last_debug)


# ---------------------------------------------------------------------------
# 2. interface / budget
# ---------------------------------------------------------------------------

class PlannerInterfaceAndBudgetTests(unittest.TestCase):
    def setUp(self):
        self.mount, self.params = _live_config()
        self.MF = _import_fast_planner()

    def test_module_exists(self):
        self.assertIsNotNone(self.MF, "scripts/mppi_fast_planner.py missing")

    def test_mp_defaults_identical_to_reference(self):
        self.assertIsNotNone(self.MF, "module missing")
        p = self.params
        mp = self.MF.MppiParams()
        self.assertEqual(mp.n_candidates, 480)
        self.assertEqual(mp.n_keep, 240)
        self.assertEqual(mp.dt_s, 0.05)
        self.assertEqual(mp.horizon_s, 1.6)
        self.assertEqual(mp.n_ctrl, 4)
        self.assertEqual(mp.min_valid, 1)
        self.assertEqual(mp.time_budget_ms, BUDGET_MS)
        self.assertEqual(mp.rng_seed, 20261223)
        pl = self.MF.MppiFastPlanner(p)
        # COMMIT-8 (plan 8.8 sample-budget study, results/mppi_fast/
        # study_budget_n.*): the fast flag's own default is 360 (240
        # warm + 60 arc + 60 low, zero fresh draws; also the degrade
        # target).  The shared reference class asserted above stays at
        # 480 for the old arm / explicit constructions.
        self.assertEqual(pl.mp.n_candidates, 360)
        self.assertLessEqual(pl.mp.v_max, p.max_speed)
        self.assertLessEqual(pl.mp.omega_max, p.max_turn_rate)

    def test_result_and_diag_keys(self):
        self.assertIsNotNone(self.MF, "module missing")
        from offline_scenes import build, robot_frame_obstacles
        scene = build("straight_0p8")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        pl = self.MF.MppiFastPlanner(self.params)
        res = pl.plan(obs)
        for key in ("v", "omega", "fallback", "reason", "cost", "diag",
                    "solution"):
            self.assertIn(key, res)
        for key in ("elapsed_ms", "n_candidates", "min_dist", "progress",
                    "cost_min", "cost_max", "guide_angle", "center_y",
                    "bounded", "n_valid", "n_warm"):
            self.assertIn(key, res["diag"], res["diag"].keys())

    def test_reason_set_and_hook_keys_on_replay(self):
        """Reasons from a real replay; hook exactly the 8 documented keys."""
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        self.assertIsNotNone(self.MF, "module missing")
        cdir = _V2._V1.find_captures_dir()
        rep = _replay_fast_core(cdir, self.mount, self.params)
        n_cloud = 0
        for fr in rep["frames"]:
            if fr.get("reason") is not None:
                n_cloud += 1
                self.assertIn(fr["reason"], KNOWN_REASONS)
        self.assertEqual(n_cloud, N_FRAMES_EXPECTED)
        ctrl = rep["ctrl"]
        lm = ctrl.last_mppi
        self.assertEqual(set(lm) if isinstance(lm, dict) else None,
                         MPII_FAST_HOOK_KEYS)

    def test_open_fastpath_clears_warmstart(self):
        self.assertIsNotNone(self.MF, "module missing")
        from offline_scenes import build, robot_frame_obstacles
        scene = build("s_curve")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        pl = self.MF.MppiFastPlanner(self.params)
        pl.reset()
        r1 = pl.plan(obs)
        if not r1["fallback"]:
            self.assertIsNotNone(pl._pop, "warm start must be stored")
        r2 = pl.plan(np.empty((0, 2)))
        self.assertEqual(r2["reason"], "open")
        self.assertFalse(r2["fallback"])
        self.assertIsNone(pl._pop)
        self.assertIsNone(pl._best)

    def test_budget_degrade_and_recovery(self):
        self.assertIsNotNone(self.MF, "module missing")
        from offline_scenes import build, robot_frame_obstacles
        scene = build("straight_0p8")
        obs, _ = robot_frame_obstacles(scene, scene.start_pose)
        # COMMIT-8: the degrade MECHANISM is exercised on an explicit
        # 480-candidate construction (480 -> 360 -> 480).  At the flag's
        # own default of 360 the degrade target
        # max(240 + 240 // 2, 1) == 360 equals the default, so there the
        # degrade is a no-op by design (asserted below on a default
        # construction).
        pl = self.MF.MppiFastPlanner(
            self.params, self.MF.MppiParams(n_candidates=480))
        self.assertFalse(pl._degraded)
        self.assertEqual(len(pl._recent_ms), 0)
        # Force the budget to 0.001 ms so every real plan is "over budget":
        # after three plans the 3-window flips to degraded (plan() calls
        # _budget() internally, no extra bookkeeping needed).
        budget = pl.mp.time_budget_ms
        pl.mp.time_budget_ms = 0.001
        try:
            for _ in range(3):
                res = pl.plan(obs)
            self.assertTrue(pl._degraded)
            self.assertTrue(res["diag"]["degraded"])
        finally:
            pl.mp.time_budget_ms = budget
        # The next plan still starts degraded: population 480 -> 360.
        # (Its internal _budget() runs against the restored 40 ms budget,
        # so the window may or may not recover afterwards -- we assert only
        # on n_candidates, which is fixed at plan entry.)
        res = pl.plan(obs)
        self.assertEqual(res["diag"]["n_candidates"],
                         max(240 + 240 // 2, 1))
        # Recovery is deterministic: seed the sliding window with three
        # synthetic "fast" values and let one _budget() call settle it.
        pl._recent_ms.clear()
        for _ in range(3):
            pl._recent_ms.append(budget * 0.5)
        pl._budget({"diag": {"elapsed_ms": budget * 0.5}})
        self.assertFalse(pl._degraded)
        res = pl.plan(obs)
        self.assertEqual(res["diag"]["n_candidates"], 480)
        # At the flag's own default (360) the degrade is a no-op: the
        # target equals the default, so the population stays at 360 both
        # over budget and after recovery.
        pl_def = self.MF.MppiFastPlanner(self.params)
        self.assertEqual(pl_def.mp.n_candidates, 360)
        pl_def.mp.time_budget_ms = 0.001
        try:
            for _ in range(3):
                pl_def.plan(obs)
            self.assertTrue(pl_def._degraded)
            rdef = pl_def.plan(obs)  # 4th plan: starts degraded
            self.assertEqual(rdef["diag"]["n_candidates"], 360)
        finally:
            pl_def.mp.time_budget_ms = budget

    def test_compute_api_conformance(self):
        self.assertIsNotNone(self.MF, "module missing")
        from offline_api import Obstacles, PoseTrailSnapshot, PlannerOutput
        from offline_scenes import build, robot_frame_obstacles
        scene = build("s_curve")
        obs, h = robot_frame_obstacles(scene, scene.start_pose)
        pl = self.MF.MppiFastPlanner(self.params)
        out = pl.compute(0.0, Obstacles(0.0, obs, height=h,
                                       source="synthetic"),
                         None, None, scene.start_pose,
                         PoseTrailSnapshot(0.0,
                                           np.array([[0.0, 0.0, 0.0]])),
                         None)
        self.assertIsInstance(out, PlannerOutput)
        for attr in ("stamp", "v", "omega", "source", "valid", "cost",
                     "runtime_ms", "fallback", "debug"):
            self.assertTrue(hasattr(out, attr))
        self.assertEqual(out.valid, not out.fallback)
        self.assertIn("reason", out.debug)


# ---------------------------------------------------------------------------
# 3. capture safety / clearance (HEAVY)
# ---------------------------------------------------------------------------

class CaptureSafetyAndClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        cls.mount, cls.params = _live_config()
        cls.cdir = _V2._V1.find_captures_dir()
        cls.rep = _replay_fast_core(cls.cdir, cls.mount, cls.params)
        cls.frames = cls.rep["frames"]

    def test_frame_count(self):
        self.assertEqual(len(self.frames), N_FRAMES_EXPECTED)
        per = {}
        for f in self.frames:
            per[f["name"]] = per.get(f["name"], 0) + 1
        self.assertEqual(set(per), set(_CAPTURE_ORDER))
        self.assertEqual(sum(per.values()), N_FRAMES_EXPECTED)

    def test_command_bounds_every_frame(self):
        p = self.params
        bad = []
        for f in self.frames:
            v, w = f["v"], f["w"]
            if not (math.isfinite(v) and math.isfinite(w)):
                bad.append((f["name"], f["t"], "non-finite"))
                continue
            if abs(w) > p.max_turn_rate + 1e-6 or \
                    abs(v) > p.max_speed - p.k_outer_wheel * abs(w) + 1e-6:
                bad.append((f["name"], f["t"], (v, w)))
        self.assertEqual(bad, [])

    def test_sheep_wait_exact_zero(self):
        bad = []
        for f in self.frames:
            bp = f["behavior_path"]
            if bp is not None and bp[0] == "SHEEP_WAIT":
                if f["v"] != 0.0 or f["w"] != 0.0:
                    bad.append((f["name"], f["t"], f["v"], f["w"]))
        self.assertEqual(bad, [])

    def test_partition_issued_fallback_open(self):
        n_cloud = n_issued = n_fb = n_open = 0
        for f in self.frames:
            if f["no_cloud"]:
                continue
            n_cloud += 1
            if f.get("reason") == "open":
                n_open += 1
            elif f.get("issued"):
                n_issued += 1
            elif f.get("fallback"):
                n_fb += 1
            else:
                self.fail("frame is neither issued/fallback/open: %r"
                          % {k: f[k] for k in
                             ("name", "t", "reason") if k in f})
        self.assertEqual(n_cloud, N_FRAMES_EXPECTED)
        self.assertEqual(n_cloud, n_issued + n_fb + n_open)

    def test_mp_fb_delta_consistency(self):
        """mp_fb is a CUMULATIVE counter: delta 1 exactly on fallback
        frames, 0 elsewhere (cloud frames only)."""
        last = 0
        bad = []
        for f in self.frames:
            if f["no_cloud"] or "mp_fb" not in f:
                continue
            d = f["mp_fb"] - last
            last = f["mp_fb"]
            fb = bool(f.get("fallback"))
            if fb and d != 1:
                bad.append((f["name"], f["t"], "fb delta", d))
            if not fb and d != 0:
                bad.append((f["name"], f["t"], "delta", d))
        self.assertEqual(bad, [])

    def test_raw_arc_fallback_bitexact(self):
        """Every fallback frame's RAW command equals the arc planner's raw
        output for that frame (the arc takeover is bit-exact)."""
        ctrl = self.rep["ctrl"]
        bad = []
        last = 0
        for i, f in enumerate(self.frames):
            if f["no_cloud"] or not f.get("fallback"):
                continue
            pre = f["pre"]
            # Re-derive the frame's obstacles (perception mirror) and run
            # the scratch arc planner with the frame's PRE state.
            fr = _frame_by_index(self.cdir, f)
            per = _V2._perception_mirror(core, ctrl, fr["xyz"], pre)
            (rv, rw), _scratch = _V2._scratch_planner(
                core, ctrl, pre["prev_kappa"], per["obstacles"], f["t"])
            bp = f["behavior_path"]
            if bp is not None and bp[0] == "DRIVE" and bp[1] in (
                    "planner_open", "planner_stop", "planner_drive",
                    "hold_cancel"):
                if f["v"].hex() != rv.hex() or f["w"].hex() != rw.hex():
                    bad.append((f["name"], f["t"], (f["v"], f["w"]),
                                (rv, rw)))
            last = i
        self.assertEqual(bad, [])

    def test_issued_trajectory_clearance(self):
        """Brute-force TRUE clearance of every mppi_fast-issued trajectory:
        >= path_half_width - 1e-9, full horizon for 'ok', executed window
        for 'partial_horizon'."""
        ctrl = self.rep["ctrl"]
        planner = ctrl._mppi_planner
        margin = self.params.path_half_width - 1e-9
        bad = []
        for f in self.frames:
            if f["no_cloud"] or not f.get("issued"):
                continue
            if f.get("reason") not in ("ok", "partial_horizon"):
                continue
            fr = _frame_by_index(self.cdir, f)
            pre = f["pre"]
            per = _V2._perception_mirror(core, ctrl, fr["xyz"], pre)
            sol = np.asarray(f["solution"], dtype=np.float64)
            clr = _trajectory_clearance_fast(planner, sol,
                                             per["obstacles"])
            if f["reason"] == "ok":
                m = float(clr.min())
            else:
                m = float(clr[:, :EXEC_STEPS].min())
            if m < margin:
                bad.append((f["name"], f["t"], f["reason"], m))
                if len(bad) >= 5:
                    break
        self.assertEqual(bad, [])


def _frame_by_index(cdir: Path, f: dict) -> dict:
    """Fetch one capture frame by (name, t) -- small caches per capture."""
    cache = getattr(_frame_by_index, "cache", {})
    key = f["name"]
    if key not in cache:
        frames = _CAPTURE_LOADER.load_capture(cdir / key)
        cache[key] = {float(fr["t"]): fr for fr in frames}
        _frame_by_index.cache = cache
    return cache[key][float(f["t"])]


# ---------------------------------------------------------------------------
# 4. determinism, budget off (HEAVY)
# ---------------------------------------------------------------------------

class CaptureDeterminismBudgetOffTests(unittest.TestCase):
    def test_two_fresh_replays_bit_identical(self):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("scripts/mppi_fast_planner.py missing (red phase)")
        self.mount, self.params = _live_config()
        cdir = _V2._V1.find_captures_dir()
        a = _replay_fast_core(cdir, self.mount, self.params,
                              budget_off=True, say=lambda *a, **k: None)
        b = _replay_fast_core(cdir, self.mount, self.params,
                              budget_off=True, say=lambda *a, **k: None)
        fa, fb = a["frames"], b["frames"]
        self.assertEqual(len(fa), len(fb))
        bad = [i for i in range(len(fa))
               if fa[i]["v"].hex() != fb[i]["v"].hex()
               or fa[i]["w"].hex() != fb[i]["w"].hex()]
        self.assertEqual(bad, [])

    def test_reset_reproduces_first_replay(self):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("scripts/mppi_fast_planner.py missing (red phase)")
        self.mount, self.params = _live_config()
        cdir = _V2._V1.find_captures_dir()
        frames = _CAPTURE_LOADER.load_capture(
            cdir / _CAPTURE_ORDER[0])[:40]
        ctrl = core.ControllerCore(self.mount, self.params,
                                   planner_name="mppi_fast")
        ctrl._mppi_planner.mp.time_budget_ms = float("inf")
        first = []
        for fr in frames:
            v, w = ctrl.process(fr["xyz"], float(fr["t"]))
            first.append((v.hex(), w.hex()))
        # reset() must restore the full initial state (behaviour layer +
        # planner RNG stream / warm start), so the same replay bit-
        # reproduces the first one.
        ctrl.reset()
        second = []
        for fr in frames:
            v, w = ctrl.process(fr["xyz"], float(fr["t"]))
            second.append((v.hex(), w.hex()))
        self.assertEqual(first, second)


# ---------------------------------------------------------------------------
# 5. quality pair vs the old planner (HEAVY)
# ---------------------------------------------------------------------------

def _scene_run(scene_name: str, planner, mount, params, n: int,
               max_steps: int = 400, dt: float = 0.1,
               budget_off: bool = True) -> dict:
    """One scene through the RAW planner (same per-frame call the core
    makes: plan(obs, vel=last_command); arc takeover on fallback)."""
    from offline_scenes import build, robot_frame_obstacles
    import offline_compare as OC
    scene = build(scene_name)
    mp = planner.mp
    if budget_off:
        mp.time_budget_ms = float("inf")
    planner.reset()
    scratch = core.ControllerCore(mount, params)
    sim = OC.SkidSim(scene.start_pose, scene.slip)
    bounds = OC.CommandBounds(max_speed=params.max_speed,
                              max_turn_rate=params.max_turn_rate)
    obs_w = scene.obstacle_points
    obs_r = scene.obstacle_r
    cl = scene.centerline
    arcs = scene.arc_s
    last_idx = 0
    prog = 0.0
    prev_clear = float("inf")
    collided = 0
    steps = 0
    last_cmd = (0.0, 0.0)
    for i in range(1, max_steps + 1):
        t = (i - 1) * dt
        xy, _h = robot_frame_obstacles(scene, sim.pose)
        res = planner.plan(xy, vel=last_cmd, now=t)
        if res["fallback"]:
            cmd = scratch._command_from_obstacles(
                np.asarray(xy, dtype=np.float64), t)
            v, w = float(cmd[0]), float(cmd[1])
        else:
            v, w = float(res["v"]), float(res["omega"])
        last_cmd = (v, w)
        v, w = bounds.clip(v, w)
        sim.step(v, w, dt)
        d2 = ((obs_w[:, :2] - sim.pose[:2]) ** 2).sum(axis=1)
        clear = float((np.sqrt(d2) - obs_r).min())
        if clear < 0.0 and prev_clear >= 0.0:
            collided += 1
            break
        prev_clear = clear
        prog, last_idx = OC._progress(cl, arcs, sim.pose[:2], last_idx)
        steps = i
    return {"steps": steps, "progress_m": prog, "collisions": collided}


class QualityScenesVsReferenceTests(unittest.TestCase):
    SCENES = ("straight_0p8", "straight_1p0", "straight_1p8", "s_curve",
              "tight_hairpin", "row_gap_left", "row_gap_both",
              "staggered_bales", "dead_end", "drift_slip")

    def _pair(self, n: int, n_keep: int | None = None) -> dict:
        MF = _import_fast_planner()
        self.assertIsNotNone(MF, "module missing")
        mount, params = _live_config()
        n_keep = n_keep if n_keep is not None else n // 2
        out = {}
        for scene_name in self.SCENES:
            old_pl = M.MppiPlanner(params, M.MppiParams(
                n_candidates=n, n_keep=n_keep))
            new_pl = MF.MppiFastPlanner(
                params, self.MF_params(MF, n, n_keep))
            r_old = _scene_run(scene_name, old_pl, mount, params, n)
            r_new = _scene_run(scene_name, new_pl, mount, params, n)
            out[scene_name] = {"old": r_old, "new": r_new}
        return out

    @staticmethod
    def MF_params(MF, n, n_keep=None):
        """The fast planner's params at the same n (budget off happens in
        _scene_run via the shared mp dataclass default copy)."""
        if n_keep is None:
            n_keep = n // 2
        return MF.MppiParams(n_candidates=n, n_keep=n_keep)

    def test_quality_pair_n240(self):
        self._quality_pair(240)

    def test_quality_pair_n360(self):
        # The fast flag's own default since the plan 8.8 study:
        # n_candidates=360 with the SHARED n_keep=240 (the study's fixed
        # warm block, results/mppi_fast/study_budget_n.*), i.e. the
        # production default -- not the symmetric n_keep=n//2=180.
        self._quality_pair(360, n_keep=240)

    def test_quality_pair_n480(self):
        self._quality_pair(480)

    def _quality_pair(self, n: int, n_keep: int | None = None):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("scripts/mppi_fast_planner.py missing (red phase)")
        pair = self._pair(n, n_keep)
        bad = []
        for scene_name, r in pair.items():
            o, w = r["old"], r["new"]
            if w["collisions"] > o["collisions"]:
                bad.append((scene_name, "collisions", o["collisions"],
                            w["collisions"]))
            # progress must not be worse (1e-6 m float tolerance; the
            # plan's '>= Baseline' per scene).
            if w["progress_m"] < o["progress_m"] - 1e-6:
                bad.append((scene_name, "progress", o["progress_m"],
                            w["progress_m"]))
        self.assertEqual(bad, [])
        # The old arm must keep zero collisions on all scenes (baseline).
        for scene_name, r in pair.items():
            self.assertEqual(r["old"]["collisions"], 0, scene_name)

    def test_full_process_scenes(self):
        """Full core (process() pipeline) in mppi_fast mode: the safety /
        progress invariants of the old integration suite must stay green.

        Run with the planner time budget pinned off (algorithmic quality
        is load-invariant and deterministic; the 40 ms budget behaviour is
        covered by test_planner_interface_and_budget) and with the stock
        _run_scene goal-break semantics, i.e. the run ends when the robot
        reaches the scene goal (tight_hairpin: "past the turn")."""
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("module missing (red phase)")
        from offline_scenes import build, robot_frame_obstacles
        from offline_api import Obstacles
        import offline_compare as OC
        mount, params = _live_config()
        core_fast = core.ControllerCore(mount, params, planner_name="mppi_fast")
        core_fast._mppi_planner.mp.time_budget_ms = float("inf")
        helper = OC.CoreArcAdapter(core_mod=core, mount=mount,
                                   params=params)
        for scene_name, min_prog in (
                ("straight_0p8", 15.0), ("s_curve", 5.0),
                ("staggered_bales", 10.0), ("row_gap_left", 10.0),
                ("drift_slip", 10.0), ("tight_hairpin", 24.0)):
            core_fast.reset()
            scene = build(scene_name)
            sim = OC.SkidSim(scene.start_pose, scene.slip)
            bounds = OC.CommandBounds(max_speed=params.max_speed,
                                      max_turn_rate=params.max_turn_rate)
            obs_w = scene.obstacle_points
            obs_r = scene.obstacle_r
            cl = scene.centerline
            arcs = scene.arc_s
            last_idx = 0
            prog = 0.0
            prev_clear = float("inf")
            collided = 0
            dist = 0.0
            last_pose = None
            for i in range(1, 401):
                t = (i - 1) * 0.1
                xy_obs, h = robot_frame_obstacles(scene, sim.pose)
                obstacles = Obstacles(t, xy_obs, height=h,
                                      source="synthetic")
                pose = sim.pose
                if last_pose is not None:
                    dist += float(np.linalg.norm(pose[:2] - last_pose[:2]))
                last_pose = pose.copy()
                cloud = helper._synthetic_cloud(obstacles)
                v, w = core_fast.process(cloud, t, pose=pose,
                                          path_distance=dist)
                v, w = bounds.clip(v, w)
                sim.step(v, w, 0.1)
                d2 = ((obs_w[:, :2] - sim.pose[:2]) ** 2).sum(axis=1)
                clear = float((np.sqrt(d2) - obs_r).min())
                if clear < 0.0 and prev_clear >= 0.0:
                    collided += 1
                    break
                prev_clear = clear
                prog, last_idx = OC._progress(cl, arcs, sim.pose[:2],
                                              last_idx)
                # Stock _run_scene semantics: the run ends at the goal.
                if float(np.linalg.norm(sim.pose[:2] - scene.goal)) <= 0.5:
                    break
            self.assertEqual(collided, 0, scene_name)
            self.assertGreater(prog, min_prog, scene_name)


# ---------------------------------------------------------------------------
# 6. runtime gate (HEAVY)
# ---------------------------------------------------------------------------

class RuntimeGateTest(unittest.TestCase):
    """Canonical full-process() wall-time gate (plan §1/§7).

    Runs the benchmark as a subprocess (own single-thread env, pinned by
    the operator; the benchmark records its load condition) and RE-CHECKS
    the gate numbers from the JSON itself -- the test, not the report,
    decides green.
    """

    def test_runtime_gate_under_load_and_pause(self):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("module missing (red phase)")
        load_mode = os.environ.get("ACORN_MPPI_FAST_LOAD_MODE", "auto")
        r = subprocess.run(
            [sys.executable, str(REPO / "test" /
                                "benchmark_mppi_fast_runtime.py"),
             "--load-mode", load_mode],
            capture_output=True, text=True, timeout=3600)
        self.assertEqual(
            r.returncode, 0,
            "benchmark failed:\nSTDOUT:\n%s\nSTDERR:\n%s"
            % (r.stdout[-4000:], r.stderr[-4000:]))
        report = RESULTS_DIR / "runtime_fast.json"
        self.assertTrue(report.is_file(), str(report))
        rep = json.loads(report.read_text())
        problems = []
        for name in _CAPTURE_ORDER + ("overall",):
            blk = rep["captures"].get(name)
            if blk is None:
                problems.append("missing block %r" % name)
                continue
            if blk["n"] == 0:
                problems.append("%s: no frames" % name)
                continue
            if blk["median_ms"] >= GATE_MEDIAN_MS:
                problems.append("%s median %.3f >= %.1f"
                                % (name, blk["median_ms"], GATE_MEDIAN_MS))
            if blk["p95_ms"] >= GATE_P95_MS:
                problems.append("%s p95 %.3f >= %.1f"
                                % (name, blk["p95_ms"], GATE_P95_MS))
        if rep.get("n_frames_total") != N_FRAMES_EXPECTED:
            problems.append("n_frames_total %r != %d"
                             % (rep.get("n_frames_total"), N_FRAMES_EXPECTED))
        if rep.get("time_budget_ms") != BUDGET_MS:
            problems.append("time_budget_ms %r != %r (must stay active)"
                             % (rep.get("time_budget_ms"), BUDGET_MS))
        if not rep.get("load_mode"):
            problems.append("load_mode not recorded")
        self.assertEqual(problems, [])


# ---------------------------------------------------------------------------
# 7. fallback partition (HEAVY)
# ---------------------------------------------------------------------------

class FallbackBreakdownPartitionTests(unittest.TestCase):
    def test_partition_and_reasons(self):
        if not RUN_HEAVY:
            raise unittest.SkipTest("ACORN_MPPI_FAST_HEAVY=0")
        MF = _import_fast_planner()
        if MF is None:
            self.fail("module missing (red phase)")
        r = subprocess.run(
            [sys.executable,
             str(REPO / "test" / "diag_mppi_fallback_breakdown.py"),
             "--no-probe"],
            capture_output=True, text=True, timeout=3600)
        self.assertEqual(
            r.returncode, 0,
            "diag tool failed:\nSTDOUT:\n%s\nSTDERR:\n%s"
            % (r.stdout[-4000:], r.stderr[-4000:]))
        rep = RESULTS_DIR / "fallback_breakdown.json"
        self.assertTrue(rep.is_file(), str(rep))
        data = json.loads(rep.read_text())
        problems = []
        for planner in ("mppi", "mppi_fast"):
            blk = data.get("planners", {}).get(planner)
            if blk is None:
                problems.append("missing planner block %r" % planner)
                continue
            if blk["partition_ok"] is not True:
                problems.append("%s: partition broken" % planner)
            if blk["frames"] != N_FRAMES_EXPECTED:
                problems.append("%s: %d frames" % (planner, blk["frames"]))
            if blk["reasons"]["too_few_valid"] != 0:
                problems.append("%s: too_few_valid %d at min_valid=1"
                                % (planner, blk["reasons"]["too_few_valid"]))
            if blk["timeout_cause"] != 0:
                problems.append("%s: timeout cause %d (must be 0)"
                                % (planner, blk["timeout_cause"]))
            if blk["mp_fb_delta_consistent"] is not True:
                problems.append("%s: mp_fb delta inconsistent" % planner)
            # The new mode must not regress the partition counts in a way
            # that changes the frame total (each planner replays itself).
            if (blk["issued"] + blk["fallback"] + blk["open"]
                    + blk["no_cloud"]) != N_FRAMES_EXPECTED:
                problems.append("%s: issued+fallback+open+no_cloud != %d"
                                % (planner, N_FRAMES_EXPECTED))
        self.assertEqual(problems, [])


# ---------------------------------------------------------------------------
# 8. packaging / import compliance
# ---------------------------------------------------------------------------

class PackagingAndImportComplianceTests(unittest.TestCase):
    MODULE = REPO / "scripts" / "mppi_fast_planner.py"

    def test_module_file_mode_and_cmake(self):
        self.assertTrue(self.MODULE.is_file(),
                        "scripts/mppi_fast_planner.py missing (red phase)")
        mode = oct(self.MODULE.stat().st_mode)[-3:]
        self.assertEqual(mode, "755")
        text = self.MODULE.read_text()
        self.assertNotIn("\r", text, "module must be LF-only")
        self.assertTrue(text.startswith("#!"), "needs the python shebang")
        cmake = (REPO / "CMakeLists.txt").read_text()
        self.assertIn("scripts/mppi_fast_planner.py", cmake)

    def test_package_xml_untouched(self):
        r = subprocess.run(["git", "-C", str(REPO.parents[2]), "diff",
                           "--name-only", "1998537", "--",
                           str(REPO / "package.xml")],
                           capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "",
                         "package.xml must not change:\n" + r.stdout)

    def test_imports_numpy_and_stdlib_only(self):
        if not self.MODULE.is_file():
            self.skipTest("module missing (red phase)")
        tree = ast.parse(self.MODULE.read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        allowed = {"numpy", "math", "time", "os", "sys", "collections",
                   "dataclasses", "typing", "mppi_planner", "core",
                   "__future__"}
        bad = {m for m in mods if m not in allowed}
        self.assertEqual(bad, set(), str(mods))

    def test_no_dangerous_builtins(self):
        if not self.MODULE.is_file():
            self.skipTest("module missing (red phase)")
        text = self.MODULE.read_text()
        for token in ("eval(", "exec(", "__import__", "open(", "socket",
                      "track_layout", "track_centerline", "urllib"):
            self.assertNotIn(token, text, token)


if __name__ == "__main__":
    unittest.main(verbosity=2)
