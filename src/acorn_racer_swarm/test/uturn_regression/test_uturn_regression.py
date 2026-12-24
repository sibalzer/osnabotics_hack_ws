#!/usr/bin/env python3
"""Regression tests for the umkehr / Streckenverlassen / crawl pathologies
of the swarm controller, base 7443d8a (Paket B).

Fixtures (all under ``uturn_regression/fixtures/``; diagnostic data only,
never fed to the controller as track geometry or seed):

* 9 REAL run logs, parsed to 1 Hz pose/time/command/recovery rows:
  - 950 m, width 0.90 m, seed 990001: ``run_01..03_950``
    (round1_terrain_dev) + ``posetrail_run_01..02_950`` (posetrail_eval);
  - 980 m, width 1.75 m, seed 990004: ``run_10..12_980``
    (round1_terrain_dev) + ``posetrail_run_04_980`` -- the real
    Streckenverlassen case (off the corridor near the start, then ~470 m
    across open field; side sectors open, L=R=12 m). Stand-in for the
    pair_r3_980 case (no separate log on the host).
* deterministic SCENE fixtures (pure functions of their parameters):
  ``ss_curve_k386_w09`` / ``s_curve_k386`` (corridor kappa in the 0.37-0.40
  band, the value the 950/980 stalls were pinned against) and
  ``dead_end_free10`` / ``dead_end_free05`` (sealed dead end, straight-line
  free distance to the inflated barrier in the observed 0.5-1.0 m crawl
  band, v ~= 0.12 m/s at free 1.0 m, shw=0).

RED on base 7443d8a (saved output: ``results/red_base_7443d8a.txt``):

* every log fixture violates the class-level bounded-recovery invariants
  (unbounded recovery cycling: rn, reverse episodes, backward odometry,
  return onto the already driven forward route, off-track time);
* the dead-end scenes stall for 60 s in the stuck->hold->reverse->
  re-approach pendulum without net progress (FROZEN record -- the sealed
  barrier cannot be crossed by ANY candidate, so it stays red by design);
* ``test_planner_pinned_to_curvature_cap``: at the corridor kappa peak
  (~0.380) the default arc grid never explores |k| >= kappa-0.02 -- the
  kc=0.35 pinning of the 950/980 logs (FROZEN record of the old default
  cap; the candidate deliberately keeps the default/high-speed cap).

RED->GREEN with the adaptive-curvature-cap candidate (own branch, not
adopted): ``CandidateAdaptiveCapTests`` -- the low-speed planner capability
(k_cap keyword + ``last_debug["kcap"]``) is absent on base 7443d8a and
present/active on the candidate; ``test_s_curve_replay_no_uturn_progress``
(60 s closed loop on the clean double-S corridor) is the headline
behavioural test.

Heavy cloud replay (``CloudReplayRegression980Tests``: the recorded 980 m
terrain capture ``diag_terrain/clouds_run11.npz``, ~1 min single-threaded)
is gated behind ``UTURN_CLOUD=1`` to keep the default run light.

No Gazebo, no ROS, no network: ``scripts/core.py`` is imported read-only
via importlib under a unique module name.  Direct run:
``python3 test_uturn_regression.py -v``.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent            # uturn_regression/
_PKG = _HERE.parent.parent                          # acorn_racer_swarm/
sys.path.insert(0, str(_HERE.parent))              # test/ (import uturn_regression.*)

from uturn_regression import logparse, pose_metrics, replay, s_curve_scene  # noqa: E402

FIXDIR = _HERE / "fixtures"
RESULTS = _HERE / "results"
#: Recorded 980 m terrain capture, read from the MAIN repo (env
#: ``ACORN_MAIN_REPO``; server default below). Touched only by the
#: UTURN_CLOUD=1 gated replay test.
CAPTURE = (Path(os.environ.get(
    "ACORN_MAIN_REPO",
    "osnabotics_hack_ws")) /
    "src/acorn_racer_swarm/test/results/diag_terrain/clouds_run11.npz")
RUN_CLOUD = os.environ.get("UTURN_CLOUD", "") == "1"

LOG_FIXTURES_950 = ("run_01_950", "run_02_950", "run_03_950",
                    "posetrail_run_01_950", "posetrail_run_02_950")
LOG_FIXTURES_980 = ("run_10_980", "run_11_980", "run_12_980")
OFFTRACK_FIXTURE = "posetrail_run_04_980"

#: Corridor kappa band of the S-curve scenes (0.37-0.40; the measured
#: polygon max of the built centreline is 0.3799, analytic 0.3838).
KAPPA_BAND = (0.37, 0.40)
#: The pinned-cap test asks for an explored arc at least this far below the
#: measured corridor kappa peak.
KPEAK_TOL = 0.02
#: Net progress that proves a dead end was solved: farther than one full
#: bounded-recovery stroke (1.2 m/s * 1.4 s = 1.68 m) plus the largest
#: blocked pocket of the observed band (free_target max 1.0 m).
NET_PROGRESS_M = 1.0 + 1.2 * 1.4
#: Observed dead-end crawl band: straight-line free distance at the start
#: (recorded 0.5-1.0 m). Upper bound carries one planner arc-step
#: (0.25 m): a slightly curved arc can slip one raster step past the
#: straight free distance at the sealed barrier corner.
FREE_BAND = (0.5, 1.30)

_core = None


def core_mod():
    """Load ``scripts/core.py`` exactly once (read-only, unique name)."""
    global _core
    if _core is None:
        # The behaviour layer (scripts/behavior.py) resolves through core.py's
        # plain ``import behavior`` fallback: make the scripts directory
        # importable exactly as test_core.py does (behavior-refactored
        # structure; the 7443d8a monolith needed no path entry).
        if str(_PKG / "scripts") not in sys.path:
            sys.path.insert(0, str(_PKG / "scripts"))
        spec = importlib.util.spec_from_file_location(
            "acorn_uturn_regress_core", _PKG / "scripts" / "core.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _core = mod
    return _core


def _peak(scene):
    """Corridor kappa peak: (kappa, arc_s, pose)."""
    i = int(np.argmax(scene.kappa))
    return float(scene.kappa[i]), float(scene.arc_s[i]), \
        scene.pose_at_arc(float(scene.arc_s[i]))


class FixtureConsistencyTests(unittest.TestCase):
    """The fixtures must exist, parse, and match a fresh rebuild."""

    def _load(self, name: str):
        p = FIXDIR / f"{name}.json"
        self.assertTrue(p.is_file(), f"missing fixture {p}")
        return logparse.load_fixture(p)

    def test_log_fixtures_present_and_headers_match(self):
        expected = {950: (950.0, 0.90, 990001),
                    980: (980.0, 1.75, 990004)}
        for name in (*LOG_FIXTURES_950, *LOG_FIXTURES_980, OFFTRACK_FIXTURE):
            run = self._load(name)
            self.assertGreaterEqual(len(run.samples), 100,
                                     f"{name}: broken fixture")
            key = 950 if name.endswith("_950") else 980
            L, W, seed = expected[key]
            self.assertEqual((run.track_length_m, run.track_width_m,
                               run.seed), (L, W, seed),
                             f"{name}: header mismatch")

    def test_scene_fixtures_match_fresh_rebuild(self):
        for name, build in (
                ("ss_curve_k386_w09", s_curve_scene.ss_curve),
                ("s_curve_k386", s_curve_scene.s_curve)):
            import json
            data = json.loads((FIXDIR / f"{name}.json").read_text())
            scene = build()
            self.assertEqual(data["name"], scene.name)
            self.assertEqual(data["kind"], "sine-corridor")
            self.assertLess(abs(data["kappa_max"] - scene.kappa_max), 1e-4)
            self.assertGreaterEqual(scene.kappa_max, KAPPA_BAND[0])
            self.assertLessEqual(scene.kappa_max, KAPPA_BAND[1])
            self.assertEqual(data["width_m"], scene.width)
            self.assertEqual(data["length_m"], scene.length)
        for ft in (1.0, 0.5):
            name = f"dead_end_free{int(round(10 * ft)):02d}"
            import json
            data = json.loads((FIXDIR / f"{name}.json").read_text())
            scene = s_curve_scene.dead_end(free_target=ft)
            self.assertEqual(data["name"], scene.name)
            self.assertEqual(data["kind"], "dead-end-corridor")
            self.assertEqual(data["free_target_m"], ft)
            self.assertEqual(data["width_m"], scene.width)
            self.assertEqual(data["length_m"], scene.length)
            # Start pose must sit exactly free_target m (inflated) short
            # of the barrier at x = length.
            self.assertAlmostEqual(
                scene.start_arc,
                scene.length - ft - s_curve_scene.BARRIER_INFLATION_M,
                places=6)

    def test_results_dir(self):
        """Red/green evidence files live alongside the suite (committed)."""
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.assertTrue((RESULTS / "red_base_7443d8a.txt").is_file()
                        or os.environ.get("UTURN_NO_RED_FILE") == "1")


class _LogRegressionMixin:
    """Shared bounded-recovery check for the recorded-log fixtures."""

    _label = "recorded run"

    def _check(self, name: str) -> None:
        run = logparse.load_fixture(FIXDIR / f"{name}.json")
        m = pose_metrics.compute_trail_metrics(run.samples)
        viol = m.violations()
        self.assertEqual(
            viol, [],
            "%s (%s): class-level bounded-recovery invariants violated "
            "on the recorded 7443d8a run: %s "
            "[rn max %d, bwd %.1f m, fwd %.1f m, episodes %d, "
            "return-visited %.1f m, stall %.1f s, rhold %.1f s]"
            % (name, self._label, "; ".join(viol), m.max_rn, m.bwd_dist_m,
               m.fwd_dist_m, len(m.reverse_episodes), m.return_visited_m,
               m.max_stall_s, m.rhold_time_s))


class LogRegression950Tests(_LogRegressionMixin, unittest.TestCase):
    """Recorded 950 m runs (seed 990001) must satisfy the class-level
    bounded-recovery invariants. FROZEN record of the 7443d8a behaviour:
    the recorded trajectory is immutable, so these stay red on any later
    code -- they document the umkehr/U-turn pathology (rn, backward
    odometry, return onto the already driven forward route)."""

    _label = "950 m, seed 990001"


class LogRegression980Tests(_LogRegressionMixin, unittest.TestCase):
    """Same invariants for the recorded 980 m runs (seed 990004)."""

    _label = "980 m, seed 990004"


class LogRegressionOffTrackTests(unittest.TestCase):
    """The real Streckenverlassen case: after corridor entry the robot
    must NOT sustain open-field driving (both side sectors >= 2.0 m)."""

    def _check(self, name: str) -> None:
        run = logparse.load_fixture(FIXDIR / f"{name}.json")
        self.assertTrue(
            any(s.L < pose_metrics.CORRIDOR_ENTRY_SIDE_M
                and s.R < pose_metrics.CORRIDOR_ENTRY_SIDE_M
                for s in run.samples),
            f"{name}: fixture never entered the corridor (entry gate "
            f"never met) -- off-track metric would be vacuous")
        m = pose_metrics.compute_trail_metrics(run.samples)
        off = [v for v in m.violations()
               if v.startswith("sustained off-track")]
        self.assertEqual(
            off, [],
            "%s: robot left the track and drove across open field "
            "(open-field time %.0f s; recorded 7443d8a behaviour, frozen "
            "record)" % (name, m.open_field_s))


class CloudReplayRegression980Tests(unittest.TestCase):
    """Open-loop replay of the REAL 980 m terrain capture (run_11,
    seed 990004; the recorded odometry is the measured trajectory of the
    old run, the recorded clouds are fed as captured). Heavy: gated
    behind UTURN_CLOUD=1. FROZEN record -- the recorded trajectory is
    immutable, so the pose-derived invariants stay red on any code."""

    @classmethod
    def setUpClass(cls):
        if not RUN_CLOUD:
            raise unittest.SkipTest(
                "heavy cloud replay: set UTURN_CLOUD=1 to run (~1 min, "
                "single-threaded)")
        spec = importlib.util.spec_from_file_location(
            "acorn_uturn_replay_capture",
            _PKG / "test" / "debug" / "replay_capture.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        frames = mod.load_capture(CAPTURE)
        cls.rows = replay.replay_capture(core_mod(), frames)

    def test_capture_replays_with_enough_rows(self):
        self.assertGreaterEqual(len(self.rows), 500,
                                "capture replay produced too few rows")

    def test_recorded_stall_no_recovery_pathology(self):
        m = pose_metrics.compute_trail_metrics(self.rows)
        viol = m.violations()
        self.assertEqual(
            viol, [],
            "recorded 980 m terrain stall (clouds_run11, seed 990004): "
            "class-level bounded-recovery invariants violated "
            "[%s] [rn max %d, bwd %.1f m, fwd %.1f m, episodes %d, "
            "return-visited %.1f m, stall %.1f s, rhold %.1f s]"
            % ("; ".join(viol), m.max_rn, m.bwd_dist_m, m.fwd_dist_m,
               len(m.reverse_episodes), m.return_visited_m, m.max_stall_s,
               m.rhold_time_s))


class SCurveRegressionTests(unittest.TestCase):
    """The S-curve kappa band and the planner curvature-cap pinning."""

    def test_scene_kappa_band(self):
        for scene in (s_curve_scene.ss_curve(), s_curve_scene.s_curve()):
            self.assertGreaterEqual(scene.kappa_max, KAPPA_BAND[0],
                                     f"{scene.name}: kappa band low")
            self.assertLessEqual(scene.kappa_max, KAPPA_BAND[1],
                                 f"{scene.name}: kappa band high")

    def test_planner_pinned_to_curvature_cap(self):
        """FROZEN RED record (stays red on the candidate by design): at
        the corridor kappa peak (~0.380) the DEFAULT planner grid must be
        able to explore |k| >= kappa-0.02 with usable free lookahead.
        Base 7443d8a caps the grid at plan_k_max=0.35 < kappa-0.02 -- the
        kc=0.35 pinning of the 950/980 logs. The candidate keeps the
        default/high-speed cap, so this test documents the limitation
        without adapting the invariant to it."""
        scene = s_curve_scene.s_curve()
        k_peak, _s, pose = _peak(scene)
        self.assertGreaterEqual(k_peak, KAPPA_BAND[0])
        obs = s_curve_scene.robot_frame_xy(scene, pose)
        p = core_mod().ControllerParams()
        curv, free, _scores = core_mod().plan_corridor_arcs(obs, p)
        ok = [c for c, f in zip(curv, free)
              if abs(c) >= k_peak - KPEAK_TOL and f >= p.stop_distance]
        self.assertTrue(
            ok,
            "planner curvature grid pinned below the corridor kappa "
            "%.4f (max |k| explored %.3f < %.3f): the 950/980 stall "
            "signature (kc=0.35, free 0.5-1.0 m) is reproduced by the "
            "default grid -- no arc with usable free lookahead can follow "
            "the bend" % (k_peak, float(np.max(np.abs(curv))),
                            k_peak - KPEAK_TOL))

    def test_s_curve_replay_no_uturn_progress(self):
        """60 s closed loop on the clean double-S corridor: no bounded-
        recovery cycling and no return onto the already driven forward
        route (the umkehr pathology). Guard that the candidate must keep
        green; red on base would be the headline red->green."""
        scene = s_curve_scene.ss_curve()
        rows, _info = replay.replay_scene(core_mod(), scene,
                                          core_mod().LidarMount(),
                                          max_t=60.0)
        self.assertGreaterEqual(len(rows), 50)
        m = pose_metrics.compute_trail_metrics(rows)
        viol = m.violations()
        self.assertEqual(
            viol, [],
            "ss_curve 60 s closed loop: bounded-recovery invariants "
            "violated [%s] [rn max %d, bwd %.1f m, episodes %d, "
            "return-visited %.1f m, stall %.1f s]"
            % ("; ".join(viol), m.max_rn, m.bwd_dist_m,
               len(m.reverse_episodes), m.return_visited_m, m.max_stall_s))


class DeadEndStallRegressionTests(unittest.TestCase):
    """The dead-end crawl (v ~= 0.12 m/s, free 0.5-1.0 m, shw=0): a sealed
    corridor end must not stall for 60 s in the stuck->hold->reverse->
    re-approach pendulum. FROZEN record: the barrier is unpassable, so
    the no_dauerstall tests stay red on ANY code (they document the
    pathology, like the log fixtures); the crawl_signature tests are the
    green scene-validity guards (t=0 row: both code versions use the
    default cap, _pos_hist empty)."""

    def _scene(self, ft: float):
        return s_curve_scene.dead_end(free_target=ft)

    def _no_dauerstall(self, ft: float) -> None:
        name = f"dead_end_free{int(round(10 * ft)):02d}"
        scene = self._scene(ft)
        rows, _info = replay.replay_scene(core_mod(), scene,
                                          core_mod().LidarMount(),
                                          max_t=60.0,
                                          start_arc=scene.start_arc)
        m = pose_metrics.compute_trail_metrics(rows)
        viol = m.violations()
        net = abs(rows[-1].x - rows[0].x)
        self.assertEqual(
            viol, [],
            "%s: 60 s dead-end replay stalls in the bounded-recovery "
            "pendulum [%s] [rn max %d, bwd %.1f m, episodes %d, "
            "stall %.1f s, rhold %.1f s]"
            % (name, "; ".join(viol), m.max_rn, m.bwd_dist_m,
               len(m.reverse_episodes), m.max_stall_s, m.rhold_time_s))
        self.assertGreaterEqual(
            net, NET_PROGRESS_M,
            "%s: net progress %.2f m <= %.2f m -- the robot only "
            "pendulums in front of the barrier (no solution to the "
            "dead end)" % (name, net, NET_PROGRESS_M))

    def _crawl_signature(self, ft: float) -> None:
        name = f"dead_end_free{int(round(10 * ft)):02d}"
        scene = self._scene(ft)
        rows, _info = replay.replay_scene(core_mod(), scene,
                                          core_mod().LidarMount(),
                                          max_t=5.0,
                                          start_arc=scene.start_arc)
        self.assertTrue(FREE_BAND[0] - 1e-6 <= rows[0].free
                        <= FREE_BAND[1],
                        "%s: t=0 free %.2f m outside the observed dead-end "
                        "band [%.1f, %.1f] m -- scene invalid"
                        % (name, rows[0].free, *FREE_BAND))
        self.assertEqual(rows[0].rec, 0)
        self.assertLess(rows[0].v, 0.5,
                        "%s: t=0 command v=%.2f m/s -- the crawl regime "
                        "is not reproduced" % (name, rows[0].v))


class CandidateAdaptiveCapTests(unittest.TestCase):
    """The adaptive curvature cap (candidate, own branch, NOT adopted):
    at low measured speed the corridor arc planner must be able to
    explore |k| beyond plan_k_max, up to plan_slow_speed/max_turn_rate.
    RED on base 7443d8a (no k_cap keyword, no last_debug['kcap']),
    GREEN on the candidate. These tests assert CAPABILITY invariants of
    the controller -- they do not encode the old behaviour."""

    def test_low_speed_planner_capability(self):
        scene = s_curve_scene.s_curve()
        k_peak, _s, pose = _peak(scene)
        obs = s_curve_scene.robot_frame_xy(scene, pose)
        p = core_mod().ControllerParams()
        slow_speed = getattr(p, "plan_slow_speed", None)
        self.assertIsNotNone(
            slow_speed,
            "ControllerParams lacks the low-speed planner-capability "
            "parameter plan_slow_speed: at the kappa~%.3f corridor peak "
            "the planner can only explore |k| <= %.2f"
            % (k_peak, p.plan_k_max))
        cap = slow_speed / p.max_turn_rate
        sig = inspect.signature(core_mod().plan_corridor_arcs)
        self.assertIn(
            "k_cap", sig.parameters,
            "plan_corridor_arcs lacks the low-speed curvature-cap "
            "capability (no k_cap keyword): at the kappa~%.3f corridor "
            "peak the planner can only explore |k| <= %.2f"
            % (k_peak, p.plan_k_max))
        curv, free, _scores = core_mod().plan_corridor_arcs(obs, p,
                                                           k_cap=cap)
        self.assertGreaterEqual(float(np.max(np.abs(curv))), 0.40,
                                "k_cap=%s did not extend the arc grid "
                                "beyond 0.40" % cap)
        ok = [c for c, f in zip(curv, free)
              if abs(c) >= k_peak - KPEAK_TOL and f >= p.stop_distance]
        self.assertTrue(
            ok,
            "with k_cap the grid still offers no arc at |k| >= "
            "%.3f with free >= stop_distance -- the kappa~%.3f corridor "
            "peak is not followable at low speed"
            % (k_peak - KPEAK_TOL, k_peak))

    def test_low_speed_closed_loop_cap_active(self):
        """1 s locked pose at the kappa peak: measured speed 0 -> the
        low-speed gate must be active (kcap > kappa peak). (A longer lock
        would also trip the old code's own orbit-stuck channel, a different
        recovery path orthogonal to the cap.)"""
        scene = s_curve_scene.s_curve()
        k_peak, s_peak, _pose = _peak(scene)
        rows, info = replay.replay_scene(
            core_mod(), scene, core_mod().LidarMount(), max_t=1.0,
            lock_pose=True, start_arc=s_peak)
        kcap = info["ctrl"].last_debug.get("kcap")
        self.assertIsNotNone(
            kcap,
            "low-speed adaptive curvature cap not active at a locked "
            "(zero-speed) pose in the kappa~%.3f corridor: last_debug "
            "has no 'kcap'" % k_peak)
        self.assertGreater(
            float(kcap), k_peak,
            "low-speed cap kcap=%s does not exceed the corridor kappa "
            "peak %.3f" % (kcap, k_peak))

    def test_high_speed_cap_unchanged(self):
        """Guard: at high measured speed the default cap stays in force
        (kcap absent or <= plan_k_max). (10 s at 2.5 m/s = 25 m, so the
        driven pose stays inside the scene; a pose clamped at the scene end
        would read speed 0 and spuriously activate the low-speed cap.)"""
        scene = s_curve_scene.s_curve()
        _k, s_peak, _pose = _peak(scene)
        _rows, info = replay.replay_scene(
            core_mod(), scene, core_mod().LidarMount(), max_t=10.0,
            drive_speed=2.5, start_arc=s_peak)
        kcap = info["ctrl"].last_debug.get("kcap")
        self.assertTrue(
            kcap is None
            or float(kcap) <= core_mod().ControllerParams().plan_k_max
            + 1e-6,
            "high-speed replay shows kcap=%s > plan_k_max -- the default "
            "cap must be preserved at speed" % kcap)


def _make_log_tests(cls, names, label):
    """Attach one test per fixture (default-arg binding, no late binding)."""
    for n in names:
        def t(self, _n=n):
            self._check(_n)
        t.__name__ = "test_%s" % n
        t.__doc__ = (label % n)
        setattr(cls, t.__name__, t)


_make_log_tests(LogRegression950Tests, LOG_FIXTURES_950,
                "recorded %s run (950 m, seed 990001): bounded-recovery "
                "invariants")
_make_log_tests(LogRegression980Tests, LOG_FIXTURES_980,
                "recorded %s run (980 m, seed 990004): bounded-recovery "
                "invariants")


def _make_offtrack_tests(cls, names):
    for n in names:
        def t(self, _n=n):
            self._check(_n)
        t.__name__ = "test_%s" % n
        setattr(cls, t.__name__, t)


_make_offtrack_tests(LogRegressionOffTrackTests, (OFFTRACK_FIXTURE,))


def _make_dead_end_tests(cls, free_targets):
    for ft in free_targets:
        tag = "free%02d" % int(round(10 * ft))

        def nd(self, _ft=ft):
            self._no_dauerstall(_ft)

        def cs(self, _ft=ft):
            self._crawl_signature(_ft)

        nd.__name__ = "test_dead_end_%s_no_dauerstall" % tag
        cs.__name__ = "test_dead_end_%s_crawl_signature" % tag
        setattr(cls, nd.__name__, nd)
        setattr(cls, cs.__name__, cs)


_make_dead_end_tests(DeadEndStallRegressionTests, (1.0, 0.5))


if __name__ == "__main__":
    unittest.main()
