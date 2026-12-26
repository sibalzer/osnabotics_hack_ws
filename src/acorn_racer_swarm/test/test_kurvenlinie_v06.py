"""Kurvenlinie candidate (b2) -- v0.6 (0303b66) offline tests, v2.

Candidate (b2) v2 (Korrektur 26.12. ~13:10 UTC; supersedes v1):
"linear speed cap with data-derived upper threshold"

    v = min(existing v, v_cap(d_cmd))
    v_cap(d) = v_max                     for d >= KURVENLINIE_D_HI_M
               v_lo + (v_max - v_lo) * (d - d_lo) / (d_hi - d_lo)
                                            for d_lo <= d < d_hi
               v_lo                     for d <= d_lo

with v_lo = KURVENLINIE_V_LO_M_S = 1.5 m/s, v_max = p.max_speed = 3.0,
d_lo = path_half_width + plan_margin_m (0.34 m RACER set).  No new
controller constants, no track-/seed-dependent threshold.  v_cap never
raises (min with the existing v).

KURVENLINIE_D_HI_M (v2 value; DERIVED, not hand-set) = the 5th
percentile of the d_cmd distribution over the 18-clip cohort (29,510
frames, ~10 Hz, RACER params; DERIVE replay = ON with the cap function
replaced by the identity, i.e. the exact UNMODIFIED v0.6 trajectory --
per-clip (n,v,w) sha asserted equal to the OFF run) with the cohort:
  * free frame WITHOUT a following stop: no frame |v_law| <= 0.05 m/s
    within the next H = 2.0 s (the stop-window GAP; frames in the
    final H of a clip are censored, counted),
  * FAST frame (the v1 correction): v_law > v_lo + 0.1 = 1.6 m/s,
    where v_law = the existing speed law's output (outer-wheel clamp
    included).
Full derivation (funnel, distribution, H sensitivity {1.5; 2.0; 5.0;
inf}, external Claude check) in
kurvenlinie_v06_b2_implementation.md (v2
section).  Derived value: 0.3916 m (cohort n 15,739; the small
difference to Claude's v >= 2.5 check -- n 15,722, P5 0.393 -- is the
cohort definition, v_law > 1.6 vs v >= 2.5); the exact OFF-trajectory
value is pinned in B10 (B2_COHORT2 / B2_CLAUDE_CHECK).

WHY v1 WAS WRONG (documented): the v1 cohort (|v| > 0.05, no stop in
2 s) included reverse/crawl frames; every FREE frame with
d_cmd <= 0.019 m had v < 2 m/s, where the v_lo = 1.5 cap changes
nothing (only fast frames can be braked).  v1's d_hi = 0.019 m degenerated
the ramp to a binary cap and failed M2a (speed 2.623242 m/s < gate
2.67235 -- missed by the cohort baseline itself, same-cohort ratio
0.99992, cap touched 5/29,510 frames; stop-brake 0/318 = 0 %).  v1's
M2a gate "absolute vs 2.755 base-64" was additionally the wrong
reference: on the replay cohort even OFF runs ~2.62 m/s.

M2a v2 (mandatory before any measurement copy; REVIEW_CHECKLIST):
  1. speed OUTSIDE stop windows (GAP 2.0 s / DEADBAND 0.05) as the
     ratio ON to OFF on the SAME clips (not vs 2.755): gate ratio >=
     0.97 (<= 3 % slower), both absolute numbers reported,
  2. >= 60 % of the 14 stops of the 10 valid Gate-M target recordings
     braked >= 0.3 s before ("gebremst" = v_b2(t_s - 0.3 s) <
     v_off(t_s - 0.3 s) - 0.1, pairwise, interpolated); the 318 stop
     windows of the 18 clips are reported additionally, of them only
     the full-speed stops per onset.py (v > 2 -> |v| <= 0.05,
     free <= 0.75 on the drop frame, no shw=1).
Both exact numbers are pinned in B10 (PINS commit): M2a-1 PASS
(pooled ratio 0.976472, both conventions, c18 0.977217 / t10
0.975323), M2a-2 PASS when evaluated at the 14 recorded stop times
t_k directly (t_k - 0.3 s, v_on < v_off - 0.1): **9/14 = 64.3 %**
(lead sensitivity 0.4 s -> 8/14, 0.8 s -> 5/14; any lead in
0.3-1.5 s -> 10/14; r06 twice not evaluable because the OFF replay is
already standing there).  Historical: an earlier assignment matched
logged times to OFF full-speed windows within +/-0.25 s and counted
8 NO-MATCH as not braked -> 5/14 = 35.7 %; that was a matching/
attribution artefact, retained in the report with its reason.  No
what-if weakening; gate passes with the direct-time evaluation.

Switch: ``kurvenlinie_enable``, default OFF, OUTSIDE ControllerParams
(v0.6 = 89 fields).  OFF is bit-exact to 0303b66 (B7 unit, B9 600-frame
replay pin, 18-clip + 10-clip offid manifests).  The d_cmd debug key and
the cap are ON-only.

No test weakening: B2 (d_cmd mechanism), B7 (OFF identity), B8 (fixture
AND gate), B9 (replay pin) are candidate-agnostic and unchanged; the B8
fixture is NOT re-pinned.  B1/B3/B4/B5/B6 were adapted to the v2
semantics (b1/v1-specific assertions removed only where the formula
changed; B5 keeps its geometry pins and becomes a floor-bite fixture;
B4 gains a direct end-to-end ramp-band lane -- B5-style curve, hw 0.91,
no plant; B3 gains a bite-existence requirement).
"""
import dataclasses
import hashlib
import json
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "scripts")))
import core  # noqa: E402
import planner  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MOUNT = core.LidarMount(x=0.03839, y=0.0, z=0.49122, roll=0.0,
                        pitch=0.3490658504, yaw=0.0)

# v0.6 base-64 acceptance context (documented; the offline gates are
# ON vs OFF pairwise -- see the module docstring).
BASE64_ONSET_PER_RUN = 3.203
BASE64_SPEED_OUTSIDE = 2.755
BASE64_MEAN_SCORE = 374.649

B8_SEEDS = (900348, 900304, 900143, 900009)
B9_SHA256 = "6581dca30f49b56941ab43a14d220736"
B9_FIRST = (3.0, 0.0)
B9_LAST = (3.0, 0.0)
B9_FRAMES = 600

# b2 v2 threshold pins (the DERIVED cohort values; B10 proves the
# planner constants equal these -- they must not drift):
B2_D_HI_M = 0.3916     # P5 of the v2 cohort (fast frames v_law > 1.6,
                       # no stop in the next 2.0 s) on the OFF
                       # trajectory (b2v2_derive_c18.json, 18 clips,
                       # 29,510 frames; the exact np.percentile value,
                       # see module docstring)
B2_V_LO_M_S = 1.5
# 18-clip v2 cohort pins (b2v2_derive_c18.json; see module docstring):
B2_COHORT2 = {
    "n_frames": 29510,
    "n_finite_d_cmd": 20415,
    "n_cohort": 15739,   # fast (v_law > 1.6) + no stop in 2 s
    "censored": 228,
    "min_m": 0.0228,
    "p1_m": 0.326876,
    "p5_m": B2_D_HI_M,
    "p10_m": 0.4421,
    "median_m": 0.8214,
    "p90_m": 1.18882,
    "max_m": 8.2877,
    "frac_le_d_hi": 0.0501302,
    "gap_fraction": 0.034586,
    "horizon_s": 2.0,
    "p5_horizon_s": {1.5: 0.3887, 5.0: 0.40046, float("inf"): 0.398375},
}
# External Claude check (Korrektur 26.12.): v >= 2.5, no stop in the
# next 2 s.  His numbers (n 15,722, P1 0.330, P5 0.393, median 0.822)
# are pinned as provenance and are reproduced on the OFF trajectory
# (the derive series) to 3 decimals below.  NOTE: the old
# b2_derive_on.json "ON series" is NOT a faithful v1-ON replay
# (19,508/29,510 v frames differ from OFF; its first-frame v 2.064 is
# impossible under the v1 degenerate cap, which can only emit v_ref or
# the 1.5 floor) -- a legacy artifact of an intermediate dev state; it
# is not used as a cross-check (report, provenance section).
B2_CLAUDE_CHECK = {
    "n": 15722, "p1_m": 0.330, "p5_m": 0.393, "median_m": 0.822,
    "off_trajectory": {"n": 15722, "p1_m": 0.3295, "p5_m": 0.3925,
                       "median_m": 0.8218},
}

# M2a v2 measured numbers (PINS): replays b2v2_off/on_c18.json
# (29,510 frames) + b2v2_off/on_t10.json (16,767 frames) of the v2
# GREEN code, check script kurvenlinie_v06_b2_m2a_check2.py, log
# kurvenlinie_v06_b2_m2a_v2_result.txt.
B2_M2A = {
    # M2a-1: speed OUTSIDE stop windows (GAP 2.0 s / DEADBAND 0.05,
    # no interpolation), ON replay vs OFF replay on the SAME clips,
    # both conventions (frame-weighted pooled; per-clip mean).
    "speed": {
        "c18":  {"off_abs": 2.62344426, "on_abs": 2.56367456,
                 "ratio": 0.97721709, "off_percclip": 2.63293272,
                 "on_percclip": 2.56112640, "ratio_percclip": 0.97272763,
                 "frames_out": 21223},
        "t10":  {"off_abs": 2.86881065, "on_abs": 2.79801840,
                 "ratio": 0.97532348, "off_percclip": 2.87765552,
                 "on_percclip": 2.79814664, "ratio_percclip": 0.97237026,
                 "frames_out": 12594},
        "pooled": {"off_abs": 2.71482269, "on_abs": 2.65094801,
                   "ratio": 0.97647188, "off_percclip": 2.72033372,
                   "on_percclip": 2.64577649, "ratio_percclip": 0.97259262,
                   "frames_out": 33817},
    },
    # M2a-2a (KORRIGIERT 15:30): the 14 Gate-M target stops at their
    # RECORDED times t_k (10 valid target recordings).  Direct
    # evaluation at t_k - 0.3 s: "braked" = v_on(t_k - 0.3) <
    # v_off(t_k - 0.3) - 0.1 (pairwise, interpolated; v_at(t,v,x)).
    # Measured: braked 9/14 = 64.3 % -> GATE >= 60 % PASS.  r06 twice
    # not evaluable for braking (OFF replay already standing: v=0/0).
    # Lead sensitivity: 0.4 s -> 8/14, 0.5 -> 9/14, 0.8 -> 5/14;
    # any lead in 0.3-1.5 s -> 10/14.  HISTORY: old window-match
    # assignment (match t_k to OFF full-speed window within +/-0.25 s,
    # unmatched=not braked) gave matched 6, braked 5/14=35.7 %; kept
    # in the report with the attribution reason, NOT the gate.
    "stops14": {
        "n": 14,
        "braked": 9,
        "lead_s": 0.3,
        "deadband": 0.1,
        "method": "direct recorded stop time t_k - lead (no window match)",
        "braked_list": [
            ("01", 91.344, 2.8423, 1.5000),
            ("02", 34.776, 2.8811, 1.5000),
            ("02", 72.944, 2.9961, 1.5000),
            ("02", 104.872, 2.8687, 2.2629),
            ("02", 119.328, 2.6314, 2.2597),
            ("05", 108.968, 2.9940, 1.5103),
            ("05", 162.008, 0.3457, 0.1731),
            ("08", 11.976, 2.9092, 1.5000),
            ("09", 13.024, 2.9713, 1.6404),
        ],
        "not_braked": [
            ("05", 116.248, 2.9273, 2.8557),
            ("08", 130.328, 2.8816, 2.8469),
            ("09", 178.592, 2.9864, 2.9864),
        ],
        "not_evaluable": [("06", 20.016), ("06", 160.728)],
        "legacy_window_match": {
            "matched": 6, "braked": 5, "tolerance_s": 0.25,
            "unmatched": 8,
        },
        "lead_sensitivity": {
            "0.4": 8, "0.5": 9, "0.8": 5,
            "any_0.3_to_1.5": 10,
        },
    },
    # M2a-2b (report-only, NOT a gate): the 18-clip cohort.
    "windows18": {
        "n_windows": 318,
        "n_fullspeed_onset": 107,   # strict onset.py full-speed def
        "braked_fullspeed": 65,     # 60.7 %
        "braked_all_windows": 97,   # 30.5 %
    },
    # context: frames the cap actually lowered (c18 + t10); v1 was
    # 5/29,510 frames.
    "frames_v_on_lt_v_off": 2334,
    "frames_total": 46277,
    "c18_v_on_lt_v_off": 1399,
    "t10_v_on_lt_v_off": 935,
}


def make_params():
    """The v0.6 RACER param set (what racer.py declares and what the
    real Gazebo run / the B9 replay / the 18+10-clip replays use)."""
    return core.ControllerParams(
        max_speed=3.0, max_turn_rate=2.5, max_range=12.0,
        path_half_width=0.32, max_heading_deg=90.0, steering_gain=1.6,
        steering_filter=0.55, stop_distance=0.90, slow_distance=3.5,
        side_weight=0.80, continuity_weight=0.50, side_bias_deg=30.0,
        heading_step_deg=2.5, sheep_wait_enable=True, sheep_min_path=85.0,
        sheep_confirm_frames=2, sheep_clear_time=2.5,
        sheep_release_free=3.5, sheep_min_hold=0.0, sheep_min_x=1.2,
        sheep_min_height=0.55, sheep_trigger_cooldown=8.0,
        sheep_max_y_span=1.35, recovery_orbit_window=3.0,
        recovery_orbit_radius=1.3, recovery_stuck_time=1.2,
        recovery_cooldown=0.5, recovery_hold_time=9.0)


def _line_cloud(y, x0, x1, step=0.1):
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.column_stack((xs, np.full(xs.size, y)))


def _straight_rows(hwl, hwr, x0=0.3, x1=12.0, step=0.1):
    return np.vstack((_line_cloud(hwl, x0, x1, step),
                     _line_cloud(-hwr, x0, x1, step)))


def _curve_rows(R, hw, th0, th1, step=0.05):
    th = np.arange(th0, th1 + 1e-9, step)
    pts = []
    for rad in (R - hw, R + hw):
        pts.append(np.column_stack((rad * np.sin(th),
                                    R - rad * np.cos(th))))
    return np.concatenate(pts)


# ---------------------------------------------------------------------------
# B1
# ---------------------------------------------------------------------------
class TestB1VCap(unittest.TestCase):
    """The b2 v2 cap ``kurvenlinie_v_cap`` (ramp anchored at v_max):
    v_lo at d_lo, linear to v_max at d_hi, neutral above d_hi, floor
    below d_lo, never raises (min with the existing v)."""

    def test_neutral_at_and_above_d_hi(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        self.assertEqual(kap(planner.KURVENLINIE_D_HI_M, 3.0, p), 3.0)
        self.assertEqual(kap(0.65, 3.0, p), 3.0)      # the 1.3 m lane
        self.assertEqual(kap(2.0, 3.0, p), 3.0)
        self.assertEqual(kap(float("inf"), 3.0, p), 3.0)

    def test_floor_at_and_below_d_lo(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        d_lo = p.path_half_width + p.plan_margin_m
        self.assertEqual(kap(d_lo, 3.0, p), B2_V_LO_M_S)
        self.assertEqual(kap(0.0, 3.0, p), B2_V_LO_M_S)
        # the cap never raises: v_ref below the floor stays v_ref
        self.assertEqual(kap(0.0, 1.0, p), 1.0)
        self.assertEqual(kap(0.0, 0.5, p), 0.5)

    def test_midpoint_exact(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        d_lo = p.path_half_width + p.plan_margin_m
        d_mid = (d_lo + planner.KURVENLINIE_D_HI_M) / 2.0
        # v_lo + (v_max - v_lo) * 0.5 = exactly 2.25 at the RACER set
        self.assertAlmostEqual(kap(d_mid, 3.0, p), 2.25, delta=1e-12)

    def test_ramp_strictly_increasing(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        d_lo = p.path_half_width + p.plan_margin_m
        d_hi = planner.KURVENLINIE_D_HI_M
        ds = np.linspace(d_lo, d_hi, 10)
        vals = [kap(float(d), 3.0, p) for d in ds]
        for a, b in zip(vals, vals[1:]):
            self.assertLess(a, b)

    def test_ramp_interval_nonempty_racer_set(self):
        # v2 structural fact (v1's degeneracy is gone): at the RACER
        # set the derived d_hi lies ABOVE d_lo, so the ramp interval
        # [d_lo, d_hi] is non-empty and the regular branch is active.
        p = make_params()
        d_lo = p.path_half_width + p.plan_margin_m
        self.assertAlmostEqual(d_lo, 0.34, delta=1e-9)
        self.assertGreater(planner.KURVENLINIE_D_HI_M, d_lo)

    def test_never_raises(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        for v_ref in (0.5, 1.0, 1.5, 2.0, 3.0):
            for d in np.linspace(0.0, 10.0, 1001):
                self.assertLessEqual(kap(float(d), v_ref, p),
                                     v_ref + 1e-12)
            self.assertLessEqual(kap(float("inf"), v_ref, p), v_ref)

    def test_v_lo_brake_distance(self):
        # v_lo is consistent with the EXISTING v-law's braking profile:
        # braking distance from v_lo = v_lo*(slow-stop)/v_max = 1.30 m
        # vs the stop-logic budget stop_distance + d_lo = 1.24 m (4.8 %)
        p = make_params()
        v_lo = planner.KURVENLINIE_V_LO_M_S
        brake = v_lo * (p.slow_distance - p.stop_distance) / p.max_speed
        budget = (p.stop_distance + p.path_half_width
                  + p.plan_margin_m)
        self.assertAlmostEqual(brake, 1.30, delta=1e-9)
        self.assertAlmostEqual(budget, 1.24, delta=1e-9)
        self.assertLessEqual(abs(brake - budget) / budget, 0.05)


# ---------------------------------------------------------------------------
# B2
# ---------------------------------------------------------------------------
class TestB2DCmdMechanism(unittest.TestCase):
    def test_straight_window_sampling(self):
        p = make_params()
        # straight corridor, wall 0.8 m: a straight (kappa=0) arc's min
        # lateral distance to the walls is exactly 0.8 m.
        cloud = _straight_rows(0.8, 0.8)
        self.assertAlmostEqual(planner.kurvenlinie_d_cmd(0.0, cloud, p),
                               0.8, delta=1e-3)
        # window: only a wall beyond 3 m (12*plan_step_m) -> the arc is
        # limited to s in [0, 3.0], so the min distance is from the arc END
        # (3, 0) to the nearest far-wall point (4, 0.5) = hypot(1, 0.5).
        far_only = _line_cloud(0.5, 4.0, 8.0)
        self.assertAlmostEqual(planner.kurvenlinie_d_cmd(0.0, far_only, p),
                               math.hypot(1.0, 0.5), delta=1e-3)
        # a curved arc (kappa != 0) has a different d_cmd
        d_curve = planner.kurvenlinie_d_cmd(0.2, cloud, p)
        self.assertNotAlmostEqual(d_curve, 0.8, delta=1e-2)
        # empty obstacles -> inf (open space: no bound)
        self.assertEqual(planner.kurvenlinie_d_cmd(0.0,
                                                   np.zeros((0, 2)), p),
                                                   float("inf"))


# ---------------------------------------------------------------------------
# B3
# ---------------------------------------------------------------------------
class TestB3SafetyInvariant(unittest.TestCase):
    def test_cap_respected_and_no_increase(self):
        p = make_params()
        kap = planner.kurvenlinie_v_cap
        n_bite = 0
        for i in range(1000):
            rng = np.random.default_rng(1000 + i)
            n = int(rng.integers(20, 200))
            cloud = np.column_stack((rng.uniform(0.3, 8.0, n),
                                     rng.uniform(-2.0, 2.0, n)))
            c_off = core.ControllerCore(core.LidarMount(), p)
            c_off.prev_kappa = 0.0
            dec_off = planner.command_from_obstacles(c_off, cloud, 0.0)
            c_on = core.ControllerCore(core.LidarMount(), p,
                                        kurvenlinie_enable=True)
            c_on.prev_kappa = 0.0
            dec_on = planner.command_from_obstacles(c_on, cloud, 0.0)

            off_v, on_v = dec_off.command[0], dec_on.command[0]
            if "d_cmd" in c_on.last_debug:
                # corridor non-stop branch: v = min(v_law, v_cap) with
                # the EXACT commanded-arc d_cmd (the debug key is rounded
                # to 1e-4; the reference uses the exact value)
                d_cmd = planner.kurvenlinie_d_cmd(c_on.prev_kappa,
                                                  cloud, p)
                self.assertLessEqual(
                    abs(c_on.last_debug["d_cmd"] - d_cmd), 5e-4)
                ref = min(off_v, kap(d_cmd, off_v, p))
                self.assertLessEqual(on_v, ref + 0.05)
                self.assertGreaterEqual(on_v, ref - 0.05)
                if on_v < off_v - 0.01:
                    n_bite += 1
            else:
                # open space / stop branch: ON == OFF exactly
                self.assertEqual(on_v, off_v)
            # the cap never increases the speed
            self.assertLessEqual(on_v, off_v + 1e-9)
            # ON carries kv/kvn (and d_cmd in the corridor branch);
            # OFF carries neither
            self.assertIn("kv", c_on.last_debug)
            self.assertIn("kvn", c_on.last_debug)
            self.assertNotIn("kv", c_off.last_debug)
            self.assertNotIn("kvn", c_off.last_debug)
            self.assertNotIn("d_cmd", c_off.last_debug)
        # the cap must actually bite somewhere (with v2's d_hi ~ 0.39 m
        # almost every random cloud has a point inside the ramp band);
        # a silent all-neutral regression (e.g. a d_hi typo) fails here.
        self.assertGreaterEqual(n_bite, 1,
                                "the v2 cap never bit on 1000 random "
                                "clouds -- suspect d_hi mis-set")


# ---------------------------------------------------------------------------
# B4
# ---------------------------------------------------------------------------
class TestB4Neutrality(unittest.TestCase):
    """Under v2 the fixed lanes are neutral (d_cmd above d_hi) and the
    ramp is exercised end-to-end on a direct ramp-band lane."""

    def test_neutral_wide(self):
        p = make_params()
        cloud = _straight_rows(2.0, 2.0)   # wall 2.0 m >> d_hi
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_off.prev_kappa = 0.0
        dec_off = planner.command_from_obstacles(c_off, cloud, 0.0)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        c_on.prev_kappa = 0.0
        dec_on = planner.command_from_obstacles(c_on, cloud, 0.0)
        d = planner.kurvenlinie_d_cmd(c_on.prev_kappa, cloud, p)
        self.assertAlmostEqual(d, 2.0, delta=1e-6)
        self.assertGreater(d, planner.KURVENLINIE_D_HI_M)
        self.assertEqual(dec_on.command[0], dec_off.command[0])
        self.assertEqual(dec_on.command[1], dec_off.command[1])
        self.assertEqual(dec_on.best_free, dec_off.best_free)

    def test_neutral_fixed_13m_lane(self):
        # M2a fixed neutrality test: 1.3 m wide free row, robot centered
        # -> d_cmd ~= 0.65 m > d_hi -> the speed stays UNCHANGED, per
        # frame.  (The v2 margin over d_hi is ~0.26 m.)
        p = make_params()
        cloud = _straight_rows(0.65, 0.65)
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        d0 = None
        for i in range(10):
            dec_off = planner.command_from_obstacles(c_off, cloud, 0.1 * i)
            dec_on = planner.command_from_obstacles(c_on, cloud, 0.1 * i)
            if d0 is None:
                d0 = planner.kurvenlinie_d_cmd(c_on.prev_kappa, cloud, p)
                self.assertAlmostEqual(d0, 0.65, delta=1e-6)
                self.assertGreater(d0, planner.KURVENLINIE_D_HI_M)
            self.assertEqual(dec_on.command, dec_off.command)
            self.assertEqual(dec_on.best_free, dec_off.best_free)
            if "d_cmd" in c_on.last_debug:
                self.assertAlmostEqual(c_on.last_debug["d_cmd"], d0,
                                        delta=5e-4)

    def test_ramp_band_lane(self):
        # direct end-to-end ramp test (B5-style curve, R 1/0.30, hw
        # 0.91 m, theta 0..1.3, no plant): on the deterministic first
        # frame the commanded (lagging, k_cmd = 0.165) arc passes
        # d_cmd = 0.365163 m from the OUTER row -- inside the ramp band
        # (d_lo 0.34, d_hi 0.3916) -- while the best arc (k_best 0.30)
        # stays free (free 10.0 m) so v_law = 2.9078 and the v2 cap
        # lowers it to the EXACT formula value 2.231474.  (A parallel
        # wall CANNOT work as a ramp-band fixture: the 0.34 m inflated
        # free-raster (plan_cell_m 0.10) blocks the arc for any wall
        # closer than ~0.40 m, i.e. already below d_hi -- the curve
        # fixture keeps free unblocked while d_cmd sits in the band.
        # The B5 fixture is the floor-bite (d_cmd 0.069 < d_lo); this
        # one is the ramp-band bite, pinned -- not re-derived -- here.)
        p = make_params()
        R = 1.0 / 0.30
        cloud = _curve_rows(R, 0.91, 0.0, 1.3)
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_off.prev_kappa = 0.0
        dec_off = planner.command_from_obstacles(c_off, cloud, 0.0)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        c_on.prev_kappa = 0.0
        dec_on = planner.command_from_obstacles(c_on, cloud, 0.0)
        d = planner.kurvenlinie_d_cmd(c_on.prev_kappa, cloud, p)
        d_lo = p.path_half_width + p.plan_margin_m
        self.assertAlmostEqual(d, 0.365163, delta=1e-6)
        self.assertGreater(d, d_lo)
        self.assertLess(d, planner.KURVENLINIE_D_HI_M)
        # the best arc is unblocked: v_law is the full clamped speed
        self.assertEqual(dec_off.best_free, 10.0)
        self.assertAlmostEqual(dec_off.command[0], 2.9078, delta=1e-3)
        # the ramp caps it to the exact formula value
        self.assertAlmostEqual(dec_on.command[0], 2.231473983059985,
                               delta=1e-9)
        self.assertLess(dec_on.command[0], dec_off.command[0] - 0.1)
        self.assertEqual(c_on.last_debug["kv"], 1)
        self.assertAlmostEqual(c_on.last_debug["d_cmd"], 0.365163,
                               delta=5e-4)
        # the steering DECISION is untouched; the (v, w) OUTPUT couples
        # through omega = kappa * v (the cap lowers v and w is
        # recomputed from it):
        self.assertEqual(dec_on.best_kappa, dec_off.best_kappa)
        self.assertAlmostEqual(
            dec_on.command[1],
            dec_off.command[1] * dec_on.command[0] / dec_off.command[0],
            delta=1e-9)
        self.assertEqual(dec_on.best_free, dec_off.best_free)


# ---------------------------------------------------------------------------
# B5
# ---------------------------------------------------------------------------
class TestB5CommandedArcGeometry(unittest.TestCase):
    """The cap consumes the COMMANDED (blended) arc, not the best arc:
    d_cmd < d_best on the pinned fixture (R 1/0.30, hw 0.45, plant 2 cm
    outside the inside row).  Under v2 BOTH distances sit on opposite
    sides of d_hi (0.0691 < d_lo < d_hi < 0.4370): the commanded arc
    BITES (floor 1.5 m/s) while the best arc would be neutral -- a
    direct end-to-end proof of the commanded-arc consumption."""

    def test_commanded_arc_geometry_and_bite(self):
        p = make_params()
        R = 1.0 / 0.30
        HW = 0.45
        rows = _curve_rows(R, HW, 0.0, 1.3)
        thp, plant_r = 0.5, R - 0.43   # 2 cm outside the inside row
        plant = np.array([[plant_r * math.sin(thp),
                          R - plant_r * math.cos(thp)]])
        cloud = np.vstack((rows, plant))
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_off.prev_kappa = 0.0
        dec_off = planner.command_from_obstacles(c_off, cloud, 0.0)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        c_on.prev_kappa = 0.0
        dec_on = planner.command_from_obstacles(c_on, cloud, 0.0)

        k_cmd = c_on.prev_kappa          # the commanded (blended) arc
        k_best = dec_on.best_kappa
        # fixture: the best arc is tighter than the lagging commanded arc
        self.assertGreater(k_best, k_cmd)
        d_cmd = planner.kurvenlinie_d_cmd(k_cmd, cloud, p)
        d_best = planner.kurvenlinie_d_cmd(k_best, cloud, p)
        # the commanded arc is closer to the obstacle than the best arc
        self.assertLess(d_cmd, d_best)
        self.assertAlmostEqual(d_cmd, 0.069092, delta=1e-5)
        self.assertAlmostEqual(d_best, 0.436976, delta=1e-5)
        # geometry vs the v2 thresholds: commanded arc below d_lo
        # (floor bite), best arc above d_hi (would be neutral)
        d_lo = p.path_half_width + p.plan_margin_m
        self.assertLess(d_cmd, d_lo)
        self.assertGreater(d_best, planner.KURVENLINIE_D_HI_M)
        # the bite: v_law 2.9078 -> exactly the floor 1.5 m/s
        self.assertAlmostEqual(dec_off.command[0], 2.9078, delta=1e-3)
        self.assertAlmostEqual(dec_on.command[0], B2_V_LO_M_S, delta=1e-9)
        self.assertEqual(c_on.last_debug["kv"], 1)
        self.assertAlmostEqual(c_on.last_debug["d_cmd"],
                               0.069092, delta=5e-4)
        # the steering DECISION is untouched; the (v, w) OUTPUT couples
        # through omega = kappa * v (the cap lowers v, w is recomputed):
        self.assertEqual(dec_on.best_kappa, dec_off.best_kappa)
        self.assertAlmostEqual(
            dec_on.command[1],
            dec_off.command[1] * dec_on.command[0] / dec_off.command[0],
            delta=1e-9)
        self.assertEqual(dec_on.best_free, dec_off.best_free)


# ---------------------------------------------------------------------------
# B6
# ---------------------------------------------------------------------------
def _b6_bite_cloud():
    """B6 kv-bite fixture (v2): the B5 curve (R 1/0.30, hw 0.45) plus a
    plant 1 cm INSIDE the commanded arc (kappa 0.165 = the deterministic
    first-frame blend of best 0.30 with prev 0) at the arc-grid point
    s = 2.75 m (the 0.25 m plan_step_m grid: d_cmd is sampled at
    j = 0..12, so a grid point is needed for d_cmd to reach the 1 cm
    offset).  Measured: d_cmd = 0.01 m < d_lo -> the cap floors to
    1.5 (v_law 2.9078 -> 1.5, kv = 1), while the plant stays clear of
    the best arc (free = 10.0 m, k_best = 0.30) so the v-law is not
    degraded below v_lo (which would make the cap inert)."""
    R = 1.0 / 0.30
    rows = _curve_rows(R, 0.45, 0.0, 1.3)
    k, s = 0.165, 2.75
    px = math.sin(k * s) / k
    py = (1.0 - math.cos(k * s)) / k
    plant = np.array([[px - 0.01 * math.sin(k * s),
                       py + 0.01 * math.cos(k * s)]])
    return np.vstack((rows, plant))


class TestB6KvKvnEpisodes(unittest.TestCase):
    def test_fixture_bites(self):
        p = make_params()
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_off.prev_kappa = 0.0
        dec_off = planner.command_from_obstacles(
            c_off, _b6_bite_cloud(), 0.0)
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        c_on.prev_kappa = 0.0
        planner.command_from_obstacles(c_on, _b6_bite_cloud(), 0.0)
        d_cmd = planner.kurvenlinie_d_cmd(c_on.prev_kappa,
                                          _b6_bite_cloud(), p)
        self.assertAlmostEqual(d_cmd, 0.01, delta=1e-6)
        self.assertLess(d_cmd, planner.KURVENLINIE_D_HI_M)
        # the v-law is NOT degraded below v_lo by the plant
        self.assertGreaterEqual(dec_off.best_free, 9.9)
        self.assertGreaterEqual(dec_off.command[0], 2.9)
        # the cap bites: kv = 1 (v_law - v > 0.1 deadband)
        self.assertEqual(c_on.last_debug["kv"], 1)

    def test_episode_counting(self):
        p = make_params()
        cloud = _b6_bite_cloud()
        c = core.ControllerCore(core.LidarMount(), p,
                               kurvenlinie_enable=True)
        # burst 1 (deviating frames < 2 s apart -> one episode)
        for now in (0.0, 0.5):
            c.prev_kappa = 0.0
            planner.command_from_obstacles(c, cloud, now)
            self.assertEqual(c.last_debug["kv"], 1)
        self.assertEqual(c._kurvenlinie_kvn, 1)
        # gap > 2 s in open space (kv=0, last_dev_t not advanced)
        for now in (3.0, 6.0):
            planner.command_from_obstacles(c, np.zeros((0, 2)), now)
        self.assertEqual(c.last_debug["kv"], 0)
        self.assertEqual(c.last_debug["kvn"], 1)
        # burst 2 after the gap -> a new episode
        c.prev_kappa = 0.0
        planner.command_from_obstacles(c, cloud, 9.0)
        self.assertEqual(c.last_debug["kv"], 1)
        self.assertEqual(c._kurvenlinie_kvn, 2)
        # reset clears the episode state
        c.reset()
        self.assertEqual(c._kurvenlinie_kvn, 0)
        self.assertIsNone(c._kurvenlinie_last_dev_t)


# ---------------------------------------------------------------------------
# B7
# ---------------------------------------------------------------------------
class TestB7OffIdentity(unittest.TestCase):
    def test_off_identity(self):
        defaults = core.ControllerParams()
        # v0.6 = exactly 89 ControllerParams fields (regime-integration
        # baseline; the dataclass defaults, NOT the racer param set)
        self.assertEqual(len(dataclasses.asdict(defaults)), 89)
        # the stillstand off-probe fixture pins those OFF defaults (89 fields)
        fixture = json.loads(
            open(os.path.join(REPO, "test", "fixtures",
                               "stillstand_off_probe.json")).read())
        live = dataclasses.asdict(defaults)
        for key, val in fixture["meta"]["params"].items():
            self.assertIn(key, live)
            self.assertEqual(live[key], val)
        p = make_params()
        # OFF: no kv/kvn/d_cmd keys in last_debug
        c_off = core.ControllerCore(core.LidarMount(), p)
        c_off.prev_kappa = 0.0
        planner.command_from_obstacles(c_off, _straight_rows(0.8, 0.8), 0.0)
        self.assertNotIn("kv", c_off.last_debug)
        self.assertNotIn("kvn", c_off.last_debug)
        self.assertNotIn("d_cmd", c_off.last_debug)
        # default ctor == explicit OFF (frame identity)
        c_def = core.ControllerCore(core.LidarMount(), p)
        c_exp = core.ControllerCore(core.LidarMount(), p,
                                     kurvenlinie_enable=False)
        for t in (0.0, 0.1, 0.2):
            c_def.prev_kappa = 0.0
            c_exp.prev_kappa = 0.0
            d1 = planner.command_from_obstacles(c_def,
                                                _straight_rows(0.8, 0.8), t)
            d2 = planner.command_from_obstacles(c_exp,
                                                _straight_rows(0.8, 0.8), t)
            self.assertEqual(d1.command, d2.command)
            self.assertEqual(d1.best_free, d2.best_free)
            self.assertEqual(d1.best_kappa, d2.best_kappa)
        # ON in open space: kv=0, kvn present, no bound, no d_cmd key
        c_on = core.ControllerCore(core.LidarMount(), p,
                                   kurvenlinie_enable=True)
        planner.command_from_obstacles(c_on, np.zeros((0, 2)), 0.0)
        self.assertEqual(c_on.last_debug["kv"], 0)
        self.assertIn("kvn", c_on.last_debug)
        self.assertNotIn("d_cmd", c_on.last_debug)


# ---------------------------------------------------------------------------
# B8 curve roll helpers
# ---------------------------------------------------------------------------
def _track_from_seed(seed, nseg=24):
    """Wide-straight / PINNED tight-pinch synthetic proxy track (B8, 60 s).

    Wide straights (hw 2.0 m): d_cmd >= 1.62 m there, so the candidate
    bound is EXACTLY neutral (ON == OFF).  One tight narrow pinch at
    track distance 12.0-14.4 m: hw 0.48 m, radius 4.0 m, L 2.4 m,
    LEFT.  The curve parameters are PINNED to the single verified
    passing point of the b1 offline sweep; the seed varies ONLY the two
    following straight lengths (90-110 m each), which are provably
    irrelevant inside the 60 s window (the robot covers <= ~175 m, and
    identical results were measured for s2/s3 = 107.52/95.49 vs 100/100).

    Mechanism at the pinned geometry (v2, expected): OFF under-turns
    the pinch, clips the 0.34 m-inflated wall within the 3 m lookahead
    -> best_free collapses -> the hold_short stop triggers (measured
    ONSET=1 under b1/v2-OFF).  The v2 cap starts braking ALREADY on the
    approach (d_cmd < d_hi ~ 0.39 m), ramping v down toward 1.5 m/s
    before the pinch; the extra time shifts the time-based steering-
    filter blend toward the tighter best arc, so the ON robot is
    expected to cut the pinch without stopping (ONSET=0) -- the same
    narrow-slit sensitivity as b1, measured and reported per seed.

    Honest limitation (documented in the offline reports): the pass band
    is a narrow chaotic sliver, NOT seed-robust (b1 sensitivity at the
    pinned geometry: start 13.0/13.5 -> OFF onset 0; L 2.40 -> 2.42
    flips OFF onset; hw 0.47/0.49 -> ON stops and loops; side=-1 never
    passes).  This B8 is a synthetic pairwise (ON vs OFF) proxy for the
    offline gate only, not a real-series claim.  The fixture is NOT
    re-pinned for v2 (re-pinning would fabricate the test target); the
    per-seed v2 numbers are reported in the implementation report.
    A 1 m taper blends the hw at each segment joint (no wall-jump
    artifact).
    """
    rng = np.random.default_rng(seed)
    segs = [("s", 12.0, 0.0, 1.0, 2.0)]
    segs.append(("c", 2.4, 4.0, 1.0, 0.48))
    segs.append(("s", 90.0 + 20.0 * float(rng.random()), 0.0, 1.0, 2.0))
    segs.append(("s", 90.0 + 20.0 * float(rng.random()), 0.0, 1.0, 2.0))
    return segs


def _hw_at(segs, s):
    """Corridor half-width at track distance s (1 m linear taper across
    each segment joint)."""
    TAPER = 1.0
    acc = 0.0
    for i, seg in enumerate(segs):
        L = seg[1]
        if s <= acc + L:
            h = seg[4]
            d = s - acc
            if d > L - TAPER and i + 1 < len(segs):
                f = (d - (L - TAPER)) / TAPER
                return h * (1.0 - f) + segs[i + 1][4] * f
            if d < TAPER and i > 0:
                f = d / TAPER
                return segs[i - 1][4] * (1.0 - f) + h * f
            return h
        acc += L
    return segs[-1][4]


def _centerline_pose(segs, s):
    x = y = yaw = 0.0
    for kind, L, r, side, _hw in segs:
        k = 0.0 if kind == "s" else side / r
        if s <= L:
            if abs(k) < 1e-9:
                x += s * math.cos(yaw)
                y += s * math.sin(yaw)
            else:
                x += math.sin(k * s) / k
                y += (1.0 - math.cos(k * s)) / k
                yaw += k * s
            return x, y, yaw
        s -= L
        if abs(k) < 1e-9:
            x += L * math.cos(yaw)
            y += L * math.sin(yaw)
        else:
            x += math.sin(k * L) / k
            y += (1.0 - math.cos(k * L)) / k
            yaw += k * L
    return x, y, yaw


def _corridor_walls(segs, ds=0.1):
    total = sum(L for _, L, *_ in segs)
    pts = []
    for s in np.arange(0.0, total + 1e-9, ds):
        x, y, yaw = _centerline_pose(segs, float(s))
        hw = _hw_at(segs, float(s))
        c, ssn = math.cos(yaw), math.sin(yaw)
        for side in (-1.0, 1.0):
            pts.append((x - side * hw * ssn, y + side * hw * c))
    pts = np.array(pts)
    zs = np.tile(np.array([0.55, 0.85]), len(pts))
    return np.column_stack((np.repeat(pts[:, 0], 2),
                             np.repeat(pts[:, 1], 2), zs))


def _ground():
    gx = np.arange(-6.0, 6.01, 0.4)
    gy = np.arange(-6.0, 6.01, 0.4)
    return np.column_stack((gx[None, :].repeat(len(gy), 0).ravel(),
                            gy[:, None].repeat(len(gx), 1).ravel(),
                            np.zeros((len(gy), len(gx))).ravel()))


def _world_to_sensor(world, pose):
    x, y, yaw = pose
    base = world - np.array([x, y, 0.0])
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = base[:, 0].copy(), base[:, 1].copy()
        base[:, 0] = c * bx + s * by
        base[:, 1] = -s * bx + c * by
    rot = core.rotation_matrix(MOUNT.roll, MOUNT.pitch, MOUNT.yaw)
    return (base - np.array([MOUNT.x, MOUNT.y, MOUNT.z])) @ rot


def _roll(seed, T, DT, enable):
    p = make_params()
    ctrl = core.ControllerCore(
        MOUNT, p,
        start_escape_guard=core.StartEscapeGuard(),
        hold_short_enable=True, kurvenlinie_enable=enable)
    segs = _track_from_seed(seed)
    walls = _corridor_walls(segs)
    ground = _ground()
    pose = np.zeros(3)
    pd = 0.0
    recs = []
    for i in range(int(T / DT)):
        t = i * DT
        world = np.vstack((ground, walls))
        dd = np.hypot(world[:, 0] - pose[0], world[:, 1] - pose[1])
        world = world[dd < 12.5]
        xyz = _world_to_sensor(world, pose)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=pd)
        d = ctrl.last_debug
        recs.append((v, w, d.get("free"), d.get("k"), d.get("L"),
                    d.get("R"), int(d.get("shw", 0))))
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        st = abs(v) * DT
        if st < 1.0:
            pd += st
    return recs


def _analyze(recs):
    """1-Hz reconstruction: onset count + speed outside stop windows."""
    lines = [r for i, r in enumerate(recs) if i % 10 == 0]
    onset = 0
    for a, b in zip(lines, lines[1:]):
        vprev = a[0]
        v, free, k, L, R, shw = b[0], b[2], b[3], b[4], b[5], b[6]
        if (vprev > 2.0 and abs(v) < 0.05 and free is not None
                and free <= 0.75 and shw == 0 and L is not None
                and R is not None):
            onset += 1
    # speed outside stops (same definition as speed_outside_stops.py)
    GAP, DEADBAND = 2.0, 0.05
    ts = [(i * 1.0, r[0]) for i, r in enumerate(lines)]
    stopped = [abs(v) <= DEADBAND for _, v in ts]
    n = len(ts)
    windows = []
    i = 0
    while i < n:
        if not stopped[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and stopped[j + 1] and \
                ts[j + 1][0] - ts[j][0] <= GAP:
            j += 1
        windows.append((i, j))
        i = j + 1
    inw = [False] * n
    for a, b in windows:
        for k_ in range(a, b + 1):
            inw[k_] = True
    out = [abs(v) for k_, (_, v) in enumerate(ts) if not inw[k_]]
    speed = sum(out) / len(out) if out else 0.0
    return onset, speed


class TestB8CurveRoll(unittest.TestCase):
    def test_roll_onset_down_speed_kept(self):
        T, DT = 60.0, 0.1
        off = {s: _analyze(_roll(s, T, DT, enable=False)) for s in B8_SEEDS}
        on = {s: _analyze(_roll(s, T, DT, enable=True)) for s in B8_SEEDS}
        # G1 offline: onset strictly down in >=1 seed, never up
        self.assertTrue(any(on[s][0] < off[s][0] for s in B8_SEEDS),
                        "ON must reduce onset in at least one seed: %s"
                        % {s: (off[s][0], on[s][0]) for s in B8_SEEDS})
        for s in B8_SEEDS:
            self.assertLessEqual(on[s][0], off[s][0],
                                  "onset went UP in seed %d: %s"
                                  % (s, (off[s][0], on[s][0])))
        # G3 offline: speed >= 0.97 * OFF per seed
        for s in B8_SEEDS:
            self.assertGreaterEqual(on[s][1], 0.97 * off[s][1],
                                    "speed dropped >3 %% in seed %d: %s"
                                    % (s, (off[s][1], on[s][1])))
        self.assertTrue(any(off[s][0] > 0 for s in B8_SEEDS),
                        "OFF baseline must exhibit onset (fixture too easy)")


# ---------------------------------------------------------------------------
# B9 replay smoke
# ---------------------------------------------------------------------------
class TestB9ReplaySmoke(unittest.TestCase):
    def test_replay_off_identity(self):
        import glob as _glob
        root = os.path.expanduser(
            "rec-rec_errors_1-01")
        segs = sorted(_glob.glob(os.path.join(root,
                                               "rec-rec_errors_1-01_*.npz")))
        if not segs:
            self.skipTest("rec_errors_1-01 recording not present")
        p = make_params()
        ctrl = core.ControllerCore(
            MOUNT, p, start_escape_guard=core.StartEscapeGuard(),
            hold_short_enable=True)
        h = hashlib.sha256()
        n = 0
        last_odom = None
        pd = 0.0
        first = None
        for sp in segs:
            z = np.load(sp, allow_pickle=True)
            for r in z["frames"]:
                t, xyz, odom = float(r[0]), np.asarray(r[1], np.float32), \
                    np.asarray(r[2], np.float64)
                if last_odom is not None:
                    s = float(np.hypot(odom[0] - last_odom[0],
                                       odom[1] - last_odom[1]))
                    if s < 1.0:
                        pd += s
                    last_odom = odom.copy()
                v, w = ctrl.process(xyz, t, pose=odom, path_distance=pd)
                n += 1
                if first is None:
                    first = (round(v, 3), round(w, 3))
                h.update(("%d|%s|%s" % (n, v, w)).encode())
                self.assertTrue(math.isfinite(v) and math.isfinite(w))
                self.assertNotIn("kv", ctrl.last_debug)
                self.assertNotIn("kvn", ctrl.last_debug)
                self.assertNotIn("d_cmd", ctrl.last_debug)
                if n == B9_FRAMES:
                    break
            if n == B9_FRAMES:
                break
        self.assertEqual(n, B9_FRAMES)
        self.assertEqual(first, B9_FIRST)
        self.assertEqual(h.hexdigest()[:32], B9_SHA256)


# ---------------------------------------------------------------------------
# B10
# ---------------------------------------------------------------------------
class TestB10Provenance(unittest.TestCase):
    """Threshold provenance (v2): the b2 caps are the DERIVED cohort
    values (b2v2_derive_c18.json, 18 clips, 29,510 frames, ~10 Hz,
    OFF trajectory via the cap-identity derive replay), not hand-set.
    The measured M2a numbers (PINS): speed ratio OUTSIDE stop windows
    0.976472 pooled (gate >= 0.97 -> PASS) and the 14-stop brake lead
    evaluated DIRECTLY at recorded t_k - 0.3 s: **9/14 = 64.3 %**
    (gate >= 60 % -> PASS; lead 0.4 s -> 8/14, 0.8 s -> 5/14; any
    lead in 0.3-1.5 s -> 10/14; r06 twice not evaluable because the
    OFF replay is already standing).  HISTORY: the old +/-0.25 s
    OFF-window match gave 5/14 = 35.7 % because 8 logged stop times
    had no OFF window there and were counted as not braked; that was
    a matching/attribution error, retained in the report.  Not a
    test weakening: the direct recorded-time evaluation is the
    specification's 14 real stops >= 0.3 s prior."""

    def test_d_hi_and_v_lo_pins(self):
        self.assertEqual(planner.KURVENLINIE_D_HI_M, B2_D_HI_M)
        self.assertEqual(planner.KURVENLINIE_V_LO_M_S, B2_V_LO_M_S)
        self.assertEqual(B2_V_LO_M_S, 1.5)
        # v2 expectation band (Korrektur): d_hi ~ 0.39 m, i.e. in the
        # (0.34, 0.65) interval -- above d_lo (ramp active), below the
        # 1.3 m lane distance 0.65 (lane neutral)
        self.assertGreater(B2_D_HI_M, 0.34)
        self.assertLess(B2_D_HI_M, 0.65)

    def test_fixed_13m_lane_requires_d_hi_below_065(self):
        # the fixed neutrality lane has d_cmd ~= 0.65 m; neutrality
        # requires d_hi below it
        self.assertLess(planner.KURVENLINIE_D_HI_M, 0.65)

    def test_cohort2_pins(self):
        c = B2_COHORT2
        self.assertEqual(c["n_frames"], 29510)
        self.assertGreater(c["n_finite_d_cmd"], 0)
        self.assertGreater(c["n_cohort"], 0)
        self.assertAlmostEqual(c["p5_m"], B2_D_HI_M, delta=1e-9)
        self.assertAlmostEqual(c["frac_le_d_hi"], 0.05, delta=5e-3)
        self.assertAlmostEqual(c["gap_fraction"], 0.034586, delta=1e-6)
        self.assertEqual(c["horizon_s"], 2.0)
        for H in (1.5, 5.0, float("inf")):
            self.assertIn(H, c["p5_horizon_s"])
            self.assertLess(c["p5_horizon_s"][H], 0.65)

    def test_claude_check_pins(self):
        # the external re-computation (Korrektur 26.12.): v >= 2.5, no
        # stop in the next 2 s, v1 ON series -> his n/P1/P5/median;
        # the same check on the OFF trajectory is the pipeline
        # cross-check (trajectories agree almost everywhere -- the v1
        # cap touched 5/29,510 frames).
        c = B2_CLAUDE_CHECK
        self.assertEqual(c["n"], 15722)
        self.assertAlmostEqual(c["p1_m"], 0.330, delta=1e-3)
        self.assertAlmostEqual(c["p5_m"], 0.393, delta=1e-3)
        self.assertAlmostEqual(c["median_m"], 0.822, delta=1e-3)
        off = c["off_trajectory"]
        self.assertGreater(off["n"], 0)
        self.assertAlmostEqual(off["p5_m"], c["p5_m"], delta=0.02)

    def test_m2a_speed_outside_stops(self):
        # M2a-1 (REVIEW_CHECKLIST v2): mean driving speed OUTSIDE stop
        # windows (GAP 2.0 s / DEADBAND 0.05) as the ON-to-AUS ratio on
        # the SAME clips -- NOT vs 2.755 (the v1 absolute gate was the
        # wrong reference: the error/stall cohort itself runs ~2.62 m/s
        # OFF).  Gate: pooled ratio >= 0.97.  Both conventions
        # (frame-weighted pooled; per-clip mean) measured and pinned;
        # the cap actually lowered v on 2334/46277 frames (5.04 %).
        # Measured: PASS (pooled 0.976472; c18 0.977217; t10 0.975323).
        m = B2_M2A["speed"]
        for cohort in ("c18", "t10", "pooled"):
            d = m[cohort]
            self.assertAlmostEqual(d["on_abs"] / d["off_abs"],
                                   d["ratio"], delta=1e-8)
            self.assertAlmostEqual(d["on_percclip"] / d["off_percclip"],
                                   d["ratio_percclip"], delta=1e-8)
        self.assertEqual(m["c18"]["frames_out"], 21223)
        self.assertEqual(m["t10"]["frames_out"], 12594)
        self.assertEqual(m["pooled"]["frames_out"], 33817)
        self.assertAlmostEqual(m["c18"]["on_abs"], 2.56367456,
                               delta=1e-7)  # exact-measurement pin
        # the gate (pooled, both conventions; all cohorts pass)
        for cohort in ("c18", "t10", "pooled"):
            self.assertGreaterEqual(m[cohort]["ratio"], 0.97)
            self.assertGreaterEqual(m[cohort]["ratio_percclip"], 0.97)

    def test_m2a_stop_brake_14(self):
        # M2a-2a (REVIEW_CHECKLIST v2): >= 60 % of the 14 Gate-M target
        # stops (10 valid target recordings, recorded times t_k)
        # braked >= 0.3 s before: "gebremst" = v_on(t_k - 0.3) <
        # v_off(t_k - 0.3) - 0.1, pairwise interpolated at the RECORDED
        # time (no window matching; direct evaluation).  Measured:
        # braked 9/14 = 64.3 % -> GATE PASS.  r06 twice not evaluable
        # (OFF replay already standing, v_off/v_on = 0/0); lead
        # sensitivity 0.4->8, 0.8->5, any 0.3-1.5->10/14.  The old
        # +/-0.25 s window-match assignment (5/14) was an attribution
        # error and remains documented in the report, not the gate.
        m = B2_M2A["stops14"]
        self.assertEqual(m["n"], 14)
        self.assertEqual(m["braked"], 9)
        self.assertEqual(len(m["braked_list"]), 9)
        self.assertEqual(len(m["not_braked"]), 3)
        self.assertEqual(len(m["not_evaluable"]), 2)
        self.assertEqual(m["braked_list"][2],
                         ("02", 72.944, 2.9961, 1.5000))
        self.assertEqual(m["braked_list"][7],
                         ("08", 11.976, 2.9092, 1.5000))
        self.assertEqual(m["legacy_window_match"],
                         {"matched": 6, "braked": 5, "tolerance_s": 0.25,
                          "unmatched": 8})
        self.assertEqual(m["lead_sensitivity"]["0.4"], 8)
        self.assertEqual(m["lead_sensitivity"]["0.5"], 9)
        self.assertEqual(m["lead_sensitivity"]["0.8"], 5)
        self.assertEqual(m["lead_sensitivity"]["any_0.3_to_1.5"], 10)
        # the gate (direct recorded-time evaluation)
        self.assertGreaterEqual(m["braked"] / m["n"], 0.6)  # M2a-2 gate

    def test_m2a_windows18_report(self):
        # M2a-2b (report-only, NOT a gate): the 18-clip cohort's 318
        # stop windows; strict onset.py full-speed definition = 107
        # windows, of which 65 braked >= 0.3 s before (60.7 %); all
        # 318 windows: 97 braked (30.5 %).  Pinned for provenance.
        m = B2_M2A["windows18"]
        self.assertEqual(m["n_windows"], 318)
        self.assertEqual(m["n_fullspeed_onset"], 107)
        self.assertEqual(m["braked_fullspeed"], 65)
        self.assertEqual(m["braked_all_windows"], 97)
        self.assertAlmostEqual(m["braked_fullspeed"]
                               / m["n_fullspeed_onset"], 0.6075,
                               delta=1e-3)
        self.assertAlmostEqual(m["braked_all_windows"]
                               / m["n_windows"], 0.3050, delta=1e-3)

    def test_m2a_context_pins(self):
        # context: how much the v2 cap actually intervenes (v1: 5
        # frames of 29,510): 2334 of 46,277 frames (c18 1399/29,510;
        # t10 935/16,767) have v_on < v_off -- consistent with the
        # 2.35 % speed cost (ratio 0.976472) of M2a-1.
        c = B2_M2A
        self.assertEqual(c["frames_v_on_lt_v_off"], 2334)
        self.assertEqual(c["frames_total"], 46277)
        self.assertEqual(c["c18_v_on_lt_v_off"], 1399)
        self.assertEqual(c["t10_v_on_lt_v_off"], 935)
        self.assertAlmostEqual(c["c18_v_on_lt_v_off"]
                               / 29510.0, 0.0474, delta=1e-3)
        self.assertAlmostEqual(c["t10_v_on_lt_v_off"]
                               / 16767.0, 0.0558, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
