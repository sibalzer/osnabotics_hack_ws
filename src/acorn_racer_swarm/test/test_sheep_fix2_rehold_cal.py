#!/usr/bin/env python3
"""v0.7.1 FIX2 re-hold calibration, telemetry and lifecycle contract
(RED on the rest-match base).

Pre-registered tests of the v0.7.1 FIX2 plan: T1 real-valued re-hold
LOTO calibration on Train pairs, T2 oblique 20-60 deg in-place
rotation, T3 gate telemetry (ON-only keys), the T5-style OFF key set,
the lifecycle edge pins (reset / anchor expiry / missing reference /
split clusters), the large-cloud benchmark and the ControllerParams
pin.  The external fixtures are provided by environment variable
(never committed; no fixture path, seed or binary data in this
file's comments):

    ACORN_FIX2_REALVAL_PAIRS  the real-valued Train pair fixture
        (object array of 476 rows; per row: run label, object
        centroid, object frame count, track span s, total robot
        movement of the track m, reference frame index, pair frame
        index, robot pose delta m, robot yaw delta rad, object
        common-point offset vs the reference m (NaN = the two
        frames share no common point), one-direction retained
        fraction current->reference, point-count ratio, pair and
        reference point counts).
    ACORN_FIX2_T2_CLOUD       a real Train donor cloud (n x 3 world
        points, the T2 oblique-rotation scene body).

Without a fixture the corresponding test skips cleanly (T1/T2 only);
the rest of the file runs on the base.

T1  real Train pairs: the static/moving class partition (object
    common-point offset: static <= 5 cm, gray 5-10 cm, moving >= 10
    cm, no-common-point separate), the pose/yaw-shift selection
    (re-hold fraction on a shift >= 0.30 m or >= 20 deg, same-pose
    0.80 otherwise), the >= 50 % PASS requirement on the static
    buckets (dpose >= 0.3 / >= 0.5 / >= 1.0 m and same-pose), zero
    false accepts on moving/gray/no-common, the constant band pins
    (re-hold fraction in [0.55, 0.58), count gate in [0.30, 0.35],
    same-pose fraction 0.80) and the leave-one-track-out folds
    (report-only: 4 disjoint holdouts over the sorted run labels,
    vacuous folds allowed; no Test-/Selection-/Quarantine run may
    be present in the fixture).
T2  oblique in-place rotation: an in-place robot rotation does not
    change the world cloud, so the angle enters ONLY through the
    pose/yaw-shift argument of the 4-arg rest-match contract (no
    cloud rotation).  Boundary legs (disjoint-shift kept-point
    clouds, the exact k/N retained-fraction legs) pin the 19/20 deg
    same-pose boundary (trennscharf: PASS at 20 deg on the re-hold
    fraction, REJECT at 19 deg on 0.80) and the re-hold floor; the
    full jittered cloud passes at every angle in 19-60 deg; a
    disjointly displaced moving control rejects at every angle.
    The donor self-checks (jittered identity f=1.0, disjoint
    f=0.0, exact k/N kept legs) run through the test-local match
    mirror and are GREEN by construction.
T3  gate telemetry: the stationary same-spot scene (ground +
    jittered sheeplike box at the anchor, robot pose pinned at the
    origin, no walls) with the rest switch OFF (the pinned 20-key
    debug union = the 18-key base reference union + shdh + shpr,
    one full 15.0 s wait plus two halved re-latches, no telemetry
    keys) and ON (the 26-key union = 20 OFF keys + shsx + the five
    ON-only telemetry keys rest_f_cur / rest_ratio / ref_n / cur_n /
    rest_verdict; rest_verdict 1 = rest object (suppressed), 0 =
    not; every shsx frame carries all five with verdict 1; value
    domains on every frame with ref_n >= 1).  OFF pins the
    bit-identical legacy path; ON pins the documented limit
    (a continuously identical stationary cloud stays the rest
    object: exactly one full 15.0 s wait).
T4  the switch-OFF debug key union over the run_16 fixture (400
    frames) must equal the pinned base reference key union
    (off_bit_identical_reference.json): the OFF path stays
    bit-identical, no new keys.
L   lifecycle: the fifteen Fix2 rest states are reset by reset()
    (sentinel-seeded controller vs a fresh snapshot), cleared by an
    anchor-expiry observation (the anchor stamped 92 s in the past
    against the 90 s window), fail-closed taint on pts=None /
    empty point clusters (the reference stays untouched), a missing
    reference stays missing (the pre-Fix2 base adopts the first-
    seen cluster as reference -- the RED discriminator) with no
    suppression, and a split anchor-near cluster set (1 -> 2
    clusters) taints after a clean baseline frame.
B   benchmark: the 4-arg rest match over large point clouds
    (1728x1728, 1728x576, 144x576) in a subprocess.  The large case
    must not grow the process high-water RSS by more than 10 MB
    (the full 1728x1728 distance matrix is ~24 MB per copy --
    chunk it); the runtime is reported, not asserted (soft,
    non-flaky, ~15 ms reference on this machine).  Structural
    pin: no rclpy import in the match path (behavior/core).
P   ControllerParams keeps exactly 91 fields; the rest switch stays
    a constructor-only keyword (not a parameter field).

RED map on the rest-match base: T1 (the re-hold-fraction band pin
fails on the 0.80 fallback; the static bucket PASS rates fall below
50 % under the 0.80/0.50 gates), T2 (the 4-arg rest-match
signature is still the 2-arg pre-Fix2 one -- the donor self-checks
pass), T3-ON (the five ON-only telemetry keys are missing), the
lifecycle tests (the fifteen rest states / the rolling monitor are
missing; missing-reference additionally discriminates on the base
reference adoption), B (the base materialises the full large-matrix
temporaries, high-water RSS growth > 10 MB).  GREEN on the base:
T1 completeness/data pins + same-pose 0.80, T2 self-checks, T3-OFF,
T4, P, and the run_16 Test_01 OFF leg + SAT/Gap numbers (test_
sheep_prehold_relatch.py).

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_fix2_rehold_cal.py

Wall time ~15-20 s single-threaded (the T3/T4 scenes dominate).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_TESTDIR = Path(__file__).resolve().parent
for _p in (str(_SCRIPTS), str(_TESTDIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import behavior  # noqa: E402
import core  # noqa: E402
import test_sheep_static_rehold as rehold_mod  # noqa: E402
import test_sheep_fix2_motion_entry as me_mod  # noqa: E402

DT = me_mod.DT                       # 0.1 s synthetic clock
ANCHOR_X, ANCHOR_Y = me_mod.ANCHOR_X, me_mod.ANCHOR_Y
SHEEP_XS, SHEEP_YS = me_mod.SHEEP_XS, me_mod.SHEEP_YS
BOX_XS, BOX_YS = me_mod.BOX_XS, me_mod.BOX_YS
H1_RELEASE = me_mod.H1_RELEASE       # the halt-1 timeout release time

# External fixtures (environment variable names only; the files are
# provided externally and never committed).
REALVAL_PAIRS_ENV = "ACORN_FIX2_REALVAL_PAIRS"
T2_CLOUD_ENV = "ACORN_FIX2_T2_CLOUD"

# The canonical run labels of the real-valued Train corpus (21
# labels; the fixture carries 20 of them -- no Test/Selection/
# Quarantine run may be present).
CANONICAL_RUNS = frozenset((
    "b1b-02", "b1b-03", "b1b-04",
    "b2-01", "b2-02", "b2-04",
    "b3-01", "b3-03", "b3-04",
    "b4r-01", "b4r-02", "b4r-03", "b4r-04",
    "b5-01", "b5-02", "b5-03", "b5-04",
    "b6-01", "b6-02", "b6-03", "b6-04",
))

# T1 class partition (object common-point offset vs the reference, m)
# and the pose/yaw-shift selection thresholds.
STATIC_MAX_OFFSET = 0.05
GRAY_MAX_OFFSET = 0.10
SHIFT_DPOSE = 0.30
SHIFT_DEG = 20.0
SAME_POSE_FRACTION = 0.80

# The Fix2 rest states the lifecycle contract pins (fifteen).
REST_STATE_NAMES = (
    "_sheep_static_rest_taint",
    "_sheep_static_rest_anchor_pose",
    "_sheep_static_rest_hist",
    "_sheep_static_rest_static_frames",
    "_sheep_static_rest_prev_present",
    "_sheep_static_rest_seen_t",
    "_sheep_static_rest_prev_n",
    "_sheep_static_rest_growth_hits",
    "_sheep_static_rest_prev_cluster_count",
    "_sheep_static_rest_frame_ok",
    "_sheep_static_rest_verdict",
    "_sheep_static_rest_f_cur",
    "_sheep_static_rest_ratio",
    "_sheep_static_rest_ref_n",
    "_sheep_static_rest_cur_n",
)

# The ON-only gate telemetry keys (T3 contract; rest_verdict: 1 =
# rest object (suppressed), 0 = not).
TELEMETRY_KEYS = ("rest_f_cur", "rest_ratio", "ref_n", "cur_n",
                  "rest_verdict")
_OFF_REFERENCE_PATH = _TESTDIR / "off_bit_identical_reference.json"


def _off_reference_key_union() -> set:
    with open(_OFF_REFERENCE_PATH) as fh:
        ref = json.load(fh)
    return set().union(*(e["dbg"].keys() for e in ref["frames"]))


def _jittered_box(i: int, seed0: int) -> np.ndarray:
    """The T3 scene body: the sheeplike box at the anchor with the
    per-frame measured-noise realisation (world frame)."""
    return me_mod._jittered(
        rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS),
        seed0 + i)


def _run_t3_scene(n_frames: int, switches: dict,
                  seed0: int = 0xB210) -> list:
    """The stationary same-spot scene: ground + the jittered
    sheeplike box at the anchor, robot pose PINNED at the origin, no
    walls (the documented limit scene, switches parameterised)."""
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False
    params.sheep_min_path = 0.0
    ctrl = core.ControllerCore(mount, params, **switches)
    pose = np.zeros(3)
    path_distance = 0.0
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((rehold_mod.ground_world(pose),
                          _jittered_box(i, seed0)))
        xyz = rehold_mod.world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose,
                            path_distance=path_distance)
        records.append({"i": i, "t": t, "v": float(v), "w": float(w),
                        "dbg": dict(ctrl.last_debug)})
    return records


# ----------------------------------------------------------------------
# T1 helpers (real-valued pair rows)
# ----------------------------------------------------------------------

def _pair_class(off) -> str:
    """The static/moving class of a pair row from its object common-
    point offset (NaN = the frames share no common point)."""
    if off != off:
        return "nocommon"
    if off <= STATIC_MAX_OFFSET:
        return "static"
    if off < GRAY_MAX_OFFSET:
        return "gray"
    return "moving"


def _is_shifted(row) -> bool:
    """shifted := dpose >= 0.30 m or dyaw >= 20 deg (the pose/yaw
    shift that selects the re-hold fraction)."""
    return bool(float(row[7]) >= SHIFT_DPOSE
                or math.degrees(float(row[8])) >= SHIFT_DEG)


def _pass_decision(row, fr: float, cl: float) -> bool:
    """The pre-registered gate decision on one real pair row: the
    re-hold fraction applies only on a pose/yaw shift, otherwise the
    same-pose fraction; PASS := f_cur >= the selected fraction AND
    ratio >= the count gate (1e-12 slack for float round-trips)."""
    frac = fr if _is_shifted(row) else SAME_POSE_FRACTION
    f = float(row[10])
    ratio = float(row[11])
    return bool(f >= frac - 1e-12 and ratio >= cl - 1e-12)


# ----------------------------------------------------------------------
# T2 helpers (donor cloud scene)
# ----------------------------------------------------------------------

T2_REF_SEED = 0x5102
T2_CUR_SEED0 = 0x5100
T2_SELF_SEED = 0x5101
T2_EPS = 0.05                 # the rest-match tolerance (m)
T2_EPS2 = T2_EPS ** 2
T2_KEPT = (321, 378, 398)     # the kept-point legs (exact k/N)


def _match_fraction(cur: np.ndarray, ref: np.ndarray) -> float:
    """The test-local one-direction retained fraction (current ->
    reference, the 5 cm shell) -- the mirror of the production match
    semantics, used for the donor self-checks only."""
    if cur.size == 0 or ref.size == 0:
        return 0.0
    diff = cur[:, None, :] - ref[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    return float((d2.min(axis=1) <= T2_EPS2).mean())


def _kept_cloud(donor: np.ndarray, k: int, shift: np.ndarray) -> np.ndarray:
    """k donor points kept on the grid, the rest disjointly shifted
    (the exact k/N retained-fraction leg cloud, no jitter)."""
    return np.vstack((donor[:k], donor[k:] + shift))


class SheepFix2ReholdCalTests(unittest.TestCase):
    """The v0.7.1 FIX2 re-hold calibration, telemetry and lifecycle
    contract (RED on the rest-match base)."""

    # ------------------------------------------------------------------
    # T1. Real-valued re-hold LOTO calibration on Train pairs
    # ------------------------------------------------------------------

    def test_01_rehold_loto_static_calibration(self):
        p = os.environ.get(REALVAL_PAIRS_ENV)
        if not p:
            self.skipTest(
                "the real-valued Train pair fixture is not provided "
                "via the external environment (the T1 calibration "
                "runs on the fixture only)")
        rows = [list(r) for r in np.load(p, allow_pickle=True)]
        n = len(rows)
        fr = me_mod._fix2_const(
            ("_SHEEP_STATIC_REST_FRACTION_REHOLD", "_FRACTION_REHOLD",
             "_SHEEP_STATIC_REST_FRACTION"))
        cl = me_mod._fix2_const(
            ("_SHEEP_STATIC_REST_COUNT_LO",
             "_SHEEP_STATIC_REST_COUNT_RATIO"))
        ss = me_mod._fix2_const(
            ("_SHEEP_STATIC_REST_FRACTION_SAME",
             "_SHEEP_STATIC_REST_FRACTION"))
        print("\n=== T1 real-valued re-hold LOTO (n=%d) ===" % n)

        # --- completeness / data pins (GREEN on the base) ---
        counts: dict = {}
        for row in rows:
            cname = _pair_class(float(row[9]))
            counts[cname] = counts.get(cname, 0) + 1
        for name, floor in (("static", 358), ("gray", 50),
                            ("moving", 64), ("nocommon", 4)):
            self.assertGreaterEqual(
                counts.get(name, 0), floor,
                "T1: the fixture must carry >= %d %s pairs; got %d "
                "(fixture drift would vacate the calibration)"
                % (floor, name, counts.get(name, 0)))
        self.assertGreaterEqual(
            n, 476,
            "T1: the fixture must carry >= 476 real pairs; got %d" % n)
        shifted_static = sum(
            1 for row in rows
            if _pair_class(float(row[9])) == "static"
            and _is_shifted(row))
        self.assertGreaterEqual(
            shifted_static, 113,
            "T1: the fixture must carry >= 113 shifted static pairs "
            "(dpose >= 0.30 m or dyaw >= 20 deg); got %d"
            % shifted_static)
        st_dp10 = sum(
            1 for row in rows
            if _pair_class(float(row[9])) == "static"
            and float(row[7]) >= 1.0)
        self.assertGreaterEqual(
            st_dp10, 62,
            "T1: the fixture must carry >= 62 static pairs with "
            "dpose >= 1.0 m (the drive-off re-hold bucket); got %d"
            % st_dp10)
        runs = {row[0] for row in rows}
        self.assertLessEqual(
            runs, CANONICAL_RUNS,
            "T1: runs outside the canonical Train corpus (no "
            "Test/Selection/Quarantine run may be present): %s"
            % (runs - CANONICAL_RUNS,))
        self.assertGreaterEqual(
            len(runs), 20,
            "T1: the fixture must carry >= 20 distinct runs; got %d"
            % len(runs))

        # --- the same-pose fraction stays 0.80 (GREEN on the base) ---
        self.assertIsNotNone(
            ss,
            "T1: the same-pose fraction constant is not discoverable "
            "(_SHEEP_STATIC_REST_FRACTION_SAME / _SHEEP_STATIC_REST_"
            "FRACTION)")
        self.assertAlmostEqual(
            ss, SAME_POSE_FRACTION, delta=1e-9,
            msg="T1: the same-pose gate stays 0.80 (only the shifted "
                "gate moves); got %r" % ss)

        # --- the LOTO band pins (RED on the 0.80/0.50 base) ---
        self.assertIsNotNone(
            fr,
            "T1: the re-hold fraction constant is not discoverable "
            "(_SHEEP_STATIC_REST_FRACTION_REHOLD / _FRACTION_REHOLD "
            "/ _SHEEP_STATIC_REST_FRACTION)")
        self.assertGreaterEqual(
            fr, 0.55 - 1e-12,
            "T1: the re-hold fraction must sit in the LOTO band "
            "[0.55, 0.58); got %r" % fr)
        self.assertLess(
            fr, 0.58 + 1e-12,
            "T1: the re-hold fraction must stay below 0.58 (LOTO "
            "band; the pre-Fix2 0.80 fixed gate rejects a legitimate "
            "re-hold view); got %r" % fr)
        self.assertIsNotNone(
            cl,
            "T1: the count-gate constant is not discoverable "
            "(_SHEEP_STATIC_REST_COUNT_LO / _SHEEP_STATIC_REST_COUNT_"
            "RATIO)")
        self.assertGreaterEqual(
            cl, 0.30 - 1e-12,
            "T1: the count gate must keep the >= 0.05 margin against "
            "the small-residue ratio (gate >= 0.30); got %r" % cl)
        self.assertLessEqual(
            cl, 0.35 + 1e-12,
            "T1: the count gate must stay in the LOTO band (<= 0.35); "
            "got %r" % cl)

        # --- static bucket PASS rates >= 50 % ---
        for label, mask in (
                ("dpose>=0.30 m", lambda r: float(r[7]) >= 0.30),
                ("dpose>=0.50 m", lambda r: float(r[7]) >= 0.50),
                ("dpose>=1.00 m", lambda r: float(r[7]) >= 1.00),
                ("same-pose",
                 lambda r: (float(r[7]) < SHIFT_DPOSE
                            and math.degrees(float(r[8]))
                            < SHIFT_DEG))):
            sel = [row for row in rows
                   if _pair_class(float(row[9])) == "static"
                   and mask(row)]
            npass = sum(1 for row in sel if _pass_decision(row, fr, cl))
            frac = npass / len(sel) if sel else 0.0
            print("  T1 static %-14s n=%3d PASS=%3d (%.1f %%)"
                  % (label, len(sel), npass, 100.0 * frac))
            self.assertGreaterEqual(
                frac, 0.50 - 1e-12,
                "T1: the static %s re-hold view must PASS at >= 50 %% "
                "(the registered LOTO requirement for the fr=%r / "
                "cl=%r gates); PASS %d/%d"
                % (label, fr, cl, npass, len(sel)))

        # --- zero false accepts on non-static classes ---
        for label in ("moving", "gray", "nocommon"):
            sel = [row for row in rows
                   if _pair_class(float(row[9])) == label]
            npass = sum(1 for row in sel if _pass_decision(row, fr, cl))
            print("  T1 %-14s n=%3d PASS=%d (must stay 0)"
                  % (label, len(sel), npass))
            self.assertEqual(
                npass, 0,
                "T1: %d/%d %s pairs PASS the gate (fr=%r cl=%r) -- a "
                "non-static object must NEVER be accepted as the rest "
                "object" % (npass, len(sel), label, fr, cl))

        # --- LOTO folds (report-only; vacuous folds allowed) ---
        runs_sorted = sorted(runs)
        folds = [runs_sorted[i::4] for i in range(4)]
        seen: set = set()
        for i, fold in enumerate(folds):
            self.assertTrue(
                set(fold).isdisjoint(seen),
                "T1: the LOTO holdouts must be disjoint; fold %d "
                "overlaps" % i)
            seen |= set(fold)
        self.assertEqual(
            seen, set(runs),
            "T1: the 4 folds must cover all runs exactly once")
        for i, fold in enumerate(folds):
            train = [row for row in rows if row[0] not in set(fold)]
            nsel = [row for row in train
                    if _pair_class(float(row[9])) == "static"]
            npass = sum(1 for row in nsel if _pass_decision(row, fr, cl))
            nmove = [row for row in train
                     if _pair_class(float(row[9])) == "moving"]
            nmpass = sum(1 for row in nmove
                         if _pass_decision(row, fr, cl))
            print("  T1 LOTO fold %d holdout=%s: train static PASS "
                  "%d/%d, moving false-accepts %d/%d%s"
                  % (i, fold, npass, len(nsel), nmpass, len(nmove),
                     " (vacuous static fold)" if not nsel else ""))

    # ------------------------------------------------------------------
    # T2. Oblique 20-60 deg in-place rotation (4-arg rest match)
    # ------------------------------------------------------------------

    def test_02_oblique_rotation_20_60(self):
        p = os.environ.get(T2_CLOUD_ENV)
        if not p:
            self.skipTest(
                "the real Train donor cloud is not provided via the "
                "external environment (the T2 oblique-rotation scene "
                "runs on the donor only)")
        donor = np.load(p).astype(np.float64)
        self.assertEqual(donor.ndim, 2,
                         "T2: the donor cloud must be a 2-D array; "
                         "got shape %s" % (donor.shape,))
        self.assertEqual(
            donor.shape[1], 3,
            "T2: the donor cloud must carry 3 world coordinates; got "
            "shape %s" % (donor.shape,))
        n = int(donor.shape[0])
        self.assertGreaterEqual(
            n, 300,
            "T2: the donor cloud must carry >= 300 points; got %d" % n)
        span_x = float(donor[:, 0].max() - donor[:, 0].min())
        span_y = float(donor[:, 1].max() - donor[:, 1].min())
        eps = me_mod._fix2_const(("_SHEEP_STATIC_REST_EPS",))
        self.assertIsNotNone(
            eps,
            "T2: the rest-match tolerance constant is not "
            "discoverable (_SHEEP_STATIC_REST_EPS)")
        self.assertAlmostEqual(
            eps, T2_EPS, delta=1e-9,
            msg="T2: the rest-match tolerance stays 5 cm (the donor "
                "legs are calibrated on it); got %r" % eps)
        # The disjoint y-shift (span_y + 0.15 m): a +0.5 m shift is
        # NOT disjoint for a ~1.06 m span and would retain a large
        # positional-overlap fraction.
        shift = np.zeros(3)
        shift[1] = span_y + 0.15
        print("\n=== T2 oblique 20-60 deg in-place rotation (donor "
              "n=%d, span %.3f x %.3f m) ===" % (n, span_x, span_y))

        # --- donor self-checks (GREEN by construction) ---
        self.assertEqual(
            _match_fraction(me_mod._jittered(donor, T2_SELF_SEED), donor),
            1.0,
            "T2: the jittered full donor must be identity-matched "
            "against the clean donor (f=1.0; the 1 cm jitter is far "
            "inside the 5 cm shell)")
        self.assertEqual(
            _match_fraction(
                me_mod._jittered(donor + shift, T2_SELF_SEED), donor),
            0.0,
            "T2: the disjointly shifted donor must match NOTHING "
            "(f=0.0)")
        for k in T2_KEPT:
            self.assertEqual(
                _match_fraction(_kept_cloud(donor, k, shift), donor),
                k / n,
                "T2: the kept-leg cloud must retain EXACTLY k/N "
                "(k=%d, n=%d)" % (k, n))

        # --- the production legs (RED via the 4-arg bridge on the
        #     base: the 2-arg pre-Fix2 signature) ---
        ref_jit = me_mod._jittered(donor, T2_REF_SEED)
        for k in T2_KEPT:
            cur = me_mod._jittered(
                _kept_cloud(donor, k, shift), T2_CUR_SEED0 + k)
            f = _match_fraction(cur, ref_jit)
            self.assertAlmostEqual(
                f, k / n, delta=0.01,
                msg="T2: the jittered kept-leg fraction must sit "
                    "within 1 %% of k/N (k=%d); got %.4f" % (k, f))
        # f_floor: below the whole re-hold band (0.496 < 0.55 <= FR)
        # -> REJECT on the 20 deg shift AND at the 19 deg same-pose
        # gate.
        cur321 = me_mod._jittered(
            _kept_cloud(donor, 321, shift), T2_CUR_SEED0 + 321)
        self.assertFalse(
            me_mod._fix2_rest_match(cur321, ref_jit, 0.0,
                                    math.radians(20.0)),
            "T2: the floor leg (f ~0.496) must REJECT on the 20 deg "
            "shift (below the re-hold band floor 0.55)")
        self.assertFalse(
            me_mod._fix2_rest_match(cur321, ref_jit, 0.0,
                                    math.radians(19.0)),
            "T2: the floor leg must REJECT at 19 deg (the same-pose "
            "0.80 gate decides)")
        # f_pass20: the trennscharf 19/20 deg boundary -- PASS at 20
        # deg on the re-hold fraction, REJECT at 19 deg on 0.80.
        cur378 = me_mod._jittered(
            _kept_cloud(donor, 378, shift), T2_CUR_SEED0 + 378)
        self.assertTrue(
            me_mod._fix2_rest_match(cur378, ref_jit, 0.0,
                                    math.radians(20.0)),
            "T2: the boundary leg (f ~0.587) must PASS on the 20 deg "
            "shift (the re-hold band [0.55, 0.58) admits it at "
            "every in-band fraction)")
        self.assertFalse(
            me_mod._fix2_rest_match(cur378, ref_jit, 0.0,
                                    math.radians(19.0)),
            "T2: the boundary leg must REJECT at 19 deg (the same-"
            "pose 0.80 gate decides; the 19/20 deg boundary is "
            "trennscharf)")
        # f_passall: every angle in the oblique band 20-60 deg.
        cur398 = me_mod._jittered(
            _kept_cloud(donor, 398, shift), T2_CUR_SEED0 + 398)
        for deg in (20.0, 30.0, 45.0, 60.0):
            self.assertTrue(
                me_mod._fix2_rest_match(cur398, ref_jit, 0.0,
                                        math.radians(deg)),
                "T2: the full-band leg (f ~0.623) must PASS on the "
                "%.0f deg shift" % deg)
        self.assertFalse(
            me_mod._fix2_rest_match(cur398, ref_jit, 0.0,
                                    math.radians(19.0)),
            "T2: the full-band leg must REJECT at 19 deg (the same-"
            "pose 0.80 gate decides)")
        # The full jittered cloud: the same stationary object, every
        # angle in 19-60 deg.
        full = me_mod._jittered(donor, T2_CUR_SEED0)
        for deg in (19.0, 20.0, 30.0, 45.0, 60.0):
            self.assertTrue(
                me_mod._fix2_rest_match(full, ref_jit, 0.0,
                                        math.radians(deg)),
                "T2: the full jittered donor (the same stationary "
                "object) must PASS at the %.0f deg in-place rotation"
                % deg)
        # Moving control: the whole body displaced off the reference
        # grid -> f=0.0 -> REJECT at every angle.
        shift_x = np.zeros(3)
        shift_x[0] = span_x + 0.15
        moving = me_mod._jittered(donor + shift_x, T2_CUR_SEED0 + 7)
        self.assertEqual(
            _match_fraction(moving, ref_jit), 0.0,
            "T2: the displaced moving control must match nothing "
            "(f=0.0)")
        for deg in (19.0, 20.0, 30.0, 45.0, 60.0):
            self.assertFalse(
                me_mod._fix2_rest_match(moving, ref_jit, 0.0,
                                        math.radians(deg)),
                "T2: the displaced moving control must REJECT at the "
                "%.0f deg shift (f=0.0)" % deg)
        print("  T2 legs pinned (321 floor / 378 19-20 boundary / 398 "
              "full band / full pass / moving reject)")

    # ------------------------------------------------------------------
    # T3. Gate telemetry: ON-only keys, OFF union pinned
    # ------------------------------------------------------------------

    def test_03_telemetry_on_only_keys(self):
        off_sw = dict(me_mod.SW_REST, sheep_static_rehold_rest_enable=False)
        on_sw = dict(me_mod.SW_REST)
        print("\n=== T3 gate telemetry (OFF vs ON, same-spot "
              "stationary scene) ===")
        off = _run_t3_scene(400, off_sw)
        on = _run_t3_scene(400, on_sw)
        union_off = set().union(*(r["dbg"].keys() for r in off))
        union_on = set().union(*(r["dbg"].keys() for r in on))
        ref_union = _off_reference_key_union()
        print("  OFF union (%d keys): %s"
              % (len(union_off), sorted(union_off)))
        print("  ON  union (%d keys): %s"
              % (len(union_on), sorted(union_on)))

        # --- OFF: exactly the pinned 20-key union (18-key base
        #     reference + the two v0.7 measurement keys), no
        #     telemetry, one full + two halved waits ---
        self.assertEqual(
            union_off, ref_union | {"shdh", "shpr"},
            "T3-OFF: the switch-OFF debug key union must stay exactly "
            "the pinned 20 keys (18-key base reference union + shdh + "
            "shpr); got %s" % sorted(union_off))
        for key in TELEMETRY_KEYS:
            self.assertNotIn(
                key, union_off,
                "T3-OFF: the ON-only telemetry key %s must not appear "
                "with the rest switch OFF" % key)
        eps_off = rehold_mod.wait_episodes(off)
        self.assertEqual(
            len(eps_off), 3,
            "T3-OFF: the jittered same-spot cloud must re-latch "
            "twice after the full wait (the legacy identity gate is "
            "dead on jitter; the OFF path stays bit-identical); "
            "eps=%s" % eps_off)
        d0 = eps_off[0][1] - eps_off[0][0]
        self.assertGreaterEqual(
            d0, 14.5,
            "T3-OFF: the first wait must be the FULL 15.0 s "
            "timeout; got %.2f s" % d0)
        self.assertLessEqual(
            d0, 15.5,
            "T3-OFF: the first wait must end at the 15.0 s timeout; "
            "got %.2f s" % d0)
        d1 = eps_off[1][1] - eps_off[1][0]
        self.assertGreaterEqual(
            d1, 7.0,
            "T3-OFF: the first re-latch must run the halved 7.5 s "
            "timeout; got %.2f s" % d1)
        self.assertLessEqual(
            d1, 7.9,
            "T3-OFF: the first re-latch must end at the halved 7.5 s "
            "timeout; got %.2f s" % d1)
        d2 = eps_off[2][1] - eps_off[2][0]
        self.assertLessEqual(
            d2, 3.0,
            "T3-OFF: the second re-latch must end early on the "
            "leaving trend (the base OFF re-latch structure is one "
            "full + one halved + one short wait; the OFF path stays "
            "bit-identical); got %.2f s" % d2)

        # --- ON: 26-key union, telemetry domains, one full wait ---
        self.assertEqual(
            union_on,
            ref_union | {"shdh", "shpr", "shsx"} | set(TELEMETRY_KEYS),
            "T3-ON: the switch-ON debug key union must be exactly "
            "the 26 keys (20 OFF keys + shsx + the five ON-only "
            "telemetry keys); got %s" % sorted(union_on))
        n_shsx = sum(1 for r in on if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_shsx, 1,
            "T3-ON: the rest gate must visibly suppress the same-spot "
            "re-latch (shsx frames); got 0")
        for r in on:
            if int(r["dbg"].get("shsx", 0)) == 1:
                for key in TELEMETRY_KEYS:
                    self.assertIn(
                        key, r["dbg"],
                        "T3-ON: the telemetry key %s must be present "
                        "on every shsx frame" % key)
                self.assertEqual(
                    int(r["dbg"]["rest_verdict"]), 1,
                    "T3-ON: a suppressed (shsx) frame must carry "
                    "rest_verdict == 1 (1 = rest object / "
                    "suppressed, 0 = not); got %r at t=%.1f"
                    % (r["dbg"]["rest_verdict"], r["t"]))
        for r in on:
            if "ref_n" in r["dbg"] and int(r["dbg"]["ref_n"]) >= 1:
                f = float(r["dbg"]["rest_f_cur"])
                self.assertGreaterEqual(
                    f, 0.0,
                    "T3-ON: rest_f_cur must stay in [0, 1] on a "
                    "ref_n >= 1 frame; got %r at t=%.1f" % (f, r["t"]))
                self.assertLessEqual(
                    f, 1.0,
                    "T3-ON: rest_f_cur must stay in [0, 1] on a "
                    "ref_n >= 1 frame; got %r at t=%.1f" % (f, r["t"]))
                self.assertGreaterEqual(
                    float(r["dbg"]["rest_ratio"]), 0.0,
                    "T3-ON: rest_ratio must be >= 0 on a ref_n >= 1 "
                    "frame; got %r at t=%.1f"
                    % (r["dbg"]["rest_ratio"], r["t"]))
                self.assertGreaterEqual(
                    int(r["dbg"]["cur_n"]), 0,
                    "T3-ON: cur_n must be >= 0 on a ref_n >= 1 frame; "
                    "got %r at t=%.1f"
                    % (r["dbg"]["cur_n"], r["t"]))
                self.assertIn(
                    int(r["dbg"]["rest_verdict"]), (0, 1),
                    "T3-ON: rest_verdict must be 0 or 1 (1 = rest "
                    "object / suppressed, 0 = not); got %r at t=%.1f"
                    % (r["dbg"]["rest_verdict"], r["t"]))
        eps_on = rehold_mod.wait_episodes(on)
        self.assertEqual(
            len(eps_on), 1,
            "T3-ON: the continuously identical stationary cloud is "
            "the documented limit -- it stays the rest object and "
            "holds exactly ONCE; eps=%s" % eps_on)
        d = eps_on[0][1] - eps_on[0][0]
        self.assertGreaterEqual(
            d, 14.5,
            "T3-ON: the single wait must be the FULL 15.0 s timeout; "
            "got %.2f s" % d)
        self.assertLessEqual(
            d, 15.5,
            "T3-ON: the single wait must end at the 15.0 s timeout; "
            "got %.2f s" % d)
        print("  T3 OFF 20-key union pinned, ON 26-key union, shsx "
              "%d frames, one full 15.0 s wait" % n_shsx)

    # ------------------------------------------------------------------
    # T4. OFF key set: the pinned base reference union
    # ------------------------------------------------------------------

    def test_04_off_keyset_base_reference(self):
        recs = rehold_mod.run_fixture(rehold_mod.static_body_fn, 400)
        union = set().union(*(r["dbg"].keys() for r in recs))
        with open(_OFF_REFERENCE_PATH) as fh:
            ref = json.load(fh)
        self.assertEqual(
            ref["n_frames"], 400,
            "T4: the pinned base reference must cover the 400-frame "
            "run_16 fixture; got %s" % ref["n_frames"])
        ref_union = set().union(*(e["dbg"].keys()
                                 for e in ref["frames"]))
        self.assertEqual(
            union, ref_union,
            "T4: the switch-OFF debug key union must stay exactly "
            "the pinned base reference union (the OFF path is bit-"
            "identical, no new keys); got %s" % sorted(union))

    # ------------------------------------------------------------------
    # Lifecycle: the fifteen rest states
    # ------------------------------------------------------------------

    def _build_rest_ctrl(self) -> "core.ControllerCore":
        mount = core.LidarMount()
        params = core.ControllerParams()
        params.recovery_enable = False
        params.sheep_min_path = 0.0
        return core.ControllerCore(mount, params, **me_mod.SW_REST)

    @staticmethod
    def _require_rest_states(ctrl: "core.ControllerCore") -> None:
        """RED bridge: the fifteen Fix2 rest lifecycle states."""
        missing = [nm for nm in REST_STATE_NAMES
                   if not hasattr(ctrl, nm)]
        if missing:
            raise AssertionError(
                "RED: the Fix2 rest lifecycle states are missing on "
                "the controller: %s -- the rolling re-hold "
                "monitor/telemetry lifecycle is not implemented yet"
                % missing)

    @staticmethod
    def _sentinel_states(ctrl: "core.ControllerCore") -> dict:
        sent = {}
        for nm in REST_STATE_NAMES:
            s = object()
            setattr(ctrl, nm, s)
            sent[nm] = s
        return sent

    def test_05_reset_clears_rest_states(self):
        fresh = self._build_rest_ctrl()
        ctrl = self._build_rest_ctrl()
        self._require_rest_states(ctrl)
        sent = self._sentinel_states(ctrl)
        ctrl.reset()
        for nm, s in sent.items():
            self.assertIsNot(
                getattr(ctrl, nm), s,
                "L-reset: reset() must clear %s (the sentinel "
                "survived)" % nm)
            self.assertEqual(
                getattr(ctrl, nm), getattr(fresh, nm),
                "L-reset: reset() must restore %s to the fresh "
                "value; got %r (fresh %r)"
                % (nm, getattr(ctrl, nm), getattr(fresh, nm)))
        print("  L-reset: all fifteen rest states back at the fresh "
              "value after reset()")

    def test_06_anchor_expiry_clears_rest_states(self):
        fresh = self._build_rest_ctrl()
        ctrl = self._build_rest_ctrl()
        self._require_rest_states(ctrl)
        sent = self._sentinel_states(ctrl)
        box = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS,
                                   SHEEP_YS)
        # 92 s old against the 90 s window -> the anchor is expired.
        ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y,
                                     H1_RELEASE - 92.0)
        ctrl._sheep_static_rest_ref = box.copy()
        behavior._sheep_static_rehold_observe(
            ctrl, [me_mod._cluster_dict(box)], H1_RELEASE,
            (0.0, 0.0), 0.0)
        for nm, s in sent.items():
            self.assertIsNot(
                getattr(ctrl, nm), s,
                "L-expiry: an anchor-expiry observation must clear "
                "%s (the sentinel survived)" % nm)
            self.assertEqual(
                getattr(ctrl, nm), getattr(fresh, nm),
                "L-expiry: %s must be back at the fresh value after "
                "the expiry observation; got %r (fresh %r)"
                % (nm, getattr(ctrl, nm), getattr(fresh, nm)))
        print("  L-expiry: all fifteen rest states back at the fresh "
              "value after the 92 s anchor expiry")

    def test_07_monitor_pts_none_empty_taints(self):
        A = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS, SHEEP_YS)
        for tag, pts in (("pts=None", None),
                         ("pts=empty", np.empty((0, 3)))):
            with self.subTest(tag=tag):
                ctrl = self._build_rest_ctrl()
                monitor = me_mod._require_fix2_monitor(ctrl)
                ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y,
                                             H1_RELEASE)
                ref = A.copy()
                ctrl._sheep_static_rest_ref = ref
                cl = dict(me_mod._cluster_dict(A))
                cl["pts"] = pts
                monitor(ctrl, [cl], H1_RELEASE + 0.9, (0.0, 0.0),
                        0.0)
                self.assertTrue(
                    me_mod._taint_of(ctrl) is True,
                    "L-pts: a %s anchor-near cluster must fail "
                    "closed to taint=True (never 'static'); taint=%r"
                    % (tag, me_mod._taint_of(ctrl)))
                self.assertTrue(
                    np.array_equal(ctrl._sheep_static_rest_ref, ref),
                    "L-pts: a %s cluster must NOT adopt/overwrite the "
                    "reference (the reference stays untouched)" % tag)
        print("  L-pts: pts=None and pts=empty both fail closed to "
              "taint=True, reference untouched")

    def test_08_missing_reference_stays_missing(self):
        ctrl = self._build_rest_ctrl()
        box = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, SHEEP_XS,
                                  SHEEP_YS)
        ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y, H1_RELEASE)
        ctrl._sheep_static_rest_ref = None
        behavior._sheep_static_rest_observe(
            ctrl, [me_mod._cluster_dict(box)], H1_RELEASE + 0.9,
            (0.0, 0.0), 0.0)
        self.assertIsNone(
            ctrl._sheep_static_rest_ref,
            "L-missing-ref: a MISSING reference must stay missing "
            "(fail-closed); the pre-Fix2 base adopts the first-seen "
            "anchor-near cluster as the reference -- RED until the "
            "fail-closed fix")
        sup = behavior._sheep_static_rehold_suppress(
            ctrl, [me_mod._cluster_dict(box)], H1_RELEASE + 1.0,
            (0.0, 0.0), 0.0)
        self.assertFalse(
            sup,
            "L-missing-ref: without a reference nothing may be "
            "suppressed (fail-closed no-suppression)")

    def test_09_split_cluster_set_taints(self):
        ctrl = self._build_rest_ctrl()
        monitor = me_mod._require_fix2_monitor(ctrl)
        A = rehold_mod.box_world(ANCHOR_X, ANCHOR_Y, BOX_XS, BOX_YS)
        ctrl._sheep_static_anchor = (ANCHOR_X, ANCHOR_Y, H1_RELEASE)
        ctrl._sheep_static_rest_ref = A.copy()
        monitor(ctrl, [me_mod._cluster_dict(A[:288])],
                H1_RELEASE + 0.9, (0.0, 0.0), 0.0)
        self.assertIsNot(
            me_mod._taint_of(ctrl), True,
            "L-split: a single anchor-near cluster verified static "
            "must NOT taint (baseline snapshot); taint=%r"
            % (me_mod._taint_of(ctrl),))
        monitor(ctrl, [me_mod._cluster_dict(A[:288]),
                       me_mod._cluster_dict(A[288:])],
                H1_RELEASE + 1.0, (0.0, 0.0), 0.0)
        self.assertTrue(
            me_mod._taint_of(ctrl) is True,
            "L-split: the anchor-near cluster set splitting 1 -> 2 "
            "must taint (growth/split: not the verified rest "
            "object); taint=%r" % (me_mod._taint_of(ctrl),))

    # ------------------------------------------------------------------
    # B. Large-cloud benchmark (subprocess) + structural pin
    # ------------------------------------------------------------------

    _BENCH_CHILD = r'''
import json
import os
import resource
import sys
import time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.path.insert(0, sys.argv[1])
import numpy as np
import behavior


def match(cur, ref):
    try:
        return bool(behavior._sheep_static_rest_match(cur, ref, 0.0,
                                                      0.0))
    except TypeError:
        # The pre-Fix2 2-arg signature (fixed gates, no shift
        # selection).
        return bool(behavior._sheep_static_rest_match(cur, ref))


rng = np.random.default_rng(0x5EED10)
cases = ((1728, 1728), (1728, 576), (144, 576))
# Small warmup (imports + BLAS), then the per-case high-water RSS
# deltas (the full 1728x1728 d2 matrix alone is ~24 MB per copy).
warm = rng.normal(0.0, 0.02, (64, 3))
warmref = rng.normal(0.0, 0.02, (64, 3))
match(warm, warmref)
base_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out = []
prev_kb = base_kb
for nc, nr in cases:
    cur = rng.normal(0.0, 0.02, (nc, 3))
    ref = rng.normal(0.0, 0.02, (nr, 3))
    t0 = time.perf_counter()
    for _ in range(3):
        match(cur, ref)
    ms = (time.perf_counter() - t0) / 3.0 * 1000.0
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out.append({"n_cur": nc, "n_ref": nr, "min_ms": round(ms, 3),
                "maxrss_kb": kb, "rss_delta_kb": kb - prev_kb})
    prev_kb = kb
json.dump(out, sys.stdout)
'''

    def test_10_rest_match_large_cloud_bench(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py",
                                          delete=False) as fh:
            fh.write(textwrap.dedent(self._BENCH_CHILD))
            child = fh.name
        try:
            proc = subprocess.run(
                [sys.executable, child, str(_SCRIPTS)],
                capture_output=True, text=True, timeout=900)
        finally:
            os.unlink(child)
        self.assertEqual(
            proc.returncode, 0,
            "B: the benchmark child failed: stdout=%s stderr=%s"
            % (proc.stdout[-500:], proc.stderr[-2000:]))
        cases = json.loads(proc.stdout)
        self.assertEqual(
            len(cases), 3,
            "B: the benchmark child must report the three cases; got "
            "%r" % cases)
        print("\n=== B rest-match large-cloud benchmark ===")
        for c in cases:
            print("  B %4dx%-4d: min %.3f ms, high-water RSS delta "
                  "%d KB (soft; ~15 ms reference on this machine, "
                  "non-flaky -- printed, not asserted)"
                  % (c["n_cur"], c["n_ref"], c["min_ms"],
                     c["rss_delta_kb"]))
        big = cases[0]
        self.assertLessEqual(
            big["rss_delta_kb"], 10240,
            "B: the 1728x1728 match must not grow the process "
            "high-water RSS by more than 10 MB (the full distance "
            "matrix is ~24 MB per copy -- chunk it); growth %d KB"
            % big["rss_delta_kb"])
        for name in ("behavior.py", "core.py"):
            text = (_SCRIPTS / name).read_text()
            self.assertNotIn(
                "import rclpy", text,
                "B: %s must not import rclpy (the match path stays "
                "plain python + numpy)" % name)
            self.assertNotIn(
                "from rclpy", text,
                "B: %s must not import from rclpy (the match path "
                "stays plain python + numpy)" % name)

    # ------------------------------------------------------------------
    # P. ControllerParams pin
    # ------------------------------------------------------------------

    def test_11_controller_params_91_fields_rest_switch_constructor_only(self):
        d = dataclasses.asdict(core.ControllerParams())
        self.assertEqual(
            len(d), 91,
            "P: ControllerParams must keep EXACTLY 91 fields (the "
            "rest switch is a constructor-only keyword, not a "
            "parameter field); got %d" % len(d))
        names = {f.name for f in dataclasses.fields(
            core.ControllerParams())}
        self.assertNotIn(
            "sheep_static_rehold_rest_enable", names,
            "P: the rest switch must stay a constructor-only keyword "
            "(no ControllerParams field)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
