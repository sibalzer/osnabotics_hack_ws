#!/usr/bin/env python3
"""Regression test: the no-single-frame-latch contract (review finding F1).

Provenance
----------
The 6-recording open-loop replay (recordings and replay driver outside the package) through the 486059d code (band 1.2 m + immediate tier-2 single-frame latch, n >= 42) measured THREE NEW false latches that the old base code (4617cfc) did not have; the external review (review_580a2e8.md, section 2.2) carries the same table, reproduced here from the baseline replay summary JSON (new side, full-run mode):

    key   latch frame signature (shd at the latch frame)
    t2r2  n119 c6(119 xy 2.29 -0.80 0.62 0.97)  bale-like,      5.6 s
    t2r3  n46  c6(46  xy 1.50 +1.05 0.59 1.18)  wall/terrain,    2.6 s
    t3r1  n54  c8(54  xy 1.49 -0.97 0.58 1.33)  wall/terrain,   12.6 s

The 6th recording (t3r2, n50 c6(50 xy 3.79 -0.82 0.47 1.01)) latched on
a CONTINUOUS cluster -- the 486059d code AND the old 4617cfc base both
latch there, so it is not a new false latch; it is the documented
residual (see test 4 below).

The measured false clusters were dense (n 46-119) single frames -- the
same density range as the decisive TRUE sheep single frames (42-184),
so no point-count gate can separate them.  The width margin (true
<= 0.53 m vs false >= 0.58 m) is only 0.03-0.05 m, and the
odometry-compensated motion-evidence variant was not cleared on the
real recordings (its latching speed floor needs a displacement margin
that static-centroid noise can eat).  The decision (plan section 9a,
8-recording replay): REMOVE the single-frame tier-2 latch entirely.
The final code on this branch (wip/sheep-fix) therefore has NO
single-frame latch path at all -- a single dense frame, wide or narrow,
never latches by itself; only a >= 2-consecutive in-band frame
presence (tier-1, legacy confirm, unchanged) latches.  No sheep model,
no fixed times or speeds, no ground truth.

The fixtures below reconstruct the measured (cx, cy, xspan, yspan, n)
as solid boxes on the same 0.05 x 0.075 m x 3-layer grid the other
sheep tests use (spans to one grid step; t3r1's box is placed 0.11 m
further forward than the measured cx so the whole box sits inside the
cluster mask's x window [1.2, 10.5] m -- the measured pose left its
left column clipped, which would have erased the width margin under
test).

Expected outcome on this worktree (nodrop final):
--------------------------------------------------
    GREEN (6):
      1. t2r2 bale, isolated single frame   -> NO latch (structural: no
                                                single-frame path at all;
                                                486059d latched 5.6 s here)
      2. t2r3 wall, isolated single frame    -> NO latch (486059d: 2.6 s)
      3. t3r1 wall, isolated single frame    -> NO latch (486059d: 12.6 s
                                                timeout)
      4. t3r2 continuous wide body           -> tier-1 latch at frame 1
                                                 (documented residual;
                                                 486059d and base 4617cfc
                                                 latch too)
      5. run11 f865 TRUE single frame        -> NO latch (documented
                                                 trade-off of the tier-2
                                                 removal: a crossing
                                                 visible in a single
                                                 frame is not latched;
                                                 a >= 2-frame presence
                                                 still is, tests 6a/F2a)
      6. thin sliver n = 33 < 42             -> 2-frame burst: tier-1
                                                 latch at frame 1 (the only
                                                 path that can catch a thin
                                                 2-frame cluster); single
                                                 frame: NO latch

Baseline (486059d, immediate single-frame tier-2 latch): 1-3, 5 and 6
(single-frame half) RED (they latch at frame 0), 4 latches at frame 0.

Group 7 (this worktree, blockerfix; spec
reports/issues/sheep_blockerfix_spec.md, tickets
reports/issues/sheep_blockerfix_tickets.md): the review finding F1/F3
class -- a two-frame STATIC band-edge burst (the measured
rec_errors_extra1-02/-03 latch clusters: |cy| 0.78-1.11 m, narrow/tall
shape) that the A2 band 1.2 m + tier-1 two-frame confirm latches on two
consecutive frames and then vanishes.  The discriminator is temporal, not
geometric: the measured true-side cluster (clouds_run07, n65 xy 3.25 -0.81
0.28 1.16) is shape-identical to the false one (extra1-03, n96 xy 2.99
0.78 0.23 1.21), so no shape/|cy| threshold separates them; the false
class has exactly two in-band frames, every measured true crossing
persists for seconds (waits 4.89-14.25 s).  The new default-OFF switch
sheep_edge_confirm_enable (constructor flag, NOT a ControllerParams
field) requires one extra consecutive in-band frame when the confirm pair
touches the band edge (|cy| > sheep_clear_edge = 1.0 m on either of the
last two trigger frames); a centre pair (both <= 1.0 m) keeps the plain
two-frame confirm.  Switch OFF: the legacy path, bit-identical.

    GREEN with the switch ON (7a/7b/7d):
      7a. extra1-03 burst, 2 frames      -> NO latch (F1's 15.08 s false
                                             timeout class; legacy latched
                                             at frame 1)
      7b. extra1-02 burst, 2 frames      -> NO latch (F1's open-at-end
                                             false latch; legacy latched at
                                             frame 1)
      7d. run07 continuous TRUE body     -> tier-1 latch at frame 1
                                             (true side retained: the
                                             confirm pair stays at/near the
                                             centre, |cy| <= 1.0)
    GREEN on the default path (7c, switch OFF):
      7c. extra1-03 burst, 2 frames      -> latch at frame 1 (the legacy
                                             default behaviour is pinned --
                                             the switch is what removes it)

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_false_latch_safeguard.py

Single-threaded like the rest of the package test suite for
determinism.

"""

from __future__ import annotations

import math
import os
import re
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported (the
# characterisation suite does the same; see replay_reference.py).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import core  # noqa: E402  (scripts/core.py)

DT = 0.1                    # 10 Hz synthetic clock
LANE_HALF = 0.45             # 0.9 m lane (the narrow scored tracks)
N_FRAMES = 40                # 4 s capture


# ---------------------------------------------------------------------------
# Scene builders (WORLD frame; z = height above the flat ground at z = 0)
# ---------------------------------------------------------------------------

def ground_world(pose, x_max=9.0, y_max=7.0, step=0.4) -> np.ndarray:
    """Flat ground grid around the robot's current world position."""
    xs = np.arange(pose[0] - x_max, pose[0] + x_max + 1e-9, step)
    ys = np.arange(pose[1] - y_max, pose[1] + y_max + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(),
                            np.zeros_like(gx.ravel())))


def lane_walls_world() -> np.ndarray:
    """Lane boundary strips at y = +-LANE_HALF (x -2 .. 22 m, z 0.35/0.50).

    Long in x (never a sheep cluster, xspan gate) and BELOW the cluster
    height window [0.55, 0.90], so they constrain the corridor arcs the
    way a real narrow lane does without merging into the body's cluster.
    """
    pts = []
    for z in (0.35, 0.50):
        for y in (LANE_HALF, -LANE_HALF):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def box_world(wx: float, wy: float, x_span: float,
              y_span: float) -> np.ndarray:
    """A solid reconstruction of a measured cluster fragment, in world
    coords, centred at (wx, wy).

    3 height layers (0.62/0.72/0.82) on a 0.05 x 0.075 m grid (the part
    of a standing body inside the cluster height window [0.55, 0.90]),
    so the synthetic cluster reproduces the measured bounding-box spans
    to one grid step (cx/cy = box centre).
    """
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(wy - y_span / 2.0, wy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def sliver_world(wx: float, wy: float) -> np.ndarray:
    """A thin lidar sliver: 1 x-column, 11 y-rows over 1.2 m, 3 height
    layers -> 33 points (> sheep_min_points = 28, but thinner than the
    measured true single-frame density range 42-184) spanning exactly
    5 contiguous 0.3 m cells in y (>= sheep_min_cells = 5) -> passes
    EVERY cluster gate.  The shape of the measured thin specks (S8a:
    n = 28 c5, xspan 0.31 m) without the exact point cloud (recordings
    are outside the package by design)."""
    ys = np.array([-0.6 + 0.12 * k for k in range(11)])   # span 1.2 m
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (np.full(ys.size, wx), ys + wy, np.full(ys.size, z))))
    return np.concatenate(pts)


def world_to_sensor(world: np.ndarray, pose, mount) -> np.ndarray:
    """World-frame points -> sensor frame (inverse of the mount transform)."""
    if world.size == 0:
        return np.empty((0, 3))
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    base = np.empty_like(world, dtype=np.float64)
    base[:, 0] = world[:, 0] - x
    base[:, 1] = world[:, 1] - y
    base[:, 2] = world[:, 2]
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = base[:, 0], base[:, 1]
        base[:, 0] = c * bx + s * by
        base[:, 1] = -s * bx + c * by
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    return (base - np.array([mount.x, mount.y, mount.z])) @ rot


# ---------------------------------------------------------------------------
# Scenario runner (fresh controller, 10 Hz, pose integrated from the
# ISSUED command; clouds built in world coords, closed loop like the
# other sheep tests)
# ---------------------------------------------------------------------------

def run_scenario(body_fn, n_frames: int,
                 edge_confirm: bool = False) -> list:
    """Run a fresh ControllerCore at 10 Hz.

    ``body_fn(i, t, robot_x)`` returns None or a WORLD-frame point cloud
    for frame ``i`` (the minimum-consistent-reading convention of
    test_sheep_unrecognized_logs.py: an "isolated single frame" body is
    present in the cloud in exactly that one frame).

    ``edge_confirm`` passes the blockerfix band-edge tier-1 boundary
    switch (spec reports/issues/sheep_blockerfix_spec.md); default False
    = the legacy default path, bit-identical.
    """
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    ctrl = core.ControllerCore(mount, params,
                                sheep_edge_confirm_enable=edge_confirm)
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        body = body_fn(i, t, float(pose[0]))
        if body is not None:
            world = np.vstack((world, body))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        dbg = ctrl.last_debug
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "shw": int(dbg.get("shw", 0)),
            "shc": int(dbg.get("shc", 0)),
            "shb": int(dbg.get("shb", 0)),
            "shd": dbg.get("shd", "-"),
            "pose": pose.copy(),
        })
        # Integrate the odometry from the command that was just issued.
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        step = math.hypot(v * DT, 0.0)
        if step < 1.0:
            path_distance += step
    return records


# ---------------------------------------------------------------------------
# Helpers over the records
# ---------------------------------------------------------------------------

_SHD = re.compile(
    r"n(\d+) c(\d+)\((\d+) xy ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)")


def wait_frames(recs) -> list:
    return [r["i"] for r in recs if r["shw"] == 1]


def parse_shd(shd: str) -> dict | None:
    """'n546 c12(546 xy 2.29 -0.81 0.60 0.97)' -> dict (None on '-')."""
    m = _SHD.match(shd or "")
    if not m:
        return None
    n, cells, _n2, cx, cy, xspan, yspan = m.groups()
    return dict(n=int(n), cells=int(cells), cx=float(cx), cy=float(cy),
                xspan=float(xspan), yspan=float(yspan))


class SheepFalseLatchSafeguardTests(unittest.TestCase):
    """No-single-frame-latch contract: a single dense frame (wide false
    cluster or narrow true sheep alike) must never latch by itself; only
    a >= 2-consecutive in-band frame presence (tier-1) latches."""

    # ------------------------------------------------------------------
    # 1-3. The three measured false clusters, isolated single frames
    # ------------------------------------------------------------------

    def _false_single(self, name: str, cx: float, cy: float,
                      x_span: float, y_span: float):
        """Run an isolated single-frame body at (cx, cy) and assert: the
        sample frame shows a detected, in-band, DENSE cluster
        representative of the measured false cluster (xspan >= 0.57 m),
        and the wait NEVER latches in the 4 s capture -- structurally,
        since no single-frame latch path exists at all."""
        recs = run_scenario(
            lambda i, t, rx: (box_world(cx, cy, x_span, y_span)
                              if i == 0 else None),
            N_FRAMES)
        print("\n=== %s ===" % name)
        print("  sample frame: shc=%d shb=%d shd=%s"
              % (recs[0]["shc"], recs[0]["shb"], recs[0]["shd"]))
        # Non-vacuity: the cluster exists, is dense, and is in-band.
        sig = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig, "%s: no cluster at the sample frame (shd=%r) -- the "
                 "fixture is not being detected; the no-latch assertion "
                 "is vacuous" % (name, recs[0]["shd"]))
        self.assertGreaterEqual(
            sig["n"], 42,
            "%s: sample cluster n=%d < 42 -- the fixture no longer "
                 "represents the measured DENSE false cluster (the "
                 "no-latch contract holds either way, but the "
                 "non-vacuity story would be wrong)" % (name, sig["n"]))
        self.assertGreaterEqual(recs[0]["shc"], 1,
            "%s: sample cluster not in the trigger band (shc=0)" % name)
        self.assertLessEqual(abs(sig["cy"]), 1.2,
            "%s: |cy|=%.2f outside the 1.2 m trigger band" % (name, sig["cy"]))
        self.assertGreaterEqual(sig["cx"], 1.2,
            "%s: cx=%.2f behind the 1.2 m trigger x gate" % (name, sig["cx"]))
        # The fixture must represent the measured false clusters (dense
        # and wide, xspan >= 0.58 m measured).
        self.assertGreaterEqual(
            sig["xspan"], 0.57,
            "%s: sample xspan %.2f m < 0.57 -- the fixture does not "
                 "represent the measured false clusters (>= 0.58 m)"
                 % (name, sig["xspan"]))
        # The actual contract: no latch, ever, in the capture.
        wf = wait_frames(recs)
        self.assertEqual(
            wf, [],
            "%s: the wait latched at frame %s on a WIDE single frame "
                 "(xspan %.2f m) -- the 486059d single-frame false "
                 "latch reappears (a single-frame latch path has crept "
                 "back in)" % (name, wf, sig["xspan"]))
        self.assertEqual(
            sum(r["shw"] for r in recs), 0,
            "%s: shw set at some frame after the sample" % name)
        return recs

    def test_1_t2r2_bale_isolated_single_frame_no_latch(self):
        """t2r2 (rec_stall_targets2 run 02, t 93.1-98.7 s): the 486059d
        code latched 5.6 s on a bale-like single frame (n119,
        xspan 0.62 m, |cy| 0.80 m, in-band).  Nodrop final: no latch
        (no single-frame path at all)."""
        self._false_single("t2r2 bale", 2.29, -0.80, 0.60, 1.00)

    def test_2_t2r3_wall_isolated_single_frame_no_latch(self):
        """t2r3 (rec_stall_targets2 run 03, t 92.5-95.1 s): the 486059d
        code latched 2.6 s on a wall/terrain single frame (n46,
        xspan 0.59 m, |cy| 1.05 m, in-band).  Nodrop final: no latch
        (no single-frame path at all)."""
        self._false_single("t2r3 wall", 1.50, 1.05, 0.60, 1.20)

    def test_3_t3r1_wall_isolated_single_frame_no_latch(self):
        """t3r1 (rec_stall_targets3 run 01, t 139.8-152.4 s): the
        486059d code latched 12.6 s (timeout) on a wall/terrain single
        frame (n54, xspan 0.58 m, |cy| 0.97 m, in-band) -- the worst of
        the three.  Nodrop final: no latch (no single-frame path at
        all).  (The box is placed at cx 1.60 instead of the measured
        1.49: at the robot's sample pose the left column would fall
        behind the 1.2 m cluster-mask x gate and clip the xspan under
        test; see the module docstring.)"""
        self._false_single("t3r1 wall", 1.60, -0.97, 0.60, 1.35)

    # ------------------------------------------------------------------
    # 4. Documented residual: a CONTINUOUS wide body still latches
    # ------------------------------------------------------------------

    def test_4_t3r2_continuous_wide_body_tier1_latch(self):
        """t3r2 (rec_stall_targets3 run 02, t 118.6-128.2 s): the latch
        there was a CONTINUOUS in-band cluster (visible over the whole
        episode), which the 486059d code AND the old 4617cfc base both
        latch -- not a new false latch.  The no-single-frame-latch
        contract targets ISOLATED single frames; a continuous body takes
        the unchanged tier-1 two-frame confirm."""
        recs = run_scenario(
            lambda i, t, rx: box_world(3.79, -0.82, 0.45, 1.05), N_FRAMES)
        print("\n=== t3r2 continuous wide body ===")
        print("  frames 0-2: " +
              "; ".join("i=%d shw=%d shd=%s" % (r["i"], r["shw"], r["shd"])
                        for r in recs[:3]))
        sig = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig, "t3r2: no cluster at frame 0 (shd=%r)" % recs[0]["shd"])
        self.assertGreaterEqual(recs[0]["shc"], 1,
            "t3r2: body not in-band at frame 0")
        wf = wait_frames(recs)
        self.assertTrue(wf, "t3r2: the wait never latched")
        self.assertEqual(
            wf[0], 1,
            "t3r2: latch at frame %d, expected frame 1 -- the "
                 "continuous body is in-band on consecutive frames, so "
                 "the tier-1 2-frame confirm fires (a body that keeps "
                 "being visible is a >= 2-frame presence)" % wf[0])
        self.assertEqual(
            recs[N_FRAMES - 1]["shw"], 1,
            "t3r2: the wait did not persist (timeout 15 s > 4 s "
                 "capture, so it must hold)")

    # ------------------------------------------------------------------
    # 5. Documented trade-off: the run11 f865 TRUE single frame no
    #    longer latches (the tier-2 removal)
    # ------------------------------------------------------------------

    def test_5_run11_true_single_frame_no_latch(self):
        """run11 f865 (the sheep that crossed at 980 m run_11 in the
        original analysis: n71, xspan 0.53 m, |cy| 0.30 m, single
        sample, in-band).  486059d latched it via the single-frame
        tier-2; the final code has NO single-frame path, so this
        sighting does NOT latch -- the documented trade-off of removing
        the tier-2 latch (it is what produced the three measured false
        latches, tests 1-3; plan section 9a).  A crossing visible for
        >= 2 consecutive frames still latches via tier-1 (test 6a and
        test_sheep_unrecognized_logs.py F2a)."""
        recs = run_scenario(
            lambda i, t, rx: (box_world(3.81, -0.30, 0.50, 1.05)
                              if i == 0 else None),
            N_FRAMES)
        print("\n=== run11 f865 true single frame (no latch) ===")
        print("  frames 0-2: " +
              "; ".join("i=%d shw=%d shd=%s" % (r["i"], r["shw"], r["shd"])
                        for r in recs[:3]))
        sig = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig, "run11: no cluster at the sample frame (shd=%r)"
                 % recs[0]["shd"])
        self.assertGreaterEqual(sig["n"], 42,
            "run11: sample cluster n=%d < 42" % sig["n"])
        self.assertLess(
            sig["xspan"], 0.55,
            "run11: sample xspan %.2f m >= 0.55 m -- the fixture lost "
                 "the narrowness of the measured true frame (0.53 m)"
                 % sig["xspan"])
        # The contract: a single frame, however dense and narrow, does
        # NOT latch (no single-frame path exists).
        self.assertEqual(
            wait_frames(recs), [],
            "run11: the wait latched on a SINGLE frame -- a "
                 "single-frame latch path has crept back in (plan "
                 "section 9a: tier-2 removed)")

    # ------------------------------------------------------------------
    # 6. Review finding F2: the unpinned tier-1 fallback (thin cluster,
    #    n < 42, 2-frame burst)
    # ------------------------------------------------------------------

    def _sliver(self, burst_frames: tuple[int, ...]) -> list:
        recs = run_scenario(
            lambda i, t, rx: (sliver_world(1.80, 0.0)
                              if i in burst_frames else None),
            N_FRAMES)
        print("  sliver %s: " % (burst_frames,))
        print("  frames 0-2: " +
              "; ".join("i=%d shw=%d shd=%s" % (r["i"], r["shw"], r["shd"])
                        for r in recs[:3]))
        return recs

    def test_6a_thin_sliver_two_frame_burst_tier1_latch(self):
        """A thin sliver (n = 33, thinner than the measured true
        single-frame density range 42-184) present in two consecutive
        frames must latch via the tier-1 two-frame confirm -- the only
        path that catches a 2-frame cluster of any density (under
        486059d a DENSE 2-frame burst would additionally have latched
        one frame earlier via tier-2, but a thin burst never did;
        review finding F2)."""
        recs = self._sliver((0, 1))
        sig = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig, "sliver burst: no cluster at frame 0 (shd=%r)"
                 % recs[0]["shd"])
        self.assertLess(
            sig["n"], 42,
            "sliver burst: sample n=%d >= 42 -- the fixture is not the "
                 "thin case under test" % sig["n"])
        wf = wait_frames(recs)
        self.assertTrue(wf, "sliver burst: the wait never latched")
        self.assertEqual(
            wf[0], 1,
            "sliver burst: latch at frame %d, expected frame 1 (tier-1 "
                 "2-frame confirm; no single-frame path exists, so "
                 "frame 1 is the earliest possible latch)" % wf[0])

    def test_6b_thin_sliver_single_frame_no_latch(self):
        """The same thin sliver in a single frame: no single-frame path
        exists and the streak never reaches 2, so nothing latches --
        the residual for sparser-than-2-frame visibility, dense or thin
        (plan section 9a)."""
        recs = self._sliver((0,))
        sig = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig, "sliver single: no cluster at frame 0 (shd=%r)"
                 % recs[0]["shd"])
        self.assertLess(sig["n"], 42, "sliver single: fixture drifted "
                         "(n=%d)" % sig["n"])
        self.assertEqual(
            wait_frames(recs), [],
            "sliver single: the wait latched on a single frame -- a "
                 "single-frame latch path has crept back in")

    # ------------------------------------------------------------------
    # 7.  Band-edge 2-frame bursts, the repaired-GT false-latch class
    #     (reports/issues/sheep_blockerfix_spec.md, switch
    #     sheep_edge_confirm_enable, default False).
    #
    #     The 18-recording repaired-GT adjudication (F1 re-diagnosis)
    #     reclassified every one of the 9 cand latch episodes as a false
    #     wait.  The two blocker episodes are extra1-02 (latch frame
    #     1600, open at end of log, no timeout) and extra1-03 (latch
    #     frame 878, released only by the 15.08 s timeout) -- both a
    #     TWO-frame static band-edge flicker with |cy| up to 1.11 m,
    #     the sheep 3.24 / 3.08 m away in terrain the robot was circling,
    #     never a real crossing (0 in-corridor GT frames in either
    #     window).  Every measured true body in the corpus (run07 14.25 s
    #     wait, run11 5.72 s fast-trend) is CONTINUOUS: the cluster
    #     persists for the whole multi-second wait.  No static shape or
    #     |cy| threshold separates the classes -- the true run07 cluster
    #     (cy -0.81, span 0.28x1.16 m) is shape-identical to the false
    #     extra1-03 cluster (cy +0.78, 0.23x1.21 m).  The switch under
    #     test therefore demands continuity on edge-touching confirm
    #     pairs: a confirm pair where either frame's |cy| exceeds
    #     sheep_clear_edge only latches once the streak reaches
    #     sheep_confirm_frames + 1 (3); a 2-frame burst dies at streak 2
    #     exactly as the false class does in the recordings, and the
    #     legacy 2-frame confirm is retained verbatim for centre pairs
    #     (|cy| <= sheep_clear_edge both frames).  Default False is
    #     bit-identical to the pre-switch behaviour (replay-verified
    #     per-frame against the whole 22-dataset corpus).
    #
    #     Geometries below are the MEASURED cluster signatures of the
    #     real recordings (frames 1600/1601 of extra1-02; frames 878/879
    #     of extra1-03; the continuous run07 crossing), replayed
    #     headless through the same feed() the F1 drivers used.
    # ------------------------------------------------------------------

    def _band_edge_burst(self, name, wx, wy, x_span, y_span, edge_confirm):
        """A static band-edge body at world (wx, wy) with the given x/y
        span, present in EXACTLY frames 0-1 (a 2-frame streak -- the
        maximum the legacy 2-frame confirm sees), the robot free in the
        open 0.9 m lane (closed loop, 10 Hz, pose integrated from the
        issued command; straight lane, v = 3.0 m/s while not waiting).
        If the wait latches, it lands at frame 1 (the second streak
        frame); frames 2+ the body is gone."""
        return run_scenario(
            lambda i, t, rx: (box_world(wx, wy, x_span, y_span)
                              if i in (0, 1) else None),
            8,
            edge_confirm=edge_confirm)

    def _assert_burst_nonvacuous(self, recs, name, xspan_lo, xspan_hi):
        """Both frames of the burst must actually be confirmable: the
        box must cluster in frame 0 with a band-edge |cy| above the
        clear edge (the case under test is vacuous otherwise) and a
        single trigger cluster must still be in band at frame 1."""
        sig0 = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig0, "%s: no cluster at frame 0 (shd=%r) -- the burst "
                  "fixture is not replaying the recording"
                  % (name, recs[0]["shd"]))
        self.assertGreaterEqual(
            sig0["n"], 42,
            "%s: frame-0 sample n=%d < 42 -- the box is too thin to "
                 "cluster, fixture drift" % (name, sig0["n"]))
        self.assertGreater(sig0["cy"] if sig0["cy"] > 0 else -sig0["cy"],
                           1.0,
                           "%s: frame-0 |cy|=%.2f <= 1.0 -- the burst "
                            "no longer touches the band edge, fixture "
                            "drift" % (name, sig0["cy"]))
        self.assertLessEqual(
            sig0["cy"] if sig0["cy"] > 0 else -sig0["cy"], 1.2,
            "%s: frame-0 |cy|=%.2f > 1.2 -- off the band, fixture "
             "drift" % (name, sig0["cy"]))
        self.assertGreaterEqual(
            sig0["cx"], 1.2,
            "%s: frame-0 cx=%.2f < 1.2 -- a behind-the-robot cluster "
             "is not the fixture under test" % (name, sig0["cx"]))
        self.assertTrue(
            xspan_lo <= sig0["xspan"] <= xspan_hi,
            "%s: frame-0 xspan=%.2f outside (%.2f, %.2f) -- the box "
             "no longer reproduces the recording's cluster shape"
            % (name, sig0["xspan"], xspan_lo, xspan_hi))
        self.assertEqual(
            recs[1]["shc"], 1,
            "%s: frame-1 trigger count %d, expected 1 -- the burst no "
             "longer reaches the confirm step, fixture drift"
            % (name, recs[1]["shc"]))
        self.assertIsNotNone(
            parse_shd(recs[1]["shd"]),
            "%s: no cluster at frame 1 (shd=%r) -- the burst must be "
             "2-frame, fixture drift" % (name, recs[1]["shd"]))

    def test_7a_extra103_two_frame_burst_switch_on_no_latch(self):
        """The extra1-03 blocker, replayed with the switch ON: the
        measured 0.23x1.21 m cluster at (3.19, 1.11) latches the
        legacy 2-frame confirm (the 15.08 s timeout episode in the
        recording: latch at frame 1, open until timeout).  With the
        edge confirm on, the confirm pair touches the edge (frame-0
        |cy| ~1.11 > 1.0) and the 2-frame burst dies at streak 2 --
        no latch, no wait at all."""
        recs = self._band_edge_burst(
            "extra103_burst_on", 3.19, 1.11, 0.23, 1.21, True)
        self._assert_burst_nonvacuous(
            recs, "extra103_burst_on", 0.15, 0.30)
        wf = wait_frames(recs)
        self.assertEqual(
            wf, [],
            "extra1-03 burst (switch on): the wait latched at frame %s "
                 "-- a 2-frame band-edge burst must not latch; "
                 "continuity is required at the edge" % (wf,))
        self.assertEqual(
            sum(r["shw"] for r in recs), 0,
            "extra1-03 burst (switch on): shw nonzero -- the wait "
                 "latched and was still open at end of log")

    def test_7b_extra102_two_frame_burst_switch_on_no_latch(self):
        """The extra1-02 blocker, replayed with the switch ON: the
        measured 0.45x1.14 m cluster at (3.83, -1.07) latches the
        legacy confirm (the open-at-end latch in the recording).
        Same gate, same outcome: streak 2 < 3, no latch."""
        recs = self._band_edge_burst(
            "extra102_burst_on", 3.83, -1.07, 0.45, 1.14, True)
        self._assert_burst_nonvacuous(
            recs, "extra102_burst_on", 0.30, 0.51)
        wf = wait_frames(recs)
        self.assertEqual(
            wf, [],
            "extra1-02 burst (switch on): the wait latched at frame %s "
                 "-- a 2-frame band-edge burst must not latch" % (wf,))

    def test_7c_extra103_two_frame_burst_default_off_legacy_latch(self):
        """The same extra1-03 burst at the DEFAULT (switch off): the
        legacy 2-frame confirm latches at frame 1 -- the recording's
        15.08 s timeout episode.  Pins that the switch default does not
        change behaviour and that the legacy path survives intact."""
        recs = self._band_edge_burst(
            "extra103_burst_off", 3.19, 1.11, 0.23, 1.21, False)
        self._assert_burst_nonvacuous(
            recs, "extra103_burst_off", 0.15, 0.30)
        wf = wait_frames(recs)
        self.assertTrue(
            wf, "extra1-03 burst (default off): the wait never "
                "latched -- the legacy 2-frame confirm is broken")
        self.assertEqual(
            wf[0], 1,
            "extra1-03 burst (default off): latch at frame %d, "
             "expected 1 (2-frame confirm)" % wf[0])

    def test_7d_run07_continuous_true_body_switch_on_still_latches(self):
        """The measured true body (run07, 14.25 s wait): the 0.28x1.16 m
        cluster at (3.25, -0.81) present every frame.  Frame-0 |cy| is
        below the clear edge (the crossing is in band), so the confirm
        pair is a CENTRE pair: the legacy 2-frame confirm latches at
        frame 1 and the switch ON must latch at the SAME frame (a true
        body never degrades), and the wait must hold to the end of the
        log."""
        recs = run_scenario(
            lambda i, t, rx: box_world(3.25, -0.81, 0.28, 1.16), 10,
            edge_confirm=True)
        sig0 = parse_shd(recs[0]["shd"])
        self.assertIsNotNone(
            sig0, "run07 body (switch on): no cluster at frame 0 "
                  "(shd=%r)" % recs[0]["shd"])
        self.assertLessEqual(
            sig0["cy"] if sig0["cy"] > 0 else -sig0["cy"], 1.0,
            "run07 body (switch on): frame-0 |cy|=%.2f > 1.0 -- the "
             "fixture no longer reproduces the in-band true body"
             % sig0["cy"])
        wf = wait_frames(recs)
        self.assertTrue(
            wf, "run07 body (switch on): the wait never latched -- a "
                "continuous true body must still latch")
        self.assertEqual(
            wf[0], 1,
            "run07 body (switch on): latch at frame %d, expected 1 -- "
             "the confirm must not be delayed for an in-band true "
             "body" % wf[0])
        self.assertEqual(
            wf[-1], len(recs) - 1,
            "run07 body (switch on): wait released at frame %d -- it "
             "must hold while the body persists" % wf[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
