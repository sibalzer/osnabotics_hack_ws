#!/usr/bin/env python3
"""Regression test: sheep pre-alert (preregistration) after the nodrop
tier-2 removal — case run_32, tier-1-only confirmation.

Provenance
----------
run_32 (seed 996132, track_width 1.05 m, 2 sheep): the 1 Hz controller log
(15:02:36.895 / sim 1798210956.9) carries ONE in-band dense cluster:

    shc=1 shb=1 shd=n43 c5(43 xy 4.85 -1.08 0.69 1.11)   free=5.5 v=3.00

The next 1 Hz samples (15:02:37.997 / 15:02:39.092) show shc=0 shb=0 shd=-:
the near-range return degraded to nothing, the robot ran the generic
deceleration law (free 2.75 -> 1.25 -> 1.0 -> 0.5 m, v 2.13 -> 0.4 ->
0.12/0.40) and touched the sheep at 15:02:42.056 (5.16 s after the
sighting; the sheep blocked the track 5 s, 15:02:36.578 .. 15:02:41.578).
shw stayed 0 the whole time.

Cause on the nodrop base (4b4b3dc): the removed tier-2 single-frame latch
(n >= 42 = 1.5 x the 28-pt gate minimum; measured sheep frames 42-184,
hay/wall specks 35-36; commit 486059d `sheep_single_frame_min_points`)
would have armed here; nodrop keeps only the 2-consecutive-frame tier-1
confirm (0 new false latches on the 8-recording replay), so a single frame
has no path at all and no fallback.

Fix under test (switch `sheep_prereg_enable`, constructor-only, default
OFF, NOT a ControllerParams field; ON only in the measurement copy):
a single dense in-band frame (n >= 42) arms a PRE-ALERT (never a wait) for
a frame-counted sensor window (20 frames = 2.0 s @ 10 Hz: >= the measured
1.000-1.156 s 1 Hz-sample spacing plus one sampling interval).  While
armed the robot holds at the existing clear line (planner free <
sheep_release_free = slow_distance 3.5 m -> v=0, regime SHEEP_PREREG).
The tier-1 2-consecutive-frame confirm is the ONLY confirm, also with the
switch ON: a wait latched while the pre-alert is armed goes through the
unchanged tier-1 path (the pre-alert itself never latches — no
single-frame latch, no motion/fragment confirm).  An earlier variant also
confirmed from a motion fragment near the odometry-predicted arm
position (apparent world-centroid displacement >= 2 x sheep_cell); the
18-recording replay REFUTED it: the static wall/terrain cluster t3r1
"moved" >= 0.60 m of apparent centroid displacement by window/ground
clipping alone and latched a 10.5 s false wait (t3-01, i=1221), so the
fragment confirmation is removed.  The cost tier-1-only pays is pinned in
test 2 (a degraded MOVING fragment below the 28-pt gate no longer
confirms a wait; the hold + generic law keep the robot out of the contact
zone instead, min free >= 1.0 m).
OFF = bit-identical (no shpr debug key); test 6 pins the
DEFAULT-constructed controller frame-identical to the explicit-OFF one.

Fixture reconstruction (minimum 1 Hz-consistent reading, as in
test_sheep_unrecognized_logs.py): the dense fragment box is present in
EXACTLY the sampled frame (frame 0); the physical lane-blocking body
strip (low part, below the height window) lasts the measured 5 s block,
i.e. frames 0..47 (arm frame + 4.68 s).  Geometry: lane 1.05 m (half
0.525), cluster centre world (4.85, -1.08), spans 0.69 x 1.11 — the frame
0 detector replay matches the measured geometry to the grid step.

RED on the nodrop base (4b4b3dc): tests 1 and 2 are BEHAVIOURAL reds —
without the pre-alert hold the robot closes into the contact zone
(free <= 0.75 m) while the body blocks.  Test 4 is red on the base only
in its telemetry assert (the shpr key); its behaviour asserts pass on
the base by design: a static look-alike costs nothing in either world, so
no behavioural red is possible for it.  Tests 3, 5 and 6 are guards green
in both worlds (test 6's default-vs-explicit comparison is vacuous on the
base, where the kwarg does not exist yet).

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_prereg.py
"""

from __future__ import annotations

import math
import os
import re
import sys
import unittest
from pathlib import Path

# Determinism: force single-threaded BLAS before numpy is imported.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import core  # noqa: E402  (scripts/core.py)

DT = 0.1                    # 10 Hz synthetic clock
LANE_HALF = 0.525           # run_32 track_width 1.05 m
STOP_ZONE = 0.75            # measured contact zone free distance
DECEL_LINE = 3.5            # sheep_release_free = slow_distance

# The measured run_32 sighting (robot frame, frame 0): centre and spans.
RUN32_W = (4.85, -1.08, 0.69, 1.11)
# The sheep blocked the track 15:02:36.578 .. 15:02:41.578; the sighting is
# 0.317 s after the block start -> the body strip lasts 4.68 s (frames 0..47).
RUN32_BODY_FRAMES = 47
# Measured crossing speed from the sim config (fixture motion only; the
# controller never reads it).
CROSS_MPS = 0.9


# ---------------------------------------------------------------------------
# Scene builders (WORLD frame; z = height above the flat ground at z = 0)
# ---------------------------------------------------------------------------

def ground_world(pose, x_max=9.0, y_max=7.0, step=0.4) -> np.ndarray:
    xs = np.arange(pose[0] - x_max, pose[0] + x_max + 1e-9, step)
    ys = np.arange(pose[1] - y_max, pose[1] + y_max + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(),
                            np.zeros_like(gx.ravel())))


def lane_walls_world() -> np.ndarray:
    """Lane boundary strips at y = +-LANE_HALF (x -2 .. 22 m, heights
    0.35/0.50 BELOW the sheep cluster window [0.55, 0.90])."""
    pts = []
    for z in (0.35, 0.50):
        for y in (LANE_HALF, -LANE_HALF):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def sheep_box_world(wx: float, wy: float, x_span: float,
                    y_span: float) -> np.ndarray:
    """Measured cluster fragment (3 height layers 0.62/0.72/0.82 on the
    0.05 x 0.075 m grid, height window [0.55, 0.90])."""
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(wy - y_span / 2.0, wy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def body_strip_world(wx: float, x_span: float) -> np.ndarray:
    """Physical lane-blocking body BELOW the cluster height window
    (z 0.32/0.42/0.52, full lane width): invisible to the sheep cluster
    gate, a normal obstacle for the corridor planner (measured stop line)."""
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(-LANE_HALF, LANE_HALF + 1e-9, 0.05)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.32, 0.42, 0.52):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def fragment_world(wx: float, wy: float) -> np.ndarray:
    """Degraded near-range fragment: compact 20-pt blob (4 x 5, 0.08 x
    0.12 m grid, one layer at z = 0.72).  n = 20 < sheep_min_points (28):
    the full cluster gates reject it (shc/shb stay 0), so it can never
    confirm through tier-1 — under tier-1-only confirmation it confirms
    nothing at all."""
    xs = wx + 0.08 * (np.arange(4) - 1.5)
    ys = wy + 0.12 * (np.arange(5) - 2.0)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((sx.ravel(), sy.ravel(),
                            np.full(sx.size, 0.72)))


def world_to_sensor(world: np.ndarray, pose, mount) -> np.ndarray:
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    base = np.empty_like(world, dtype=np.float64)
    base[:, 0] = world[:, 0] - x
    base[:, 1] = world[:, 1] - y
    base[:, 2] = world[:, 2]
    if yaw != 0.0:
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = base[:, 0].copy(), base[:, 1].copy()
        base[:, 0] = c * bx + s * by
        base[:, 1] = -s * bx + c * by
    rot = core.rotation_matrix(mount.roll, mount.pitch, mount.yaw)
    return (base - np.array([mount.x, mount.y, mount.z])) @ rot


# ---------------------------------------------------------------------------
# Scenario runner (fresh controller, 10 Hz, pose integrated from the
# ISSUED command; clouds built in world coords around the pose)
# ---------------------------------------------------------------------------

def make_ctrl(mount, params, prereg_on):
    """Build the controller with the pre-alert switch when the code under
    test supports it (the unfixed base raises TypeError -> RED run falls
    back to the unchanged default controller, so the red is behavioural)."""
    try:
        return core.ControllerCore(
            mount, params, sheep_prereg_enable=bool(prereg_on))
    except TypeError:
        return core.ControllerCore(mount, params)


def run_scenario(sheep_fn, body_fn, n_frames: int,
                 prereg_enable: bool = False) -> list:
    """Run a fresh ControllerCore at 10 Hz (recovery isolated as in the
    other sheep suites)."""
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    ctrl = make_ctrl(mount, params, prereg_enable)
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        box = sheep_fn(i, t, float(pose[0]))
        if box is not None:
            world = np.vstack((world, box if isinstance(box, np.ndarray)
                               else sheep_box_world(*box)))
        body = body_fn(i, t, float(pose[0]))
        if body is not None:
            world = np.vstack((world, body if isinstance(body, np.ndarray)
                               else body_strip_world(*body)))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        regime = ctrl.last_behavior_path
        dbg = dict(ctrl.last_debug)
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "regime": None if regime is None else tuple(regime),
            "free": dbg.get("free"),
            "shw": int(dbg.get("shw", 0)),
            "shc": int(dbg.get("shc", 0)),
            "shb": int(dbg.get("shb", 0)),
            "shpr": dbg.get("shpr", None),
            "shd": dbg.get("shd", "-"),
            "keys": set(dbg.keys()),
            "pose": pose.copy(),
        })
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

def parse_shd(shd: str) -> tuple | None:
    m = re.search(r"xy ([-\d.]+) ([-\d.]+) ([\d.]+) ([\d.]+)", shd or "")
    return tuple(float(g) for g in m.groups()) if m else None


def wait_frames(recs) -> list:
    return [r["i"] for r in recs
            if r["regime"] is not None and r["regime"][0] == "SHEEP_WAIT"]


def prereg_frames(recs) -> list:
    return [r["i"] for r in recs if r["shpr"] == 1]


def min_free(recs, i0: int = 0, i1: int | None = None) -> tuple[float, int]:
    vals = [(r["free"], r["i"]) for r in recs
            if r["free"] is not None
            and r["i"] >= i0 and (i1 is None or r["i"] <= i1)]
    return min(vals) if vals else (None, -1)


def fmt_trace(recs, i0: int, i1: int) -> str:
    rows = []
    for r in recs:
        if not (i0 <= r["i"] <= i1):
            continue
        free = "-" if r["free"] is None else "%.2f" % r["free"]
        reg = r["regime"][0] if r["regime"] else "-"
        rows.append(
            "  i=%3d t=%5.1f v=%5.2f free=%-5s shw=%d shc=%d shpr=%s %s"
            % (r["i"], r["t"], r["v"], free, r["shw"], r["shc"],
               r["shpr"], reg))
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# run_32 scene pieces
# ---------------------------------------------------------------------------

def _run32_box(i, t, rx):
    """Dense fragment box present in EXACTLY the sampled frame (frame 0)
    — the minimum 1 Hz-consistent reading (next 1 Hz samples shc=0)."""
    return RUN32_W if i == 0 else None


def _run32_body(i, t, rx):
    """Physical lane-blocking body strip: measured 5 s block from
    (almost) the sighting frame on (arm + 4.68 s = frames 0..47)."""
    return (RUN32_W[0], RUN32_W[2]) if i <= RUN32_BODY_FRAMES else None


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------

class SheepPreregTests(unittest.TestCase):
    """Pre-alert (preregistration) contract for single-frame sightings."""

    # ------------------------------------------------------------------
    # 1. run_32: single dense in-band frame — pre-alert hold prevents the
    #    contact without ever latching a wait.  BEHAVIOURAL RED on the
    #    nodrop base (free closes into the contact zone).
    # ------------------------------------------------------------------

    def test_1_run32_single_frame_prereg_prevents_contact(self):
        """run_32 (seed 996132): n43 c5(43 xy 4.85 -1.08 0.69 1.11),
        shc=1 shb=1, one 1 Hz sample only; the next samples shc=0 shb=0;
        shw=0; generic law into the contact zone (free 0.5-0.75 m).

        Desired: the single dense frame arms a pre-alert (shpr=1, 20
        frames = 2.0 s) and holds the robot at the existing clear line
        (free < 3.5 m -> v=0) so it never enters the contact zone while
        the body blocks; no confirmation evidence exists (the sighting is
        a single frame, the tier-1 2-frame confirm cannot latch it), so
        the wait never latches (shw=0); the pre-alert expires with no
        effect and the robot resumes at speed after the lane clears.

        RED on 4b4b3dc (behavioural, asserted first): no pre-alert hold,
        the robot closes into the contact zone (free <= 0.75 m) while the
        body blocks."""
        N = 80
        recs = run_scenario(_run32_box, _run32_body, N, prereg_enable=True)
        print("\n=== run_32 single dense frame (prereg ON attempt) ===")
        # --- premise: the frame-0 reconstruction matches the 1 Hz log --
        r0 = recs[0]
        self.assertEqual(r0["shc"], 1,
                         "run_32: premise -- the measured sighting frame "
                         "is not in-band (shc=%d)" % r0["shc"])
        self.assertEqual(r0["shb"], 1,
                         "run_32: premise -- the measured sighting frame "
                         "is not blocking (shb=%d)" % r0["shb"])
        g0 = parse_shd(r0["shd"])
        self.assertIsNotNone(g0, "run_32: premise -- no cluster summary")
        _gcx, _gcy, _gxs, _gys = g0
        m = re.match(
            r"n(\d+) c(\d+)\((\d+) xy ([-\d.]+) ([-\d.]+) ([-\d.]+) "
            r"([-\d.]+)\)", r0["shd"] or "")
        n0 = int(m.group(1)) if m else 0
        self.assertGreaterEqual(
            n0, 42,
            "run_32: premise -- frame-0 cluster n=%d < 42 (the removed "
            "tier-2 threshold): the fixture does not represent the dense "
            "measured sighting (n43)" % n0)
        cy0 = float(m.group(5)) if m else 0.0
        xs0 = float(m.group(6)) if m else 0.0
        ys0 = float(m.group(7)) if m else 0.0
        self.assertLess(abs(cy0 - RUN32_W[1]), 0.06,
                        "run_32: premise -- detected cy %.2f vs measured "
                        "-1.08 (grid tolerance)" % cy0)
        self.assertLess(abs(xs0 - RUN32_W[2]), 0.10,
                        "run_32: premise -- xspan %.2f vs measured 0.69"
                        % xs0)
        self.assertLess(abs(ys0 - RUN32_W[3]), 0.10,
                        "run_32: premise -- yspan %.2f vs measured 1.11"
                        % ys0)
        self.assertEqual(
            recs[1]["shc"], 0,
            "run_32: premise -- cluster present again in the next frame; "
            "the 1 Hz log is a single frame (next samples shc=0)")
        # --- behaviour (RED on the base): the contact zone is never
        # reached while the body blocks; no wait from a single frame.
        mf, mfi = min_free(recs, 0, RUN32_BODY_FRAMES)
        self.assertGreaterEqual(
            mf, 1.0,
            "run_32: robot closed to free %.2f m at frame %d (contact "
            "zone <= %.2f m) while the body blocked the lane — the "
            "nodrop controller has no fallback for a single sighting "
            "(the measured run_32 contact: touch 5.16 s after the "
            "sighting, shw=0)" % (mf, mfi, STOP_ZONE))
        wf = wait_frames(recs)
        self.assertEqual(
            wf, [],
            "run_32: wait latched at frame %s from a single frame "
            "without a second in-band image" % (wf[:3],))
        self.assertEqual(
            sum(r["shw"] for r in recs), 0,
            "run_32: shw=1 without a tier-1 two-frame confirm (shw must "
            "stay 0)")
        post = [r["v"] for r in recs[RUN32_BODY_FRAMES + 1:]]
        self.assertGreaterEqual(
            max(post), 2.0,
            "run_32: did not resume at speed after the lane cleared "
            "(v=%r)" % (post[:6],))
        # --- the pre-alert telemetry (ON only; the base red above is
        # already behavioural, this pins the armed window).
        pf = prereg_frames(recs)
        if not pf:
            self.fail(
                "run_32: the pre-alert never armed (no shpr warning) on "
                "the dense single frame n%d — the armed window is what "
                "holds the robot at the clear line" % n0)
        self.assertEqual(
            pf[0], 0,
            "run_32: pre-alert armed at frame %d, expected the sighting "
            "frame 0" % pf[0])
        self.assertEqual(
            pf, list(range(0, 20)),
            "run_32: pre-alert window is %r, expected frames 0..19 "
            "(20 sensor frames = 2.0 s: >= measured 1.000-1.156 s "
            "1 Hz spacing + one sampling interval)" % (pf,))
        # the hold at the existing clear line: while armed and the
        # planner free is below sheep_release_free (3.5 m), v = 0.
        for r in recs:
            if r["shpr"] == 1 and r["free"] is not None \
                    and r["free"] < DECEL_LINE:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "run_32: issued v=%.2f at i=%d while the pre-alert is "
                    "armed and free=%.2f < %.1f (the robot must hold at "
                    "the existing clear line)"
                    % (r["v"], r["i"], r["free"], DECEL_LINE))
        print("  pre-alert frames: %d..%d; min free %.2f m at i=%d "
              "(body frames 0..%d)" % (pf[0], pf[-1], mf, mfi,
                                       RUN32_BODY_FRAMES))
        print(fmt_trace(recs, 0, 24))

    # ------------------------------------------------------------------
    # 2. The tier-1-only cost: a degraded MOVING fragment (below the
    #    28-pt gate) no longer confirms a wait.  BEHAVIOURAL RED on the
    #    nodrop base (free closes into the contact zone without the
    #    pre-alert hold).
    # ------------------------------------------------------------------

    def test_2_degraded_moving_fragment_does_not_confirm(self):
        """The sighting frame is a dense in-band box (arm); the next
        frames show a degraded near-range fragment (20-pt blob, below
        the 28-pt full cluster gate) crossing the lane at the measured
        crossing speed.  Tier-1-only confirmation: the fragment never
        passes the gates, so the pre-alert expires WITHOUT a wait — this
        is the cost the removed motion confirm used to pay for, and the
        18-recording replay showed its false-positive class (the static
        wall cluster t3r1 "moved" >= 0.60 m by window/ground clipping
        alone -> 10.5 s false wait).  Safety still holds via the
        pre-alert hold + the generic law: no contact zone (min free
        >= 1.0 m) while the body blocks, no wait, resume after the clear.
        RED on 4b4b3dc (behavioural, asserted first): no pre-alert hold,
        the robot closes into the contact zone (free <= 0.75 m)."""
        N = 60

        def sheep_cloud(i, t, rx):
            if i == 0:
                return RUN32_W
            return fragment_world(RUN32_W[0], RUN32_W[1] + CROSS_MPS * t)

        def body(i, t, rx):
            return (RUN32_W[0], RUN32_W[2]) if i <= RUN32_BODY_FRAMES else None

        recs = run_scenario(sheep_cloud, body, N, prereg_enable=True)
        print("\n=== degraded moving fragment (tier-1-only cost) ===")
        # premise: the degraded fragment never passes the full gates ->
        # shc/shb stay 0 after the sighting frame (no tier-1 path).
        gate_hits = [r["i"] for r in recs[1:]
                     if r["shc"] > 0 or r["shb"] > 0]
        self.assertEqual(
            gate_hits, [],
            "fragment: premise -- the degraded fragment passed the full "
            "cluster gates at frames %s; the fixture must fail them "
            "(n=20 < 28)" % (gate_hits[:5],))
        # behaviour (RED on the base): no wait, no contact zone.
        self.assertEqual(
            wait_frames(recs), [],
            "fragment: wait latched from a degraded moving fragment "
            "(tier-1-only: the fragment below the 28-pt gate confirms "
            "nothing)")
        self.assertEqual(
            sum(r["shw"] for r in recs), 0,
            "fragment: shw=1 — a below-gate fragment confirmed a wait")
        mf, mfi = min_free(recs, 0, RUN32_BODY_FRAMES)
        self.assertGreaterEqual(
            mf, 1.0,
            "fragment: robot closed to free %.2f m at frame %d (contact "
            "zone <= %.2f m) while the body blocked — without the "
            "pre-alert hold the degraded sighting is a single frame with "
            "no fallback (measured run_32 contact class)"
            % (mf, mfi, STOP_ZONE))
        post = [r["v"] for r in recs[RUN32_BODY_FRAMES + 1:]]
        self.assertGreaterEqual(
            max(post), 2.0,
            "fragment: did not resume at speed after the lane cleared "
            "(v=%r)" % (post[:6],))
        # the pre-alert telemetry: armed on the sighting frame, 20-frame
        # window, expired without confirming.
        pf = prereg_frames(recs)
        self.assertEqual(
            pf, list(range(0, 20)),
            "fragment: pre-alert window %r, expected frames 0..19 (armed "
            "on the dense sighting, expired without a tier-1 second "
            "image)" % (pf,))
        for r in recs:
            if r["shpr"] == 1 and r["free"] is not None \
                    and r["free"] < DECEL_LINE:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "fragment: issued v=%.2f at i=%d while the pre-alert "
                    "is armed and free=%.2f < %.1f"
                    % (r["v"], r["i"], r["free"], DECEL_LINE))
        print("  pre-alert frames %d..%d; no wait; min free %.2f m at "
              "i=%d (tier-1-only cost pinned)"
              % (pf[0], pf[-1], mf, mfi))
        print(fmt_trace(recs, 0, 12))

    # ------------------------------------------------------------------
    # 3. Second full image: unchanged tier-1 confirm (2 consecutive frames)
    # ------------------------------------------------------------------

    def test_3_costant_box_tier1_unchanged(self):
        """A persistent full-gate in-band box still latches via the
        unchanged tier-1 2-consecutive-frame confirm at frame 1; the
        pre-alert is absorbed by the wait.  ON and OFF trajectories must
        agree frame-by-frame (the pre-alert adds nothing here)."""
        N = 30

        def box(i, t, rx):
            return RUN32_W if i <= 2 else None

        def body(i, t, rx):
            return (RUN32_W[0], RUN32_W[2]) if i <= RUN32_BODY_FRAMES else None

        on = run_scenario(box, body, N, prereg_enable=True)
        off = run_scenario(box, body, N, prereg_enable=False)
        print("\n=== persistent box: tier-1 unchanged ===")
        wf = wait_frames(on)
        self.assertTrue(wf, "tier-1: the wait never latched")
        self.assertEqual(
            wf[0], 1,
            "tier-1: latch at frame %d, expected frame 1 (2 consecutive "
            "in-band frames)" % wf[0])
        for r in on:
            if r["shw"] == 1:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "tier-1: issued v=%.2f during the wait at i=%d"
                    % (r["v"], r["i"]))
        # the pre-alert is cleared once the wait owns the frame (the key
        # does not exist at all on the base; it must not stay 1)
        self.assertNotEqual(
            on[1]["shpr"], 1,
            "tier-1: pre-alert still armed after the wait latched")
        # ON == OFF frame-by-frame (v, free, shw, regime)
        for a, b in zip(on, off):
            self.assertEqual(
                (a["v"], a["free"], a["shw"], a["regime"]),
                (b["v"], b["free"], b["shw"], b["regime"]),
                "tier-1: ON != OFF at frame %d (%r vs %r)"
                % (a["i"], (a["v"], a["free"], a["shw"]),
                   (b["v"], b["free"], b["shw"])))
        print("  wait latch frame %d; ON == OFF bit-identical (%d frames)"
              % (wf[0], N))

    # ------------------------------------------------------------------
    # 4. Negative: static fragment (no motion) -> no wait, expiry only.
    #    RED on the base is telemetry-only (the shpr key): by design a
    #    static look-alike is harmless in BOTH worlds, so no behavioural
    #    red is possible for this test.
    # ------------------------------------------------------------------

    def test_4_static_fragment_same_position_no_wait(self):
        """A static look-alike present in the sighting frame (arm) and
        afterwards only as a degraded static fragment at the SAME world
        position: it confirms nothing — no wait latches (under
        tier-1-only there is no motion path at all), the pre-alert
        expires after the 20-frame window with no effect, and the free
        corridor (free=10 >= 3.5) means the armed pre-alert costs no
        speed at all (v=3.0 throughout).
        Honest red note: on the nodrop base this test fails ONLY the
        shpr telemetry assert (no pre-alert exists there); every
        behavioural assert (no wait, no cost) passes on the base by
        design, because a static look-alike is harmless in either world."""
        N = 40

        def sheep_cloud(i, t, rx):
            if i == 0:
                return RUN32_W
            return fragment_world(RUN32_W[0], RUN32_W[1])

        recs = run_scenario(sheep_cloud, lambda i, t, rx: None, N,
                            prereg_enable=True)
        print("\n=== static fragment (no motion) ===")
        # behaviour: no wait, no cost (these pass on the base too).
        self.assertEqual(
            sum(r["shw"] for r in recs), 0,
            "static fragment: shw=1 — a static look-alike confirmed a "
            "wait")
        self.assertEqual(wait_frames(recs), [],
                         "static fragment: SHEEP_WAIT regime latched")
        for r in recs:
            self.assertGreaterEqual(
                r["v"], 2.9,
                "static fragment: v=%.2f at i=%d while the corridor is "
                "free (free=%s >= 3.5): no slowdown expected"
                % (r["v"], r["i"], r["free"]))
        # the pre-alert telemetry (ON only): armed on the dense frame,
        # 20-frame window, expired without confirming.  (Base: no shpr
        # key at all -> this test is red here on telemetry alone.)
        pf = prereg_frames(recs)
        if not pf:
            self.fail(
                "static fragment: the pre-alert did not arm on the dense "
                "single frame (no shpr)")
        self.assertEqual(pf, list(range(0, 20)),
                         "static fragment: pre-alert window %r, expected "
                         "frames 0..19" % (pf,))
        self.assertEqual(
            recs[20]["shpr"], 0,
            "static fragment: pre-alert did not expire after the window")
        print("  pre-alert frames %d..%d then expired; shw=0; v=3.0 "
              "throughout" % (pf[0], pf[-1]))

    # ------------------------------------------------------------------
    # 5. Negative: arm gates — only dense (n >= 42) in-band single frames
    # ------------------------------------------------------------------

    def test_5_arm_gates_dense_and_inband_only(self):
        """A thin single-frame sliver (n = 33 < 42) does not arm; a dense
        single frame outside the trigger band (|cy| = 1.3 m > 1.2 m) does
        not arm either.  Neither latches (nodrop single-frame contract)."""
        N = 30

        # thin sliver: 1 x-column, 11 y-rows over 1.2 m, 3 layers -> n=33
        def sliver(i, t, rx):
            if i != 0:
                return None
            ys = np.array([-0.6 + 0.12 * k for k in range(11)])
            pts = []
            for z in (0.62, 0.72, 0.82):
                pts.append(np.column_stack(
                    (np.full(ys.size, RUN32_W[0]),
                     ys + RUN32_W[1], np.full(ys.size, z))))
            return np.concatenate(pts)

        recs = run_scenario(sliver, lambda i, t, rx: None, N,
                            prereg_enable=True)
        print("\n=== thin sliver n=33 single frame ===")
        r0 = recs[0]
        m = re.match(r"n(\d+) c(\d+)\((\d+) xy ", r0["shd"] or "")
        n0 = int(m.group(1)) if m else 0
        self.assertGreaterEqual(
            n0, 28,
            "arm gate: premise -- the sliver n=%d < 28 is not a cluster "
            "at all (it must fail only the dense 42 threshold)" % n0)
        self.assertLess(
            n0, 42,
            "arm gate: premise -- the sliver n=%d >= 42 (fixture drifted)"
            % n0)
        self.assertNotIn(
            1, [r["shpr"] for r in recs],
            "arm gate: a thin n=%d < 42 single frame armed the pre-alert"
            % n0)
        self.assertEqual(wait_frames(recs), [],
                         "arm gate: thin single frame latched a wait")

        # dense but outside the trigger band (|cy| = 1.3 > 1.2, inside
        # the 1.35 blocking band -> shb=1 but no trigger)
        REC = (4.85, -1.30, 0.69, 1.11)

        def offband(i, t, rx):
            return REC if i == 0 else None

        recs2 = run_scenario(offband, lambda i, t, rx: None, N,
                             prereg_enable=True)
        print("\n=== dense out-of-band (|cy|=1.3) single frame ===")
        r0 = recs2[0]
        self.assertEqual(r0["shc"], 0,
                         "arm gate: premise -- |cy|=1.3 is inside the "
                         "trigger band (shc=%d)" % r0["shc"])
        self.assertEqual(r0["shb"], 1,
                         "arm gate: premise -- |cy|=1.3 is not a blocking "
                         "cluster (shb=%d)" % r0["shb"])
        self.assertNotIn(
            1, [r["shpr"] for r in recs2],
            "arm gate: a wrong-band cluster armed the pre-alert")
        self.assertEqual(wait_frames(recs2), [],
                         "arm gate: out-of-band single frame latched")

    # ------------------------------------------------------------------
    # 6. OFF path: bit-identical; the DEFAULT-constructed controller
    #    (no kwarg) is frame-identical to the explicit-OFF one, and
    #    neither carries the shpr debug key.
    # ------------------------------------------------------------------

    def test_6_off_path_default_equals_explicit_off(self):
        """With the switch OFF the controller is the nodrop base: no
        shpr key exists, and the DEFAULT-constructed controller (the
        constructor every other sheep suite uses — no kwarg at all) is
        frame-identical to the explicit ``sheep_prereg_enable=False``
        one: v, w, free, regime, shw, shc, shb, shd and the full
        last_debug key set.  The scene carries a tier-1 wait (persistent
        box frames 0..2) so the OFF world is not vacuous.
        On the nodrop base the kwarg does not exist yet, so the explicit
        construction falls back to the default controller and the
        comparison is vacuous there (the behavioural reds are tests 1/2);
        on the branch it exercises both constructors."""
        N = 30

        def box(i, t, rx):
            return RUN32_W if i <= 2 else None

        def body(i, t, rx):
            return (RUN32_W[0], RUN32_W[2]) if i <= RUN32_BODY_FRAMES else None

        mount = core.LidarMount()
        params = core.ControllerParams()
        params.recovery_enable = False
        params.sheep_min_path = 0.0
        try:
            explicit = core.ControllerCore(
                mount, params, sheep_prereg_enable=False)
        except TypeError:
            # Unfixed base: no such kwarg — fall back to the default
            # controller (both constructions are then the base default,
            # and the comparison below is vacuous by design).
            explicit = core.ControllerCore(mount, params)
        default = core.ControllerCore(mount, params)

        def run_pass(ctrl):
            pose = np.zeros(3)
            pd = 0.0
            walls = lane_walls_world()
            rows = []
            for i in range(N):
                t = i * DT
                world = np.vstack((ground_world(pose), walls))
                b = box(i, t, float(pose[0]))
                if b is not None:
                    world = np.vstack((world, sheep_box_world(*b)))
                bd = body(i, t, float(pose[0]))
                if bd is not None:
                    world = np.vstack((world, body_strip_world(*bd)))
                xyz = world_to_sensor(world, pose, mount)
                v, w = ctrl.process(xyz, t, pose=pose, path_distance=pd)
                d = ctrl.last_debug
                regime = ctrl.last_behavior_path
                rows.append((
                    float(v), float(w), d.get("free"),
                    None if regime is None else tuple(regime),
                    int(d.get("shw", 0)), int(d.get("shc", 0)),
                    int(d.get("shb", 0)), d.get("shd", "-"),
                    tuple(sorted(d.keys()))))
                pose[0] += v * DT * math.cos(pose[2])
                pose[1] += v * DT * math.sin(pose[2])
                pose[2] += w * DT
                step = math.hypot(v * DT, 0.0)
                if step < 1.0:
                    pd += step
            return rows

        a = run_pass(default)
        b = run_pass(explicit)
        for i, (ra, rb) in enumerate(zip(a, b)):
            self.assertEqual(
                ra, rb,
                "OFF path: default-constructed controller != explicit "
                "sheep_prereg_enable=False at frame %d (%r vs %r)"
                % (i, ra, rb))
        self.assertNotIn(
            "shpr", a[0][8],
            "OFF path: shpr debug key written with the switch OFF")
        self.assertNotIn(
            "shpr", b[0][8],
            "OFF path: shpr debug key written with the switch OFF")
        # scene sanity: the OFF world still carries the tier-1 wait
        self.assertEqual(
            a[1][4], 1,
            "OFF path: scene sanity — the tier-1 wait did not latch at "
            "frame 1 (shw=%d)" % a[1][4])
        print("\n=== OFF path (no shpr key; default == explicit OFF, "
              "%d frames) ===" % N)


if __name__ == "__main__":
    unittest.main(verbosity=2)
