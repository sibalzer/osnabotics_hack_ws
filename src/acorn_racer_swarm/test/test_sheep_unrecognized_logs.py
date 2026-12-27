#!/usr/bin/env python3
"""Regression test: sheep-crossing events the wait state machine missed.

Provenance
----------
Two scored series (outside the package) were run with the OLD trigger
configuration (sheep_trigger_y = 0.65 m, sheep_clear_time = 0.6 s, no
release free gate -- i.e. before the A1/B1 fix of e4fa2ad):

    srv_stillhold1_48_789b1f0
        8 sheep contacts, 6 unrecognised (shw = 0 over the whole
        crossing window)
    srv_combo_v3hold1_48_fcee667
        9 sheep contacts, 8 unrecognised

Per-event evidence is taken from the 1 Hz controller log
    cmd=... dbg n=... shw= shsw= shc= shb= shd=n<n> c<cells>(<n> xy <cx> <cy> <xspan> <yspan>)
and the Gazebo evaluator log
    SheepCrossing: sheep_XX starts crossing (robot D m away, V m/s)
    RaceEvaluator touched sheep
window = [crossing start - 1 s, touch + 1 s].  Full table in the external
report sheep_unrecognized/analysis.md (outside the package).

Families (14 unrecognised + 3 recognised-then-release contacts)
----------------------------------------------------------------
F1  body measured OUTSIDE the current 0.85 m trigger band
    (|cy| 0.87 .. 1.15 m) -- even the A1 band does not cover it:
        C1 combo run_02  cy=-0.87 (n184 c6, xy 1.73 -0.87 0.53 1.12)
        C2 combo run_05  cy=-0.87 (n154 c7, xy 1.91 -0.87 0.54 1.24)
        S1 stillhold run_01 cy=-0.96 (n126 c7, xy 2.60 -0.96 0.55 1.08)
        C5 combo run_24  cy=-0.96 (n47 c5, xy 3.76 -0.96 0.45 0.92)
        S4 stillhold run_06 cy=-1.08 (n131 c7, xy 2.53 -1.08 0.60 1.14)
        S3 stillhold run_04 cy=-1.10 (n85 c7, xy 3.12 -1.10 0.58 1.12)
        S5 stillhold run_19 cy=-1.13 (n59 c5, xy 3.87 -1.13 0.44 0.86)
        C8 combo run_40/sheep_01 cy=+1.15 (n82 c5, xy 3.13 1.15 0.63 1.04)
            [C8 report-only: at the last sample the body was still
             1.15 m from the lane centre, outside the lane, so a static
             reconstruction cannot block the lane -> no scenario test;
             the band-miss classification (|cy| > 0.85) stands]
F2  body measured INSIDE the 0.85 m band but visible only in isolated
    1 Hz samples (no >= 2-consecutive-frame burst provable from the log):
        S8 stillhold run_33, two samples 1.065 s apart (03:19:23.547 /
           03:19:24.612, v 2.97/2.98 m/s):
             rel+2.7: xy 6.24 -0.71 0.31 1.14 (n28 c5)
             rel+3.8: xy 3.08 -0.77 0.32 1.17 (n86 c7)
        C3 combo run_16 single sample: xy 3.75 -0.83 0.23 1.22 (n56 c5)
        C4 combo run_23 single sample: xy 2.60 -0.84 0.55 1.03 (n94 c6)
        C9 combo run_41 single sample: xy 2.85 +0.77 0.21 1.23 (n43 c5)
F3  no cluster in ANY 1 Hz sample of the window (not derivable from the
    log -> report-only, no fixture):
        S2 stillhold run_02 (shd_candidates n=0, max shb=0 over all 12
           window samples; n = 1600..3500 lidar points, dense returns)
F4  recognised (wait latched) but the OLD 0.6 s clear release let the
    robot re-creep into the contact zone before the crossing ended
    (free at release 0.75-2.5 m, below the current 3.5 m free gate)
    -> covered by the existing B/C scenarios of
    test_sheep_contact_fix.py, report-only:
        S6 stillhold run_21, S7 stillhold run_22, C7 combo run_40/sheep_00

1 Hz limit (stated once, applies to all cases)
----------------------------------------------
The controller log samples the 10 Hz controller state once per second:
a cluster present in k samples was visible in >= k 10 Hz frames; the
frames between samples (and any sub-1 s gap) are not resolvable.  These
tests therefore reconstruct only what the log proves:  the isolated
variants place the crossing body in EXACTLY the sampled 10 Hz frames
(the minimum consistent reading); the persistent variants assume the
maximum consistent reading (body present for the whole approach).  No
intermediate frames are invented.  Consequence: on the 0.85 m /
confirm_frames = 2 code the F2 isolated variants were RED for
sparser-than-2-frame visibility (the persistent F2a variant, GREEN,
proved the band itself was not the problem for F2).  The wip/sheep-fix
final state keeps only the tier-1 confirm (2 consecutive in-band frames,
legacy, unchanged): the single-frame tier-2 latch that 486059d added
was REMOVED again after the 8-recording false-latch replay (three
measured false latches on static bale/wall/terrain look-alikes, all
single dense frames -- plan section 9a), so F2b/F2c/F2d are re-pinned
to the documented no-single-frame-latch contract below.

Expected outcome on this worktree (wip/sheep-fix final: A2 band 1.2 m +
tier-1 latch only [2 consecutive in-band frames; the single-frame
tier-2 path is gone] + motion-coupled release tail [2.5 s mid-lane /
0.3 s at the band edge, plus the B1 free >= 3.5 m gate])
--------------------------------------------------
    GREEN (11): F1a..F1f (band 1.2 m covers |cy| 0.87-1.13; the
                     persistent body latches via tier 1 at frame 1,
                     the legacy 2-consecutive-frame confirm)
                 F2a (a persistent in-band body latches at frame 1 via
                     tier 1 -- the original 0.85 m band pin; with no
                     single-frame path at all, no re-pin was needed)
                 F2b, F2c, F2d (isolated 1-2-sample visibility: the
                     wait NO LONGER latches -- the single-frame tier-2
                     latch was removed because it is exactly what
                     produced the measured false latches; the robot
                     falls back to the generic obstacle behaviour
                     toward the body strip.  Documented residual: a
                     crossing visible in a single (or two non-
                     consecutive) frame(s) is not latched; only a
                     >= 2-consecutive-frame presence (tier 1) latches.
                     No fixed sheep times or speeds were introduced
                     to recover it.)
                 old065 (the old 0.65 m band, as an explicit override,
                     still reproduces the observed miss -- the band is
                     a parameter, not hardcoded behaviour)

Baseline before the fix (67ebfe9: A1 0.85 m + B1,
sheep_confirm_frames = 2): RED (9) F1a..F1f, F2b, F2c, F2d; GREEN (2)
F2a, old065.  (486059d had additionally turned F2b/F2c/F2d GREEN via
the single-frame tier-2 latch -- reverted by the false-latch replay,
see plan section 9a.)

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_unrecognized_logs.py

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
# characterization suite does the same; see replay_reference.py).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import core  # noqa: E402  (scripts/core.py)

DT = 0.1                    # 10 Hz synthetic clock
LANE_HALF = 0.45            # 0.9 m lane (the narrow scored tracks)
X_SHEEP = 8.0               # longitudinal position of the persistent body
N_FRAMES = 60               # 6 s capture
STOP_ZONE = 1.0              # free distance of the measured contact zone


# ---------------------------------------------------------------------------
# Measured evidence (fixture data; the numbers are the 1 Hz log values,
# series/run keys match the report analysis.md)
# ---------------------------------------------------------------------------

MEASURED = {
    # F1: persistent-body variants (|cy| > 0.85 -> band miss today)
    "C1": dict(series="srv_combo_v3hold1_48_fcee667", run="run_02",
               sheep="sheep_00", touch="03:47:41.518Z", start="03:47:33.223Z",
               dt_touch=8.29, robot_dist=17.55,
               cx=1.73, cy=-0.87, xs=0.53, ys=1.12, n=184, cells=6, rel=+5.7),
    "S1": dict(series="srv_stillhold1_48_789b1f0", run="run_01",
               sheep="sheep_00", touch="02:53:41.813Z", start="02:53:33.718Z",
               dt_touch=8.10, robot_dist=17.57,
               cx=2.60, cy=-0.96, xs=0.55, ys=1.08, n=126, cells=7, rel=+5.2),
    "S3": dict(series="srv_stillhold1_48_789b1f0", run="run_04",
               sheep="sheep_00", touch="02:53:17.347Z", start="02:53:09.498Z",
               dt_touch=7.85, robot_dist=17.57,
               cx=3.12, cy=-1.10, xs=0.58, ys=1.12, n=85, cells=7, rel=+5.2),
    "S4": dict(series="srv_stillhold1_48_789b1f0", run="run_06",
               sheep="sheep_00", touch="02:56:40.365Z", start="02:56:32.655Z",
               dt_touch=7.71, robot_dist=17.57,
               cx=2.53, cy=-1.08, xs=0.60, ys=1.14, n=131, cells=7, rel=+5.3),
    "S5": dict(series="srv_stillhold1_48_789b1f0", run="run_19",
               sheep="sheep_00", touch="03:06:02.012Z", start="03:05:53.233Z",
               dt_touch=8.78, robot_dist=13.26,
               cx=3.87, cy=-1.13, xs=0.44, ys=0.86, n=59, cells=5, rel=+3.0),
    "C5": dict(series="srv_combo_v3hold1_48_fcee667", run="run_24",
               sheep="sheep_00", touch="04:04:18.506Z", start="04:04:09.811Z",
               dt_touch=8.69, robot_dist=13.39,
               cx=3.76, cy=-0.96, xs=0.45, ys=0.92, n=47, cells=5, rel=+3.1),
    # F2: isolated-visibility variants (|cy| <= 0.85 at the sample frame)
    "S8a": dict(series="srv_stillhold1_48_789b1f0", run="run_33",
                sheep="sheep_00", touch="03:19:27.321Z", start="03:19:20.825Z",
                dt_touch=6.50, robot_dist=14.58,
                cx=6.24, cy=-0.71, xs=0.31, ys=1.14, n=28, cells=5, rel=+2.7),
    "S8b": dict(series="srv_stillhold1_48_789b1f0", run="run_33",
                sheep="sheep_00", touch="03:19:27.321Z", start="03:19:20.825Z",
                dt_touch=6.50, robot_dist=14.58,
                cx=3.08, cy=-0.77, xs=0.32, ys=1.17, n=86, cells=7, rel=+3.8),
    "C3": dict(series="srv_combo_v3hold1_48_fcee667", run="run_16",
               sheep="sheep_00", touch="03:56:36.961Z", start="03:56:29.834Z",
               dt_touch=7.13, robot_dist=18.63,
               cx=3.75, cy=-0.83, xs=0.23, ys=1.22, n=56, cells=5, rel=+5.6),
    "C9": dict(series="srv_combo_v3hold1_48_fcee667", run="run_41",
               sheep="sheep_01", touch="04:22:19.486Z", start="04:22:12.668Z",
               dt_touch=6.82, robot_dist=18.72,
               cx=2.85, cy=+0.77, xs=0.21, ys=1.23, n=43, cells=5, rel=+5.7),
}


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


def sheep_box_world(wx: float, wy: float, x_span: float,
                    y_span: float) -> np.ndarray:
    """The MEASURED cluster fragment of the crossing body, in world
    coords, centred at (wx, wy).

    3 height layers (0.62/0.72/0.82) on a 0.05 x 0.075 m grid, i.e. the
    part of the body inside the cluster height window [0.55, 0.90].
    The span arguments are the MEASURED cluster bounding-box spans
    (xspan/yspan of the 1 Hz shd evidence), so the synthetic cluster
    reproduces the measured geometry (cx/cy = box centre, spans =
    x_span/y_span to one grid step).
    """
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(wy - y_span / 2.0, wy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def body_strip_world(wx: float, x_span: float) -> np.ndarray:
    """The physical crossing body BELOW the cluster height window.

    Full lane width (y +-LANE_HALF), x span = the measured fragment
    xspan, 3 height layers 0.32/0.42/0.52 m.  This is what actually
    blocked the scored lane ("blocks the track for X s" in the Gazebo
    log): the 0.55-0.90 m cluster fragment only is a fragment of the
    body (the height window), so the low part is invisible to the sheep
    cluster gate (height < sheep_min_height) but is a normal obstacle
    for the corridor planner.  Without it the planner squeezes through
    the sliver of lane the fragment does not cover (free stays 10 m,
    the robot never stops) and the scenario no longer reproduces the
    measured stop/contact-zone behaviour.
    """
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(-LANE_HALF, LANE_HALF + 1e-9, 0.05)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.32, 0.42, 0.52):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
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
# Scenario runner (fresh controller, 10 Hz, pose integrated from the ISSUED
# command; clouds are built in world coords around the pose)
# ---------------------------------------------------------------------------

def run_scenario(sheep_fn, n_frames: int, trigger_y: float | None = None,
                 body_fn=None) -> list:
    """Run a fresh ControllerCore at 10 Hz.

    ``sheep_fn(i, t, robot_x)`` returns None or a world-frame fragment
    box ``(wx, wy, x_span, y_span)`` for frame ``i``; ``body_fn`` (same
    signature) returns None or a world-frame body strip ``wx, x_span``
    (the physical body below the cluster window, see body_strip_world).
    When ``trigger_y`` is given the trigger band is overridden (used
    once, to document the old 0.65 m band); the code under test is
    otherwise untouched.
    """
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    if trigger_y is not None:
        params.sheep_trigger_y = trigger_y
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        box = sheep_fn(i, t, float(pose[0]))
        if box is not None:
            world = np.vstack((world, sheep_box_world(*box)))
        strip = body_fn(i, t, float(pose[0])) if body_fn is not None else None
        if strip is not None:
            world = np.vstack((world, body_strip_world(*strip)))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        regime = ctrl.last_behavior_path
        dbg = ctrl.last_debug
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "regime": None if regime is None else tuple(regime),
            "free": dbg.get("free"),
            "shw": int(dbg.get("shw", 0)),
            "shc": int(dbg.get("shc", 0)),
            "shb": int(dbg.get("shb", 0)),
            "shd": dbg.get("shd", "-"),
            "pose": pose.copy(),
            "box": box,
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

_REF: list | None = None


def reference_records(n_frames: int) -> list:
    """Reference trajectory with the body strip present but NO cluster
    fragment (the trajectory every scenario approximately follows),
    cached (identical for every scenario: same fresh controller, no
    fragment in the cloud)."""
    global _REF
    if _REF is None or len(_REF) != n_frames:
        _REF = run_scenario(
            lambda i, t, rx: None, n_frames,
            body_fn=lambda i, t, rx: (X_SHEEP, 0.5))
    return _REF


def frame_nearest_x(recs, x_target: float) -> int:
    """First frame whose (pre-command) robot x is nearest x_target."""
    return min(recs, key=lambda r: abs(r["pose"][0] - x_target))["i"]


def box_world_at(rec, cx: float, cy: float) -> tuple[float, float]:
    """World position of a body whose ROBOT-frame centre is (cx, cy) in
    the recorded frame (exact inverse of the world_to_sensor rotation)."""
    px, py, yaw = rec["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    return px + c * cx - s * cy, py + s * cx + c * cy


def eff_cy(rec, box) -> float:
    """Robot-frame centre-y of a world-frame box (for the band premise)."""
    wx, wy, _xs, _ys = box
    px, py, yaw = rec["pose"]
    bx, by = wx - px, wy - py
    return -math.sin(yaw) * bx + math.cos(yaw) * by


def eff_cx(rec, box) -> float:
    wx, wy, _xs, _ys = box
    px, py, yaw = rec["pose"]
    bx, by = wx - px, wy - py
    return math.cos(yaw) * bx + math.sin(yaw) * by


def wait_frames(recs) -> list:
    return [r["i"] for r in recs
            if r["regime"] is not None and r["regime"][0] == "SHEEP_WAIT"]


def min_free(recs) -> tuple[float, int]:
    vals = [(r["free"], r["i"]) for r in recs if r["free"] is not None]
    return min(vals)


def parse_shd(shd: str) -> tuple | None:
    """Parse the first 'xy cx cy xspan yspan' of a shd summary string."""
    m = re.search(r"xy ([-\d.]+) ([-\d.]+) ([\d.]+) ([\d.]+)", shd)
    return tuple(float(g) for g in m.groups()) if m else None


def fmt_trace(recs, i0: int, i1: int) -> str:
    """Compact per-frame trace: v, free, shw/shc/shb."""
    rows = []
    for r in recs:
        if not (i0 <= r["i"] <= i1):
            continue
        free = "-" if r["free"] is None else "%.2f" % r["free"]
        rows.append("  i=%3d t=%5.1f v=%5.2f free=%-4s shw/shc/shb=%d/%d/%d"
                    % (r["i"], r["t"], r["v"], free,
                       r["shw"], r["shc"], r["shb"]))
    return "\n".join(rows)


def last_frame(recs) -> int:
    return recs[-1]["i"]


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------

class SheepUnrecognizedLogTests(unittest.TestCase):
    """Regression cases for the unrecognised sheep crossings of the two
    scored series (11 tests: 6 F1 band-miss persistent, F2a persistent
    in-band, 3 F2 isolated-visibility no-latch contract, old-band
    reproduction)."""

    # ------------------------------------------------------------------
    # F1: |cy| > 0.85, persistent body (maximum consistent reading)
    # ------------------------------------------------------------------

    def _f1(self, key: str, name: str) -> list:
        ev = MEASURED[key]
        recs = run_scenario(
            lambda i, t, rx: (X_SHEEP, ev["cy"], ev["xs"], ev["ys"]),
            N_FRAMES,
            body_fn=lambda i, t, rx: (X_SHEEP, ev["xs"]))
        print("\n=== %s (%s %s, %s; cy=%.2f m) ==="
              % (name, ev["series"], ev["run"], ev["sheep"], ev["cy"]))
        print("  touch %s, crossing start %s, dt_to_touch %.2f s, "
              "robot %.1f m away" % (ev["touch"], ev["start"],
                                     ev["dt_touch"], ev["robot_dist"]))
        # --- premise (reproduces the measured observation) ------------
        # The premises pin only what the measured log proves and hold
        # for any code under the same fixture (so a band fix cannot
        # turn a GREEN into a premise failure): persistent detection of
        # the body plus the measured cluster geometry at frame 0 (the
        # frame-0 cloud is code-invariant).  The per-event 1 Hz cx is
        # frame-mapping dependent (see docstring) and is recorded in
        # MEASURED for the report, not asserted here.
        band = core.ControllerParams().sheep_trigger_y
        # (a) Persistent visibility: the body is detected in EVERY frame
        # of the approach in which the fragment is fully in range (no
        # x >= 1.2 mask truncation at the fragment front).  This is the
        # maximum 1 Hz-consistent reading (body present for the whole
        # approach); the measured sample proves it was visible at the
        # sample instant at least.
        untrunc = [r for r in recs
                   if r["box"] is not None
                   and eff_cx(r, r["box"]) - ev["xs"] / 2.0 >= 1.2]
        self.assertGreaterEqual(
            len(untrunc), 3,
            "%s: premise -- the fragment was never fully in range in "
            "this reconstruction (only %d untruncated frames)"
            % (name, len(untrunc)))
        missing = [r["i"] for r in untrunc if r["shd"] == "-"]
        if missing:
            self.fail(
                "%s: premise -- the persistent body was not detected in "
                "fully-in-range frames %s ... (cluster gates)"
                % (name, missing[:5]))
        # (b) Geometry fidelity at frame 0: the detected centre and
        # spans match the measured 1 Hz values up to the 0.05 x 0.075 m
        # grid discretisation (see docstring).
        r0 = recs[0]
        self.assertNotEqual(
            r0["shd"], "-",
            "%s: premise -- the crossing body was not detected at "
            "frame 0 (cluster gates)" % name)
        g0 = parse_shd(r0["shd"])
        self.assertIsNotNone(g0,
                             "%s: premise -- no cluster summary" % name)
        _g0cx, g0cy, g0xs, g0ys = g0
        self.assertLess(
            abs(g0cy - ev["cy"]), 0.06,
            "%s: premise -- frame-0 detected cy %.2f vs measured %.2f "
            "(grid tolerance 0.075 m; the reconstruction geometry "
            "drifted)" % (name, g0cy, ev["cy"]))
        self.assertLess(
            abs(g0xs - ev["xs"]), 0.10,
            "%s: premise -- frame-0 detected xspan %.2f vs measured %.2f"
            % (name, g0xs, ev["xs"]))
        self.assertLess(
            abs(g0ys - ev["ys"]), 0.10,
            "%s: premise -- frame-0 detected yspan %.2f vs measured %.2f"
            % (name, g0ys, ev["ys"]))
        # --- desired behaviour (RED on the current code) ---------------
        mf, mfi = min_free(recs)
        _why = (
            "the measured offset cy=%.2f m is outside the current "
            "trigger band (%.2f m), so the trigger stayed silent and "
            "the robot ran the generic deceleration law into the "
            "stop/contact zone, exactly as in the measured run"
            % (ev["cy"], band)
            if abs(ev["cy"]) > band else
            "the wait did not hold the crossing body at its measured "
            "offset")
        self.assertGreaterEqual(
            mf, 2.0,
            "%s: the robot closed to free %.2f m of the body at frame "
            "%d (contact zone <= %.2f m) without the wait holding -- "
            "%s.  Measured run: touch %s, %.2f s after the crossing "
            "started" % (name, mf, mfi, STOP_ZONE, _why, ev["touch"],
                          ev["dt_touch"]))
        wf = wait_frames(recs)
        self.assertTrue(
            wf,
            "%s: the sheep wait never latched at all -- %s"
            % (name, _why))
        for r in recs[wf[0]:]:
            self.assertLessEqual(
                r["v"], 0.05,
                "%s: issued v=%.2f while waiting at i=%d"
                % (name, r["v"], r["i"]))
        print("  min free %.2f m at i=%d; wait frames: %s; last frames:"
              % (mf, mfi, wf or "none"))
        print(fmt_trace(recs, N_FRAMES - 8, N_FRAMES - 1))
        return recs

    def test_F1a_combo_run02_cy_m087(self):
        self._f1("C1", "F1a_band_miss_087")

    def test_F1b_stillhold_run01_cy_m096(self):
        self._f1("S1", "F1b_band_miss_096")

    def test_F1c_stillhold_run04_cy_m110(self):
        self._f1("S3", "F1c_band_miss_110")

    def test_F1d_stillhold_run06_cy_m108(self):
        self._f1("S4", "F1d_band_miss_108")

    def test_F1e_stillhold_run19_cy_m113(self):
        self._f1("S5", "F1e_band_miss_113")

    def test_F1f_combo_run24_cy_m096(self):
        self._f1("C5", "F1f_band_miss_096")

    # ------------------------------------------------------------------
    # F2: |cy| <= 0.85
    # ------------------------------------------------------------------

    def test_F2a_stillhold_run33_persistent_inband_green(self):
        """S8 sample 1 geometry, persistent body (maximum consistent
        reading).  The band covers cy = -0.71 m, so the wait latches and
        the robot never leaves the lane.  GREEN -- band + tier-1
        coverage.

        Re-pin history: on the 0.85 m / confirm_frames = 2 code the
        latch was frame 1 (2 consecutive in-band frames).  486059d's
        immediate single-frame tier-2 latch moved it to frame 0; that
        tier-2 path was then removed entirely (false-latch replay,
        plan section 9a), so the latch is back at frame 1 -- no pin
        change vs the 0.85 m baseline."""
        ev = MEASURED["S8a"]
        recs = run_scenario(
            lambda i, t, rx: (X_SHEEP, ev["cy"], ev["xs"], ev["ys"]),
            N_FRAMES,
            body_fn=lambda i, t, rx: (X_SHEEP, ev["xs"]))
        print("\n=== F2a_persistent_inband (%s %s, %s; cy=%.2f m) ==="
              % (ev["series"], ev["run"], ev["sheep"], ev["cy"]))
        print("  touch %s, crossing start %s, dt_to_touch %.2f s, "
              "robot %.1f m away" % (ev["touch"], ev["start"],
                                     ev["dt_touch"], ev["robot_dist"]))
        # premise: the measured geometry is what the detector sees
        band = core.ControllerParams().sheep_trigger_y
        deep = [r for r in recs
                if r["box"] is not None
                and 2.0 <= eff_cx(r, r["box"]) and r["shd"] != "-"]
        self.assertGreaterEqual(len(deep), 3,
                                "F2a: premise -- the synthetic body was "
                                "detected in only %d frames" % len(deep))
        got = parse_shd(deep[0]["shd"])
        self.assertIsNotNone(got, "F2a: premise -- no cluster summary")
        gcx, gcy, gxs, gys = got
        self.assertLess(abs(gcy - ev["cy"]), 0.05,
                        "F2a: premise -- detected cy %.2f vs measured %.2f"
                        % (gcy, ev["cy"]))
        inband = [r for r in recs
                  if r["box"] is not None
                  and 1.0 <= eff_cx(r, r["box"])
                  and abs(eff_cy(r, r["box"])) <= band]
        self.assertGreaterEqual(
            len(inband), 3,
            "F2a: premise -- the persistent body left the trigger band "
            "(yaw drift in the reconstruction; only %d in-band frames)"
            % len(inband))
        # desired behaviour: latch at frame 1, stop far away
        wf = wait_frames(recs)
        self.assertTrue(wf, "F2a: the sheep wait never latched")
        self.assertEqual(
            wf[0], 1,
            "F2a: latch at frame %d, expected frame 1 -- the persistent "
            "body is in-band on consecutive frames, so the tier-1 2- "
            "frame confirm fires (the absence-confirmed tier 2 never "
            "arms on a continuous body)" % wf[0])
        mf, _ = min_free(recs)
        self.assertGreaterEqual(
            mf, 2.0,
            "F2a: robot closed to free %.2f m of the body" % mf)
        for r in recs[wf[0]:]:
            self.assertLessEqual(
                r["v"], 0.05,
                "F2a: issued v=%.2f while waiting at i=%d" % (r["v"], r["i"]))
        print("  latch frame %d; min free %.2f m" % (wf[0], mf))
        print(fmt_trace(recs, 0, 5))

    def _isolated(self, keys: tuple[str, ...], name: str,
                  note: str) -> list:
        """Shared runner for the isolated-visibility variants: the body
        is present in EXACTLY the sampled 10 Hz frames (minimum
        1 Hz-consistent reading, no invented intermediate frames)."""
        evs = [MEASURED[k] for k in keys]
        ref = reference_records(N_FRAMES)
        boxes: dict[int, tuple] = {}
        for ev in evs:
            f = frame_nearest_x(ref, X_SHEEP - ev["cx"])
            wx, wy = box_world_at(ref[f], ev["cx"], ev["cy"])
            boxes[f] = (wx, wy, ev["xs"], ev["ys"])
        frames = sorted(boxes)
        recs = run_scenario(
            lambda i, t, rx: boxes.get(i), N_FRAMES,
            body_fn=lambda i, t, rx: (X_SHEEP, evs[0]["xs"]))
        print("\n=== %s (%s; sample frames %s) ==="
              % (name, "; ".join("%s %s" % (e["series"], e["run"])
                                 for e in evs), frames))
        for ev in evs:
            print("  touch %s, crossing start %s, dt_to_touch %.2f s, "
                  "robot %.1f m away; sample rel%+.1f s: xy %.2f %.2f "
                  "%.2f %.2f (n%d c%d)"
                  % (ev["touch"], ev["start"], ev["dt_touch"],
                     ev["robot_dist"], ev["rel"], ev["cx"], ev["cy"],
                     ev["xs"], ev["ys"], ev["n"], ev["cells"]))
        if len(frames) > 1:
            print("  sample spacing: %.2f s (measured 1.065 s; the "
                  "scenario's approach speed sets the frame indices)"
                  % ((recs[frames[1]]["t"] - recs[frames[0]]["t"])))
        # --- premise: the body is detected in each sampled frame ------
        # No latch can fire in this scenario (the box exists only in the
        # sampled, non-consecutive frame(s); the single-frame tier-2
        # path is gone and the tier-1 confirm never reaches 2), so the
        # robot stays on the reference trajectory throughout and the
        # measured (cx, cy) mapping holds in EVERY sampled frame (1 Hz
        # frame-mapping tolerance on cx).
        for ev, f in zip(evs, frames):
            r = recs[f]
            self.assertNotEqual(
                r["shd"], "-",
                "%s: premise -- the synthetic body was not detected in "
                "the sampled frame %d (cluster gates)" % (name, f))
            got = parse_shd(r["shd"])
            self.assertIsNotNone(got, "%s: premise -- no cluster summary "
                                       "in sample frame %d" % (name, f))
            gcx, gcy, _gxs, _gys = got
            self.assertLess(abs(gcy - ev["cy"]), 0.05,
                            "%s: premise -- detected cy %.2f vs measured "
                            "%.2f in sample frame %d"
                            % (name, gcy, ev["cy"], f))
            self.assertLess(abs(gcx - ev["cx"]), 0.40,
                            "%s: premise -- detected cx %.2f vs measured "
                            "%.2f in sample frame %d (1 Hz frame mapping "
                            "tolerance)" % (name, gcx, ev["cx"], f))
        # --- desired behaviour (nodrop contract) ----------------------
        # The single-frame tier-2 latch was removed because it is what
        # produced the three measured false latches on static
        # bale/wall/terrain look-alikes (plan section 9a).  An isolated
        # 1-2-sample presence must therefore NOT latch: only a
        # >= 2-consecutive-frame presence (tier 1) latches.  Documented
        # residual: a crossing visible in a single (or two non-
        # consecutive) frame(s) is not latched -- no fixed sheep times
        # or speeds were introduced to recover it.
        wf = wait_frames(recs)
        self.assertFalse(
            wf,
            "%s: the sheep wait latched at frame %d although the "
            "crossing body was present only in %d non-consecutive "
            "sampled frame(s) -- the no-single-frame-latch contract "
            "was broken (a >= 2-frame presence or a spurious cluster "
            "is suspected)" % (name, wf[0] if wf else -1, len(frames)))
        # context: the robot was still approaching when the body was last
        # seen (the measured run touched 5.7-8.8 s after the start)
        last = recs[frames[-1]]
        wx = boxes[frames[-1]][0]
        wy = boxes[frames[-1]][1]
        d = math.hypot(last["pose"][0] - wx, last["pose"][1] - wy)
        self.assertGreater(
            d, 1.0,
            "%s: context -- robot already within %.2f m of the body when "
            "it was last seen (expected still approaching)" % (name, d))
        print("  min free %.2f m; robot %.1f m from the body at the last "
              "sample" % (min_free(recs)[0], d))
        print(fmt_trace(recs, max(0, frames[0] - 3), frames[-1] + 3))
        return recs

    def test_F2b_stillhold_run33_two_sample_burst(self):
        """S8: the body was measured at cy = -0.71 m (rel+2.7 s) and
        cy = -0.77 m (rel+3.8 s) -- 1.065 s apart, both inside the band.
        Minimum 1 Hz-consistent reading: present in exactly those two
        10 Hz frames, 10-11 frames apart, so no 2-consecutive-frame burst
        exists.  NODROP (wip/sheep-fix final): the wait does NOT latch --
        the single-frame tier-2 path is gone and the tier-1 confirm
        never reaches 2, so the isolated presence is a documented
        residual (see _isolated and plan section 9a).  No latch means no
        trajectory deviation, so the measured (cx, cy) mapping holds in
        every sampled frame."""
        self._isolated(("S8a", "S8b"), "F2b_two_sample_burst",
                       "two sampled frames 1.065 s apart")

    def test_F2c_combo_run16_single_sample_cy_m083(self):
        """C3: single sample xy 3.75 -0.83 (n56 c5), inside the band.
        Minimum 1 Hz-consistent reading: present in exactly one 10 Hz
        frame.  NODROP (wip/sheep-fix final): the wait does NOT latch --
        no single-frame tier-2 path exists anymore and the tier-1
        confirm never reaches 2; documented residual (plan section
        9a)."""
        self._isolated(("C3",), "F2c_single_sample_083",
                       "one sampled frame")

    def test_F2d_combo_run41_single_sample_cy_p077(self):
        """C9: single sample xy 2.85 +0.77 (n43 c5), the thinnest measured
        xspan (0.21 m), positive lane side.  Minimum 1 Hz-consistent
        reading: present in exactly one 10 Hz frame.  NODROP (wip/sheep-
        fix final): the wait does NOT latch -- no single-frame tier-2
        path exists anymore and the tier-1 confirm never reaches 2;
        documented residual (plan section 9a)."""
        self._isolated(("C9",), "F2d_single_sample_p077",
                       "one sampled frame")

    # ------------------------------------------------------------------
    # Old-band reproduction (GREEN: documents WHY the old series missed)
    # ------------------------------------------------------------------

    def test_old_trigger_065_reproduces_observed_miss(self):
        """S8 sample 1 geometry (cy = -0.71 m, persistent) against the OLD
        0.65 m trigger band: the body is detected in every approach frame
        (shb = 1) but the trigger stays silent (|cy| = 0.71 > 0.65,
        shc = 0), so the wait never latches and the generic deceleration
        law stops the robot in the contact zone (free < STOP_ZONE) --
        exactly the measured old-band failure (run_33 touched 6.5 s
        after the crossing started).  GREEN: pins the old-band miss for
        the record (explicit trigger override, independent of the
        default band)."""
        ev = MEASURED["S8a"]
        OLD_TRIGGER_Y = 0.65   # the value of both scored series
        recs = run_scenario(
            lambda i, t, rx: (X_SHEEP, ev["cy"], ev["xs"], ev["ys"]),
            N_FRAMES, trigger_y=OLD_TRIGGER_Y,
            body_fn=lambda i, t, rx: (X_SHEEP, ev["xs"]))
        print("\n=== old065 (%s %s; cy=%.2f m, band 0.65 m) ==="
              % (ev["series"], ev["run"], ev["cy"]))
        # --- premise: the reconstruction reproduces the measured geometry
        # at the approach frame whose effective range equals the 1 Hz
        # sample's cx (frame mapping; the fragment is fully in range
        # there, no x >= 1.2 mask truncation) ---
        cands = [r for r in recs if r["box"] is not None]
        fmap = min(cands,
                   key=lambda r: abs(eff_cx(r, r["box"]) - ev["cx"]))["i"]
        r = recs[fmap]
        self.assertGreaterEqual(
            eff_cx(r, r["box"]) - ev["xs"] / 2.0, 1.2,
            "old065: premise -- at the mapped frame (%d) the fragment "
            "front was only %.2f m ahead: the x >= 1.2 mask truncates "
            "it and the reconstruction cannot reproduce the measured "
            "geometry" % (fmap, eff_cx(r, r["box"]) - ev["xs"] / 2.0))
        self.assertNotEqual(
            r["shd"], "-",
            "old065: premise -- the body must be DETECTED (cluster gates "
            "pass) for the band miss to be the failure cause")
        got = parse_shd(r["shd"])
        self.assertIsNotNone(got,
                              "old065: premise -- no cluster summary in "
                              "the mapped frame %d" % fmap)
        gcx, gcy, _gxs, _gys = got
        self.assertLess(abs(gcx - ev["cx"]), 0.40,
                        "old065: premise -- mapped-frame detected cx %.2f "
                        "vs measured %.2f (1 Hz frame-mapping tolerance)"
                        % (gcx, ev["cx"]))
        self.assertLess(abs(gcy - ev["cy"]), 0.05,
                        "old065: premise -- mapped-frame detected cy %.2f "
                        "vs measured %.2f" % (gcy, ev["cy"]))
        # --- the band miss: detected, but never in the trigger band ---
        self.assertEqual(
            sum(r["shc"] for r in recs), 0,
            "old065: the trigger fired although |cy| = %.2f m > 0.65 m"
            % abs(ev["cy"]))
        # --- the observed failure: no wait, stop in the contact zone --
        wf = wait_frames(recs)
        if wf:
            self.fail(
                "old065: the wait latched at frame %d although the old "
                "band (0.65 m) does not cover cy=%.2f m"
                % (wf[0], ev["cy"]))
        mf, mfi = min_free(recs)
        self.assertLess(
            mf, STOP_ZONE,
            "old065: robot stopped at free %.2f m (i=%d) -- expected the "
            "generic law to stop it inside the contact zone like the "
            "measured run" % (mf, mfi))
        print("  min free %.2f m at i=%d (contact zone); wait frames: none"
              % (mf, mfi))
        print(fmt_trace(recs, N_FRAMES - 8, N_FRAMES - 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
