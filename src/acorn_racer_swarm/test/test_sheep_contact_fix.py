#!/usr/bin/env python3
"""Regression test: sheep-contact fix (wider trigger band + gated release).

The scored-run captures (external analysis report sheep_contact_fix,
outside the package; frame evidence in test/results/diag_terrain/) show
two failure modes that let the robot
touch a sheep:

1. Band miss (780 m run_14): the sheep grazed at lane offset
   cy = -0.75 .. -0.84 m, OUTSIDE the old |cy| <= sheep_trigger_y
   (0.65 m) band, so the wait state machine never latched (shc = shb = 0
   on every approach frame) and the robot ran the generic deceleration
   law into the stop line (free ~ 0.9 m) -- inside the measured contact
   zone (free 0.5-0.75 m at touch), touching 2.21 s after the block
   started.
2. Flicker release (980 m run_10/run_11): the sheep's lidar return
   flickered (0.31-0.6 s absence gaps); the wait released after
   sheep_clear_time = 0.6 s of cluster absence even though the lane was
   still blocked, and the generic law re-crept the robot into the contact
   zone (run_10 touched at free 0.75, still fully stopped; run_11
   re-crept from free ~0.5 m).

The fix (candidate A1 + B1, widened further by A2 in wip/sheep-fix)
raises the trigger band above the measured graze offset (0.85 m at the
time of this file, 1.2 m now), raises the cluster-absence release delay
to 2.5 s (0.3 s only when the body is measurably leaving the lane, see
the trend-keyed tail in behavior.py), and additionally requires the
planner's free distance along the corridor to be >= sheep_release_free
(= slow_distance, 3.5 m) before a NON-timeout release, so a stopped robot
cannot re-creep into a still-blocked lane. The 15 s timeout release path
is unchanged (a static look-alike still costs exactly one timeout).

This test drives a FRESH ControllerCore at 10 Hz against deterministic
WORLD-frame scenes (flat ground + 0.9 m lane walls + a synthetic sheep
box that passes every cluster gate), integrating the robot pose from the
ISSUED command (closed loop, the same convention the v2 capture replay
uses for recorded robots).  It must fail (RED) on the unfixed core and
pass (GREEN) on the fixed one.  It asserts behaviour only (latch/release
frames, free distances, issued speeds) and references no sheep parameter
value, so it imports cleanly against the unfixed core.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_contact_fix.py

Single-threaded like the characterization suite for determinism.
"""

from __future__ import annotations

import math
import os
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

DT = 0.1                      # 10 Hz synthetic clock
LANE_HALF = 0.45              # 0.9 m lane (the narrow scored tracks)
STOP_ZONE = 0.75              # free distance of the measured contact zone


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

    Long in x, so they can never form a sheep cluster (xspan gate). The
    heights sit BELOW the cluster window [0.55, 0.90] on purpose: a wall
    line 0.075 m from the sheep box edge would otherwise share a 0.30 m
    cluster cell with the box's edge row and could pull the component's
    xspan past the 0.72 m gate. They stay full obstacles (height >=
    min_height 0.30) and constrain the corridor arcs the way a real
    0.9 m lane does: the planner cannot swing the robot out of the lane
    to avoid the sheep, which is what makes the lane a true block.
    """
    pts = []
    for z in (0.35, 0.50):
        for y in (LANE_HALF, -LANE_HALF):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def sheep_box_world(cx: float, cy: float, x_span=0.65,
                    y_span=1.05) -> np.ndarray:
    """A sheep-shaped box in world coords, centred at (cx, cy).

    3 height layers (0.62/0.72/0.82) on a 0.05 x 0.075 m grid: passes
    every cluster gate (xspan 0.65 <= 0.72, yspan in [0.55, 1.35],
    aspect yspan/xspan >= 1.55*xspan, height window 0.55-0.90,
    min 28 points / 5 cells / 3 per cell).
    """
    xs = np.arange(cx - x_span / 2.0, cx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(cy - y_span / 2.0, cy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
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
# Scenario runner (fresh controller, 10 Hz, pose integrated from the
# ISSUED command; clouds are built in world coords around the pose)
# ---------------------------------------------------------------------------

def run_scenario(scen: dict) -> list:
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0       # no early-exit path gate
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(scen["n_frames"]):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        sheep = scen["sheep_fn"](t)
        if sheep is not None:
            world = np.vstack((world, sheep))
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
            "shb": int(dbg.get("shb", 0)),
            "shc": int(dbg.get("shc", 0)),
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

def wait_frames(recs) -> list:
    return [r["i"] for r in recs
            if r["regime"] is not None and r["regime"][0] == "SHEEP_WAIT"]


def release_frame(recs) -> int | None:
    """First non-wait frame after the latch (None when the wait never
    ends inside the capture)."""
    wf = wait_frames(recs)
    if not wf:
        return None
    last = wf[-1]
    nxt = last + 1
    if nxt < len(recs) and recs[nxt]["regime"] is not None \
            and recs[nxt]["regime"][0] != "SHEEP_WAIT":
        return nxt
    return None


def min_free(recs) -> tuple[float, int]:
    vals = [(r["free"], r["i"]) for r in recs
            if r["free"] is not None]
    return min(vals)


def fmt_trace(recs, i0: int, i1: int) -> str:
    """Compact per-frame trace: v, free, shw/shb, regime entry."""
    rows = []
    for r in recs:
        if not (i0 <= r["i"] <= i1):
            continue
        reg = r["regime"][0] if r["regime"] else "-"
        free = "-" if r["free"] is None else "%.2f" % r["free"]
        rows.append("  i=%3d t=%5.1f v=%5.2f free=%-4s shw/shb=%d/%d %s"
                    % (r["i"], r["t"], r["v"], free,
                       r["shw"], r["shb"], reg))
    return "\n".join(rows)


def summary_line(name, recs, notes: str = "") -> str:
    wf = wait_frames(recs)
    rel = release_frame(recs)
    mf, mfi = min_free(recs)
    out = ("%s: %d frames; wait frames: %s; release frame: %s; "
           "min free %.2f m at i=%d"
           % (name, len(recs),
              (wf[0], wf[-1], len(wf)) if wf else "none",
              rel if rel is not None else "none in capture",
              mf, mfi))
    if notes:
        out += " | " + notes
    return out


# ---------------------------------------------------------------------------
# The four scenarios
# ---------------------------------------------------------------------------

# A. Detection band at the MEASURED 780 m graze offset (cy = -0.75).
#    Old core: |cy| 0.75 > 0.65 -> no trigger ever -> the generic law
#    drives the robot into the sheep's stop line (contact zone).
#    New core: the band now covers it -> latch from frame 1 (tier 1:
#    2 consecutive in-band frames; the single-frame tier-2 path no
#    longer exists), the robot waits far away (>= 2.5 m) for the whole
#    capture.
SCEN_A = dict(
    name="A_band_miss",
    n_frames=60,
    sheep_fn=lambda t: sheep_box_world(8.0, -0.75, y_span=1.30),
)

def _b_sheep(t: float):
    """B's sheep: present from t=0, absent the first 0.7 s of every
    2.5 s cycle after the first (frame rule: i >= 25 and i % 25 < 7)."""
    i = int(round(t / DT))
    if i >= 25 and i % 25 < 7:
        return None
    return sheep_box_world(10.0 - 0.5 * t, 0.0)


# B. Flicker hold (the 980 m story, closed loop): a dead-centre sheep
#    (cy = 0) walks down-lane at 0.5 m/s from x = 10 m; its cloud is
#    absent for the first 0.7 s of every 2.5 s cycle (measured gap
#    pattern). Old core releases at the first 0.6 s absence, re-creeps
#    into the contact zone, re-latches, and lets the sheep close to
#    ~0 m. New core holds the stop through every gap (0.7 s < 2.5 s)
#    until the 15 s timeout, with the gap still >= ~1 m.
SCEN_B = dict(
    name="B_flicker_hold",
    n_frames=155,
    sheep_fn=_b_sheep,
)

# C. Timeout persist guard: a STATIC look-alike dead in the lane.
#    Both old and new cores must release exactly on the 15 s timeout
#    (the static-false-positive worst case is unchanged) and must NOT
#    re-latch during the 8 s trigger cooldown.
SCEN_C = dict(
    name="C_timeout_persist",
    n_frames=200,
    sheep_fn=lambda t: sheep_box_world(4.0, 0.0),
)

# D. Clean release (the run07 story): a sheep that is blocked at
#    cy = 0 and then walks out of the lane at 1 m/s. The robot waits at
#    free ~3.9 m (>= the 3.5 m release gate). Baseline (A1+B1) core
#    releases 2.5 s after the body leaves the blocking band (~t = 4.9);
#    this trend-keyed core releases 0.3 s after the body leaves
#    (~t = 2.7): the last two blocking sightings (1.2 -> 1.3 m) show
#    strictly growing |cy| and the last is >= 1.0 m -> fast tail.
#    Full-speed resume into the open corridor.
SCEN_D = dict(
    name="D_clean_release",
    n_frames=60,
    sheep_fn=lambda t: sheep_box_world(4.5, -max(0.0, t - 1.0)),
)

def _e_sheep(t: float):
    """E's body: in-band and blocking on the first two frames
    (|cy| = 1.15 m -- the tier-1 2-frame confirm latches at frame 1),
    one INWARD step on frame 2 (|cy| = 1.05 m, still at/above the
    1.0 m clear edge), absent from frame 3 on.  Inward-runner
    signature: the |cy| trend across the last two blocking sightings is
    DECREASING (1.15 -> 1.05) while the last one sits at/above the
    1.0 m edge, so the release must take the conservative 2.5 s tail --
    the fast 0.3 s tail is reserved for a measurably LEAVING body
    (strictly growing |cy|, scenario D)."""
    i = int(round(t / DT))
    if i <= 1:
        return sheep_box_world(5.0, 1.15, x_span=0.5)
    if i == 2:
        return sheep_box_world(5.0, 1.05, x_span=0.5)
    return None

SCEN_E = dict(
    name="E_inward_run",
    n_frames=40,
    sheep_fn=_e_sheep,
)


class SheepContactFixTests(unittest.TestCase):
    """Behavioural assertions for the sheep-contact fix (RED on the
    unfixed core, GREEN on the fixed one)."""

    def _run(self, scen):
        recs = run_scenario(scen)
        print("\n=== %s ===" % scen["name"])
        print(summary_line(scen["name"], recs))
        return recs

    def test_A_band_miss(self):
        """Measured 780 m graze offset: the wait must latch (old core:
        never) and the robot must never close on the sheep."""
        recs = self._run(SCEN_A)
        wf = wait_frames(recs)
        self.assertTrue(wf, "A: the sheep wait never latched -- the "
                             "trigger band missed cy = -0.75 m "
                             "(the 780 m run_14 failure mode)")
        self.assertEqual(wf[0], 1,
                         "A: latch at frame %d, expected frame 1 (tier-1 "
                         "2-frame confirm; the single-frame tier-2 path "
                         "no longer exists)" % wf[0])
        mf, _ = min_free(recs)
        self.assertGreaterEqual(
            mf, 2.5,
            "A: robot closed to free %.2f m of the sheep (contact zone "
            "is <= %.2f m) without the wait holding" % (mf, STOP_ZONE))
        sheep_c = np.array([8.0, -0.75])
        mind = min(math.hypot(*(r["pose"][:2] - sheep_c)) for r in recs)
        self.assertGreaterEqual(
            mind, 2.5,
            "A: robot passed within %.2f m of the sheep's centre" % mind)
        for r in recs[wf[0]:]:
            self.assertLessEqual(
                r["v"], 0.05,
                "A: issued v=%.2f while waiting at i=%d" % (r["v"], r["i"]))
        print(fmt_trace(recs, 0, 6))

    def test_B_flicker_hold(self):
        """Flickering crossing sheep: the stop must survive every 0.7 s
        absence (old core: releases at the first gap and re-creeps)."""
        recs = self._run(SCEN_B)
        wf = wait_frames(recs)
        self.assertTrue(wf, "B: the sheep wait never latched")
        self.assertEqual(wf[0], 1, "B: latch at frame %d, expected 1 "
                         "(tier-1 2-frame confirm)" % wf[0])
        rel = release_frame(recs)
        self.assertIsNotNone(
            rel, "B: the wait never released inside the capture")
        self.assertGreaterEqual(
            rel, 148,
            "B: wait released at frame %d (t=%.1f s) -- early release "
            "after a %.1f s absence (old clear_time 0.6 s); the flicker "
            "must be held" % (rel, recs[rel]["t"], 0.6))
        self.assertLessEqual(
            rel, 154,
            "B: wait released at frame %d -- expected the 15 s timeout "
            "(frames 148-154)" % rel)
        mf, mfi = min_free(recs)
        self.assertGreaterEqual(
            mf, 0.9,
            "B: robot re-crept to free %.2f m at i=%d while the lane "
            "was still blocked (contact zone <= %.2f m)"
            % (mf, mfi, STOP_ZONE))
        for r in recs[wf[0]:rel]:
            self.assertLessEqual(
                r["v"], 0.05,
                "B: issued v=%.2f during the wait at i=%d" % (r["v"], r["i"]))
        print("  release window:", fmt_trace(recs, max(0, rel - 3), rel))

    def test_C_timeout_persist(self):
        """Static look-alike: timeout release at 15 s (unchanged path)
        and no re-latch during the 8 s cooldown -- on BOTH cores."""
        recs = self._run(SCEN_C)
        wf = wait_frames(recs)
        self.assertTrue(wf, "C: the sheep wait never latched")
        self.assertEqual(wf[0], 1, "C: latch at frame %d, expected 1 "
                         "(tier-1 2-frame confirm)" % wf[0])
        rel = release_frame(recs)
        self.assertIsNotNone(rel, "C: the wait never released")
        self.assertGreaterEqual(
            rel, 148,
            "C: timeout release at frame %d (t=%.1f s), expected 15 s "
            "(frames 148-154)" % (rel, recs[rel]["t"]))
        self.assertLessEqual(
            rel, 154,
            "C: timeout release at frame %d, expected 15 s (148-154)"
            % rel)
        for r in recs[rel + 1:]:
            self.assertEqual(
                r["shw"], 0,
                "C: re-latched at i=%d during the trigger cooldown" % r["i"])
        mf, mfi = min_free(recs)
        self.assertGreaterEqual(
            mf, 0.75,
            "C: robot closed to free %.2f m (contact zone) at i=%d"
            % (mf, mfi))
        post = [r["v"] for r in recs[rel:rel + 4]]
        self.assertGreaterEqual(
            max(post), 0.5,
            "C: did not resume (v=%r) within 3 frames of the release"
            % post)
        print("  timeout release:", fmt_trace(recs, rel - 2, rel + 3))

    def test_D_clean_release(self):
        """Sheep that walks out of the lane: the last two blocking
        sightings (1.2 -> 1.3 m) show strictly growing |cy| and the last
        is >= 1.0 m, so the trend-keyed release takes the fast 0.3 s
        tail -- release 0.3 s after the body clears the blocking band
        (baseline A1+B1 core: 2.5 s; pre-fix core: 0.6 s) -- and the
        robot resumes at full speed into the open corridor."""
        recs = self._run(SCEN_D)
        wf = wait_frames(recs)
        self.assertTrue(wf, "D: the sheep wait never latched")
        self.assertEqual(wf[0], 1, "D: latch at frame %d, expected 1 "
                         "(tier-1 2-frame confirm)" % wf[0])
        rel = release_frame(recs)
        self.assertIsNotNone(rel, "D: the wait never released")
        self.assertGreaterEqual(
            rel, 26,
            "D: wait released at frame %d (t=%.1f s) -- the body left "
            "the blocking band at t=2.4 s and the growing-trend fast "
            "tail is 0.3 s, so release must be >= t=2.7 s (frame 26+)"
            % (rel, recs[rel]["t"]))
        self.assertLessEqual(
            rel, 34,
            "D: wait released at frame %d (t=%.1f s), expected ~t=2.7 "
            "s (frames 26-34; the baseline 2.5 s tail would release "
            "~frame 49)" % (rel, recs[rel]["t"]))
        for r in recs[wf[0]:rel]:
            self.assertLessEqual(
                r["v"], 0.05,
                "D: issued v=%.2f during the wait at i=%d"
                % (r["v"], r["i"]))
        for r in recs[rel:rel + 4]:
            if r["regime"] is not None and r["regime"][0] == "SHEEP_WAIT":
                self.fail("D: re-latched at i=%d after the sheep "
                          "walked out" % r["i"])
        post = [r["v"] for r in recs[rel:rel + 4]]
        self.assertGreaterEqual(
            max(post), 2.0,
            "D: did not resume at speed (v=%r) within 3 frames of the "
            "release" % post)
        mf, mfi = min_free(recs)
        self.assertGreaterEqual(
            mf, 3.0,
            "D: robot closed to free %.2f m at i=%d" % (mf, mfi))
        print("  release window:", fmt_trace(recs, max(0, rel - 3), rel))

    # ------------------------------------------------------------------
    # E. Inward runner at the band edge (blocker (a), red/green): a body
    #    latched at |cy| >= 1.0 m whose |cy| trend DECREASES across the
    #    blocking sightings (running inward past the edge) must take the
    #    conservative 2.5 s release tail, never the fast 0.3 s tail.
    #    RED on the pre-(a) edge-only logic (last blocking sighting 1.05
    #    >= 1.0 -> fast tail, release ~frame 6); GREEN on the trend-keyed
    #    logic (decreasing trend -> 2.5 s tail, release ~frame 28).
    # ------------------------------------------------------------------

    def test_E_inward_run_no_fast_start(self):
        """Inward runner at |cy| >= 1.0 m: the blocking |cy| trend across
        the last two sightings is decreasing (1.15 -> 1.05) while the
        last one sits at/above sheep_clear_edge = 1.0 m, so the release
        must NOT take the fast 0.3 s tail -- the trend-keyed gate keeps
        the conservative 2.5 s tail (the fast tail is reserved for a
        strictly growing, i.e. leaving, trend -- scenario D)."""
        recs = self._run(SCEN_E)
        wf = wait_frames(recs)
        self.assertTrue(wf, "E: the sheep wait never latched")
        self.assertEqual(
            wf[0], 1,
            "E: latch at frame %d, expected frame 1 -- the body is "
            "in-band and blocking on frames 0-1, so the tier-1 2-frame "
            "confirm fires (no single-frame path exists)" % wf[0])
        rel = release_frame(recs)
        self.assertIsNotNone(rel, "E: the wait never released")
        self.assertGreaterEqual(
            rel, 26,
            "E: wait released at frame %d (t=%.1f s) -- a FAST start "
            "(fast 0.3 s tail after the body left the band at t=0.3 s "
            "would release ~frame 6): the body's blocking |cy| trend is "
            "decreasing (inward run), so the conservative 2.5 s tail "
            "must be held" % (rel, recs[rel]["t"]))
        self.assertLessEqual(
            rel, 34,
            "E: wait released at frame %d (t=%.1f s) -- expected the "
            "2.5 s conservative tail from clear start t=0.3 s "
            "(~frame 28)" % (rel, recs[rel]["t"]))
        for r in recs[wf[0]:rel]:
            self.assertLessEqual(
                r["v"], 0.05,
                "E: issued v=%.2f during the wait at i=%d" % (r["v"], r["i"]))
        print("  release window:", fmt_trace(recs, max(0, rel - 3), rel))


if __name__ == "__main__":
    unittest.main(verbosity=2)
