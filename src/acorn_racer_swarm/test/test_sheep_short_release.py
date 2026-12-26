#!/usr/bin/env python3
"""Regression test: sensor-based shortening of the sheep wait time.

Diagnosis (external report sheep_unrecognized/shortwait, base 0303b66):
during a latched sheep wait the NON-timeout release needs
``sheep_clear_time`` (2.5 s) of cluster absence AND the planner's free
distance >= ``sheep_release_free`` (3.5 m).  The 2.5 s tail protects
against lidar flicker (measured absence gaps 0.31-0.6 s; scenario B
0.7 s; widest measured cloud gap 0.94 s), but it is also the dominant
cost of every wait whose body has already left the trigger band while
the corridor is measured free.

The candidate adds a switch (default OFF, constructor keyword
``sheep_short_release_enable``, NOT a ControllerParams field) that
releases the wait early as soon as the PERSISTENT interval

    no trigger-band cluster (shc == 0)
    AND no blocking-band candidate (shb == 0)
    AND free >= sheep_release_free

has been held for 1.0 s -- a visibility commitment above every
measured absence gap, NOT a sheep time.  The interval is keyed to
BOTH bands: a flickering in-band body (gap < 1.0 s), any trigger-band
re-entry, or ANY blocking-band candidate (a body with |cy| in
(1.2, 1.35], i.e. shb > 0) resets it before the release can mature.
The run_85 fix: the original rule keyed only to the trigger band let
the interval mature while the candidate sat in the blocking band, and
the first flicker frame with shb == 0 then released the stopped robot
at full speed (premature release -> second stop / second early
release -> sheep contact).  The release is only evaluated in the
existing else branch, i.e. once the body is no longer a blocking
sighting, so it never fires while a body blocks the lane.  The 15 s
timeout and the 8 s trigger cooldown are untouched, and the OFF path
is bit-identical to the base (no new debug key, no new decision on
the base path).

v0.7 note: the trigger band is sheep_trigger_y = 1.2 m and the
blocking band sheep_close_y = 1.35 m (sheep-correction line, ported
with the base); the base trend-keyed fast tail (the body measurably
leaving the lane) is a base rule and is deliberately NOT touched by
this switch -- no new regime, parameter or threshold is invented.
Every latching scenario below keeps the body inside the trigger band
while latching.

This test drives a FRESH ControllerCore at 10 Hz against
deterministic WORLD-frame scenes (flat ground + 0.9 m lane walls +
synthetic sheep boxes), integrating the pose from the ISSUED command
(closed loop, the v2-capture replay convention).  Fix-red (on the
pre-fix candidate): scenario R85 fails because the old
trigger-band-only interval rule matures during the blocking-band
dwell and releases at the 0.3 s flicker (~t = 2.0 s) instead of
holding until the band has been empty for a full 1.0 s after the body
finally left (t = 5.0 s), and scenario P re-pins its ON release
window to the corrected semantics.  GREEN on the fix.  The test
asserts behaviour only (latch / release frames, free distances,
issued speeds, debug key lists) and references no threshold value,
so it imports cleanly against the base.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_short_release.py

Single-threaded like the characterization suite for determinism.
"""

from __future__ import annotations

import math
import os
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

DT = 0.1                      # 10 Hz synthetic clock
LANE_HALF = 0.45              # 0.9 m lane (the narrow scored tracks)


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
    """Lane boundary strips at y = +-LANE_HALF (x -2 .. 22 m).

    Long in x, so they can never form a sheep cluster (xspan gate);
    heights below the cluster window [0.55, 0.90] so a wall line cannot
    share a cluster cell with a box edge.  They stay full obstacles and
    constrain the corridor arcs the way a real 0.9 m lane does.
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
    """A sheep-shaped box centred at (cx, cy): 3 height layers on a
    0.05 x 0.075 m grid -- passes every cluster gate (xspan 0.65 <=
    0.72, yspan in [0.55, 1.35], aspect >= 1.55*xspan, height window
    0.55-0.90, >= 28 points / 5 cells / 3 per cell)."""
    xs = np.arange(cx - x_span / 2.0, cx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(cy - y_span / 2.0, cy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def barrier_world(cx: float, cy: float, x_span: float,
                  y_span: float) -> np.ndarray:
    """A low (z = 0.35) wide in-lane barrier: NOT a cluster (single
    layer below the 0.55 m cluster window) but a full obstacle, so the
    planner's free distance along the corridor stays small -- the B1
    free gate (free >= sheep_release_free) is closed by geometry, not
    by a sheep body."""
    xs = np.arange(cx - x_span / 2.0, cx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(cy - y_span / 2.0, cy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack(
        (sx.ravel(), sy.ravel(), np.full(sx.size, 0.35)))


def world_to_sensor(world: np.ndarray, pose, mount) -> np.ndarray:
    """World-frame points -> sensor frame (inverse mount transform)."""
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
# ISSUED command; ``short_release`` None = default construction, True /
# False = the candidate switch explicitly on / off)
# ---------------------------------------------------------------------------

def run_scenario(scen: dict, short_release: bool | None = False) -> list:
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0       # no early-exit path gate
    if short_release is None:
        ctrl = core.ControllerCore(mount, params)
    else:
        ctrl = core.ControllerCore(
            mount, params,
            sheep_short_release_enable=bool(short_release))
    pose = np.zeros(3)
    path_distance = 0.0
    walls = lane_walls_world()
    records = []
    for i in range(scen["n_frames"]):
        t = i * DT
        world = np.vstack((ground_world(pose), walls))
        extra = scen["sheep_fn"](t)
        if extra is not None:
            world = np.vstack((world, extra))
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
            "keys": list(dbg.keys()),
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


def fmt_trace(recs, i0: int, i1: int) -> str:
    """Compact per-frame trace: v, free, shw/shb/shc, regime entry."""
    rows = []
    for r in recs:
        if not (i0 <= r["i"] <= i1):
            continue
        reg = r["regime"][0] if r["regime"] else "-"
        free = "-" if r["free"] is None else "%.2f" % r["free"]
        rows.append("  i=%3d t=%5.1f v=%5.2f free=%-4s "
                     "shw/shb/shc=%d/%d/%d %s"
                     % (r["i"], r["t"], r["v"], free,
                        r["shw"], r["shb"], r["shc"], reg))
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# The scenarios
# ---------------------------------------------------------------------------

# P. Short release (the positive case): the body blocks the lane at
#    (4.5, 0) until t = 1.0 s (the robot creeps to free ~3.5 m and
#    waits), then DWELLS at (4.5, 1.25) -- outside the trigger band
#    (1.2 m, shc == 0), INSIDE the blocking band (1.35 m, shb == 1) --
#    with the corridor free (10 m, >= 3.5 m) for 2.0 s, then leaves
#    the blocking band at t = 3.0 s.  Corrected interval rule (the
#    run_85 fix): the 1.0 s interval may only accumulate while the
#    blocking band is empty too, so it starts at the t = 3.0 s band
#    exit and matures at t = 4.0 s -- ON releases at ~frame 40; the
#    base still waits the full 2.5 s absence tail from clear start
#    (release ~t = 5.5 s, ~frame 55), so ON shaves the 1.5 s
#    difference between the 1.0 s interval and the 2.5 s tail.
def _p_sheep(t: float):
    if t < 1.0:
        return sheep_box_world(4.5, 0.0)
    if t < 3.0:
        return sheep_box_world(4.5, 1.25)
    return sheep_box_world(4.5, 1.60)


SCEN_P = dict(
    name="P_short_release",
    n_frames=160,
    sheep_fn=_p_sheep,
)

# N1. Flicker (scenario-B pattern): a far in-lane body (8.0, 0) with
#    0.7 s absence gaps every 2.5 s.  The body is FAR, so the corridor
#    is free (>= 3.5 m) even while it blocks the lane -- exactly the
#    case where a release during a gap would be wrong.  Every gap is
#    0.7 s < 1.0 s, so the persistent interval never matures: ON must
#    hold every gap and release only on the 15 s timeout, frame-identical
#    to OFF.
def _n1_sheep(t: float):
    i = int(round(t / DT))
    if i >= 25 and i % 25 < 7:
        return None
    return sheep_box_world(8.0, 0.0)


SCEN_N1 = dict(
    name="N1_flicker_hold",
    n_frames=155,
    sheep_fn=_n1_sheep,
)

# N3. Static look-alike dead in the lane (scenario C shape): the body
#    is visible every frame (shc >= 1 always), so the persistent
#    interval can never start; both cores take the 15 s timeout + 8 s
#    cooldown unchanged, and the robot must not re-creep.
SCEN_N3 = dict(
    name="N3_static_timeout",
    n_frames=200,
    sheep_fn=lambda t: sheep_box_world(4.0, 0.0),
)

# N4. Closed free gate: the sheep blocks the lane at (2.8, 0) until
#    t = 1.0 s, then disappears; a low wide in-lane barrier (NOT a
#    cluster) keeps the corridor free < 3.5 m for the whole capture.
#    The interval's free >= 3.5 m condition never holds, so the short
#    release never fires -- ON must wait on the gate exactly like OFF
#    (15 s timeout).
def _n4_extra(t: float):
    pts = barrier_world(2.0, 0.0, 1.5, 0.6)
    if t < 1.0:
        pts = np.vstack((pts, sheep_box_world(2.8, 0.0)))
    return pts


SCEN_N4 = dict(
    name="N4_free_gate",
    n_frames=160,
    sheep_fn=_n4_extra,
)

# N5. Single-frame clusters only (1-frame bursts inside the trigger
#    band): the tier-1 2-frame confirm never completes, so NO sheep
#    wait may latch on either core and the candidate switch must not
#    add any new latch/trigger path -- and while never waiting, the
#    ON core must never write the new ``sfr`` debug key either.
def _n5_sheep(t: float):
    i = int(round(t / DT))
    if i in (10, 40, 70):
        return sheep_box_world(4.5, 0.0)
    return None


SCEN_N5 = dict(
    name="N5_single_frame_no_latch",
    n_frames=120,
    sheep_fn=_n5_sheep,
)

# R85. run_85 semantics (the run-85 defect of the original rule): the
#    body latches in the trigger band, then DWELLS in the BLOCKING
#    band only (|cy| = 1.29 m: inside sheep_close_y = 1.35 m, outside
#    the 1.2 m trigger band; corridor free ~10 m) -- the exact run_85
#    pose (xy 4.70 / 1.29, 50 points).  At t = 2.0 s a 0.3 s
#    visibility gap takes the body just outside the blocking band
#    (|1.80| > 1.35 m), so the band is empty for 3 frames; at
#    t = 4.0 s the body leaves for good.  Under the old interval rule
#    (keyed to the trigger band only) the 1.0 s interval matured
#    DURING the dwell and the first band-empty flicker frame released
#    the stopped robot at full speed -- the premature release that
#    ended in the second stop / second early release / sheep contact
#    (run_85: penalty 25, sheep_touched = 1).  Corrected rule: EVERY
#    blocking-band candidate (shb > 0) resets the interval, so it may
#    only start accumulating once the band is empty: ON must hold
#    through the flicker and release only 1.0 s after the body
#    finally left (t = 5.0 s, ~frame 50).  (The second stop / second
#    release / contact is the closed-loop consequence of the first
#    premature release at 3 m/s against the re-entering body; this
#    assertion pins the root cause, the premature resume.)
def _r85_sheep(t: float):
    if t >= 4.0:
        return None
    if t < 1.0:
        return sheep_box_world(4.5, 0.0)
    if 2.0 <= t < 2.3:
        # 0.3 s visibility gap: outside the blocking band
        return sheep_box_world(4.7, 1.80)
    # blocking band, NOT the trigger band (run_85 pose xy 4.70 / 1.29)
    return sheep_box_world(4.7, 1.29)


SCEN_R85 = dict(
    name="R85_blocking_band_flicker",
    n_frames=90,
    sheep_fn=_r85_sheep,
)


class SheepShortReleaseTests(unittest.TestCase):
    """Behavioural assertions for the sensor-based short release (RED
    on the base core, GREEN on the candidate)."""

    def _run(self, scen, short_release):
        recs = run_scenario(scen, short_release=short_release)
        print("\n=== %s (short_release=%r) ==="
              % (scen["name"], short_release))
        wf = wait_frames(recs)
        rel = release_frame(recs)
        print("  wait frames: %s; release frame: %s"
              % ((wf[0], wf[-1], len(wf)) if wf else "none", rel))
        return recs

    def test_P_short_release(self):
        """Body dwells in the blocking band (outside the trigger band)
        for 2.0 s with the corridor measured free, then leaves the
        blocking band at t = 3.0 s: under the corrected interval rule
        (run_85 fix) the 1.0 s interval may only accumulate while the
        blocking band is empty, so it starts at the band exit and
        ON releases at ~frame 40 (t = 4.0 s); the base waits the full
        2.5 s absence tail from clear start (release ~frame 55,
        t = 5.5 s).  The short release never fires while a blocking
        sighting is present (the existing branch structure), so the
        ON release frame has shb == 0."""
        on = self._run(SCEN_P, True)
        off = self._run(SCEN_P, False)
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        for name, recs, rel in (("ON", on, rel_on), ("OFF", off, rel_off)):
            wf = wait_frames(recs)
            self.assertTrue(wf, "P/%s: the sheep wait never latched"
                            % name)
            self.assertEqual(
                wf[0], 1,
                "P/%s: latch at frame %d, expected 1 (tier-1 2-frame "
                "confirm)" % (name, wf[0]))
            for r in recs[wf[0]:rel if rel is not None else len(recs)]:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "P/%s: issued v=%.2f while waiting at i=%d"
                    % (name, r["v"], r["i"]))
        self.assertIsNotNone(
            rel_on,
            "P/ON: the wait never released in the capture -- the "
            "persistent free interval (shc == 0 AND shb == 0 AND "
            "free >= 3.5 m) matures 1.0 s after the band exit, so "
            "the release must fire")
        self.assertGreaterEqual(
            rel_on, 38,
            "P/ON: wait released at frame %d (t=%.1f s) -- the body "
            "left the blocking band at t=3.0 s and the interval may "
            "only mature 1.0 s AFTER the band is empty (run_85 "
            "fix), so the release cannot happen before t=4.0 s "
            "(and not while a blocking sighting is present)"
            % (rel_on, on[rel_on]["t"]))
        self.assertLessEqual(
            rel_on, 44,
            "P/ON: wait released at frame %d (t=%.1f s) -- expected "
            "~t=4.0 s: band empty at t=3.0 s + the 1.0 s interval, "
            "so the 2.5 s absence tail must be skipped"
            % (rel_on, on[rel_on]["t"]))
        self.assertEqual(
            on[rel_on]["shb"], 0,
            "P/ON: release frame i=%d has shb=%d -- the short "
            "release is only evaluated once the body is no longer a "
            "blocking sighting (existing branch structure)"
            % (rel_on, on[rel_on]["shb"]))
        self.assertGreaterEqual(
            on[rel_on]["free"], 3.5,
            "P/ON: release frame i=%d has free %r < 3.5 m -- the "
            "corridor must be measured free at the short release"
            % (rel_on, on[rel_on]["free"]))
        self.assertIsNotNone(
            rel_off, "P/OFF: the wait never released (2.5 s tail "
                     "expected inside the capture)")
        self.assertGreaterEqual(
            rel_off, 52,
            "P/OFF: wait released at frame %d (t=%.1f s) -- the base "
            "waits the full 2.5 s absence tail from clear start "
            "(t = 3.0 s), i.e. ~t = 5.5 s (frames 52-60)"
            % (rel_off, off[rel_off]["t"]))
        self.assertLessEqual(
            rel_off, 60,
            "P/OFF: wait released at frame %d, expected the 2.5 s "
            "tail from clear start (frames 52-60)" % rel_off)
        self.assertGreaterEqual(
            rel_off - rel_on, 13,
            "P: no paired improvement (ON released at %d, OFF at %d) "
            "-- the short release must shave the 2.5 s tail down to "
            "the 1.0 s interval (~1.5 s = 15 frames on this scene, "
            "run_85-corrected gain)" % (rel_on, rel_off))
        for r in on[rel_on:rel_on + 4]:
            self.assertLessEqual(
                r["shc"], 0,
                "P/ON: re-triggered (shc=%d) at i=%d right after the "
                "release -- the body stayed out of the trigger band "
                "(1.6 m), no re-latch may happen" % (r["shc"], r["i"]))
        post = [r["v"] for r in on[rel_on:rel_on + 4]]
        self.assertGreaterEqual(
            max(post), 1.0,
            "P/ON: did not resume (v=%r) within 3 frames of the "
            "release" % post)
        print("  ON release window:",
              fmt_trace(on, max(0, rel_on - 3), rel_on + 2))
        print("  OFF release window:",
              fmt_trace(off, max(0, rel_off - 3), rel_off + 2))

    def test_N1_flicker_hold(self):
        """Flickering far in-lane body: 0.7 s gaps < 1.0 s must be
        held by BOTH cores; ON releases on the 15 s timeout,
        frame-identical to OFF."""
        on = self._run(SCEN_N1, True)
        off = self._run(SCEN_N1, False)
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        self.assertIsNotNone(rel_on, "N1/ON: the wait never released")
        self.assertIsNotNone(rel_off, "N1/OFF: the wait never released")
        self.assertGreaterEqual(
            rel_on, 148,
            "N1/ON: wait released at frame %d (t=%.1f s) -- a flicker "
            "gap (0.7 s) must NOT mature the 1.0 s persistent "
            "interval even though the corridor is free the whole "
            "time; only the 15 s timeout may release"
            % (rel_on, on[rel_on]["t"]))
        self.assertLessEqual(
            rel_on, 154,
            "N1/ON: wait released at frame %d, expected the 15 s "
            "timeout (frames 148-154)" % rel_on)
        self.assertEqual(
            rel_on, rel_off,
            "N1: ON released at %d but OFF at %d -- the flicker case "
            "must behave frame-identically with the switch off"
            % (rel_on, rel_off))
        for name, recs in (("ON", on), ("OFF", off)):
            for r in recs[wait_frames(recs)[0]:release_frame(recs)]:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "N1/%s: issued v=%.2f during the wait at i=%d"
                    % (name, r["v"], r["i"]))
        print("  ON release window:",
              fmt_trace(on, max(0, rel_on - 3), rel_on + 2))

    def test_N3_static_timeout(self):
        """Static in-lane body visible every frame (shc >= 1): the
        interval can never start; both cores take the 15 s timeout +
        8 s cooldown unchanged, no re-creep, no re-latch in capture."""
        on = self._run(SCEN_N3, True)
        off = self._run(SCEN_N3, False)
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        self.assertIsNotNone(rel_on, "N3/ON: the wait never released")
        self.assertIsNotNone(rel_off, "N3/OFF: the wait never released")
        self.assertGreaterEqual(
            rel_on, 148,
            "N3/ON: wait released at frame %d (t=%.1f s) -- the body "
            "is in the trigger band on EVERY frame (shc >= 1), so the "
            "persistent interval never starts and only the 15 s "
            "timeout may release" % (rel_on, on[rel_on]["t"]))
        self.assertLessEqual(
            rel_on, 154,
            "N3/ON: wait released at frame %d, expected the 15 s "
            "timeout (frames 148-154)" % rel_on)
        self.assertEqual(
            rel_on, rel_off,
            "N3: ON released at %d but OFF at %d -- a static "
            "look-alike must cost exactly one timeout on both cores"
            % (rel_on, rel_off))
        for name, recs in (("ON", on), ("OFF", off)):
            for r in recs[release_frame(recs) + 1:]:
                self.assertEqual(
                    r["shw"], 0,
                    "N3/%s: re-latched at i=%d during the trigger "
                    "cooldown" % (name, r["i"]))
        post = [r["v"] for r in on[rel_on:rel_on + 4]]
        self.assertGreaterEqual(
            max(post), 0.5,
            "N3/ON: did not resume (v=%r) within 3 frames of the "
            "timeout release" % post)
        print("  ON timeout release:",
              fmt_trace(on, rel_on - 2, rel_on + 3))

    def test_N4_free_gate(self):
        """Sheep gone, corridor still blocked by a non-cluster barrier
        (free < 3.5 m for the whole capture): the interval's free >=
        3.5 m condition never holds, so the short release never fires
        -- ON waits on the gate exactly like OFF (15 s timeout)."""
        on = self._run(SCEN_N4, True)
        off = self._run(SCEN_N4, False)
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        for name, recs in (("ON", on), ("OFF", off)):
            wf = wait_frames(recs)
            self.assertTrue(wf, "N4/%s: the sheep wait never latched"
                            % name)
            rel = release_frame(recs)
            end = (rel if rel is not None
                   else min(len(recs) - 1, wf[-1] + 155))
            frees = [r["free"] for r in recs[wf[0]:end + 1]
                     if r["free"] is not None]
            self.assertTrue(
                frees and max(frees) < 3.5,
                "N4/%s: the corridor was NOT closed for the whole "
                "wait (max free %.2f m) -- the scenario must keep "
                "the free gate closed" % (name,
                                         max(frees) if frees else -1))
            for r in recs[wf[0]:rel if rel is not None else len(recs)]:
                self.assertLessEqual(
                    r["v"], 0.05,
                    "N4/%s: issued v=%.2f during the wait at i=%d"
                    % (name, r["v"], r["i"]))
        for name, recs in (("ON", on), ("OFF", off)):
            rel = release_frame(recs)
            self.assertTrue(
                rel is None or rel >= 148,
                "N4/%s: wait released at frame %s -- with the free "
                "gate closed the short release cannot fire; only "
                "the 15 s timeout may release" % (name, rel))

    def test_N5_single_frame_no_latch(self):
        """1-frame trigger-band bursts only: the tier-1 2-frame
        confirm never completes, so neither core may latch a sheep
        wait and the ON core must not add a new latch/trigger path
        (and, while never waiting, never write the new ``sfr``
        debug key)."""
        for name, flag in (("ON", True), ("OFF", False)):
            recs = self._run(SCEN_N5, flag)
            wf = wait_frames(recs)
            self.assertEqual(
                wf, [],
                "N5/%s: sheep wait latched at %s from 1-frame "
                "clusters -- the candidate switch must not add any "
                "new latch/trigger path" % (name, wf))
            for r in recs:
                self.assertNotIn(
                    "sfr", r["keys"],
                    "N5/%s: new debug key 'sfr' at i=%d although no "
                    "wait ever latched" % (name, r["i"]))
        on = self._run(SCEN_N5, True)
        off = self._run(SCEN_N5, False)
        n = min(len(on), len(off))
        for i in range(n):
            self.assertEqual(
                (on[i]["v"], on[i]["w"]), (off[i]["v"], off[i]["w"]),
                "N5: (v, w) differ at i=%d without a latched wait -- "
                "the switch must be inert while not waiting" % i)

    def test_R85_blocking_band_flicker(self):
        """run_85: a blocking-band-only candidate (|cy| = 1.29 m,
        shb == 1, shc == 0) with the corridor free must reset the
        1.0 s interval on EVERY waiting frame (not just trigger-band
        frames); the 0.3 s band-empty flicker at t = 2.0 s must NOT
        release the stopped robot (old rule: premature release at
        ~t = 2.0 s at full speed -> contact).  ON holds until the
        band has been empty for a full 1.0 s after the body finally
        left (t = 5.0 s, ~frame 50) and resumes immediately after."""
        on = self._run(SCEN_R85, True)
        off = self._run(SCEN_R85, False)
        for name, recs in (("ON", on), ("OFF", off)):
            wf = wait_frames(recs)
            self.assertTrue(wf, "R85/%s: the sheep wait never latched"
                            % name)
            self.assertEqual(
                wf[0], 1,
                "R85/%s: latch at frame %d, expected 1 (tier-1 "
                "2-frame confirm)" % (name, wf[0]))
        rel_on = release_frame(on)
        rel_off = release_frame(off)
        self.assertIsNotNone(
            rel_on,
            "R85/ON: the wait never released in the capture -- the "
            "corrected interval starts at the final band exit "
            "(t = 4.0 s) and matures 1.0 s later")
        self.assertGreaterEqual(
            rel_on, 48,
            "R85/ON: wait released at frame %d (t=%.1f s) -- "
            "PREMATURE RELEASE: the blocking-band candidate "
            "(|cy| 1.29 m) was in the band until t = 4.0 s and the "
            "interval may only mature 1.0 s AFTER the band is empty "
            "(the 0.3 s flicker at t = 2.0 s must not count)"
            % (rel_on, on[rel_on]["t"]))
        self.assertLessEqual(
            rel_on, 54,
            "R85/ON: wait released at frame %d (t=%.1f s) -- "
            "expected ~t = 5.0 s (band empty at t = 4.0 s + the "
            "1.0 s interval), not a timeout" % (rel_on, on[rel_on]["t"]))
        for i in range(10, rel_on):
            self.assertLessEqual(
                on[i]["v"], 0.05,
                "R85/ON: issued v=%.2f at i=%d (t=%.1f s) -- the "
                "robot must stay stopped while the blocking band "
                "is occupied or the 1.0 s interval immature (run_85: "
                "full-speed resume at the flicker)"
                % (on[i]["v"], i, on[i]["t"]))
        self.assertEqual(
            on[rel_on]["shb"], 0,
            "R85/ON: release frame i=%d has shb=%d -- the release "
            "is only evaluated in the non-blocking branch"
            % (rel_on, on[rel_on]["shb"]))
        self.assertGreaterEqual(
            on[rel_on]["free"], 3.5,
            "R85/ON: release frame i=%d has free %r < 3.5 m"
            % (rel_on, on[rel_on]["free"]))
        for i in range(1, rel_on):
            self.assertIn(
                "sfr", on[i]["keys"],
                "R85/ON: maturity key 'sfr' missing at i=%d while "
                "waiting" % i)
        self.assertNotIn(
            "sfr", on[0]["keys"],
            "R85/ON: 'sfr' written before the wait latched")
        self.assertEqual(
            [r["shw"] for r in on[rel_on:]],
            [0] * (len(on) - rel_on),
            "R85/ON: re-latched after the release")
        post = [r["v"] for r in on[rel_on:rel_on + 4]]
        self.assertGreaterEqual(
            max(post), 1.0,
            "R85/ON: did not resume (v=%r) within 3 frames of the "
            "release" % post)
        self.assertIsNotNone(
            rel_off,
            "R85/OFF: the wait never released (base 2.5 s tail "
            "expected inside the capture)")
        self.assertGreaterEqual(
            rel_off, 63,
            "R85/OFF: wait released at frame %d (t=%.1f s) -- the "
            "base tail (2.5 s from clear start at the band exit "
            "t = 4.0 s) releases ~t = 6.5 s (the flicker "
            "clear-start at t = 2.0 s is broken by the band "
            "re-entry)" % (rel_off, off[rel_off]["t"]))
        self.assertLessEqual(
            rel_off, 70,
            "R85/OFF: wait released at frame %d, expected the 2.5 s "
            "tail from clear start (frames 63-70)" % rel_off)
        for i in range(10, rel_off):
            self.assertLessEqual(
                off[i]["v"], 0.05,
                "R85/OFF: issued v=%.2f at i=%d during the wait"
                % (off[i]["v"], i))
        print("  ON release window:",
              fmt_trace(on, max(0, rel_on - 3), rel_on + 2))
        print("  OFF release window:",
              fmt_trace(off, max(0, rel_off - 3), rel_off + 2))

    def test_OFF_bit_identity(self):
        """OFF path bit-identical to the base: explicit OFF and the
        default construction (no keyword at all) must produce the same
        (v, w) commands, the same debug KEY LISTS in the same order,
        and the same regime paths on every frame of the P scenario;
        no frame of either run may carry the new ``sfr`` debug key."""
        explicit_off = self._run(SCEN_P, False)
        default_off = self._run(SCEN_P, None)
        n = min(len(explicit_off), len(default_off))
        for i in range(n):
            a, b = explicit_off[i], default_off[i]
            self.assertEqual(
                (a["v"], a["w"]), (b["v"], b["w"]),
                "OFF bit-identity: (v, w) differ at i=%d: %r vs %r"
                % (i, (a["v"], a["w"]), (b["v"], b["w"])))
            self.assertEqual(
                a["keys"], b["keys"],
                "OFF bit-identity: debug key list differs at i=%d: "
                "%r vs %r" % (i, a["keys"], b["keys"]))
            self.assertEqual(
                a["regime"], b["regime"],
                "OFF bit-identity: regime path differs at i=%d" % i)
        for name, recs in (("explicit-OFF", explicit_off),
                           ("default-OFF", default_off)):
            for r in recs:
                self.assertNotIn(
                    "sfr", r["keys"],
                    "OFF bit-identity: new debug key 'sfr' present at "
                    "i=%d in the OFF run" % r["i"])
        rel = release_frame(default_off)
        self.assertIsNotNone(rel, "OFF: the wait never released")
        self.assertGreaterEqual(
            rel, 52,
            "OFF bit-identity: release at frame %d -- the OFF path "
            "must behave like the base (2.5 s absence tail from "
            "clear start t = 3.0 s; no short release)" % rel)
        self.assertLessEqual(
            rel, 60,
            "OFF bit-identity: release at frame %d, expected the "
            "base 2.5 s tail (frames 52-60)" % rel)
        print("  default-OFF release window:",
              fmt_trace(default_off, rel - 2, rel + 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
