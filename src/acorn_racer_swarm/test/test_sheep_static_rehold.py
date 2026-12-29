#!/usr/bin/env python3
"""Regression test: run_16 re-hold suppression (default-OFF switch
``sheep_static_rehold_enable``).

Provenance
----------
run_16 (seed 900009, 720.8 m, width 0.86 m, v0.7 base 682377e, 1 Hz
controller log ``logs/run_16_a1.log``): the robot meets a STATIC candidate
(a dense cluster that never leaves the lane) and is held by the sheep wait
five times in a row at the SAME spot (pose ~ (83, 77) world, cluster at
robot-frame xy ~ (1.47..1.49, -0.64..-0.77), xspan 0.51-0.57 m, yspan
1.20-1.25 m -- a body lying across the lane, the measured "Höhe 1.24" of
the log line is the yspan, not a height):

    t= 43.9  shsw=1  2 s   (sparse n28 sighting, early release)
    t= 53.3  shsw=2  15.7 s  (FULL 15.0 s timeout, shc=1 the whole hold)
    t= 77.4  shsw=3  15.6 s  (FULL timeout, same cluster at same spot)
    t=101.4  shsw=4  15.7 s  (FULL timeout, same cluster at same spot)
    onset.py total shw = 47 s (2 + 15 + 15 + 15, 1 Hz frames)

Mechanism (v0.7 ``behavior._update_sheep_wait``): a 15 s
``sheep_wait_timeout`` release sets an 8 s ``sheep_trigger_cooldown`` and
that is ALL the protection against the re-latch.  The robot cannot get
past the object (planner free 0.5-1.25 m -> v 0-0.4 m/s), so after the
8 s cooldown the same candidate is still in the trigger band
(|cy| <= sheep_trigger_y 1.2, cx >= sheep_min_x 1.2) and the tier-1
two-frame confirm re-latches it.  Loop period 15 s + 8 s = 23 s
(measured 24.1 s in run_16 incl. the creep phases); run_16 ended with
the robot climbing the terrain (pose z 0.56 -> 2.23) at t ~ 140 s,
progress 125.89 m, score 125.89.  The object is NOT a sheep on this
track (block_time default 5 s, the SheepCrossing plugin then walks out):
a crossing sheep cannot stand in the lane 70+ s, and the cluster centre
is stable to +-0.05 m across all three 15 s holds while the robot
moves < 1 m between them -- fixed in the world.  2d8e4b8
(wip/sheep-blockerfix, default-OFF band-edge confirm gate) does NOT
address this: all four run_16 latches are CENTRE pairs (|cy| 0.64-0.77
<= sheep_clear_edge 1.0), so the gate is a no-op there, and the
persistent cluster latches regardless of the one-frame edge delay.

Fix under test (switch ``sheep_static_rehold_enable``, rosparams
declared OUTSIDE the ControllerParams(...) call, the
``sheep_prereg_enable`` convention; default OFF = bit-identical): a
candidate that already ran a timeout -- the FULL ``sheep_wait_timeout``
or the halved staggered limit; EVERY timeout release anchors it (the
timeout itself is the "stationary" proof -- the body never cleared the
wait) -- is anchored at its WORLD position (odometry pose only, no
GT/seed/track access; fail-open: no pose -> no anchor, no suppression)
together with the release time.  Inside the window
(``sheep_static_rehold_window``, default 90 s) a NEW latch whose
candidate cluster centre is within ``sheep_static_rehold_radius``
(default 1.0 m) of the anchor is suppressed (streak reset, no wait,
sparse ``shsx`` debug key, ON-only); the robot then runs the generic
law / recovery exactly as it does after any timeout release (the
planner free line is what keeps it out of the object, not the wait).
A non-timeout release (a real sheep that cleared early) sets NO anchor
and poisons no spot; a second object at a different spot latches
unaffected (radius), and the anchor expires with the window (bounded).

Fixture reconstruction (minimum 1 Hz-consistent reading, as in
test_sheep_false_latch_safeguard.py): the measured cluster (1.49, -0.77,
0.57 x 1.24, 3 in-window height layers) is a solid world box on the
0.05 x 0.075 m x 3-layer grid; the lane walls sit at +-0.43 m (the
720.8 m track's 0.86 m width, below the cluster window); a sub-window
curb strip (z 0.30-0.40, below sheep_min_height 0.55 so it can never
form a cluster, above extract_obstacles' 0.30 floor so the planner's
corridor arcs see it) closes the left gap the way the run_16 curve +
maize line did -- without it the point-robot arc threads the 0.28 m
gap and the object leaves the band (no loop).  Calibrated on the v0.7
base: 4 FULL 15.0 s timeout holds at 23.1 s cadence (15 s + 8 s
cooldown), total shw 67.3 s / 100 s capture, cluster at xy
(1.49, -0.79, 0.50 1.20) throughout -- the run_16 signature (the
fixture's first hold is full 15 s because the cluster is continuously
dense; run_16's sparse 2 s first hold is a lidar-density flicker and the
essential pathology -- repeated FULL re-holds on the same static
candidate -- is reproduced verbatim).

RED state (pre-fix v0.7 base, 682377e):
---------------------------------------
    T1  GREEN -- pins the base pathology (switch OFF, plain
        constructor; must stay GREEN with the fix OFF).
    T2-T4 RED -- AssertionError: the sheep_static_rehold_* constructor
        switch is missing on the base.
    T5  GREEN -- the OFF path is bit-identical to the pinned base
        reference (off_bit_identical_reference.json, generated from
        the unmodified base with the same scene/driver).

Expected outcome on this worktree (wip/run16-rehold-suppress):
---------------------------------------------------------------
    GREEN (5 groups):
      T1  run_16 reproduction, switch OFF: >= 3 FULL 15.0 s timeout
          holds on the same cluster (>= 45 s total shw, 23 s cadence)
          -- pins the bug the fix removes (the characterization of the
          base pathology; must stay GREEN with the fix OFF).
      T2  same fixture, switch ON: exactly ONE wait (the first, 15 s),
          every later same-spot latch suppressed (shsx evidence),
          total shw <= 20 s, the robot never re-stops for the object.
      T3  a TRUE crossing body (run07 shape, moving +y 0.45 m/s):
          OFF and ON frame-identical (the gate must not touch real
          crossings; a non-timeout release sets no anchor).
      T4  anchor bounds, switch ON: a STALE anchor (older than the
          window) does not suppress; a FRESH anchor at a different
          world spot (outside the radius) does not suppress; a fresh
          anchor at the same spot does.
      T5  switch OFF, run_16 fixture, 400 frames: (v, w) and the full
          per-frame debug dict bit-identical to the pinned base
          reference (off_bit_identical_reference.json).

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_static_rehold.py

Single-threaded like the rest of the package test suite for
determinism.

"""

from __future__ import annotations

import json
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

DT = 0.1                # 10 Hz synthetic clock
LANE_HALF = 0.43        # run_16 track width 0.86 m
N_FRAMES = 1000         # 100 s capture (4 loop periods at 23 s cadence)

# The measured run_16 cluster (1 Hz log, all three 15 s holds):
#   seg2: n94-98  c5/c6 (xy 1.49 -0.77 0.57 1.24)
#   seg3: n80-85  c5     (xy 1.47 -0.66 0.53 1.21)
#   seg4: n68-74  c5     (xy 1.47 -0.64 0.51 1.22)
STILLSTAND_BOX = dict(cx=1.49, cy=-0.77, x_span=0.57, y_span=1.24)
STILLSTAND_BOX_TOL = 0.08    # grid-step tolerance on the reconstruction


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
    """Lane boundary strips at y = +-LANE_HALF (x -2 .. 22 m,
    z 0.35/0.50): long in x (never a sheep cluster, xspan gate) and
    below the cluster height window [0.55, 0.90]."""
    pts = []
    for z in (0.35, 0.50):
        for y in (LANE_HALF, -LANE_HALF):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def curb_world() -> np.ndarray:
    """Sub-window static strip closing the gap left of the run_16 box:
    x 1.0 .. 2.0 m, y -0.47 .. -0.12 m, z 0.30/0.40.  Below
    sheep_min_height 0.55 (never a cluster), at/above the obstacle
    floor 0.30 (the planner's corridor arcs see it) -- the run_16
    curve + maize line in miniature."""
    pts = []
    for z in (0.30, 0.40):
        for y in np.arange(-0.47, -0.12 + 1e-9, 0.05):
            xs = np.arange(1.0, 2.0 + 1e-9, 0.05)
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


def stillstand_statics() -> np.ndarray:
    """The static world of the stillstand fixture (box + walls + curb)."""
    return np.vstack((
        lane_walls_world(),
        curb_world(),
        box_world(STILLSTAND_BOX["cx"], STILLSTAND_BOX["cy"],
                  STILLSTAND_BOX["x_span"], STILLSTAND_BOX["y_span"]),
    ))


def moving_body_world(i: int, t: float, pose: np.ndarray,
                      y0: float = -0.81, speed: float = 0.45):
    """A TRUE crossing body (run07 measured shape n65 xy 3.25 -0.81
    0.28 1.16): x fixed at 3.25 m, centre y = y0 + speed * t, moving
    +y across the lane."""
    return box_world(3.25, y0 + speed * t, 0.28, 1.16)


# ---------------------------------------------------------------------------
# Driver (fresh controller, 10 Hz, pose integrated from the ISSUED
# command; clouds built in world coords, closed loop)
# ---------------------------------------------------------------------------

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


def run_fixture(body_fn, n_frames: int,
                enable: bool = False, window: float = 90.0,
                radius: float = 1.0,
                seed_anchor: tuple | None = None) -> list:
    """Run a fresh ControllerCore at 10 Hz over ``n_frames``.

    ``body_fn(i, t, pose)`` returns None or a WORLD-frame point cloud
    for frame ``i``.  ``enable``/``window``/``radius`` pass the run_16
    re-hold switch (default OFF = the legacy path); ``seed_anchor``
    seeds the controller's anchor state white-box (T4 bounds only).
    """
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    if not enable and seed_anchor is None:
        # Switch OFF: the legacy path, via the PLAIN base constructor
        # (also what generated off_bit_identical_reference.json).  This
        # keeps the OFF tests T1/T5 constructible -- and GREEN -- on the
        # pre-fix base.
        ctrl = core.ControllerCore(mount, params)
    else:
        try:
            ctrl = core.ControllerCore(
                mount, params,
                sheep_static_rehold_enable=enable,
                sheep_static_rehold_window=window,
                sheep_static_rehold_radius=radius)
        except TypeError:
            raise AssertionError(
                "sheep_static_rehold_* constructor switch missing -- "
                "expected RED on the v0.7 base, GREEN after the fix")
    if seed_anchor is not None:
        ctrl._sheep_static_anchor = seed_anchor
    pose = np.zeros(3)
    path_distance = 0.0
    statics = stillstand_statics() if body_fn is static_body_fn else None
    records = []
    for i in range(n_frames):
        t = i * DT
        world = ground_world(pose)
        if statics is not None:
            world = np.vstack((world, statics))
        body = body_fn(i, t, pose)
        if body is not None:
            world = np.vstack((world, body))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "dbg": dict(ctrl.last_debug),
            "pose": pose.copy(),
        })
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        path_distance += math.hypot(v * DT, 0.0)
    return records


def static_body_fn(i: int, t: float, pose: np.ndarray):
    """The run_16 fixture: the measured box, continuously present."""
    return None  # the box is part of stillstand_statics()


# ---------------------------------------------------------------------------
# Helpers over the records
# ---------------------------------------------------------------------------

_SHD = re.compile(
    r"n(\d+) c(\d+)\((\d+) xy ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)")


def wait_episodes(recs) -> list:
    """(start_t, end_t, shsw) of the maximal shw=1 runs."""
    eps = []
    cur = None
    for r in recs:
        shw = int(r["dbg"].get("shw", 0))
        if shw and cur is None:
            cur = [r["t"], r["t"], int(r["dbg"].get("shsw", 0))]
        if cur is not None:
            if shw:
                cur[1] = r["t"]
            else:
                eps.append(tuple(cur))
                cur = None
    if cur is not None:
        eps.append(tuple(cur))
    return eps


def total_wait_s(recs) -> float:
    return sum(end - start for start, end, _ in wait_episodes(recs))


def parse_shd(shd: str) -> dict | None:
    """'n546 c12(546 xy 2.29 -0.81 0.60 0.97)' -> dict (None on '-')."""
    m = _SHD.match(shd or "")
    if not m:
        return None
    n, cells, _n2, cx, cy, xspan, yspan = m.groups()
    return dict(n=int(n), cells=int(cells), cx=float(cx), cy=float(cy),
                xspan=float(xspan), yspan=float(yspan))


def _first_shd(eps_start_t: float, recs) -> dict:
    for r in recs:
        if abs(r["t"] - eps_start_t) < 1e-9:
            return parse_shd(r["dbg"].get("shd", "-")) or {}
    return {}


class SheepStaticReholdTests(unittest.TestCase):
    """run_16 re-hold loop: a static candidate that timed out the 15 s
    wait must not latch further waits at the same spot (default-OFF
    switch; OFF bit-identical)."""

    # ------------------------------------------------------------------
    # T1. The run_16 pathology on the base (switch OFF): repeated FULL
    #     15 s timeout re-holds on the same static candidate
    # ------------------------------------------------------------------

    def test_t1_stillstand_reproduction_off(self):
        recs = run_fixture(static_body_fn, N_FRAMES)
        eps = wait_episodes(recs)
        print("\n=== T1 run_16 reproduction (switch OFF) ===")
        for start, end, shsw in eps:
            sig = _first_shd(start, recs)
            print("  shsw=%s t=%.1f..%.1f dur=%.1f shd-at-start=%s"
                  % (shsw, start, end, end - start, sig or "-"))
        full = [(s, e, k) for s, e, k in eps if (e - s) >= 14.5]
        # The fixture must reproduce the run_16 signature: >= 3 FULL
        # 15.0 s holds (the three measured 15 s re-holds; the fixture
        # latches from t ~ 0 so the first hold is full, not the 2 s
        # sparse-flicker hold of the log), each ending at the 15 s
        # timeout, >= 45 s total, and the re-hold cadence 15 s + 8 s
        # cooldown.
        self.assertGreaterEqual(len(full), 3,
            "T1: the base must re-hold the same static candidate >= 3 "
            "full 15 s times (the run_16 pathology); episodes=%s" % eps)
        for start, end, _ in full:
            self.assertGreaterEqual(end - start, 14.5)
            self.assertLessEqual(end - start, 15.5,
                "T1: a full hold must end at the 15.0 s timeout "
                "(timed_out release), not the leaving trend")
        self.assertGreaterEqual(total_wait_s(recs), 45.0,
            "T1: total shw must be >= 45 s (run_16 measured 47 s incl. "
            "the sparse 2 s first hold; the continuous-dense fixture "
            "gives more) -- got %.1f s" % total_wait_s(recs))
        # Cadence: consecutive full holds start >= 7.5 s apart (the 8 s
        # sheep_trigger_cooldown between a timeout release and the
        # re-latch).
        for (s1, e1, _), (s2, e2, _) in zip(full, full[1:]):
            self.assertGreaterEqual(s2 - e1, 7.5,
                "T1: the re-hold cadence must be 15 s + the 8 s cooldown; "
                "got %.1f s between release and next latch" % (s2 - e1))
        # Same object: every full hold's cluster centre (at its latch
        # frame) is within 0.3 m of the first one's.
        sigs = [_first_shd(start, recs) for start, _, _ in full]
        ref = sigs[0]
        for sig in sigs:
            self.assertLessEqual(
                math.hypot(sig["cx"] - ref["cx"], sig["cy"] - ref["cy"]),
                0.3,
                "T1: all re-holds must be the SAME candidate (cluster "
                "centres within 0.3 m); got %s vs %s" % (ref, sig))
        # Geometry guard: the reconstruction must stay in the run_16
        # measured range (a silent fixture drift would vacate the test).
        self.assertAlmostEqual(ref["cx"], STILLSTAND_BOX["cx"], delta=STILLSTAND_BOX_TOL)
        self.assertAlmostEqual(ref["cy"], STILLSTAND_BOX["cy"], delta=STILLSTAND_BOX_TOL)
        self.assertLessEqual(ref["xspan"], STILLSTAND_BOX["x_span"] + STILLSTAND_BOX_TOL)
        self.assertGreaterEqual(ref["yspan"], STILLSTAND_BOX["y_span"] - STILLSTAND_BOX_TOL)
        self.assertLessEqual(ref["yspan"], STILLSTAND_BOX["y_span"] + STILLSTAND_BOX_TOL)
        # The robot must stay in front of the object (no thread-through):
        # its world x must have crept < 0.5 m over the 100 s capture.
        self.assertLess(recs[-1]["pose"][0], 0.5,
            "T1: the fixture must keep the robot pinned in front of the "
            "box (creep < 0.5 m); final pose=%s" % (recs[-1]["pose"],))

    # ------------------------------------------------------------------
    # T2. The fix (switch ON): one wait for the object, then no re-hold
    # ------------------------------------------------------------------

    def test_t2_rehold_suppressed_on(self):
        recs = run_fixture(static_body_fn, N_FRAMES, enable=True)
        eps = wait_episodes(recs)
        print("\n=== T2 re-hold suppression (switch ON) ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.1f" % (shsw, start, end,
                                                         end - start))
        shsw_seen = {int(r["dbg"].get("shsw", 0)) for r in recs}
        self.assertEqual(shsw_seen, {0, 1},
            "T2: exactly ONE noticed wait (shsw in {0,1}); got %s"
            % shsw_seen)
        self.assertLessEqual(len(eps), 1,
            "T2: the same spot may hold at most once after the timeout; "
            "episodes=%s" % eps)
        self.assertLessEqual(total_wait_s(recs), 20.0,
            "T2: total shw must be the single 15 s wait (+ margin), not "
            "the 47-67 s re-hold loop; got %.1f s" % total_wait_s(recs))
        # No re-hold AFTER the first timeout release.
        if eps:
            after = [r for r in recs if r["t"] > eps[0][1] + 1.0
                     and int(r["dbg"].get("shw", 0)) == 1]
            self.assertEqual(after, [],
                "T2: no shw frame may follow the first timeout release; "
                "got %d (first at t=%.1f)" % (
                    len(after), after[0]["t"] if after else float("nan")))
        # Suppression evidence (ON-only sparse key): at least one frame
        # where a would-be same-spot latch was actually suppressed
        # (the latch condition held and the gate ate it).
        n_suppress = sum(1 for r in recs if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(n_suppress, 1,
            "T2: the gate must visibly suppress the same-spot re-latch "
            "(shsx frames); got %d -- the anchor was never set or the "
            "gate is a no-op" % n_suppress)
        # The robot stays pinned (the fixture is still honest) but the
        # time is not spent in waits: it must have covered the same
        # ground in ~50 s less hold time than T1.
        self.assertLess(recs[-1]["pose"][0], 0.5)

    # ------------------------------------------------------------------
    # T3. True crossings: OFF and ON are frame-identical
    # ------------------------------------------------------------------

    def test_t3_true_sheep_off_on_identical(self):
        n = 400
        off = run_fixture(moving_body_world, n, enable=False)
        on = run_fixture(moving_body_world, n, enable=True)
        eps_off = wait_episodes(off)
        eps_on = wait_episodes(on)
        print("\n=== T3 true crossing (OFF vs ON) ===")
        print("  OFF episodes: %s" % eps_off)
        print("  ON  episodes: %s" % eps_on)
        self.assertEqual(eps_off, eps_on,
            "T3: a true crossing must latch and release at the same "
            "frames OFF and ON (the gate touches only timed-out same-"
            "spot re-holds)")
        self.assertGreaterEqual(len(eps_off), 1,
            "T3: the true body must actually latch a wait (the fixture "
            "is vacuous otherwise)")
        start, end, _ = eps_off[0]
        self.assertLess(end - start, 9.0,
            "T3: the crossing wait must end by the leaving trend, not "
            "the 15 s timeout (non-timeout release sets no anchor)")
        for i in range(n):
            self.assertEqual(
                (round(off[i]["v"], 9), round(off[i]["w"], 9),
                 off[i]["dbg"]),
                (round(on[i]["v"], 9), round(on[i]["w"], 9),
                 on[i]["dbg"]),
                "T3: frame %d must be OFF/ON-identical (v=%s w=%s vs "
                "v=%s w=%s)" % (i, off[i]["v"], off[i]["w"], on[i]["v"],
                                 on[i]["w"]))

    # ------------------------------------------------------------------
    # T4. Anchor bounds: window expiry, radius, fresh+same-spot
    # ------------------------------------------------------------------

    def test_t4_anchor_bounds(self):
        body = static_body_fn  # box present at world (1.49, -0.77)
        x, y = STILLSTAND_BOX["cx"], STILLSTAND_BOX["cy"]
        window = 90.0
        # (a) STALE anchor at the same spot: the window has expired ->
        # the legacy latch proceeds.
        recs = run_fixture(body, 200, enable=True, window=window,
                          seed_anchor=(x, y, -window - 1.0))
        eps = wait_episodes(recs)
        self.assertGreaterEqual(len(eps), 1,
            "T4a: a stale anchor (older than the window) must not "
            "suppress; episodes=%s" % eps)
        # (b) FRESH anchor at a DIFFERENT spot (3+ m away, outside the
        # radius): the latch proceeds.
        recs = run_fixture(body, 200, enable=True, window=window,
                          seed_anchor=(x + 3.0, y + 3.0, 0.0))
        eps = wait_episodes(recs)
        self.assertGreaterEqual(len(eps), 1,
            "T4b: a fresh anchor outside the 1.0 m radius must not "
            "suppress; episodes=%s" % eps)
        # (c) FRESH anchor at the SAME spot: suppressed.
        recs = run_fixture(body, 200, enable=True, window=window,
                          seed_anchor=(x, y, 0.0))
        eps = wait_episodes(recs)
        self.assertEqual(eps, [],
            "T4c: a fresh same-spot anchor must suppress the latch; "
            "episodes=%s" % eps)

    # ------------------------------------------------------------------
    # T5. OFF bit-identical to the pinned base reference
    # ------------------------------------------------------------------

    def test_t5_off_bit_identical_reference(self):
        n = 400
        recs = run_fixture(static_body_fn, n)
        ref_path = (Path(__file__).resolve().parent
                   / "off_bit_identical_reference.json")
        with open(ref_path) as fh:
            ref = json.load(fh)
        self.assertEqual(ref["n_frames"], n)
        for i, r in enumerate(recs):
            e = ref["frames"][i]
            self.assertEqual(round(r["v"], 9), round(e["v"], 9),
                "T5: frame %d v differs from the base reference (%s vs "
                "%s)" % (i, r["v"], e["v"]))
            self.assertEqual(round(r["w"], 9), round(e["w"], 9),
                "T5: frame %d w differs from the base reference" % i)
            self.assertEqual(r["dbg"], e["dbg"],
                "T5: frame %d debug dict differs from the base "
                "reference (switch-OFF must be bit-identical)" % i)


if __name__ == "__main__":
    unittest.main(verbosity=2)
