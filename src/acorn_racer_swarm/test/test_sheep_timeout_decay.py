#!/usr/bin/env python3
"""Regression test: sheep timeout stagger / decay (default-OFF switch
``sheep_timeout_decay_enable``), part of the sheep package v0.7 (on top
of the 2d8e4b8 blockerfix port + the run_16 re-hold suppression).

Provenance
----------
The sheep wait (``behavior._update_sheep_wait``) is bounded by the
fixed ``sheep_wait_timeout`` (default 15.0 s) regardless of how the
previous wait ended.  A STATIC candidate that timed out the full 15 s
(the body never cleared) therefore re-holds at the full 15 s again
after the 8 s cooldown -- the run_16 pathology the
``sheep_static_rehold_enable`` layer (test_sheep_static_rehold.py)
attacks from the ANCHOR side (same-spot re-latch suppression).  This
file attacks the TIME side: once a wait ends at the time limit (a
timeout release, at whatever limit was in effect), the NEXT wait gets
only HALF of the limit; the full limit returns on a NORMAL release
(the body actually cleared / the corridor opened) or once the robot
has covered >= ``sheep_timeout_decay_reset_path`` (default 20.0 m) of
its OWN odometry forward since the last hold release.  No object
anchors, no GT/seed/track access; the 20 m is the "left the static
zone" heuristic (measured re-approaches stay within a few metres of
the hold spot, 20 m is beyond every measured re-approach).

Fix under test (constructor kwargs, NOT ControllerParams fields -- the
pinned characterization asdict block must not grow; same convention as
``sheep_prereg_enable`` / ``sheep_static_rehold_enable`` /
``sheep_edge_confirm_enable``):

    sheep_timeout_decay_enable: bool = False
    sheep_timeout_decay_reset_path: float = 20.0

State (controller, reset by ``reset()``):

    _sheep_timeout_decay_active     bool:  the next wait uses half the limit
    _sheep_timeout_decay_progress_m float: own path_distance at the last
                                   hold release (the reset-path forward-
                                   progress reference)
    _sheep_wait_timeout_eff         float|None: the limit actually in
                                   effect for the current wait (set at latch)

Semantics (switch ON only; OFF = bit-identical legacy path):

    effective limit = sheep_wait_timeout / 2   while halved
                      sheep_wait_timeout       otherwise
    timeout release  -> halved = True,  ref = path_distance
    normal release   -> halved = False, ref = path_distance
    not waiting and halved and
        path_distance - ref >= reset_path      -> halved = False

    ON-only sparse debug key ``shdh`` (written on waiting frames only,
    value = int(halved) = the limit actually in effect for this wait).

Test map (driver: closed 10 Hz loop, pose integrated from the ISSUED
command, clouds in world coords, same convention as
test_sheep_static_rehold.py; full-lane-blocking boxes pin the robot
the way the measured track geometry did -- a straight-lane partial
block would be threaded at 3 m/s and would not re-approach):

    D1  run_16 spot fixture, decay ON (static rehold OFF so the
        anchor layer cannot interfere): first hold FULL 15.0 s
        (halved not yet armed), every later hold HALVED 7.5 s
        (shdh evidence: 0 on the first wait, 1 from the second on);
        OFF control (plain constructor): the second hold is FULL.
    D2  reset by NORMAL release, walls-only: h1 full 15.0 s timeout
        (arms halved) -> a true crossing (run07 shape, +y 0.45 m/s)
        released by the leaving trend BEFORE the 7.5 s halved timeout
        (disarms halved) -> a static box further ahead must hold the
        FULL 15.0 s again.
    D3  reset by >= 20 m own-odom forward: h1 full 15.0 s -> a static
        box 60 m ahead is reached after >= 58 m of odom -> full 15.0 s
        (RESET case); the same scene with the box 18 m ahead
        (reached after ~16 m of odom < 20 m) -> halved 7.5 s
        (KEEP case).  Speed-independent: the decision is pure odom
        distance between the release and the latch.
    D4  OFF bit-identical to the pinned base reference
        (off_bit_identical_reference.json, plain constructor), no
        shdh/shsx/shpr keys; and the EXPLICIT all-OFF constructor
        call (all six switches passed False) is bit-identical to the
        plain one.
    D5  reset() white-box: seeded halved state returns to the
        defaults (the same pattern as the run_16 T4 anchor seeding).
    I1  anchor vs halved timeout: full-lane box A (h1 15.0 s,
        sets anchor A + arms halved) -> a second full-lane box B
        reached after ~13 m of odom (< 20 m, halved kept) -> h2 is
        the 7.5 s HALVED timeout (timeout detection at the SHORTENED
        limit -- the anchor layer keys off timed_out, so a halved
        timeout still anchors its spot) -> the same-spot re-latch is
        anchor-suppressed (shsx), no h3.  Total ~22.5 s.
    I2a edge gate vs legacy latch frame: a persistent BAND-EDGE
        cluster (|cy| ~ 1.10 m > sheep_clear_edge 1.0 m) latches ONE
        FRAME LATER with sheep_edge_confirm_enable ON (streak 3)
        than OFF (streak 2); both holds are full 15.0 s.
    I2b edge gate + halved limit: the same edge cluster with decay ON:
        h1 full 15.0 s (latch delayed by the edge gate, shdh 0), h2
        halved 7.5 s (shdh 1) whose release happens while the cluster
        is STILL blocking (shc = 1 on the last waiting frame) -- the
        timeout at the shortened limit is detected purely
        temporally, independent of the blocker.

RED state (3277f34 + the 2d8e4b8 port, BEFORE the stagger):
------------------------------------------------------------------
    D1  GREEN on its OFF control half; RED (bridge AssertionError:
        sheep_timeout_decay_* constructor switches missing) on its
        decay-ON half.
    D2, D3, D5, I1, I2b, D4b RED (bridge AssertionError on the
        decay constructor switch).
    I2a, D4a GREEN (they pin the pre-stagger path).
    The OFF runs of every test are GREEN and stay GREEN (bit-
    identical legacy behaviour).

Expected outcome (after the stagger): all GREEN.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_timeout_decay.py

Single-threaded like the rest of the package test suite for
determinism.

"""

from __future__ import annotations

import json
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
import test_sheep_static_rehold as rehold_mod  # noqa: E402

DT = rehold_mod.DT                    # 0.1 s synthetic clock
LANE_HALF = 0.43                      # run_16-class lane width
NEG_INF = -1e9                       # "present from the start"

# Full-lane-blocking box sizes: y_span closes the lane at the scene's
# half width inside the cluster y-span gate (<= 1.35 m) and the aspect
# gate (yspan / xspan >= 1.55); x_span inside the 0.72 m gate.
BLOCK_XS, BLOCK_YS = 0.57, 1.16       # lane_half 0.43: y +-0.58 vs +-0.43
BLOCK_YS_WIDE = 1.20                  # lane_half 0.52 (run_44 scene)


def lane_walls_world(half: float) -> np.ndarray:
    """Lane boundary strips at y = +-half (x -2 .. 22 m, z 0.35/0.50)."""
    pts = []
    for z in (0.35, 0.50):
        for y in (half, -half):
            xs = np.arange(-2.0, 22.0 + 1e-9, 0.4)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def strip_world(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    """Sub-window planner-only static strip (z 0.30/0.40: below
    sheep_min_height 0.55 so it can never form a cluster, at/above the
    obstacle floor so the planner's corridor arcs see it) -- the
    run_16 curb in parameterised form.  Closes the threadable gap a
    full-lane box leaves and pins the robot (a straight-lane partial
    block would be threaded at 3 m/s)."""
    pts = []
    for z in (0.30, 0.40):
        for y in np.arange(y0, y1 + 1e-9, 0.05):
            xs = np.arange(x0, x1 + 1e-9, 0.05)
            pts.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    return np.concatenate(pts)


def box_at(b: dict, t: float) -> np.ndarray:
    """A scene box at frame time t (absent before t0 / after t1)."""
    if not (b["t0"] <= t < b["t1"]):
        return np.empty((0, 3))
    y = b["cy"] + b.get("vy", 0.0) * (t - b["t0"])
    return rehold_mod.box_world(b["cx"], y, b["xs"], b["ys"])


def make_ctrl(params: "core.ControllerParams",
              mount: "core.LidarMount", **switches) -> "core.ControllerCore":
    """The RED bridge: a plain constructor when no candidate switch is
    asked for, a TypeError -> AssertionError bridge otherwise (the
    run_16 T2-T4 convention)."""
    if not switches:
        return core.ControllerCore(mount, params)
    try:
        return core.ControllerCore(mount, params, **switches)
    except TypeError:
        raise AssertionError(
            "%s constructor switch(es) missing -- expected RED on the "
            "pre-stagger base, GREEN after the timeout stagger"
            % ", ".join(sorted(switches)))


def run_scene(scene: dict, n_frames: int,
              switches: dict | None = None,
              seed_decay: tuple | None = None,
              return_ctrl: bool = False):
    """Run a fresh ControllerCore at 10 Hz over the scene.

    ``scene`` = dict(lane_half=..., boxes=[dict(cx, cy, xs, ys,
    t0, t1, vy=0)], strips=[dict(x0, x1, y0, y1, t0, t1)]).  ``switches``
    passes the candidate constructor switches (None = the plain legacy
    constructor).  ``seed_decay`` white-box seeds
    (halved, ref_dist) on the fresh controller (D5 bounds only).
    ``return_ctrl`` also returns the controller (white-box state
    checks only).
    """
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = False     # isolate the sheep logic
    params.sheep_min_path = 0.0        # no early-exit path gate
    ctrl = make_ctrl(params, mount, **(switches or {}))
    if seed_decay is not None:
        ctrl._sheep_timeout_decay_active = seed_decay[0]
        ctrl._sheep_timeout_decay_progress_m = seed_decay[1]
    half = scene["lane_half"]
    walls = lane_walls_world(half)
    pose = np.zeros(3)
    path_distance = 0.0
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((
            rehold_mod.ground_world(pose), walls,
            *[box_at(b, t) for b in scene["boxes"] if box_at(b, t).size],
            *[strip_world(s["x0"], s["x1"], s["y0"], s["y1"])
               for s in scene.get("strips", [])
               if s["t0"] <= t < s["t1"]],
        ))
        xyz = rehold_mod.world_to_sensor(world, pose, mount)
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
        path_distance += abs(v) * DT
    if return_ctrl:
        return records, ctrl
    return records


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------

# D1 / D4: the run_16 spot (the proven 4-loop fixture of
# test_sheep_static_rehold.py): box + walls + curb.
STILLSTAND_SCENE = dict(
    lane_half=LANE_HALF,
    boxes=[dict(cx=1.49, cy=-0.77, xs=0.57, ys=1.24, t0=NEG_INF,
                t1=float("inf"))],
    strips=[dict(x0=1.0, x1=2.0, y0=-0.47, y1=-0.12, t0=NEG_INF,
                 t1=float("inf"))],
)

# D2 / D3: walls-only lane, a full-lane-blocking spot box ahead, then
# the scene-specific box further down the lane.
def block_scene(spot_t1: float, far_box: dict,
                far_box_t1: float = float("inf")) -> dict:
    return dict(
        lane_half=LANE_HALF,
        boxes=[dict(cx=1.49, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                    t0=NEG_INF, t1=spot_t1),
               dict(cx=far_box["cx"], cy=far_box["cy"],
                    xs=far_box["xs"], ys=far_box["ys"],
                    vy=far_box.get("vy", 0.0), t0=far_box["t0"],
                    t1=far_box_t1)],
        strips=[],
    )


DECAY_SW = dict(sheep_timeout_decay_enable=True)
DECAY_SW_20 = dict(sheep_timeout_decay_enable=True,
                   sheep_timeout_decay_reset_path=20.0)
EDGE_SW = dict(sheep_edge_confirm_enable=True)
STATIC_SW = dict(sheep_static_rehold_enable=True)


def completed_episodes(recs, min_dur: float = 7.0) -> list:
    """wait_episodes() minus the open-at-end tail (dur < min_dur)."""
    return [e for e in rehold_mod.wait_episodes(recs)
            if e[1] - e[0] >= min_dur]


def wait_frames_of(recs, start_t: float) -> list:
    """All frames of the waiting episode that starts at start_t."""
    out, started = [], False
    for r in recs:
        shw = int(r["dbg"].get("shw", 0))
        if shw and not started and abs(r["t"] - start_t) < 1e-9:
            started = True
        if started:
            if shw:
                out.append(r)
            else:
                break
    return out


def shdh_frames(recs) -> list:
    return [r["t"] for r in recs if int(r["dbg"].get("shdh", 0)) == 1]


class SheepTimeoutDecayTests(unittest.TestCase):
    """Timeout stagger: a timed-out wait halves the NEXT wait's limit
    (full limit back on a normal release or >= 20 m own-odom forward)."""

    # ------------------------------------------------------------------
    # D1. Spot-pinned fixture (run_16 static): full first hold, halved
    #     re-holds; OFF control keeps the second hold full
    # ------------------------------------------------------------------

    def test_01_d1_off_control_full_second_hold(self):
        recs = run_scene(STILLSTAND_SCENE, 400)
        eps = completed_episodes(recs)
        print("\n=== D1-OFF run_16 fixture (plain constructor) ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        full = [e for e in eps if e[1] - e[0] >= 14.8]
        self.assertGreaterEqual(
            len(full), 2,
            "D1-OFF: the base must re-hold the spot at FULL 15.0 s at "
            "least twice (no stagger on the base); episodes=%s" % eps)

    def test_02_d1_decay_on_halved_reholds(self):
        recs = run_scene(STILLSTAND_SCENE, 550, switches=DECAY_SW)
        eps = completed_episodes(recs)
        print("\n=== D1 decay ON (run_16 fixture) ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        self.assertGreaterEqual(
            len(eps), 3,
            "D1: the spot must re-hold >= 3 times in 55 s (decay ON "
            "does not stop the loop, it shortens it); episodes=%s" % eps)
        # The FIRST hold is full 15.0 s (the halved limit is not armed
        # until the first timeout release).
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "D1: the first hold must run the FULL 15.0 s limit (halved "
            "not yet armed); got %.2f s" % (e0[1] - e0[0]))
        self.assertLessEqual(e0[1] - e0[0], 15.6)
        # Every LATER hold is the 7.5 s halved timeout.
        for e in eps[1:]:
            self.assertGreaterEqual(
                e[1] - e[0], 7.2,
                "D1: a re-hold must be the 7.5 s HALVED timeout "
                "(>= 20 m odom did not pass while pinned); got %.2f s"
                % (e[1] - e[0]))
            self.assertLessEqual(
                e[1] - e[0], 7.7,
                "D1: a re-hold must end at the 7.5 s halved timeout, "
                "not the full 15 s; got %.2f s" % (e[1] - e[0]))
        # shdh evidence: the key is ON-only, 0 while the full limit is
        # in effect (the first wait), 1 from the second wait on.
        e0wf = wait_frames_of(recs, e0[0])
        self.assertTrue(
            all("shdh" in r["dbg"] for r in e0wf),
            "D1: the ON-only shdh key must be written on every waiting "
            "frame (first wait)")
        self.assertTrue(
            all(r["dbg"]["shdh"] == 0 for r in e0wf),
            "D1: shdh must be 0 on the FIRST wait (full limit in "
            "effect); halved=%s"
            % [r["dbg"].get("shdh") for r in e0wf[:5]])
        for e in eps[1:3]:
            wf = wait_frames_of(recs, e[0])
            self.assertTrue(
                len(wf) and all(r["dbg"]["shdh"] == 1 for r in wf),
                "D1: shdh must be 1 on every frame of the halved "
                "re-holds (limit in effect); start t=%.1f" % e[0])
        # The robot stays pinned (the fixture is still honest).
        self.assertLess(recs[-1]["pose"][0], 0.5)

    # ------------------------------------------------------------------
    # D2. Reset by NORMAL release: h1 timeout arms the halved limit;
    #     a lane-clearing crossing releases normally (before the 7.5 s
    #     halved timeout) and disarms it; the next static hold --
    #     latched < 20 m of odom after that normal release, so the
    #     odom rule alone cannot explain the full limit -- must run
    #     the FULL 15.0 s.
    #
    #     Geometry note (fixture, straight lane): the 8 s cooldown
    #     after h1's timeout release (t 15.1 -> 23.1) means the latch
    #     can only happen from 23.1; the robot has to stay near the
    #     start so the 20 m odom reset stays out of reach, so a
    #     full-lane pinner P holds it stopped from ~16.5 s.  Clusters
    #     only form inside the ~10.4 m lidar/cluster range, so the
    #     static box C (13.0 m) is not even a cluster while the robot
    #     is pinned (it cannot block h2's release) and only latches
    #     h3 as the robot approaches it after the release.  Scene:
    #     A at 1.49 m [0, 16 s) -> h1 15.0 s timeout (arms halved,
    #     robot pinned, odom ~1.6 m); pinner P at 3.0 m [16.0, 24.5 s)
    #     latches h2 at 23.2 s (centre pair, streak 2); crossing B at
    #     9.0 m (vy 0.45 m/s, +y, present from 23.7 s) keeps the lane
    #     closed with its leaving trend until it drifts out of the
    #     1.35 m blocking band at ~26.7 s -> normal fast-tail release
    #     at ~27.0 s (disarms halved); static full-lane C at 13.0 m
    #     (from 24.0 s) re-latches immediately after (no cooldown after
    #     a normal release) < 20 m of odom later and must hold the
    #     FULL 15.0 s.
    # ------------------------------------------------------------------

    def test_03_d2_normal_release_resets_halved(self):
        scene = dict(
            lane_half=LANE_HALF,
            boxes=[
                dict(cx=1.49, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                     t0=NEG_INF, t1=16.0),
                dict(cx=3.0, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                     t0=16.0, t1=24.5),
                dict(cx=9.0, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                     vy=0.45, t0=23.7, t1=float("inf")),
                dict(cx=13.0, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                     t0=24.0, t1=float("inf")),
            ],
            strips=[],
        )
        switches = dict(sheep_timeout_decay_enable=True,
                        sheep_edge_confirm_enable=True)
        recs = run_scene(scene, 450, switches=switches)
        eps = rehold_mod.wait_episodes(recs)
        if int(recs[-1]["dbg"].get("shw", 0)):
            eps = eps[:-1]        # drop the hold still open at scene end
        print("\n=== D2 normal-release reset ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        self.assertGreaterEqual(
            len(eps), 3,
            "D2: three holds are expected (timeout, normal, full); "
            "episodes=%s" % eps)
        e0, e1, e2 = eps[0], eps[1], eps[2]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "D2: h1 must be the FULL 15.0 s timeout (the first hold "
            "is never shortened); got %.2f s" % (e0[1] - e0[0]))
        # h2: a NORMAL release (the crossing cleared the lane), before
        # the 7.5 s halved timeout.
        self.assertLess(
            e1[1] - e1[0], 7.2,
            "D2: h2 must release via the leaving trend / free line "
            "BEFORE the 7.5 s halved timeout (a normal release); got "
            "%.2f s" % (e1[1] - e1[0]))
        self.assertGreater(
            e1[1] - e1[0], 0.8,
            "D2: h2 must actually wait for the crossing to clear "
            "(the fixture is vacuous otherwise); got %.2f s"
            % (e1[1] - e1[0]))
        # The release is a normal release: no blocking cluster on the
        # last waiting frame (the crossing left the 1.35 m band).
        e1wf = wait_frames_of(recs, e1[0])
        self.assertEqual(
            int(e1wf[-1]["dbg"].get("shb", 0)), 0,
            "D2: h2's last waiting frame must have no blocking "
            "cluster (release via the free line, not the timeout); "
            "shb=%s" % e1wf[-1]["dbg"].get("shb"))
        # The disarmed limit: h3 (the static box, latched < 20 m of
        # odom after h2's normal release) runs the FULL 15.0 s.
        self.assertGreaterEqual(
            e2[1] - e2[0], 14.8,
            "D2: h3 must be FULL 15.0 s -- the normal release at h2 "
            "disarmed the halved limit (the odom since h2 is < 20 m, "
            "so only the normal-release reset explains the full "
            "limit); got %.2f s" % (e2[1] - e2[0]))
        # shdh evidence for the full set/reset cycle: 0 on h1 (not
        # armed yet), 1 on h2 (armed by h1's timeout, the odom since
        # is < 20 m), 0 again on h3 (disarmed by h2's normal release).
        for e, expect in ((e0, 0), (e1, 1), (e2, 0)):
            wf = wait_frames_of(recs, e[0])
            self.assertTrue(
                wf and all(r["dbg"]["shdh"] == expect for r in wf),
                "D2: shdh on the wait starting t=%.1f must be %d "
                "everywhere; got %s"
                % (e[0], expect,
                   [r["dbg"].get("shdh") for r in wf[:5]]))

    # ------------------------------------------------------------------
    # D3. Reset by >= 20 m own-odom forward (the halved flag is a pure
    #     odom-distance predicate, speed-independent)
    #
    #     Geometry note: after a timeout release the 8 s cooldown covers
    #     ~23 m of open-lane running at 3 m/s, so a box further down
    #     the lane is always latched >= 20 m of odom after the release
    #     (the RESET case); a second box while the robot is still
    #     PINNED at the release spot is latched ~0 m after it (the
    #     KEEP case).  Both are the same predicate, measured in own
    #     odometry only.
    # ------------------------------------------------------------------

    def test_04_d3_reset_by_odom_20m(self):
        # Spot box [0, 16 s) -> h1 15.0 s timeout (arms halved); the
        # spot then vanishes and the robot runs the open lane: a static
        # full-lane box 60 m ahead is latched after >= 58 m of own
        # odom -> the 20 m reset has fired long before -> FULL hold.
        scene = block_scene(16.0, dict(cx=60.0, cy=0.0, xs=BLOCK_XS,
                                       ys=BLOCK_YS, t0=16.0))
        recs = run_scene(scene, 560, switches=DECAY_SW)
        eps = completed_episodes(recs)
        print("\n=== D3a >= 20 m odom reset ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        self.assertGreaterEqual(
            len(eps), 2,
            "D3a: two holds expected (timeout, full after the odom "
            "reset); episodes=%s" % eps)
        e0, e1 = eps[0], eps[1]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "D3a: h1 must be the FULL 15.0 s timeout; got %.2f s"
            % (e0[1] - e0[0]))
        self.assertGreaterEqual(
            e1[1] - e1[0], 14.8,
            "D3a: h2 must be FULL 15.0 s -- the robot covered >= 58 m "
            "of own odom since h1's release, well past the 20 m reset "
            "path; got %.2f s" % (e1[1] - e1[0]))
        # The odom margin is honestly large (not a knife edge at 20 m).
        coverage = (recs[[r["i"] for r in recs
                          if abs(r["t"] - e1[0]) < 1e-9][0]]["pose"][0]
                    - recs[[r["i"] for r in recs
                            if abs(r["t"] - e0[1] - DT) < 1e-9][0]]["pose"][0])
        self.assertGreater(
            coverage, 30.0,
            "D3a: the odom distance between h1's release and h2's "
            "latch must be far above the 20 m reset path; got %.1f m"
            % coverage)
        # And shdh: the halved limit was in effect after h1 (armed)
        # but NOT at h2's latch (disarmed by the odom progress).
        e0wf = wait_frames_of(recs, e0[0])
        e1wf = wait_frames_of(recs, e1[0])
        self.assertTrue(
            all(r["dbg"]["shdh"] == 0 for r in e0wf),
            "D3a: shdh must be 0 on h1 (full limit, not armed yet)")
        self.assertTrue(
            all(r["dbg"]["shdh"] == 0 for r in e1wf),
            "D3a: shdh must be 0 on h2 (the 20 m odom progress "
            "disarmed the halved limit before the latch)")

    def test_05_d3_halved_kept_below_20m(self):
        # Spot box persistent (the robot stays pinned in front of it,
        # no open-lane running possible) + a second full-lane box 8 m
        # ahead (in band while pinned): after h1's 15.0 s timeout the
        # robot has moved ~0 m of odom (< 20 m) -> the halved limit is
        # KEPT -> every re-hold is 7.5 s.
        scene = block_scene(float("inf"), dict(cx=8.0, cy=0.0,
                                               xs=BLOCK_XS,
                                               ys=BLOCK_YS, t0=16.0))
        recs = run_scene(scene, 500, switches=DECAY_SW)
        eps = completed_episodes(recs)
        print("\n=== D3b < 20 m odom keeps halved ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        self.assertGreaterEqual(
            len(eps), 2,
            "D3b: the pinned robot must re-hold >= 2 times; "
            "episodes=%s" % eps)
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "D3b: h1 must be the FULL 15.0 s timeout (the first hold "
            "is never shortened); got %.2f s" % (e0[1] - e0[0]))
        for e in eps[1:3]:
            self.assertGreaterEqual(
                e[1] - e[0], 7.2,
                "D3b: the re-holds must be the 7.5 s HALVED timeout "
                "(< 20 m own odom since the last release); got %.2f s"
                % (e[1] - e[0]))
            self.assertLessEqual(
                e[1] - e[0], 7.7,
                "D3b: the re-holds must end at the 7.5 s halved "
                "timeout (the robot never left the static zone); got "
                "%.2f s" % (e[1] - e[0]))
        e1wf = wait_frames_of(recs, eps[1][0])
        self.assertTrue(
            all(r["dbg"]["shdh"] == 1 for r in e1wf),
            "D3b: shdh must be 1 on the halved re-hold (the limit "
            "in effect)")

    # ------------------------------------------------------------------
    # D4. OFF bit-identical to the pinned base reference; the explicit
    #     all-OFF constructor is bit-identical to the plain one
    # ------------------------------------------------------------------

    def _compare_to_off_reference(self, recs, tag):
        n = len(recs)
        ref_path = (Path(__file__).resolve().parent
                    / "off_bit_identical_reference.json")
        with open(ref_path) as fh:
            ref = json.load(fh)
        self.assertEqual(ref["n_frames"], n)
        for i, r in enumerate(recs):
            e = ref["frames"][i]
            self.assertEqual(round(r["v"], 9), round(e["v"], 9),
                "%s: frame %d v differs from the base reference (%s "
                "vs %s)" % (tag, i, r["v"], e["v"]))
            self.assertEqual(round(r["w"], 9), round(e["w"], 9),
                "%s: frame %d w differs from the base reference" % (tag, i))
            self.assertEqual(r["dbg"], e["dbg"],
                "%s: frame %d debug dict differs from the base "
                "reference (switch-OFF must be bit-identical)" % (tag, i))

    def test_06_d4_off_bit_identical_reference(self):
        # Plain constructor, run_16 fixture, 400 frames: the legacy
        # path, and no ON-only debug key may appear.
        recs = run_scene(STILLSTAND_SCENE, 400)
        for r in recs:
            for key in ("shdh", "shsx", "shpr"):
                self.assertNotIn(
                    key, r["dbg"],
                    "D4: the ON-only key %r must not be written on the "
                    "all-OFF path" % key)
        self._compare_to_off_reference(recs, "D4-plain")
        print("\n=== D4 plain constructor == base reference: OK (400 "
              "frames) ===")

    def test_07_d4_explicit_off_constructor_identical(self):
        # The EXPLICIT all-OFF constructor call (every candidate switch
        # passed False, including the decay switches) must be bit-
        # identical to the plain constructor on the same scene.
        switches = dict(
            sheep_prereg_enable=False,
            sheep_static_rehold_enable=False,
            sheep_static_rehold_window=90.0,
            sheep_static_rehold_radius=1.0,
            sheep_edge_confirm_enable=False,
            sheep_timeout_decay_enable=False,
            sheep_timeout_decay_reset_path=20.0,
        )
        recs = run_scene(STILLSTAND_SCENE, 400, switches=switches)
        self._compare_to_off_reference(recs, "D4-explicit-off")
        print("\n=== D4 explicit-all-OFF constructor == base reference: "
              "OK (400 frames) ===")

    # ------------------------------------------------------------------
    # D5. reset() white-box: the decay state returns to its defaults
    #     (the same pattern as the run_16 T4 anchor seeding)
    # ------------------------------------------------------------------

    def test_08_d5_reset_clears_decay_state(self):
        mount = core.LidarMount()
        params = core.ControllerParams()
        params.recovery_enable = False
        params.sheep_min_path = 0.0
        ctrl = make_ctrl(
            params, mount,
            sheep_timeout_decay_enable=True,
            sheep_timeout_decay_reset_path=20.0)
        # Seed the armed state white-box and check reset() clears it.
        ctrl._sheep_timeout_decay_active = True
        ctrl._sheep_timeout_decay_progress_m = 123.456
        ctrl.reset()
        self.assertFalse(
            ctrl._sheep_timeout_decay_active,
            "D5: reset() must clear the halved flag (seeded True)")
        self.assertEqual(
            ctrl._sheep_timeout_decay_progress_m, 0.0,
            "D5: reset() must clear the odom reference (seeded "
            "123.456); got %r" % ctrl._sheep_timeout_decay_progress_m)

    # ------------------------------------------------------------------
    # I1. Anchor layer vs halved limit on the SAME timeout event:
    #     both fire on the 15.0 s timeout of the first wait (the
    #     anchor is set AND the halved flag is armed, white-box); the
    #     anchor then wins the same-spot re-latch (suppression, shsx)
    #     exactly as on the anchor-only base (T2).  The halved limit
    #     itself is exercised on the pinned second spot by D3b / I2b.
    #
    #     Documented reachability note (fixture, straight lane): the
    #     anchor layer suppresses every re-latch while the robot stays
    #     in front of the anchored spot (the spot stays in the trigger
    #     band -- the measured creep is < 0.3 m -- and its world
    #     position is inside the 1.0 m radius), and the robot cannot
    #     leave a full-lane blocker.  A halved-timeout at a DIFFERENT
    #     spot therefore cannot occur while the anchored spot is still
    #     in band; out of the anchored spot's band the 8 s cooldown
    #     already covers >= 20 m of odom at 3 m/s (the halved limit is
    #     disarmed by the odom rule first).  The interaction pinned
    #     here is the reachable one: one timeout event, both layers
    #     armed, anchor wins the re-latch.
    # ------------------------------------------------------------------

    def test_09_i1_anchor_and_halved_arm_on_same_timeout(self):
        # Persistent full-lane spot box + a second in-band full-lane
        # box at 3.0 m (outside the 1.0 m anchor radius of the spot).
        scene = dict(
            lane_half=LANE_HALF,
            boxes=[
                dict(cx=1.49, cy=0.0, xs=0.57, ys=1.24,
                     t0=NEG_INF, t1=float("inf")),
                dict(cx=3.0, cy=0.0, xs=BLOCK_XS, ys=BLOCK_YS,
                     t0=16.0, t1=float("inf")),
            ],
            strips=[],
        )
        switches = dict(sheep_static_rehold_enable=True,
                        sheep_timeout_decay_enable=True)
        recs, ctrl = run_scene(scene, 400, switches=switches,
                               return_ctrl=True)
        eps = completed_episodes(recs)
        print("\n=== I1 anchor + halved arm, one timeout event ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        # The anchored spot re-latch is suppressed (the anchor layer
        # wins the second wait, as on the anchor-only base T2):
        # exactly ONE completed wait.
        self.assertLessEqual(
            len(eps), 1,
            "I1: with the anchor ON, the same-spot re-latch must be "
            "suppressed (at most one completed wait); episodes=%s"
            % eps)
        self.assertEqual(
            len(eps), 1,
            "I1: the first wait must still happen (the latch before "
            "the anchor exists); episodes=%s" % eps)
        e0 = eps[0]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "I1: the first wait must be the FULL 15.0 s timeout; got "
            "%.2f s" % (e0[1] - e0[0]))
        # Suppression evidence: a would-be same-spot re-latch was
        # actually eaten (sparse ON-only key).
        n_suppress = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_suppress, 1,
            "I1: the anchor gate must visibly suppress the same-spot "
            "re-latch (shsx frames); got %d" % n_suppress)
        # White-box: the SAME timeout event armed the halved flag and
        # set the anchor (both layers key off the timed_out release).
        self.assertTrue(
            ctrl._sheep_timeout_decay_active,
            "I1: the 15.0 s timeout must arm the halved limit "
            "(_sheep_timeout_decay_active) alongside setting the anchor")
        anchor = ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor,
            "I1: the timeout release must have set the static anchor")
        self.assertLessEqual(
            math.hypot(anchor[0] - 1.49, anchor[1] - 0.0), 0.5,
            "I1: the anchor must sit at the spot's world position "
            "(1.49, 0.0); got %s" % (anchor,))
        self.assertGreater(
            anchor[2], e0[0],
            "I1: the anchor must have been set at the timeout "
            "release (t0=%s after the latch t=%.1f)"
            % (anchor[2], e0[0]))

    # ------------------------------------------------------------------
    # I2. Band-edge gate (2d8e4b8 port) + the shortened limit:
    #     I2a: the edge-touching confirm pair latches exactly ONE
    #          frame later with sheep_edge_confirm_enable ON;
    #     I2b: with the decay ON as well, the first hold is full
    #          (15.0 s, shdh 0) and the re-holds are the 7.5 s
    #          halved timeout (shdh 1) released WHILE THE CLUSTER IS
    #          STILL BLOCKING (shc = 1 on the last waiting frame) --
    #          the timeout at the shortened limit is detected purely
    #          temporally, independent of the blocker.
    # ------------------------------------------------------------------

    @staticmethod
    def _edge_scene() -> dict:
        # A persistent band-edge cluster (|cy| ~ 1.10 m > clear edge
        # 1.0, inside the trigger band 1.2) with a curb strip closing
        # the lane around it (the robot stays pinned in front of it).
        return dict(
            lane_half=LANE_HALF,
            boxes=[dict(cx=1.69, cy=-1.10, xs=0.57, ys=1.24,
                        t0=NEG_INF, t1=float("inf"))],
            strips=[dict(x0=1.3, x1=2.1, y0=-0.45, y1=0.45,
                         t0=NEG_INF, t1=float("inf"))],
        )

    @staticmethod
    def _first_shw_t(recs) -> float | None:
        for r in recs:
            if int(r["dbg"].get("shw", 0)) == 1:
                return r["t"]
        return None

    def test_10_i2a_edge_gate_latch_delay_one_frame(self):
        n = 450
        off = run_scene(self._edge_scene(), n)
        on = run_scene(self._edge_scene(), n,
                       switches=dict(sheep_edge_confirm_enable=True))
        eps_off = completed_episodes(off)
        eps_on = completed_episodes(on)
        print("\n=== I2a edge gate latch delay ===")
        for start, end, shsw in eps_off:
            print("  OFF shsw=%s t=%.1f..%.1f dur=%.2f"
                  % (shsw, start, end, end - start))
        for start, end, shsw in eps_on:
            print("  ON  shsw=%s t=%.1f..%.1f dur=%.2f"
                  % (shsw, start, end, end - start))
        self.assertEqual(
            len(eps_off), len(eps_on),
            "I2a: the edge gate must delay the latch, not kill the "
            "loop; OFF=%s ON=%s" % (eps_off, eps_on))
        self.assertGreaterEqual(len(eps_off), 2,
            "I2a: the edge cluster must re-hold >= 2 full times "
            "(fixture drift?); OFF episodes=%s" % eps_off)
        for s, e in zip(eps_off, eps_on):
            self.assertLessEqual(
                abs((e[1] - e[0]) - (s[1] - s[0])), 0.25,
                "I2a: the hold durations must match OFF/ON (both "
                "full 15.0 s timeouts); %s vs %s" % (s, e))
        t_off = self._first_shw_t(off)
        t_on = self._first_shw_t(on)
        self.assertIsNotNone(t_off, "I2a: the OFF run never latched")
        self.assertIsNotNone(t_on, "I2a: the ON run never latched")
        self.assertAlmostEqual(
            t_on, t_off + DT, delta=0.02,
            msg="I2a: the edge-touching confirm pair must latch exactly "
                "one frame later with the gate ON (OFF t=%.1f, ON t=%.1f)"
                % (t_off, t_on))

    def test_11_i2b_halved_timeout_with_edge_gate(self):
        recs = run_scene(self._edge_scene(), 500,
                         switches=dict(sheep_edge_confirm_enable=True,
                                       sheep_timeout_decay_enable=True))
        eps = completed_episodes(recs)
        print("\n=== I2b edge gate + halved limit ===")
        for start, end, shsw in eps:
            print("  shsw=%s t=%.1f..%.1f dur=%.2f" % (shsw, start, end,
                                                        end - start))
        self.assertGreaterEqual(
            len(eps), 3,
            "I2b: the pinned edge cluster must re-hold >= 3 times; "
            "episodes=%s" % eps)
        e0, e1, e2 = eps[0], eps[1], eps[2]
        self.assertGreaterEqual(
            e0[1] - e0[0], 14.8,
            "I2b: the first hold must be the FULL 15.0 s timeout "
            "(halved not armed; latch delayed by the edge gate); got "
            "%.2f s" % (e0[1] - e0[0]))
        for e in (e1, e2):
            self.assertGreaterEqual(
                e[1] - e[0], 7.2,
                "I2b: the re-holds must be the 7.5 s HALVED timeout; "
                "got %.2f s" % (e[1] - e[0]))
            self.assertLessEqual(
                e[1] - e[0], 7.7,
                "I2b: the re-holds must end at the 7.5 s halved "
                "timeout; got %.2f s" % (e[1] - e[0]))
        # The timeout at the shortened limit is detected purely
        # temporally: the cluster is STILL blocking on the last waiting
        # frame of the halved holds (shc = 1, |cy| ~ 1.10 stays inside
        # the trigger band).
        for e in (e1, e2):
            wf = wait_frames_of(recs, e[0])
            self.assertEqual(
                int(wf[-1]["dbg"].get("shc", 0)), 1,
                "I2b: the halved hold starting t=%.1f must release "
                "with the cluster still triggering (shc=1 on the last "
                "waiting frame) -- a temporal timeout at the "
                "shortened limit; shc=%s"
                % (e[0], wf[-1]["dbg"].get("shc")))
        # shdh: full limit on the first wait (0), halved from the
        # second on (1).
        for e, expect in ((e0, 0), (e1, 1), (e2, 1)):
            wf = wait_frames_of(recs, e[0])
            self.assertTrue(
                wf and all(r["dbg"]["shdh"] == expect for r in wf),
                "I2b: shdh on the wait starting t=%.1f must be %d "
                "everywhere; got %s"
                % (e[0], expect,
                   [r["dbg"].get("shdh") for r in wf[:5]]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
