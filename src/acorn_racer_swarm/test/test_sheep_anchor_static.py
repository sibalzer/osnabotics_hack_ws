#!/usr/bin/env python3
"""Regression test: Class-B fix "Anchor-Static" (Q-OUTAGE2-05).

Provenance
----------
b55/g48/g94 (96-run series, ``outage768
classB_sheep_blockade.md``): a STATIC look-alike body lying across the
lane is held by the sheep wait repeatedly at the SAME world spot.  The
v0.7 re-hold gate (``sheep_static_rehold_enable``) anchors the
timed-out spot and suppresses a second same-spot wait -- but ONLY while
its moving-detection (the eps=1e-6 world-point identity test) stays
clean.  In b55 the robot creeps / spins a few centimetres between
waits (recovery cycle), the identity test sees the world-point set
flicker as the robot frame rotates, the "moving" flag blocks every
same-spot re-latch suppression, and the 15 s / 7.5 s waits loop
(b55: four re-latches inside the 85.1-175.1 s anchor window, freeze
at 183.17 s).  Scene A (below) reproduces that exact failure
deterministically: the re-hold gate suppresses the same-spot latch
cleanly while the robot is pinned, but the recovery spin's one-frame
rotation flips the identity flag and the third wait latches (S2: OFF
half 5 waits / 44.6 s total).

The fix (constructor-only switch ``sheep_anchor_static_enable``,
default OFF, OFF bit-identical):

* after >= 2 sheep-wait timeouts at the SAME world anchor (within
  ``sheep_static_rehold_radius`` = 1.0 m, inside the re-hold window),
  the re-hold gate no longer defers to the identity/moving flag: the
  same-spot re-latch is suppressed anyway (sparse ON-only telemetry
  reuses ``shsx``; the 1->2 count transition writes ``shas``);
* a wait latched at a confirmed anchor spot keeps the ``_rb_streak``
  across its SHEEP_WAIT frames (the legacy reset at behaviour line 1552
  is skipped), so the escape spin can arm across the anchor-static
  waits;
* while the robot pose stands at the confirmed anchor spot, the
  recovery hold is the SHORT ``recovery_hold_time_early`` (1.5 s)
  regardless of sheep suspicion;
* spin guard: at escape start, ``min(left, right)`` from
  ``rotational_clearances`` < 0.7 m (``ANCHOR_STATIC_SPIN_GUARD_M``)
  blocks the spin (streak back to 0, sparse ``shag`` debug key, the
  caller's legacy zero-command + recovery cooldown stays in effect).

Scene fixtures (WORLD frame; the synthetic lidar is a perfect
world->sensor->world round trip, so a static box's world point set is
identical frame to frame while the robot stays pinned, and flickers
exactly when the robot rotates/moves -- the b55 identity-failure
stand-in, deterministic):

* Scene A: box (1.49, -0.35, 0.57, 1.16) ahead of the robot (0,0)
  yaw 0 -- pins the robot (planner free <= ~1.0 -> v 0-0.12), walls
  x 0.6..3.2 at y +-0.9/+-1.0, rear strip x -0.45..-0.35 (rear
  lidar clearance 0 -> every reverse attempt aborts immediately).
* Twin B (S5b): box (1.285, 0.8, 0.57, 1.16) -- 1.17 m from the Scene A
  spot (outside the 1.0 m radius: a DIFFERENT spot).
* S5 crossing body: the run07 shape (0.28, 1.16) at x 4.0 m moving +y
  0.45 m/s -- a TRUE crossing (non-timeout release, never anchored).

RED state (pre-fix base 5cb12e5):
--------------------------------
* S0/S1 GREEN: pin the base pathology and the OFF reference (plain
  constructor; the OFF path must stay bit-identical after the fix).
* S1b GREEN on the plain half; RED on the explicit-all-OFF half
  (kwarg missing).
* S2/S3/S4/S5/S5b/S6/S7/S8/S9/S10 RED: the
  ``sheep_anchor_static_enable`` constructor switch / the new state /
  the helpers are missing on the base (TypeError bridge /
  AssertionError).

Expected outcome after the fix:
------------------------------
* S0 base pathology, plain ctor: >= 4 FULL 15.0 s timeout holds on
  the same cluster, robot pinned (pose x < 0.5), cluster at
  (1.49, -0.35).
* S1 OFF bit-identical to anchor_static_off_reference.json (generated
  from the clean base, plain ctor, Scene A, 400 frames).
* S1b the explicit all-OFF v0.7 ctor is frame-identical to the plain
  ctor (200 frames, in-process).
* S2 Scene A, v0.7 switch set: OFF 5 waits (44.6 s shw; the identity
  flicker lets the third wait latch); ON exactly 2 waits (the first
  full 15 s + the halved staggered one, <= 23.5 s total), every later
  same-spot latch suppressed (shsx), the robot never re-stops
  (no shw after wait 2 + 1 s).
* S3 (b): a seeded 15 s wait at a CONFIRMED spot keeps ``_rb_streak``
  across its frames (ON: streak climbs from the seeded 2, never
  resets; OFF: reset to 0 on every SHEEP_WAIT frame).
* S4 (a): a seeded same-spot trigger with the moving flag forced
  (the b55 stand-in): ON suppresses every latch (0 shw, shsx frames),
  OFF latches the full 15 s wait (shw >= 100 of 120 frames).
* S5 FPR: a TRUE crossing (run07 shape, +y 0.45 m/s): exactly ONE
  short wait (< 9 s, non-timeout release), zero shsx in BOTH halves,
  OFF and ON frame-identical (the gate must not touch real
  crossings), the robot keeps driving (max v 3.0, final x >= 270).
* S5b g94 stand-in: two-phase Scene A -> twin B.  The cross-spot
  transition RESets the anchor-static count to 1 (no accumulation
  across spots): ON latches A1, A2, B1, B2 (4 x ~15 s waits; the
  first B latch happens although the count at spot A is already 2 --
  no false suppression), the count probe reads 2 at A then 1 at B
  after the transition, and the FIRST same-spot re-latch at B is
  suppressed only once B's own count reached 2 (shsx >= 1 after
  ~92.5 s, none before); OFF has 5 waits and 0 shsx (the forced
  moving flag defers every gate consult).
* S6 spin guard unit: min(left, right) < 0.7 blocks the spin (streak
  back to 0, ``shag``, no escape window); open obstacles pass.
* S7 the ``_anchor_static_register_timeout`` helper: fresh-spot /
  same-spot 1->2 (+ ``shas``) / cross-spot reset / stale-window reset
  / anchor-None no-op.
* S8 reset() clears the anchor-static spot state (the ctor-constant
  switch survives).
* S9 (c): at the confirmed spot the recovery hold is the SHORT 1.5 s
  hold even with sheep suspicion (first rhold run 13-18 frames; the
  hold starts ~17.1 s after the first wait releases); OFF the
  suspicious 9 s hold (55-65 frames of the 300-frame run, interrupted
  by the second wait at ~23.2 s).
* S10 ControllerParams stays at 91 fields; the new ctor kwarg exists
  and defaults OFF (plain ctor: no anchor-static state).

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_anchor_static.py

Single-threaded like the rest of the package test suite for
determinism.

"""

from __future__ import annotations

import dataclasses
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

_HERE = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import core  # noqa: E402  (scripts/core.py)
import behavior  # noqa: E402  (scripts/behavior.py)

DT = 0.1                # 10 Hz synthetic clock
WINDOW = 90.0           # sheep_static_rehold_window (v0.7 default)
RADIUS = 1.0            # sheep_static_rehold_radius (v0.7 default)

# ---------------------------------------------------------------------------
# Scene builders (WORLD frame; z = height above the flat ground at z = 0)
# ---------------------------------------------------------------------------

def box_world(wx: float, wy: float, x_span: float,
              y_span: float) -> np.ndarray:
    """A solid reconstruction of a measured cluster fragment, in world
    coords, centred at (wx, wy).  3 height layers (0.62/0.72/0.82) on
    a 0.05 x 0.075 m grid (the part of a standing body inside the
    cluster height window [0.55, 0.90]), so the synthetic cluster
    reproduces the measured bounding-box spans to one grid step
    (cx/cy = box centre)."""
    xs = np.arange(wx - x_span / 2.0, wx + x_span / 2.0 + 1e-9, 0.05)
    ys = np.arange(wy - y_span / 2.0, wy + y_span / 2.0 + 1e-9, 0.075)
    sx, sy = np.meshgrid(xs, ys, indexing="ij")
    pts = []
    for z in (0.62, 0.72, 0.82):
        pts.append(np.column_stack(
            (sx.ravel(), sy.ravel(), np.full(sx.size, z))))
    return np.concatenate(pts)


def ground_world(pose, x_max=9.0, y_max=7.0, step=0.4) -> np.ndarray:
    """Flat ground grid around the robot's current world position."""
    xs = np.arange(pose[0] - x_max, pose[0] + x_max + 1e-9, step)
    ys = np.arange(pose[1] - y_max, pose[1] + y_max + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(),
                            np.zeros_like(gx.ravel())))


def world_to_sensor(world: np.ndarray, pose, mount) -> np.ndarray:
    """World-frame points -> sensor frame (inverse of the mount
    transform; the exact inverse of perception.transform_lidar_points,
    so a static box's reconstructed world points are numerically
    identical frame to frame while the robot stays pinned)."""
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


def scene_a_no_box() -> np.ndarray:
    """Scene A minus the blocking box: the lane walls + the rear strip.

    The walls (x 0.6..3.2, y +-0.9/+-1.0, z 0.35/0.45) close the side
    gaps; the rear strip (x -0.45..-0.35, y +-0.2, z 0.35/0.45) zeroes
    the rear lidar clearance so every recovery reverse aborts
    immediately (the hold/reverse/spin cycle is the b55 creep source).
    """
    walls = []
    for z in (0.35, 0.45):
        for y in (0.9, -0.9, 1.0, -1.0):
            xs = np.arange(0.6, 3.2 + 1e-9, 0.2)
            walls.append(np.column_stack(
                (xs, np.full(xs.size, y), np.full(xs.size, z))))
    rear = []
    for z in (0.35, 0.45):
        ys = np.arange(-0.2, 0.2 + 1e-9, 0.05)
        xs = np.arange(-0.45, -0.35 + 1e-9, 0.05)
        rear.append(np.column_stack(
            (np.repeat(xs, ys.size), np.tile(ys, xs.size),
             np.full(xs.size * ys.size, z))))
    return np.vstack((np.concatenate(walls), np.concatenate(rear)))


def scene_a_statics() -> np.ndarray:
    """Scene A: the blocking box + the lane walls + the rear strip.

    The box (1.49, -0.35, 0.57, 1.16) pins the robot at the origin
    (planner corridor free <= ~1.0 m -> v 0..0.12); the walls and the
    rear strip are :func:`scene_a_no_box`.
    """
    return np.vstack((scene_a_no_box(),
                      box_world(1.49, -0.35, 0.57, 1.16)))


SCENE_A_NO_BOX = scene_a_no_box()
SCENE_A = scene_a_statics()
# S5b twin B: 1.17 m from the Scene A spot (outside the 1.0 m radius:
# a DIFFERENT world spot, the g94 cross-spot transition).
TWIN_B = box_world(1.285, 0.8, 0.57, 1.16)


# ---------------------------------------------------------------------------
# Driver (fresh controller, 10 Hz, pose integrated from the ISSUED
# command; clouds built in world coords, closed loop)
# ---------------------------------------------------------------------------

def make_ctrl(switches: dict | None):
    """The RED bridge: a plain legacy constructor when NO switches are
    asked for (the S0/S1 OFF reference), otherwise the full v0.7
    candidate stack is passed through and a missing constructor switch
    (the ``sheep_anchor_static_enable`` kwarg on the base) is a
    TypeError -> AssertionError bridge (the run_16 / timeout-stagger
    test convention)."""
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.sheep_min_path = 0.0        # no early-exit path gate
    if not switches:
        return mount, params, core.ControllerCore(mount, params)
    try:
        ctrl = core.ControllerCore(mount, params, **switches)
    except TypeError:
        raise AssertionError(
            "constructor switch(es) missing -- the v0.7 sheep stack "
            "and the sheep_anchor_static_enable kwarg must be "
            "constructor-only (RED on the base, GREEN after the fix)")
    return mount, params, ctrl


def run_anchor_scene(n_frames: int,
                      switches: dict | None = None,
                      statics_fn=None,
                      whitebox_seed=None,
                      seed_moving: bool = True) -> tuple:
    """Run a fresh ControllerCore at 10 Hz over ``n_frames``.

    ``switches`` = the v0.7 candidate constructor switches (None = the
    PLAIN legacy constructor, also what generated
    anchor_static_off_reference.json).  ``statics_fn(i, t, pose)``
    returns the frame's WORLD-frame statics (default: Scene A).
    ``whitebox_seed(ctrl)`` seeds/keeps the white-box state before the
    first frame AND after every process() (S3/S4/S9 state, the S4
    forced moving flag).  ``seed_moving`` is the deterministic b55
    identity-failure stand-in: after every frame with
    ``_sheep_streak == 1`` and an active re-hold anchor, force
    ``_sheep_static_obs_moving = True`` (the identity test flickers
    exactly like it does in the measured b55 creep; the flag is only
    ever READ by the gate and never cleared while the trigger cluster
    is identical and present, so the seed persists into the streak-2
    gate consult).
    """
    mount, params, ctrl = make_ctrl(switches)
    statics_fn = statics_fn if statics_fn is not None \
        else lambda i, t, pose: SCENE_A
    if whitebox_seed is not None:
        whitebox_seed(ctrl)
    pose = np.zeros(3)
    path_distance = 0.0
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((
            ground_world(pose),
            statics_fn(i, t, pose),
        ))
        xyz = world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        if whitebox_seed is not None:
            whitebox_seed(ctrl)
        if (seed_moving and getattr(ctrl, "_sheep_streak", 0) == 1
                and getattr(ctrl, "_sheep_static_anchor", None)
                is not None):
            ctrl._sheep_static_obs_moving = True
        records.append({
            "i": i, "t": t,
            "v": float(v), "w": float(w),
            "dbg": dict(ctrl.last_debug),
            "pose": pose.copy(),
            "rb": ctrl._rb_streak,
            "cnt": getattr(ctrl, "_anchor_static_count", None),
            "apos": getattr(ctrl, "_anchor_static_pos", None),
        })
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        path_distance += abs(v) * DT
    return records, ctrl


# ---------------------------------------------------------------------------
# Switch sets (the v0.7 default-ON sheep stack, per switch)
# ---------------------------------------------------------------------------

SW_V07 = dict(
    hold_short_enable=True,
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_static_rehold_window=WINDOW,
    sheep_static_rehold_radius=RADIUS,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
)
# S2 / S3 / S4 / S9: the full v0.7 set.
# S5 (FPR crossing): edge confirm OFF -- the crossing body exits the
# trigger band before the edge-confirm extra frame can delay the latch,
# and edge confirm is orthogonal to the anchor-static gate.
SW_S5 = dict(SW_V07, sheep_edge_confirm_enable=False)
# S5b (two-phase cross-spot): timeout decay OFF (full 15 s waits keep
# the episode arithmetic clean).
SW_S5B = dict(SW_V07, sheep_timeout_decay_enable=False)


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


def shd_center(recs, t: float):
    """The shd cluster centre (cx, cy) of the frame at time t (None if
    absent or no shd)."""
    for r in recs:
        if abs(r["t"] - t) < 1e-9:
            m = _SHD.match(r["dbg"].get("shd", "") or "")
            if m:
                return (float(m.group(4)), float(m.group(5)))
    return None


def first_rhold_run_len(recs) -> int:
    """Length (frames) of the first contiguous rhold=1 run (0 = none)."""
    n = 0
    for r in recs:
        if int(r["dbg"].get("rhold", 0)) == 1:
            n += 1
        elif n:
            return n
    return n


def yaw_sweep(recs) -> float:
    """Cumulative |dyaw| over the run (the spin-bound metric)."""
    sweep = 0.0
    prev = None
    for r in recs:
        yaw = float(r["pose"][2])
        if prev is not None:
            sweep += abs(yaw - prev)
        prev = yaw
    return sweep


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSheepAnchorStatic(unittest.TestCase):

    # S0: the base pathology (plain constructor, the bug the fix removes).
    # GREEN on the base AND after the fix (the OFF path is bit-identical).
    def test_s0_base_pathology_plain_ctor(self):
        recs, ctrl = run_anchor_scene(1000, switches=None)
        eps = wait_episodes(recs)
        full = [e for e in eps if e[1] - e[0] >= 14.5]
        # >= 4 FULL 15.0 s timeout holds (the run_16 / b55 pathology):
        # the static box is held at the same world spot over and over.
        self.assertGreaterEqual(len(full), 4,
            "S0: the base pathology must loop FULL 15 s timeout holds "
            "on the same cluster; got %r" % (eps,))
        for e in full:
            self.assertLessEqual(e[1] - e[0], 15.5,
                "S0: a full hold runs to the 15 s limit; got %.2f s"
                % (e[1] - e[0]))
        # Cadence: 8 s trigger cooldown between the holds.
        starts = [e[0] for e in full]
        for a, b in zip(starts, starts[1:]):
            self.assertGreaterEqual(b - a, 7.9,
                "S0: the loop period is 15 s + 8 s cooldown; got %.2f s"
                % (b - a))
        # And the robot never escapes the block (the planner's free line
        # is what pins it: the fix must not be allowed to trade the loop
        # for an unproven escape).
        self.assertGreaterEqual(total_wait_s(recs), 60.0,
            "S0: >= 60 s of the 100 s capture is spent in waits; got "
            "%.1f s" % total_wait_s(recs))
        self.assertLess(recs[-1]["pose"][0], 0.5,
            "S0: the robot stays pinned at the block (pose x %.2f)"
            % recs[-1]["pose"][0])
        # The hold is the SCENE A cluster, not a scene artefact.
        c = shd_center(recs, full[0][0])
        self.assertIsNotNone(c, "S0: the shd cluster summary is missing "
            "on the first wait frame")
        self.assertLess(math.hypot(c[0] - 1.49, c[1] + 0.35), 0.2,
            "S0: the held cluster is the Scene A box (cx, cy) %r" % (c,))

    # S1: the OFF path is bit-identical to the pinned base reference
    # (plain constructor, Scene A, 400 frames).  GREEN on the base AND
    # after the fix.
    def test_s1_off_reference_bit_identical(self):
        recs, ctrl = run_anchor_scene(400, switches=None)
        ref_path = _HERE / "anchor_static_off_reference.json"
        with open(ref_path) as fh:
            ref = json.load(fh)
        self.assertEqual(ref["n_frames"], len(recs))
        bad = []
        for got, want in zip(recs, ref["frames"]):
            same_vw = (abs(got["v"] - want["v"]) < 1e-9
                        and abs(got["w"] - want["w"]) < 1e-9)
            if same_vw and got["dbg"] == want["dbg"]:
                continue
            bad.append((want["i"], got["v"], want["v"], got["w"],
                        want["w"], got["dbg"], want["dbg"]))
            if len(bad) >= 3:
                break
        self.assertEqual(bad, [],
            "S1: the OFF path (plain ctor) drifted from the pinned "
            "base reference at frame %s -- the anchor-static switch "
            "must be bit-inert when OFF" % (
                bad[0][0] if bad else "?"))

    # S1b: the explicit all-OFF v0.7 constructor is frame-identical to
    # the plain constructor (in-process, 200 frames): the whole v0.7
    # switch stack + the new anchor-static switch write nothing when
    # OFF (no sparse key, no state, no command change).
    def test_s1b_explicit_all_off_plain_identity(self):
        recs_plain, _ = run_anchor_scene(200, switches=None)
        recs_off, _ = run_anchor_scene(
            200,
            switches=dict(
                hold_short_enable=False,
                sheep_prereg_enable=False,
                sheep_static_rehold_enable=False,
                sheep_edge_confirm_enable=False,
                sheep_timeout_decay_enable=False,
                sheep_anchor_static_enable=False,
            ))
        for got, want in zip(recs_off, recs_plain):
            self.assertAlmostEqual(got["v"], want["v"], delta=1e-9,
                msg="S1b: v differs at frame %d" % got["i"])
            self.assertAlmostEqual(got["w"], want["w"], delta=1e-9,
                msg="S1b: w differs at frame %d" % got["i"])
            self.assertEqual(got["dbg"], want["dbg"],
                "S1b: the debug dict differs at frame %d (the OFF path "
                "must not add or drop keys)" % got["i"])

    # S2: the b55 failure reproduced on Scene A with the v0.7 switch
    # set (no decay stagger needed -- the halved limit arms on the
    # first timeout either way).  OFF (the b55 identity flicker
    # stand-in forced): the gate defers to the moving flag on every
    # consult and the waits loop (6 waits, ~52 s shw: one full 15 s
    # plus five halved 7.5 s).  ON: after the second same-spot
    # timeout (the 23.2-30.6 s wait) the anchor-static count is 2 and
    # every later same-spot latch is suppressed regardless of the
    # moving flag -- exactly 2 waits (full 15 s + halved 7.5 s), no
    # shw after wait 2 + 1 s, the robot never re-stops for the object.
    def test_s2_scene_reproduction_off_on(self):
        sw_off = dict(SW_V07, sheep_anchor_static_enable=False)
        sw_on = dict(SW_V07, sheep_anchor_static_enable=True)

        recs_off, _ = run_anchor_scene(1000, switches=sw_off)
        eps_off = wait_episodes(recs_off)
        # OFF: the pathology loops -- >= 4 waits (measured: 6), >= 40 s.
        self.assertGreaterEqual(len(eps_off), 4,
            "S2 OFF: the identity flicker must let the waits loop "
            "(>= 4 episodes); got %r" % (eps_off,))
        self.assertGreaterEqual(total_wait_s(recs_off), 40.0,
            "S2 OFF: >= 40 s of shw; got %.1f s"
            % total_wait_s(recs_off))

        recs, ctrl = run_anchor_scene(1000, switches=sw_on)
        eps = wait_episodes(recs)
        # ON: exactly TWO waits (the first full 15 s + the halved one).
        self.assertEqual(len(eps), 2,
            "S2 ON: exactly two waits (15 s + the halved staggered "
            "one); every later same-spot latch is suppressed; got %r"
            % (eps,))
        self.assertGreaterEqual(eps[0][1] - eps[0][0], 14.5,
            "S2 ON: wait 1 runs to the FULL 15 s limit; got %.2f s"
            % (eps[0][1] - eps[0][0]))
        self.assertLessEqual(eps[0][1] - eps[0][0], 15.5)
        self.assertGreaterEqual(eps[1][1] - eps[1][0], 7.0,
            "S2 ON: wait 2 runs to the halved 7.5 s limit; got %.2f s"
            % (eps[1][1] - eps[1][0]))
        self.assertLessEqual(eps[1][1] - eps[1][0], 7.9)
        self.assertLessEqual(total_wait_s(recs), 23.5,
            "S2 ON: total shw <= 23.5 s (15 + 7.5); got %.1f s"
            % total_wait_s(recs))
        # No re-stop after wait 2 (the object never holds the robot
        # again).
        after = [r for r in recs if r["t"] > eps[1][1] + 1.0
                 and int(r["dbg"].get("shw", 0)) == 1]
        self.assertEqual(after, [],
            "S2 ON: no shw frame may follow wait 2 + 1 s; first at "
            "t=%.1f" % (after[0]["t"] if after else float("nan")))
        # Suppression evidence (ON-only sparse key): the gate must
        # visibly eat the same-spot re-latches.
        n_suppress = sum(1 for r in recs
                        if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(n_suppress, 10,
            "S2 ON: the gate must suppress the same-spot re-latches "
            "(shsx frames); got %d" % n_suppress)
        # The 1 -> 2 count transition wrote the one-shot shas.
        self.assertGreaterEqual(
            sum(1 for r in recs if int(r["dbg"].get("shas", 0)) == 1), 1,
            "S2 ON: the shas 1->2 transition token is missing")
        # The rb streak reaches 2 (the spin can arm across the waits)
        # but the spin stays BOUNDED: <= 9 esc frames, zero linear,
        # |w| <= the spin rate, total sweep <= 1.30 rad (the planner
        # gate cancels the spin after one frame; the robot stays
        # pinned, no escape drive-off).
        self.assertGreaterEqual(max(r["rb"] for r in recs), 2,
            "S2 ON: the escape streak must reach 2 (spin can arm)")
        esc = [r for r in recs if int(r["dbg"].get("esc", 0)) == 1]
        self.assertLessEqual(len(esc), 9,
            "S2 ON: the spin window stays bounded (planner-gated); "
            "got %d esc frames" % len(esc))
        for r in esc:
            self.assertEqual(r["v"], 0.0,
                "S2 ON: the spin issues zero linear; got v=%.2f at t=%.1f"
                % (r["v"], r["t"]))
            self.assertLessEqual(abs(r["w"]), 1.6 + 1e-9,
                "S2 ON: the spin rate is bounded by escape_spin_rate; "
                "got w=%.2f" % r["w"])
        self.assertLessEqual(yaw_sweep(recs), 1.30,
            "S2 ON: the total yaw sweep stays <= 1.30 rad (the spin is "
            "cancelled by the planner gate); got %.2f rad"
            % yaw_sweep(recs))
        # The robot stays pinned (no escape drive-off in this fixture).
        self.assertLess(abs(recs[-1]["pose"][0]), 1.0,
            "S2 ON: the robot stays pinned at the block (pose x %.2f)"
            % recs[-1]["pose"][0])

    # S3: (b) a wait latched at a CONFIRMED anchor spot keeps the
    # _rb_streak across its SHEEP_WAIT frames (the legacy reset at
    # behaviour line 1552 is skipped while wait_confirmed).  White-box
    # seed: an active 15 s wait (start 0.0, eff limit 15.0 -- no
    # release inside the 30-frame run), the seeded streak 2, the
    # confirmed-spot state (pos at the Scene A box, count 2,
    # wait_confirmed True).  ON: the streak climbs 3, 4, 5, ... and
    # never resets; OFF: the SHEEP_WAIT frame resets it to 0 every
    # cycle (streak stays 0 or 1).
    def test_s3_rb_streak_across_confirmed_wait(self):
        def make_seed():
            armed = {"v": False}

            def seed(c):
                if not armed["v"]:
                    # Once: an active 15 s wait (start 0.0, eff limit
                    # 15.0 -- no release inside the 30-frame run), the
                    # seeded streak 2, the confirmed-spot state (pos at
                    # the Scene A box, count 2, wait_confirmed True).
                    armed["v"] = True
                    c._sheep_waiting = True
                    c._sheep_wait_start = 0.0
                    c._sheep_wait_timeout_eff = 15.0
                    c._rb_streak = 2
                    c._anchor_static_pos = (1.49, -0.35, 0.0)
                    c._anchor_static_count = 2
                    c._anchor_static_wait_confirmed = True
                else:
                    # Model the recovery-flow increment these wait
                    # frames own: while SHEEP_WAIT claims the frame
                    # (first-owner rule) nothing else touches
                    # _rb_streak -- the wait branch keeps it (ON,
                    # confirmed) or resets it (OFF), and the increment
                    # the recovery flow would have made is modelled
                    # once per frame here.  The record is captured
                    # after this hook, so the seed effect is what the
                    # assertions read.
                    c._rb_streak = c._rb_streak + 1
            return seed

        n_frames = 30
        for enable in (False, True):
            recs, _ = run_anchor_scene(
                n_frames,
                switches=dict(SW_V07,
                              sheep_anchor_static_enable=enable),
                whitebox_seed=make_seed())
            self.assertTrue(all(int(r["dbg"].get("shw", 0)) == 1
                                 for r in recs),
                "S3: the seeded 15 s wait must stay active for all "
                "%d frames (enable=%s)" % (n_frames, enable))
            if enable:
                self.assertGreaterEqual(min(r["rb"] for r in recs), 3,
                    "S3 ON: the streak must survive the SHEEP_WAIT "
                    "frames (confirmed spot); got min %d"
                    % min(r["rb"] for r in recs))
                self.assertGreaterEqual(max(r["rb"] for r in recs),
                                        n_frames,
                    "S3 ON: the streak climbs across the wait (no "
                    "reset); got max %d" % max(r["rb"] for r in recs))
            else:
                self.assertTrue(all(r["rb"] in (0, 1) for r in recs),
                    "S3 OFF: the legacy reset zeroes the streak on "
                    "every SHEEP_WAIT frame; got %r"
                    % ([r["rb"] for r in recs][:10],))

    # S4: (a) the gate consult.  A seeded same-spot trigger (Scene A
    # box = the anchor spot) with the moving flag forced on every frame
    # (the b55 identity-failure stand-in, via whitebox_seed): ON -- the
    # confirmed spot (count 2, anchor at the box, fresh window)
    # suppresses EVERY latch regardless of the moving flag (0 shw, shsx
    # frames); OFF (re-hold ON, anchor-static OFF) -- the moving flag
    # defers the gate and the full 15 s wait latches (shw >= 100 of the
    # 120 frames, 0 shsx).
    def test_s4_gate_defer_vs_confirmed(self):
        def seed(c):
            c._sheep_static_anchor = (1.49, -0.35, 5.0)
            c._anchor_static_pos = (1.49, -0.35, 0.0)
            c._anchor_static_count = 2
            c._sheep_static_obs_moving = True

        for enable in (False, True):
            recs, _ = run_anchor_scene(
                120,
                switches=dict(SW_V07,
                              sheep_anchor_static_enable=enable),
                whitebox_seed=seed,
                seed_moving=False)   # the seed forces the flag itself
            n_shw = sum(1 for r in recs if int(r["dbg"].get("shw", 0)) == 1)
            n_shsx = sum(1 for r in recs
                         if int(r["dbg"].get("shsx", 0)) == 1)
            if enable:
                self.assertEqual(n_shw, 0,
                    "S4 ON: the confirmed spot must suppress every "
                    "same-spot latch even with the moving flag forced; "
                    "got %d shw frames" % n_shw)
                self.assertGreaterEqual(n_shsx, 20,
                    "S4 ON: the gate must visibly suppress the "
                    "re-latches (shsx on ~every second frame of the "
                    "12 s continuous attempt); got %d" % n_shsx)
            else:
                self.assertGreaterEqual(n_shw, 100,
                    "S4 OFF: the moving flag defers the gate and the "
                    "full 15 s wait latches; got %d shw frames" % n_shw)
                self.assertEqual(n_shsx, 0,
                    "S4 OFF: the gate must never consult the confirmed "
                    "spot (no shsx); got %d" % n_shsx)

    # S5: FPR -- a TRUE crossing (the run07 body shape, +y 0.45 m/s)
    # must never be touched by the anchor-static gate: exactly one
    # SHORT wait (non-timeout release -> no anchor is ever registered,
    # count stays 0), zero shsx in BOTH halves, and OFF/ON
    # frame-identical.  Edge confirm is OFF in this subset: with it ON
    # the crossing body leaves the trigger band before the extra
    # confirm frame and no half latches at all (a vacuous FPR).
    def test_s5_true_crossing_not_suppressed(self):
        def crossing(i, t, pose):
            return box_world(4.0, -1.5 + 0.45 * t, 0.28, 1.16)

        halves = {}
        for enable in (False, True):
            recs, ctrl = run_anchor_scene(
                1000,
                switches=dict(SW_S5,
                              sheep_anchor_static_enable=enable),
                statics_fn=crossing)
            halves[enable] = (recs, ctrl)
            eps = wait_episodes(recs)
            self.assertEqual(len(eps), 1,
                "S5 (enable=%s): exactly ONE wait for the true "
                "crossing; got %r" % (enable, eps))
            start, end, _shsw = eps[0]
            self.assertGreaterEqual(start, 0.7,
                "S5: the latch is on the crossing frame; got %.2f"
                % start)
            self.assertLessEqual(start, 1.2)
            self.assertGreaterEqual(end - start, 4.0,
                "S5: the wait is the short non-timeout release; got "
                "%.2f s" % (end - start))
            self.assertLess(end - start, 9.0)
            self.assertEqual(
                max(int(r["dbg"].get("shsw", 0)) for r in recs), 1,
                "S5: exactly one noticed wait (shsw counter)")
            self.assertEqual(
                sum(1 for r in recs
                    if int(r["dbg"].get("shsx", 0)) == 1), 0,
                "S5 (enable=%s): the anchor-static gate must never "
                "touch a true crossing" % enable)
            self.assertGreaterEqual(max(r["v"] for r in recs), 2.9,
                "S5: the robot keeps driving (max v %.2f)"
                % max(r["v"] for r in recs))
            self.assertGreaterEqual(recs[-1]["pose"][0], 270.0,
                "S5: the robot escapes the crossing (final x %.1f)"
                % recs[-1]["pose"][0])
        recs_on, ctrl_on = halves[True]
        self.assertEqual(ctrl_on._anchor_static_count, 0,
            "S5: a non-timeout release anchors no spot (count stays 0)")
        recs_off, _ = halves[False]
        for got, want in zip(recs_on, recs_off):
            self.assertAlmostEqual(got["v"], want["v"], delta=1e-9,
                msg="S5: OFF/ON must be frame-identical (v at %d)"
                % got["i"])
            self.assertAlmostEqual(got["w"], want["w"], delta=1e-9,
                msg="S5: OFF/ON must be frame-identical (w at %d)"
                % got["i"])
            self.assertEqual(got["dbg"], want["dbg"],
                "S5: OFF/ON must be frame-identical (dbg at %d)"
                % got["i"])

    # S5b: g94 stand-in -- the cross-spot transition.  Two phases:
    # Scene A (box A) until t=45.0, then box A removed and TWIN_B
    # added 1.17 m away (outside the 1.0 m radius: a DIFFERENT world
    # spot).  The switch is after A2's release (38.1 s) so the robot
    # times out twice at box A first.  Timeline (decay OFF, full 15 s
    # waits): A1 0.1-15.0, A2 23.2-38.1 (at A), B1 46.3-61.2, B2
    # 69.5-84.4 (at B).  The count must NOT accumulate across spots:
    # B1 latches although the count at A is already 2 (no false
    # suppression -- the trigger is outside A's radius), the spot
    # resets to B with count 1, and the FIRST same-spot re-latch at B
    # (B3, ~92.6 s) is suppressed only once B's own count reached 2
    # (shsx after ~90 s, none before).  Count probes read 2 at A
    # (t 40) and 1 at B (t 65), final 2 at B.  OFF (moving flag
    # forced) latches every wait (>= 4, measured 5: B5 clipped at the
    # 100 s end) and never suppresses.
    def test_s5b_cross_spot_count_reset(self):
        def s5b_statics(i, t, pose):
            if t < 45.0:
                return SCENE_A
            return np.vstack((SCENE_A_NO_BOX, TWIN_B))

        def probe_at(recs, t):
            for r in recs:
                if abs(r["t"] - t) < 1e-9:
                    return r
            self.fail("S5b: no record at t=%.1f" % t)

        halves = {}
        for enable in (False, True):
            recs, ctrl = run_anchor_scene(
                1000,
                switches=dict(SW_S5B,
                              sheep_anchor_static_enable=enable),
                statics_fn=s5b_statics)
            halves[enable] = (recs, ctrl)
            eps = wait_episodes(recs)
            if enable:
                self.assertEqual(len(eps), 4,
                    "S5b ON: exactly four FULL waits (A1, A2, B1, B2); "
                    "the B3 same-spot re-latch is suppressed; got %r"
                    % (eps,))
                for e in eps:
                    self.assertGreaterEqual(e[1] - e[0], 14.5,
                        "S5b ON: every wait runs to the FULL 15 s "
                        "limit (decay OFF); got %.2f s"
                        % (e[1] - e[0]))
                    self.assertLessEqual(e[1] - e[0], 15.5)
                early_shsx = sum(1 for r in recs if r["t"] < 90.0
                                 and int(r["dbg"].get("shsx", 0)) == 1)
                self.assertEqual(early_shsx, 0,
                    "S5b ON: no same-spot re-latch exists before the "
                    "B3 attempt (~92.6 s) -- the count resets across "
                    "spots; got %d early shsx" % early_shsx)
                late_shsx = sum(1 for r in recs if r["t"] >= 90.0
                                and int(r["dbg"].get("shsx", 0)) == 1)
                self.assertGreaterEqual(late_shsx, 1,
                    "S5b ON: the FIRST same-spot re-latch at B must "
                    "be suppressed once B's own count reached 2")
                self.assertGreaterEqual(
                    sum(1 for r in recs
                        if int(r["dbg"].get("shas", 0)) == 1), 1,
                    "S5b ON: the shas 1->2 token (A and B)")
                after = [r for r in recs if r["t"] > eps[3][1] + 1.0
                         and int(r["dbg"].get("shw", 0)) == 1]
                self.assertEqual(after, [],
                    "S5b ON: no shw after B2 + 1 s; first at t=%.1f"
                    % (after[0]["t"] if after else float("nan")))
                # The count probes: 2 at A, then the cross-spot reset
                # to 1 at B, then 2 at B after B2's own timeout.
                r40 = probe_at(recs, 40.0)
                self.assertEqual(r40["cnt"], 2,
                    "S5b ON: the count at A is 2 after A2; got %r"
                    % (r40["cnt"],))
                self.assertLess(math.hypot(r40["apos"][0] - 1.49,
                                           r40["apos"][1] + 0.35), 0.05,
                    "S5b ON: the registered spot at t 40 is A; got %r"
                    % (r40["apos"],))
                r65 = probe_at(recs, 65.0)
                self.assertEqual(r65["cnt"], 1,
                    "S5b ON: the cross-spot transition resets the "
                    "count to 1 at B; got %r" % (r65["cnt"],))
                # 0.3 m: the registered spot is the OBSERVED blocking
                # cluster centre (the box face toward the robot), not
                # the box centre -- the offset is ~0.17 m for box B;
                # A is 1.17 m away, so 0.3 m still identifies the spot.
                self.assertLess(math.hypot(r65["apos"][0] - 1.285,
                                           r65["apos"][1] - 0.8), 0.3,
                    "S5b ON: the registered spot at t 65 is B; got %r"
                    % (r65["apos"],))
                rf = recs[-1]
                self.assertEqual(rf["cnt"], 2,
                    "S5b ON: B's own count reached 2 after B2; got %r"
                    % (rf["cnt"],))
                self.assertLess(math.hypot(rf["apos"][0] - 1.285,
                                           rf["apos"][1] - 0.8), 0.3)
            else:
                self.assertGreaterEqual(len(eps), 4,
                    "S5b OFF: the moving flag defers the gate on "
                    "every consult -- all waits latch (>= 4); got %r"
                    % (eps,))
                self.assertLessEqual(len(eps), 6)
                self.assertEqual(
                    sum(1 for r in recs
                        if int(r["dbg"].get("shsx", 0)) == 1), 0,
                    "S5b OFF: no suppression (the gate defers to "
                    "the moving flag)")

    # S6: the spin guard SCOPE unit (B1-v2).  The anchor-static spin
    # guard applies ONLY in confirmed timeout-anchor context: the switch
    # is ON and >= 2 sheep-wait timeouts are registered at the same
    # fresh spot (``_anchor_static_confirmed``) and the robot pose is
    # within the re-hold radius of that spot (``_anchor_static_at_spot``)
    # -- together the five required sub-conditions.  In that context a
    # tight sector (min(L, R) < 0.7 m) blocks the spin (streak back to
    # 0, one-shot shag + cumulative shagc, no escape window) and the
    # caller's legacy zero-command + recovery cooldown stays in effect
    # (fail-open).  Every UNCONFIRMED variant (count < 2, stale
    # registration, pose off the spot, no pose) and the switch-OFF
    # controller behave EXACTLY like OFF: the base spins in the tight
    # sector, the (already incremented) streak is kept, and no shag /
    # shagc is written.  Open sectors always pass.
    def test_s6_spin_guard_scoped_to_confirmed_anchor(self):
        now = 10.0
        obs_tight = np.array([[0.4, 0.45, 0.5]])   # left 0.6021, right 12.0
        obs_open = np.empty((0, 3))
        p = core.ControllerParams()
        spot = (1.49, -0.35)

        def start(c, obs, pose_xy):
            try:
                return behavior._maybe_start_escape(
                    c, obs, now, p, pose_xy=pose_xy)
            except TypeError as exc:
                raise AssertionError(
                    "S6: behavior._maybe_start_escape(c, obstacles, "
                    "now, p, *, pose_xy=None) is missing on the base "
                    "(RED bridge)") from exc

        no_pose = object()

        def seed_ctx(c, count=2, stale=False, pose=no_pose):
            """The confirmed-anchor context (anchor ON controller):
            a registration at ``spot`` -- fresh (1 s old) unless
            ``stale`` -- with ``count`` timeouts, and the matching
            re-hold anchor; returns the pose to pass (inside the
            radius by default; an explicit ``pose=None`` passes
            through as no pose)."""
            pos_t = (now - c._sheep_static_window - 1.0) if stale \
                else now - 1.0
            c._anchor_static_pos = (spot[0], spot[1], pos_t)
            c._anchor_static_count = count
            c._sheep_static_anchor = (spot[0], spot[1], now - 1.0)
            if pose is no_pose:
                pose = (spot[0] + 0.1, spot[1] + 0.1)
            return pose

        def fresh(on):
            _, _, c = make_ctrl({"sheep_anchor_static_enable": True}
                                if on else None)
            c._rb_streak = 2
            c.last_debug = {}
            return c

        def assert_spin(c, label):
            self.assertTrue(
                started, "%s: the unconfirmed/OFF context must allow "
                "the spin in the tight sector (no confirmed anchor -> "
                "no guard)" % label)
            self.assertAlmostEqual(abs(c._escape_omega),
                                   p.escape_spin_rate, places=6,
                msg="%s: the spin must be the OFF spin" % label)
            self.assertEqual(c._escape_until, now + p.escape_spin_time,
                msg="%s: the OFF escape window must open" % label)
            self.assertEqual(c._rb_streak, 3,
                "%s: the streak (2 + 1) must be KEPT (no guard "
                "reset); got %r" % (label, c._rb_streak,))
            self.assertNotIn("shag", c.last_debug,
                msg="%s: no shag token without a confirmed anchor"
                % label)
            self.assertNotIn("shagc", c.last_debug,
                msg="%s: no shagc token without a shag event" % label)

        # (a) CONFIRMED anchor (count 2, fresh pos, pose at the spot)
        # -> the guard blocks the tight-sector spin.
        c = fresh(True)
        pose_at = seed_ctx(c)
        started = start(c, obs_tight, pose_at)
        self.assertFalse(started,
            "S6a: a confirmed anchor (count >= 2, fresh registration, "
            "pose at the spot) must block the spin in the tight "
            "sector")
        self.assertEqual(c._rb_streak, 0,
            "S6a: the guard resets the streak (fail-open to the "
            "legacy abort + cooldown); got %r" % (c._rb_streak,))
        self.assertEqual(int(c.last_debug.get("shag", 0)), 1,
            "S6a: the one-shot shag guard token is missing")
        self.assertIsNone(c._escape_until,
            "S6a: the guard must not open an escape window")
        self.assertEqual(int(c.last_debug.get("shagc", 0)), 1,
            "S6a: shagc is the cumulative shag counter (B1-v2 "
            "telemetry, ON-only)")
        self.assertEqual(c._shag_count, 1,
            "S6a: the _shag_count state must count the event")

        # (b) CONFIRMED anchor + OPEN sectors: the guard is about the
        # spin's sweep clearance only -- an open sector passes.
        c = fresh(True)
        pose_at = seed_ctx(c)
        started = start(c, obs_open, pose_at)
        self.assertTrue(started,
            "S6b: open sectors must allow the spin even at a "
            "confirmed anchor")
        self.assertAlmostEqual(abs(c._escape_omega), p.escape_spin_rate,
                               places=6)
        self.assertEqual(c._escape_until, now + p.escape_spin_time)
        self.assertNotIn("shag", c.last_debug)

        # (c) UNCONFIRMED variants: exactly OFF behaviour (spin,
        # streak kept, no shag / shagc).
        for label, mutate in (
                ("count=1",
                 lambda c: seed_ctx(c, count=1)),
                ("stale registration",
                 lambda c: seed_ctx(c, stale=True)),
                ("pose off the spot",
                 lambda c: seed_ctx(
                     c, pose=(spot[0] + 1.5, spot[1]))),
                ("no pose",
                 lambda c: seed_ctx(c, pose=None)),
        ):
            c = fresh(True)
            pose_xy = mutate(c)
            started = start(c, obs_tight, pose_xy)
            assert_spin(c, label)

        # (d) switch OFF: the base spins in the tight sector even with
        # a fully seeded confirmed context (the guard never reads it).
        c = fresh(False)
        pose_at = seed_ctx(c)
        started = start(c, obs_tight, pose_at)
        assert_spin(c, "switch OFF")

    # S7: the _anchor_static_register_timeout helper: fresh spot ->
    # (anchor.xy, now)/1; same spot -> count 1 -> 2 (+ one-shot shas);
    # cross spot -> reset to the new (anchor.xy, now)/1; stale window
    # (older than the re-hold window) -> fresh-spot reset; anchor None
    # -> no-op.  Direct helper calls (no process loop).
    def test_s7_register_timeout_transitions(self):
        def reg(c, now):
            try:
                behavior._anchor_static_register_timeout(c, now)
            except AttributeError as exc:
                raise AssertionError(
                    "S7: behavior._anchor_static_register_timeout is "
                    "missing on the base (RED bridge)") from exc

        _, _, c = make_ctrl({"sheep_anchor_static_enable": True})
        self.assertEqual(c._sheep_static_radius, RADIUS)
        self.assertEqual(c._sheep_static_window, WINDOW)

        # 1. fresh spot: no registered spot yet -> (anchor.xy, now), 1.
        c._sheep_static_anchor = (1.49, -0.35, 10.0)
        c._anchor_static_pos = None
        c._anchor_static_count = 0
        c.last_debug = {}
        reg(c, 15.0)
        self.assertIsNotNone(c._anchor_static_pos,
            "S7: the fresh timeout must register the spot")
        self.assertLess(math.hypot(c._anchor_static_pos[0] - 1.49,
                                   c._anchor_static_pos[1] + 0.35),
                        1e-9)
        self.assertEqual(c._anchor_static_pos[2], 15.0)
        self.assertEqual(c._anchor_static_count, 1)
        self.assertNotIn("shas", c.last_debug)

        # 2. same spot: count 1 -> 2, one-shot shas.
        c._sheep_static_anchor = (1.49, -0.35, 34.9)
        c.last_debug = {}
        reg(c, 34.9)
        self.assertEqual(c._anchor_static_count, 2,
            "S7: the same-spot second timeout counts to 2")
        self.assertEqual(int(c.last_debug.get("shas", 0)), 1,
            "S7: the 1 -> 2 transition writes the one-shot shas")
        self.assertEqual(c._shas_count, 1,
            "S7: the 1 -> 2 transition counts the shas once (B1-v2 "
            "cumulative telemetry)")
        self.assertEqual(int(c.last_debug.get("shasc", 0)), 1,
            "S7: shasc is the cumulative shas counter, written with "
            "the one-shot shas")

        # 3. cross spot: the spot moves -> reset to (anchor.xy, now), 1.
        c._sheep_static_anchor = (1.285, 0.8, 61.4)
        c.last_debug = {}
        reg(c, 61.4)
        self.assertLess(math.hypot(c._anchor_static_pos[0] - 1.285,
                                   c._anchor_static_pos[1] - 0.8), 1e-9,
            "S7: the cross-spot timeout re-registers the new spot")
        self.assertEqual(c._anchor_static_pos[2], 61.4)
        self.assertEqual(c._anchor_static_count, 1,
            "S7: the cross-spot transition resets the count to 1 "
            "(no accumulation across spots)")
        self.assertNotIn("shas", c.last_debug)

        # 4. stale window: the registered spot is older than the
        #    re-hold window -> treated as a fresh spot (reset, 1).
        c._sheep_static_anchor = (1.49, -0.35, 199.9)
        c._anchor_static_pos = (1.49, -0.35, 100.0)
        c._anchor_static_count = 2
        c.last_debug = {}
        reg(c, 200.0)
        self.assertEqual(c._anchor_static_count, 1,
            "S7: a stale registered spot is not extended")
        self.assertEqual(c._anchor_static_pos[2], 200.0)
        self.assertNotIn("shas", c.last_debug)

        # 5. anchor None: no timeout anchor -> no-op.
        c._sheep_static_anchor = None
        c._anchor_static_pos = (1.0, 2.0, 3.0)
        c._anchor_static_count = 2
        c.last_debug = {}
        reg(c, 400.0)
        self.assertEqual(c._anchor_static_pos, (1.0, 2.0, 3.0),
            "S7: the anchor-None timeout is a no-op")
        self.assertEqual(c._anchor_static_count, 2)
        self.assertEqual(c._shas_count, 1,
            "S7: only the 1 -> 2 transition counted (cross-spot / "
            "stale / anchor-None timeouts do not accumulate)")

    # S8: reset() clears the registered spot state and the B1-v2
    # cumulative telemetry counters; the ctor-constant switch survives.
    def test_s8_reset_clears_state(self):
        mount = core.LidarMount()
        params = core.ControllerParams()
        plain = core.ControllerCore(mount, params)
        plain._anchor_static_pos = (1.0, 2.0, 3.0)
        plain._anchor_static_count = 2
        plain._anchor_static_wait_confirmed = True
        plain._shas_count = 3
        plain._shag_count = 2
        plain._eb_eg_count = 4
        plain._eb_arm_count = 1
        plain._eb_cancel_count = 5
        plain.reset()
        self.assertIsNone(plain._anchor_static_pos,
            "S8: reset() must clear the registered spot")
        self.assertEqual(plain._anchor_static_count, 0)
        self.assertFalse(plain._anchor_static_wait_confirmed)
        self.assertEqual(
            (plain._shas_count, plain._shag_count,
             plain._eb_eg_count, plain._eb_arm_count,
             plain._eb_cancel_count),
            (0, 0, 0, 0, 0),
            "S8: reset() must clear the cumulative telemetry "
            "counters (shasc / shagc / egc / ebac / ebcc)")
        _, _, on = make_ctrl({"sheep_anchor_static_enable": True})
        on._shas_count = 1
        on._shag_count = 1
        on.reset()
        self.assertIs(on._anchor_static_enable, True,
            "S8: the switch is ctor-constant (survives reset)")
        self.assertEqual((on._shas_count, on._shag_count), (0, 0))

    # S9: (c) hold selection.  Scene A, the wait LATCHES at 0.1 in both
    # halves (default confirm, full 15 s wait 0.1-15.0) and releases, so
    # the recovery flow is free to reach the hold selection (~17.1 s,
    # stuck 1.0 s after the first stop burst).  The seeded confirmed spot
    # (0,0) sits under the robot's pose (drift ~0.12 m < 1.0 m radius at
    # the hold).  OFF: the sheep suspicion (shc=1) keeps the suspicious
    # 9 s hold (first rhold run 55-65 frames of the 300-frame run, cut by
    # the second wait at ~23.2 s).  ON: the pose at the confirmed spot
    # takes the short 1.5 s hold (13-18 frames) despite shc=1.  (The
    # wait-never-latches variant -- confirm_frames out of reach -- is NOT
    # usable here: with the box pinning the corridor the planner's free
    # stays 1.0, v_law 0.1154 > recovery_zero_speed 0.08, so the stuck
    # detector never fires and there is no hold to select.)
    def test_s9_short_hold_at_confirmed_spot(self):
        def seed(c):
            c._anchor_static_pos = (0.0, 0.0, 0.0)
            c._anchor_static_count = 2

        for enable in (False, True):
            recs, _ = run_anchor_scene(
                300,
                switches=dict(SW_V07,
                              sheep_anchor_static_enable=enable),
                whitebox_seed=seed)
            length = first_rhold_run_len(recs)
            if enable:
                self.assertGreaterEqual(length, 13,
                    "S9 ON: the confirmed-spot hold is the SHORT "
                    "1.5 s hold (15 frames) regardless of suspicion; "
                    "got %d frames" % length)
                self.assertLessEqual(length, 18,
                    "S9 ON: the confirmed-spot hold must not be the "
                    "suspicious 9 s hold; got %d frames" % length)
            else:
                self.assertGreaterEqual(length, 55,
                    "S9 OFF: the suspicious 9 s hold is the base "
                    "behaviour; got %d frames" % length)
                self.assertLessEqual(length, 65,
                    "S9 OFF: the hold is interrupted by the second "
                    "wait at ~23.2 s; got %d frames" % length)

    # S10: the ControllerParams contract stays at 91 fields; the new
    # ctor kwarg exists, defaults OFF, and carries the fresh state.
    def test_s10_params_count_and_ctor_defaults(self):
        self.assertEqual(
            len(dataclasses.asdict(core.ControllerParams())), 91,
            "S10: the 91-field ControllerParams contract must stay "
            "pinned (the switch is ctor-only, not a param)")
        mount = core.LidarMount()
        params = core.ControllerParams()
        plain = core.ControllerCore(mount, params)
        self.assertTrue(hasattr(plain, "_anchor_static_enable"),
            "S10: the plain ctor must carry the (OFF) switch state")
        self.assertIs(plain._anchor_static_enable, False)
        self.assertIsNone(plain._anchor_static_pos)
        self.assertEqual(plain._anchor_static_count, 0)
        self.assertFalse(plain._anchor_static_wait_confirmed)
        on = core.ControllerCore(mount, params,
                                 sheep_anchor_static_enable=True)
        self.assertIs(on._anchor_static_enable, True,
            "S10: the ctor kwarg must switch the state ON")
        for c in (plain, on):
            self.assertEqual(
                (c._shas_count, c._shag_count,
                 c._eb_eg_count, c._eb_arm_count,
                 c._eb_cancel_count),
                (0, 0, 0, 0, 0),
                "S10: the B1-v2 cumulative telemetry counters must "
                "exist on EVERY ctor (ON and OFF) and default to 0 "
                "(zero counters write no key -> OFF stream "
                "bit-identical)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
