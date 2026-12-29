#!/usr/bin/env python3
"""run_16 pre-hold re-latch: a STATIC look-alike must not re-latch the
sheep wait in a ~15.6 s loop at one frozen pose (sheep package v0.7.1,
rest-object re-hold fix).

Provenance
----------
run_16 (1 Hz controller log ``logs/run_16_a1.log``): the robot sat at one
frozen odometry pose (22.88, 77.90, 1.57) for ~105 s; the lane-blocking
static look-alike cluster (n 35-38 at (2.31, -0.66) robot frame) kept
re-latching the sheep wait (shsw 2..8, one full 15.0 s wait plus a run of
halved 7.5 s re-latches, rec=0 once shsw reached 2).  v0.7.0's moving
detection for the static re-hold gate is a 1e-6 m WORLD-point identity
check between consecutive streak frames: any lidar/odometry point jitter
(shifts far above the float floor) flips it to
``_sheep_static_obs_moving=True`` and the suppression dies -- every
cooldown expiry re-latches the SAME spot (the run_16 loop).

Scene (closed 10 Hz loop, pose integrated from the ISSUED command,
clouds in world coordinates; recovery ON to keep the rhold/reverse/
re-creep cycle running like the real recording; all four measurement
switches ON, prereg + static re-hold + edge + timeout-decay
reset_path 20.0):

    A full-lane STATIC look-alike (0.57 x 1.16 m box, x = 1.49, lane
    centred, z 0.62/0.72/0.82, ~576 lidar points) present from the
    start, plus the run_16 lane walls and curb.  The box points are
    JITTERED every frame in the WORLD frame before the sensor
    transform: independent Gaussian sigma 1 cm per point per axis plus
    a 3 % point dropout, seeded by the frame index (deterministic).
    The sigma/dropout are calibrated on measured Gazebo lidar:
    stillstand frames 167-189 (robot pose perfectly
    frozen, 1.9 s apart) give pure sensor-noise nearest-neighbour
    distances p50 9.4 mm, p90 20.1 mm, p95 23.9 mm, p99 33.0 mm,
    p99.9 103 mm, max 275 mm; the 3 % dropout reproduces run_16's
    cluster count flicker (n 35-38, ~+/-3 %).  The jitter is the
    whole point: a deterministic box makes the 1e-6 identity hold
    (v0.7.0 suppresses, the robot parks forever); the jittered box is
    the run_16 pathology driver.

Expected v0.7.0 behaviour on this fixture (the RED, characterised and
pinned by test_01's switch-OFF leg): the identity breaks on every
jittered frame, ``shsx`` never fires, and the robot re-latches at the
SAME world pose every cooldown: one full 15.0 s wait, then a run of
halved 7.5 s waits at ~15.6 s cadence, all starts within centimetres
of the first (measured: 4 waits in 70 s, 37.1 s hold, max pairwise
wait-start distance 0.011 m, latch release+8.1 s each cycle, rhold and
reverse bursts 4 each).

Expected v0.7.1 behaviour (test_01's switch-ON leg, the fix): the
rest-object gate recognises the jittered box as the SAME stationary
object as the timed-out candidate (one-direction retained fraction
plus point-count ratio against the anchor-time reference point set:
eps 5 cm, >= 80 % of the current points within 5 cm of the reference
AND the current point count >= 50 % of the reference's -- a 1 cm
per-frame jitter keeps ~99 % of the visible points matched and the
x >= 1.2 m window approach clip costs at most ~42 % of the points
across the whole trigger window, measured minimum 0.583) and
suppresses the same-spot re-latch instead of re-latching it.  The
robot then works the look-alike with its recovery cycle unbroken
(measured: 6 reverse bursts and 4 blocked-hold attempts in 70 s) and
gets PAST it, keeping the rest of the run driving (measured final
pose (56.39, -34.40) along the track; the frozen spot is gone) while
the noticed counter stays at 1 (15.0 s total hold vs 37.1 s).

Counterproof (test_02, the MovingAnchor scene + rest switch ON): a
REAL moving sheep (run07/G1 shape 0.28 x 1.16 m, +y crossing at
0.045 m/s) appearing where the static look-alike timed out must NOT be
suppressed: at the first post-cooldown latch candidate the sheep sits
on the old box footprint (its points lie ON the reference grid, so
the retained fraction alone would pass at 0.938), but its point count
is only ~25 % of the reference's (the sheep covers half the box
grid) -> NOT the rest object -> the wait latches.  Exactly the three
holds of ``test_sheep_moving_anchor.py`` (h1 full + h2/h3 halved),
shsx = 0 frames, zero SAT contact, min geometric gap > 0.20 m, the
robot resumes and passes.

Static guard (test_03, the MovingAnchor STATIC scene + rest switch ON):
a PERSISTENT look-alike at the anchor spot still holds exactly ONCE
(the full 15.0 s timeout) and the same-spot re-latch is suppressed
(shsx >= 1) -- the rest gate must not let a stationary object re-latch
any more than the legacy identity gate did.

Assertions (no weakened thresholds, no xfail/skip, no GT/seed/track
access):
    R  OFF leg: >= 4 noticed waits, the first the FULL 15.0 s timeout,
       the rest the halved 7.5 s (7.0-7.9 s), each re-latch 7.8-9.0 s
       after the previous release (the ~15.6 s run_16 loop), total
       hold >= 35 s, waits 2..n start at the SAME world pose (pairwise
       <= 0.3 m), shsx = 0 frames (the identity suppression is dead on
       the jittered box), >= 3 full rhold and >= 3 full reverse bursts.
    G  ON leg: exactly ONE noticed wait (the 15.0 s timeout; no
       re-latch while the 90 s anchor is fresh), total hold 14.5-15.5 s
       (>= 20 s less than the OFF leg), shsx >= 50 frames (the
       suppression visibly owns every re-latch candidate), >= 6 full
       rhold and >= 6 rec bursts (the recovery cycle works the
       look-alike unbroken; the >= 6 rhold is the RESTORED original
       pre-registration -- it stays RED on this fixture (measured 4)
       as the registered escalation, never weakened), no shw frames
       after the first wait, SAT overlap of the static box over ALL
       frames = 0 and minimum geometric gap to the box > 0.20 m (the
       physical no-contact evidence on every frame), the robot gets
       PAST the look-alike and keeps driving (final pose x > 4 m is
       accepted only with that SAT/Gap proof -- no drive-through claim
       without physical evidence; the old final<=0.4 m "stays at the
       spot" expectation is dropped for good; the frozen spot is
       gone).
    C  moving sheep: three completed waits (h1 full, h2/h3 halved 7.2-
       7.7 s), h2/h3 respect the 8 s cooldown, shsx = 0, no SAT
       contact, min gap > 0.20 m, resume max v > 1.0, final x > sheep
       x + 1.
    D  persistent static look-alike: exactly ONE completed wait, the
       full 15.0 s, shsx >= 1, no second noticed wait.

Run (plain python3 + numpy, no ROS, no Gazebo):

    python3 test/test_sheep_prehold_relatch.py

Single-threaded like the rest of the package test suite for
determinism.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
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

import core  # noqa: E402
import test_sheep_timeout_decay as decay_mod  # noqa: E402
import test_sheep_static_rehold as rehold_mod  # noqa: E402
import test_sheep_moving_anchor as ma_mod  # noqa: E402
import test_sheep_halved_real_sheep as f1_mod  # noqa: E402

DT = rehold_mod.DT                    # 0.1 s synthetic clock
N_FRAMES = 700                         # 70 s capture (>= 60 s required)
LANE_HALF = 0.43                       # run_16 track width 0.86 m
NEG_INF = -1e9

# Lane-blocking box (same geometry as the MovingAnchor halt-1 look-alike):
# centred on the lane at x = 1.49, y-span 1.16 m closes the 0.86 m lane
# inside the cluster y-span gate (<= 1.35 m) and aspect gate (>= 1.55).
BOX_X, BOX_Y = 1.49, 0.0
BOX_XS, BOX_YS = 0.57, 1.16

# Measured-lidar jitter (see module docstring for the calibration):
# independent per-point per-frame Gaussian on all axes + dropout, applied
# in the WORLD frame before the sensor transform, seeded by frame index.
JIT_SIGMA = 0.01
JIT_PDROP = 0.03
JIT_SEED0 = 0x5EED00

# The four measurement-copy switches (v0.7 set, all ON in the recording).
SW_V07 = dict(
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0,
)
# + the v0.7.1 rest-object gate (constructor-only, default OFF).
SW_REST = dict(SW_V07, sheep_static_rehold_rest_enable=True)


def jittered_box(frame_i: int) -> np.ndarray:
    """The lane-blocking box with per-frame world-frame point jitter."""
    box = rehold_mod.box_world(BOX_X, BOX_Y, BOX_XS, BOX_YS)
    rng = np.random.default_rng(JIT_SEED0 + frame_i)
    keep = rng.random(box.shape[0]) >= JIT_PDROP
    off = rng.normal(0.0, JIT_SIGMA, size=box.shape)
    return box[keep] + off[keep]


def _build_ctrl(switches: dict) -> "core.ControllerCore":
    """The RED bridge for the rest switch: a plain constructor call, a
    TypeError -> AssertionError when the rest switch is asked for but
    missing (the run_16 T2-T4 convention)."""
    mount = core.LidarMount()
    params = core.ControllerParams()
    params.recovery_enable = True      # keep the rhold/reverse cycle live
    params.sheep_min_path = 0.0
    if "sheep_static_rehold_rest_enable" in switches:
        try:
            return core.ControllerCore(mount, params, **switches)
        except TypeError:
            raise AssertionError(
                "sheep_static_rehold_rest_enable constructor switch "
                "missing -- expected RED on the pre-rest base, GREEN "
                "after the run_16 rest-object re-hold fix")
    return core.ControllerCore(mount, params, **switches)


def run_jittered(n_frames: int, switches: dict) -> list:
    """Run a fresh recovery-ON controller at 10 Hz over the jittered
    box + walls + curb (world-frame clouds, closed pose loop)."""
    ctrl = _build_ctrl(switches)
    mount = ctrl.mount
    statics = np.vstack((
        rehold_mod.lane_walls_world(),
        rehold_mod.curb_world(),
    ))
    pose = np.zeros(3)
    path_distance = 0.0
    records = []
    for i in range(n_frames):
        t = i * DT
        world = np.vstack((rehold_mod.ground_world(pose), statics,
                          jittered_box(i)))
        xyz = rehold_mod.world_to_sensor(world, pose, mount)
        v, w = ctrl.process(xyz, t, pose=pose, path_distance=path_distance)
        records.append({
            "i": i, "t": t, "v": float(v), "w": float(w),
            "dbg": dict(ctrl.last_debug), "pose": pose.copy(),
        })
        pose[0] += v * DT * math.cos(pose[2])
        pose[1] += v * DT * math.sin(pose[2])
        pose[2] += w * DT
        path_distance += abs(v) * DT
    return records


def bursts(recs, key: str) -> list:
    """(start_t, end_t) of the maximal key=1 runs."""
    out, cur = [], None
    for r in recs:
        k = int(r["dbg"].get(key, 0))
        if k and cur is None:
            cur = [r["t"], r["t"]]
        if cur is not None:
            if k:
                cur[1] = r["t"]
            else:
                out.append(tuple(cur))
                cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def wait_start_poses(recs, eps) -> list:
    return [next(r["pose"] for r in recs if abs(r["t"] - s) < 1e-9)
            for (s, _e, _k) in eps]


def _box_sat_separated(pose, cx: float, cy: float, yaw: float,
                       half_x: float, half_y: float) -> bool:
    """True iff the robot contact OBB and the static box OBB (local
    half extents, world yaw) are separated on at least one of the
    four edge axes (the local mirror of f1_mod._sat_separated with
    the box's own extents; the box world shape is BOX_XS x BOX_YS,
    so the local half extents are swapped at yaw = pi/2).  False
    means TOUCH."""
    rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
    rc, rs = math.cos(ryaw), math.sin(ryaw)
    oc, os_ = math.cos(yaw), math.sin(yaw)
    axes = ((rc, rs), (-rs, rc), (oc, os_), (-os_, oc))
    dx, dy = cx - rx, cy - ry
    for ax, ay in axes:
        r_robot = (f1_mod.ROBOT_HALF_X * abs(ax * rc + ay * rs)
                   + f1_mod.ROBOT_HALF_Y * abs(ax * -rs + ay * rc))
        r_box = (half_x * abs(ax * oc + ay * os_)
                 + half_y * abs(ax * -os_ + ay * oc))
        if abs(dx * ax + dy * ay) > r_robot + r_box + 1e-9:
            return True
    return False


def _box_gap_to(pose, cx: float, cy: float, yaw: float,
                half_x: float, half_y: float) -> float:
    """Minimum boundary distance between the robot and the static
    box contact rectangles (0.0 iff they overlap/touch; the local
    mirror of f1_mod._box_gap for the box's own extents)."""
    if not _box_sat_separated(pose, cx, cy, yaw, half_x, half_y):
        return 0.0
    ra = f1_mod._rect_corners(float(pose[0]), float(pose[1]),
                              float(pose[2]), f1_mod.ROBOT_HALF_X,
                              f1_mod.ROBOT_HALF_Y)
    ba = f1_mod._rect_corners(cx, cy, yaw, half_x, half_y)
    best = float("inf")
    for i in range(4):
        for j in range(4):
            ax, ay = ra[i]
            bx, by = ra[(i + 1) % 4]
            cxa, cya = ba[j]
            dxa, dya = ba[(j + 1) % 4]
            best = min(best,
                       f1_mod._pt_seg_dist(ax, ay, cxa, cya, dxa, dya),
                       f1_mod._pt_seg_dist(bx, by, cxa, cya, dxa, dya),
                       f1_mod._pt_seg_dist(cxa, cya, ax, ay, bx, by),
                       f1_mod._pt_seg_dist(dxa, dya, ax, ay, bx, by))
    return best


class SheepRun16PreholdRelatchTests(unittest.TestCase):
    """The jittered static look-alike re-latch loop (RED) and the
    rest-object gate that breaks it (GREEN)."""

    # ------------------------------------------------------------------
    # 01. RED: v0.7.0 re-latch loop at one frozen pose (jittered box),
    #     GREEN: the rest gate suppresses the same-spot re-latch
    # ------------------------------------------------------------------

    def test_01_rehold_loop_red_and_rest_fix(self):
        off = run_jittered(N_FRAMES, SW_V07)
        eps_off = rehold_mod.wait_episodes(off)
        print("\n=== run_16 re-hold loop (rest OFF, jittered box) ===")
        for tag, e in (("h%d" % (i + 1), e)
                       for i, e in enumerate(eps_off)):
            print("  %s t=%.1f..%.1f dur=%.2f"
                  % (tag, e[0], e[1], e[1] - e[0]))
        hold_off = rehold_mod.total_wait_s(off)
        print("  total hold %.2f s, shsw %s"
              % (hold_off,
                 sorted({int(r["dbg"].get("shsw", 0)) for r in off})))

        # --- R: the v0.7.0 pathology (this leg passes on the base) ---
        self.assertGreaterEqual(
            len(eps_off), 4,
            "rest OFF: the jittered static look-alike must re-latch at "
            "least FOUR times in 70 s (the run_16 loop); episodes=%s"
            % eps_off)
        self.assertGreaterEqual(
            len(eps_off), 4,
            "rest OFF: shsw must reach >= 4; episodes=%s" % eps_off)
        self.assertGreaterEqual(
            hold_off, 35.0,
            "rest OFF: the re-latch loop must accumulate >= 35 s of "
            "hold (run_16: ~105 s at this cadence); got %.2f s"
            % hold_off)
        self.assertGreaterEqual(
            eps_off[0][1] - eps_off[0][0], 14.5,
            "rest OFF: the first wait must be the FULL 15.0 s timeout; "
            "got %.2f s" % (eps_off[0][1] - eps_off[0][0]))
        for (s, e, _k) in eps_off[1:]:
            self.assertGreaterEqual(
                e - s, 7.0,
                "rest OFF: every re-latch must run the halved 7.5 s "
                "timeout; got %.2f s" % (e - s))
            self.assertLessEqual(
                e - s, 7.9,
                "rest OFF: every re-latch must end at the halved 7.5 s "
                "timeout; got %.2f s" % (e - s))
            self.assertLessEqual(
                s - eps_off[eps_off.index((s, e, _k)) - 1][1], 9.0,
                "rest OFF: the re-latch must come back within 9 s of "
                "the previous release (the 8 s cooldown + 2-frame "
                "confirm; the ~15.6 s run_16 loop); got %.2f s"
                % (s - eps_off[eps_off.index((s, e, _k)) - 1][1]))
            self.assertGreaterEqual(
                s - eps_off[eps_off.index((s, e, _k)) - 1][1], 7.8,
                "rest OFF: the re-latch must respect the 8 s trigger "
                "cooldown after the previous release; got %.2f s"
                % (s - eps_off[eps_off.index((s, e, _k)) - 1][1]))
        poses = wait_start_poses(off, eps_off)
        dmax = max(np.hypot(a[0] - b[0], a[1] - b[1])
                   for a, b in itertools.combinations(poses[1:], 2))
        self.assertLessEqual(
            dmax, 0.3,
            "rest OFF: the re-latches must fire at the SAME world pose "
            "(run_16: one frozen pose); max pairwise wait-start "
            "distance (waits 2..n) %.3f m" % dmax)
        self.assertEqual(
            sum(1 for r in off if int(r["dbg"].get("shsx", 0)) == 1), 0,
            "rest OFF: the 1e-6 identity suppression must be dead on "
            "the jittered box (shsx frames=0); the loop re-latches "
            "instead of being suppressed")
        rec_off = bursts(off, "rec")
        rhold_off = bursts(off, "rhold")
        self.assertGreaterEqual(
            len(rec_off), 3,
            "rest OFF: the recovery reverse window must run >= 3 "
            "times (interrupted loop); got %s" % (rec_off,))
        self.assertGreaterEqual(
            len(rhold_off), 3,
            "rest OFF: the blocked-hold must run >= 3 times; got %s"
            % (rhold_off,))
        self.assertTrue(
            all(e - s >= 1.2 for s, e in rec_off),
            "rest OFF: every reverse burst must run the full 1.4 s "
            "window; got %s" % (rec_off,))

        # --- G: the rest gate breaks the loop ---
        on = run_jittered(N_FRAMES, SW_REST)
        eps_on = rehold_mod.wait_episodes(on)
        print("\n=== run_16 re-hold loop (rest ON, jittered box) ===")
        for tag, e in (("h%d" % (i + 1), e)
                       for i, e in enumerate(eps_on)):
            print("  %s t=%.1f..%.1f dur=%.2f"
                  % (tag, e[0], e[1], e[1] - e[0]))
        hold_on = rehold_mod.total_wait_s(on)
        n_shsx_on = sum(1 for r in on
                        if int(r["dbg"].get("shsx", 0)) == 1)
        rec_on = bursts(on, "rec")
        rhold_on = bursts(on, "rhold")
        print("  total hold %.2f s, shsw %s, shsx %d frames, "
              "rec %d, rhold %d, final pose %s"
              % (hold_on,
                 sorted({int(r["dbg"].get("shsw", 0)) for r in on}),
                 n_shsx_on, len(rec_on), len(rhold_on),
                 np.round(on[-1]["pose"], 3).tolist()))

        self.assertEqual(
            len(eps_on), 1,
            "rest ON: the jittered static look-alike must latch at most "
            "ONCE (the full timeout); the same-spot re-latch is "
            "suppressed while the 90 s anchor is fresh; episodes=%s"
            % eps_on)
        s0, e0, _ = eps_on[0]
        self.assertGreaterEqual(
            s0, 0.0, "rest ON: first wait starts at the confirm pair")
        self.assertLessEqual(
            s0, 0.2,
            "rest ON: the first wait must latch at the confirm pair "
            "(t <= 0.2 s); got %.2f s" % s0)
        self.assertGreaterEqual(
            e0 - s0, 14.5,
            "rest ON: the single wait must run the FULL 15.0 s "
            "timeout (no halved stagger on the first wait); got %.2f s"
            % (e0 - s0))
        self.assertLessEqual(
            e0 - s0, 15.5,
            "rest ON: the single wait must end at the 15.0 s timeout; "
            "got %.2f s" % (e0 - s0))
        self.assertGreaterEqual(
            n_shsx_on, 50,
            "rest ON: the rest gate must visibly suppress the same-spot "
            "re-latch candidates (shsx frames); got %d" % n_shsx_on)
        self.assertGreaterEqual(
            len(rec_on), 6,
            "rest ON: the recovery reverse window must run unbroken "
            ">= 6 times (no latch interrupts the cycle); got %s"
            % (rec_on,))
        self.assertGreaterEqual(
            len(rhold_on), 6,
            "rest ON: the blocked-hold must run >= 6 times while the "
            "robot works the look-alike (the restored original "
            "pre-registration; RED on this fixture (measured 4) is "
            "the registered escalation, not a threshold to be "
            "weakened -- the re-latch is suppressed, the planner "
            "still blocks on the object); got %s"
            % (rhold_on,))
        self.assertTrue(
            all(e - s >= 1.2 for s, e in rec_on),
            "rest ON: every reverse burst must run the full 1.4 s "
            "window; got %s" % (rec_on,))
        shw_after = [r for r in on if r["t"] > e0 + 1e-9
                     and int(r["dbg"].get("shw", 0)) == 1]
        self.assertEqual(
            shw_after, [],
            "rest ON: no sheep wait may run after the first timeout "
            "(the re-latch is suppressed, not moved); %d shw frames "
            "after t=%.1f" % (len(shw_after), e0))
        # SAT/Gap proof (re-registered): the progress claim below
        # rests on physical evidence -- no frame may overlap the
        # static box, and the robot stays clearly clear of it
        # (gap > 0.20 m) on every frame (no drive-through claim
        # without the contact proof).
        n_sat_overlap = 0
        min_box_gap = float("inf")
        min_box_gap_t = None
        for r in on:
            if not _box_sat_separated(
                    r["pose"], BOX_X, BOX_Y, math.pi / 2.0,
                    BOX_YS / 2.0, BOX_XS / 2.0):
                n_sat_overlap += 1
            gap = _box_gap_to(r["pose"], BOX_X, BOX_Y, math.pi / 2.0,
                              BOX_YS / 2.0, BOX_XS / 2.0)
            if gap < min_box_gap:
                min_box_gap, min_box_gap_t = gap, r["t"]
        self.assertEqual(
            n_sat_overlap, 0,
            "rest ON: SAT overlap of the static look-alike box over "
            "the whole capture must be 0 (the robot must never drive "
            "into the object); frames=%d" % n_sat_overlap)
        self.assertGreater(
            min_box_gap, 0.20,
            "rest ON: the robot must stay clearly clear of the "
            "static look-alike on EVERY frame; minimum geometric gap "
            "%.3f m at t=%.1f" % (min_box_gap, min_box_gap_t))
        fx, fy, _ = on[-1]["pose"]
        self.assertGreater(
            fx, 4.0,
            "rest ON: the robot must get PAST the look-alike and keep "
            "driving (accepted only with the SAT/Gap proof above; the "
            "frozen run_16 spot is gone; the box sits at x=1.49, so "
            "x > 4 m is well past it); final pose (%.3f, %.3f)"
            % (fx, fy))
        self.assertGreaterEqual(
            hold_off - hold_on, 20.0,
            "rest ON: the total hold must drop by >= 20 s vs the "
            "re-latch loop (%.2f s -> %.2f s)"
            % (hold_off, hold_on))
        self.assertGreaterEqual(
            len(eps_off) - len(eps_on), 3,
            "rest ON: at least three re-latches must disappear "
            "(%d -> %d)" % (len(eps_off), len(eps_on)))

    # ------------------------------------------------------------------
    # 02. Counterproof: a REAL moving sheep appearing where the static
    #     look-alike timed out must NOT be suppressed by the rest gate
    #     (rest ON: the point count is only ~25 % of the reference's --
    #     the sheep's points sit ON the old grid, so the retained
    #     fraction alone would pass -> the count gate is the
    #     discriminator -> not the rest object -> the wait latches)
    # ------------------------------------------------------------------

    def test_02_moving_sheep_inside_anchor_not_suppressed(self):
        switches = dict(ma_mod.ON_SW,
                        sheep_static_rehold_rest_enable=True)
        recs, ctrl = decay_mod.run_scene(
            ma_mod.SCENE, ma_mod.N_FRAMES, switches=switches,
            return_ctrl=True)
        eps = decay_mod.completed_episodes(recs)
        print("\n=== moving sheep inside fresh anchor (rest ON) ===")
        for tag, e in (("h%d" % (i + 1), e) for i, e in enumerate(eps)):
            print("  %s t=%.1f..%.1f dur=%.2f"
                  % (tag, e[0], e[1], e[1] - e[0]))

        self.assertEqual(
            len(eps), 3,
            "rest ON counterproof: exactly THREE completed waits are "
            "expected (h1 full at the static look-alike, h2 halved at "
            "the moving sheep inside the fresh anchor radius, h3 halved "
            "re-latch at the still-moving sheep); the rest gate must "
            "NOT suppress the moving detection; episodes=%s" % eps)
        e0 = eps[0]
        dur0 = e0[1] - e0[0]
        self.assertGreaterEqual(
            dur0, ma_mod.STATIC_HOLD[0],
            "rest ON counterproof: halt 1 must run the FULL 15.0 s "
            "timeout; got %.2f s" % dur0)
        self.assertLessEqual(
            dur0, ma_mod.STATIC_HOLD[1],
            "rest ON counterproof: halt 1 must end at the 15.0 s "
            "timeout; got %.2f s" % dur0)
        wf0 = decay_mod.wait_frames_of(recs, e0[0])
        self.assertTrue(
            wf0 and all(r["dbg"].get("shdh") == 0 for r in wf0),
            "rest ON counterproof: shdh must be 0 (full limit) on every "
            "halt-1 frame; got %s" % [r["dbg"].get("shdh") for r in wf0[:5]])

        post_eps = [e for e in eps if e[0] > e0[1] + 1e-9]
        self.assertTrue(
            post_eps,
            "rest ON counterproof: the moving sheep inside the fresh "
            "anchor's 1 m / 90 s radius must latch a wait after the "
            "cooldown (no post-halt-1 shw frames; shsx=%d) -- a moving "
            "detection must not be suppressed by the rest gate"
            % sum(1 for r in recs if int(r["dbg"].get("shsx", 0)) == 1))
        e1 = post_eps[0]
        self.assertGreaterEqual(
            e1[0], e0[1] + DT + ma_mod.COOLDOWN - 1e-9,
            "rest ON counterproof: the moving-sheep latch must respect "
            "the 8 s cooldown after the halt-1 timeout (release %.1f, "
            "latch %.1f)" % (e0[1] + DT, e1[0]))

        # White-box: the anchor-time reference is the STATIC look-alike
        # (captured at the halt-1 timeout release), not the sheep.  A
        # short sub-run captures the anchor before any later timeout
        # could re-stamp it (h2/h3 re-anchor at the sheep's position).
        short_recs, short_ctrl = decay_mod.run_scene(
            ma_mod.SCENE, 160, switches=switches, return_ctrl=True)
        self.assertGreaterEqual(
            short_recs[-1]["t"], e0[1] + DT,
            "rest ON counterproof: the short capture must cover the "
            "halt-1 timeout release (release %.1f, capture end %.1f)"
            % (e0[1] + DT, short_recs[-1]["t"]))
        anchor = short_ctrl._sheep_static_anchor
        self.assertIsNotNone(
            anchor,
            "rest ON counterproof: the halt-1 timeout release must set "
            "a fresh static anchor")
        ax, ay, at = anchor
        self.assertLessEqual(
            math.hypot(ax - ma_mod.ANCHOR_X, ay - ma_mod.ANCHOR_Y), 0.5,
            "rest ON counterproof: the fresh anchor must sit at the "
            "look-alike spot A (%.2f, %.1f); got %s"
            % (ma_mod.ANCHOR_X, ma_mod.ANCHOR_Y, (anchor,)))
        self.assertAlmostEqual(
            at, e0[1] + DT, delta=0.02,
            msg="rest ON counterproof: the anchor must be stamped at "
                "the halt-1 timeout release (t=%.1f); got t=%.3f"
                % (e0[1] + DT, at))

        # The counterproof point: the moving-sheep latch falls INSIDE
        # the fresh anchor's 1 m / 90 s radius + window -- exactly the
        # case the rest gate must NOT suppress (a moving detection
        # near a freshly anchored timeout spot still latches).
        self.assertGreaterEqual(
            e1[0] - at, -1e-9,
            "rest ON counterproof: the moving-sheep latch must come at "
            "or after the anchor stamp (latch %.1f, anchor %.1f)"
            % (e1[0], at))
        self.assertLessEqual(
            e1[0] - at, ma_mod.WINDOW + 1e-9,
            "rest ON counterproof: the moving-sheep latch must happen "
            "INSIDE the fresh anchor's 90 s window (latch %.1f, anchor "
            "%.1f, dt %.1f) -- the rest gate must not suppress a "
            "moving detection there" % (e1[0], at, e1[0] - at))
        sy_l = ma_mod.sheep_world_y(e1[0])
        dist_l = math.hypot(ma_mod.SHEEP_X - ax, sy_l - ay)
        self.assertLessEqual(
            dist_l, ma_mod.RADIUS,
            "rest ON counterproof: the sheep centre at the latch must "
            "be inside the 1.0 m anchor radius (world centre (%.2f, "
            "%.3f), anchor (%.2f, %.3f), dist %.3f)"
            % (ma_mod.SHEEP_X, sy_l, ax, ay, dist_l))
        dur1 = e1[1] - e1[0]
        self.assertGreaterEqual(
            dur1, 7.2 - 1e-9,
            "rest ON counterproof: the moving sheep is still blocking "
            "the lane through the halved 7.5 s timeout; got %.2f s" % dur1)
        self.assertLessEqual(
            dur1, 7.7 + 1e-9,
            "rest ON counterproof: the moving-sheep hold must end at "
            "the halved 7.5 s timeout; got %.2f s" % dur1)

        e2 = eps[2]
        self.assertGreaterEqual(
            e2[0], e1[1] + DT + ma_mod.COOLDOWN - 1e-9,
            "rest ON counterproof: halt 3 must respect the 8 s "
            "cooldown after halt 2's timeout release (release %.1f, "
            "latch %.1f)" % (e1[1] + DT, e2[0]))
        dur2 = e2[1] - e2[0]
        self.assertGreaterEqual(
            dur2, 7.2 - 1e-9,
            "rest ON counterproof: halt 3 must run the halved 7.5 s "
            "timeout; got %.2f s" % dur2)
        self.assertLessEqual(
            dur2, 7.7 + 1e-9,
            "rest ON counterproof: halt 3 must end at the halved 7.5 s "
            "timeout; got %.2f s" % dur2)
        wf2 = decay_mod.wait_frames_of(recs, e2[0])
        self.assertTrue(
            wf2 and all(r["dbg"].get("shdh") == 1 for r in wf2),
            "rest ON counterproof: shdh must be 1 (halved limit) on "
            "every halt-3 frame; got %s"
            % [r["dbg"].get("shdh") for r in wf2[:5]])

        # The moving detection must NOT be suppressed anywhere.
        n_shsx = sum(1 for r in recs
                     if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertEqual(
            n_shsx, 0,
            "rest ON counterproof: shsx suppression must not fire on "
            "the moving sheep (the rest gate must not suppress a "
            "moving detection); got %d shsx frames" % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1, 2, 3},
            "rest ON counterproof: exactly three noticed waits; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})

        total_hold = rehold_mod.total_wait_s(recs)
        self.assertGreaterEqual(
            total_hold, ma_mod.STATIC_HOLD[0] + 2 * 7.2,
            "rest ON counterproof: expected total hold h1 full + two "
            "halved holds (~29.7 s); got %.2f s" % total_hold)
        self.assertLessEqual(
            total_hold, ma_mod.STATIC_HOLD[1] + 2 * 7.7,
            "rest ON counterproof: expected total hold h1 full + two "
            "halved holds only; got %.2f s" % total_hold)

        # No contact / no drive-through on every frame the sheep is
        # present; the hold keeps the robot clearly away.
        n_touch = 0
        min_gap = float("inf")
        min_gap_t = None
        for r in recs:
            if r["t"] < ma_mod.SHEEP_T0:
                continue
            sy = ma_mod.sheep_world_y(r["t"])
            touch = not f1_mod._sat_separated(
                r["pose"], ma_mod.SHEEP_X, sy, ma_mod.SHEEP_YAW)
            gap = f1_mod._box_gap(r["pose"], ma_mod.SHEEP_X, sy,
                                   ma_mod.SHEEP_YAW)
            if touch:
                n_touch += 1
            self.assertGreater(
                gap, 0.0,
                "rest ON counterproof: robot footprint overlaps the "
                "moving sheep at t=%.1f (pose %s, sheep (%.2f, %.2f)) "
                "-- drove into the sheep" % (r["t"], r["pose"],
                                              ma_mod.SHEEP_X, sy))
            if gap < min_gap:
                min_gap, min_gap_t = gap, r["t"]
        self.assertEqual(
            n_touch, 0,
            "rest ON counterproof: SAT contact with the moving sheep "
            "(frames=%d)" % n_touch)
        self.assertGreater(
            min_gap, 0.20,
            "rest ON counterproof: the holds must keep the robot "
            "clearly clear of the moving sheep; minimum geometric gap "
            "%.3f m at t=%.1f" % (min_gap, min_gap_t))

        max_v_post = max(r["v"] for r in recs if r["t"] >= e2[1] + DT)
        self.assertGreater(
            max_v_post, 1.0,
            "rest ON counterproof: the robot must resume driving after "
            "the hold (max v=%.2f m/s)" % max_v_post)
        self.assertGreater(
            float(recs[-1]["pose"][0]), ma_mod.SHEEP_X + 1.0,
            "rest ON counterproof: the robot must get past the cleared "
            "sheep (final pose x=%.2f, sheep x=%.1f)"
            % (float(recs[-1]["pose"][0]), ma_mod.SHEEP_X))

        print("  h1 timeout release t=%.1f s -> anchor A=(%.2f, %.2f) "
              "@ t=%.1f" % (e0[1] + DT, ax, ay, at))
        print("  moving sheep latch h2 t=%.1f s (halved %.2f s), "
              "h3 t=%.1f s (halved %.2f s); shsx=0; total hold %.2f "
              "s; min gap %.3f m at t=%.1f; SAT contact=0; final pose "
              "x=%.2f"
              % (e1[0], dur1, e2[0], dur2, total_hold, min_gap,
                 min_gap_t, float(recs[-1]["pose"][0])))

    # ------------------------------------------------------------------
    # 03. Static guard: a PERSISTENT look-alike at the anchor spot still
    #     holds exactly once and is suppressed (rest ON)
    # ------------------------------------------------------------------

    def test_03_static_lookalike_same_spot_still_suppressed(self):
        switches = dict(ma_mod.ON_SW,
                        sheep_static_rehold_rest_enable=True)
        recs = decay_mod.run_scene(
            ma_mod.STATIC_SCENE, 350, switches=switches)
        eps = decay_mod.completed_episodes(recs)
        print("\n=== persistent static look-alike at fresh anchor "
              "(rest ON) ===")
        for i, e in enumerate(eps):
            print("  h%d t=%.1f..%.1f dur=%.2f"
                  % (i + 1, e[0], e[1], e[1] - e[0]))
        self.assertEqual(
            len(eps), 1,
            "rest ON static guard: the persistent full-lane look-alike "
            "must hold only ONCE (the 15.0 s timeout), then the "
            "same-spot re-latch is suppressed by the rest gate; "
            "eps=%s" % eps)
        self.assertGreaterEqual(
            eps[0][1] - eps[0][0], ma_mod.STATIC_HOLD[0],
            "rest ON static guard: the single hold must be the full "
            "15.0 s timeout; %s" % (eps,))
        self.assertLessEqual(
            eps[0][1] - eps[0][0], ma_mod.STATIC_HOLD[1],
            "rest ON static guard: the single hold must end at the "
            "15.0 s timeout; %s" % (eps,))
        n_shsx = sum(1 for r in recs
                     if int(r["dbg"].get("shsx", 0)) == 1)
        self.assertGreaterEqual(
            n_shsx, 1,
            "rest ON static guard: the rest gate must visibly "
            "suppress the same-spot re-latch (shsx frames); got %d"
            % n_shsx)
        self.assertEqual(
            {int(r["dbg"].get("shsw", 0)) for r in recs}, {0, 1},
            "rest ON static guard: exactly one noticed wait; got %s"
            % {int(r["dbg"].get("shsw", 0)) for r in recs})


if __name__ == "__main__":
    unittest.main(verbosity=2)
