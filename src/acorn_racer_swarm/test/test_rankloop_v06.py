#!/usr/bin/env python3
"""Rangierschleife v0.6 (rankloop) TDD tests — deterministic, offline.

The v0.6 rankling loop (diagnosis ``diagnosis.md``,
synthetic red repro): in a tight corridor (half width 0.8 m) with a static
front wall at x = 5 m the controller repeats
HOLD (1.5 s) -> straight reverse (1.4 s) -> forward -> same hold, at the
same spot, without net progress (baseline OFF on 0303b66: 251 frames /
25 s, 3 reverse starts at x = 4.00/3.99/3.99, spread 0.027 m).

Candidate under test (constructor kwarg ``rankloop_memory_enable``,
default OFF, NOT a ``ControllerParams`` field -- the pinned 89-field
asdict stays): an odometry same-site reverse memory.  The first and
second executed reverse starts at a stored anchor run exactly like the
baseline (the quiet single/double reverses of the >=2-am-selben-Ort set
must stay untouched); only the THIRD identical reverse attempt at the
same spot (two executed starts within ``recovery_orbit_radius`` = 1.3 m)
is vetoed:

* no qualifying existing outside arc with forward permission ->
  bounded wait on the existing hold machinery
  (``recovery_hold_time`` = 9.0 s, cancel on a forward gap);
* a qualifying existing arc on the outside (opposite of the last chosen
  curvature, or the side with the larger rotational clearance when the
  baseline was straight) -> one-shot preference for that existing arc
  (the existing free/speed law and the existing grid unchanged).

The memory resets ONLY on forward odometry progress >
``recovery_orbit_radius`` along the stored anchor heading (0.2 m does
NOT reset it), fail-open on missing/NaN pose (baseline exactly), and on
``reset()``.  The existing safety partition (rear abort, spin escape,
sheep, guard, cooldown) stays strictly in front: a reverse attempt
with an exhausted ``_reverse_budget`` takes the unchanged AB-abort, no
reverse ever runs past the existing budget, and the candidate issues
no in-place spin command of its own.

All scenes are synthetic world-locked clouds (front wall + maize-row
sides, flat ground) streamed at 10 Hz through the real
``ControllerCore.process()`` with closed-loop odometry integration
(exactly the diagnosis harness, embedded here: no /tmp or external
files at runtime).  No ground truth, no track files, no seeds.
Determinism: single-threaded BLAS (forced below before numpy).

T2 red on base 0303b66: every ON assertion fails there (the
constructor kwarg does not exist); the OFF assertions pin the red
baseline.  T3 turns the suite green without touching any OFF path.
T8 adds the run_35 (seed 900135) case as a DETERMINISTIC SYNTHETIC
no-exit fixture built from the run_35 signature -- NOT an image of a
real (eventually open) exit: the corridor stays closed for 55.0 s and
the gap opens at 55.0 s, so the escape is gap-gated for BOTH modes and
measured t_free is OFF = ON = 56.1 s (delta 0.0).  What T8 pins is the
regime change, not an efficacy gain: OFF burns 7 loop cycles (stand
19.2 s of them), ON executes exactly 2 reverses and then sits in the
bounded 9.0 s waits (stand 41.3 s, wait 33.1 s) until the gap opens;
the ~1.1 s gap-to-escape offset is a fixture artifact (gap open + the
existing forward speed law) and is NOT an efficacy proof.  The
efficacy gate (t_free clearly down in >=1 of the five cases, up in
none) is measured on T10--T13 (Q18 replica scenes); plus an optional
60 s OFF bit-exact cross-check against the base scripts (env
RL_BASE_PKG).
"""

import ast
import dataclasses
import math
import os
import sys
import unittest
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import numpy as np  # noqa: E402

import core  # noqa: E402


DT = 0.1
WALL_X = 5.0
HALF_W = 0.80
RL_KEYS = ("rl", "rlx", "rln")


# ---------------------------------------------------------------------------
# Scene builders (world-locked; the driver maps them into the robot frame)
# ---------------------------------------------------------------------------

def ground_cloud(x_min=-2.0, x_max=9.0, y_lim=4.0, step=0.5):
    xv, yv = np.meshgrid(
        np.arange(x_min, x_max + 1e-9, step),
        np.arange(-y_lim, y_lim + 1e-9, step))
    return np.column_stack((xv.ravel(), yv.ravel(),
                            np.zeros_like(xv).ravel()))


def corridor_world(wall_x=WALL_X, half_w=HALF_W, x_back=-3.0,
                   x_front=None, heights=(0.34, 0.46, 0.58),
                   dx=0.08, dy=0.4):
    """The diagnosis loop scene: a front blockage spanning the corridor
    plus two maize-row side bands up to the wall."""
    if x_front is None:
        x_front = wall_x + 2.1
    pts = []
    for x in np.arange(wall_x, x_front + 1e-9, dx):
        for y in np.arange(-(half_w + 1.2), half_w + 1.2 + 1e-9, dy):
            for z in heights:
                pts.append((x, y, z))
    for wall_y in (-half_w, half_w):
        for x in np.arange(x_back, wall_x + 1e-9, dx):
            for y in np.arange(wall_y - 0.15, wall_y + 0.15 + 1e-9,
                                dy * 0.5):
                for z in heights:
                    pts.append((x, y, z))
    return np.array(pts, dtype=float)


def corridor_world_with_gaps(gap_y_min, gap_y_max, wall_x=WALL_X,
                             half_w=HALF_W, x_back=-3.0, x_front=None,
                             heights=(0.34, 0.46, 0.58),
                             dx=0.08, dy=0.4):
    """The loop scene with a gap in the front blockage: wall points with
    ``gap_y_min <= y < gap_y_max`` (front blockage only, x >= wall_x) are
    removed; the side rows keep the corridor closed up to the wall."""
    wall = corridor_world(wall_x=wall_x, half_w=half_w, x_back=x_back,
                          x_front=x_front, heights=heights, dx=dx, dy=dy)
    keep = ~((wall[:, 0] >= wall_x - 1e-9)
             & (wall[:, 1] >= gap_y_min - 1e-9)
             & (wall[:, 1] < gap_y_max - 1e-9))
    return wall[keep]


def two_wall_world(t, gap_a_t, gap_b_t, wall_a=WALL_X, wall_b=25.0,
                   gap_y_min=-1.0, gap_y_max=1.0, x_back=-3.0,
                   heights=(0.34, 0.46, 0.58), dx=0.08, dy=0.4):
    """The T11 (run_12 replica) scene: two front blockages (wall A at
    x=5.0, wall B at x=25.0) with the same maize-row side rows as
    ``corridor_world``, closed up to wall B.  The gaps (``gap_y_min <= y
    < gap_y_max`` in each front slab) open at ``gap_a_t`` / ``gap_b_t``."""
    pts = []
    for wx, xfx, open_t in ((wall_a, wall_a + 2.1, gap_a_t),
                           (wall_b, wall_b + 2.1, gap_b_t)):
        for x in np.arange(wx, xfx + 1e-9, dx):
            for y in np.arange(-(HALF_W + 1.2), HALF_W + 1.2 + 1e-9, dy):
                if t >= open_t and gap_y_min - 1e-9 <= y < gap_y_max - 1e-9:
                    continue
                for z in heights:
                    pts.append((x, y, z))
    for wall_y in (-HALF_W, HALF_W):
        for x in np.arange(x_back, wall_b + 2.1 + 1e-9, dx):
            for y in np.arange(wall_y - 0.15, wall_y + 0.15 + 1e-9,
                                dy * 0.5):
                for z in heights:
                    pts.append((x, y, z))
    return np.array(pts, dtype=float)


def _rear_post():
    """One return 0.5 m straight behind the robot (BODY frame, rides with
    the robot): rear clearance 0.5 -> allowed 0.5 - 0.29 - 0.15 = 0.06
    < 0.15 -> every reverse attempt aborts (the existing AB path)."""
    return np.array([[-0.5, 0.0, 1.0]], dtype=float)


def sensor_frame(robot_points):
    """Base-frame points into the lidar sensor frame for process()."""
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def world_to_robot(pts, rx, ry, yaw):
    dx = pts[:, 0] - rx
    dy = pts[:, 1] - ry
    c, s = np.cos(yaw), np.sin(yaw)
    bx = dx * c + dy * s
    by = -dx * s + dy * c
    return np.column_stack((bx, by, pts[:, 2]))


# ---------------------------------------------------------------------------
# Closed-loop driver (the diagnosis harness, embedded)
# ---------------------------------------------------------------------------

def make_controller(rankloop_memory_enable=False, extra_params=None,
                   coremod=None):
    m = coremod or core
    p = m.ControllerParams(
        recovery_reverse_time=1.4,
        recovery_reverse_speed=1.2,
        recovery_stuck_time=1.2,
        recovery_hold_time_early=1.5,
        recovery_hold_time=9.0,
        sheep_wait_enable=False,
        local_ground_enable=True,
        **(extra_params or {}),
    )
    kwargs = dict(hold_short_enable=True)
    if rankloop_memory_enable:
        kwargs["rankloop_memory_enable"] = True
    return m.ControllerCore(m.LidarMount(), p, **kwargs), p


_INTEGRATED_ODOM = object()


def run_loop(t_end, wall_fn=None, robot_pts_fn=None,
             pose=_INTEGRATED_ODOM,
             start_path=120.0, rankloop_memory_enable=False,
             wall_x=WALL_X, extra_params=None, coremod=None):
    """Stream the closed-loop scene at 10 Hz through the real
    ``process()``; returns (rows, ctrl, params).

    rows: (t, x, y, yaw, v, w, debug-dict-copy, behavior-path) per frame.
    ``wall_fn(t, rx, ry, ryaw) -> world-frame cloud`` (default: the static
    loop wall); ``robot_pts_fn(t) -> body-frame extra points`` (default:
    none); ``pose``: the default streams the closed-loop integrated odom
    INTO the controller as the frame pose (the memory needs a live odom
    to latch/reset against); None (fail-open test) or a
    callable(t) -> (x, y, yaw) odom override (the rows then follow the
    override instead of the integration).
    """
    if wall_fn is None:
        wall = corridor_world(wall_x=wall_x)
        wall_fn = lambda t, rx, ry, ryaw: wall  # noqa: E731
    ctrl, params = make_controller(
        rankloop_memory_enable, extra_params=extra_params,
        coremod=coremod)
    gnd = ground_cloud()
    rx, ry, ryaw = 0.0, 0.0, 0.0
    path = start_path
    rows = []
    i = 0
    while True:
        t = round(i * DT, 10)
        if t > t_end + 1e-9:
            break
        cloud = np.vstack((gnd, world_to_robot(wall_fn(t, rx, ry, ryaw),
                                               rx, ry, ryaw)))
        if robot_pts_fn is not None:
            extra = robot_pts_fn(t)
            if extra is not None and extra.size:
                cloud = np.vstack((cloud, extra))
        sensor = sensor_frame(cloud)
        follow = False
        if pose is _INTEGRATED_ODOM:
            pose_arr = np.array([rx, ry, ryaw])
        elif pose is None:
            pose_arr = None
        elif callable(pose):
            pose_arr = np.asarray(pose(t), dtype=float)
            follow = True
        else:
            pose_arr = np.asarray(pose, dtype=float)
            follow = True
        v, w = ctrl.process(sensor, t, pose=pose_arr, path_distance=path)
        rows.append((t, rx, ry, ryaw, v, w, dict(ctrl.last_debug),
                     ctrl.last_behavior_path))
        if follow:
            rx, ry, ryaw = (float(pose_arr[0]), float(pose_arr[1]),
                            float(pose_arr[2]))
        else:
            rx += v * np.cos(ryaw) * DT
            ry += v * np.sin(ryaw) * DT
            ryaw += w * DT
        path += abs(v) * DT
        i += 1
    return rows, ctrl, params


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------

def reverse_starts(rows):
    """(t, x, y, rn) of each executed reverse start (first frame per rn,
    from the rec/rn debug keys -- the rn counter increments only on
    actual _start_reverse calls)."""
    starts, seen = [], set()
    for (t, x, y, yaw, v, w, d, bp) in rows:
        if d.get("rec") == 1 and d.get("rn") not in (None, "-") \
                and d.get("rn") not in seen:
            seen.add(d.get("rn"))
            starts.append((t, x, y, d.get("rn")))
    return starts


def start_spread(starts):
    if len(starts) < 2:
        return 0.0
    xs = np.array([[s[1], s[2]] for s in starts])
    return float(np.max(np.linalg.norm(xs - xs[0], axis=1)))


def debug_frames(rows, key, val=1):
    return [(t, i) for i, (t, *_rest) in enumerate(rows)
            if rows[i][6].get(key) == val]


def spin_like_frames(rows):
    """Frames with a stand-rotation command shape (|v| < 0.05, |w| > 0.05).
    The existing spin escape produces these; the candidate must add
    NONE of its own."""
    return [(t, i) for i, (t, _x, _y, _yaw, v, w, _d, _bp)
            in enumerate(rows) if abs(v) < 0.05 and abs(w) > 0.05]


def reverse_run_spans(rows):
    """Consecutive rec==1 frame runs (frames, per span)."""
    spans, cur = [], 0
    for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows:
        cur = cur + 1 if d.get("rec") == 1 else 0
        if cur:
            spans.append(cur)
    return spans


def strip_rl(rows):
    """Rows with the candidate debug keys removed (OFF comparison)."""
    out = []
    for (t, x, y, yaw, v, w, d, bp) in rows:
        out.append((t, x, y, yaw, v, w,
                    {k: val for k, val in d.items() if k not in RL_KEYS},
                    bp))
    return out


def _slot_eq(x, y):
    """Scalar equality that is NaN-tolerant: a NaN slot equals the
    other run's NaN slot (the NaN-pose comparison, T6.2)."""
    return x == y or (x != x and y != y)


def _dict_eq(d1, d2):
    """NaN-tolerant debug-dict equality (same keys, slot-equal leaves)."""
    if d1.keys() != d2.keys():
        return False
    for k, v1 in d1.items():
        v2 = d2[k]
        if isinstance(v1, dict) or isinstance(v2, dict):
            if not _dict_eq(v1, v2):
                return False
        elif not _slot_eq(v1, v2):
            return False
    return True


def runs_identical(a, b, tol=0.0):
    """Frame-exact equality of two row lists (commands, poses, stripped
    debug content, behaviour path).  ``tol`` is a float tolerance on the
    (v, w) pair for cross-version comparisons; the default is bit-exact.
    NaN slots are compared NaN-tolerantly (a NaN row coordinate in both
    runs -- the NaN-pose scene -- is identity, not a mismatch)."""
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if not all(_slot_eq(x, y) for x, y in zip(ra[0:4], rb[0:4])):
            return False
        if tol:
            if max(abs(ra[4] - rb[4]), abs(ra[5] - rb[5])) > tol:
                return False
        else:
            if not _slot_eq(ra[4], rb[4]) or not _slot_eq(ra[5], rb[5]):
                return False
        if not _dict_eq(ra[6], rb[6]) or not _slot_eq(ra[7], rb[7]):
            return False
    return True


# ---------------------------------------------------------------------------
# T1 — the synthetic red loop: OFF pins the baseline, ON breaks it
# ---------------------------------------------------------------------------

class T1ReproRedToGreen(unittest.TestCase):
    T_END = 25.0

    def _run(self, on):
        try:
            rows, ctrl, params = run_loop(self.T_END,
                                          rankloop_memory_enable=on)
        except TypeError as exc:
            self.fail("base 0303b66: %s (the candidate kwarg is T3)" % exc)
        return rows, ctrl, params

    def test_off_baseline_pins_diagnosis_red(self):
        rows, _ctrl, params = self._run(False)
        starts = reverse_starts(rows)
        # The diagnosis red baseline, bit-pinned:
        self.assertEqual(len(rows), 251,
                         "OFF baseline must run 251 frames in 25 s")
        self.assertEqual(len(starts), 3,
                         "OFF baseline must show the 3-reverse loop")
        self.assertEqual([s[3] for s in starts], [1, 2, 3])
        t1, x1, y1, _ = starts[0]
        t2, x2, y2, _ = starts[1]
        t3, x3, y3, _ = starts[2]
        self.assertTrue(6.7 <= t1 <= 7.1, "start 1 at ~6.9 s, got %s" % t1)
        self.assertTrue(14.1 <= t2 <= 14.5, "start 2 at ~14.3 s, got %s" % t2)
        self.assertTrue(21.7 <= t3 <= 22.1, "start 3 at ~21.9 s, got %s" % t3)
        self.assertAlmostEqual(x1, 4.00, delta=0.02)
        self.assertAlmostEqual(x2, 3.99, delta=0.02)
        self.assertAlmostEqual(x3, 3.99, delta=0.02)
        self.assertAlmostEqual(y1, -0.12, delta=0.02)
        self.assertAlmostEqual(y2, -0.14, delta=0.02)
        self.assertAlmostEqual(y3, -0.14, delta=0.02)
        self.assertLessEqual(start_spread(starts), 0.03,
                             "OFF starts must sit in a 0.027 m spread")
        # The red signature: no net progress over the whole run.
        self.assertLess(rows[-1][1] - starts[0][1], 2.0)
        # No spin, no escape in the OFF loop (the loop is hold/reverse only):
        self.assertEqual(len(spin_like_frames(rows)), 0)
        # OFF: no candidate keys, ever.
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows:
            for k in RL_KEYS:
                self.assertNotIn(k, d)

    def test_on_breaks_the_loop_on_the_third_attempt(self):
        rows, ctrl, params = self._run(True)
        starts = reverse_starts(rows)
        # The first two starts run exactly like the baseline ...
        self.assertEqual(len(starts), 2,
                         "ON: the 3rd identical reverse must NOT be "
                         "executed (baseline executes 3 in 25 s)")
        self.assertEqual([s[3] for s in starts], [1, 2])
        off_rows, _c, _p = self._run(False)
        off_starts = reverse_starts(off_rows)
        self.assertAlmostEqual(starts[0][0], off_starts[0][0], delta=0.15)
        self.assertAlmostEqual(starts[0][1], off_starts[0][1], delta=0.02)
        self.assertAlmostEqual(starts[1][0], off_starts[1][0], delta=0.15)
        self.assertAlmostEqual(starts[1][1], off_starts[1][1], delta=0.02)
        # ... and the third attempt is replaced by the candidate:
        wait_frames = debug_frames(rows, "rlx", 3)
        self.assertTrue(wait_frames,
                        "ON: the vetoed 3rd attempt must take the bounded "
                        "wait (rlx=3) in this static corridor")
        t_veto = wait_frames[0][0]
        self.assertTrue(21.5 <= t_veto <= 22.5,
                        "the wait must latch at the 3rd attempt (~21.9 s), "
                        "got %.1f" % t_veto)
        for (t, i) in wait_frames:
            d = rows[i][6]
            self.assertEqual(d.get("rl"), 1, "wait frame must carry rl=1")
            self.assertEqual(d.get("rln"), 2,
                             "wait frame must report the two executed "
                             "starts at the anchor (rln=2)")
            self.assertEqual(rows[i][4], 0.0)
            self.assertEqual(rows[i][5], 0.0)
        # The banned 3rd attempt does not bump rn:
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows:
            self.assertNotEqual((d.get("rec"), d.get("rn")), (1, 3),
                                "a banned 3rd attempt must not increment rn")
        # No new spin, no command outside the existing envelopes:
        for (t, _x, _y, _yaw, v, w, _d, _bp) in rows:
            self.assertLessEqual(abs(v), 3.0 + 1e-9)
            self.assertLessEqual(abs(w), params.max_turn_rate + 1e-9)
        self.assertEqual(len(spin_like_frames(rows)), 0,
                         "ON must add no stand-rotation of its own")


# ---------------------------------------------------------------------------
# T2 — third visit not identical; budget/timeout/cooldown untouched
# ---------------------------------------------------------------------------

class T2ThirdVisitNotIdentical(unittest.TestCase):
    T_END = 25.0

    def test_first_two_runs_like_baseline_third_vetoed(self):
        rows, _ctrl, params = run_loop(
            self.T_END, rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2])
        # The reverse start command is the existing straight reverse
        # (unchanged) for the first two starts:
        for (t, x, y, rn) in starts:
            i = next(i for i, r in enumerate(rows)
                     if r[6].get("rec") == 1 and r[6].get("rn") == rn)
            self.assertEqual(rows[i][4], -params.recovery_reverse_speed)
            self.assertEqual(rows[i][5], 0.0)
        # The budget is unchanged: no reverse span longer than the
        # existing recovery_reverse_time window (1.4 s = 14 frames + 1
        # tolerance frame for the expiry comparison).
        for span in reverse_run_spans(rows):
            self.assertLessEqual(
                span, int(round(params.recovery_reverse_time / DT)) + 1,
                "a reverse run must never outlast the existing budget")
        # Cooldown between starts (the existing 0.5 s gate):
        self.assertGreaterEqual(starts[1][0] - starts[0][0],
                                params.recovery_cooldown)

    def test_third_attempt_frame_is_the_veto_not_a_reverse(self):
        rows, _ctrl, _params = run_loop(
            self.T_END, rankloop_memory_enable=True)
        off_rows, _c, _p = run_loop(self.T_END)
        off_starts = reverse_starts(off_rows)
        t_veto = off_starts[2][0]  # baseline 3rd attempt time (~21.9)
        i = int(round(t_veto / DT))
        d = rows[i][6]
        self.assertEqual(rows[i][4], 0.0,
                         "the vetoed attempt must not issue a reverse")
        self.assertEqual(rows[i][5], 0.0)
        self.assertNotEqual(d.get("rn"), 3,
                            "the veto must not count as a 3rd reverse")
        self.assertEqual(d.get("rln"), 2)
        self.assertEqual(d.get("rlx"), 3)
        self.assertEqual(rows[i][7], ("HOLD", "rl_wait"))


# ---------------------------------------------------------------------------
# T3 — extended reverse only when the rear is clear
# ---------------------------------------------------------------------------

class T3ExtendedReverseRearClear(unittest.TestCase):
    T_END = 25.0

    def test_rear_blocked_no_reverse_at_all(self):
        """Rear post (0.5 m) for the whole run: every reverse attempt
        aborts (existing AB path); the candidate must stay inert (it can
        only act when the budget is > 0)."""
        rows_on, _ctrl, _p = run_loop(
            self.T_END, robot_pts_fn=lambda t: _rear_post(),
            rankloop_memory_enable=True)
        rows_off, _c2, _p2 = run_loop(
            self.T_END, robot_pts_fn=lambda t: _rear_post())
        for rows in (rows_on, rows_off):
            self.assertEqual(len(reverse_starts(rows)), 0,
                             "a blocked rear must never allow a reverse")
            self.assertTrue(debug_frames(rows, "rb"),
                             "the existing rear abort (rb) must fire")
        # ON == OFF frame-exact (the candidate is inert behind the abort):
        self.assertTrue(runs_identical(strip_rl(rows_on), rows_off))
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows_on:
            self.assertEqual(d.get("rlx"), 0,
                             "no wait/alt while every attempt aborts")
            self.assertEqual(d.get("rln"), 0,
                             "no executed start -> the anchor never latches")

    def test_rear_blocked_at_third_attempt(self):
        """The rear post appears at t = 21.5 s, during the approach to
        the 3rd attempt (~21.9 s): the first two reverses run, the 3rd
        attempt takes the UNCHANGED rear abort in BOTH runs (existing
        AB path, safety partition in front of the candidate; the OFF
        baseline aborts it too -- budget <= 0 -> no 3rd reverse)."""
        rows_on, _ctrl, _p = run_loop(
            self.T_END,
            robot_pts_fn=lambda t: _rear_post() if t >= 21.5 else None,
            rankloop_memory_enable=True)
        rows_off, _c2, _p2 = run_loop(
            self.T_END,
            robot_pts_fn=lambda t: _rear_post() if t >= 21.5 else None)
        starts_on = reverse_starts(rows_on)
        starts_off = reverse_starts(rows_off)
        self.assertEqual([s[3] for s in starts_on], [1, 2])
        self.assertEqual([s[3] for s in starts_off], [1, 2],
                         "the OFF baseline ALSO aborts the 3rd attempt "
                         "(existing rear-abort path, budget <= 0)")
        # The 3rd attempt (baseline time ~21.9) aborts identically ON:
        i_post = int(round(21.5 / DT))
        i3 = next(i for i in range(i_post, len(rows_off))
                  if rows_off[i][6].get("rb") == 1)
        self.assertGreater(rows_off[i3][0], 21.4)
        self.assertLess(rows_off[i3][0], 23.0)
        self.assertEqual(rows_on[i3][6].get("rb"), 1,
                         "ON: the 3rd attempt must take the existing "
                         "rear abort (rb=1)")
        self.assertNotEqual((rows_on[i3][6].get("rec"),
                             rows_on[i3][6].get("rn")), (1, 3))
        # Identical from the post appearance on (commands + non-rl debug):
        self.assertTrue(runs_identical(strip_rl(rows_on[i_post:]),
                                       rows_off[i_post:]))


# ---------------------------------------------------------------------------
# T4 — alt course / outside offset: existing arcs only, no spin
# ---------------------------------------------------------------------------

class T4AltCourseNoSpin(unittest.TestCase):
    T_END = 30.0

    def test_planner_bias_only_with_free_qualifying_arc(self):
        """Seam level: in the fully blocked corridor no outside arc has
        forward permission -> the one-shot preference must NOT change the
        arc choice (and must not be consumed).  With a free outside arc it
        must pick it (one-shot) and the issued command stays a forward
        drive (never a stand rotation).

        The scene is the closed-loop STOP geometry: the robot stands
        1.0 m in front of the wall (pose (4.0, 0.0, 0.0), wall at
        x = 5.0) exactly like the loop's stop pose (x = 3.997) -- at the
        origin the wall sits 5 m ahead and the planner never stops, so
        the seam cannot be exercised.  World-locked clouds are streamed
        into the robot frame at that pose."""
        ctrl, params = make_controller(True)
        pose = np.array([4.0, 0.0, 0.0])
        blocked = sensor_frame(np.vstack(
            (ground_cloud(),
             world_to_robot(corridor_world(), 4.0, 0.0, 0.0))))
        # Warm the planner up on the blocked corridor (it stops):
        for i in range(3):
            ctrl.process(blocked, i * DT, pose=pose,
                         path_distance=120.0)
        ctrl.process(blocked, 0.3, pose=pose, path_distance=120.0)
        k_blocked_off = ctrl.last_debug["k"]
        ctrl._rl_alt_pending = True
        ctrl.process(blocked, 0.4, pose=pose, path_distance=120.0)
        self.assertEqual(ctrl.last_debug["k"], k_blocked_off,
                         "no free outside arc -> no bias, no consumption")
        self.assertTrue(ctrl._rl_alt_pending,
                        "the one-shot must not be consumed without a "
                        "qualifying arc")
        # A gap in the front blockage (y in (-0.4, 1.0)) opens free
        # left-side arcs (the blocked corridor freed none): the outside
        # rule (baseline straight, larger rotational clearance on the
        # gap side) must prefer the best of those existing arcs.
        gapped = corridor_world_with_gaps(-0.4, 1.0)
        gapped_cloud = sensor_frame(
            np.vstack((ground_cloud(),
                       world_to_robot(gapped, 4.0, 0.0, 0.0))))
        v, w = ctrl.process(gapped_cloud, 0.5, pose=pose,
                            path_distance=120.0)
        k_alt = ctrl.last_debug["k"]
        self.assertGreater(k_alt, 0.0,
                           "the outside preference must pick a LEFT arc "
                           "(k > 0), got k=%s" % k_alt)
        self.assertNotEqual(k_alt, k_blocked_off,
                            "the arc choice must change when a free "
                            "candidate exists")
        self.assertFalse(ctrl._rl_alt_pending,
                         "the one-shot must be consumed after use")
        self.assertGreater(v, 0.05,
                           "the alt arc must issue a forward drive")
        self.assertNotEqual(w, 0.0,
                            "a curved arc must issue its w = k*v steering")
        self.assertGreaterEqual(abs(w), 1e-6)
        self.assertLessEqual(abs(v), params.max_speed + 1e-9)
        self.assertLessEqual(abs(w), params.max_turn_rate + 1e-9)
        # One-shot: the next frame (no pending) takes the plain baseline:
        v2, w2 = ctrl.process(gapped_cloud, 0.6, pose=pose,
                             path_distance=120.0)
        k_base = ctrl.last_debug["k"]
        self.assertEqual((v2, w2) != (0.0, 0.0), True)

    def test_gap_scene_escape_and_no_spin(self):
        """Closed loop: the wall gap (left + right outer stubs kept) opens
        at t = 22.5 s, during the candidate wait latched at the 3rd
        attempt (~21.9 s).  Both OFF and ON escape the loop; ON must use
        the one-shot outside arc (rlx=2 on the first forward frame) and
        never a stand rotation."""
        def wall(t, rx, ry, ryaw):
            if t < 22.5:
                return corridor_world()
            return corridor_world_with_gaps(-1.0, 1.0)

        rows_on, _ctrl, _p = run_loop(self.T_END, wall_fn=wall,
                                     rankloop_memory_enable=True)
        starts = reverse_starts(rows_on)
        self.assertEqual([s[3] for s in starts], [1, 2],
                         "the gap scene must loop twice before the gate")
        alt_frames = debug_frames(rows_on, "rlx", 2)
        wait_frames = debug_frames(rows_on, "rlx", 3)
        self.assertTrue(wait_frames, "the 3rd attempt must wait")
        self.assertTrue(alt_frames,
                        "the first forward frame after the gap must take "
                        "the outside arc (rlx=2)")
        self.assertLess(alt_frames[0][0], wait_frames[-1][0] + 2.0,
                        "the alt arc must come right after the wait")
        for (t, i) in alt_frames:
            v, w = rows_on[i][4], rows_on[i][5]
            self.assertGreater(v, 0.05,
                               "rlx=2 must be a forward arc, not a stop")
            self.assertNotIn((abs(v) < 0.05 and abs(w) > 0.05), (True,))
        # No stand rotation anywhere (the spin escape is not reachable
        # in this scene; the candidate adds none of its own):
        self.assertEqual(len(spin_like_frames(rows_on)), 0)
        # The robot escapes the corridor (past the wall plane):
        self.assertGreater(rows_on[-1][1], WALL_X + 1.0,
                           "ON must drive through the gap out of the "
                           "corridor")


# ---------------------------------------------------------------------------
# T5 — memory reset only on true forward progress
# ---------------------------------------------------------------------------

class T5MemoryReset(unittest.TestCase):
    def _scene(self, reblock_x, t_end=26.0):
        """Loop wall until 8.5 s, open until 9.3 s (the robot creeps
        ~1.06 m past the anchor), then re-block at ``reblock_x``."""
        def wall(t, rx, ry, ryaw):
            if t < 8.5:
                return corridor_world()
            if t < 9.3:
                return np.empty((0, 3))
            return corridor_world(wall_x=reblock_x)
        return wall

    def test_short_progress_does_not_reset(self):
        """The robot re-blocks only 1.06 m past the anchor (<= 1.3 m): the
        memory must SURVIVE, so the third attempt at the old spot is still
        vetoed (rln=2 wait) -- 1.06 m of progress is not a reset."""
        rows, _ctrl, _p = run_loop(
            26.0, wall_fn=self._scene(reblock_x=5.5),
            rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        # Two starts: the first at the original anchor (~4.0), the second
        # at the re-block spot (~4.6, within 1.3 m -> re-affirm, hits=2):
        self.assertEqual([s[3] for s in starts], [1, 2])
        self.assertLess(math.hypot(starts[1][1] - starts[0][1],
                                   starts[1][2] - starts[0][2]),
                        1.3 + 1e-9)
        wait_frames = debug_frames(rows, "rlx", 3)
        self.assertTrue(wait_frames,
                        "the surviving memory must veto the 3rd attempt")
        for (t, i) in wait_frames:
            self.assertEqual(rows[i][6].get("rln"), 2)
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows:
            self.assertNotEqual((d.get("rec"), d.get("rn")), (1, 3))

    def test_true_progress_resets(self):
        """The re-block sits 2.5 m past the anchor (> 1.3 m): the memory
        must reset during the forward creep and the second episode starts
        fresh -- the run's 3rd reverse is only the 2nd start of the new
        episode and executes, while the 4th attempt (3rd at the new spot)
        is vetoed later in the run."""
        rows, ctrl, _p = run_loop(
            30.0, wall_fn=self._scene(reblock_x=6.5),
            rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2, 3],
                         "after a >1.3 m forward progress the memory is "
                         "reset: the run's 3rd reverse is only the 2nd "
                         "start of the new episode and must execute")
        # The reset happened while driving forward past the old anchor:
        first, second, third = starts[0], starts[1], starts[2]
        self.assertGreater(math.hypot(second[1] - first[1],
                                       second[2] - first[2]), 1.3,
                           "the episode gap must exceed the reset "
                           "progress (1.3 m)")
        # The memory re-arms at the new spot: the 4th attempt (the 3rd
        # start of the new episode) lands inside the run and is vetoed
        # AFTER the 3rd start (the 2nd start ran untouched):
        wait_frames = debug_frames(rows, "rlx", 3)
        self.assertTrue(wait_frames,
                        "the re-armed memory must veto the 3rd-at-new-"
                        "spot attempt")
        # The rln debug reports the new episode after the reset:
        i2 = int(round(second[0] / DT))
        self.assertEqual(rows[i2][6].get("rln"), 1,
                         "the 2nd start latches the new episode anchor "
                         "(hits restart at 1)")
        i3 = int(round(third[0] / DT))
        self.assertEqual(rows[i3][6].get("rln"), 2,
                         "the 3rd start re-affirms the new spot")
        for (_t, i) in wait_frames:
            self.assertGreater(i, i3,
                                "no veto before the 3rd-at-new-spot "
                                "attempt (the 2nd start must run)")
            self.assertEqual(rows[i][6].get("rln"), 2)
        i_mid = int(round(10.5 / DT))  # post-reset, pre-2nd-episode
        self.assertEqual(rows[i_mid][6].get("rln"), 0,
                         "a >1.3 m forward progress must clear the "
                         "memory (rln=0)")
        self.assertEqual(rows[i_mid][6].get("rl"), 0)


# ---------------------------------------------------------------------------
# T6 — fail-open and no false triggers
# ---------------------------------------------------------------------------

class T6FailOpenNoFalseTrigger(unittest.TestCase):
    def _no_odom_rows(self, on):
        def pose_fn(t):
            return (3.0 * 0.0, 0.0, 0.0)  # placeholder, not used
        rows, _ctrl, _p = run_loop(
            25.0, pose=None, rankloop_memory_enable=on)
        return rows

    def test_no_odom_baseline_identical(self):
        """pose=None for every frame: the candidate must fail open and
        the ON trajectory must stay frame-exact on the OFF baseline
        (the loop itself still runs -- the stuck/hold/reverse chain is
        command-based, not pose-based)."""
        rows_on = self._no_odom_rows(True)
        rows_off = self._no_odom_rows(False)
        self.assertTrue(runs_identical(strip_rl(rows_on), rows_off),
                        "no-odom ON must be bit-exact on the OFF "
                        "baseline")
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows_on:
            self.assertEqual(d.get("rl"), 0,
                             "no valid odom -> the memory must be "
                             "discarded (rl=0)")
            self.assertEqual(d.get("rlx"), 0)
            self.assertEqual(d.get("rln"), 0)

    def test_nan_pose_baseline_identical(self):
        """NaN pose on every frame: the candidate must fail open and the
        ON run must stay frame-exact on the OFF baseline. Both runs
        disable recovery_orbit_yaw_enable (a pre-existing baseline
        crash: _multi_scale_orbit does math.floor on the NaN chord;
        out of C3 scope, OFF path stays untouched) so the NaN pose
        flows only through the pose-optional paths."""
        ep = {"recovery_orbit_yaw_enable": False}
        rows_on, _c1, _p1 = run_loop(
            25.0, pose=np.array([float("nan")] * 3),
            rankloop_memory_enable=True, extra_params=ep)
        rows_off, _c2, _p2 = run_loop(
            25.0, pose=np.array([float("nan")] * 3), extra_params=ep)
        self.assertTrue(runs_identical(strip_rl(rows_on), rows_off),
                        "NaN-pose ON must be bit-exact on the OFF "
                        "baseline")
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows_on:
            self.assertEqual(d.get("rl"), 0)
            self.assertEqual(d.get("rln"), 0)

    def test_single_reverse_no_trigger(self):
        """The wall opens after the FIRST reverse: one start in 25 s.
        The candidate may store the anchor but must never act (no wait,
        no alt, no 3rd attempt possible)."""
        def wall(t, rx, ry, ryaw):
            if t < 8.5:
                return corridor_world()
            return np.empty((0, 3))
        rows, _ctrl, _p = run_loop(25.0, wall_fn=wall,
                                   rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1])
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 0)
        self.assertEqual(len(debug_frames(rows, "rlx", 2)), 0)
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in rows:
            self.assertLessEqual(d.get("rln", 0), 1,
                                 "one executed start -> at most hits=1")

    def test_quiet_double_reverse_no_trigger(self):
        """The 14/32 signature: the wall opens after the SECOND reverse
        (~15.7 s): two starts at the same spot, then the robot escapes
        before the 3rd attempt window (~21.9 s).  The quiet double must
        run untouched (the trigger needs a THIRD attempt, which never
        comes once the escape beats the recovery cycle)."""
        def wall(t, rx, ry, ryaw):
            if t < 16.5:
                return corridor_world()
            return np.empty((0, 3))
        rows, _ctrl, _p = run_loop(25.0, wall_fn=wall,
                                   rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        # The wall opens late enough that the run ends with exactly two
        # starts at the same spot (the 3rd attempt would land ~21.9 s,
        # after the escape):
        self.assertEqual([s[3] for s in starts], [1, 2])
        self.assertLess(start_spread(starts), 1.3)
        # The second start executed as a plain reverse:
        i2 = int(round(starts[1][0] / DT))
        self.assertEqual(rows[i2][6].get("rec"), 1)
        self.assertEqual(rows[i2][6].get("rn"), 2)
        # No candidate action anywhere:
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 0)
        self.assertEqual(len(debug_frames(rows, "rlx", 2)), 0)
        # And the run is command-identical to the OFF baseline:
        rows_off, _c2, _p2 = run_loop(25.0, wall_fn=wall)
        self.assertTrue(runs_identical(strip_rl(rows), rows_off))

    def test_distant_double_reanchors(self):
        """The 2nd start sits 4.0 m past the first anchor: it re-anchors
        (hits restart at 1) and the 3rd start re-affirms the new spot
        (hits=2); the 4th attempt -- the 3rd at the new spot -- falls
        past the run end, so no veto fires in the run."""
        # Wall 1 at x=5 until 8.5 s; open 8.5-9.3 s; wall 2 at x=9.0
        # (5.0 m past the first anchor) from 9.3 s on:
        def wall(t, rx, ry, ryaw):
            if t < 8.5:
                return corridor_world()
            if t < 9.3:
                return np.empty((0, 3))
            return corridor_world(wall_x=9.0)
        rows, _ctrl, _p = run_loop(30.0, wall_fn=wall,
                                   rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2, 3],
                         "the 3rd start (2nd at the new spot) executes; "
                         "only the 4th attempt would be vetoed")
        gap12 = math.hypot(starts[1][1] - starts[0][1],
                           starts[1][2] - starts[0][2])
        self.assertGreater(gap12, 1.3 + 1e-9,
                           "the episode gap must sit > 1.3 m apart")
        gap23 = math.hypot(starts[2][1] - starts[1][1],
                           starts[2][2] - starts[1][2])
        self.assertLessEqual(gap23, 1.3 + 1e-9,
                             "the 2nd and 3rd starts must sit at the "
                             "same new spot")
        i2 = int(round(starts[1][0] / DT))
        self.assertEqual(rows[i2][6].get("rln"), 1,
                         "after the re-anchor the hit count restarts at 1")
        i3 = int(round(starts[2][0] / DT))
        self.assertEqual(rows[i3][6].get("rln"), 2,
                         "the 3rd start re-affirms the new spot")
        # The 4th attempt (3rd at the new spot) falls past the run end:
        # no veto anywhere in the run:
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 0)


# ---------------------------------------------------------------------------
# T7 — OFF byte/bit identity and the switch wiring
# ---------------------------------------------------------------------------

class T7OffByteBitIdentical(unittest.TestCase):
    def test_off_deterministic_and_key_order(self):
        a, _c1, _p1 = run_loop(25.0)
        b, _c2, _p2 = run_loop(25.0)
        self.assertTrue(runs_identical(a, b),
                        "two OFF runs must be frame-exact identical")
        # OFF key order: the candidate keys must not appear, and the
        # recovery keys must keep their pinned relative order on the
        # frames that carry them:
        order_suffix = ("rec", "rn", "rhold", "rb", "rc", "roy", "esc",
                        "escx")
        for (_t, _x, _y, _yaw, _v, _w, d, _bp) in a:
            for k in RL_KEYS:
                self.assertNotIn(k, d)
            present = [k for k in d if k in order_suffix]
            want = [k for k in order_suffix if k in d]
            self.assertEqual(present, want,
                             "OFF recovery debug key order drifted: %r"
                             % present)

    def test_params_asdict_unchanged(self):
        """The switch must stay OUTSIDE ControllerParams: the pinned
        89-field asdict (characterization structure gate) stays intact."""
        f = dataclasses.fields(core.ControllerParams)
        self.assertEqual(len(f), 89,
                         "ControllerParams must stay 89 fields")
        names = [x.name for x in f]
        for bad in ("rankloop_memory_enable", "rl", "rlx", "rln"):
            self.assertNotIn(bad, names)

    def test_constructor_kwarg_default_off(self):
        c1 = core.ControllerCore(core.LidarMount(), core.ControllerParams())
        self.assertFalse(getattr(c1, "_rl_enable", True),
                         "the memory must default OFF")
        c2 = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            rankloop_memory_enable=False)
        self.assertFalse(c2._rl_enable)

    def test_racer_declares_switch_outside_params(self):
        """racer.py must declare the ROS parameter OUTSIDE the
        ControllerParams(...) call (default False) and hand it to the
        ControllerCore constructor -- AST check, no ROS needed."""
        tree = ast.parse((REPO / "scripts" / "racer.py").read_text())
        params_call = None
        core_call = None
        declared = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if (isinstance(tgt, ast.Attribute)
                        and tgt.attr == "params"
                        and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "ControllerParams"):
                    params_call = node.value
                if (isinstance(tgt, ast.Attribute)
                        and tgt.attr == "controller"
                        and isinstance(node.value, ast.Call)):
                    core_call = node.value
        self.assertIsNotNone(params_call, "racer.py lost its params")
        self.assertIsNotNone(core_call, "racer.py lost its controller")
        # Not a keyword of the ControllerParams call:
        self.assertFalse(
            any(kw.arg == "rankloop_memory_enable"
                for kw in params_call.keywords),
            "the switch must NOT be a ControllerParams field")
        # Declared as its own parameter, default False:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "declare_parameter":
                if node.args and node.args[0].value == \
                        "rankloop_memory_enable":
                    declared = node
        self.assertIsNotNone(
            declared, "racer.py must declare rankloop_memory_enable")
        self.assertEqual(
            ast.literal_eval(declared.args[1]), False,
            "the ROS parameter default must be False")
        # ... and passed to the core constructor:
        self.assertTrue(
            any(kw.arg == "rankloop_memory_enable"
                for kw in core_call.keywords),
            "racer.py must pass the switch to ControllerCore")


# ---------------------------------------------------------------------------
# T8 — run_35 (seed 900135) fixture: the 180 s rankloop as a 60 s scene
# ---------------------------------------------------------------------------
# The series_556db run_35 (seed 900135, 914 m track) spent ~100 s of its
# 180 s in a tight rankloop: 8 executed reverse starts at nearly the same
# spot (rn=1,2,3,5,6,7,8,9; rn=4 the existing rear abort rb=1 rc=0.43),
# 16 rhold, esc=0, roy=0, k-clamp +/-0.35, free 0.5-1.75 stopped, and a
# late escape only via a forward arc (Score 147.349; the sheep variant
# of the same seed left the field, 147.391).  The fixture reproduces the
# symptom deterministically in the T-scene: the corridor stays closed for
# 55.0 s (seven full recovery cycles, every attempt from the 3rd on at the
# same spot) and opens at 55.0 s.  OFF loops until the gap (7+ starts, then
# escapes through it); ON vetoes the 3rd+ attempt at the anchor with the
# bounded 9.0 s waits on the existing hold, the gap cancels the active
# wait, and the one-shot outside arc (rlx=2) drives the robot out through
# the gap.  "Feld verlassen" is encoded as: the escape must leave the wall
# face (x > x_front) while staying on the corridor line (|y| small) --
# through the gap, not around the field.
#
# KLÄRUNG (follow-up 26.12.): T8 is a SYNTHETIC "künstlich-kein-Weg"
# fixture built from the run_35 signature -- NOT an image of a real
# open exit.  The gap opens at 55.0 s, inside OFF's last reverse
# budget, so the escape is gap-gated for both modes and the measured
# t_free is OFF = ON = 56.1 s (delta 0.0; the 55.0 s figure is the
# cancel frame, not the escape, and the ~1.1 s gap-to-escape offset is
# a fixture artifact, NOT an efficacy proof -- keine Schönfärbung).
# What T8 does pin: OFF stand 19.2 s (loop) vs ON stand 41.3 s (wait
# 33.1 s) -- the fixture converts OFF loop-stand into ON wait-stand
# while neither mode may free earlier.  The efficacy gate ("t_free
# deutlich runter in >=1 Fall, in keinem rauf") is measured on
# T10--T13 (Q18 replica scenes, see their headers).

class T8Run35Fixture(unittest.TestCase):
    T_END = 60.0
    GAP_T = 55.0
    X_FRONT = WALL_X + 2.1  # slab end, corridor_world() default

    def _wall(self):
        def wall(t, rx, ry, ryaw):
            if t < self.GAP_T:
                return corridor_world()
            return corridor_world_with_gaps(-1.0, 1.0)
        return wall

    def test_off_loops_until_the_gap(self):
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows)
        self.assertGreaterEqual(len(starts), 7,
                                "OFF must loop through the full 55 s "
                                "closed window (7+ recovery cycles)")
        self.assertEqual([s[3] for s in starts],
                         list(range(1, len(starts) + 1)),
                         "the OFF counter runs on (no veto without the "
                         "switch): every recovery cycle backs out")
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8,
                        "the loop tempo must sit on the pinned "
                        "25 s baseline (6.9 / 14.3)")
        for (t, _x, _y, _rn) in starts:
            self.assertLessEqual(t, 53.5,
                                 "no reverse after the gap window: OFF "
                                 "escapes forward once the gap opens "
                                 "(run_35 escaped late via a forward "
                                 "arc too)")
        i_esc = next(i for i, r in enumerate(rows)
                    if r[1] > self.X_FRONT)
        self.assertGreaterEqual(rows[i_esc][0], 54.5,
                                "the escape can only happen through the "
                                "gap (it opens at 55.0)")
        self.assertLessEqual(rows[i_esc][0], 57.5,
                            "the existing forward gap handling must "
                            "escape shortly after the gap opens")
        self.assertGreater(rows[-1][1], self.X_FRONT,
                           "OFF ends outside the wall face (escaped, "
                           "not still looping)")
        for k in RL_KEYS:
            self.assertNotIn(k, rows[i_esc][6])

    def test_on_vetoes_third_plus_and_escapes_via_gap(self):
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall(),
                                  rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2],
                         "ON must never run the 3rd reverse at the "
                         "anchor (run_35: rn up to 9)")
        # Each vetoed attempt is marked by the ("HOLD", "rl_wait")
        # transition; the bounded wait is the existing 9.0 s hold, so the
        # transitions sit 9.0 s apart until the gap cancels the active
        # wait:
        vt = [(t, i) for i, (t, *_r) in enumerate(rows)
              if rows[i][7] == ("HOLD", "rl_wait")]
        self.assertEqual(len(vt), 4,
                         "exactly the 3rd-6th attempts are vetoed "
                         "(~21.9/31.0/40.1/49.1); the 55.0 s gap "
                         "cancels the 4th wait")
        self.assertTrue(21.4 < vt[0][0] < 22.5)
        for (t1, _a), (t2, _b) in zip(vt, vt[1:]):
            self.assertAlmostEqual(t2 - t1, 9.0, delta=0.3, msg=(
                "each vetoed attempt takes the bounded 9.0 s hold "
                "(no Dauerschleife, no extra reverse)"))
        i0 = vt[0][1]
        i1 = next(i for i, (t, *_r) in enumerate(rows)
                 if rows[i][7] == ("DRIVE", "hold_cancel"))
        self.assertLess(i0, i1)
        self.assertGreaterEqual(rows[i1][0], self.GAP_T - 0.1,
                                "the wait can only be cancelled by the "
                                "forward gap (it opens at 55.0)")
        # The whole wait: frozen pose, (0, 0) commands, the wait flag on
        # every frame, memory latched with exactly the two executed
        # starts:
        x0, y0, yaw0 = rows[i0][1], rows[i0][2], rows[i0][3]
        for i in range(i0, i1):
            t, x, y, yaw, v, w, d, bp = rows[i]
            self.assertEqual((v, w), (0.0, 0.0))
            self.assertEqual((x, y, yaw), (x0, y0, yaw0),
                             "the robot must sit still for the whole "
                             "wait (no crawl, no spin)")
            self.assertEqual(d.get("rlx"), 3,
                             "the bounded wait latches on every frame")
            self.assertEqual(d.get("rl"), 1)
            self.assertEqual(d.get("rln"), 2,
                             "two executed starts at the anchor; the "
                             "banned 3rd never bumps the count")
            self.assertIn(bp, (("HOLD", "rl_wait"), ("HOLD", "hold")))
        # The banned 3rd attempt must not bump rn:
        self.assertEqual(max(r[6].get("rn", 0) for r in rows), 2)
        # Escape: the one-shot outside arc issued as a forward drive on
        # the cancel frame (rlx=2), near the corridor line (through the
        # gap, not around the field):
        t, x, y, yaw, v, w, d, bp = rows[i1]
        self.assertEqual(d.get("rlx"), 2,
                         "the one-shot outside arc must issue on the "
                         "cancel frame")
        self.assertGreater(v, 0.05)
        self.assertLess(abs(y), 1.0)
        # No in-place spin anywhere in the run:
        self.assertEqual(spin_like_frames(rows), [])
        # Past the wall face on the corridor line at the end (escaped,
        # not out of the field); the forward progress also reset the
        # memory (rl=0, rln=0 at the end):
        self.assertGreater(rows[-1][1], self.X_FRONT)
        self.assertLess(abs(rows[-1][2]), 2.0)
        self.assertEqual(rows[-1][6].get("rl"), 0)
        self.assertEqual(rows[-1][6].get("rln"), 0)

    def test_off_bit_exact_against_base(self):
        """Optional cross-check against the base 0303b66 scripts
        (RL_BASE_PKG -> scripts dir): the 60 s OFF run must stay
        frame-exact on the base core as well (C3 touched ON-gated code
        only)."""
        base = Path(os.environ.get("RL_BASE_PKG", "") or "").resolve()
        if not base.is_dir() or not (base / "core.py").is_file():
            self.skipTest(
                "RL_BASE_PKG unset / base 0303b66 scripts unavailable "
                "(the in-suite OFF pins cover identity otherwise)")
        import importlib  # noqa: E402
        import types as _types  # noqa: E402
        pkg = _types.ModuleType("rlbase_pkg")
        pkg.__path__ = [str(base)]
        sys.modules["rlbase_pkg"] = pkg
        try:
            bcore = importlib.import_module("rlbase_pkg.core")
            rows_ref, _c1, _p1 = run_loop(self.T_END,
                                           wall_fn=self._wall(),
                                           coremod=bcore)
        finally:
            for name in list(sys.modules):
                if name == "rlbase_pkg" or name.startswith("rlbase_pkg."):
                    del sys.modules[name]
        rows, _c2, _p2 = run_loop(self.T_END, wall_fn=self._wall())
        self.assertTrue(runs_identical(rows, rows_ref),
                        "the 60 s OFF run must stay bit-exact on the "
                        "base 0303b66 core")


# ---------------------------------------------------------------------------
# T9 — real exit at the 3rd attempt: immediate alternative drive (v0.6.1)
# ---------------------------------------------------------------------------
# Claude follow-up (26.12.): at the veto (3rd identical reverse at the
# anchor) the candidate must check the EXISTING planner grid of the veto
# frame itself: if a qualified outside arc (free > stop_distance, the
# existing side rule -- opposite of the last chosen curvature when it was
# curved, else the side with more forward-permitted arcs, tie left --
# existing parameters, no new threshold) is available NOW, the veto frame
# is the one-shot alternative drive ("DRIVE", "rl_alt", rlx=2, the
# existing free/speed law) -- no (0, 0) frame, no wait deadline.  The
# bounded 9.0 s wait applies only when NO qualified arc is available at
# the veto (the T8 closed-corridor case, unchanged).
#
# Scene: the T4.2 gap geometry (wall x = 5.0, gap y in (-1.0, 1.0)) with
# the gap opening at t = 21.85 s -- i.e. at the 3rd attempt (the OFF
# baseline runs its 3rd reverse at 21.9 s in this scene, pinned by the
# T1/T8 tempo): the veto frame already sees the open gap.  The "old"
# behaviour (veto frame (0, 0) HOLD + cancel on the following frame once
# the armed bias reaches the planner) still escapes, but it spends the
# veto frame standing; the required behaviour drives through on the veto
# frame itself.  The OFF baseline pins the scene facts (3rd reverse at
# ~21.9 s, escape ~24.6 s); the two ON tests assert the veto-frame drive
# and fail on the pre-change core (red) as on the base 0303b66 core
# (no kwarg -> TypeError).


class T9RealExitAtThirdAttempt(unittest.TestCase):
    T_END = 30.0
    GAP_T = 21.85  # open at the 3rd attempt (the 21.9 s veto frame sees it)

    def _wall(self):
        def wall(t, rx, ry, ryaw):
            if t < self.GAP_T:
                return corridor_world()
            return corridor_world_with_gaps(-1.0, 1.0)
        return wall

    def _third_attempt_time(self, rows_off):
        """The time OFF executes its 3rd reverse (the attempt the veto
        replaces) in this scene."""
        starts = reverse_starts(rows_off)
        self.assertEqual([s[3] for s in starts], [1, 2, 3],
                         "the OFF baseline must run all three reverses "
                         "before the gap is its escape (pinned tempo)")
        return starts[2][0]

    def test_off_baseline_pins_the_third_reverse_escape(self):
        """Baseline (red) pin: in this scene the OFF baseline runs the
        3rd reverse at the pinned tempo (~21.9 s) and escapes only after
        the reverse + the forward push through the gap (~24.6 s).  The
        pre-change candidate spent the veto frame standing (rlx=3,
        (0, 0)) and cancelled one frame later (probe at commit time:
        veto 21.9, cancel 22.0, escape 22.7); the required behaviour is
        the veto-frame drive itself (T9.2/T9.3).  On the base 0303b66
        core this pin still holds and the T9.2/T9.3 ON assertions fail
        there (the constructor kwarg does not exist) -- the TDD red."""
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows_off)
        self.assertEqual([s[3] for s in starts], [1, 2, 3],
                         "OFF must run all three reverses in this scene")
        self.assertTrue(21.4 < starts[2][0] < 22.4,
                        "the OFF 3rd reverse sits on the pinned tempo "
                        "(~21.9 s)")
        esc_off = next(r[0] for r in rows_off if r[1] > WALL_X + 1.0)
        self.assertGreater(esc_off, starts[2][0] + 1.5,
                            "OFF escapes only after the 3rd reverse ran "
                            "and the forward push took effect (~24.6 s)")
        self.assertLessEqual(esc_off, self.T_END - 1.0,
                             "the OFF escape must land inside the scene")

    def test_veto_frame_is_the_immediate_alternative_drive(self):
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        rows, _ctrl, _p = run_loop(
            self.T_END, wall_fn=self._wall(), rankloop_memory_enable=True)
        t3 = self._third_attempt_time(rows_off)
        i3 = int(round(t3 / DT))
        t, x, y, yaw, v, w, d, bp = rows[i3]
        # The 3rd reverse never runs (the veto replaces it):
        self.assertEqual([s[3] for s in reverse_starts(rows)], [1, 2])
        self.assertEqual(d.get("rec"), 0)
        self.assertNotEqual(d.get("rn"), 3)
        # AND: the veto frame itself is the one-shot outside arc issued
        # as a forward drive -- no (0, 0) frame, no wait latch:
        self.assertEqual(bp, ("DRIVE", "rl_alt"),
                         "the veto frame must BE the one-shot outside "
                         "arc drive (the old code took the bounded wait "
                         "here and cancelled one frame later)")
        self.assertGreater(v, 0.05,
                           "the immediate alternative drive must be a "
                           "forward drive (existing speed law)")
        self.assertNotEqual(w, 0.0,
                           "a curved outside arc must carry its w = k*v "
                           "steering")
        self.assertLessEqual(abs(v), _p.max_speed + 1e-9)
        self.assertLessEqual(abs(w), _p.max_turn_rate + 1e-9)
        self.assertEqual(d.get("rlx"), 2,
                         "the one-shot outside arc must mark its frame "
                         "(rlx=2)")
        self.assertEqual(d.get("rln"), 2,
                         "two executed starts at the anchor; the banned "
                         "3rd never bumps the count")
        # No bounded wait at all in this scene (a qualified arc was
        # available at the veto):
        self.assertEqual(debug_frames(rows, "rlx", 3), [],
                         "the real-exit case must never latch the "
                         "bounded 9.0 s wait")

    def test_escape_stand_and_false_triggers(self):
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        rows, _ctrl, _p = run_loop(
            self.T_END, wall_fn=self._wall(), rankloop_memory_enable=True)
        t3 = self._third_attempt_time(rows_off)
        # Escape through the gap shortly after the 3rd attempt:
        esc = next((r[0] for r in rows if r[1] > WALL_X + 1.0), None)
        self.assertIsNotNone(esc, "ON must escape the corridor in this "
                                  "scene (the gap is open at the veto)")
        self.assertLessEqual(esc, t3 + 1.5,
                            "ON must be through the gap within 1.5 s of "
                            "the 3rd attempt (old: +0.8 s, the new "
                            "veto-frame drive stays on that budget)")
        esc_off = next((r[0] for r in rows_off
                       if r[1] > WALL_X + 1.0), None)
        self.assertIsNotNone(esc_off,
                             "the OFF baseline escapes in this scene "
                             "(3rd reverse, then forward through the "
                             "gap): the scene is a fair t_free case")
        self.assertLessEqual(esc, esc_off - 1.0,
                             "ON t_free must be clearly below OFF t_free "
                             "(the 3rd reverse + its stand is replaced "
                             "by the immediate outside arc)")
        # Kontakt/Fehltrigger 0: no rear abort, no spin escape, no
        # in-place spin, no 3rd/4th reverse anywhere:
        self.assertEqual(debug_frames(rows, "rb"), [])
        self.assertEqual(debug_frames(rows, "esc"), [])
        self.assertEqual(debug_frames(rows, "escx"), [])
        self.assertEqual(spin_like_frames(rows), [],
                         "the candidate adds no stand rotation")
        self.assertEqual([s[3] for s in reverse_starts(rows)], [1, 2],
                         "only the two quiet singles run (the 3rd is the "
                         "immediate outside arc)")


# ---------------------------------------------------------------------------
# T10--T13 — Q18 replica scenes (run_05/12/15/25): the acceptance gate
# ---------------------------------------------------------------------------
# Claude follow-up (26.12.): BEFORE the Gazebo measurement the offline
# closed-loop fixtures must show t_free clearly down in >=1 of the five
# cases (run_25/05/15/12/35) and up in none; stand proxy vs the 29 s
# Q18 mean (failures.py `still` metric, Q18 mean 28.9 s / median 24.5
# s; per case run_05 35 s, run_12 87 s, run_15 68 s, run_25 76 s).
#
# These four scenes are minimal static encodings of the 1 Hz Q18
# telemetry signatures (series_0a3eb; run_35 = T8):
#
#   T10 (run_05): 9 reverse starts in the log; the last six form one
#       cluster at one spot (122.6-152.1 s at y~45.3-47.0 m, plus
#       169.8), escape 170.9 = 1.1 s after the cluster's last start.
#       Replica: single anchor at the pinned 7.4 s tempo (6 starts
#       6.9-44.4 s), gap (y in (-1, 1)) opens at 45.0 s = inside OFF's
#       last reverse budget.  The log's two earlier isolated starts
#       (8.5/84.9 s, >100 m away) and its irregular tempo (7.4-11.5 s,
#       3-5 m drift) are not statically reproducible: single anchor at
#       fixed tempo = conservative upper bound on the veto count.
#       Documented, not tuned.
#   T11 (run_12): two spots: wall A (6 starts 26.1-74.0 s) + wall B (1
#       start 91.7 s), escape 92.7 = 1.0 s after the B start.  Replica:
#       two front blockages (A x=5.0, B x=25.0); gap A opens at 44.9 s
#       (6th A start +1.0), gap B at 58.8 s (1st B start +1.0).
#   T12 (run_15): 7 starts (79.2-178.2 s) at one spot, NO escape within
#       180 s -> censored.  Replica: fully closed corridor, 100 s scene
#       -- the least-invented encoding (no gap at all).
#   T13 (run_25): 14 starts in 3 phases; 12 consecutive at the spot
#       (36.7-117.6 s, ~5 m drift), escape 118.7 = 1.1 s after 117.6.
#       Replica: single anchor, 13 starts (6.9-96.8 s), gap opens at
#       96.8 s (= the 13th start).
#
# Gate read (rankloop_v06_spec.md, offline_replay_census.md):
# "deutlich runter" = ON t_free <= OFF t_free - 1.0 s (one banned
# reverse minus phase offset, the structural minimum per episode);
# "rauf" (dark red) = ON t_free >= OFF t_free + 1.0 s.  T12 is
# censored for both modes -> "equal, not freed".  Measured: T10 -1.3
# s, T11 -1.4 s, T13 -1.9 s (3/5 clearly down), T8 0.0 s (separated
# fixture, see its header), T12 censored.  Kontakt/Fehltrigger 0
# everywhere (rb/esc/escx/spin frames, no 3rd-at-anchor reverse).
#
# Wait semantics (pinned by T12 and used by T10/T11/T13): after a wait
# deadline expires without a forward-gap cancel the wait regime
# re-arms (contiguous 9.0 s holds); the ON robot therefore executes
# exactly the two quiet singles and then sits in the re-armed bounded
# waits until the gap opens (T8: 4 waits, 331 frames).


class T10Run05Replica(unittest.TestCase):
    T_END = 52.0
    GAP_T = 45.0  # opens inside OFF's last reverse budget (6th start 44.4)
    X_FRONT = WALL_X + 2.1

    def _wall(self):
        def wall(t, rx, ry, ryaw):
            if t < self.GAP_T:
                return corridor_world()
            return corridor_world_with_gaps(-1.0, 1.0)
        return wall

    def test_off_signature_pin(self):
        """OFF (baseline) runs the six cluster reverses on the pinned
        tempo and escapes through the gap only after the 6th reverse +
        the forward push (measured 47.4 s): the t_free reference."""
        rows, _c, _p = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 6,
                         "the OFF baseline must run the full 6-start "
                         "cluster (the 7th would sit past the gap)")
        self.assertEqual([s[3] for s in starts], list(range(1, 7)))
        for lo, hi, i in ((6.4, 7.4, 0), (13.8, 14.8, 1),
                          (21.4, 22.4, 2), (28.8, 29.8, 3),
                          (36.2, 37.2, 4), (43.9, 44.9, 5)):
            self.assertTrue(lo < starts[i][0] < hi,
                             "the loop tempo must sit on the pinned "
                             "25 s baseline (6.9/14.3/21.9/...)")
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        self.assertGreater(esc, self.GAP_T,
                           "OFF can only escape through the gap")
        self.assertAlmostEqual(esc, 47.4, delta=0.2, msg=(
                               "OFF t_free pin (the last reverse + the "
                               "handoff OFF wastes; the gate reference)"))
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])

    def test_on_no_third_at_the_anchor_wait_and_escape_gate(self):
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall(),
                                   rankloop_memory_enable=True)
        esc_off = next(r[0] for r in rows_off if r[1] > self.X_FRONT)
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        # No 3rd at the anchor: exactly the two quiet singles, at the
        # pinned tempo:
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2])
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertEqual(max(r[6].get("rn", 0) for r in rows), 2,
                         "the banned 3rd attempt must not bump rn")
        # The veto at the 3rd-attempt tempo (~21.9 s) and the re-armed
        # bounded waits (contiguous 9.0 s holds: 21.9/31.0/40.1) until
        # the gap opens at 45.0 and cancels the 3rd wait:
        vt = [(t, i) for i, (t, *_r) in enumerate(rows)
              if rows[i][7] == ("HOLD", "rl_wait")]
        self.assertEqual(len(vt), 3,
                         "one re-armed bounded wait per 9.0 s from the "
                         "first veto until the gap cancels the 3rd")
        self.assertTrue(21.4 < vt[0][0] < 22.5)
        for (t1, _a), (t2, _b) in zip(vt, vt[1:]):
            self.assertAlmostEqual(t2 - t1, 9.0, delta=0.35, msg=(
                "the re-armed waits sit on the bounded 9.0 s hold"))
        i_c = next(i for i, (t, *_r) in enumerate(rows)
                  if rows[i][7] == ("DRIVE", "hold_cancel"))
        self.assertGreaterEqual(rows[i_c][0], self.GAP_T - 0.1,
                                "the wait can only be cancelled by the "
                                "forward gap (it opens at 45.0)")
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 231,
                         "33.1 s of bounded waits from the veto to the "
                         "gap (231 frames; stand proxy for the "
                         "failures.py still metric)")
        # Escape through the gap on/after the cancel frame -- and the
        # gate: ON t_free clearly below OFF (deutlich = <= -1.0 s = one
        # banned reverse minus phase offset; measured -1.3 s):
        self.assertGreaterEqual(esc, self.GAP_T - 0.1)
        self.assertLessEqual(esc, esc_off - 1.0,
                             "ON t_free must be clearly below OFF t_free "
                             "(the 6th reverse + its handoff is replaced "
                             "by the wait; OFF wastes it)")
        # Kontakt/Fehltrigger 0:
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])
        # Still on the corridor line at the end (through the gap, not
        # around the field):
        self.assertLess(abs(rows[-1][2]), 2.0)


class T11Run12Replica(unittest.TestCase):
    T_END = 66.0
    GAP_A_T = 44.9  # 6th A start (43.9) + 1.0 (log: escape 92.7)
    GAP_B_T = 58.8  # 1st B start (57.8) + 1.0
    X_FRONT = 25.0 + 2.1  # slab B end

    def _wall(self):
        gap_a, gap_b = self.GAP_A_T, self.GAP_B_T

        def wall(t, rx, ry, ryaw):
            return two_wall_world(t, gap_a, gap_b)
        return wall

    def test_off_two_spot_signature_pin(self):
        """OFF (baseline) runs the 6 A starts, passes through gap A
        (it opens at 44.9 for both modes -- OFF's 6th reverse at 44.5
        is already inside its own last-reverse budget), one B start,
        escape through gap B (measured 61.6 s)."""
        rows, _c, _p = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 7)
        self.assertEqual([s[3] for s in starts], list(range(1, 8)))
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        for lo, hi, i in ((21.4, 22.4, 2), (28.9, 29.9, 3),
                         (36.4, 37.4, 4), (43.9, 44.9, 5)):
            self.assertTrue(lo < starts[i][0] < hi,
                             "the A-spot tempo must sit on the pinned "
                             "baseline")
        self.assertTrue(57.6 < starts[6][0] < 59.6,
                         "the single B-spot start (after passing gap A)")
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        self.assertGreater(esc, self.GAP_B_T,
                           "OFF can only leave the field through gap B")
        self.assertAlmostEqual(esc, 61.6, delta=0.2, msg=(
                               "OFF t_free pin (gate reference)"))
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])

    def test_on_veto_at_A_wait_pass_B_single_escape_gate(self):
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall(),
                                   rankloop_memory_enable=True)
        esc_off = next(r[0] for r in rows_off if r[1] > self.X_FRONT)
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        # A: no 3rd at the anchor (2 quiet singles), the veto sits at
        # the 3rd-attempt tempo; B: one legitimate first start:
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 3)
        self.assertEqual([s[3] for s in starts], [1, 2, 3])
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertTrue(56.0 < starts[2][0] < 58.0,
                         "the B-spot reverse happens only after ON has "
                         "passed gap A in the wait (log: 91.7 vs 74.0)")
        vt = [(t, i) for i, (t, *_r) in enumerate(rows)
              if rows[i][7] == ("HOLD", "rl_wait")]
        self.assertEqual(len(vt), 3,
                         "re-armed bounded waits at A (21.9/31.0/40.1) "
                         "until gap A cancels the 3rd; the B spot gets "
                         "only its first reverse (no veto without 2 hits "
                         "at the new anchor)")
        self.assertTrue(21.4 < vt[0][0] < 22.5)
        for (t1, _a), (t2, _b) in zip(vt, vt[1:]):
            self.assertAlmostEqual(t2 - t1, 9.0, delta=0.35, msg=(
                "the re-armed waits sit on the bounded 9.0 s hold"))
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 229,
                         "bounded waits at A from the veto to gap A "
                         "(229 frames; the re-armed waits end with the "
                         "gap-A cancel, the B spot never re-triggers)")
        # Escape through gap B on/after it opens; the gate: ON t_free
        # clearly below OFF (measured -1.4 s):
        self.assertGreaterEqual(esc, self.GAP_B_T - 0.1)
        self.assertLessEqual(esc, esc_off - 1.0,
                             "ON t_free must be clearly below OFF t_free")
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])
        self.assertLess(abs(rows[-1][2]), 2.0)


class T12Run15Replica(unittest.TestCase):
    T_END = 100.0
    X_FRONT = WALL_X + 2.1

    def _wall(self):
        # The closed corridor for the whole scene (the least-invented
        # encoding of run_15: no gap at all):
        return lambda t, rx, ry, ryaw: corridor_world()

    def test_off_signature_pin_no_escape(self):
        """OFF (baseline) loops the closed corridor for the whole scene
        (13 recovery cycles, starts 6.9-96.8 s) and never leaves the
        field: the censored reference (run_15: 7 starts 79.2-178.2, no
        escape within 180 s)."""
        rows, _c, _p = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 13,
                         "the OFF baseline must loop the full 100 s "
                         "(7.4 s tempo: 13 cycles)")
        self.assertEqual([s[3] for s in starts], list(range(1, 14)))
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertTrue(96.3 < starts[-1][0] < 97.3,
                         "the 13th OFF start at the pinned tempo")
        self.assertFalse(any(r[1] > self.X_FRONT for r in rows),
                         "OFF must stay behind the wall face the whole "
                         "scene (no gap -> censored)")
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])

    def test_on_two_reverses_then_contiguous_rearmed_waits(self):
        """ON (candidate): the two quiet singles, then the veto at the
        3rd-attempt tempo and the RE-ARMED bounded waits (a wait
        deadline that expires without a forward-gap cancel re-arms the
        9.0 s hold; contiguous) for the rest of the scene.  Censored
        like OFF -> "equal, not freed": no t_free delta, no dark red."""
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall(),
                                   rankloop_memory_enable=True)
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2],
                         "ON never runs the 3rd reverse at the anchor")
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertEqual(max(r[6].get("rn", 0) for r in rows), 2)
        # 9 re-armed veto transitions, 9.0 s apart, from ~21.9 s to the
        # scene end (the 9th is censored):
        vt = [(t, i) for i, (t, *_r) in enumerate(rows)
              if rows[i][7] == ("HOLD", "rl_wait")]
        self.assertEqual(len(vt), 9,
                         "each expired wait re-arms: one bounded wait "
                         "per 9.0 s from the first veto to the scene "
                         "end (the last is censored)")
        self.assertTrue(21.4 < vt[0][0] < 22.5)
        for (t1, _a), (t2, _b) in zip(vt, vt[1:]):
            self.assertAlmostEqual(t2 - t1, 9.0, delta=0.35, msg=(
                "the re-armed waits sit on the bounded 9.0 s hold "
                "(no Dauerschleife, no extra reverse)"))
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 782,
                         "78.2 s of contiguous waits (782 frames) from "
                         "the first veto to the scene end -- the stand "
                         "proxy: OFF 35.5 s loop-stand becomes ON 86.4 s "
                         "wait-stand in this closed scene")
        self.assertFalse(any(r[1] > self.X_FRONT for r in rows),
                         "ON must not leave the field either (no gap: "
                         "censored, equal to OFF, not 'rauf')")
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])


class T13Run25Replica(unittest.TestCase):
    T_END = 105.0
    GAP_T = 96.8  # = the 13th OFF start (log: escape 118.7 after 117.6)
    X_FRONT = WALL_X + 2.1

    def _wall(self):
        def wall(t, rx, ry, ryaw):
            if t < self.GAP_T:
                return corridor_world()
            return corridor_world_with_gaps(-1.0, 1.0)
        return wall

    def test_off_signature_pin(self):
        """OFF (baseline) runs the 13 cluster reverses on the pinned
        tempo; the gap opens with the 13th start, OFF still wastes the
        13th reverse + the handoff (measured escape 99.8 s)."""
        rows, _c, _p = run_loop(self.T_END, wall_fn=self._wall())
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 13,
                         "the OFF baseline must run the full 13-start "
                         "cluster (the log's 12 consecutive + the first)")
        self.assertEqual([s[3] for s in starts], list(range(1, 14)))
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertTrue(96.3 < starts[-1][0] < 97.3,
                         "the 13th OFF start at the pinned tempo "
                         "(= the gap frame)")
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        self.assertGreater(esc, self.GAP_T,
                           "OFF can only escape through the gap")
        self.assertAlmostEqual(esc, 99.8, delta=0.2, msg=(
                               "OFF t_free pin (the 13th reverse + the "
                               "handoff OFF wastes; the gate reference)"))
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])

    def test_on_veto_wait_escape_gate(self):
        rows_off, _c1, _p1 = run_loop(self.T_END, wall_fn=self._wall())
        rows, _ctrl, _p = run_loop(self.T_END, wall_fn=self._wall(),
                                   rankloop_memory_enable=True)
        esc_off = next(r[0] for r in rows_off if r[1] > self.X_FRONT)
        esc = next(r[0] for r in rows if r[1] > self.X_FRONT)
        # No 3rd at the anchor: exactly the two quiet singles:
        starts = reverse_starts(rows)
        self.assertEqual([s[3] for s in starts], [1, 2])
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertEqual(max(r[6].get("rn", 0) for r in rows), 2)
        # The veto at the 3rd-attempt tempo, then the re-armed bounded
        # waits (21.9/31.0/40.1/49.1/58.2/67.2/76.3/85.3/94.3) until the
        # gap opens at 96.8 and cancels the 9th wait (749 frames =
        # 74.9 s contiguous):
        vt = [(t, i) for i, (t, *_r) in enumerate(rows)
              if rows[i][7] == ("HOLD", "rl_wait")]
        self.assertEqual(len(vt), 9,
                         "one re-armed bounded wait per 9.0 s from the "
                         "first veto until the gap cancels the 9th")
        self.assertTrue(21.4 < vt[0][0] < 22.5)
        for (t1, _a), (t2, _b) in zip(vt, vt[1:]):
            self.assertAlmostEqual(t2 - t1, 9.0, delta=0.35, msg=(
                "the re-armed waits sit on the bounded 9.0 s hold"))
        self.assertLess(vt[-1][0], self.GAP_T,
                        "the last re-arm sits before the gap frame "
                        "(it is the wait the gap cancels)")
        i_c = next(i for i, (t, *_r) in enumerate(rows)
                  if rows[i][7] == ("DRIVE", "hold_cancel"))
        self.assertGreaterEqual(rows[i_c][0], self.GAP_T - 0.1,
                                "the wait can only be cancelled by the "
                                "forward gap (it opens at 96.8)")
        self.assertEqual(len(debug_frames(rows, "rlx", 3)), 749,
                         "bounded waits from the veto to the gap (749 "
                         "frames; stand proxy for the failures.py still "
                         "metric)")
        # Escape on/after the cancel frame; the gate: ON t_free clearly
        # below OFF (measured -1.9 s, the largest of the five cases):
        self.assertGreaterEqual(esc, self.GAP_T - 0.1)
        self.assertLessEqual(esc, esc_off - 1.0,
                             "ON t_free must be clearly below OFF t_free")
        for key in ("rb", "esc", "escx"):
            self.assertEqual(debug_frames(rows, key), [])
        self.assertEqual(spin_like_frames(rows), [])
        self.assertLess(abs(rows[-1][2]), 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
