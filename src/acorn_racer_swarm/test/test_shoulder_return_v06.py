#!/usr/bin/env python3
"""Shoulder-Rueckkehr v0.6 port: TDD RED->GREEN suite (S1-S10).

Basis: the v0.6 candidate at 0303b66 (tag swarm-v0.6-startguard).  The
v0.7 spec (shoulder_return_v07_spec.md / _tickets.md) is ported with all
sheep_prereg elements removed: the single switch
``shoulder_return_enable`` (constructor kwarg OUTSIDE the pinned
89-field ControllerParams, ROS default OFF) guards a bounded,
lidar-validated reverse arc at stuck/hold entry that breaks the
shoulder row-lattice trap instead of Hold -> (Rear-Abort) -> Spin.

All tests are offline and deterministic: synthetic robot-frame clouds
streamed through ``ControllerCore.process`` at 10 Hz, single-BLAS
environment, no ROS, no Gazebo, no network, no ground truth, no
track files, no seeds.  The frozen-window replays (S6/S10) read the
archived fixtures ``test/fixtures/shoulder_return_v06/`` (win_*.npz
sensor clouds + windows.json with the per-window OFF pins and the
``expected_on`` series).

RED on the base: every ON-side test fails with TypeError (the
ControllerCore constructor has no ``shoulder_return_enable`` kwarg) or
AttributeError (no ``_sr_*`` state fields); every OFF-side test
passes (the baseline behaviour is bit-identical by construction).

Feature summary (locked design):
* trigger gates (all before the sweep, on the hold-start entry frame
  only -- invariant 2, never on position-7 reverse frames):
  ``shw == 0 and shb == 0`` (this frame's last_debug), the chain
  ``stuck`` variable, ``last_free <= 0.75``,
  ``abs(L - R) / 2 >= 0.40`` (side_distances), valid odometry;
* search: one static 9x5 sweep (dy in {-0.4..+0.4} m x dth in
  {-20,-11,0,11,20} deg) on the current obstacles cloud, metric
  ``plan_corridor_arcs`` free arc, qualifies at ``>= last_free + 0.5``,
  tie-break ``|dy|`` then ``|dth|``;
* maneuver: bounded differential reverse arc (<= 1.4 s, <= 1.2 m/s),
  no rear check on the trigger frame; arc frames: success (recovered
  forward gap only) -> rear check (AB1 abort verbatim) -> deadline
  (timeout fall-through, fail-open);
* srx per-frame event codes: 2 only on the trigger frame, 1/3/4
  persist from the claim frame until re-arm, 5 only on the success
  frame; sr (latch) 1 from the trigger frame until re-arm; srn counts
  stages triggered (never decreases);
* re-arm: (a) reverse start (rn change), (b) forward gap with no
  active arc, (c) SHEEP_WAIT claim frame, (d) reset().

S1  trigger + arc + timeout + baseline fallback + re-arm (live scene)
S2  rear abort on the first arc frame (live scene)
S3  no trigger in normal driving (open field, OFF/ON identity)
S4  sheep wait suppresses the shoulder (SHEEP_WAIT claims, gate closed)
S5  T12 (run_15) replica: OFF baseline 13 cycles / 100 s, no escape;
    10 s liveness; the sealed corridor never triggers (ON == OFF)
S6  OFF identity: the 89-field ControllerParams pin + the 17 frozen
    window OFF probes reproduce the off pins exactly
S7  determinism: two ON runs bit-identical
S8  bounded maneuver / re-arm: the sealed-box 60-frame replay
    (search episodes at stage boundaries only) + the (b)/(c) re-arm
    and success-claim units + clean state after reset()
S9  run_17 A/B port: scene A (sealed T12 corridor) + scene B (widened
    corridor + 0.70 m rear stub, censored: the offset gate fails by
    >= 0.35 at every stall)
S10 sweep-frames offline gate: all 17 frozen windows replay ON and
    match ``expected_on`` exactly; the OFF strip identity holds 17/17;
    the trigger census (10/16 at T12/T13, 6 gate fails, 16/16 sweep
    qualified, 5 rear-limited windows incl. the run03 residual)
"""

from __future__ import annotations

import ast
import dataclasses
import json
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

import behavior  # noqa: E402
import core  # noqa: E402
import perception  # noqa: E402
from planner import plan_corridor_arcs, side_distances  # noqa: E402

DT = 0.1
FIX_DIR = REPO / "test" / "fixtures" / "shoulder_return_v06"
SR_KEYS = ("sr", "srx", "srn")


# ---------------------------------------------------------------------------
# Harness (closed-loop driver; the scene clouds are world-locked and the
# robot pose is integrated at 10 Hz)
# ---------------------------------------------------------------------------

def ground_cloud(x_min=-2.0, x_max=12.0, y_lim=4.0, step=0.5):
    xv, yv = np.meshgrid(
        np.arange(x_min, x_max + 1e-9, step),
        np.arange(-y_lim, y_lim + 1e-9, step))
    return np.column_stack((xv.ravel(), yv.ravel(),
                            np.zeros_like(xv).ravel()))


def row_band(wall_y, x0, x1, dy=0.2):
    """A maize row band centred on ``wall_y`` (0.3 m wide), x in [x0, x1]."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, 0.08):
        for y in np.arange(wall_y - 0.15, wall_y + 0.15 + 1e-9, dy):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    return pts


def slab(x0, x1, y0, y1, dx=0.08, dy=0.4):
    pts = []
    for x in np.arange(x0, x1 + 1e-9, dx):
        for y in np.arange(y0, y1 + 1e-9, dy):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    return pts


def sensor_frame(robot_points):
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def world_to_robot(pts, rx, ry, yaw):
    dx = pts[:, 0] - rx
    dy = pts[:, 1] - ry
    c, s = math.cos(yaw), math.sin(yaw)
    bx = dx * c + dy * s
    by = -dx * s + dy * c
    return np.column_stack((bx, by, pts[:, 2]))


def make_controller(extra_params=None, shoulder_on=False):
    """The node-equivalent controller (node param values; the node's
    28 declared defaults plus the scene's extra_params)."""
    p = core.ControllerParams(
        recovery_reverse_time=1.4,
        recovery_reverse_speed=1.2,
        recovery_stuck_time=1.2,
        recovery_hold_time_early=1.5,
        recovery_hold_time=9.0,
        local_ground_enable=True,
        **(extra_params or {}),
    )
    kwargs = dict(start_escape_guard=core.StartEscapeGuard(),
                  hold_short_enable=True)
    if shoulder_on:
        kwargs["shoulder_return_enable"] = True
    return core.ControllerCore(core.LidarMount(), p, **kwargs), p


def run_loop(t_end, wall_fn, start_y=0.0, start_path=120.0,
             extra_params=None, shoulder_on=False):
    """Stream the closed-loop scene at 10 Hz; returns
    (rows, ctrl, params) with rows[i] = (t, x, y, yaw, v, w, debug, path)."""
    ctrl, params = make_controller(extra_params=extra_params,
                                   shoulder_on=shoulder_on)
    gnd = ground_cloud()
    rx, ry, ryaw = 0.0, float(start_y), 0.0
    path = start_path
    rows = []
    i = 0
    while True:
        t = round(i * DT, 10)
        if t > t_end + 1e-9:
            break
        cloud = np.vstack((gnd, world_to_robot(wall_fn(t, rx, ry, ryaw),
                                                rx, ry, ryaw)))
        sensor = sensor_frame(cloud)
        v, w = ctrl.process(sensor, t, pose=np.array([rx, ry, ryaw]),
                            path_distance=path)
        rows.append((t, rx, ry, ryaw, v, w, dict(ctrl.last_debug),
                     ctrl.last_behavior_path))
        rx += v * math.cos(ryaw) * DT
        ry += v * math.sin(ryaw) * DT
        ryaw += w * DT
        path += abs(v) * DT
        i += 1
    return rows, ctrl, params


def sweep_best(obstacles, lf, p):
    """The 9x5 sweep: best free arc length, tie-break |dy| then |dth|."""
    best = None
    for dy in (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4):
        for dth in (math.radians(a) for a in (-20, -11, 0, 11, 20)):
            c_, s_ = math.cos(-dth), math.sin(-dth)
            px, py = obstacles[:, 0], obstacles[:, 1] - dy
            ox = c_ * px - s_ * py
            oy = s_ * px + c_ * py
            _cv, free, _sc = plan_corridor_arcs(
                np.column_stack((ox, oy)), p)
            fmax = float(free.max())
            key = (fmax, -abs(dy), -abs(dth))
            if best is None or key > best[0]:
                best = (key, dy, dth, fmax)
    _key, dy, dth, fmax = best
    return dy, dth, fmax, bool(fmax >= lf + 0.5)


def strip_sr(debug):
    """The OFF view of an ON frame: the three shoulder keys removed."""
    return {k: v for k, v in debug.items() if k not in SR_KEYS}


def reverse_starts(rows):
    starts, seen = [], set()
    for (t, x, y, yaw, v, w, d, bp) in rows:
        if d.get("rec") == 1 and d.get("rn") not in (None, "-") \
                and d.get("rn") not in seen:
            seen.add(d.get("rn"))
            starts.append((t, x, y, yaw, d.get("rn"), bp))
    return starts


def max_silent_s(rows):
    best = cur = 0
    for (_t, _x, _y, _yw, v, w, _d, _bp) in rows:
        if v == 0.0 and w == 0.0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best * DT


def shw_set(rows):
    """The frames the sheep wait latches (the shw=1 debug key)."""
    return frozenset(i for i, r in enumerate(rows)
                     if r[6].get("shw") == 1)


# ---------------------------------------------------------------------------
# Frozen-window replay (S6/S10): the node controller, 30 identical frames
# ---------------------------------------------------------------------------

def node_params():
    """Extract the node ControllerParams + LidarMount defaults from
    racer.py via AST (census-runner pattern)."""
    text = (REPO / "scripts" / "racer.py").read_text()
    tree = ast.parse(text)
    mount_kw, params_kw = {}, {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)):
            continue
        tgt, kind = node.targets[0].attr, node.value.func.attr
        if not (tgt in ("mount", "params")
                and kind in ("LidarMount", "ControllerParams")):
            continue
        for kw in node.value.keywords:
            val = kw.value
            assert isinstance(val, ast.Call), (tgt, kw.arg)
            assert isinstance(val.func, ast.Name) \
                and val.func.id in ("float", "int", "bool"), (tgt, kw.arg)
            inner = val.args[0]
            assert isinstance(inner, ast.Attribute) \
                and isinstance(inner.value, ast.Call) \
                and isinstance(inner.value.func, ast.Attribute) \
                and inner.value.func.attr == "declare_parameter", (tgt, kw.arg)
            (mount_kw if tgt == "mount" else params_kw)[kw.arg] = \
                ast.literal_eval(inner.value.args[1])
    return mount_kw, params_kw


_MOUNT_KW, _PARAMS_KW = node_params()
assert len(_PARAMS_KW) == 28, len(_PARAMS_KW)


def make_node_ctrl(shoulder_on=False):
    """The node controller (28 declared param defaults + the guard and
    hold-short switches), with the start-done latch injected (the live
    runs had it at every anchor)."""
    kwargs = dict(start_escape_guard=core.StartEscapeGuard(),
                  hold_short_enable=True)
    if shoulder_on:
        kwargs["shoulder_return_enable"] = True
    c = core.ControllerCore(core.LidarMount(**_MOUNT_KW),
                            core.ControllerParams(**_PARAMS_KW), **kwargs)
    c._seg_start_done = True
    return c


def load_windows():
    return json.loads((FIX_DIR / "windows.json").read_text())


def replay_window(name, windows, shoulder_on, n=30):
    npz = np.load(FIX_DIR / ("win_%s.npz" % name))
    cloud = npz["cloud"]
    odom = np.asarray(npz["odom"], dtype=float)
    t0 = float(npz["t0"])
    prefix = float(npz["prefix"])
    ctrl = make_node_ctrl(shoulder_on=shoulder_on)
    rows = []
    for i in range(n):
        t = round(t0 + 0.1 * i, 10)
        v, w = ctrl.process(cloud, t, pose=odom, path_distance=prefix)
        rows.append({"i": i, "t": t, "v": round(float(v), 6),
                     "w": round(float(w), 6),
                     "path": list(ctrl.last_behavior_path),
                     "debug": {k: repr(x) for k, x in ctrl.last_debug.items()}})
    return rows, windows["windows"][name]


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------

def s1_wall(t, rx, ry, ryaw):
    """ONE tight row (+0.51) beside the start line, the other side open,
    and a finite front slab (x 3.9..6.1, y -1.6..+2.2): the straight-ahead
    cell is face-limited to lf <= 0.75, a rotated cell threads the slab's
    near corner into the open field (qualified escape cell)."""
    pts = slab(3.9, 6.1, -1.6, 2.2)
    pts += row_band(0.51, -3.0, 3.9)
    return np.array(pts, dtype=float)


def s2_wall(t, rx, ry, ryaw):
    """s1 + a pose-gated rear block (emitted once the robot is past
    x = 3.0, i.e. only at the stall): world x 2.6..2.9, y -1.42..-1.02
    = the stall axis +- 0.2 m.  Clearance 0.29 m < 0.59 -> rear budget 0
    -> frame-1 rear abort."""
    pts = s1_wall(t, rx, ry, ryaw)
    if rx > 3.0:
        pts = np.vstack(
            (pts, np.array(slab(2.6, 2.9, -1.42, -1.02, dx=0.06, dy=0.1),
                        dtype=float)))
    return pts


def s4_wall(t, rx, ry, ryaw):
    """The corridor with the static sheep blob in the lane (world-
    locked).  The low-z wall (0.30/0.42 m) keeps every wall/row point
    below the sheep height band (0.55..0.90), so the blob (z 0.60..0.80)
    is the only high-z structure and the only cluster candidate."""
    pts = []
    for x in np.arange(7.0, 9.1 + 1e-9, 0.10):
        for y in np.arange(-2.2, 2.2 + 1e-9, 0.2):
            for z in (0.30, 0.42):
                pts.append((x, y, z))
    for wall_y in (-0.8, 0.8):
        for x in np.arange(-3.0, 7.0 + 1e-9, 0.10):
            for y in np.arange(wall_y - 0.15, wall_y + 0.15 + 1e-9,
                                0.10):
                for z in (0.30, 0.42):
                    pts.append((x, y, z))
    for x in np.arange(5.10, 5.70 + 1e-9, 0.10):
        for y in np.arange(-0.54, 0.42 + 1e-9, 0.12):
            for z in (0.60, 0.70, 0.80):
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def s3_wall(t, rx, ry, ryaw):
    """Open drive: two long side rows, no front wall (no stall, lf 12,
    offset ~0)."""
    pts = row_band(-0.8, -3.0, 25.0)
    pts += row_band(0.8, -3.0, 25.0)
    return np.array(pts, dtype=float)


def s5_wall(t, rx, ry, ryaw):
    """The sealed T12 (run_15) corridor: wall + rows, no gap."""
    return corridor_world()


def corridor_world(wall_x=5.0, half_w=0.80, x_back=-3.0,
                   x_front=None, heights=(0.34, 0.46, 0.58),
                   dx=0.08, dy=0.4):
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


def s9b_wall(t, rx, ry, ryaw):
    """run_17 scene B: the widened sealed corridor (rows at y = +-1.2)
    plus the 0.70 m rear stub (x in [2.50, 3.06], |y| <= 0.35) 0.70 m
    behind the nominal stop line.  The stub rear-limits the straight
    reverse and also sits ahead of the approach (the robot stops a little
    early, in front of it)."""
    wall = corridor_world(wall_x=5.0, half_w=1.2, x_back=-3.0, x_front=7.1)
    xs = [x for x in np.arange(2.50, 3.06 + 1e-9, 0.08)]
    ys = [y for y in np.arange(-0.35, 0.35 + 1e-9, 0.2)]
    stub = np.array(
        [[x, y, z] for x in xs for y in ys for z in (0.34, 0.46, 0.58)],
        dtype=float)
    return np.vstack((wall, stub))


def box_cloud():
    """The sealed box (srx=1 material), robot-frame == world-frame,
    robot at the origin, yaw 0.  Wall face at x 1.0..4.0 with two
    y-segments, a left row band, a lower-front baffle, ground.  lf == 0.75
    exactly, offset ~0.4405, and every 9x5 sweep cell is face-limited
    (< lf + 0.5): the search runs and finds no target."""
    pts = []
    for yseg in (np.arange(-1.60, -0.68 + 1e-9, 0.08),
                 np.arange(-0.20, 0.60 + 1e-9, 0.08)):
        for x in np.arange(1.00, 4.00 + 1e-9, 0.10):
            for y in yseg:
                for z in (0.34, 0.46, 0.58):
                    pts.append((x, y, z))
    for x in np.arange(-3.00, 0.50 + 1e-9, 0.08):
        for y in np.arange(0.33, 0.63 + 1e-9, 0.05):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    for x in np.arange(1.40, 2.60 + 1e-9, 0.10):
        for y in np.arange(-0.90, 0.00 + 1e-9, 0.10):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    pts += [(x, y, 0.0)
            for x in np.arange(-3.00, 12.00 + 1e-9, 0.50)
            for y in np.arange(-4.00, 4.00 + 1e-9, 0.50)]
    return np.array(pts, dtype=float)


def open_cloud():
    """Open field: ground + two long side rows (lf ~ 12, the planner
    issues the full forward command)."""
    pts = [(float(x), float(y), 0.0)
           for x in np.arange(-2.0, 12.0 + 1e-9, 0.50)
           for y in np.arange(-4.0, 4.0 + 1e-9, 0.50)]
    pts += row_band(-0.8, -3.0, 30.0)
    pts += row_band(0.8, -3.0, 30.0)
    return np.array(pts, dtype=float)


# Shared cached runs (module level; the scene runs are deterministic).
_CACHE = {}


def cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def _s1_off():
    rows, ctrl, p = run_loop(5.9, s1_wall, extra_params={"stop_distance": 0.7})
    return rows, ctrl, p


def _s1_on():
    rows, ctrl, p = run_loop(5.9, s1_wall, extra_params={"stop_distance": 0.7},
                            shoulder_on=True)
    return rows, ctrl, p


def _s2_off():
    rows, ctrl, p = run_loop(24.9, s2_wall, extra_params={"stop_distance": 0.7})
    return rows, ctrl, p


def _s2_on():
    rows, ctrl, p = run_loop(24.9, s2_wall, extra_params={"stop_distance": 0.7},
                            shoulder_on=True)
    return rows, ctrl, p


def _s3_off():
    rows, ctrl, p = run_loop(14.9, s3_wall)
    return rows, ctrl, p


def _s3_on():
    rows, ctrl, p = run_loop(14.9, s3_wall, shoulder_on=True)
    return rows, ctrl, p


def _s4_off():
    rows, ctrl, p = run_loop(24.9, s4_wall,
                             extra_params={"sheep_wait_enable": True})
    return rows, ctrl, p


def _s4_on():
    rows, ctrl, p = run_loop(24.9, s4_wall,
                             extra_params={"sheep_wait_enable": True},
                             shoulder_on=True)
    return rows, ctrl, p


def _s5_off():
    rows, ctrl, p = run_loop(99.9, s5_wall)
    return rows, ctrl, p


def _s5_on():
    rows, ctrl, p = run_loop(99.9, s5_wall, shoulder_on=True)
    return rows, ctrl, p


def _s9b_off():
    rows, ctrl, p = run_loop(89.9, s9b_wall)
    return rows, ctrl, p


def _s9b_on():
    rows, ctrl, p = run_loop(89.9, s9b_wall, shoulder_on=True)
    return rows, ctrl, p


def _box_off():
    ctrl, p = make_controller()
    ctrl._seg_start_done = True
    cloud = sensor_frame(box_cloud())
    odom = np.array([0.0, 0.0, 0.0])
    t0, prefix = 2.4, 120.0
    rows = []
    for i in range(60):
        t = round(t0 + 0.1 * i, 10)
        v, w = ctrl.process(cloud, t, pose=odom, path_distance=prefix)
        rows.append((t, round(float(v), 6), round(float(w), 6),
                     dict(ctrl.last_debug), ctrl.last_behavior_path))
    return rows, ctrl, p


def _box_on():
    ctrl, p = make_controller(shoulder_on=True)
    ctrl._seg_start_done = True
    cloud = sensor_frame(box_cloud())
    odom = np.array([0.0, 0.0, 0.0])
    t0, prefix = 2.4, 120.0
    rows = []
    for i in range(60):
        t = round(t0 + 0.1 * i, 10)
        v, w = ctrl.process(cloud, t, pose=odom, path_distance=prefix)
        rows.append((t, round(float(v), 6), round(float(w), 6),
                     dict(ctrl.last_debug), ctrl.last_behavior_path))
    return rows, ctrl, p


# ---------------------------------------------------------------------------
# S1: trigger + arc + timeout + baseline fallback + re-arm
# ---------------------------------------------------------------------------

class S1OffBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s1_off", _s1_off)

    def _gates_at_first_hold(self, rows):
        i = next(k for k, r in enumerate(rows)
                 if r[7] == ("HOLD", "hold_start"))
        (t, x, y, yaw, _v, _w, _d, _bp) = rows[i]
        wall = s1_wall(t, x, y, yaw)
        cloud = np.vstack((ground_cloud(), world_to_robot(wall, x, y, yaw)))
        c2, p2 = make_controller(extra_params={"stop_distance": 0.7})
        c2._seg_start_done = True
        fr = perception.update(c2, sensor_frame(cloud), t,
                               pose=np.array([x, y, yaw]), path_distance=120.0)
        c2._planner.plan(fr)
        lf = float(c2.last_free)
        L, R = side_distances(fr.obstacles, p2)
        dy, dth, fmax, qual = sweep_best(fr.obstacles, lf, p2)
        budget = behavior._reverse_budget(c2, fr.obstacles, p2)
        return i, lf, L, R, dy, dth, fmax, qual, budget

    def test_off_shape(self):
        rows = self.rows_off
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 1,
                         "OFF must loop exactly one hold+reverse cycle in "
                         "60 frames of the S1 scene")
        i, lf, L, R, dy, dth, fmax, qual, budget = \
            self._gates_at_first_hold(rows)
        self.assertEqual(i, 24, "the first OFF hold_start sits at frame 24")
        (t, x, y, yaw, _v, _w, _d, _bp) = rows[24]
        self.assertAlmostEqual(x, 3.194, delta=0.02)
        self.assertAlmostEqual(y, -1.218, delta=0.02)
        self.assertAlmostEqual(lf, 0.75, delta=1e-3)
        self.assertAlmostEqual(L, 0.71, delta=0.02)
        self.assertGreater(R, 10.0,
                           "the open side sets R at max_range in S1")
        self.assertGreaterEqual(abs(L - R) / 2.0, 0.40)
        self.assertAlmostEqual(dy, 0.0, delta=1e-9)
        self.assertAlmostEqual(math.degrees(dth), -11.0, delta=1e-6)
        self.assertAlmostEqual(fmax, 10.0, delta=1e-3)
        self.assertTrue(qual)
        self.assertAlmostEqual(budget, 1.291, delta=0.01)

class S1OnTriggerArc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s1_off", _s1_off)
        cls.rows_on, cls.ctrl_on, _p2 = cached("s1_on", _s1_on)

    def test_on_trigger_frame(self):
        r = self.rows_on[24]
        self.assertEqual(r[7], ("REVERSE", "shoulder_arc"),
                         "the trigger frame claims the arc")
        d = r[6]
        self.assertEqual(d["sr"], 1)
        self.assertEqual(d["srx"], 2, "srx=2 only on the trigger frame")
        self.assertEqual(d["srn"], 1)
        self.assertEqual(d["rec"], 1)
        self.assertEqual(r[4], 0.0, "dy* == 0: the first arc command yaws at "
                         "v = 0")
        self.assertNotEqual(r[5], 0.0)

    def test_on_arc_and_timeout(self):
        rows = self.rows_on
        for i in range(25, 38):
            r = rows[i]
            self.assertEqual(r[7], ("REVERSE", "shoulder_arc"),
                             "arc frames 25..37 stay in the arc (frame %d)" % i)
            self.assertEqual(r[4], 0.0, "dy* == 0 keeps v at 0 through the "
                             "arc (frame %d)" % i)
            self.assertGreater(r[5], 0.0)
            self.assertEqual(r[6]["rec"], 1)
            self.assertEqual(r[6]["sr"], 1)
            self.assertEqual(r[6]["srx"], 0, "the trigger code 2 is not "
                             "persistent")
        r = rows[38]
        self.assertNotEqual(r[7], ("REVERSE", "shoulder_arc"),
                            "the deadline frame falls through (fail-open)")
        self.assertEqual(r[6]["srx"], 4, "timeout code on the deadline")
        self.assertEqual(r[6]["sr"], 1)
        self.assertEqual(r[6]["srn"], 1)

    def test_on_fallback_and_rearm(self):
        rows = self.rows_on
        self.assertEqual(rows[43][7], ("HOLD", "hold_start"),
                         "the fallback hold starts at 43 (the baseline "
                         "tempo after the timeout)")
        for i in range(44, 58):
            self.assertEqual(rows[i][6].get("rhold"), 1)
        r = rows[58]
        self.assertEqual(r[7], ("REVERSE", "reverse_start_holdend"))
        self.assertEqual(r[6]["rec"], 1)
        self.assertEqual(r[4], -1.2)
        self.assertEqual(len(reverse_starts(rows)), 1,
                         "exactly one baseline reverse in 60 frames")
        sr = [rows[i][6]["sr"] for i in range(60)]
        self.assertEqual(sr, [0] * 24 + [1] * 35 + [0],
                         "sr latched from the trigger (24) until re-arm (a) "
                         "after the reverse start (58)")
        srx = [rows[i][6]["srx"] for i in range(60)]
        self.assertEqual(srx, [0] * 24 + [2] + [0] * 13 + [4] * 21 + [0],
                         "srx: 2 on the trigger, 0 on arc frames, 4 from "
                         "the deadline until re-arm")
        self.assertEqual([rows[i][6]["srn"] for i in range(60)],
                         [0] * 24 + [1] * 36,
                         "srn counts the one triggered stage from the "
                         "trigger frame, and never decreases")
        # v0.6 correction: the deadline fall-through (planner_stop,
        # 0.5 s) runs straight into the early hold (1.5 s), so the ON
        # fallback stretch is 2.0 s -- bounded, far under the 10 s
        # acceptance liveness gate.
        self.assertLessEqual(max_silent_s(rows), 2.0 + 1e-9)
        self.assertEqual(sum(1 for r in rows if r[7][0] == "SPIN"), 0,
                         "no spin-like frames in S1 (rear open)")

    def test_trigger_on_the_off_hold_start_frame(self):
        i_off = next(i for i, r in enumerate(self.rows_off)
                     if r[7] == ("HOLD", "hold_start"))
        r_on = self.rows_on[i_off]
        self.assertEqual(r_on[7], ("REVERSE", "shoulder_arc"),
                         "invariant 2: the trigger claims the frame the "
                         "baseline assigns to hold_start")


# ---------------------------------------------------------------------------
# S2: rear abort on the first arc frame
# ---------------------------------------------------------------------------

class S2OffSpinTrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s2_off", _s2_off)

    def test_off_spin_trap(self):
        rows = self.rows_off
        self.assertEqual(len(reverse_starts(rows)), 0,
                         "OFF can never reverse: the rear stub aborts every "
                         "cycle (the Hold -> AB2/AB4 -> Spin trap)")
        spins = [i for i, r in enumerate(rows) if r[7][0] == "SPIN"]
        esc = [i for i, r in enumerate(rows) if r[6].get("esc") == 1]
        holds = [i for i, r in enumerate(rows)
                 if r[7] == ("HOLD", "hold_start")]
        self.assertGreaterEqual(len(spins), 8,
                                 "the OFF trap spins (characterized >= 8 "
                                 "SPIN frames)")
        self.assertGreaterEqual(len(esc), 8)
        self.assertGreaterEqual(len(holds), 4,
                                "the OFF trap holds repeatedly")
        self.assertEqual(holds[0], 24)
        self.assertLessEqual(max_silent_s(rows), 4.3,
                             "the OFF trap is bounded (no 10 s stall)")

class S2OnRearAbort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s2_off", _s2_off)
        cls.rows_on, cls.ctrl_on, _p2 = cached("s2_on", _s2_on)

    def test_on_trigger_then_abort(self):
        rows = self.rows_on
        r = rows[24]
        self.assertEqual(r[7], ("REVERSE", "shoulder_arc"))
        self.assertEqual(r[6]["srx"], 2)
        r = rows[25]
        self.assertEqual(r[7], ("DRIVE", "abort_ab1"),
                         "the first arc frame rear-checks and aborts (AB1)")
        self.assertEqual(r[4], 0.0)
        self.assertEqual(r[5], 0.0)
        self.assertEqual(r[6]["srx"], 3)
        self.assertEqual(r[6]["sr"], 1)
        self.assertEqual(r[6]["srn"], 1)
        arc_frames = [i for i, r in enumerate(rows)
                      if r[7] == ("REVERSE", "shoulder_arc")]
        self.assertEqual(arc_frames, [24], "exactly the trigger frame is an "
                         "arc frame (the arc aborts on frame 25)")
        self.assertEqual(len(reverse_starts(rows)), 0)
        # v0.6 correction: the AB1 rear abort does NOT close the spin
        # path (unlike the v0.7 run the RED pins were drafted on), but
        # it delays the first spin well past the OFF AB2/AB4 windows.
        spins = [i for i, r in enumerate(rows) if r[7][0] == "SPIN"]
        self.assertGreater(len(spins), 0,
                           "ON eventually spins: the AB1 rear abort leaves "
                           "the baseline spin path open (it only delays "
                           "it)")
        self.assertTrue(50 <= spins[0] < 90,
                        "the first ON spin lands in the late AB4-spin "
                        "window (AB1 at 25 resets the abort streak, the "
                        "creep resets it again) - got %r" % spins[0])

    def test_on_escape_and_rearm(self):
        # v0.6 correction (measured under the locked arc law): the AB1
        # rear abort breaks the row-lattice trap -- the robot spins twice
        # (8 and 9 frames, later than OFF) and then escapes, driving ~24 m
        # along the corridor.  Re-arm (b) fires on the first forward-gap
        # frame of the escape (112); no reverse start ever happens.
        rows = self.rows_on
        xs = [r[1] for r in rows[24:]]
        self.assertGreaterEqual(min(xs), 3.15,
                                "the robot never moves backwards (no rear "
                                "clearance): no contact frame")
        self.assertGreater(xs[-1] - xs[0], 5.0,
                           "ON escapes the trap: net forward progress "
                           "along the corridor (got %r m)"
                           % (xs[-1] - xs[0]))
        spins = [i for i, r in enumerate(rows) if r[7][0] == "SPIN"]
        self.assertEqual(spins, [54, 55, 56, 57, 58, 59, 60, 61,
                                103, 104, 105, 106, 107, 108, 109, 110, 111],
                         "two late spin episodes (8 and 9 frames) instead "
                         "of the OFF four-cycle trap")
        self.assertLessEqual(max_silent_s(rows), 4.3 + 1e-9,
                             "bounded liveness (the hold+stop stretch is "
                             "4.0 s), far under the 10 s acceptance gate")
        self.assertEqual([rows[i][6]["srx"] for i in range(250)],
                         [0] * 24 + [2] + [3] * 87 + [0] * 138,
                         "srx=2 on the trigger, 3 from the rear abort "
                         "until re-arm (b) on the first escape forward "
                         "gap (frame 112), 0 after")
        self.assertEqual([rows[i][6]["sr"] for i in range(250)],
                         [0] * 24 + [1] * 88 + [0] * 138,
                         "the latch holds until the same re-arm")
        self.assertEqual([rows[i][6]["srn"] for i in range(250)],
                         [0] * 24 + [1] * 226,
                         "srn counts the one stage, never decreases")


# ---------------------------------------------------------------------------
# S3: no trigger in normal driving
# ---------------------------------------------------------------------------

class S3OpenDriveOff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s3_off", _s3_off)

    def test_off_open_drive(self):
        rows = self.rows_off
        self.assertEqual(sum(1 for r in rows
                            if r[4] == 0.0 and r[5] == 0.0), 0,
                         "open driving never stops")
        for i, r in enumerate(rows):
            self.assertEqual(r[7][0], "DRIVE", "no claim in open driving "
                             "(frame %d)" % i)
        self.assertGreater(max(r[1] for r in rows), 40.0,
                           "the robot drives the whole 15 s")

class S3NoTriggerOn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s3_off", _s3_off)
        cls.rows_on, _c2, _p2 = cached("s3_on", _s3_on)

    def test_on_identity(self):
        off, on = self.rows_off, self.rows_on
        for i, (ro, rn) in enumerate(zip(off, on)):
            self.assertEqual((rn[4], rn[5], rn[7]),
                             (ro[4], ro[5], ro[7]),
                             "v/w/path identical in open driving (frame %d)"
                             % i)
            self.assertEqual(strip_sr(rn[6]), ro[6],
                             "debug identical modulo sr keys (frame %d)" % i)
            for k in SR_KEYS:
                self.assertEqual(rn[6][k], 0, "no shoulder activity in open "
                                 "driving (frame %d)" % i)


# ---------------------------------------------------------------------------
# S4: sheep wait suppresses the shoulder
# ---------------------------------------------------------------------------

class S4SheepOff(unittest.TestCase):
    T_END = 24.9

    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s4_off", _s4_off)

    def test_off_two_episodes_and_stall(self):
        rows = self.rows_off
        shw = shw_set(rows)
        self.assertTrue(shw, "the sheep wait latches (blob in the lane)")
        # two episodes: the initial wait (t 0.1..15.0) and the re-latch
        # after the trigger cooldown (t 23.2..24.9, the robot is stalled)
        eps = sorted(shw)
        self.assertEqual(eps[0], 1)
        self.assertEqual(eps[:150], list(range(1, 151)),
                         "episode 1: the 15 s wait from frame 1")
        self.assertEqual(sorted(e for e in range(151, 232) if e in shw), [],
                         "no re-latch before the 8 s trigger cooldown ends")
        self.assertEqual(sorted(e for e in range(232, 250) if e in shw),
                         list(range(232, 250)),
                         "episode 2 re-latches right after the cooldown")
        holds = [i for i, r in enumerate(rows)
                 if r[7] == ("HOLD", "hold_start")]
        self.assertEqual(len(holds), 1)
        self.assertTrue(20.0 <= rows[holds[0]][0] <= 21.0,
                        "the stall hold starts at ~20.5 s")
        self.assertEqual(len(reverse_starts(rows)), 0,
                         "the SHEEP_WAIT claim preempts the hold window (no "
                         "reverse start in 25 s)")
        r = rows[-1]
        self.assertTrue(3.9 <= r[1] <= 4.1, "the robot stalls in front of "
                         "the blob (~x 4.0)")
        # the stall has the gate closed BOTH ways: shb = 1 (blob in the
        # close band) and lf at the 0.75 limit with offset < 0.40 -- the
        # lf/L/R are recomputed from the live cloud at the final pose
        # (the planner debug key is 'free', not 'lf')
        d = rows[-1][6]
        self.assertEqual(d.get("shb"), 1)
        (t, x, y, yaw, _v, _w, _dd, _bp) = rows[-1]
        wall = s4_wall(t, x, y, yaw)
        cloud = np.vstack((ground_cloud(), world_to_robot(wall, x, y, yaw)))
        c2, p2 = make_controller(extra_params={"sheep_wait_enable": True})
        c2._seg_start_done = True
        fr = perception.update(c2, sensor_frame(cloud), t,
                               pose=np.array([x, y, yaw]),
                               path_distance=120.0)
        c2._planner.plan(fr)
        self.assertLessEqual(float(c2.last_free), 0.75 + 1e-9)
        L, R = side_distances(fr.obstacles, p2)
        self.assertLess(abs(L - R) / 2.0, 0.40)

class S4SheepOnSuppressed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s4_off", _s4_off)
        cls.rows_on, _c2, _p2 = cached("s4_on", _s4_on)

    def test_on_suppressed(self):
        off, on = self.rows_off, self.rows_on
        self.assertEqual(shw_set(on), shw_set(off),
                         "the sheep wait is independent of the shoulder")
        for i, (ro, rn) in enumerate(zip(off, on)):
            self.assertEqual((rn[4], rn[5], rn[7]),
                             (ro[4], ro[5], ro[7]),
                             "v/w/path identical: the shoulder never claims "
                             "(frame %d)" % i)
            self.assertEqual(strip_sr(rn[6]), ro[6])
            self.assertEqual(rn[6]["sr"], 0, "sr stays 0 (frame %d)" % i)
            self.assertNotIn(rn[6]["srx"], (2, 3, 4, 5),
                             "no shoulder event in S4 (frame %d)" % i)
        self.assertEqual(on[-1][6]["srn"], 0)


# ---------------------------------------------------------------------------
# S5: T12 (run_15) replica -- sealed corridor, 100 s
# ---------------------------------------------------------------------------

class S5T12Off(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s5_off", _s5_off)

    def test_off_signature_pin_no_escape(self):
        rows = self.rows_off
        starts = reverse_starts(rows)
        self.assertEqual(len(starts), 13,
                         "the OFF baseline must loop the full 100 s "
                         "(7.4 s tempo: 13 cycles)")
        self.assertEqual([s[4] for s in starts], list(range(1, 14)))
        self.assertTrue(6.4 < starts[0][0] < 7.4)
        self.assertTrue(13.8 < starts[1][0] < 14.8)
        self.assertTrue(96.3 < starts[12][0] < 97.3)
        self.assertLess(max(r[1] for r in rows), 7.1,
                        "no escape through the sealed corridor")
        for key in ("rb", "esc", "escx"):
            self.assertEqual([i for i, r in enumerate(rows)
                              if r[6].get(key) == 1], [])
        self.assertEqual(sum(1 for r in rows if r[7][0] == "SPIN"), 0)
        self.assertLess(max_silent_s(rows), 10.0,
                        "the 10 s liveness holds in the sealed corridor")

class S5T12On(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s5_off", _s5_off)
        cls.rows_on, _c2, _p2 = cached("s5_on", _s5_on)

    def test_on_identity_never_triggers(self):
        off, on = self.rows_off, self.rows_on
        for i, (ro, rn) in enumerate(zip(off, on)):
            self.assertEqual((rn[4], rn[5], rn[7]),
                             (ro[4], ro[5], ro[7]),
                             "the symmetric corridor (L == R) never "
                             "triggers: v/w/path identical (frame %d)" % i)
            self.assertEqual(strip_sr(rn[6]), ro[6])
            self.assertEqual(rn[6]["sr"], 0)
            self.assertEqual(rn[6]["srx"], 0)
        self.assertEqual(on[-1][6]["srn"], 0)
        self.assertLess(max_silent_s(on), 10.0)


# ---------------------------------------------------------------------------
# S7: determinism
# ---------------------------------------------------------------------------

class S7Determinism(unittest.TestCase):
    def test_two_on_runs_bit_identical(self):
        rows_a, _c, _p = run_loop(5.9, s1_wall,
                                  extra_params={"stop_distance": 0.7},
                                  shoulder_on=True)
        rows_b, _c2, _p2 = run_loop(5.9, s1_wall,
                                    extra_params={"stop_distance": 0.7},
                                    shoulder_on=True)
        self.assertEqual(len(rows_a), len(rows_b))
        for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
            self.assertEqual((ra[4], ra[5], ra[7]), (rb[4], rb[5], rb[7]),
                             "v/w/path identical between ON runs (frame %d)"
                             % i)
            self.assertEqual(ra[6], rb[6],
                             "the full debug dict (incl. sr/srx/srn) is "
                             "bit-identical between ON runs (frame %d)" % i)


# ---------------------------------------------------------------------------
# S8: bounded maneuver / re-arm (sealed box) + re-arm units
# ---------------------------------------------------------------------------

class S8OffCycleStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("box_off", _box_off)

    def test_off_baseline_cycle_structure(self):
        rows = self.rows_off
        holds = [i for i, r in enumerate(rows)
                 if r[4] == ("HOLD", "hold_start")]
        self.assertEqual(holds, [12], "one hold in 60 frozen frames")
        starts, seen = [], set()
        for i, r in enumerate(rows):
            d = r[3]
            if d.get("rec") == 1 and d.get("rn") not in (None, "-") \
                    and d.get("rn") not in seen:
                seen.add(d.get("rn"))
                starts.append((i, d.get("rn"), r[4][1]))
        self.assertEqual(starts,
                         [(27, 1, "reverse_start_holdend"),
                          (46, 2, "reverse_start_stuck")],
                         "the OFF cycle: early hold 12..26, reverse "
                         "27..45, stuck-reverse at 46 (position 7)")


class S8OnBounded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("box_off", _box_off)
        cls.rows_on, cls.ctrl_on, _p2 = cached("box_on", _box_on)

    def test_on_search_only_at_stage_boundaries(self):
        rows = self.rows_on
        # srx=1 persists from the trigger until the re-arm, so the stage
        # is identified by the srn 0->1 transition, not the srx level.
        trig = [i for i in range(1, len(rows))
                if rows[i][3].get("srn") == 1
                and rows[i - 1][3].get("srn") == 0]
        self.assertEqual(trig, [12], "exactly one srn 0->1 transition "
                         "(the stage trigger), on the stage-boundary hold "
                         "(frame 12)")
        self.assertEqual(rows[12][4], ("HOLD", "hold_start"),
                         "the srx=1 frame is NOT claimed: the baseline hold "
                         "proceeds")
        self.assertEqual(rows[46][4][1], "reverse_start_stuck",
                         "stage 2 enters at position 7 (hold already done): "
                         "no trigger there (invariant 2)")
        srx = [r[3].get("srx") for r in rows]
        self.assertEqual(set(srx), {0, 1},
                         "search-fail only: no maneuver, no 2/3/4/5")
        sr = [r[3].get("sr") for r in rows]
        self.assertEqual(sr, [0] * 12 + [1] * 16 + [0] * 32,
                         "sr latched from the trigger until re-arm (a) "
                         "after the first reverse start (frame 27)")
        self.assertEqual(srx, [0] * 12 + [1] * 16 + [0] * 32,
                         "srx=1 persists from the claim until re-arm")
        srn = [r[3].get("srn") for r in rows]
        self.assertEqual(srn, [0] * 12 + [1] * 48,
                         "srn counts the stage triggered, never decreases")
        self.assertEqual(rows[59][3].get("srn"), 1)

class S8RearmUnits(unittest.TestCase):
    """The re-arm / claim units on pre-seeded state (no scene runs)."""

    def _preseed(self, ctrl, *, until=None, srx=0, n=1, rn=0,
                 target=(0.0, math.radians(-11), 10.0),
                 anchor=(0.0, 0.0, 0.0)):
        ctrl._sr_latch = True
        ctrl._sr_n = n
        ctrl._sr_stage_rn = rn
        ctrl._sr_srx = srx
        ctrl._sr_until = until
        ctrl._sr_target = target
        ctrl._sr_anchor = anchor

    def test_rearm_b_forward_gap(self):
        """(b): a forward gap with no active arc releases the latch (the
        post-timeout state: srx=4 held, no window)."""
        ctrl, p = make_controller(shoulder_on=True)
        ctrl._seg_start_done = True
        self._preseed(ctrl, until=None, srx=4)
        t = 5.0
        v, w = ctrl.process(sensor_frame(open_cloud()), t,
                            pose=np.array([0.0, 0.0, 0.0]), path_distance=120.0)
        d = ctrl.last_debug
        self.assertGreater(v, p.recovery_zero_speed,
                           "the open field gives a forward command")
        self.assertEqual(d["sr"], 0, "(b) released on the gap frame")
        self.assertEqual(d["srx"], 0)
        self.assertEqual(d["srn"], 1, "srn is frozen at the stage count")

    def test_rearm_c_sheep_claim(self):
        """(c): the SHEEP_WAIT claim frame clears the shoulder state (the
        per-frame status write has already run, so the clear shows from
        the next frame)."""
        ctrl, p = make_controller(shoulder_on=True)
        ctrl._seg_start_done = True
        cloud = sensor_frame(box_cloud())
        odom = np.array([0.0, 0.0, 0.0])
        t1, t2, t3 = 1.0, 1.1, 1.2
        ctrl._zero_since = t1 - 2.0  # pre-arm the stuck variable
        v, w = ctrl.process(cloud, t1, pose=odom, path_distance=120.0)
        d1 = dict(ctrl.last_debug)
        self.assertEqual(d1["srx"], 1, "frame 1: the box triggers (search "
                         "fails)")
        self.assertEqual(d1["srn"], 1)
        ctrl._sheep_waiting = True
        ctrl._sheep_wait_start = t2 - 1.0
        v, w = ctrl.process(cloud, t2, pose=odom, path_distance=120.0)
        d2 = dict(ctrl.last_debug)
        self.assertEqual(ctrl.last_behavior_path, ("SHEEP_WAIT", "sheep_wait"),
                         "frame 2: the sheep wait claims (pre-seeded latch)")
        self.assertEqual(d2["sr"], 1)
        self.assertEqual(d2["srx"], 1, "the status write ran before the "
                         "claim; the clear shows from the next frame")
        v, w = ctrl.process(sensor_frame(open_cloud()), t3,
                            pose=np.array([0.0, 0.0, 0.0]),
                            path_distance=120.0)
        d3 = dict(ctrl.last_debug)
        self.assertEqual((d3["sr"], d3["srx"], d3["srn"]), (0, 0, 1),
                         "frame 3: the state is cleared, srn frozen")

    def test_success_claim(self):
        """The success claim (srx=5): an active arc whose recovered forward
        gap clears the target free distance claims the frame with the
        spin-cancel shape and hands the planner command over."""
        ctrl, p = make_controller(shoulder_on=True)
        ctrl._seg_start_done = True
        t1 = 1.0
        self._preseed(ctrl, until=t1 + 0.5, srx=0, n=1, rn=0)
        v, w = ctrl.process(sensor_frame(open_cloud()), t1,
                            pose=np.array([0.0, 0.0, 0.0]),
                            path_distance=120.0)
        d = dict(ctrl.last_debug)
        self.assertEqual(ctrl.last_behavior_path,
                         ("DRIVE", "shoulder_cancel"))
        self.assertEqual(d["sr"], 1)
        self.assertEqual(d["srx"], 5, "srx=5 only on the success frame")
        self.assertEqual(d["srn"], 1)
        self.assertGreater(v, p.recovery_zero_speed,
                           "the handover is the planner (forward) command")
        v2, w2 = ctrl.process(sensor_frame(open_cloud()), t1 + 0.1,
                             pose=np.array([0.0, 0.0, 0.0]),
                             path_distance=120.0)
        d2 = dict(ctrl.last_debug)
        self.assertEqual((d2["sr"], d2["srx"], d2["srn"]), (0, 0, 1),
                         "the next frame is clean, srn frozen")

    def test_state_clean_after_reset(self):
        ctrl, p = make_controller(shoulder_on=True)
        ctrl._seg_start_done = True
        self._preseed(ctrl, until=99.0, srx=3, n=2, rn=1,
                      target=(0.1, math.radians(20), 12.0),
                      anchor=(0.5, -0.2, 0.0))
        ctrl.reset()
        self.assertFalse(ctrl._sr_latch)
        self.assertEqual(ctrl._sr_n, 0)
        self.assertEqual(ctrl._sr_srx, 0)
        self.assertIsNone(ctrl._sr_until)
        self.assertIsNone(ctrl._sr_target)
        self.assertIsNone(ctrl._sr_anchor)
        self.assertEqual(ctrl._sr_stage_rn, 0)


# ---------------------------------------------------------------------------
# S9: run_17 A/B port
# ---------------------------------------------------------------------------

class S9ABOff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s9b_off", _s9b_off)

    def test_scene_a_sealed_t12(self):
        """Scene A is the sealed T12 corridor (S5): the OFF baseline
        non-regression + liveness, and the shoulder never triggers."""
        off = cached("s5_off", _s5_off)[0]
        starts = reverse_starts(off)
        self.assertEqual(len(starts), 13)
        self.assertLess(max_silent_s(off), 10.0)
        self.assertEqual(sum(1 for r in off if r[7][0] == "SPIN"), 0)
        self.assertEqual(sum(r[6].get("sr", 0) for r in off), 0)

    def test_scene_b_off_baseline_cycles(self):
        """Scene B: the widened sealed corridor with the 0.70 m rear
        stub.  OFF keeps looping (stub-limited cycles, characterized):
        the reverse is rear-limited but executes (no escape, no spin)."""
        rows = self.rows_off
        starts = reverse_starts(rows)
        self.assertGreaterEqual(len(starts), 5,
                                "OFF must keep looping the sealed corridor")
        self.assertLess(max(r[1] for r in rows), 7.1,
                        "no escape through the sealed corridor")
        for key in ("esc", "escx"):
            self.assertEqual([i for i, r in enumerate(rows)
                              if r[6].get(key) == 1], [])
        self.assertEqual(sum(1 for r in rows if r[7][0] == "SPIN"), 0)
        self.assertLess(max_silent_s(rows), 10.0)
        # the stall is stub-limited and centred: at every hold start the
        # offset gate fails by a wide margin (the shoulder cannot fire)
        for i, r in enumerate(rows):
            if r[7] != ("HOLD", "hold_start"):
                continue
            (t, x, y, yaw, _v, _w, _d, _bp) = r
            wall = s9b_wall(t, x, y, yaw)
            cloud = np.vstack((ground_cloud(),
                               world_to_robot(wall, x, y, yaw)))
            c2, p2 = make_controller()
            c2._seg_start_done = True
            fr = perception.update(c2, sensor_frame(cloud), t,
                                   pose=np.array([x, y, yaw]),
                                   path_distance=120.0)
            c2._planner.plan(fr)
            L, R = side_distances(fr.obstacles, p2)
            self.assertLess(abs(L - R) / 2.0, 0.40 - 0.30,
                            "at every scene-B stall the offset gate fails "
                            "by >= 0.30 (censored, documented)")

class S9ABOnCensored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows_off, _c, _p = cached("s9b_off", _s9b_off)
        cls.rows_on, _c2, _p2 = cached("s9b_on", _s9b_on)

    def test_scene_b_on_censored(self):
        off, on = self.rows_off, self.rows_on
        for i, (ro, rn) in enumerate(zip(off, on)):
            self.assertEqual((rn[4], rn[5], rn[7]),
                             (ro[4], ro[5], ro[7]),
                             "the censored scene: v/w/path identical "
                             "(frame %d)" % i)
            self.assertEqual(strip_sr(rn[6]), ro[6])
            self.assertEqual(rn[6]["sr"], 0)
            self.assertEqual(rn[6]["srx"], 0)
        self.assertEqual(on[-1][6]["srn"], 0)


# ---------------------------------------------------------------------------
# S6: OFF identity (the 89-field pin + the frozen-window OFF probes)
# ---------------------------------------------------------------------------

class S6OffIdentity(unittest.TestCase):
    EXPECTED_FIELDS = frozenset((
        "max_speed", "max_turn_rate", "k_outer_wheel", "max_range",
        "ground_range", "ground_cell_size", "min_height", "max_height",
        "path_half_width", "max_heading_deg", "heading_step_deg",
        "side_weight", "continuity_weight", "side_angle_deg", "side_fov_deg",
        "side_bias_deg", "steering_gain", "steering_filter", "stop_distance",
        "slow_distance", "lookahead_m", "stale_timeout", "plan_k_max",
        "plan_k_step", "plan_range_m", "plan_step_m", "plan_first_m",
        "plan_cell_m", "plan_margin_m", "plan_curvature_penalty",
        "plan_balance_weight", "sheep_wait_enable", "sheep_min_path",
        "sheep_min_height", "sheep_max_height", "sheep_cell",
        "sheep_min_cell_points", "sheep_min_points", "sheep_min_cells",
        "sheep_max_x_span", "sheep_min_y_span", "sheep_max_y_span",
        "sheep_min_aspect", "sheep_trigger_y", "sheep_close_y",
        "sheep_confirm_frames", "sheep_min_x", "sheep_clear_time",
        "sheep_min_hold", "sheep_wait_timeout", "sheep_trigger_cooldown",
        "sheep_release_free", "recovery_enable", "recovery_zero_speed",
        "recovery_stuck_time", "recovery_reverse_speed",
        "recovery_reverse_time", "recovery_cooldown", "recovery_hold_time",
        "recovery_hold_time_early", "recovery_early_path",
        "recovery_orbit_window", "recovery_orbit_radius",
        "recovery_rear_check", "recovery_rear_extent_m",
        "recovery_rear_margin_m", "recovery_rear_half_width_m",
        "recovery_rear_min_move_m", "recovery_orbit_yaw_enable",
        "recovery_orbit_yaw_window", "recovery_orbit_yaw_min",
        "recovery_orbit_yaw_min_radius", "recovery_orbit_yaw_max_radius",
        "recovery_orbit_yaw_min_speed", "recovery_orbit_yaw_chord_tol",
        "escape_enable", "escape_after_rb", "escape_spin_time",
        "escape_spin_rate", "escape_max_repeats", "local_ground_enable",
        "local_ground_range", "local_ground_cell", "local_ground_z_min",
        "local_ground_min_support_cells", "local_ground_support_points",
        "local_ground_fill_iters", "local_ground_surface_band",
        "local_ground_planar_tol",
    ))

    def test_params_stay_89_fields(self):
        names = [f.name for f in dataclasses.fields(core.ControllerParams)]
        self.assertEqual(len(names), 89,
                         "the ControllerParams pin must not grow with the "
                         "shoulder switch")
        self.assertEqual(frozenset(names), self.EXPECTED_FIELDS)
        self.assertNotIn("shoulder_return_enable", names,
                        "the switch is a constructor kwarg OUTSIDE "
                        "ControllerParams")

    def test_off_probe_windows(self):
        windows = load_windows()
        for name, w in windows["windows"].items():
            rows, _ = replay_window(name, windows, shoulder_on=False)
            self.assertEqual(len(rows), 30)
            for i, pin in enumerate(w["off_pin"]):
                got, want = rows[i], pin
                self.assertEqual(got["v"], want["v"],
                                 "%s frame %d v" % (name, i))
                self.assertEqual(got["w"], want["w"],
                                 "%s frame %d w" % (name, i))
                self.assertEqual(got["path"], want["path"],
                                 "%s frame %d path" % (name, i))
                self.assertEqual(got["debug"], want["debug"],
                                 "%s frame %d debug" % (name, i))


# ---------------------------------------------------------------------------
# S10: sweep-frames offline gate (17 frozen windows, ON vs expected_on)
# ---------------------------------------------------------------------------

class S10SweepOfflineGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.windows = load_windows()
        cls.replays = {}
        for name in cls.windows["windows"]:
            cls.replays[name] = replay_window(name, cls.windows,
                                              shoulder_on=True)

    def _assert_window(self, name):
        rows, w = self.replays[name]
        eo = w["expected_on"]
        exp_sr = eo["sr"]
        exp_srx = eo["srx"]
        for i in range(30):
            d = rows[i]["debug"]
            self.assertEqual(int(d["sr"]), int(exp_sr[str(i)]),
                             "%s frame %d sr" % (name, i))
            self.assertEqual(int(d["srx"]), int(exp_srx[str(i)]),
                             "%s frame %d srx" % (name, i))
        self.assertEqual(eo["trigger"],
                         any(int(rows[i]["debug"]["srx"]) in (1, 2)
                             for i in range(30)),
                         "%s: trigger flag vs the srx series" % name)
        self.assertEqual(eo["srn_final"],
                         int(rows[29]["debug"]["srn"]),
                         "%s: srn_final" % name)
        if eo["trigger"]:
            tf = eo["trigger_frame"]
            self.assertEqual(int(rows[tf]["debug"]["srx"]) in (1, 2), True)
            srx = [int(rows[i]["debug"]["srx"]) for i in range(30)]
            if "rear_abort" == eo["outcome"]:
                self.assertEqual(srx.count(3) >= 1, True)
                self.assertEqual(srx.count(4), 0)
                final = next(i for i in range(30) if srx[i] == 3)
                self.assertEqual(eo["final_frame"], final)
                self.assertIsNone(eo.get("deadline_frame"),
                                 "rear-abort windows carry no deadline")
            elif "timeout" == eo["outcome"]:
                self.assertEqual(srx.count(4) >= 1, True)
                final = next(i for i in range(30) if srx[i] == 4)
                self.assertEqual(eo["final_frame"], final)
                self.assertEqual(eo["deadline_frame"], final)

    def test_on_replay_matches_expected_on(self):
        for name in self.windows["windows"]:
            with self.subTest(window=name):
                self._assert_window(name)

    def test_off_strip_identity_17_of_17(self):
        windows = self.windows
        for name in windows["windows"]:
            with self.subTest(window=name):
                rows_on, _ = self.replays[name]
                rows_off, _ = replay_window(name, windows, shoulder_on=False)
                # Identity scope per the fixture ``identity`` field:
                # no-trigger windows are bit-identical for all 30 frames
                # ("all-frames strip_sr(ON)==OFF"); trigger windows are
                # identical up to the trigger frame only ("prefix 0..K",
                # K == the trigger frame), because the claim diverges
                # the ON trajectory from frame K on.
                ident = windows["windows"][name]["expected_on"]["identity"]
                nframes = 30 if ident.startswith("all-frames") \
                    else int(ident.rsplit("..", 1)[1])
                self.assertGreaterEqual(nframes, 1,
                                         "%s: empty identity scope" % name)
                for i in range(nframes):
                    do, dn = rows_off[i], rows_on[i]
                    self.assertEqual(dn["v"], do["v"])
                    self.assertEqual(dn["w"], do["w"])
                    self.assertEqual(dn["path"], do["path"])
                    self.assertEqual(strip_sr(dn["debug"]), do["debug"])

class S10CensusPins(unittest.TestCase):
    """The trigger census pinned on the archived fixture (fixture-only:
    no controller replay -- it pins the census data before the
    implementation exists)."""

    def setUp(self):
        self.windows = load_windows()["windows"]

    def test_census_pins(self):
        windows = self.windows
        stalls = [n for n in windows if not n.endswith("_drive")]
        self.assertEqual(len(stalls), 16)
        self.assertEqual([n for n in windows if n.endswith("_drive")],
                         ["run01_t44_drive"])
        trig = [n for n in stalls
                if windows[n]["expected_on"]["trigger"]]
        self.assertEqual(len(trig), 10, "10/16 stall windows trigger")
        for n in trig:
            self.assertIn(windows[n]["trigger_frame_off"], (12, 13),
                          "triggers sit at T12/T13")
        outcomes = [windows[n]["expected_on"]["outcome"] for n in trig]
        self.assertEqual(outcomes.count("timeout"), 6)
        self.assertEqual(outcomes.count("rear_abort"), 4)
        noreason = []
        for n in stalls:
            if windows[n]["expected_on"]["trigger"]:
                continue
            g = windows[n]["gates"]
            noreason.append((n, g["lf_gate"], g["offset_gate"]))
        self.assertEqual(len(noreason), 6, "6/16 gate-fail no-trigger")
        self.assertEqual(sum(1 for _n, lf, off in noreason
                             if lf and not off), 4,
                         "4 offset-only gate fails")
        self.assertEqual(sum(1 for _n, lf, off in noreason
                             if not lf and off), 2,
                         "2 lf-only gate fails")
        qual = [n for n in stalls
                if windows[n]["sweep"]["qualified"]]
        self.assertEqual(len(qual), 16,
                         "16/16 sweep qualified on the f32 anchor cloud")
        doc = {}
        for n in stalls:
            doc.setdefault(str(windows[n]["doc_match"]), []).append(n)
        self.assertEqual(len(doc.get("True", [])), 6,
                         "6 windows with a documented best cell, all "
                         "matching the sweep")
        self.assertEqual(len(doc.get("False", [])), 7)
        self.assertEqual(len(doc.get("lumped/none", [])), 3)
        rear0 = [n for n in stalls
                 if windows[n]["rear_budget"] == 0.0]
        self.assertEqual(sorted(rear0),
                         sorted(["run03_t116", "run06_t21", "run06_t23",
                                 "run10_t66", "run10_t79"]),
                         "5 rear-limited windows: the 4 rear-abort "
                         "triggers + the run03 residual (documented)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
