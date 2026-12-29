#!/usr/bin/env python3
"""Early-boundary gate (Idea 52) red/green suite.

The gate re-gates the three recovery reverse starts (hold-end, orbit,
stuck-after-hold) on context: an episode that begins early in the run
(path_distance < recovery_early_path), at a curved position
(|prev_kappa| >= gate.kappa_min), or close to a rear boundary (rear
clearance below the full reverse travel) answers the would-be reverse
with either a bounded forward-only realign window (the sharper probe
arc free >= realign_min_free_m) or the shared bounded spin/zero abort.
Mid-row, straight, far-boundary episodes are untouched and the default
(gate OFF) path is bit-identical.

No track files, ground truth, or seeds enter the controller under
test: the natural-path scenes are synthetic world-anchored geometry
streamed through ``ControllerCore.process`` with an open-loop pose
integration.  The f50-class start-loss case (T6) has no fixture in
this workspace and is covered by a clean synthetic scene, openly
documented as such (no seed or fixture name is claimed anywhere in
this module).

Conventions carried over from the stillstand and start-escape suites:
- scene builders + fixed-pose ``Run``/``run_static`` (stillstand),
- open-loop pose integration (start_escape),
- per-frame last_debug key set and INSERTION ORDER are pinned,
- node params via the AST ``declare_parameter`` defaults of
  scripts/racer.py (own minimal extraction below; the
  ``early_boundary_enable`` declaration with default False is part of
  T1),
- the gate-OFF golden ``test/fixtures/early_boundary_off_probe.json``
  (Scene W, node params, v0.7 production switch kwargs) pins the
  OFF bit-identity with a ControllerParams asdict drift guard.

Pinned run (single-thread BLAS, isolated cores; no Gazebo, no
network; script form because the stdlib ``test`` package shadows
this directory under ``python3 -m unittest test/...``):
    nice -n 19 taskset -c 4-11 env OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    python3 test/test_early_boundary.py -v
"""

import ast
import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "scripts"))
sys.path.insert(0, str(_HERE / "start_escape"))

import behavior  # noqa: E402  (scripts/; gate seam)
import core  # noqa: E402  (scripts/)
import fixture_gen as fg  # noqa: E402  (start_escape/; world<->sensor transforms)

_DT = 0.1
_RACER = _HERE.parent / "scripts" / "racer.py"

# Candidate debug keys the gate may add (ON-only; never written when
# the gate never fires).  The cumulative B1-v2 event counters
# (egc/ebac/ebcc) are ON-only in the same sense: a zero counter writes
# no key, so the all-OFF stream stays bit-identical.
_CAND_KEYS = frozenset({"eg", "eb", "ebf", "ebc",
                       "egc", "ebac", "ebcc"})

# Anchor-static telemetry keys (ON-only with the default-ON
# sheep_anchor_static_enable switch; the same zero-counter-writes-no-
# key rule).  Part of the OFF-union key contract of T5/T7.
_ANCHOR_TELEM_KEYS = frozenset({"shas", "shag", "shagc", "shasc"})

# Behaviour-layer recovery-regime keys a gated scene may write when ON
# diverges into recovery (rb/esc/rc/... that the same-scene OFF never
# writes at that frame) plus the start-escape guard keys (ret/lost):
# part of the OFF-union key contract of T3/T5/T7.
_STD_RECOVERY_KEYS = frozenset({
    "rec", "rn", "rhold", "hra", "rc", "rb",
    "esc", "escx", "roy", "ret", "lost"})

# Behaviour-layer sheep-regime keys (wait/notice/timeout-decay/
# pre-regime): a diverged odometry can trigger them in the ON run
# where the same-scene OFF run stays in reverse/hold.
_STD_SHEEP_KEYS = frozenset({
    "shw", "shsw", "shdh", "shc", "shb", "shd", "shpr", "shsx"})

# The full allowed ON-side key vocabulary outside the OFF union.
_STD_REGIME_KEYS = _STD_RECOVERY_KEYS | _STD_SHEEP_KEYS

# ---------------------------------------------------------------------------
# Node params: own minimal AST declare_parameter extraction
# ---------------------------------------------------------------------------

def _declared_params():
    """All ``self.declare_parameter("name", default)`` in racer.py as
    ``{name: default}`` (own minimal AST, like the
    characterization tools)."""
    tree = ast.parse(_RACER.read_text())
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "declare_parameter"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[1], ast.Constant)):
            continue
        out[str(node.args[0].value)] = node.args[1].value
    return out


def _node_defaults():
    """The node's declared defaults restricted to the ControllerParams
    fields; T1 drift-checks the source (racer.py) against this table."""
    declared = _declared_params()
    return {f.name: declared[f.name]
            for f in dataclasses.fields(core.ControllerParams())
            if f.name in declared}


_NODE_DEFAULTS = _node_defaults()


def node_params():
    """ControllerParams built from the node's declared defaults."""
    return core.ControllerParams(**_NODE_DEFAULTS)


def _mount():
    return core.LidarMount(x=0.03839, y=0.0, z=0.49122, roll=0.0,
                           pitch=0.3490658504, yaw=0.0)


# v0.7 production switch kwargs (measurement copy); the candidate gate
# kwarg is added by _kws_on().
_KWS_OFF = dict(
    start_escape_guard=core.StartEscapeGuard(),
    hold_short_enable=True,
    sheep_prereg_enable=True,
    sheep_static_rehold_enable=True,
    sheep_static_rehold_window=90.0,
    sheep_static_rehold_radius=1.0,
    sheep_edge_confirm_enable=True,
    sheep_timeout_decay_enable=True,
    sheep_timeout_decay_reset_path=20.0)


def _kws_on():
    kws = dict(_KWS_OFF)
    kws["early_boundary_gate"] = core.EarlyBoundaryGate()
    # B1-v2: the measurement copy runs the anchor-static switch ON
    # (node default sheep_anchor_static_enable=True); the T7 replays
    # are re-pinned with this combination (guard-scoped: no confirmed
    # anchor -> the guard can never fire in these fixtures).
    kws["sheep_anchor_static_enable"] = True
    return kws


def _kws_on_or_off():
    """ON kwargs once the gate exists (green state); in the red state
    there is no gate, so ON is OFF-identical by construction and the
    control comparison below still runs."""
    if hasattr(core, "EarlyBoundaryGate"):
        return _kws_on()
    return dict(_KWS_OFF)


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------

def ground_cloud(x_min=-2.0, x_max=9.0, y_lim=4.0, step=0.5):
    xv, yv = np.meshgrid(
        np.arange(x_min, x_max + 1e-9, step),
        np.arange(-y_lim, y_lim + 1e-9, step))
    return np.column_stack((xv.ravel(), yv.ravel(),
                            np.zeros_like(xv).ravel()))


def wall_cloud(x0=0.7, x1=2.8, y0=-8.0, y1=8.0,
               heights=(0.34, 0.46, 0.58), dx=0.08, dy=0.4):
    """Dense crown wall (stillstand convention): full corridor width ->
    every planner arc closes early (free ~0.5, v = 0)."""
    pts = []
    for x in np.arange(x0, x1 + 1e-9, dx):
        for y in np.arange(y0, y1 + 1e-9, dy):
            for z in heights:
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def sensor_frame(robot_points):
    """Base-frame points back into the lidar sensor frame for process()."""
    m = _mount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


# -- Scene W: tight row curve + boundary wall (the wedge) -------------------
# Row curvature 0.40, width 1.0, length 2.6, the robot 0.10 m right of
# the row centre line at the row start (world = robot frame at the stall
# pose); a boundary wall behind at x = -1.0 (rear clearance 1.0 m,
# inside the gate envelope).  Raster-verified at the stall pose:
# planner argmax free 0.75 (v = 0), probe +0.45 free 2.00.

_KAPPA_ROW = 0.40
_W_WIDTH = 1.0
_W_LENGTH = 2.6
_W_OFF = 0.10
_W_BOUNDX = -1.0


def _arc_cloud(x0, y0, kappa, s0, s1, n=200,
               heights=(0.34, 0.46, 0.58)):
    s = np.linspace(s0, s1, n)
    a = kappa * s
    x = x0 + np.sin(a) / kappa
    y = y0 + (1.0 - np.cos(a)) / kappa
    parts = []
    for h in heights:
        parts.append(np.column_stack((x, y, np.full_like(x, h))))
    return np.vstack(parts)


def _seg_cloud(x1, y1, x2, y2, n=120,
               heights=(0.34, 0.46, 0.58)):
    ts = np.linspace(0.0, 1.0, n)
    x = x1 + (x2 - x1) * ts
    y = y1 + (y2 - y1) * ts
    parts = []
    for h in heights:
        parts.append(np.column_stack((x, y, np.full_like(x, h))))
    return np.vstack(parts)


def scene_w_world():
    return np.vstack([
        ground_cloud(x_max=10.0),
        _arc_cloud(0.0, _W_OFF - _W_WIDTH / 2.0, _KAPPA_ROW, 0.0,
                   _W_LENGTH),
        _arc_cloud(0.0, _W_OFF + _W_WIDTH / 2.0, _KAPPA_ROW, 0.0,
                   _W_LENGTH),
        _seg_cloud(_W_BOUNDX, -1.0, _W_BOUNDX, 1.0),
    ])


# ---------------------------------------------------------------------------
# Replay drivers
# ---------------------------------------------------------------------------

class Run:
    """Per-frame record of one controller pass over a scene."""

    def __init__(self):
        self.rows = []          # (t, v, w, dbg dict, behavior_path)
        self.v = []
        self.w = []
        self.dbg = []
        self.path = []
        self.t = []
        self.pose = []         # (x, y, yaw) odom pose per frame


def run_static(ctrl, cloud, t_end=15.0, dt=_DT, path_distance=150.0):
    """Fixed-odom (lock-up) driver: one static robot-frame cloud every
    frame (the stillstand convention)."""
    r = Run()
    for i in range(int(round(t_end / dt))):
        t = round(i * dt, 10)
        v, w = ctrl.process(sensor_frame(cloud), t,
                            pose=np.array([0.0, 0.0, 0.0]),
                            path_distance=path_distance)
        r.rows.append((t, float(v), float(w),
                       dict(ctrl.last_debug), ctrl.last_behavior_path))
        r.t.append(t)
        r.v.append(float(v))
        r.w.append(float(w))
        r.dbg.append(dict(ctrl.last_debug))
        r.path.append(ctrl.last_behavior_path)
        r.pose.append((0.0, 0.0, 0.0))
    return r


def run_world(ctrl, world, t_end=25.0, dt=_DT, path_distance=50.0,
               pose0=(0.0, 0.0, 0.0)):
    """Open-loop kinematic driver over a world-anchored cloud (the
    start-escape integration: yaw mid-step, pose from the commanded
    v/w)."""
    mount = _mount()
    r = Run()
    pose = list(pose0)
    for i in range(int(round(t_end / dt))):
        t = round(i * dt, 10)
        pv = np.asarray(pose, dtype=float)
        sensor = fg.to_sensor_frame(fg.world_to_base(world, pv), mount)
        v, w = ctrl.process(sensor, t, pose=pv, path_distance=path_distance)
        r.rows.append((t, float(v), float(w),
                       dict(ctrl.last_debug), ctrl.last_behavior_path))
        r.t.append(t)
        r.v.append(float(v))
        r.w.append(float(w))
        r.dbg.append(dict(ctrl.last_debug))
        r.path.append(ctrl.last_behavior_path)
        r.pose.append(tuple(pose))
        my = pose[2] + 0.5 * float(w) * dt
        pose = [pose[0] + float(v) * math.cos(my) * dt,
                pose[1] + float(v) * math.sin(my) * dt,
                pose[2] + float(w) * dt]
    return r


def reverse_starts(r):
    """(t, issuing) pairs of reverse-start frames (all three sites)."""
    return [(t, p[1]) for (t, _, _, _, p) in r.rows
            if p is not None and p[0] == "REVERSE"
            and p[1].startswith("reverse_start")]


def frames_with_key(r, key, val=1):
    return [(t, i) for i, (t, _, _, d, _) in enumerate(r.rows)
            if d.get(key) == val]


def max_abs_w(r):
    return max(abs(w) for w in r.w)


# ---------------------------------------------------------------------------
# T1: node contract + constructor + gate thresholds
# ---------------------------------------------------------------------------

class T1NodeContract(unittest.TestCase):
    def test_declares_early_boundary_enable_default_off(self):
        declared = _declared_params()
        self.assertIn("early_boundary_enable", declared,
                      "racer.py must declare early_boundary_enable")
        self.assertIs(type(declared["early_boundary_enable"]), bool,
                      "early_boundary_enable must be a bool parameter")
        self.assertEqual(declared["early_boundary_enable"], False,
                         "early_boundary_enable must default to False "
                         "(bit-identical baseline)")

    def test_core_accepts_gate_kwarg(self):
        ctrl = core.ControllerCore(_mount(), core.ControllerParams(),
                                   early_boundary_gate=None)
        self.assertIsNone(ctrl.early_boundary_gate)
        self.assertIsNone(ctrl._eb_until)
        g = core.EarlyBoundaryGate()
        ctrl_on = core.ControllerCore(_mount(), core.ControllerParams(),
                                      early_boundary_gate=g)
        self.assertIsNotNone(ctrl_on.early_boundary_gate)

    def test_gate_thresholds(self):
        g = core.EarlyBoundaryGate()
        for name, val in dict(
                kappa_min=0.2,
                kappa_probe=0.45,
                realign_min_free_m=1.8,
                realign_speed=0.5,
                realign_max_s=3.0,
                realign_stop_margin_m=0.5).items():
            self.assertEqual(getattr(g, name), val,
                             "EarlyBoundaryGate.%s drifted" % name)


# ---------------------------------------------------------------------------
# T2: OFF probe bit-identical (Scene W, gate OFF)
# ---------------------------------------------------------------------------

class T2OffProbe(unittest.TestCase):
    def test_off_path_bit_identical_to_base_fixture(self):
        fixture = json.loads((_HERE / "fixtures"
                             / "early_boundary_off_probe.json")
                            .read_text())
        # params drift guard: the fixture was generated with the
        # node-default ControllerParams of this worktree's base commit
        meta = fixture["meta"]
        live = dataclasses.asdict(node_params())
        self.assertEqual(set(live), set(meta["params"]),
                         "ControllerParams field set drifted")
        for key, val in meta["params"].items():
            self.assertEqual(live[key], val,
                             "node default drifted: %s" % key)
        ctrl = core.ControllerCore(_mount(), node_params(), **_KWS_OFF)
        r = run_world(ctrl, scene_w_world(), t_end=meta["t_end"],
                      dt=meta["dt"], path_distance=meta["path_distance"])
        self.assertEqual(len(r.rows), len(fixture["frames"]))
        for i, fr in enumerate(fixture["frames"]):
            t, v, w, d, p = r.rows[i]
            self.assertEqual(repr(v), fr["v"], "frame %d: v differs" % i)
            self.assertEqual(repr(w), fr["w"],
                             "frame %d: w differs" % i)
            self.assertEqual(
                [[k, repr(x)] for k, x in d.items()], fr["dbg"],
                "frame %d: last_debug differs" % i)
            self.assertEqual(p if isinstance(p, str) else list(p),
                             fr["path"],
                             "frame %d: behavior path differs" % i)


# ---------------------------------------------------------------------------
# T3: gate terms (unit, static lock-up scenes)
# ---------------------------------------------------------------------------

class T3GateTerms(unittest.TestCase):
    """Static robot-frame scenes, fixed odom: the gate decision at the
    would-be reverse start is what is under test.  Gated scenes must
    show zero REVERSE frames and zero backward motion; the spin escape
    (the abort fallback) must appear within 15 s and stay bounded.
    The mid-row straight far-rear scene must be frame-identical ON vs
    OFF (including the legal reverse).

    Scene notes (probe-verified): every static lock-up scene needs the
    ground base (without it perception drops the wall, nobs = 0, the
    planner stays open and nothing stalls).  The curved term is pinned
    at the gate seam instead of scene-level: in any scene that stalls
    the planner the chord is blocked within the stop distance, every
    arc then scores at or below the chord (0.12 m cell inflation vs
    the arc lateral growth within 0.9 m), the stall geometry
    converges prev_kappa to ~0 by the reverse frame (planner v=0-
    branch low-pass), and the term's context logic cannot be
    exercised scene-level; the natural curved context (sustained
    high-kappa driving, e.g. a corner string feeding the orbit
    reverse) is covered by the T7 replays."""

    WALL = wall_cloud()
    WALL_REAR = wall_cloud(x0=-2.0, x1=-0.9)
    GND = ground_cloud()
    SIDE = wall_cloud(y0=-0.9, y1=0.9)

    def _run(self, cloud, path_distance, preset_kappa=0.0, **kws):
        ctrl = core.ControllerCore(_mount(), node_params(), **kws)
        if preset_kappa:
            ctrl.prev_kappa = preset_kappa
        return run_static(ctrl, cloud, t_end=15.0,
                          path_distance=path_distance)

    def _assert_gated(self, r_on, r_off, label):
        self.assertEqual(len(reverse_starts(r_on)), 0,
                         "%s: the gated reverse must not start" % label)
        self.assertEqual(sum(1 for v in r_on.v if v < 0.0), 0,
                         "%s: no backward motion allowed" % label)
        self.assertTrue(
            any(d.get("esc") == 1 for d in r_on.dbg),
            "%s: the spin fallback must appear within 15 s" % label)
        self.assertLessEqual(max_abs_w(r_on), 1.6 + 1e-6,
                             "%s: the spin must stay within the escape "
                             "rate" % label)
        for i, (t, v, w, d, p) in enumerate(r_on.rows):
            self.assertLessEqual(
                set(d) - set(r_off.rows[i][3]),
                _CAND_KEYS | _STD_REGIME_KEYS,
                "%s frame %d: only candidate or behaviour-regime keys "
                "may be added" % (label, i))

    def test_early_term_gates(self):
        cloud = np.vstack((self.WALL, self.GND))
        r_on = self._run(cloud, path_distance=50.0, **_kws_on())
        r_off = self._run(cloud, path_distance=50.0, **_KWS_OFF)
        self.assertTrue(reverse_starts(r_off),
                        "control: OFF must reverse on the early scene")
        self._assert_gated(r_on, r_off, "early")

    def test_mid_straight_rear_open_not_gated(self):
        cloud = np.vstack((self.SIDE, self.GND))
        r_on = self._run(cloud, path_distance=150.0,
                        **_kws_on_or_off())
        r_off = self._run(cloud, path_distance=150.0, **_KWS_OFF)
        self.assertTrue(reverse_starts(r_on),
                        "mid-row straight far-rear must keep the reverse")
        for i, (t, v, w, d, p) in enumerate(r_off.rows):
            t1, v1, w1, d1, p1 = r_on.rows[i]
            self.assertEqual((repr(v), repr(w)), (repr(v1), repr(w1)),
                             "frame %d: ON command must be OFF-identical"
                             % i)
            self.assertEqual([[k, repr(x)] for k, x in d.items()],
                             [[k, repr(x)] for k, x in d1.items()],
                             "frame %d: ON last_debug (order+values) "
                             "must be OFF-identical" % i)
            self.assertEqual(p, p1,
                             "frame %d: ON path must be OFF-identical"
                             % i)

    def test_curved_term_gates_at_gate_seam(self):
        """The curved term at the gate seam: |prev_kappa| >= kappa_min
        gates a mid-run would-be reverse (pd >= 100, rear clear); below
        kappa_min it must not gate.  Pinned here (not scene-level): see
        the class docstring for why a stalling scene converges
        prev_kappa to ~0 by the reverse frame."""
        p = node_params()
        g = core.EarlyBoundaryGate()
        ctrl = core.ControllerCore(_mount(), p, **_kws_on())
        ctrl.prev_kappa = 0.3
        self.assertTrue(
            behavior._eb_gate_active(ctrl, p, g, self.WALL, 150.0),
            "curved term: |prev_kappa| = 0.3 >= 0.2 must gate")
        ctrl.prev_kappa = -0.35
        self.assertTrue(
            behavior._eb_gate_active(ctrl, p, g, self.WALL, 150.0),
            "curved term: the sign must not matter")
        ctrl.prev_kappa = 0.1
        self.assertFalse(
            behavior._eb_gate_active(ctrl, p, g, self.WALL, 150.0),
            "below kappa_min, mid-run, rear clear: must not gate")
        ctrl.prev_kappa = 0.1
        self.assertTrue(
            behavior._eb_gate_active(ctrl, p, g, self.WALL, 50.0),
            "the early term (pd < 100) must gate regardless of kappa")

    def test_near_boundary_term_gates(self):
        cloud = np.vstack((self.WALL, self.WALL_REAR, self.GND))
        r_on = self._run(cloud, path_distance=150.0, **_kws_on())
        r_off = self._run(cloud, path_distance=150.0, **_KWS_OFF)
        self.assertTrue(reverse_starts(r_off),
                        "control: OFF must reverse with the rear wall at "
                        "0.9 m")
        self._assert_gated(r_on, r_off, "near-boundary")

    def test_early_and_curved_gate(self):
        """Both terms at once (early path distance plus a one-shot
        preset curvature the planner's low-pass decays before the
        reverse frame): the early term carries the gate; the scene
        must still stay gated end-to-end."""
        cloud = np.vstack((self.WALL, self.GND))
        r_on = self._run(cloud, path_distance=50.0,
                         preset_kappa=0.3, **_kws_on())
        r_off = self._run(cloud, path_distance=50.0,
                         preset_kappa=0.3, **_KWS_OFF)
        self._assert_gated(r_on, r_off, "early+curved")


# ---------------------------------------------------------------------------
# T4: realign window mechanics (seam; the window state is preset, like
# the start-escape F1/F2 tests)
# ---------------------------------------------------------------------------

class T4RealignWindow(unittest.TestCase):
    def _core(self, cloud):
        ctrl = core.ControllerCore(_mount(), node_params(),
                                   **_kws_on())
        ctrl.last_debug = {}
        return ctrl

    def test_window_holds_forward_bounded(self):
        """Preset active window on the Scene W stall pose: the window
        claims the frames with the bounded forward scan (v =
        realign_speed, |w| = |kappa| * realign_speed), eb = 1, no ebf
        (the arm frame is the gate decision, not the preset), the
        planner stays blocked so no cancel; the expiry writes eb = 0
        and the chain never claims REALIGN again."""
        ctrl = self._core(scene_w_world())
        ctrl._eb_until = 0.0 + 2.0
        ctrl._eb_kappa = 0.45
        r = run_world(ctrl, scene_w_world(), t_end=6.0,
                      path_distance=50.0)
        realign = [(t, i) for i, (t, v, w, d, p) in enumerate(r.rows)
                   if p is not None and p[0] == "REALIGN"]
        self.assertTrue(realign, "the window must claim frames")
        t_last, i_last = realign[-1]
        for t, i in realign:
            v, w, d, p = r.rows[i][1], r.rows[i][2], r.rows[i][3], \
                r.rows[i][4]
            self.assertEqual(v, 0.5,
                             "realign forward speed must be 0.5")
            self.assertLessEqual(abs(w), 0.45 * 0.5 + 1e-9,
                                  "|w| must be bounded by |k|*v")
            self.assertEqual(d.get("eb"), 1)
            self.assertNotIn("ebf", d,
                             "ebf belongs to the arm frame only")
            self.assertEqual(v, 0.5)
        self.assertLessEqual(t_last, 0.0 + 3.0 + _DT,
                             "the window must not outlive realign_max_s")
        # expiry frame: eb = 0, no REALIGN after
        self.assertTrue(any(d.get("eb") == 0 for d in r.dbg),
                        "the expiry must write eb = 0")
        after = [p for t, v, w, d, p in r.rows if t > t_last]
        self.assertFalse(any(p is not None and p[0] == "REALIGN"
                             for p in after),
                         "no REALIGN after the window")
        self.assertEqual(sum(1 for v in r.v if v < 0.0), 0,
                         "the window must never reverse")

    def test_window_cancel_on_planner_gap(self):
        """Open corridor (planner free): the preset window is cancelled
        on the first frame with the planner's forward command handed
        back (eb = 0, ebc = 1)."""
        ctrl = self._core(ground_cloud())
        ctrl._eb_until = 0.0 + 2.0
        ctrl._eb_kappa = 0.45
        r = run_world(ctrl, ground_cloud(), t_end=3.0,
                      path_distance=50.0)
        t0, v0, w0, d0, p0 = r.rows[0]
        self.assertEqual(p0, ("DRIVE", "eb_cancel"))
        self.assertEqual(d0.get("eb"), 0)
        self.assertEqual(d0.get("ebc"), 1)
        self.assertEqual(v0, 3.0,
                         "the cancel must hand the planner command "
                         "back (full speed in open space)")
        self.assertFalse(any(d.get("ebc") == 1 for d in r.dbg[1:]),
                         "ebc is written once (the cancel frame)")

    def test_window_failclose_stop(self):
        """Probe arc blocked at the first step (free <= 0.5): the
        window fail-closes to a stop (eb = 0, v = 0) instead of
        driving on.  Ground base included: without it perception drops
        the wall and the planner hands back a forward gap (cancel)
        before the fail-close is reachable."""
        wall = np.vstack((wall_cloud(x0=0.05, x1=0.4), ground_cloud()))
        ctrl = self._core(wall)
        ctrl._eb_until = 0.0 + 2.0
        ctrl._eb_kappa = 0.45
        r = run_world(ctrl, wall, t_end=3.0, path_distance=50.0)
        t0, v0, w0, d0, p0 = r.rows[0]
        self.assertEqual(p0, ("DRIVE", "eb_failclose"))
        self.assertEqual(d0.get("eb"), 0)
        self.assertEqual(v0, 0.0, "fail-close must stop")
        self.assertFalse(any(d.get("ebc") == 1 for d in r.dbg),
                         "fail-close is not a cancel")
        after = [p for t, v, w, d, p in r.rows if t > 0.0]
        self.assertFalse(any(p is not None and p[0] == "REALIGN"
                             for p in after),
                         "no REALIGN after fail-close")

    def test_window_bound_max_s(self):
        """The window never outlives realign_max_s (3.0 s): the REALIGN
        claim is at most the window length plus the expiry frame."""
        ctrl = self._core(scene_w_world())
        ctrl._eb_until = 0.0 + 3.0
        ctrl._eb_kappa = 0.45
        r = run_world(ctrl, scene_w_world(), t_end=7.0,
                      path_distance=50.0)
        n = sum(1 for (t, v, w, d, p) in r.rows
                if p is not None and p[0] == "REALIGN")
        self.assertLessEqual(n, 31,
                             "window bound: at most 3.0 s of REALIGN "
                             "(30 frames) plus slack")
        t_last = max(t for (t, v, w, d, p) in r.rows
                     if p is not None and p[0] == "REALIGN")
        self.assertLessEqual(t_last, 3.0 + _DT)


# ---------------------------------------------------------------------------
# T5: Scene W closed loop (the wedge; OFF pinned in the corner, ON
# forward-only)
# ---------------------------------------------------------------------------

class T5WedgeScene(unittest.TestCase):
    T_END = 25.0

    def _runs(self, on=True):
        ctrl_off = core.ControllerCore(_mount(), node_params(),
                                       **_KWS_OFF)
        r_off = run_world(ctrl_off, scene_w_world(), t_end=self.T_END,
                          path_distance=50.0)
        if not on:
            return r_off, None
        ctrl_on = core.ControllerCore(_mount(), node_params(),
                                      **_kws_on())
        r_on = run_world(ctrl_on, scene_w_world(), t_end=self.T_END,
                         path_distance=50.0)
        return r_off, r_on

    def test_off_pinned_in_corner(self):
        r_off, _ = self._runs(on=False)
        self.assertTrue(reverse_starts(r_off),
                        "OFF must attempt the reverse")
        xmin = min(p[0] for p in r_off.pose)
        self.assertLess(xmin, 0.0,
                        "OFF must approach the boundary (backward)")
        self.assertGreater(
            xmin, _W_BOUNDX + 0.29 + 0.02,
            "OFF must not cross the boundary (the truncated reverse "
            "stops short of the wall)")

    def test_on_no_reverse_no_backward(self):
        _, r_on = self._runs()
        self.assertEqual(len(reverse_starts(r_on)), 0,
                         "ON: the gated reverse must not start")
        self.assertEqual(sum(1 for v in r_on.v if v < 0.0), 0,
                         "ON: no backward motion at all")
        xmin = min(p[0] for p in r_on.pose)
        self.assertGreater(
            xmin, _W_BOUNDX + 0.29 + 0.02,
            "ON: 0 boundary crossings (the gated episode never "
            "backs toward the wall)")
        self.assertTrue(any(d.get("eg") == 1 for d in r_on.dbg),
                        "ON: the gate event must be telemetered "
                        "(eg)")
        first_eb = next((t for t, d in zip(r_on.t, r_on.dbg)
                         if d.get("eb") == 1), None)
        self.assertIsNotNone(first_eb,
                             "ON: the realign window must arm (eb)")
        self.assertLessEqual(first_eb, 3.0 + 1e-9,
                             "ON: the window must arm within the "
                             "gate frame (+1 dt slack)")

    def test_on_stays_off_the_wall(self):
        """The gate must keep the boundary approach measurably
        smaller: ON's worst excursion stays 0.2 m+ clear of
        OFF's (pin: OFF min x -0.6600, ON min x -0.3176)."""
        r_off, r_on = self._runs()
        x_off = min(p[0] for p in r_off.pose)
        x_on = min(p[0] for p in r_on.pose)
        self.assertGreater(
            x_on, x_off + 0.2,
            "ON (min x %.4f) must stay 0.2 m+ off the wall "
            "relative to OFF (min x %.4f)" % (x_on, x_off))

    def test_on_key_contract_vs_off(self):
        r_off, r_on = self._runs()
        for i, (t, v, w, d, p) in enumerate(r_on.rows):
            d_off = r_off.rows[i][3]
            self.assertLessEqual(
                                 set(d) - set(d_off),
                                 _CAND_KEYS | _STD_REGIME_KEYS
                                 | _ANCHOR_TELEM_KEYS,
                                 "frame %d: only candidate, recovery-regime "
                                 "or anchor-telemetry keys may be added"
                                 % i)
        # prefix identity up to the first gate event
        first_eg = next(i for i, d in enumerate(r_on.dbg)
                        if d.get("eg") == 1)
        self.assertGreaterEqual(first_eg, 25,
                                "the first gate must fire after the "
                                "stuck + early hold (~2.7 s)")
        for i in range(first_eg):
            d_on, d_off = r_on.rows[i][3], r_off.rows[i][3]
            self.assertEqual(
                [[k, repr(x)] for k, x in d_on.items()],
                [[k, repr(x)] for k, x in d_off.items()],
                "prefix frame %d: last_debug must be identical" % i)
            self.assertEqual(r_on.pose[i], r_off.pose[i],
                             "prefix frame %d: pose must be identical"
                             % i)

    def test_on_deterministic(self):
        kws = _kws_on()
        ctrl1 = core.ControllerCore(_mount(), node_params(), **kws)
        r1 = run_world(ctrl1, scene_w_world(), t_end=self.T_END,
                       path_distance=50.0)
        ctrl2 = core.ControllerCore(_mount(), node_params(), **kws)
        r2 = run_world(ctrl2, scene_w_world(), t_end=self.T_END,
                       path_distance=50.0)
        self.assertEqual(r1.v, r2.v, "ON must be deterministic (v)")
        self.assertEqual(r1.w, r2.w, "ON must be deterministic (w)")
        self.assertEqual(r1.pose, r2.pose,
                         "ON must be deterministic (pose)")


# ---------------------------------------------------------------------------
# T6: f50-class start-loss shape (SYNTHETIC; no fixture or seed is
# claimed -- the f50 failure class has no capture in this workspace)
# ---------------------------------------------------------------------------

class T6F50Synthetic(unittest.TestCase):
    """Documented synthetic: the f50-class start-loss episode
    (very early onset, the start state never latches) is
    exercised at path_distance = 5 m on the same wedge scene.
    The gate must fire immediately (early term) and keep the
    episode forward-only and bounded.  No corner-escape claim:
    in 15 s the episode does not cross the 0.1 m progress line
    (x stays below it); the pin is the boundary approach."""

    T_END = 15.0

    def test_f50_shape_start_loss(self):
        kws = _kws_on()
        ctrl = core.ControllerCore(_mount(), node_params(), **kws)
        r_on = run_world(ctrl, scene_w_world(), t_end=self.T_END,
                         path_distance=5.0)
        self.assertEqual(len(reverse_starts(r_on)), 0,
                         "start-loss: the reverse must not start")
        self.assertEqual(sum(1 for v in r_on.v if v < 0.0), 0,
                         "start-loss: no backward motion")
        xmin = min(p[0] for p in r_on.pose)
        self.assertGreater(
            xmin, _W_BOUNDX + 0.29 + 0.02,
            "start-loss: 0 boundary crossings (the gated "
            "episode stays clear of the wall)")
        self.assertTrue(any(d.get("eg") == 1 for d in r_on.dbg),
                        "start-loss: the gate must fire (early term)")


# ---------------------------------------------------------------------------
# T7: deterministic replays of the outageA fixtures (a05 = fr_outageA_12,
# e95 = fr_outageA_04); skipUnless the fixtures are present
# ---------------------------------------------------------------------------

_FIX_A05 = Path.home() / "acorn" / "fixtures" / "fr_outageA_12"
_FIX_E95 = Path.home() / "acorn" / "fixtures" / "fr_outageA_04"


def _replay(fixdir, make_core):
    """Open-loop replay of a fixture npz (sensor-frame points, odom
    pose; the fixture's path-distance rule: += step when step < 1.0).

    B1-v2: the controller runs the NODE params (the AST
    declare_parameter defaults of scripts/racer.py), not the class
    defaults of ``core.ControllerParams()`` -- the pre-B1-v2 class-
    params replays drifted from the measured node (documented params
    fix; the T7 pins are re-pinned accordingly, e95 OFF: 5 -> 4
    reverse starts)."""
    frames = np.load(fixdir / "fixture.npz",
                      allow_pickle=True)["frames"]
    ctrl = make_core(core.LidarMount(), node_params())
    path_dist, prev_xy = 0.0, None
    rows = []
    for fr in frames:
        t, pts, pose = float(fr[0]), fr[1], fr[2]
        if prev_xy is not None:
            step = math.hypot(pose[0] - prev_xy[0], pose[1] - prev_xy[1])
            if step < 1.0:
                path_dist += step
        prev_xy = (float(pose[0]), float(pose[1]))
        v, w = ctrl.process(pts, t, pose=np.array(pose, dtype=float),
                            path_distance=path_dist)
        rows.append((t, float(v), float(w),
                     (float(pose[0]), float(pose[1]), float(pose[2])),
                     ctrl.last_behavior_path, dict(ctrl.last_debug)))
    return rows


class T7ReplayA05E95(unittest.TestCase):
    """Fixture replays (single-thread BLAS).

    B1-v2 re-pin on the NODE params (racer.py defaults; the pre-B1-v2
    class-defaults replays drifted from the measured node -- documented
    params fix, e95 OFF: 5 -> 4 reverse starts).  The OFF pins
    reproduce the evidence table (a05: 6 reverse starts, e95: 4).
    ON = the EB gate + the default-ON anchor-static switch (the
    measurement combination): every early/boundary-context reverse is
    replaced by a gate event (e95: 0 reverse starts), while a05's two
    mid-run reverses in the ungated context (path distance, straight,
    rear clear) keep the legal reverse.  The anchor spin guard never
    fires in these fixtures (no sheep-wait timeouts -> no confirmed
    anchor -> the scoped guard degenerates to OFF), so the ON pins are
    the anchor-OFF/EB-ON control combination -- including 0 shag
    frames, where the pre-B1-v2 global guard fired twice in a05 (the
    regression signature: 2 shag / 1 esc / deadlock).  The key
    contract is the OFF-union form (a gated scene may diverge into the
    recovery regime and write keys the same-scene OFF never writes),
    and the prefix stays identical to the OFF run up to the first
    gate."""

    @classmethod
    def setUpClass(cls):
        # OFF replays only (they must run in the red state, where the
        # gate does not exist yet); the ON replays are built lazily by
        # the ON tests via _on().
        cls.a05_off = _replay(_FIX_A05, lambda m, p:
                              core.ControllerCore(m, p, **_KWS_OFF))
        cls.e95_off = _replay(_FIX_E95, lambda m, p:
                              core.ControllerCore(m, p, **_KWS_OFF))

    @classmethod
    def _on(cls, name):
        if not hasattr(cls, "_on_rows"):
            cls._on_rows = {}
        if name not in cls._on_rows:
            fix = _FIX_A05 if name == "a05" else _FIX_E95
            cls._on_rows[name] = _replay(
                fix, lambda m, p: core.ControllerCore(m, p, **_kws_on()))
        return cls._on_rows[name]

    @staticmethod
    def _rev_starts(rows):
        return [(round(t, 2), p[1]) for (t, v, w, pose, p, d) in rows
                if p is not None and p[0] == "REVERSE"
                and p[1].startswith("reverse_start")]

    @staticmethod
    def _eg_frames(rows):
        return [round(t, 2) for (t, v, w, pose, p, d) in rows
                if d.get("eg") == 1]

    @staticmethod
    def _key_frames(rows, key):
        return [round(t, 2) for (t, v, w, pose, p, d) in rows
                if d.get(key) == 1]

    @staticmethod
    def _ebf_frames(rows):
        """(t, free-length) of the realign arm frames (ebf is a rounded
        free-length float, e.g. 3.0 -- never matched with == 1)."""
        return [(round(t, 2), d.get("ebf"))
                for (t, v, w, pose, p, d) in rows if "ebf" in d]

    @staticmethod
    def _path_frames(rows, entry, issuing):
        return [t for (t, v, w, pose, p, d) in rows
                if p == (entry, issuing)]

    @staticmethod
    def _key_contract(rows_on, rows_off):
        off_union = set()
        for row in rows_off:
            off_union |= set(row[5])
        allowed = off_union | _CAND_KEYS | _STD_REGIME_KEYS \
            | _ANCHOR_TELEM_KEYS
        for i, row_on in enumerate(rows_on):
            assert set(row_on[5]) <= allowed, \
                "frame %d: key outside the OFF union + candidate, " \
                "recovery-regime and anchor-telemetry keys" % i

    @unittest.skipUnless(
        _FIX_A05.joinpath("fixture.npz").exists()
        and _FIX_E95.joinpath("fixture.npz").exists(),
        "outageA fixtures not present in this workspace")
    def test_off_pins(self):
        self.assertEqual(self._rev_starts(self.a05_off), [
            (28.33, "reverse_start_holdend"),
            (34.05, "reverse_start_holdend"),
            (40.70, "reverse_start_holdend"),
            (65.87, "reverse_start_holdend"),
            (72.53, "reverse_start_holdend"),
            (78.56, "reverse_start_holdend")],
            "a05 OFF (node params): 6 reverse starts, all hold-end "
            "(evidence pin)")
        self.assertEqual(self._rev_starts(self.e95_off), [
            (92.19, "reverse_start_holdend"),
            (104.26, "reverse_start_stuck"),
            (109.87, "reverse_start_holdend"),
            (115.38, "reverse_start_holdend")],
            "e95 OFF (node params): 4 reverse starts (the pre-B1-v2 "
            "class-defaults replay had 5 -- documented params fix)")

    @unittest.skipUnless(
        _FIX_A05.joinpath("fixture.npz").exists()
        and _FIX_E95.joinpath("fixture.npz").exists(),
        "outageA fixtures not present in this workspace")
    def test_on_gates_every_reverse(self):
        a05_on = self._on("a05")
        e95_on = self._on("e95")
        self.assertEqual(self._rev_starts(a05_on), [
            (70.03, "reverse_start_holdend"),
            (72.01, "reverse_start_stuck")],
            "a05 ON (EB + anchor ON): exactly the two ungated-context "
            "reverses survive (mid-run path distance, straight, rear "
            "clear) -- the anchor-OFF/EB-ON control combination")
        self.assertEqual(self._rev_starts(e95_on), [],
                         "e95 ON: every reverse start is early and must "
                         "be gated")
        self.assertEqual(self._eg_frames(a05_on),
            [28.33, 28.85, 34.05, 34.57, 40.7, 41.22, 65.87, 78.56,
             79.08],
            "a05 ON: 9 gate events (evidence pin)")
        self.assertEqual(self._eg_frames(e95_on),
            [92.19, 92.82, 104.26, 104.78, 105.3, 109.87, 110.5,
             115.38, 115.9],
            "e95 ON: 9 gate events (evidence pin)")
        self.assertEqual(self._key_frames(a05_on, "eb"),
            [34.57, 34.67],
            "a05 ON: one realign window (arm + hold frame)")
        self.assertEqual(self._ebf_frames(a05_on), [(34.57, 3.0)],
            "a05 ON: the arm's free-length token (probe free 3.0 m)")
        self.assertEqual(self._key_frames(a05_on, "ebc"), [34.78],
            "a05 ON: the window is cancelled by the planner gap")
        self.assertEqual(self._key_frames(e95_on, "eb"),
            [92.82, 105.3, 115.9],
            "e95 ON: three realign arms (probe free >= 1.8 m)")
        self.assertEqual(self._ebf_frames(e95_on),
            [(92.82, 4.5), (105.3, 4.25), (115.9, 4.0)],
            "e95 ON: the arms' free-length tokens")
        self.assertEqual(self._key_frames(e95_on, "ebc"),
            [92.92, 105.4, 116.01],
            "e95 ON: every window is cancelled by the planner gap "
            "(command handed back)")
        # esc: a05's spin bursts equal the anchor-OFF/EB-ON control
        # combination -- the guard must never fire here (no confirmed
        # anchor in the fixture).
        self.assertEqual(self._key_frames(a05_on, "esc"),
            [28.85, 41.22, 66.39, 66.5, 66.7, 66.81, 66.91, 67.02,
             67.12],
            "a05 ON: 9 spin starts -- the anchor-OFF/EB-ON control "
            "combination")
        self.assertEqual(self._key_frames(e95_on, "esc"), [],
                         "e95 ON: no spin (the gated context never "
                         "reaches the escape)")
        # B1 regression pin: the pre-B1-v2 GLOBAL anchor spin guard
        # fired twice in the a05 ON replay (shag frames at 41.22 /
        # 66.39 -> 2 shag / 1 esc / the deadlock signature).  Guard-
        # scoped: no confirmed anchor exists in these fixtures, so the
        # guard must never fire.
        self.assertEqual(self._key_frames(a05_on, "shag"), [],
            "a05 ON: the spin guard must never fire (no confirmed "
            "anchor in this fixture) -- the B1 global guard fired "
            "twice here")
        self.assertEqual(self._key_frames(e95_on, "shag"), [],
            "e95 ON: the spin guard must never fire (no confirmed "
            "anchor in this fixture)")
        self._key_contract(a05_on, self.a05_off)
        self._key_contract(e95_on, self.e95_off)

    @unittest.skipUnless(
        _FIX_A05.joinpath("fixture.npz").exists()
        and _FIX_E95.joinpath("fixture.npz").exists(),
        "outageA fixtures not present in this workspace")
    def test_on_cumulative_counters(self):
        """B1-v2 telemetry: the ON-only cumulative event counters
        (egc / ebac / ebcc) end at the event counts (eg == gate
        events; ebac == realign_start paths -- the eb=1 key also marks
        the hold frames, so the COUNTER is the arm count, not the eb
        key count; ebcc == eb_cancel paths); a zero counter writes no
        key at all, so the prefix frames and the all-OFF stream stay
        bit-identical."""
        for rows_on, label in ((self._on("a05"), "a05"),
                               (self._on("e95"), "e95")):
            first_eg = next(i for i, row in enumerate(rows_on)
                             if row[5].get("eg") == 1)
            for i in range(first_eg):
                d = rows_on[i][5]
                for key in ("egc", "ebac", "ebcc"):
                    self.assertNotIn(key, d,
                                      "%s prefix frame %d: %s must not "
                                      "be written before the first "
                                      "gate event (zero counter writes "
                                      "no key)" % (label, i, key))
            seq = [d["egc"] for (t, v, w, pose, p, d) in rows_on
                    if "egc" in d]
            self.assertTrue(seq,
                            "%s: egc must be written once the first "
                            "gate event happened" % label)
            self.assertEqual(seq, sorted(seq),
                             "%s: egc is cumulative (non-decreasing)"
                             % label)
            self.assertEqual(
                seq[-1], len(self._eg_frames(rows_on)),
                "%s: egc must end at the gate-event count" % label)
            d_last = rows_on[-1][5]
            self.assertEqual(
                d_last.get("egc"), len(self._eg_frames(rows_on)),
                "%s: the last frame carries the full egc count"
                % label)
            self.assertEqual(
                d_last.get("ebac"),
                len(self._path_frames(
                    rows_on, "REALIGN", "realign_start")),
                "%s: ebac must end at the realign_start count"
                % label)
            self.assertEqual(
                d_last.get("ebcc"),
                len(self._path_frames(rows_on, "DRIVE", "eb_cancel")),
                "%s: ebcc must end at the eb_cancel count" % label)
            for i, (t, v, w, pose, p, d) in enumerate(rows_on):
                self.assertNotIn("shagc", d,
                                 "%s frame %d: no shag event in these "
                                 "fixtures, so shagc must never be "
                                 "written (ON-only)" % (label, i))

    @unittest.skipUnless(
        _FIX_A05.joinpath("fixture.npz").exists()
        and _FIX_E95.joinpath("fixture.npz").exists(),
        "outageA fixtures not present in this workspace")
    def test_prefix_identical_until_first_gate(self):
        for rows_on, rows_off, label, min_prefix in (
                (self._on("a05"), self.a05_off, "a05", 150),
                (self._on("e95"), self.e95_off, "e95", 80)):
            first_eg = next(i for i, row in enumerate(rows_on)
                             if row[5].get("eg") == 1)
            self.assertGreaterEqual(first_eg, min_prefix,
                                     "%s: the first gate must fire well "
                                     "into the run" % label)
            for i in range(first_eg):
                on, off = rows_on[i], rows_off[i]
                self.assertEqual((on[1], on[2]), (off[1], off[2]),
                                 "%s prefix frame %d: v/w must be "
                                 "identical" % (label, i))
                self.assertEqual(on[3], off[3],
                                 "%s prefix frame %d: pose must be "
                                 "identical" % (label, i))
                d_on, d_off = on[5], off[5]
                self.assertEqual(
                    [[k, repr(x)] for k, x in d_on.items()],
                    [[k, repr(x)] for k, x in d_off.items()],
                    "%s prefix frame %d: last_debug must be identical"
                    % (label, i))


if __name__ == "__main__":
    unittest.main()
