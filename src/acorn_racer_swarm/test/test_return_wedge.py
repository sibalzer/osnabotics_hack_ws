#!/usr/bin/env python3
"""RED contract tests for the Gate W wedge-recovery guard (v0.7.1).

Written before the production change.  The suite pins the constructor-only
``core.WedgeReturnGuard`` API, the node switch/log wiring, the two external
Totalausfall replay scenes and the Gate W trigger/action boundaries.  All
production-facing expectations fail until the guard lands; the legacy pins
in W11 stay structural.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "scripts"
for _p in (str(_HERE), str(_SRC), str(_HERE / "tools"),
           str(_HERE / "failure_regress")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core  # noqa: E402
import behavior  # noqa: E402
import replay_driver as rd  # noqa: E402
import test_racer_node as _trn  # noqa: E402

_DT = 0.1
_C70 = math.cos(math.radians(70.0))
_S70 = math.sin(math.radians(70.0))
_REPLAY_CACHE: dict = {}


def _num(x):
    if x is None or x == "-":
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _new_core(wedge=True, guard=None, return_on=True, start_on=True):
    kw = dict(hold_short_enable=True)
    if start_on:
        kw["start_escape_guard"] = core.StartEscapeGuard()
    if return_on:
        kw["return_track_guard"] = core.ReturnTrackGuard()
    if wedge:
        kw["wedge_return_guard"] = (
            guard if guard is not None else core.WedgeReturnGuard())
    return core.ControllerCore(core.LidarMount(), core.ControllerParams(), **kw)


def _obs_from_LR(L, R, rear=5.0):
    """Robot-frame obstacle cloud: one plant per side at 70 deg and a rear
    plant at the given distance (negative x = directly behind)."""
    pts = []
    if rear is not None:
        pts.append((-float(rear), 0.0, 0.5))
    if L is not None and 0.0 < L < 12.0:
        pts.append((L * _C70, L * _S70, 0.5))
    if R is not None and 0.0 < R < 12.0:
        pts.append((R * _C70, -R * _S70, 0.5))
    return np.array(pts, dtype=float) if pts else np.zeros((0, 3))


def _wedge_observe(c, pose, path_distance, now, has_finite):
    fn = getattr(behavior, "_wedge_return_observe", None)
    if fn is None:
        raise AssertionError("behavior._wedge_return_observe missing (RED)")
    fn(c, pose, path_distance, now, has_finite)


def _wedge_step(c, command, obstacles, now, pose_xy, pose_yaw,
                no_cloud=False):
    fn = getattr(behavior, "_wedge_return_step", None)
    if fn is None:
        raise AssertionError("behavior._wedge_return_step missing (RED)")
    return fn(c, command, obstacles, now, pose_xy, pose_yaw,
              no_cloud=no_cloud)


def _frame(c, now, pose, *, rowok=0, sd=True, finite=True, sides=(1.5, 1.5),
           cmd=(2.5, 0.0), path=0.0, rear=5.0, sheep_waiting=False,
           sheep_cooldown=False, recovery_open=None, no_cloud=False,
           last_update=None):
    x, y, yaw = pose
    c._seg_rowok = int(rowok)
    c._seg_start_done = bool(sd)
    c.prev_kappa = 0.0
    c.last_command = tuple(cmd)
    c.last_update_time = now if last_update is None else float(last_update)
    c.last_debug = {
        "n": 0 if (no_cloud or not finite) else 20,
        "free": 6.0, "v": cmd[0], "w": cmd[1],
        "rowok": int(rowok), "sd": 1 if sd else 0,
        "cb": 0 if (finite and not no_cloud) else 1,
        "L": sides[0], "R": sides[1],
        "shw": 1 if sheep_waiting else 0,
        "shc": 2 if sheep_waiting else 0,
        "shb": 1 if sheep_waiting else 0,
    }
    c._sheep_waiting = bool(sheep_waiting)
    c._sheep_cooldown_until = (now + 10.0) if sheep_cooldown else 0.0
    c._recovery_until = None
    c._recovery_hold_until = None
    c._recovery_hold_done = False
    c._recovery_cooldown_until = 0.0
    c._escape_until = None
    if recovery_open == "reverse":
        c._recovery_until = now + 10.0
        c._recovery_cooldown_until = now + 10.5
    elif recovery_open == "hold":
        c._recovery_hold_until = now + 10.0
    elif recovery_open == "cooldown":
        c._recovery_cooldown_until = now + 10.0
    elif recovery_open == "spin":
        c._escape_until = now + 10.0
    cloud_valid = bool(finite and not no_cloud)
    obs = (_obs_from_LR(sides[0], sides[1], rear=rear)
           if cloud_valid else np.zeros((0, 3)))
    _wedge_observe(c, pose, float(path), now, cloud_valid)
    out, owned = _wedge_step(c, tuple(cmd), obs, now, (x, y), yaw,
                             no_cloud=bool(no_cloud))
    c.last_command = out if owned else tuple(cmd)
    return {
        "t": now, "pose": pose, "path": path, "out": out, "owned": owned,
        "wr": c.last_debug.get("wr"), "wrd": c.last_debug.get("wrd"),
        "wra": c.last_debug.get("wra"), "wrn": c.last_debug.get("wrn"),
        "beh": c.last_behavior_path,
    }


def _attempted(rec):
    wr, wrn = _num(rec.get("wr")), _num(rec.get("wrn"))
    return (wr in (1.0, 2.0, 3.0, 4.0)) or (wrn is not None and wrn > 0)


def _gate_run(guard=None, duration=36.0, dt=_DT, speed=0.05, yaw_rate=0.0,
              start_pose=(0.0, 0.0, 0.0), rowok_fn=None, sd=True, finite=True,
              sides=(1.5, 1.5), budget_times=(10.0, 20.0, 30.0),
              sheep_waiting=False, sheep_cooldown=False, recovery_open=None,
              rear=5.0, no_cloud=False, cmd=(2.5, 0.0), confirmed=None):
    c = _new_core(guard=guard)
    if confirmed is not None:
        c._seg_confirmed = confirmed
    pose = list(start_pose)
    path = 0.0
    frames = []
    n = int(round(duration / dt))
    for k in range(n + 1):
        t = round(k * dt, 6)
        if k > 0:
            pose[0] += speed * dt * math.cos(pose[2])
            pose[1] += speed * dt * math.sin(pose[2])
            pose[2] += yaw_rate * dt
            path += abs(speed) * dt
        for bt in budget_times:
            if abs(t - bt) < 1e-9:
                c._recovery_count += 1
        rowok = 0 if rowok_fn is None else int(rowok_fn(t))
        frames.append(_frame(
            c, t, tuple(pose), rowok=rowok, sd=sd, finite=finite,
            sides=sides, cmd=cmd, path=path, rear=rear,
            sheep_waiting=sheep_waiting, sheep_cooldown=sheep_cooldown,
            recovery_open=recovery_open, no_cloud=no_cloud))
    return {"c": c, "pose": pose, "path": path, "t": frames[-1]["t"],
            "frames": frames}


def _continue_action(state, n, dt=_DT, post_fn=None, integrate=True):
    c, pose, path, t = state["c"], state["pose"], state["path"], state["t"]
    last_out = state["frames"][-1]["out"]
    added = []
    for k in range(n):
        opts = dict(post_fn(k, t, pose)) if post_fn else {}
        if opts.get("rn_inc"):
            c._recovery_count += 1
        if opts.get("integrate", integrate):
            v, w = last_out if last_out is not None else (0.0, 0.0)
            pose[0] += v * dt * math.cos(pose[2])
            pose[1] += v * dt * math.sin(pose[2])
            pose[2] += w * dt
            path += abs(v) * dt
        t = round(t + dt, 6)
        if opts.get("pose_override") is not None:
            pose = list(opts["pose_override"])
        kw = dict(rowok=0, sd=True, finite=True, sides=(1.5, 1.5),
                  cmd=(0.1, 0.0), rear=5.0, sheep_waiting=False,
                  sheep_cooldown=False, recovery_open=None, no_cloud=False)
        for key in kw:
            if key in opts:
                kw[key] = opts[key]
        rec = _frame(c, t, tuple(pose), path=path, **kw)
        if opts.get("fix_path") is not None:
            rec["path"] = opts["fix_path"]
        added.append(rec)
        last_out = rec["out"]
    state["frames"].extend(added)
    state["pose"], state["path"], state["t"] = pose, path, t
    return added


def _chain_frame(c, now, pose, *, rowok=0, sd=True, sides=(1.5, 1.5),
                 cmd=(2.5, 0.0), path=0.0, rear=5.0, no_cloud=False):
    """Run one frame through the full behavior_step seam.

    Like :func:`_frame` it sets the seam fields directly, but the frame
    then walks the real regime chain (start guard, Gate C, sheep wait,
    wedge, stuck recovery) instead of calling the wedge step alone -- so
    the early-owner returns (and their wedge-episode release, plan
    revision R1) run exactly as in process().  ``sd=True`` disarms the
    start guard immediately; an empty robot point cloud keeps the sheep
    wait quiet; the recovery state is left fresh (the stuck tail stays
    quiet unless a test pokes it).
    """
    x, y, yaw = pose
    c._seg_rowok = int(rowok)
    c._seg_start_done = bool(sd)
    c._seg_confirmed = None
    c.prev_kappa = 0.0
    c.last_command = tuple(cmd)
    c.last_update_time = now
    c.last_debug = {
        "n": 0 if no_cloud else 20,
        "free": 6.0, "v": cmd[0], "w": cmd[1],
        "rowok": int(rowok), "sd": 1 if sd else 0,
        "cb": 0 if not no_cloud else 1,
        "L": sides[0], "R": sides[1],
        "shw": 0, "shc": 0, "shb": 0,
    }
    c._sheep_waiting = False
    c._sheep_cooldown_until = 0.0
    c._recovery_until = None
    c._recovery_hold_until = None
    c._recovery_hold_done = False
    c._recovery_cooldown_until = 0.0
    c._escape_until = None
    c._zero_since = None
    obs = (_obs_from_LR(sides[0], sides[1], rear=rear)
           if not no_cloud else np.zeros((0, 3)))
    behavior.behavior_step(
        c, tuple(cmd), obs, np.zeros((0, 3)), None, now, (x, y), yaw,
        float(path))
    return {
        "t": now, "pose": pose, "path": path,
        "out": c.last_command,
        "wr": c.last_debug.get("wr"), "wrd": c.last_debug.get("wrd"),
        "wra": c.last_debug.get("wra"), "wrn": c.last_debug.get("wrn"),
        "beh": c.last_behavior_path,
    }


def _fixture_ready(label):
    try:
        fix_dir, man = rd.load_fixture(label)
    except (FileNotFoundError, OSError):
        return False
    if not (fix_dir / "fixture.npz").is_file():
        return False
    src = Path(man["source"]["path"])
    kind = man["source"].get("kind", "capture")
    return src.is_dir() if kind == "recording" else src.is_file()


def _off_kwargs():
    c = rd.load_live_core()
    return dict(
        start_escape_guard=c.StartEscapeGuard(), hold_short_enable=True,
        sheep_prereg_enable=True, sheep_static_rehold_enable=True,
        sheep_static_rehold_window=90.0, sheep_static_rehold_radius=1.0,
        sheep_static_rehold_rest_enable=True, sheep_edge_confirm_enable=True,
        sheep_timeout_decay_enable=True, sheep_timeout_decay_reset_path=20.0)


def _on_kwargs():
    kw = _off_kwargs()
    c = rd.load_live_core()
    kw["return_track_guard"] = c.ReturnTrackGuard()
    kw["wedge_return_guard"] = c.WedgeReturnGuard()
    return kw


def _replay(label, on):
    key = (label, bool(on))
    if key not in _REPLAY_CACHE:
        _REPLAY_CACHE[key] = rd.replay_fixture(
            label, core_kwargs=(_on_kwargs() if on else _off_kwargs()))
    return _REPLAY_CACHE[key]


def _require_fixture(label):
    if not _fixture_ready(label):
        raise unittest.SkipTest(
            f"external fixture {label!r} absent; replay skips"
        )


def _trigger_time(frames, expected, tol=0.35):
    trig = [r for r in frames if _num(r.get("wr")) == 1 and _attempted(r)]
    assert trig, "no wr==1 trigger frame (RED: wedge guard missing/inactive)"
    t = trig[0]["t"]
    assert abs(t - expected) <= tol, (
        f"trigger at {t:.2f}s, expected ~{expected:.1f}s +/- {tol:.2f}")
    return t, trig


class W0ContractTests(unittest.TestCase):
    """W0: constructor-only dataclass API and the untouched 91-pin."""

    def test_dataclass_four_gate_fields(self):
        g = core.WedgeReturnGuard()
        self.assertTrue(dataclasses.is_dataclass(g))
        fields = [f.name for f in dataclasses.fields(g)]
        self.assertEqual(len(fields), 4)
        self.assertAlmostEqual(g.loss_min_s, 35.0)
        self.assertAlmostEqual(g.progress_window_s, 10.0)
        self.assertAlmostEqual(g.progress_max_m, 1.5)
        self.assertEqual(g.recovery_attempts_min, 3)

    def test_controller_params_91_unchanged(self):
        names = [f.name for f in dataclasses.fields(core.ControllerParams)]
        self.assertEqual(len(names), 91)
        self.assertNotIn("wedge_return_enable", names)
        self.assertEqual([n for n in names if n.startswith("wedge_")], [])

    def test_constructor_kwarg_default_none_bit_identical(self):
        fn = core.ControllerCore.__init__
        self.assertIn("wedge_return_guard", fn.__code__.co_varnames)
        a = _new_core(wedge=False, return_on=False, start_on=False)
        b = core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                                hold_short_enable=True,
                                wedge_return_guard=None)
        self.assertIsNone(a.wedge_return_guard)
        self.assertIsNone(b.wedge_return_guard)
        clouds = [np.full((5, 3), np.nan), np.zeros((0, 3)),
                  np.full((5, 3), np.nan)]
        for i, cl in enumerate(clouds):
            pose = np.array([0.2 * i, 0.0, 0.0])
            self.assertEqual(a.process(cl, 0.1 * i, pose=pose.copy(),
                                       path_distance=0.2 * i),
                             b.process(cl, 0.1 * i, pose=pose.copy(),
                                       path_distance=0.2 * i))
            self.assertEqual(a.last_debug, b.last_debug)
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertNotIn(key, a.last_debug)
                self.assertNotIn(key, b.last_debug)

    def test_reset_clears_done_latch(self):
        c = _new_core()
        self.assertFalse(getattr(c, "_wr_done"))
        c._wr_done = True
        c.reset()
        self.assertFalse(getattr(c, "_wr_done"))


class W1NodeSwitchLogTests(unittest.TestCase):
    """W1: wedge_return_enable outside params; activation AND of three
    switches; OFF log format unchanged; ON suffix appended after rta."""

    @classmethod
    def setUpClass(cls):
        cls._saved, cls._fakes = _trn.install_fakes()
        cls._racer = __import__("racer")

    @classmethod
    def tearDownClass(cls):
        _trn.uninstall_fakes(cls._saved, cls._fakes)

    def _make(self, overrides=None):
        node = self._racer.SwarmRacer.__new__(self._racer.SwarmRacer)
        _trn.FakeNode.__init__(node, "acorn_racer_swarm")
        node._params = dict(overrides or {})
        self._racer.SwarmRacer.__init__(node)
        return node

    def test_param_declared_false_outside_params(self):
        src = (_SRC / "racer.py").read_text()
        tree = ast.parse(src)
        declared = None
        cp_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            is_decl = (isinstance(f, ast.Name)
                       and f.id == "declare_parameter") or (
                           isinstance(f, ast.Attribute)
                           and f.attr == "declare_parameter")
            if is_decl and node.args and isinstance(node.args[0], ast.Constant):
                if node.args[0].value == "wedge_return_enable":
                    declared = node
            if isinstance(f, ast.Attribute) and f.attr == "ControllerParams":
                cp_calls.append(node)
        self.assertIsNotNone(declared,
                             "declare_parameter('wedge_return_enable') missing")
        self.assertIsInstance(declared.args[1], ast.Constant)
        self.assertIs(declared.args[1].value, False)
        self.assertTrue(cp_calls)
        for call in cp_calls:
            for kw in call.keywords:
                self.assertNotEqual(kw.arg, "wedge_return_enable")
            for arg in call.args:
                if isinstance(arg, ast.Constant):
                    self.assertNotEqual(arg.value, "wedge_return_enable")

    def test_activation_requires_all_three_switches(self):
        cases = [
            ({}, False),
            ({"wedge_return_enable": True}, False),
            ({"wedge_return_enable": True, "return_track_enable": True,
              "start_escape_guard_enable": False}, False),
            ({"wedge_return_enable": True, "start_escape_guard_enable": True,
              "return_track_enable": False}, False),
            ({"wedge_return_enable": True, "return_track_enable": True,
              "start_escape_guard_enable": True}, True),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                node = self._make(overrides)
                guard = getattr(node.controller, "wedge_return_guard", None)
                if expected:
                    self.assertIsInstance(guard, core.WedgeReturnGuard)
                else:
                    self.assertIsNone(guard)
                    if overrides.get("wedge_return_enable"):
                        self.assertGreaterEqual(
                            node.logger.count(level="warning"), 1)

    def test_off_log_unchanged_and_no_wedge_keys(self):
        _trn.good_cloud_decoder()
        node = self._make()
        _trn.feed(node, clouds=[node._sim_time_s])
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 1)
        self.assertIn(" sd=", lines[0])
        self.assertNotIn(" rt=", lines[0])
        self.assertNotIn(" wr=", lines[0])
        self.assertRegex(lines[0], r" sd=\d$")
        c = _new_core(wedge=False, return_on=False, start_on=True)
        c.process(np.full((5, 3), np.nan), 0.0,
                  pose=np.array([0.0, 0.0, 0.0]))
        for key in ("wr", "wrd", "wra", "wrn"):
            self.assertNotIn(key, c.last_debug)

    def test_on_log_suffix_after_rta(self):
        _trn.good_cloud_decoder()
        over = {"wedge_return_enable": True, "return_track_enable": True,
                "start_escape_guard_enable": True}
        node = self._make(over)
        _trn.feed(node, clouds=[node._sim_time_s])
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r" rt=\S+ rtd=\S+ rta=\S+ wr=\S+ wrd=\S+ wra=\S+ wrn=\S+$")
        node._throttle_wall["cmd_log"] = 0.0
        node.controller.last_debug.update({
            "rt": 0, "rtd": 0.0, "rta": 0,
            "wr": 1, "wrd": 0.25, "wra": 0, "wrn": 1})
        node._maybe_log()
        lines = [m for lv, m in node.logger.records
                 if lv == "info" and "cmd=(" in m]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].endswith(
            " rt=0 rtd=0.0 rta=0 wr=1 wrd=0.25 wra=0 wrn=1"))


def _assert_bounded_reverse(tc, frames):
    rev = [r for r in frames if _num(r.get("wr")) == 1]
    tc.assertTrue(rev, "no bounded reverse frame (WR == 1)")
    max_wrd = 0.0
    for r in rev:
        v, w = r["out"]
        tc.assertGreaterEqual(v, -0.55)
        tc.assertLessEqual(v, -0.45)
        tc.assertLessEqual(abs(w), 1.6 + 1e-9)
        d = _num(r.get("wrd"))
        if d is not None:
            max_wrd = max(max_wrd, d)
    tc.assertLessEqual(max_wrd, 20.0 + 1e-9)
    return rev


def _assert_halt_handback(tc, frames, dt_tol=0.25):
    halts = [r for r in frames if _num(r.get("wr")) == 2]
    handbacks = [r for r in frames if _num(r.get("wr")) == 4]
    for r in halts:
        tc.assertAlmostEqual(r["out"][0], 0.0, places=6)
        tc.assertAlmostEqual(r["out"][1], 0.0, places=6)
    if halts:
        tc.assertTrue(handbacks, "halt never handed back (missing wr == 4)")
        t_h0 = halts[0]["t"]
        t_hb = min(r["t"] for r in handbacks if r["t"] >= t_h0)
        tc.assertLessEqual(t_hb - t_h0, 3.0 + dt_tol)
    return halts, handbacks


class W2FixtureAReplayTests(unittest.TestCase):
    """W2: narrow scene A replay (ON once/bounded reverse, OFF stall)."""

    LABEL = "fr_totalfail_narrow_a"
    TRIGGER = 66.8

    def setUp(self):
        if not _fixture_ready(self.LABEL):
            self.skipTest(f"external fixture {self.LABEL!r} absent")

    def test_on_fires_once_bounded_reverse_and_telemetry(self):
        recs, meta = _replay(self.LABEL, True)
        self.assertTrue(meta["t0"] < self.TRIGGER < meta["t1"])
        frames = [{"t": r["t"], "out": (r["v"], r["w"]),
                   "wr": r["dbg"].get("wr"), "wrd": r["dbg"].get("wrd"),
                   "wra": r["dbg"].get("wra"), "wrn": r["dbg"].get("wrn"),
                   "beh": r["beh"]} for r in recs]
        _trigger_time(frames, self.TRIGGER)
        self.assertEqual(max(_num(r["wrn"]) or 0 for r in frames), 1)
        rev = _assert_bounded_reverse(self, frames)
        self.assertTrue(all((r["out"][0] < 0.0) for r in rev))
        for r in frames:
            if _num(r["wr"]) == 2:
                self.assertAlmostEqual(r["out"][0], 0.0)
                self.assertAlmostEqual(r["out"][1], 0.0)
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertIsNotNone(r[key], f"{key} missing ON frame {r['t']}")
        self.assertTrue(any(r["beh"] and r["beh"][0] == "WEDGE"
                            for r in frames))
        _assert_halt_handback(self, frames)
        self.assertFalse(any(
            _num(r["wr"]) == 1 and r["t"] >
            min((x["t"] for x in frames if _num(x["wr"]) == 4), default=1e9)
            for r in frames), "wedge retried after handback")

    def test_on_no_forward_during_reverse(self):
        recs, _ = _replay(self.LABEL, True)
        frames = [{"t": r["t"], "out": (r["v"], r["w"]),
                   "wr": r["dbg"].get("wr")} for r in recs]
        trigger_t, _ = _trigger_time(frames, self.TRIGGER)
        for r in frames:
            if r["t"] >= trigger_t and _num(r["wr"]) in (1, 2):
                self.assertLessEqual(r["out"][0], 0.0)
                if _num(r["wr"]) == 1:
                    self.assertLessEqual(abs(r["out"][1]), 1.6 + 1e-9)

    def test_off_reproduces_stall_without_wedge_keys(self):
        recs, meta = _replay(self.LABEL, False)
        event = float(meta["t_event_sim"])
        post = [r for r in recs if r["t"] >= event]
        self.assertTrue(post)
        spins = [r for r in post if abs(r["v"]) < 0.1 and abs(r["w"]) >= 1.0]
        reverses = [r for r in post if r["v"] < -0.05]
        self.assertTrue(spins or reverses)
        tail = [r for r in post[-int(30.0 * 10):]]
        chord = math.hypot(tail[-1]["odom"][0] - tail[0]["odom"][0],
                           tail[-1]["odom"][1] - tail[0]["odom"][1])
        self.assertLess(chord, 10.0)
        for r in recs:
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertIsNone(r["dbg"].get(key), f"OFF wrote {key}")
            self.assertFalse(r["beh"] and r["beh"][0] == "WEDGE")


class W3FixtureBReplayTests(unittest.TestCase):
    """W3: narrow scene B replay (ON once/bounded reverse, OFF stall).

    Rule-conform trigger pin (plan revision R1): the 2.288 s capture
    hole (61.87 -> 64.16) no longer ends the episode -- the dwell is the
    elapsed span, so it bridges the gap -- but the post-hole frames stay
    blocked: 64.16/64.26 by the stuck-recovery window, 64.37-64.78 by its
    post-expiry cooldown; the first clean, budget-satisfied frame
    (64.89 s) is the trigger."""

    LABEL = "fr_totalfail_narrow_b"
    TRIGGER = 64.89

    def setUp(self):
        if not _fixture_ready(self.LABEL):
            self.skipTest(f"external fixture {self.LABEL!r} absent")

    def test_on_fires_once_bounded_reverse_halt_handback(self):
        recs, meta = _replay(self.LABEL, True)
        self.assertTrue(meta["t0"] < self.TRIGGER < meta["t1"])
        frames = [{"t": r["t"], "out": (r["v"], r["w"]),
                   "wr": r["dbg"].get("wr"), "wrd": r["dbg"].get("wrd"),
                   "wra": r["dbg"].get("wra"), "wrn": r["dbg"].get("wrn"),
                   "beh": r["beh"]} for r in recs]
        t, _ = _trigger_time(frames, self.TRIGGER)
        self.assertGreater(t, 64.47 + 0.05,
                           "trigger before the last pre-trigger block frame")
        # Block-frame pins (R1): the post-hole frames must not trigger.
        # 64.16/64.26 run inside the stuck-recovery window the hole-end
        # re-armed (reverse_start_stuck/reverse_run), 64.37-64.78 inside
        # its post-expiry cooldown; the dwell itself has bridged the hole
        # and is well past loss_min_s on all of them.
        for bt in (64.16, 64.26, 64.37, 64.47):
            bf = [r for r in frames if abs(r["t"] - bt) < 0.05]
            self.assertTrue(bf, f"no fixture-b frame at t={bt}")
            self.assertNotEqual(_num(bf[0]["wr"]), 1.0,
                                f"block frame t={bt} fired Gate W")
        self.assertFalse(
            any(_num(r["wr"]) == 1.0 for r in frames if r["t"] < t - 0.05),
            "a pre-trigger frame fired before the pinned trigger")
        self.assertEqual(max(_num(r["wrn"]) or 0 for r in frames), 1)
        _assert_bounded_reverse(self, frames)
        for r in frames:
            if _num(r["wr"]) == 2:
                self.assertAlmostEqual(r["out"][0], 0.0)
                self.assertAlmostEqual(r["out"][1], 0.0)
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertIsNotNone(r[key], f"{key} missing ON frame")
        self.assertTrue(any(r["beh"] and r["beh"][0] == "WEDGE"
                            for r in frames))
        _assert_halt_handback(self, frames)

    def test_on_telemetry_keys_written_every_frame(self):
        recs, _ = _replay(self.LABEL, True)
        for r in recs:
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertIn(key, r["dbg"])
                self.assertIsNotNone(r["dbg"][key], f"{key} missing ON")

    def test_off_reproduces_stall_without_wedge_keys(self):
        recs, meta = _replay(self.LABEL, False)
        event = float(meta["t_event_sim"])
        post = [r for r in recs if r["t"] >= event]
        self.assertTrue(post)
        spins = [r for r in post if abs(r["v"]) < 0.1 and abs(r["w"]) >= 1.0]
        reverses = [r for r in post if r["v"] < -0.05]
        self.assertTrue(spins or reverses)
        for r in recs:
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertIsNone(r["dbg"].get(key), f"OFF wrote {key}")
            self.assertFalse(r["beh"] and r["beh"][0] == "WEDGE")


class W4GateThresholdTests(unittest.TestCase):
    """W4: exact Gate W boundaries (35/34.9 s, 1.5/1.6 m, budget 2/3,
    side 4.4/4.6 m)."""

    def test_rowok0_dwell_34_9_vs_35_0(self):
        st = _gate_run(duration=35.0, speed=0.05)
        at349 = [r for r in st["frames"] if abs(r["t"] - 34.9) < 1e-6]
        at350 = [r for r in st["frames"] if abs(r["t"] - 35.0) < 1e-6]
        self.assertTrue(at349 and at350)
        self.assertFalse(_attempted(at349[0]))
        self.assertTrue(_attempted(at350[0]))
        self.assertEqual(_num(at350[0]["wr"]), 1.0)

    def test_odom_chord_1_5_allowed_1_6_blocks(self):
        ok = _gate_run(duration=35.0, speed=0.15)
        bad = _gate_run(duration=36.0, speed=0.16)
        self.assertTrue(_attempted(ok["frames"][-1]))
        self.assertEqual(_num(ok["frames"][-1]["wr"]), 1.0)
        self.assertFalse(any(_attempted(r) for r in bad["frames"]))

    def test_recovery_budget_2_blocks_3_fires(self):
        two = _gate_run(duration=38.0, speed=0.05,
                        budget_times=(10.0, 20.0))
        three = _gate_run(duration=35.0, speed=0.05,
                          budget_times=(10.0, 20.0, 30.0))
        self.assertFalse(any(_attempted(r) for r in two["frames"]))
        self.assertTrue(_attempted(three["frames"][-1]))
        self.assertEqual(_num(three["frames"][-1]["wr"]), 1.0)

    def test_side_distances_4_4_allowed_4_6_blocks(self):
        near = _gate_run(duration=35.0, speed=0.05, sides=(4.4, 4.4))
        far = _gate_run(duration=38.0, speed=0.05, sides=(4.6, 4.6))
        self.assertTrue(_attempted(near["frames"][-1]))
        self.assertFalse(any(_attempted(r) for r in far["frames"]))

    def test_open_recovery_or_sheep_blocks(self):
        for kind in ("reverse", "hold", "cooldown", "spin"):
            with self.subTest(recovery=kind):
                st = _gate_run(duration=37.0, speed=0.05,
                               recovery_open=kind)
                self.assertFalse(any(_attempted(r) for r in st["frames"]))
        for waiting, cd in ((True, False), (False, True)):
            with self.subTest(sheep_wait=waiting, cooldown=cd):
                st = _gate_run(duration=37.0, speed=0.05,
                               sheep_waiting=waiting, sheep_cooldown=cd)
                self.assertFalse(any(_attempted(r) for r in st["frames"]))


class W5CounterProbeTests(unittest.TestCase):
    """W5: field exit / NO_CLOUD / sheep / curve / shoulder / start /
    stillstand must not fire Gate W."""

    def test_field_exit_and_no_cloud_never_fire_w(self):
        exit_st = _gate_run(duration=38.0, speed=0.05, sides=(5.0, 5.0))
        no_cloud = _gate_run(duration=38.0, speed=0.05, no_cloud=True)
        self.assertFalse(any(_attempted(r) for r in exit_st["frames"]))
        self.assertFalse(any(_attempted(r) for r in no_cloud["frames"]))

    def test_nonfinite_or_short_gap_never_fires(self):
        nonfinite = _gate_run(duration=38.0, speed=0.05, finite=False)
        self.assertFalse(any(_attempted(r) for r in nonfinite["frames"]))

    def test_curve_shoulder_start_stillstand_no_trigger(self):
        curve = _gate_run(duration=40.0, speed=2.0, yaw_rate=0.35,
                          rowok_fn=lambda t: 1)
        shoulder = _gate_run(duration=38.0, speed=0.05, sides=(5.0, 1.5))
        start = _gate_run(duration=38.0, speed=0.05, sd=False)
        still = _gate_run(duration=38.0, speed=0.0,
                          rowok_fn=lambda t: 1)
        for name, st in (("curve", curve), ("shoulder", shoulder),
                         ("start", start), ("stillstand", still)):
            with self.subTest(case=name):
                self.assertFalse(any(_attempted(r) for r in st["frames"]))

    def test_sheep_cluster_count_zero_required(self):
        st = _gate_run(duration=37.0, speed=0.05, sheep_waiting=True)
        self.assertFalse(any(_attempted(r) for r in st["frames"]))
        # cooldown with no current wait also blocks
        st2 = _gate_run(duration=37.0, speed=0.05, sheep_cooldown=True)
        self.assertFalse(any(_attempted(r) for r in st2["frames"]))


class W6ActionGeometryTests(unittest.TestCase):
    """W6: bounded reverse on the own odometry ring, not confirmed pose;
    rear half-plane alignment; v=-0.5 and |w|<=1.6; <=20 m ring."""

    def test_reverse_own_trace_not_confirmed_pose(self):
        st = _gate_run(duration=35.0, speed=0.05,
                       confirmed=(9.0, 9.0, 0.0))
        self.assertTrue(_attempted(st["frames"][-1]))
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        post = _continue_action(st, 20)
        rev = [r for r in post if _num(r["wr"]) == 1]
        self.assertTrue(rev)
        for r in rev:
            self.assertGreaterEqual(r["out"][0], -0.55)
            self.assertLessEqual(r["out"][0], -0.45)
            self.assertLessEqual(abs(r["out"][1]), 1.6 + 1e-9)
            self.assertLessEqual(_num(r["wrd"]) or 0.0, 20.0 + 1e-9)

    def test_own_trace_ring_last_20m_bounds_reverse(self):
        c = _new_core()
        pose = [0.0, 0.0, 0.0]
        path = 0.0
        trig = None
        for k in range(int(40.0 / _DT) + 1):
            t = round(k * _DT, 6)
            if k > 0:
                sp = 1.2 if t <= 25.0 else 0.0
                pose[0] += sp * _DT
                path += sp * _DT
            for bt in (10.0, 20.0, 30.0):
                if abs(t - bt) < 1e-9:
                    c._recovery_count += 1
            rec = _frame(c, t, tuple(pose), path=path)
            if _attempted(rec):
                trig = rec
                break
        self.assertTrue(trig is not None and _num(trig["wr"]) == 1)
        last = trig["out"]
        max_wrd = 0.0
        halted = False
        t = round((k + 1) * _DT, 6)
        for _ in range(int(45.0 / _DT)):
            v, w = last
            pose[0] += v * _DT
            pose[2] += w * _DT
            path += abs(v) * _DT
            rec = _frame(c, t, tuple(pose), path=path)
            last = rec["out"]
            d = _num(rec["wrd"])
            if d is not None:
                max_wrd = max(max_wrd, d)
            if _num(rec["wr"]) == 2:
                halted = True
                break
            t = round(t + _DT, 6)
        self.assertTrue(halted, "ring start not reached/path_end halt missing")
        self.assertLessEqual(max_wrd, 20.0 + 1e-9)

    def test_alignment_requires_rear_half_plane(self):
        # robot heading +x while odometry moves -x: prior trace lies ahead
        st = _gate_run(duration=35.0, speed=-0.05,
                       start_pose=(2.0, 0.0, 0.0))
        self.assertTrue(_attempted(st["frames"][-1]))
        post = _continue_action(st, 5, integrate=False)
        tail = st["frames"][-1:]
        frames = tail + post
        for r in frames:
            self.assertNotEqual(_num(r["wr"]), 1.0,
                                "reverse started toward an ahead target")
        self.assertTrue(any(_num(r["wr"]) == 2 for r in frames),
                        "alignment failure must fail closed to halt")
        # the trigger frame itself fails closed with the alignment code
        # (the latched halt keeps it: wra=8 on every halt frame).
        self.assertEqual(_num(st["frames"][-1]["wra"]), 8.0,
                         "alignment failure must halt with wra=8")


class W7ActionFailClosedTests(unittest.TestCase):
    """W7: rear stop at trigger and mid-return, odom jump/NaN, sensor gap,
    path end, halt <=3 s then handback wr=4 without spin/retry."""

    def test_rear_blocked_at_trigger_halts_then_handback(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=0.30)
        self.assertTrue(_attempted(st["frames"][-1]))
        # Rear blocked on the trigger frame itself: no reverse is ever
        # issued, the trigger frame IS the bounded wra=3 halt.
        trig = st["frames"][-1]
        self.assertEqual(_num(trig["wr"]), 2.0)
        self.assertEqual(_num(trig["wra"]), 3.0,
                         "rear-blocked trigger must halt with wra=3")
        self.assertAlmostEqual(trig["out"][0], 0.0, places=6)
        frames = st["frames"][-1:]
        post = _continue_action(st, 36, post_fn=lambda k, t, p: {
            "rear": 0.30, "cmd": (0.3, 0.2)})
        frames += post
        self.assertFalse(any(_num(r["wr"]) == 1 for r in frames))
        self.assertTrue(any(_num(r["wr"]) == 2 for r in frames))
        _assert_halt_handback(self, frames)
        hb = [r for r in frames if _num(r["wr"]) == 4]
        self.assertTrue(hb)
        self.assertFalse(any(r["out"][0] > 0.0 and abs(r["out"][1]) >= 1.0
                             for r in frames if _num(r["wr"]) in (1, 2)))

    def test_rear_block_mid_return_aborts_to_halt(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        pre = _continue_action(st, 5, post_fn=lambda k, t, p: {"rear": 5.0})
        self.assertTrue(any(_num(r["wr"]) == 1 for r in pre))

        def later(k, t, p):
            return {"rear": 0.30 if k >= 1 else 5.0, "cmd": (0.2, 0.0)}

        post = _continue_action(st, 36, post_fn=later)
        self.assertTrue(any(_num(r["wr"]) == 2 for r in post))
        halt_first = next(r["t"] for r in post if _num(r["wr"]) == 2)
        self.assertFalse(any(_num(r["wr"]) == 1 and r["t"] > halt_first
                             for r in post[1:]))
        _assert_halt_handback(self, post)
        self.assertTrue(any(_num(r["wr"]) == 4 for r in post))

    def test_odom_jump_and_nan_fail_closed(self):
        for name, bad_pose in (("jump", (5.0, 0.0, 0.0)),
                               ("nan", (float("nan"), 0.0, 0.0))):
            with self.subTest(kind=name):
                st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
                self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
                pre = _continue_action(st, 3)
                self.assertTrue(any(_num(r["wr"]) == 1 for r in pre))

                def inject(k, t, p, bp=bad_pose):
                    return {"pose_override": bp if k == 0 else None,
                            "integrate": False}

                post = _continue_action(st, 36, post_fn=inject)
                seq = pre + post
                self.assertTrue(any(_num(r["wr"]) == 2 for r in post))
                first_halt = next(r for r in post if _num(r["wr"]) == 2)
                self.assertEqual(_num(first_halt["wra"]), 4.0,
                                 "jump/NaN abort must halt with wra=4")
                halt_t = min(r["t"] for r in post if _num(r["wr"]) == 2)
                self.assertFalse(any(_num(r["wr"]) == 1
                                     and r["t"] >= halt_t for r in post))
                self.assertTrue(any(_num(r["wr"]) == 4 for r in post))
                _assert_halt_handback(self, seq)

    def test_sensor_gap_mid_return_halts(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        pre = _continue_action(st, 4)
        self.assertTrue(any(_num(r["wr"]) == 1 for r in pre))

        def gap(k, t, p):
            return {"finite": False, "no_cloud": True,
                    "cmd": (0.0, 0.0)} if k == 0 else {}

        post = _continue_action(st, 36, post_fn=gap)
        self.assertTrue(any(_num(r["wr"]) == 2 for r in post))
        first_halt = next(r for r in post if _num(r["wr"]) == 2)
        self.assertEqual(_num(first_halt["wra"]), 5.0,
                         "sensor-gap abort must halt with wra=5")
        halt_t = min(r["t"] for r in post if _num(r["wr"]) == 2)
        self.assertFalse(any(_num(r["wr"]) == 1
                             and r["t"] >= halt_t for r in post))
        self.assertTrue(any(_num(r["wr"]) == 4 for r in post))

    def test_path_end_mid_return_halts(self):
        st = _gate_run(duration=35.0, speed=0.01, rear=5.0)
        trig = st["frames"][-1]
        # 0.01 m/s crawl: the whole ~0.35 m pre-trigger trace lies within
        # lost_lat_m of the trigger pose (path end), so the trigger frame
        # has no return target and fails closed with the bounded wra=6
        # halt instead of a blind straight reverse (plan revision R1).
        self.assertEqual(_num(trig["wr"]), 2.0)
        self.assertEqual(_num(trig["wra"]), 6.0,
                         "path-end trigger must halt with wra=6")
        self.assertAlmostEqual(trig["out"][0], 0.0, places=6)
        self.assertAlmostEqual(trig["out"][1], 0.0, places=6)
        post = _continue_action(st, 50, post_fn=lambda k, t, p: {
            "rear": 5.0, "cmd": (0.2, 0.0)})
        frames = st["frames"][-1:] + post
        self.assertFalse(any(_num(r["wr"]) == 1 for r in frames),
                         "path-end return must never issue a reverse")
        self.assertTrue(any(_num(r["wr"]) == 2 for r in post),
                        "no fail-closed path_end halt hold")
        _assert_halt_handback(self, frames)
        self.assertTrue(any(_num(r["wr"]) == 4 for r in frames))

    def _trigger_at_path_end(self):
        # 20 m run at 1.0 m/s (t 0..20), stationary until t=40: the
        # trigger fires on the t=35.0 frame (dwell 35 s, budget 3,
        # chord 0) and the robot sits on the end of its own 20 m
        # frozen path (x in [0, 20]) -- an off-path move afterwards
        # keeps the goal (anchor stays the path end, >= 1 m of path
        # behind it).
        c = _new_core()
        pose = [0.0, 0.0, 0.0]
        path = 0.0
        trig = None
        for k in range(int(40.0 / _DT) + 1):
            t = round(k * _DT, 6)
            if k > 0 and t <= 20.0:
                pose[0] += 1.0 * _DT
                path += 1.0 * _DT
            for bt in (10.0, 20.0, 30.0):
                if abs(t - bt) < 1e-9:
                    c._recovery_count += 1
            rec = _frame(c, t, tuple(pose), path=path)
            if _attempted(rec):
                trig = rec
                break
        self.assertIsNotNone(trig)
        self.assertEqual(_num(trig["wr"]), 1.0)
        return c, trig

    def test_time_bound_halts_wra_1(self):
        # Bounds order distance-first: with zero odom travel (a fully
        # slipping robot) only the 40 s time bound can fire -> wra=1.
        # The latched halt keeps its code and the 3 s timeout hands
        # back with the code intact (a held halt is never re-stamped
        # to wra=5; only an active reverse is).
        c, trig = self._trigger_at_path_end()
        t = round(trig["t"] + _DT, 6)
        halt = None
        n = 0
        for _ in range(400):
            rec = _frame(c, t, (20.0, 0.0, 0.0), path=20.0)
            n += 1
            if _num(rec["wr"]) == 2.0:
                halt = rec
                break
            t = round(t + _DT, 6)
        self.assertIsNotNone(halt, "40 s time bound never fired")
        self.assertEqual(n, 400,
                        "the time bound must fire on exactly the 40 s "
                        "frame")
        self.assertAlmostEqual(halt["t"], trig["t"] + 40.0, places=6)
        self.assertEqual(_num(halt["wra"]), 1.0,
                         "time bound must halt with wra=1")
        self.assertEqual(halt["out"], (0.0, 0.0))
        self.assertEqual(halt["beh"], ("WEDGE", "halt"))
        # latched halt: the code persists on the hold frames and on the
        # timeout handback (wr=4, wra stays 1), then no retry.
        frames = [halt]
        t2 = round(halt["t"] + _DT, 6)
        handback = None
        for _ in range(31):
            rec = _frame(c, t2, (20.0, 0.0, 0.0), path=20.0)
            frames.append(rec)
            if _num(rec["wr"]) == 4.0:
                handback = rec
            t2 = round(t2 + _DT, 6)
        self.assertIsNotNone(handback, "3 s halt timeout never fired")
        self.assertEqual(_num(handback["wra"]), 1.0)
        self.assertEqual(_num(handback["wrn"]), 1.0)
        _assert_halt_handback(self, frames)

    def test_distance_first_tie_halts_wra_2(self):
        # 20 m / 40 s exact tie: the robot slips laterally off the
        # frozen path (0.05 m per frame, chord travel grows at full
        # rate while the goal stays the path end) and reaches exactly
        # 20 m of travel on the 40 s frame -- distance is checked
        # before time, so the tie halts with wra=2.
        c, trig = self._trigger_at_path_end()
        yaw = math.radians(90.0)
        t = round(trig["t"] + _DT, 6)
        last = None
        for k in range(1, 401):
            rec = _frame(c, t, (20.0, round(0.05 * k, 6), yaw),
                         path=20.0)
            if k < 400:
                self.assertEqual(_num(rec["wr"]), 1.0,
                                 "no bound may fire before the 20 m / "
                                 "40 s tie frame")
            last = rec
            t = round(t + _DT, 6)
        self.assertAlmostEqual(last["t"], trig["t"] + 40.0, places=6)
        self.assertEqual(_num(last["wr"]), 2.0)
        self.assertEqual(_num(last["wra"]), 2.0,
                         "distance must win the 20 m / 40 s tie")
        self.assertEqual(last["out"], (0.0, 0.0))
        self.assertEqual(last["beh"], ("WEDGE", "halt"))

    def test_sheep_claim_preempts_active_reverse_wra_7(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        c = st["c"]
        pose = tuple(st["pose"])
        t = round(st["t"] + _DT, 6)
        # the sheep wait claim preempts the running reverse with the
        # owned wra=7 halt (plan section 2 action 4 / implementation 2).
        rec = _frame(c, t, pose, sheep_waiting=True)
        self.assertEqual(_num(rec["wr"]), 2.0)
        self.assertEqual(_num(rec["wra"]), 7.0,
                         "sheep preemption must halt with wra=7")
        self.assertEqual(rec["out"], (0.0, 0.0))
        self.assertEqual(rec["beh"], ("WEDGE", "halt"))
        # the latched halt keeps the code (no re-stamp on the hold
        # frame, even while the sheep wait keeps claiming).
        rec = _frame(c, round(t + _DT, 6), pose, sheep_waiting=True)
        self.assertEqual(_num(rec["wr"]), 2.0)
        self.assertEqual(_num(rec["wra"]), 7.0)


class W8HealAndEpisodeTests(unittest.TestCase):
    """W8: heal/reset only on sustained rowok=1 >=1.0 s; one attempt per
    episode, no retry after handback."""

    def test_heal_requires_sustained_rowok1_one_second(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        # 0.9 s rowok=1 must not heal yet
        short = _continue_action(st, 9, post_fn=lambda k, t, p: {
            "rowok": 1, "rear": 5.0})
        self.assertFalse(any(_num(r["wr"]) == 3 for r in short))
        more = _continue_action(st, 4, post_fn=lambda k, t, p: {
            "rowok": 1, "rear": 5.0})
        self.assertTrue(any(_num(r["wr"]) == 3 for r in short + more),
                        "sustained rowok=1 >=1.0 s did not heal")
        self.assertEqual(len([r for r in short + more
                              if _num(r["wr"]) == 3]), 1)

    def test_no_retry_then_reset_on_sustained_rowok1(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=0.30)
        post = _continue_action(st, 36, post_fn=lambda k, t, p: {
            "rear": 0.30, "cmd": (0.2, 0.0)})
        frames = st["frames"][-1:] + post
        self.assertTrue(any(_num(r["wr"]) == 4 for r in frames))
        wrn_handback = max(_num(r["wrn"]) or 0 for r in frames)
        # only 0.5 s rowok=1: insufficient for the reset
        brief = _continue_action(st, 5, post_fn=lambda k, t, p: {
            "rowok": 1, "rear": 0.30, "cmd": (0.0, 0.0),
            "rn_inc": (k in (0, 2))})
        later = _continue_action(st, 360, post_fn=lambda k, t, p: {
            "rear": 0.30, "cmd": (0.0, 0.0),
            "rn_inc": (k in (10, 20, 30))})
        for r in brief + later:
            self.assertLessEqual(_num(r["wrn"]) or 0, wrn_handback)
            self.assertNotEqual(_num(r["wr"]), 1.0)
        # sustained rowok=1 >= 1.0 s clears the episode latch
        reset_rows = _continue_action(st, 12, post_fn=lambda k, t, p: {
            "rowok": 1, "rear": 0.30, "cmd": (0.0, 0.0)})
        self.assertTrue(len(reset_rows) == 12)
        second = _continue_action(st, 360, post_fn=lambda k, t, p: {
            "rear": 0.30, "cmd": (0.0, 0.0),
            "rn_inc": (k in (10, 20, 30))})
        self.assertEqual(max(_num(r["wrn"]) or 0 for r in second),
                         wrn_handback + 1)
        self.assertTrue(any(_num(r["wr"]) in (1.0, 2.0) for r in second))

    def test_heal_seeds_prev_kappa_from_latched_curvature(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        c = st["c"]
        # The active reverse latches the planner curvature onto
        # _wr_last_kappa (0.0 on the straight crawl); pin a non-zero
        # value to prove the heal handback re-seeds prev_kappa from it.
        c._wr_last_kappa = 0.7
        c._wr_ok_since = round(st["t"] - 1.1, 6)
        rec = _frame(c, round(st["t"] + _DT, 6), tuple(st["pose"]),
                     rowok=1, rear=5.0, path=st["path"])
        self.assertEqual(_num(rec["wr"]), 3.0, "heal handback missing")
        self.assertEqual(_num(rec["wra"]), 0.0)
        self.assertAlmostEqual(c.prev_kappa, 0.7)


class W9TelemetryPairTests(unittest.TestCase):
    """W9: ON-only wr/wrd/wra/wrn appended after rt/rtd/rta; WEDGE pairs
    ON only; OFF leaves all four keys absent."""

    def test_debug_keys_appended_after_return_keys(self):
        c = _new_core()
        c._seg_rowok = 0
        c._seg_start_done = True
        c.last_command = (2.5, 0.0)
        c.last_update_time = 0.0
        c.last_debug = {"n": 20, "rowok": 0, "sd": 1,
                        "rt": 0, "rtd": 0.0, "rta": 0}
        _wedge_observe(c, (0.0, 0.0, 0.0), 0.0, 0.0, True)
        _wedge_step(c, (2.5, 0.0), _obs_from_LR(1.5, 1.5), 0.0,
                    (0.0, 0.0), 0.0)
        keys = list(c.last_debug.keys())
        self.assertTrue(keys[-4:] == ["wr", "wrd", "wra", "wrn"],
                        f"wedge keys not appended after rt/rta: {keys}")
        self.assertLess(keys.index("rta"), keys.index("wr"))

    def test_off_keys_and_pairs_absent(self):
        c = core.ControllerCore(
            core.LidarMount(), core.ControllerParams(),
            start_escape_guard=core.StartEscapeGuard(),
            hold_short_enable=True)
        for k in range(40):
            c.process(np.full((5, 3), np.nan), k * _DT,
                      pose=np.array([0.0, 0.0, 0.0]), path_distance=0.0)
            for key in ("wr", "wrd", "wra", "wrn"):
                self.assertNotIn(key, c.last_debug)
            beh = c.last_behavior_path
            self.assertFalse(beh and beh[0] == "WEDGE")

    def test_on_claim_emits_wedge_pair_once(self):
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        frames = st["frames"]
        wedge = [r for r in frames
                 if r["beh"] and r["beh"][0] == "WEDGE"]
        self.assertTrue(wedge, "no ('WEDGE', ...) pair on ON claim")
        self.assertEqual(max(_num(r["wrn"]) or 0 for r in frames), 1)


class W10CleanRunTests(unittest.TestCase):
    """W10: clean runs and quiet/intermittent loss never claim Gate W;
    wrn stays 0 with no WEDGE pair."""

    def test_clean_runs_wrn_zero(self):
        for name, yaw_rate in (("clean_a", 0.08), ("clean_b", -0.06)):
            with self.subTest(run=name):
                st = _gate_run(duration=180.0, speed=2.4,
                               yaw_rate=yaw_rate, rowok_fn=lambda t: 1,
                               budget_times=(), sides=(1.2, 1.2))
                for key in ("wr", "wrd", "wra", "wrn"):
                    self.assertIn(key, st["c"].last_debug)
                self.assertEqual(_num(st["c"].last_debug["wrn"]), 0.0)
                self.assertEqual(_num(st["c"].last_debug["wr"]), 0.0)
                self.assertFalse(any(
                    r["beh"] and r["beh"][0] == "WEDGE"
                    for r in st["frames"]))
                self.assertFalse(any(_attempted(r) for r in st["frames"]))

    def test_intermittent_loss_below_dwell_no_false_trigger(self):
        # rowok=0 for 3.0 s every 5.0 s: never accumulates 35 s within 50 s
        st = _gate_run(duration=50.0, speed=0.08,
                       rowok_fn=lambda t: 0 if (t % 5.0) < 3.0 else 1)
        self.assertFalse(any(_attempted(r) for r in st["frames"]))

    def test_quiet_field_with_sheep_never_triggers(self):
        st = _gate_run(duration=80.0, speed=1.0, rowok_fn=lambda t: 0,
                       sides=(5.0, 5.0), sheep_waiting=True)
        self.assertFalse(any(_attempted(r) for r in st["frames"]))


class W11LegacyPins(unittest.TestCase):
    """W11: existing guard dataclasses and 91-pin are not reshaped by the
    wedge guard."""

    def test_existing_guard_field_counts_unchanged(self):
        names = [f.name for f in dataclasses.fields(core.ControllerParams)]
        self.assertEqual(len(names), 91)
        self.assertEqual(len(dataclasses.fields(core.StartEscapeGuard)), 20)
        self.assertEqual(len(dataclasses.fields(core.ReturnTrackGuard)), 3)
        rg = core.ReturnTrackGuard()
        self.assertEqual(rg.lost_confirm_s, 1.0)
        self.assertEqual(rg.return_max_s, 40.0)
        self.assertEqual(rg.return_max_m, 20.0)
        sg = core.StartEscapeGuard()
        self.assertEqual(sg.rowok_dist_max_m, 4.5)
        self.assertEqual(sg.return_speed_mps, 0.5)

    def test_wedge_switch_absent_from_controller_params(self):
        src = (_SRC / "core.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "ControllerParams":
                fields = [n.target.id for n in node.body
                          if isinstance(n, ast.AnnAssign)
                          and isinstance(n.target, ast.Name)]
                self.assertNotIn("wedge_return_enable", fields)
                self.assertFalse(any(f.startswith("wedge_") for f in fields))


class W12ClaimReleaseTests(unittest.TestCase):
    """W12: an owned start-guard / Gate C claim frame releases the wedge
    episode (no stale dwell, active reverse or halt survives the claim);
    an unowned observe-only gap must still bridge the dwell (R1)."""

    def test_claim_releases_preattempt_dwell_gap(self):
        c = _new_core()
        # Phase A: 10.0 s of full-chain frames (rowok=0, stationary, in
        # the rowok band) -- the episode opens and the dwell accumulates.
        for k in range(101):
            t = round(k * _DT, 6)
            _chain_frame(c, t, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(c._wr_loss_accum_s, 10.0)
        # Phase B: 25.0 s of Gate-C-owned frames (latched terminal halt,
        # rta=3): the early-owner return claims each frame, so the wedge
        # step must be released on every one of them -- the dwell may not
        # bridge the owned stretch, and the owned frame carries the full
        # ON telemetry (release writes the keys).
        for k in range(101, 351):
            t = round(k * _DT, 6)
            if t in (15.0, 25.0, 35.0):
                c._recovery_count += 1
            c._rt_halt_rta = 3
            rec = _chain_frame(c, t, (0.0, 0.0, 0.0))
            self.assertEqual(_num(rec["wr"]), 0.0)
            self.assertEqual(_num(rec["wrd"]), 0.0)
            self.assertEqual(_num(rec["wra"]), 0.0)
            self.assertEqual(_num(rec["wrn"]), 0.0)
            self.assertEqual(rec["out"], (0.0, 0.0))
            self.assertEqual(rec["beh"], ("RETURN", "halt"))
            self.assertAlmostEqual(c._wr_loss_accum_s, 0.0)
            self.assertIsNone(c._wr_last_t)
        # Gate C's halt ends (a rowok=1 heal lifts _rt_halt_rta): the
        # resumption frame is the first clean frame the W step sees.
        c._rt_halt_rta = None
        # Resumption: a fresh episode opens on the first clean frame.
        rec = _chain_frame(c, round(35.0 + _DT, 6), (0.0, 0.0, 0.0))
        self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertEqual(_num(rec["wrn"]), 0.0)
        self.assertEqual(c._wr_loss_accum_s, 0.0)
        self.assertAlmostEqual(c._wr_last_t, 35.1, places=6)

    def test_dwell_gap_without_claim_still_triggers(self):
        # Contrast: the same 10 s + 25 s gap, but the skipped frames are
        # observe-only (no early owner) -- the elapsed dwell must bridge
        # the gap (R1) and trigger on the first clean resumption frame.
        c = _new_core()
        phase_a = []
        for k in range(101):
            t = round(k * _DT, 6)
            phase_a.append(_frame(c, t, (0.0, 0.0, 0.0), rowok=0,
                                   sides=(5.0, 5.0), rear=5.0))
        self.assertFalse(any(_attempted(r) for r in phase_a),
                         "10 s sides-5.0 phase must not trigger")
        # Phase B: 25.0 s the W step never sees (observe-only, mirrored
        # from the reviewer's dwell-gap probe; the recovery budget is
        # spent inside the gap).
        for k in range(101, 351):
            t = round(k * _DT, 6)
            if k in (150, 250, 350):
                c._recovery_count += 1
            c.last_update_time = round(t - _DT, 6)
            c.last_debug = {"n": 20, "free": 6.0, "cb": 0,
                             "L": 1.5, "R": 1.5, "rowok": 0, "sd": 1,
                             "shw": 0, "shc": 0, "shb": 0}
            c._seg_rowok = 0
            c._seg_start_done = True
            _wedge_observe(c, (0.0, 0.0, 0.0), 0.0, t, True)
        # First clean resumption frame: the bridged dwell (10.0 + 25.1 s)
        # exceeds loss_min_s on this frame.  The stationary robot's ring
        # lies entirely within lost_lat_m (path end), so the trigger
        # frame fails closed with the bounded wra=6 halt (R1).
        rec = _frame(c, 35.1, (0.0, 0.0, 0.0), rowok=0, sides=(1.5, 1.5),
                     rear=5.0)
        self.assertAlmostEqual(rec["t"], 35.1, places=2)
        self.assertTrue(_attempted(rec), "bridged dwell did not trigger")
        self.assertEqual(_num(rec["wr"]), 2.0)
        self.assertEqual(_num(rec["wra"]), 6.0)
        self.assertEqual(_num(rec["wrn"]), 1.0)
        self.assertEqual(rec["out"], (0.0, 0.0))

    def test_rt_claim_kills_active_reverse(self):
        def _halt_poke(c, t, pose):
            c._rt_halt_rta = 3

        def _active_poke(c, t, pose):
            c._rt_active = True
            c._rt_start_t = t - 1.0
            c._rt_prev_xy = (pose[0], pose[1])
            c._rt_path = [(pose[0] - 1.0, pose[1])]

        for name, poke in (("halt", _halt_poke), ("active", _active_poke),
                           ("loss", None)):
            with self.subTest(claim=name):
                st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
                self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
                c = st["c"]
                pose = list(st["pose"])
                t = round(st["t"] + _DT, 6)
                for _ in range(20):
                    rec = _chain_frame(c, t, tuple(pose), rear=5.0)
                    v, w = rec["out"]
                    pose[0] += v * _DT
                    pose[1] += w * _DT
                    pose[2] += w * _DT
                    t = round(t + _DT, 6)
                if poke is None:
                    # Gate C confirming (sides beyond the rowok band):
                    # the loss latch is latched but the frame is NOT
                    # owned -- the in-step release must catch it.
                    rec = _chain_frame(c, t, tuple(pose), rear=5.0,
                                      sides=(5.0, 5.0))
                else:
                    poke(c, t, pose)
                    rec = _chain_frame(c, t, tuple(pose), rear=5.0)
                self.assertEqual(_num(rec["wr"]), 0.0,
                                 "claim must release the wedge episode")
                self.assertFalse(c._wr_active,
                                 "active reverse survived the claim")
                self.assertEqual(_num(rec["wrn"]), 1.0)
                # No retry: the next clean frames stay idle (fresh
                # episode, the dwell did not bridge the claim).
                for _ in range(3):
                    t = round(t + _DT, 6)
                    rec2 = _chain_frame(c, t, tuple(pose), rear=5.0)
                    self.assertEqual(_num(rec2["wr"]), 0.0)
                    self.assertEqual(_num(rec2["wrn"]), 1.0)

    def test_start_guard_claim_releases_episode_and_reverse(self):
        # The start guard's OWN owned frame (the LOST-halt claim, the
        # ``_seg_owned`` branch of behavior_step) releases the wedge
        # episode like the Gate C claim: an open pre-attempt dwell and
        # an active reverse both end on the claim, the claim frame
        # carries the full ON telemetry, and no stale dwell / path /
        # travel state survives (plan revision R1).
        # Phase A: an open pre-attempt dwell (10 s) is claimed.
        c = _new_core()
        for k in range(101):
            t = round(k * _DT, 6)
            _chain_frame(c, t, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(c._wr_loss_accum_s, 10.0)
        # The start guard owns this frame: start region not done (armed)
        # and its bounded LOST halt is mid-window.
        c._seg_halt = True
        c._seg_halt_since = round(10.1 - 0.5, 6)
        rec = _chain_frame(c, 10.1, (0.0, 0.0, 0.0), sd=False, rowok=0)
        self.assertEqual(rec["beh"], ("LOST", "halt"))
        self.assertEqual(rec["out"], (0.0, 0.0))
        self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertEqual(_num(rec["wrd"]), 0.0)
        self.assertEqual(_num(rec["wra"]), 0.0)
        self.assertEqual(_num(rec["wrn"]), 0.0)
        self.assertEqual(c._wr_loss_accum_s, 0.0)
        self.assertIsNone(c._wr_last_t)
        # no retry: the next clean frame opens a FRESH episode (the
        # dwell did not bridge the owned stretch).
        c._seg_halt = False
        c._seg_halt_since = None
        rec = _chain_frame(c, 10.2, (0.0, 0.0, 0.0), sd=False, rowok=0)
        self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertAlmostEqual(c._wr_last_t, 10.2, places=6)
        self.assertEqual(c._wr_loss_accum_s, 0.0)
        # Phase B: a triggered reverse (open episode) is claimed mid-run.
        st = _gate_run(duration=35.0, speed=0.05, rear=5.0)
        self.assertEqual(_num(st["frames"][-1]["wr"]), 1.0)
        c = st["c"]
        pose = tuple(st["pose"])
        t = round(st["t"] + _DT, 6)
        c._seg_halt = True
        c._seg_halt_since = round(t - 0.5, 6)
        rec = _chain_frame(c, t, pose, sd=False, rowok=0, rear=5.0)
        self.assertEqual(rec["beh"], ("LOST", "halt"))
        self.assertEqual(rec["out"], (0.0, 0.0))
        self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertEqual(_num(rec["wrd"]), 0.0)
        self.assertEqual(_num(rec["wra"]), 0.0)
        self.assertEqual(_num(rec["wrn"]), 1.0)
        # no stale episode state survives the claim.
        self.assertFalse(c._wr_active)
        self.assertIsNone(c._wr_halt_code)
        self.assertFalse(c._wr_done)
        self.assertEqual(c._wr_loss_accum_s, 0.0)
        self.assertIsNone(c._wr_last_t)
        self.assertEqual(c._wr_path, [])
        self.assertIsNone(c._wr_start_t)
        self.assertEqual(c._wr_travel, 0.0)
        self.assertIsNone(c._wr_prev_xy)
        # no retry: a fresh episode opens, the dwell did not bridge.
        c._seg_halt = False
        c._seg_halt_since = None
        t2 = round(t + _DT, 6)
        rec = _chain_frame(c, t2, pose, sd=False, rowok=0, rear=5.0)
        self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertEqual(_num(rec["wrn"]), 1.0)
        self.assertAlmostEqual(c._wr_last_t, t2, places=6)
        self.assertEqual(c._wr_loss_accum_s, 0.0)


class W13FailClosedProbesTests(unittest.TestCase):
    """W13: fail-closed latches -- a trigger-frame odom jump blocks the
    trigger until an episode reset; NO_CLOUD releases the pre-attempt
    episode; a stale frame never triggers (the next fresh frame does,
    on the bridged dwell)."""

    def test_odom_jump_at_trigger_frame_blocks_trigger(self):
        st = _gate_run(duration=34.9, speed=0.05)
        c = st["c"]
        self.assertFalse(any(_attempted(r) for r in st["frames"]))
        # A 1.1 m odom jump on the would-be trigger frame (fresh data,
        # episode open): the bad-pose latch must block the trigger --
        # no blind reverse on a corrupted pose (R1).
        px = st["pose"][0]
        jump = _continue_action(
            st, 1,
            post_fn=lambda k, t, p: {
                "pose_override": (px + 1.1, 0.0, 0.0),
                "integrate": False, "rear": 5.0})
        r = jump[0]
        self.assertEqual(_num(r["wr"]), 0.0)
        self.assertEqual(_num(r["wrn"]), 0.0)
        self.assertTrue(c._wr_odom_bad)
        self.assertGreaterEqual(r["out"][0], 0.0,
                                "blocked trigger must not reverse")
        # The latch persists (only an episode reset clears it): the
        # dwell has long since exceeded loss_min_s, yet 5 more frames
        # stay untriggered.
        held = _continue_action(st, 5, post_fn=lambda k, t, p: {
            "rear": 5.0})
        for rec in held:
            self.assertEqual(_num(rec["wr"]), 0.0)
            self.assertEqual(_num(rec["wrn"]), 0.0)
            self.assertTrue(c._wr_odom_bad)
        # A sustained rowok=1 stretch (>= lost_confirm_s) resets the
        # episode and clears the latch.
        heal = _continue_action(st, 11, post_fn=lambda k, t, p: {
            "rowok": 1, "rear": 5.0})
        self.assertFalse(c._wr_odom_bad)
        self.assertEqual(_num(heal[-1]["wr"]), 0.0)
        self.assertEqual(_num(heal[-1]["wrn"]), 0.0)
        # Control: the identical run without the jump triggers at 35.0.
        ctrl = _gate_run(duration=35.0, speed=0.05)
        self.assertEqual(_num(ctrl["frames"][-1]["wr"]), 1.0)
        self.assertEqual(_num(ctrl["frames"][-1]["wrn"]), 1.0)

    def test_no_cloud_clears_preattempt_dwell(self):
        st = _gate_run(duration=34.0, speed=0.05)
        c = st["c"]
        self.assertFalse(any(_attempted(r) for r in st["frames"]))
        self.assertGreater(c._wr_loss_accum_s, 0.0)
        # NO_CLOUD stretch: the fallback frames release the pre-attempt
        # episode (the fallback stretch is not dwell evidence, R1).
        gap = _continue_action(st, 20, post_fn=lambda k, t, p: {
            "no_cloud": True, "finite": False, "cmd": (0.0, 0.0),
            "integrate": False})
        for rec in gap:
            self.assertEqual(_num(rec["wr"]), 0.0)
        self.assertEqual(c._wr_loss_accum_s, 0.0)
        self.assertIsNone(c._wr_last_t)
        # First cloud frame: a fresh episode, no trigger.
        first = _continue_action(st, 1, post_fn=lambda k, t, p: {
            "rear": 5.0, "integrate": False})
        self.assertEqual(_num(first[0]["wr"]), 0.0)
        self.assertEqual(_num(first[0]["wrn"]), 0.0)
        # Contrast: the same 20 s as an observe-only gap (no claim)
        # bridges the dwell and triggers on the same 36.1 s resumption.
        st2 = _gate_run(duration=34.0, speed=0.05)
        c2 = st2["c"]
        for k in range(20):
            t = round(34.0 + (k + 1) * _DT, 6)
            c2.last_update_time = round(t - _DT, 6)
            c2.last_debug = {"n": 20, "free": 6.0, "cb": 0,
                              "L": 1.5, "R": 1.5, "rowok": 0, "sd": 1,
                              "shw": 0, "shc": 0, "shb": 0}
            c2._seg_rowok = 0
            c2._seg_start_done = True
            _wedge_observe(c2, tuple(st2["pose"]), st2["path"], t, True)
        rec2 = _frame(c2, 36.1, tuple(st2["pose"]), rowok=0,
                      sides=(1.5, 1.5), rear=5.0, path=st2["path"])
        self.assertTrue(_attempted(rec2),
                        "bridged dwell must trigger on resumption")
        self.assertEqual(_num(rec2["wr"]), 1.0)
        self.assertEqual(_num(rec2["wrn"]), 1.0)

    def test_stale_frame_never_triggers_next_frame_does(self):
        st = _gate_run(duration=34.9, speed=0.05)
        c = st["c"]
        self.assertFalse(any(_attempted(r) for r in st["frames"]))
        self.assertAlmostEqual(c._wr_loss_accum_s, 34.9, places=2)
        # A stale frame (gap 0.7 s > stale_timeout 0.6 s): the
        # no-message latch blocks the trigger on the frame itself --
        # but the dwell keeps the elapsed span across the hole (R1).
        stale = _frame(c, 35.6, tuple(st["pose"]), rowok=0,
                       sides=(1.5, 1.5), rear=5.0, path=st["path"],
                       last_update=34.9)
        self.assertEqual(_num(stale["wr"]), 0.0)
        self.assertTrue(c._wr_no_message)
        self.assertAlmostEqual(c._wr_loss_accum_s, 35.6, places=2)
        # The next fresh frame (gap 0.1 s) bridges the 0.6 s hole: the
        # dwell is 34.9 + 0.7 + 0.1 = 35.7 s and triggers.
        rec = _frame(c, 35.7, tuple(st["pose"]), rowok=0,
                     sides=(1.5, 1.5), rear=5.0, path=st["path"],
                     last_update=35.6)
        self.assertEqual(_num(rec["wr"]), 1.0)
        self.assertEqual(_num(rec["wrn"]), 1.0)
        self.assertAlmostEqual(c._wr_loss_accum_s, 35.7, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
