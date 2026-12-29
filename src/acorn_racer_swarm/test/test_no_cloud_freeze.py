#!/usr/bin/env python3
"""Contract for the NO_CLOUD freeze guard (Idea 51, Bugfix-Paket B1).

A NO_CLOUD frame -- the existing ``perception.update`` empty-cloud branch
(no points delivered, OR a cloud whose non-finite rows are all filtered
away by ``transform_lidar_points``) -- is a sensor outage, not robot
evidence.  With ``no_cloud_freeze_enable`` ON (constructor kwarg, default
OFF, NOT a ``ControllerParams`` field) the wall-clock recovery / row-loss
timers stop aging on those frames: every NO_CLOUD frame shifts the frozen
timers by the gap since the last processed frame (the anchor is re-set by
``behavior_step`` on every valid frame), so the total shift across a
dropout is exactly ``t_last_valid_after - t_first_valid_before`` and no
recovery / row-loss decision may burn through a dropout.  When OFF the
controller is bit-identical to the released baseline.

Contracts:

* T1  OffProbe: the default-OFF controller reproduces the pinned
    ``no_cloud_off_probe.json`` (401 frames, 46 fallback, 90 rhold, 212
    rec) byte-for-bit; the ``ControllerParams`` asdict block stays at
    91 fields (the switch is outside it).
* T2  Freeze mechanics: OFF leaves the anchor never written and every
    frozen timer unshifted on an empty frame; ON shifts each frozen timer
    by the exact per-frame gap (total = last gap time - last valid
    time), leaves the sheep wait timers unfrozen (courtesy, fail-open),
    and shifts nothing on a first frame (anchor None -> gap 0).
* T3  Params gate: 91 fields, no ``no_cloud_freeze_enable`` field,
    constructor kwarg defaulting to False.
* T4  Fallback dict: guard ON + freeze ON -> fresh dict with the ON-only
    ``ncf`` marker appended after ``sd`` and the frozen rowok evidence;
    guard ON + freeze OFF -> baseline dict (``rowok`` 0, no marker);
    guard OFF -> stale dict, no ``cb``.
* T5  No recovery on a dropout: a 5 s dropout inside the 9 s hold
    (wall scene) must NOT end in a false reverse trigger -- OFF false-
    triggers at the first frame after the dropout; ON stays in HOLD and
    collects exactly the control run's rhold frames (90).
* T6  Stuck clock: hold_start times pinned for no / short / long gaps
    (the frozen stuck clock cannot age through a dropout).
* T7  Rowok time: the rowok-present accumulator must not count a dropout
    (OFF latches the start-done at 7.9 with rowok_time 7.9; ON at 8.0
    with 3.0 -- the gap is not rowok evidence); the frozen fallback
    frames report rowok=1 (ON) vs 0 (OFF).
* T8  Eleven-fixture replay: the OFF (released config, freeze default)
    stream is bit-identical to the pinned baseline for all 11; the ON
    stream of the 10 no-dropout fixtures is bit-identical to OFF; the
    one fixture with 13 genuine NO_CLOUD frames (all-NaN clouds at the
    window tail) keeps its OFF pin and shows the ON signature: exactly
    the 13 ``cb==1`` fallback frames carry ``ncf==1`` with the frozen
    rowok evidence.
* T9  Dropout injection: a 5 s outage injected into fr_outageA_10
    (87.0..92.0) -- pre-gap the ON/OFF streams (v, w, path, dbg) are
    identical; the 47 gap frames are ``cb==1`` (``ncf==1`` ON-only),
    path None, v=w=0; OFF reverse-triggers at the first frame after the
    outage (92.056, a false trigger: the hold deadline expired inside
    the dropout), ON stays HOLD/hold and reverses only at the frozen
    deadline (93.512); post-gap streams differ (full-stream hashes
    pinned).
* T10 reset(): the anchor is per-run state -- reset clears it, so a
    post-reset dropout starts clean (first-frame gap 0, no shift).

Conventions (shared with the other replay tests): fixtures live outside
git under ``ACORN_FIXTURES_DIR`` (default ``fixtures``); a
missing fixture SKIPS its tests, a present fixture with a broken
contract FAILS.  Pose = recorded odom ``(x, y, yaw)`` with yaw = the
third odom slot if finite else 0.0; ``path_distance`` accumulates an odom
step only when the odom is finite and the step is < 1.0 m (the node's
literal rule).  Hashes: per-frame SHA-256 over the line
``%.3f|%.6f|%.6f|%s|%.4f`` (t, v, w, behavior path, path distance).
Single-threaded BLAS (determinism of the hash pins).

Run (no ROS, no Gazebo):

    python3 test/test_no_cloud_freeze.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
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

PKG = Path(__file__).resolve().parents[1]
_DT = 0.1
_PATH_DISTANCE = 150.0
_ZERO_POSE = np.zeros(3)


# ---------------------------------------------------------------------------
# Synthetic scenes (shared by T1..T7; the off-probe scene is the
# generator's scene, re-derived from the fixture meta below)
# ---------------------------------------------------------------------------

def ground() -> np.ndarray:
    xs = np.arange(-2.0, 9.0 + 1e-9, 0.5)
    ys = np.arange(-4.0, 4.0 + 1e-9, 0.5)
    xv, yv = np.meshgrid(xs, ys)
    return np.column_stack((xv.ravel(), yv.ravel(),
                            np.zeros_like(xv).ravel()))


def wall() -> np.ndarray:
    pts = []
    for x in np.arange(0.7, 2.8 + 1e-9, 0.08):
        for y in np.arange(-8.0, 8.0 + 1e-9, 0.4):
            for z in (0.34, 0.46, 0.58):
                pts.append((x, y, z))
    return np.array(pts, dtype=float)


def rows() -> np.ndarray:
    """Corridor rows (the T7 rowok scene): two rows at +/-0.5 x, x in
    1.0..4.0, three lidar heights -- rowok is present on every valid
    frame."""
    pts = []
    for side in (+1.0, -1.0):
        for x in np.arange(1.0, 4.0 + 1e-9, 0.5):
            for z in (0.6, 0.75, 0.9):
                pts.append((x, side * 0.5 * x, z))
    return np.array(pts, dtype=float)


WALL = np.vstack((ground(), wall()))
ROWS = np.vstack((ground(), rows()))


def sensor(robot_points: np.ndarray) -> np.ndarray:
    """Robot-frame points -> mount-frame (the node's literal transform)."""
    m = core.LidarMount()
    rot = core.rotation_matrix(m.roll, m.pitch, m.yaw)
    origin = np.array([m.x, m.y, m.z])
    return (robot_points - origin) @ rot


def _make_core(freeze: bool, guard: bool = False):
    """Plain core (T2/T4): no guard, no sheep switches; T5..T7 use
    ``guard=True`` (start-escape guard ON, everything else default).
    The kwarg is passed ONLY for the ON variant (the constructor
    default is OFF): the OFF path is the baseline constructor itself,
    so the off contracts stay green on the pre-change core (TDD RED:
    the ON variants fail exactly where the kwarg is built)."""
    kwargs = {}
    if guard:
        kwargs["start_escape_guard"] = core.StartEscapeGuard()
    if freeze:
        kwargs["no_cloud_freeze_enable"] = True
    return core.ControllerCore(core.LidarMount(), core.ControllerParams(),
                               **kwargs)


def _scene_run(scene, gaps, t_end, freeze, guard=False,
               path_distance=_PATH_DISTANCE):
    """Open-loop fixed-pose run of a scene at 10 Hz with half-open empty
    windows ``gaps``; returns (rows, final ctrl) where each row is
    (t, v, w, beh, dbg, start_done, rowok_time)."""
    ctrl = _make_core(freeze, guard=guard)
    pose = _ZERO_POSE.copy()
    i = 0
    out = []
    while True:
        t = round(i * _DT, 10)
        if t > t_end + 1e-9:
            break
        empty = any(a <= t < b for a, b in gaps)
        cloud = np.empty((0, 3)) if empty else scene
        v, w = ctrl.process(sensor(cloud), t, pose=pose,
                            path_distance=path_distance)
        p = ctrl.last_behavior_path
        out.append((t, float(v), float(w),
                    None if p is None else (p[0], p[1]),
                    dict(ctrl.last_debug),
                    ctrl._seg_start_done, ctrl._seg_rowok_time))
        i += 1
    return out, ctrl


# ---------------------------------------------------------------------------
# Fixture set and pins (T8/T9): the 11 external fixtures, released v0.7
# config (start-escape guard and all sheep switches ON, hold_short ON),
# freeze default OFF.  OFF signature: per-fixture SHA-256 over the
# per-frame stream line, captured from the pre-change released core.
# ---------------------------------------------------------------------------

OFF_SIG = {
    "fr_totalfail_narrow_a":
        ((6.8, 78.768), 638,
         "53737a35f87760bcd20f92910431542c52020e41b685435c4918dd84cceefecb"),
    "fr_totalfail_narrow_b":
        ((11.952, 83.816), 671,
         "63376de25705c980f2c3e463d63d497bdac7d8a92fbee1874ad549157382e2ed"),
    "fr_outageA_10":
        ((6.88, 129.704), 1055,
         "3549bd45351eabb89a08f2b9afa1169f982ed72d1f616e253f4c8b79d0f762ff"),
    "fr_outageA_12":
        ((4.408, 79.184), 652,
         "689628acb827a6cb0798632945125a83ad4418d860c812b03956b8a7de7950f2"),
    "fr_outageA_04":
        ((81.272, 135.144), 485,
         "0c0627cc0d65d21e3ed443bfc7b4f562dee35d65c318a1c298210b72206fb0a1"),
    "fr_stall_800_43":
        ((81.184, 103.024), 211,
         "111511de1d4ce27fdb8871e06c25ec480be1427bf8abb6b333248f137ad29c2d"),
    "fr_stall_950_990054":
        ((20.168, 42.008), 202,
         "9a0ba2b3f06f64ccafd5add29322163b46b5d48f1eeff5b5a21df204a7383447"),
    "fr_plant_980_990004":
        ((51.88, 73.512), 118,
         "ed55f76ac7622b1bcb7035c9e8c89b73709aaa089c211aba0d3684a553ce7a2b"),
    "fr_sheep_780_990003":
        ((58.288, 80.128), 126,
         "a528046ba72e4c3bf781f1f419fae35897c75061ef7d88ad9746defa071fb2fc"),
    "fr_sheep_980_990004":
        ((178.656, 200.6), 112,
         "66d022996e37a1f1674122b30ef5e9e42ba736e373ba7091c9802690f8667643"),
    "fr_maize_950_990001":
        ((31.832, 53.672), 211,
         "f9bacf789885df7a59040c41dc1b777db8eb250e4f56c22a3e2a94bc668041f3"),
}

# The one fixture with genuine NO_CLOUD frames (all-NaN clouds, filtered
# to zero rows by transform_lidar_points) -- 13 of them, all at the window
# tail (t 40.136..42.008), so the dropout ends WITH the fixture: the ON
# stream stays bit-identical to OFF and the ON signature is the ncf
# marker + frozen rowok on exactly those 13 cb==1 frames.
NOCLOUD_FIXTURE = "fr_stall_950_990054"
NOCLOUD_FRAME_T = (40.136, 40.344, 40.968, 41.072, 41.176, 41.280,
                   41.384, 41.488, 41.592, 41.696, 41.800, 41.904,
                   42.008)

# T9: the injected outage window in fr_outageA_10 (half-open).
T9_FIXTURE = "fr_outageA_10"
T9_GAP = (87.0, 92.0)
T9_N_GAP_FRAMES = 47
T9_LAST_PRE_GAP_T = 86.960
T9_FIRST_POST_GAP_T = 92.056
T9_ON_FIRST_REVERSE_T = 93.512
T9_OFF_STREAM_HASH = (
    "89dba0d6b0bc7177c6e46aa8467464950892570736821ab6feb10852642deb41")
T9_ON_STREAM_HASH = (
    "8432e2d0d70a8073d505281203ef9af7623ba8def07c9e187745ad704d5cfb68")


def fixture_root() -> Path:
    return Path(os.environ.get("ACORN_FIXTURES_DIR")
                or (Path.home() / "acorn" / "fixtures"))


def load_fixture(label: str) -> tuple[list, dict]:
    """Fixture frames (t, xyz, odom) + manifest (FileNotFoundError if the
    fixture is not stored externally)."""
    fix_dir = fixture_root() / label
    man_path = fix_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            "fixture %r not found under %s (stored outside git)"
            % (label, fix_dir))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    frames = np.load(fix_dir / "fixture.npz", allow_pickle=True)["frames"]
    out = []
    for fr in frames:
        fr = tuple(fr)
        out.append((float(fr[0]),
                    np.asarray(fr[1], dtype=np.float64).reshape(-1, 3),
                    np.asarray(fr[2], dtype=np.float64).reshape(3)))
    return out, man


def _released_controller(freeze):
    """The v0.7 released controller config (start-escape guard and all
    sheep switches ON, hold_short ON).  The freeze kwarg is passed ONLY
    for the ON variant (constructor default OFF): the OFF variant is the
    released constructor itself, so the off contracts stay green on the
    pre-change core (TDD RED: the ON variant fails exactly where the
    kwarg is built)."""
    mount, params = core.LidarMount(), core.ControllerParams()
    kwargs = dict(
        start_escape_guard=core.StartEscapeGuard(),
        hold_short_enable=True,
        sheep_prereg_enable=True,
        sheep_static_rehold_enable=True,
        sheep_static_rehold_window=90.0,
        sheep_static_rehold_radius=1.0,
        sheep_edge_confirm_enable=True,
        sheep_timeout_decay_enable=True,
        sheep_timeout_decay_reset_path=20.0)
    if freeze:
        kwargs["no_cloud_freeze_enable"] = True
    return core.ControllerCore(mount, params, **kwargs)


def _beh_str(beh) -> str:
    return "None" if beh is None else "%s/%s" % (beh[0], beh[1])


def _stream_hash(recs) -> str:
    h = hashlib.sha256()
    for r in recs:
        h.update(("%.3f|%.6f|%.6f|%s|%.4f"
                  % (r["t"], r["v"], r["w"], _beh_str(r["beh"]),
                     r["dist"])).encode())
    return h.hexdigest()


_REPLAY_CACHE: dict = {}


def replay(label: str, freeze: bool, gap=()) -> list:
    """One open-loop replay of a fixture (cached per (fixture, freeze,
    gap)); ``gap`` is a half-open (a, b) outage window injected by
    forcing empty clouds (T9)."""
    key = (label, "on" if freeze else "off", gap)
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    frames, _man = load_fixture(label)
    ctrl = _released_controller(freeze)
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    recs = []
    for (t, xyz, odom) in frames:
        yaw = float(odom[2]) if math.isfinite(float(odom[2])) else 0.0
        if np.isfinite(odom).all():
            if last_odom is not None:
                step = math.hypot(float(odom[0]) - last_odom[0],
                                  float(odom[1]) - last_odom[1])
                if step < 1.0:
                    path_distance += step
            last_odom = (float(odom[0]), float(odom[1]))
            pose[:] = [float(odom[0]), float(odom[1]), yaw]
        cloud = (np.empty((0, 3))
                 if gap and gap[0] <= t < gap[1] else xyz)
        v, w = ctrl.process(cloud, t, pose=pose, path_distance=path_distance)
        recs.append({
            "t": float(t),
            "v": float(v),
            "w": float(w),
            "beh": ctrl.last_behavior_path,
            "dbg": dict(ctrl.last_debug),
            "dist": float(path_distance),
        })
    _REPLAY_CACHE[key] = recs
    return recs


# ---------------------------------------------------------------------------
# T1: off-probe byte-identity (the OFF bit-identity proof, synthetic)
# ---------------------------------------------------------------------------

class T1OffProbeTests(unittest.TestCase):
    """The default-OFF controller must reproduce the pinned off-probe
    fixture (the generator's scene, captured with the freeze switch OFF)
    byte-for-bit, and the ControllerParams asdict block must not have
    grown (the switch lives outside it)."""

    def test_asdict_gate_91_fields(self):
        live = dataclasses.asdict(core.ControllerParams())
        self.assertEqual(len(live), 91,
                         "ControllerParams field count moved (gate: the "
                         "switch must NOT be a ControllerParams field)")
        self.assertNotIn("no_cloud_freeze_enable", live)

    def test_off_stream_bit_identical_to_probe_fixture(self):
        fixture = json.loads(
            (PKG / "test" / "fixtures" /
             "no_cloud_off_probe.json").read_text(encoding="utf-8"))
        meta = fixture["meta"]
        # Fixture sanity pins (the generator's measured counts).
        self.assertEqual(meta["dt"], _DT)
        self.assertEqual(meta["t_end"], 40.0)
        self.assertEqual(meta["path_distance"], _PATH_DISTANCE)
        self.assertEqual(meta["gap"],
                         [[12.0, 14.5], [25.0, 25.1], [32.0, 34.0]])
        self.assertEqual(len(fixture["frames"]), 401)
        n_fb = sum(1 for f in fixture["frames"] if f["path"] is None)
        self.assertEqual(n_fb, 46)
        self.assertEqual(sum(1 for f in fixture["frames"]
                             if dict(f["dbg"]).get("rhold") == "1"), 90)
        self.assertEqual(sum(1 for f in fixture["frames"]
                             if dict(f["dbg"]).get("rec") == "1"), 212)
        # params drift guard: the fixture carries the asdict block of the
        # generation-time defaults; every pinned field must still exist
        # with the same default.
        live = dataclasses.asdict(core.ControllerParams())
        for key, val in meta["params"].items():
            self.assertIn(key, live,
                           "ControllerParams lost field %s" % key)
            self.assertEqual(live[key], val,
                             "ControllerParams default drifted: %s" % key)
        # The off-probe controller: the CONSTRUCTOR DEFAULT (the kwarg is
        # never passed -- this IS the default-OFF path).
        ctrl = core.ControllerCore(core.LidarMount(), core.ControllerParams())
        pose = np.zeros(3)
        gaps = [tuple(g) for g in meta["gap"]]
        for i, fr in enumerate(fixture["frames"]):
            t = fr["t"]
            self.assertAlmostEqual(t, round(i * meta["dt"], 10), delta=1e-9,
                                    msg="frame %d: t moved" % i)
            empty = any(a <= t < b for a, b in gaps)
            cloud = np.empty((0, 3)) if empty else WALL
            v, w = ctrl.process(sensor(cloud), t, pose=pose,
                                 path_distance=meta["path_distance"])
            self.assertEqual(repr(v), fr["v"], "frame %d: v differs" % i)
            self.assertEqual(repr(w), fr["w"], "frame %d: w differs" % i)
            self.assertEqual(
                [[k, repr(x)] for k, x in ctrl.last_debug.items()],
                fr["dbg"], "frame %d: last_debug differs" % i)
            p = ctrl.last_behavior_path
            self.assertEqual(
                p if p is None else list(p), fr["path"],
                "frame %d: behavior path differs" % i)
            # OFF: the anchor (if the state exists at all) must never
            # have been written.
            self.assertIsNone(getattr(ctrl, "_ncf_prev_t", None),
                               "OFF: the anchor must never be written")


# ---------------------------------------------------------------------------
# T2: freeze mechanics (unit level)
# ---------------------------------------------------------------------------

class T2FreezeMechanicsTests(unittest.TestCase):
    """OFF: the anchor is never written and no timer shifts on an empty
    frame.  ON: each frozen timer shifts by the exact per-frame gap, the
    sheep wait timers are deliberately unfrozen, and a first frame
    (anchor None) shifts nothing."""

    FROZEN = ("_zero_since", "_recovery_until", "_recovery_hold_until",
              "_escape_until", "_seg_rowok_last_t", "_seg_reverse_until",
              "_seg_reacquire_until", "_seg_halt_since",
              "_recovery_cooldown_until")

    def _sentinels(self, ctrl):
        vals = {name: 100.0 + i for i, name in enumerate(self.FROZEN)}
        for name in self.FROZEN:
            setattr(ctrl, name, vals[name])
        ctrl._sheep_wait_start = 109.0  # must NOT be shifted
        return vals

    def test_off_anchor_never_written(self):
        ctrl = _make_core(False)
        ctrl.process(sensor(WALL), 0.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        # The anchor (if the state exists at all) must never be written
        # with the switch OFF.
        self.assertIsNone(getattr(ctrl, "_ncf_prev_t", None),
                          "OFF: a valid frame must not write the anchor")
        ctrl.process(np.empty((0, 3)), 0.5, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        self.assertIsNone(getattr(ctrl, "_ncf_prev_t", None),
                          "OFF: an empty frame must not write the anchor")

    def test_off_timers_unshifted_on_empty_frame(self):
        ctrl = _make_core(False)
        ctrl.process(sensor(WALL), 0.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        vals = self._sentinels(ctrl)
        # A 5 s "dropout" (empty frame at 5.0) must not move any timer.
        ctrl.process(np.empty((0, 3)), 5.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        for name, want in vals.items():
            self.assertAlmostEqual(getattr(ctrl, name), want, delta=1e-12,
                                   msg="OFF: %s shifted on an empty frame"
                                       % name)
        self.assertAlmostEqual(ctrl._sheep_wait_start, 109.0, delta=1e-12)

    def test_on_shift_arithmetic_exact(self):
        ctrl = _make_core(True)
        ctrl.process(sensor(WALL), 0.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        self.assertAlmostEqual(ctrl._ncf_prev_t, 0.0, delta=1e-12)
        vals = self._sentinels(ctrl)
        # Three dropout frames: gaps 1.0, 0.5, 1.2 (total 2.7).
        for t in (1.0, 1.5, 2.7):
            ctrl.process(np.empty((0, 3)), t, pose=_ZERO_POSE,
                          path_distance=_PATH_DISTANCE)
            self.assertAlmostEqual(ctrl._ncf_prev_t, t, delta=1e-12)
        for name, base in vals.items():
            self.assertAlmostEqual(getattr(ctrl, name), base + 2.7,
                                   delta=1e-12,
                                   msg="ON: %s not shifted by the total "
                                       "gap (2.7)" % name)
        # The sheep wait timers are deliberately NOT frozen (courtesy
        # layer, fail-open).
        self.assertAlmostEqual(ctrl._sheep_wait_start, 109.0, delta=1e-12,
                               msg="the sheep wait timers must stay "
                                   "unfrozen")

    def test_on_first_frame_gap_zero_no_shift(self):
        ctrl = _make_core(True)
        vals = self._sentinels(ctrl)
        # First frame is a dropout: the anchor is None -> gap 0 -> no
        # shift; the anchor is set to the frame time.
        ctrl.process(np.empty((0, 3)), 3.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        self.assertAlmostEqual(ctrl._ncf_prev_t, 3.0, delta=1e-12)
        for name, want in vals.items():
            self.assertAlmostEqual(getattr(ctrl, name), want, delta=1e-12,
                                   msg="first frame must not shift %s"
                                       % name)


# ---------------------------------------------------------------------------
# T3: params gate
# ---------------------------------------------------------------------------

class T3ParamsGateTests(unittest.TestCase):
    """The switch is a constructor kwarg (default False), NOT a
    ControllerParams field (the pinned 91-field asdict block)."""

    def test_not_a_params_field(self):
        names = [f.name for f in dataclasses.fields(core.ControllerParams)]
        self.assertNotIn("no_cloud_freeze_enable", names)
        self.assertEqual(len(names), 91)

    def test_constructor_kwarg_default_off(self):
        sig = inspect.signature(core.ControllerCore.__init__)
        self.assertIn("no_cloud_freeze_enable", sig.parameters)
        self.assertIs(sig.parameters["no_cloud_freeze_enable"].default,
                       False)


# ---------------------------------------------------------------------------
# T4: fallback dict
# ---------------------------------------------------------------------------

class T4FallbackDictTests(unittest.TestCase):
    """guard ON + freeze ON: the fresh fallback dict carries the ON-only
    ``ncf`` marker (appended after ``sd``) and the frozen rowok evidence;
    guard ON + freeze OFF: the baseline dict (rowok 0, no marker); guard
    OFF: the stale previous dict, no ``cb``."""

    KEY_ORDER = ("n", "g", "gs", "k", "free", "v", "w", "lgs", "rowok",
                 "cb", "lost", "ret", "sd", "ncf")

    def _empty_frame(self, ctrl, t=0.5):
        ctrl.process(np.empty((0, 3)), t, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        return ctrl.last_debug

    def test_guard_on_freeze_on_key_order_and_marker(self):
        ctrl = _make_core(True, guard=True)
        ctrl._seg_rowok = 1  # the frozen last-valid evidence
        d = self._empty_frame(ctrl)
        self.assertEqual(list(d.keys()), list(self.KEY_ORDER),
                         "ncf must be appended after sd, in order")
        self.assertEqual(d["ncf"], 1)
        self.assertEqual(d["rowok"], 1,
                         "freeze ON must report the frozen rowok evidence")
        self.assertEqual(d["cb"], 1)
        self.assertEqual(d["sd"], 0)
        self.assertEqual(d["v"], 0.0)
        self.assertEqual(d["w"], 0.0)

    def test_guard_on_freeze_off_rowok_zero_no_marker(self):
        ctrl = _make_core(False, guard=True)
        ctrl._seg_rowok = 1
        d = self._empty_frame(ctrl)
        self.assertNotIn("ncf", d)
        self.assertEqual(list(d.keys())[-4:], ["cb", "lost", "ret", "sd"])
        self.assertEqual(d["rowok"], 0,
                         "freeze OFF: exactly the baseline hardcoded 0")
        self.assertEqual(d["cb"], 1)
        self.assertEqual(d["sd"], 0)

    def test_guard_off_stale_dict_no_cb(self):
        ctrl = _make_core(False, guard=False)
        ctrl.process(sensor(WALL), 0.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        d_valid = dict(ctrl.last_debug)
        ctrl.process(np.empty((0, 3)), 0.5, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        d = ctrl.last_debug
        self.assertEqual(d, d_valid,
                         "guard OFF: the fallback keeps the stale dict")
        self.assertNotIn("cb", d)
        self.assertNotIn("ncf", d)


# ---------------------------------------------------------------------------
# T5: no recovery on a dropout (the false-trigger contract)
# ---------------------------------------------------------------------------

class T5NoRecoveryOnDropoutTests(unittest.TestCase):
    """Wall scene, 5 s dropout (8.5, 13.5) INSIDE the 9 s hold.  OFF:
    the wall-clock hold deadline expires inside the dropout and the
    first frame after it false-triggers the reverse.  ON: the frozen
    deadline survives; the run stays HOLD at the first frame after the
    dropout and collects exactly the control run's rhold frames."""

    GAPS = ((8.5, 13.5),)

    def _run(self, freeze, gaps=GAPS):
        rows, _ctrl = _scene_run(WALL, gaps, 20.0, freeze, guard=True)
        return rows

    def _first_reverses(self, rows, n=3):
        return [(t, beh) for (t, _v, _w, beh, *_r) in rows
                if beh is not None and beh[0] == "REVERSE"][:n]

    def _rhold_frames(self, rows):
        return sum(1 for r in rows if r[4].get("rhold") == 1)

    def test_off_false_triggers_at_first_frame_after_dropout(self):
        rows = self._run(False)
        at_135 = next(r for r in rows if abs(r[0] - 13.5) < 1e-9)
        self.assertEqual(at_135[3], ("REVERSE", "reverse_start_holdend"),
                         "OFF: the hold deadline expired in the dropout")
        self.assertEqual(at_135[4].get("rec"), 1)
        self.assertEqual(self._first_reverses(rows),
                         [(13.5, ("REVERSE", "reverse_start_holdend")),
                          (13.6, ("REVERSE", "reverse_run")),
                          (13.7, ("REVERSE", "reverse_run"))])
        self.assertEqual(self._rhold_frames(rows), 75,
                         "OFF: 15 rhold frames burned through the dropout")

    def test_on_stays_in_hold_and_matches_control(self):
        rows = self._run(True)
        at_135 = next(r for r in rows if abs(r[0] - 13.5) < 1e-9)
        self.assertEqual(at_135[3], ("HOLD", "hold"),
                         "ON: the frozen deadline survives the dropout")
        self.assertEqual(at_135[4].get("rec"), 0)
        self.assertEqual(at_135[4].get("rhold"), 1)
        self.assertEqual(self._first_reverses(rows),
                         [(15.0, ("REVERSE", "reverse_start_holdend")),
                          (15.1, ("REVERSE", "reverse_run")),
                          (15.2, ("REVERSE", "reverse_run"))])
        self.assertEqual(self._rhold_frames(rows), 90,
                         "ON: the hold gets its full 9 s of valid frames")
        control = self._run(False, gaps=())
        self.assertEqual(self._rhold_frames(control), 90)
        self.assertEqual(self._rhold_frames(rows),
                         self._rhold_frames(control),
                         "ON must collect the control run's rhold frames")


# ---------------------------------------------------------------------------
# T6: stuck clock (hold_start times across gaps)
# ---------------------------------------------------------------------------

class T6StuckClockTests(unittest.TestCase):
    """The frozen stuck clock cannot age through a dropout: hold_start
    (the stuck confirmation) fires at the first valid frame whose
    _zero_since + stuck_time has elapsed -- OFF ages _zero_since on the
    wall clock (latch on the first frame after a long dropout), ON does
    not (latch shifted by the frozen gap)."""

    def _hold_start(self, rows):
        return [t for (t, _v, _w, beh, *_r) in rows
                if beh == ("HOLD", "hold_start")]

    def test_no_gap_hold_start_1_0_both(self):
        for freeze in (False, True):
            rows, _c = _scene_run(WALL, (), 20.0, freeze, guard=True)
            self.assertEqual(self._hold_start(rows), [1.0])
            self.assertEqual(sum(1 for r in rows
                                  if r[4].get("rhold") == 1), 90)

    def test_short_gap_hold_start_off_1_0_on_1_3(self):
        off = self._hold_start(_scene_run(WALL, ((0.5, 0.8),), 20.0,
                                           False, guard=True)[0])
        on = self._hold_start(_scene_run(WALL, ((0.5, 0.8),), 20.0,
                                         True, guard=True)[0])
        self.assertEqual(off, [1.0])
        self.assertEqual(on, [1.3], "ON: the 0.3 s dropout shifts the latch")

    def test_long_gap_hold_start_off_5_5_on_6_0(self):
        off = self._hold_start(_scene_run(WALL, ((0.5, 5.5),), 20.0,
                                           False, guard=True)[0])
        on = self._hold_start(_scene_run(WALL, ((0.5, 5.5),), 20.0,
                                         True, guard=True)[0])
        # OFF: the wall-clock stuck deadline (1.0) expires inside the
        # dropout -> the hold latches on the first valid frame after it.
        self.assertEqual(off, [5.5])
        # ON: _zero_since is shifted by the 5.0 s gap -> deadline 6.0.
        self.assertEqual(on, [6.0])


# ---------------------------------------------------------------------------
# T7: rowok time across a dropout
# ---------------------------------------------------------------------------

class T7RowokFreezeTests(unittest.TestCase):
    """Rowok scene (rowok=1 on every valid frame), dropout (2.9, 7.9).
    The rowok-present accumulator must not count the dropout: OFF
    latches start-done at 7.9 with rowok_time 7.9 (the gap counted as
    rowok evidence -- the bug); ON latches at 8.0 with 3.0.  The frozen
    fallback frames report rowok=1 (ON) vs the baseline 0 (OFF)."""

    GAPS = ((2.9, 7.9),)

    def _run(self, freeze):
        rows, _ctrl = _scene_run(ROWS, self.GAPS, 10.0, freeze, guard=True)
        return rows

    def _valid(self, rows):
        return [r for r in rows
                if not any(a <= r[0] < b for a, b in self.GAPS)]

    def _fallback(self, rows):
        return [r for r in rows
                if any(a <= r[0] < b for a, b in self.GAPS)]

    def _rowok_all_valid(self, rows):
        return all(r[4].get("rowok") == 1 for r in self._valid(rows))

    def _latch(self, rows):
        for r in rows:
            if r[5] == 1:
                return r[0], r[6]
        return None, None

    def test_rowok_present_on_all_valid_frames_both(self):
        for freeze in (False, True):
            rows = self._run(freeze)
            self.assertEqual(len(self._valid(rows)), 51)
            self.assertTrue(self._rowok_all_valid(rows))

    def test_off_gap_counts_as_rowok_evidence(self):
        rows = self._run(False)
        t, rt = self._latch(rows)
        self.assertAlmostEqual(t, 7.9, delta=1e-9,
                                msg="OFF: latch at the first frame after "
                                    "the gap (the gap counted as rowok "
                                    "time)")
        self.assertAlmostEqual(rt, 7.9, delta=1e-9)
        first_sd = next(r[0] for r in rows
                        if not any(a <= r[0] < b for a, b in self.GAPS)
                        and r[4].get("sd") == 1)
        self.assertAlmostEqual(first_sd, 8.0, delta=1e-9)
        fb = self._fallback(rows)
        self.assertEqual(len(fb), 50)
        for r in fb:
            self.assertEqual(r[4].get("rowok"), 0)
            self.assertNotIn("ncf", r[4])
            self.assertEqual(r[4].get("cb"), 1)

    def test_on_gap_not_counted_frozen_evidence_reported(self):
        rows = self._run(True)
        t, rt = self._latch(rows)
        self.assertAlmostEqual(t, 8.0, delta=1e-9,
                              msg="ON: the dropout is not rowok evidence")
        self.assertAlmostEqual(rt, 3.0, delta=1e-9,
                               msg="ON: rowok_time = 2.8 (pre-gap) + 0.2 "
                                   "(7.9, 8.0) -- the 5.0 s gap is excluded")
        first_sd = next(r[0] for r in rows
                        if not any(a <= r[0] < b for a, b in self.GAPS)
                        and r[4].get("sd") == 1)
        self.assertAlmostEqual(first_sd, 8.1, delta=1e-9)
        fb = self._fallback(rows)
        self.assertEqual(len(fb), 50)
        for r in fb:
            self.assertEqual(r[4].get("rowok"), 1,
                             "ON: the frozen fallback reports the "
                             "frozen rowok evidence")
            self.assertEqual(r[4].get("ncf"), 1)
            self.assertEqual(r[4].get("cb"), 1)


# ---------------------------------------------------------------------------
# T8: eleven-fixture replay (OFF bit-identity + ON signature)
# ---------------------------------------------------------------------------

class T8FixtureReplayTests(unittest.TestCase):
    """OFF (released config, freeze default): all 11 fixtures are
    bit-identical to the pinned baseline.  ON: the 10 no-dropout
    fixtures stay bit-identical to OFF (and carry no ncf anywhere); the
    one fixture with 13 genuine NO_CLOUD frames (all at its window tail)
    keeps its OFF pin and shows the ON signature on exactly those 13
    cb==1 frames."""

    def _skip_if_missing(self, label):
        try:
            load_fixture(label)
        except FileNotFoundError as exc:
            self.skipTest(str(exc))

    def _window_check(self, label, recs):
        window, n_frames, _hash = OFF_SIG[label]
        self.assertEqual(len(recs), n_frames,
                         "%s: replayed frame count moved" % label)
        self.assertAlmostEqual(recs[0]["t"], window[0], delta=1e-9)
        self.assertAlmostEqual(recs[-1]["t"], window[1], delta=1e-9)

    def _off_contract(self, label, recs):
        self._window_check(label, recs)
        window, n_frames, want = OFF_SIG[label]
        got = _stream_hash(recs)
        self.assertEqual(
            got, want,
            "%s: OFF (default) stream is not bit-identical to the "
            "pre-change baseline (first frame t=%.3f)"
            % (label, recs[0]["t"]))

    def _on_identity_contract(self, label, recs):
        """ON, no dropout present: bit-identical to the pinned baseline,
        no ncf marker anywhere."""
        self._window_check(label, recs)
        self.assertEqual(_stream_hash(recs), OFF_SIG[label][2],
                         "%s: ON with no dropout must stay bit-identical "
                         "to the baseline" % label)
        for r in recs:
            self.assertNotIn("ncf", r["dbg"],
                              "%s: a dropout-free replay must carry no "
                              "ncf marker (t=%.3f)" % (label, r["t"]))

    @staticmethod
    def _make_off(label):
        def test(self):
            self._skip_if_missing(label)
            recs = replay(label, False)
            self._off_contract(label, recs)
            n_cb = sum(1 for r in recs if r["dbg"].get("cb") == 1)
            want_cb = 13 if label == NOCLOUD_FIXTURE else 0
            self.assertEqual(n_cb, want_cb,
                             "%s: cb==1 frame count moved" % label)
        return test

    @staticmethod
    def _make_on(label):
        def test(self):
            self._skip_if_missing(label)
            recs = replay(label, True)
            if label == NOCLOUD_FIXTURE:
                self._on_nocloud_contract(label, recs)
            else:
                self._on_identity_contract(label, recs)
        return test

    def _on_nocloud_contract(self, label, recs):
        # The dropout ends WITH the fixture (window tail): no post-gap
        # valid frame exists, so the ON stream stays bit-identical to the
        # OFF baseline...
        self._window_check(label, recs)
        self.assertEqual(_stream_hash(recs), OFF_SIG[label][2],
                        "%s: ON stream must stay bit-identical (the "
                        "dropout ends with the window)" % label)
        # ...and the ON signature is the marker + frozen evidence on
        # exactly the 13 cb==1 fallback frames.
        marked = [r for r in recs if r["dbg"].get("ncf") == 1]
        self.assertEqual([round(r["t"], 3) for r in marked],
                         list(NOCLOUD_FRAME_T),
                         "%s: the ncf marker must land on exactly the 13 "
                         "NO_CLOUD frames" % label)
        for r in marked:
            self.assertEqual(r["dbg"].get("cb"), 1)
            self.assertEqual(r["dbg"].get("rowok"), 0,
                               "the frozen rowok evidence at the window "
                               "tail is 0 (stall context)")
        n_cb = sum(1 for r in recs if r["dbg"].get("cb") == 1)
        self.assertEqual(n_cb, 13)
        # The OFF replay of the same fixture must not carry the marker.
        off = replay(label, False)
        for r in off:
            self.assertNotIn("ncf", r["dbg"])


for _label in OFF_SIG:
    setattr(T8FixtureReplayTests,
            "test_off_%s" % _label, T8FixtureReplayTests._make_off(_label))
    setattr(T8FixtureReplayTests,
            "test_on_%s" % _label, T8FixtureReplayTests._make_on(_label))


# ---------------------------------------------------------------------------
# T9: dropout injection (fr_outageA_10, outage 87.0..92.0)
# ---------------------------------------------------------------------------

class T9DropoutInjectionTests(unittest.TestCase):
    """A 5 s outage injected into fr_outageA_10 (87.0 <= t < 92.0):

    * pre-gap (t < 87.0): the ON and OFF streams (t, v, w, path, dbg)
      are identical -- the guard is inert before the first dropout;
    * the 47 gap frames: cb==1 (ncf==1 ON-only), path None, v=w=0;
    * first frame after the outage (92.056): OFF reverse-triggers
      (REVERSE/reverse_start_holdend, rec==1 -- the false trigger: the
      hold deadline expired inside the dropout), ON stays HOLD/hold
      (rec==0, rhold==1);
    * ON reverses only at the frozen deadline (93.512, within the
      93.456..93.9 band);
    * post-gap streams differ (full-stream hashes pinned)."""

    def setUp(self):
        try:
            load_fixture(T9_FIXTURE)
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))
        self.off = replay(T9_FIXTURE, False, gap=T9_GAP)
        self.on = replay(T9_FIXTURE, True, gap=T9_GAP)

    def test_window(self):
        window, n_frames, _hash = OFF_SIG[T9_FIXTURE]
        for recs in (self.off, self.on):
            self.assertEqual(len(recs), n_frames)
            self.assertAlmostEqual(recs[0]["t"], window[0], delta=1e-9)
            self.assertAlmostEqual(recs[-1]["t"], window[1], delta=1e-9)

    def test_pre_gap_streams_identical(self):
        self.assertEqual(len(self.off), len(self.on))
        for a, b in zip(self.off, self.on):
            if a["t"] < T9_GAP[0]:
                self.assertEqual(a["t"], b["t"])
                self.assertEqual(a["v"], b["v"])
                self.assertEqual(a["w"], b["w"])
                self.assertEqual(_beh_str(a["beh"]), _beh_str(b["beh"]))
                self.assertEqual(a["dist"], b["dist"])
                self.assertEqual(a["dbg"], b["dbg"],
                                 "pre-gap dbg must be identical (t=%.3f)"
                                 % a["t"])

    def test_last_frame_before_gap_is_hold_start(self):
        pre = [r for r in self.off if r["t"] < T9_GAP[0]]
        last = pre[-1]
        self.assertAlmostEqual(last["t"], T9_LAST_PRE_GAP_T, delta=1e-9)
        self.assertEqual(_beh_str(last["beh"]), "HOLD/hold_start")

    def test_gap_frames(self):
        for recs, want_ncf in ((self.off, False), (self.on, True)):
            gap = [r for r in recs
                   if T9_GAP[0] <= r["t"] < T9_GAP[1]]
            self.assertEqual(len(gap), T9_N_GAP_FRAMES)
            for r in gap:
                self.assertIsNone(r["beh"],
                                  "a dropout frame must clear the path")
                self.assertEqual(r["v"], 0.0)
                self.assertEqual(r["w"], 0.0)
                self.assertEqual(r["dbg"].get("cb"), 1)
                if want_ncf:
                    self.assertEqual(r["dbg"].get("ncf"), 1)
                else:
                    self.assertNotIn("ncf", r["dbg"])

    def test_first_frame_after_gap(self):
        def first_post(recs):
            return next(r for r in recs if r["t"] >= T9_GAP[1])
        a, b = first_post(self.off), first_post(self.on)
        self.assertAlmostEqual(a["t"], T9_FIRST_POST_GAP_T, delta=1e-9)
        self.assertAlmostEqual(b["t"], T9_FIRST_POST_GAP_T, delta=1e-9)
        self.assertEqual(_beh_str(a["beh"]),
                         "REVERSE/reverse_start_holdend",
                         "OFF: the false trigger at the first frame after "
                         "the dropout")
        self.assertEqual(a["dbg"].get("rec"), 1)
        self.assertEqual(_beh_str(b["beh"]), "HOLD/hold",
                         "ON: the frozen deadline survives the dropout")
        self.assertEqual(b["dbg"].get("rec"), 0)
        self.assertEqual(b["dbg"].get("rhold"), 1)

    def test_on_first_reverse_at_frozen_deadline(self):
        revs = [(r["t"], _beh_str(r["beh"])) for r in self.on
                if r["beh"] is not None and r["beh"][0] == "REVERSE"]
        self.assertGreaterEqual(len(revs), 2)
        t0, name = revs[0]
        self.assertAlmostEqual(t0, T9_ON_FIRST_REVERSE_T, delta=1e-9)
        self.assertEqual(name, "REVERSE/reverse_start_holdend")
        self.assertTrue(93.456 <= t0 <= 93.9)
        off_revs = [(r["t"], _beh_str(r["beh"])) for r in self.off
                    if r["beh"] is not None and r["beh"][0] == "REVERSE"]
        self.assertAlmostEqual(off_revs[0][0], T9_FIRST_POST_GAP_T,
                               delta=1e-9,
                               msg="OFF reverse-triggers at the first "
                                   "frame after the dropout")

    def test_post_gap_streams_differ_hashes_pinned(self):
        self.assertNotEqual(_stream_hash(self.off), _stream_hash(self.on))
        self.assertEqual(_stream_hash(self.off), T9_OFF_STREAM_HASH)
        self.assertEqual(_stream_hash(self.on), T9_ON_STREAM_HASH)
        # And both differ from the uninjected baseline pin.
        self.assertNotEqual(T9_OFF_STREAM_HASH, OFF_SIG[T9_FIXTURE][2])


# ---------------------------------------------------------------------------
# T10: reset() clears the anchor
# ---------------------------------------------------------------------------

class T10ResetTests(unittest.TestCase):
    """The anchor is per-run state: reset() clears it, so a post-reset
    dropout starts clean (first-frame gap 0, no shift)."""

    def test_reset_clears_anchor(self):
        ctrl = _make_core(True)
        ctrl.process(sensor(WALL), 0.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        self.assertAlmostEqual(ctrl._ncf_prev_t, 0.0, delta=1e-12)
        ctrl.reset()
        self.assertIsNone(ctrl._ncf_prev_t,
                          "reset() must clear the anchor")
        # Post-reset dropout: first frame -> gap 0 -> no shift.
        ctrl._zero_since = 55.0
        ctrl.process(np.empty((0, 3)), 5.0, pose=_ZERO_POSE,
                     path_distance=_PATH_DISTANCE)
        self.assertAlmostEqual(ctrl._ncf_prev_t, 5.0, delta=1e-12)
        self.assertAlmostEqual(ctrl._zero_since, 55.0, delta=1e-12,
                               msg="a post-reset first dropout must not "
                                   "shift timers")


if __name__ == "__main__":
    unittest.main(verbosity=2)
