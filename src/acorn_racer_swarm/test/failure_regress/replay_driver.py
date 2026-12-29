# Provenance: vendored from the swarm-failure-recorder worktree (HEAD
# 3bb3118), test/failure_regress/replay_driver.py, with exactly three
# minimal, documented changes (this return worktree carries no other diff
# to it):
#
#   (1) ``DEBUG_KEYS`` is extended with the return-to-track guard's per-frame
#       debug keys (``rt`` / ``rtd`` / ``rta`` -- written by the guard ON,
#       never OFF) plus the perception/gate fields the scene replay asserts
#       on (``rowok`` / ``sd`` / ``lost`` / ``ret`` / ``L`` / ``R``).  Missing
#       keys still come back as ``None`` (``dbg.get``), so the extension is
#       a no-op for cores that do not write them.
#
#   (2) ``replay_fixture`` / ``run_scenario`` accept an optional
#       ``core_kwargs`` dict forwarded verbatim to the ``ControllerCore``
#       constructor, so a caller can build the guard ON / OFF variants
#       (e.g. ``return_track_guard=core.ReturnTrackGuard()``) without
#       forking the driver.  The default (``None``) keeps the original
#       plain ``ControllerCore(mount, params)`` construction.
#
#   (3) ``DEBUG_KEYS`` additionally carries the wedge-return guard's
#       per-frame keys (``wr`` / ``wrd`` / ``wra`` / ``wrn`` -- written by
#       the guard ON, never OFF), appended directly after the return-guard
#       block above.  Same no-op semantics: ``dbg.get`` yields ``None`` for
#       keys the live core does not yet write, so existing replays and
#       assertions are unaffected until the guard lands.
#
#   (4) The replayed pose yaw is the RECORDED odom yaw (the third slot of
#       the capture's ``odom`` = (x, y, yaw), i.e. the same yaw the live
#       node feeds from the /odom quaternion).  The earlier IMU-quaternion
#       substitution is kept only as a fallback for captures without a
#       finite recorded yaw.  Rationale: a constant IMU-vs-odom offset is
#       harmless for the orbit detector's yaw increments, but NOT for the
#       wedge guard's absolute-heading alignment gate (the rear half-plane
#       test on the own-odometry trace): under wheel slip in a wedge the
#       IMU heading and the odom-frame heading diverge by ~90 degrees, so
#       the IMU substitution flips the alignment verdict.
#
# The live core is still imported from THIS worktree's ``scripts/`` (the
# return worktree), so the replay exercises the return-guard code that is
# about to ship.  See test/test_return_totalfail_scenes.py for the consumer.
"""Open-loop replay of failure fixtures through the LIVE worktree core.

Shared driver for ``test/failure_regress/test_failure_regress.py``.

A fixture (``test/tools/make_fixture.py`` output, ``fixture.npz`` v1
6-tuple + manifest) is a ~20 s window around a detected failure event.
To replay it with the controller's *real* state (ground plane, local
ground, path distance, recovery/escape history, sheep wait latches),
the driver replays the fixture's SOURCE CAPTURE from its first frame
up to the fixture window end -- exactly the frames the node saw -- and
records the per-frame DECISIONS (v, w, behaviour debug fields,
behaviour path) inside the fixture window.

This is open loop by design: the recorded clouds and odometry are fed
to a fresh ``core.ControllerCore`` and the assertions check decisions
(what command the controller issued, in which state), never end
positions.  The core is imported from the LIVE worktree
(``scripts/``), the same way ``test/characterization/
replay_reference_v2.py::_load_live_core`` does, so the regression
tests always exercise the code that is about to ship -- and are RED
while the bug under test is still present.

No ROS, no physics, no ground truth topics: the only "ground truth"
input is the fixture's ``gt_excerpt.json`` (event times from the
evaluator log), which the tests use to select assertion windows.

Threading: keep the single-threaded BLAS env of the characterization
suite (this replay is the expensive part).
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parent.parent          # src/acorn_racer_swarm
sys.path.insert(0, str(_HERE.parent / "tools"))
import rec_common  # noqa: E402

# Debug fields recorded per frame (subset of ControllerCore.last_debug).
# "stuck"/"lost_track" are NOT written by the live core yet -- that missing
# detector is exactly the gap the stall monitor test (T5) probes; they are
# listed so the replay captures them the moment a fix starts writing them.
DEBUG_KEYS = ("v", "w", "free", "shw", "shc", "shb", "esc", "rec",
              "rb", "rhold", "rc", "rn", "shsw", "stuck", "lost_track",
              # vendored extension (provenance header, change 1): the
              # return-guard keys (rt/rtd/rta) + the gate/perception fields
              # the total-fail scene replay asserts on.  dbg.get -> None
              # when the live core does not write a key (e.g. OFF has no rt).
              "rt", "rtd", "rta", "rowok", "sd", "lost", "ret", "L", "R",
              # vendored extension (provenance header, change 3): the
              # wedge-return guard's per-frame keys.  dbg.get -> None while
              # the guard is OFF or absent (the RED test state).
              "wr", "wrd", "wra", "wrn")


def fixture_root(override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    return Path(os.environ.get("ACORN_FIXTURES_DIR")
                or (Path.home() / "acorn" / "fixtures"))


def load_fixture(label: str,
                 root: str | None = None) -> tuple[Path, dict]:
    """Fixture dir + manifest (raises FileNotFoundError if missing)."""
    fix_dir = fixture_root(root) / label
    man_path = fix_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            "fixture %r not found under %s (it is stored outside git; "
            "create it with test/tools/make_fixture.py)" % (label,
                                                             fix_dir))
    return fix_dir, json.loads(man_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Live core import (mirrors test/characterization/replay_reference_v2.py)
# ---------------------------------------------------------------------------

_LIVE_PKG_NAME = "acorn_fr_live_pkg"


def load_live_core():
    """Import the LIVE package core under a synthetic package name.

    ``core.py`` does ``from . import behavior``; importing it through a
    real package binding (``__path__`` = scripts/) resolves that
    relative import to ``scripts/behavior.py`` exactly as the install
    layout does.
    """
    if _LIVE_PKG_NAME in sys.modules:
        return importlib.import_module(_LIVE_PKG_NAME + ".core")
    pkg = types.ModuleType(_LIVE_PKG_NAME)
    pkg.__path__ = [str(_PKG / "scripts")]
    sys.modules[_LIVE_PKG_NAME] = pkg
    return importlib.import_module(_LIVE_PKG_NAME + ".core")


def extract_live_config(core) -> tuple:
    """ControllerParams / LidarMount from the LIVE ``scripts/racer.py``
    (AST over the ``declare_parameter`` defaults, same as the
    characterization harness)."""
    tree = ast.parse((_PKG / "scripts" / "racer.py").read_text())
    mount_kw = params_kw = None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)):
            continue
        tgt = node.targets[0].attr
        kind = node.value.func.attr
        if tgt == "mount" and kind == "LidarMount":
            mount_kw = _declare_defaults(node.value, "LidarMount")
        elif tgt == "params" and kind == "ControllerParams":
            params_kw = _declare_defaults(node.value, "ControllerParams")
    if not mount_kw or not params_kw:
        raise ValueError("could not extract declare_parameter defaults "
                         "from the live scripts/racer.py")
    return core.LidarMount(**mount_kw), core.ControllerParams(**params_kw)


def _declare_defaults(call: ast.Call, class_name: str) -> dict:
    """Map keyword -> literal default for the SwarmRacer pattern

    ``kw=float|int|bool(self.declare_parameter("kw", LIT).value)``
    (strict; mirrors test/characterization/replay_reference.py)."""
    out: dict = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("positional argument in %s" % class_name)
        val = kw.value
        if not (isinstance(val, ast.Call)
                and isinstance(val.func, ast.Name)
                and val.func.id in ("float", "int", "bool")
                and len(val.args) == 1):
            raise ValueError("non declare_parameter default for %r in %s"
                              % (kw.arg, class_name))
        inner = val.args[0]
        dp = getattr(inner, "value", None)
        if not (isinstance(inner, ast.Attribute) and inner.attr == "value"
                and isinstance(dp, ast.Call)
                and isinstance(dp.func, ast.Attribute)
                and dp.func.attr == "declare_parameter"
                and len(dp.args) == 2):
            raise ValueError("unexpected default expression for %r in %s"
                              % (kw.arg, class_name))
        out[kw.arg] = ast.literal_eval(dp.args[1])
    return out


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------

def replay_fixture(label: str,
                   root: str | None = None,
                   core_kwargs: dict | None = None) -> tuple[list[dict], dict]:
    """Replay the fixture's source capture up to the window end.

    ``core_kwargs`` (vendored extension, provenance header change 2) is
    forwarded verbatim to the ``ControllerCore`` constructor (e.g.
    ``{"return_track_guard": core.ReturnTrackGuard()}``); ``None`` keeps the
    original plain construction.

    Returns ``(records, meta)``; ``records`` holds one entry per frame
    inside the fixture window::

        {"t":, "v":, "w":, "odom": (x, y), "dbg": {DEBUG_KEYS}, "path":,
         "beh":}

    where ``beh`` is ``last_behavior_path`` and ``dbg`` the per-frame
    behaviour/planner debug fields.  ``meta`` carries the window bounds,
    path distance at the window start (sanity) and the source provenance.
    """
    fix_dir, man = load_fixture(label, root)
    src = Path(man["source"]["path"])
    kind = man["source"].get("kind", "capture")
    if kind == "recording":
        # source is a record_topics.py recording dir (segments + manifest)
        if not src.is_dir():
            raise FileNotFoundError("recording dir missing: %s" % src)
        rec_manifest = rec_common.read_run_manifest(src)
        segs = rec_manifest.get("storage", {}).get("segments", [])
        if not segs:
            raise ValueError("no segments in recording %s" % src)
        frames_full: list[dict] = []
        for seg in segs:
            seg_frames, _m, _x = rec_common.load_capture(src / seg["file"])
            frames_full.extend(seg_frames)
        frames_full.sort(key=lambda fr: float(fr["t"]))
        # the segments stay external; the run manifest is the integrity
        # anchor (recorded by make_fixture.py as manifest_sha256)
        man_sha = man["source"].get("manifest_sha256")
        if man_sha:
            import hashlib
            h = hashlib.sha256()
            h.update((src / "manifest.json").read_bytes())
            if h.hexdigest() != man_sha:
                raise ValueError("recording manifest SHA-256 mismatch for "
                                 "%s" % label)
    else:
        if not src.is_file():
            raise FileNotFoundError("source capture missing: %s" % src)
        sha = man["source"].get("sha256")
        if sha:
            import hashlib
            h = hashlib.sha256()
            with open(src, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            if h.hexdigest() != sha:
                raise ValueError("source capture SHA-256 mismatch for %s"
                                 % label)
        frames_full = rec_common.load_capture(src)[0]

    frames_fix = rec_common.load_capture(fix_dir / "fixture.npz")[0]
    t0_fix = float(frames_fix[0]["t"])
    t1_fix = float(frames_fix[-1]["t"])

    if not (float(frames_full[0]["t"]) <= t0_fix
            and float(frames_full[-1]["t"]) >= t1_fix):
        raise ValueError(
            "fixture window [%g, %g] outside source capture span [%g, %g]"
            % (t0_fix, t1_fix, frames_full[0]["t"],
               frames_full[-1]["t"]))

    core = load_live_core()
    mount, params = extract_live_config(core)
    ctrl = core.ControllerCore(mount, params, **(core_kwargs or {}))

    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    records: list[dict] = []
    path_at_t0: float | None = None
    n_replayed = 0
    for fr in frames_full:
        t = float(fr["t"])
        if t > t1_fix:
            break
        odom = fr["odom"]
        # The live node feeds core.process() pose=[x, y, YAW] with YAW from
        # the odom quaternion.  The capture stores that odom yaw in the
        # third slot of ``odom`` = (x, y, yaw) (vendored extension,
        # provenance header change 4): feed it verbatim.  Only captures
        # without a finite recorded yaw fall back to the IMU orientation
        # quaternion (v1 legacy captures with yaw == 0 stay 0).
        yaw = 0.0
        if len(odom) >= 3 and math.isfinite(float(odom[2])):
            yaw = float(odom[2])
        else:
            imu = fr.get("imu")
            if imu is not None and np.isfinite(np.asarray(imu)).all():
                qw, qx, qy, qz = (float(imu[0]), float(imu[1]),
                                  float(imu[2]), float(imu[3]))
                yaw = math.atan2(2.0 * (qw * qz + qx * qy),
                                 1.0 - 2.0 * (qy * qy + qz * qz))
        if np.isfinite(odom).all():
            if last_odom is not None:
                step = math.hypot(float(odom[0]) - last_odom[0],
                                  float(odom[1]) - last_odom[1])
                if step < 1.0:
                    path_distance += step   # the node's literal rule
            last_odom = (float(odom[0]), float(odom[1]))
            pose = np.asarray([odom[0], odom[1], yaw], dtype=np.float64)
        v, w = ctrl.process(fr["xyz"], t, pose=pose,
                            path_distance=path_distance)
        n_replayed += 1
        if path_at_t0 is None and t >= t0_fix:
            path_at_t0 = path_distance
        if t >= t0_fix:
            dbg = ctrl.last_debug
            records.append({
                "t": t, "v": float(v), "w": float(w),
                "odom": (float(pose[0]), float(pose[1])),
                "dbg": {k: dbg.get(k) for k in DEBUG_KEYS},
                "path": path_distance,
                "beh": ctrl.last_behavior_path,
            })

    meta = {
        "label": label,
        "t0": t0_fix, "t1": t1_fix,
        "t_event_sim": man.get("t_event_sim"),
        "cause": man.get("cause", ""),
        "run": man.get("run", ""),
        "seed": man.get("seed"),
        "track_length": man.get("track_length"),
        "track_width": man.get("track_width"),
        "n_replayed": n_replayed,
        "path_at_t0": None if path_at_t0 is None else round(path_at_t0, 2),
        "pose_yaw_source": ("recorded_odom_yaw (third slot of the "
                            "capture's odom = (x, y, yaw), the /odom "
                            "quaternion yaw the live node feeds; IMU "
                            "quaternion only as fallback when the "
                            "recorded yaw is not finite; see provenance "
                            "header change 4)"
                            ),
        "source": str(src),
        "window_sim": man.get("window_sim"),
    }
    return records, meta


def run_scenario(cloud: np.ndarray, n_frames: int, dt: float,
                 pose: tuple[float, float, float] | None = None,
                 path_distance: float = 50.0,
                 core_kwargs: dict | None = None) -> list[dict]:
    """Feed one static robot-frame cloud repeatedly (open loop).

    ``core_kwargs`` is forwarded verbatim to the ``ControllerCore``
    constructor (vendored extension, provenance header change 2).

    Models a wedged robot: the same sensor cloud and the same odometry
    pose every frame (the escape spin never physically succeeds).
    ``cloud`` is in the SENSOR frame (``process`` applies the mount
    transform).  Returns the per-frame records as in :func:`replay_fixture`
    (``t`` starts at 0).
    """
    pose = tuple(pose or (0.0, 0.0, 0.0))
    core = load_live_core()
    mount, params = extract_live_config(core)
    ctrl = core.ControllerCore(mount, params, **(core_kwargs or {}))
    p3 = np.asarray(pose, dtype=np.float64)
    records: list[dict] = []
    for i in range(n_frames):
        t = i * dt
        v, w = ctrl.process(cloud, t, pose=p3,
                            path_distance=path_distance)
        dbg = ctrl.last_debug
        records.append({
            "t": t, "v": float(v), "w": float(w),
            "dbg": {k: dbg.get(k) for k in DEBUG_KEYS},
            "path": path_distance,
            "beh": ctrl.last_behavior_path,
        })
    return records


def window_violation(records: list[dict], t_lo: float, t_hi: float,
                     v_max: float) -> tuple[list[dict], list[dict]]:
    """Frames in [t_lo, t_hi] and all records with v > v_max (any t)."""
    in_window = [r for r in records if t_lo <= r["t"] <= t_hi]
    viol = [r for r in records if r["v"] > v_max]
    return in_window, viol


def summarize(records: list[dict]) -> str:
    """One-line v-profile for logs."""
    if not records:
        return "no records"
    out = []
    step = max(1, len(records) // 12)
    for r in records[::step]:
        out.append("%.1f:%.2f" % (r["t"], r["v"]))
    return " ".join(out)
