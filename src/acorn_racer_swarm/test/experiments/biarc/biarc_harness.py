#!/usr/bin/env python3
"""Shared harness for the bi-arc offline experiment (scratch, outside the
repo).  Loads the read-only v0.7 worktree scripts as a package and the
capture/1Hz-log data.  No repo modification, no Gazebo, no ROS.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

import biarc_core  # noqa: E402

WORKTREE = Path("e374a6"
               "swarm-sheep-v06-corr/src/acorn_racer_swarm")
REC = Path.home() / "acorn" / "results"
DIAG = (Path("christmas_2026"
            "osnabotics_hack_ws/src/acorn_racer_swarm/test/results/"
            "diag_terrain"))
OUT = Path("biarc_out")
OUT.mkdir(parents=True, exist_ok=True)

SCRIPTS = ("scripts/core.py", "scripts/behavior.py",
           "scripts/perception.py", "scripts/planner.py",
           "scripts/frame.py", "scripts/racer.py")

# rec_errors_1 01-09, rec_errors_extra1 01-03, rec_stall_targets2 01-04,
# rec_stall_targets3 01-02 (the 18-recording rankloop census cohort)
# plus oh_rec_v04 01-02 (v0.4-era, extra cohort, same schema v2).
RECORDINGS = ([("rec_errors_1", "%02d" % i) for i in range(1, 10)]
              + [("rec_errors_extra1", "%02d" % i) for i in range(1, 4)]
              + [("rec_stall_targets2", "%02d" % i) for i in range(1, 5)]
              + [("rec_stall_targets3", "%02d" % i) for i in range(1, 3)]
              + [("oh_rec_v04", "%02d" % i) for i in range(1, 3)])

CAPTURE_ORDER = ("clouds_900.npz", "clouds_1000.npz",
                 "clouds_run07.npz", "clouds_run11.npz")

# stop window: 0.3-1.5 s before the stop frame
STOP_WIN_BEFORE = 1.5
STOP_WIN_AFTER = 0.3

# fixed seed for the same-size non-stop subsample
SEED = 20261226


def key_of(rec, tag):
    if rec == "rec_errors_1":
        return "e1r%s" % tag
    if rec == "rec_errors_extra1":
        return "exr%s" % tag
    if rec == "oh_rec_v04":
        return "oh%s" % tag
    return "s%sr%s" % (rec[-1], tag)


def sha_scripts(pkg_root: Path) -> dict:
    return {rel: hashlib.sha256((pkg_root / rel).read_bytes()).hexdigest()[:16]
            for rel in dict.fromkeys(SCRIPTS)}


def _declare_defaults(call, what):
    out = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("positional arg in %s" % what)
        val = kw.value
        if not (isinstance(val, ast.Call) and isinstance(val.func, ast.Name)
                and val.func.id in ("float", "int", "bool")
                and len(val.args) == 1):
            raise ValueError("bad default %r in %s" % (kw.arg, what))
        inner = val.args[0]
        dp = getattr(inner, "value", None)
        if not (isinstance(inner, ast.Attribute) and inner.attr == "value"
                and isinstance(dp, ast.Call)
                and isinstance(dp.func, ast.Attribute)
                and dp.func.attr == "declare_parameter"
                and len(dp.args) == 2):
            raise ValueError("bad param expr %r in %s" % (kw.arg, what))
        out[kw.arg] = ast.literal_eval(dp.args[1])
    return out


def extract_node_config(racer_text: str):
    """LidarMount/ControllerParams kwargs as the node declares them
    (AST, no ROS import) -- the same approach as the characterization
    harness and the census runner."""
    tree = ast.parse(racer_text)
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
        raise ValueError("param extraction failed")
    return mount_kw, params_kw


def load_variant(pkgname: str):
    """Import the worktree scripts dir as its own package (relative-first
    imports), return (core module, planner module, mount, params)."""
    pkg = types.ModuleType(pkgname)
    pkg.__path__ = [str(WORKTREE / "scripts")]
    sys.modules[pkgname] = pkg
    core = importlib.import_module(pkgname + ".core")
    planner_mod = importlib.import_module(pkgname + ".planner")
    mount_kw, params_kw = extract_node_config(
        (WORKTREE / "scripts" / "racer.py").read_text())
    mount = core.LidarMount(**mount_kw)
    params = core.ControllerParams(**params_kw)
    return core, planner_mod, mount, params


def make_controller(core, mount, params):
    """Node-exact construction (racer.py): guard on (default True),
    hold_short on, sheep_prereg off (default)."""
    return core.ControllerCore(
        mount, params,
        start_escape_guard=core.StartEscapeGuard(),
        hold_short_enable=True,
        sheep_prereg_enable=False)


def load_rec_frames(rec_name, run_id):
    base = REC / rec_name / "recordings" / ("rec-%s-%s" % (rec_name, run_id))
    man = json.loads((base / "manifest.json").read_text())
    segs = sorted(man["storage"]["segments"], key=lambda s: s["segment"])
    frames = []
    for s in segs:
        f, _m, _x = load_capture(base / s["file"])
        frames.extend(f)
    frames.sort(key=lambda fr: fr["t"])
    return frames, man


def load_capture(path):
    """Lazy-import the recorder's capture loader (v1/v2 compatible)."""
    global _CAP_LOADER
    if _CAP_LOADER is None:
        tools = Path("worktree"
                     "e374a6/swarm-failure-recorder/src/acorn_racer_swarm/"
                     "test/tools")
        sys.path.insert(0, str(tools))
        import rec_common  # noqa: E402
        _CAP_LOADER = rec_common.load_capture
    return _CAP_LOADER(path)


_CAP_LOADER = None


def path_prefix(frames):
    n = len(frames)
    out = np.zeros(n)
    d = 0.0
    px = py = None
    for i, fr in enumerate(frames):
        o = np.asarray(fr["odom"], dtype=float)
        if np.isfinite(o).all():
            if px is not None:
                step = float(np.hypot(o[0] - px, o[1] - py))
                if step < 1.0:
                    d += step
            px, py = float(o[0]), float(o[1])
        out[i] = d
    return out


def parse_1hz_log(log_path: Path):
    """cmd-line stream of one 1 Hz run log:
    [(t, v, w, rest)], t = absolute sim seconds (10-digit ROS stamp).
    Same regex as analysis/onset.py."""
    P = []
    for line in open(log_path, errors="ignore"):
        m = re.search(r"\[(\d{10}\.\d+)\].*cmd=\((-?[\d.]+), (-?[\d.]+)\)(.*)",
                       line)
        if m:
            P.append((float(m.group(1)), float(m.group(2)),
                      float(m.group(3)), m.group(4)))
    return P


def gfield(rest, key):
    m = re.search(r" " + key + r"=([^ ]+)", rest)
    return m.group(1) if m else None


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def detect_stops(P):
    """onset.py stop definition: v falls from >2 to |v|<0.05 with
    free<=0.75, no sheep hold (shw=1), L/R present on the stop frame.
    Returns [(t_stop, k_at_last_full_speed, free_stop, lat_off), ...] with
    lat_off = (L-R)/2 * (1 if k>0 else -1)  (>0 outside of the curve)."""
    stops = []
    for a, b in zip(P, P[1:]):
        fr = fnum(gfield(b[3], "free"))
        L, R = fnum(gfield(b[3], "L")), fnum(gfield(b[3], "R"))
        if (a[1] > 2 and abs(b[1]) < 0.05 and fr is not None
                and fr <= 0.75 and " shw=1" not in b[3]
                and None not in (L, R)):
            k = a[2] / a[1]
            lat = (L - R) / 2 * (1 if k > 0 else -1)
            stops.append((b[0], k, fr, lat))
    return stops


def seg_intervals(frames):
    """Coverage intervals (t0,t1) per segment, gaps excluded (the frame
    list is already gap-free within a segment; use per-frame continuity
    with a 1.0 s max-gap rule instead of trusting chunk boundaries)."""
    if not frames:
        return []
    out = []
    t0 = float(frames[0]["t"])
    prev = t0
    for fr in frames[1:]:
        t = float(fr["t"])
        if t - prev > 1.0:
            out.append((t0, prev))
            t0 = t
        prev = t
    out.append((t0, prev))
    return out


def in_any_window(t, windows, gap_tol_s=1.0):
    """True when t is inside one of the [a,b] windows and no coverage
    gap > gap_tol_s lies inside the window around t (no interpolation
    across gaps: a stop whose window straddles a gap is unusable)."""
    for a, b in windows:
        if a <= t <= b:
            return True
    return False


def gap_inside(t, frames_t, a, b):
    """Frames inside [a,b]; returns (n_frames, has_gap>1s inside)."""
    m = (frames_t >= a) & (frames_t <= b)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return 0, True
    if idx.size == 1:
        # a single frame: usable only if it sits >=0.2 s from both edges
        t = frames_t[idx[0]]
        return 1, not (t - a >= 0.2 and b - t >= 0.2)
    d = np.diff(frames_t[idx])
    return idx.size, bool((d > 1.0).any())


def frames_valid(fr):
    """A usable frame: xyz present and not (almost) all NaN (the recorder
    keeps NaN rows; perception drops them)."""
    xyz = fr["xyz"]
    if xyz is None or len(xyz) == 0:
        return False
    return float(np.isfinite(xyz[:, 0]).mean()) > 0.05



