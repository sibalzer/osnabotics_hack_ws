#!/usr/bin/env python3
"""Characterization reference for pure-refactoring regressions (offline, no ROS).

Replays ``scripts/core.py::ControllerCore`` over the four recorded terrain
captures -- ``clouds_900.npz``, ``clouds_1000.npz``, ``clouds_run07.npz``,
``clouds_run11.npz`` (``test/results/diag_terrain/``, recorded by
``diag_tools/record_standstill.py``) -- with ONE controller, sequentially in
that order, and pins the resulting drive-command sequence ``(linear.x,
angular.z)`` bit-exactly as float.hex strings in ``replay_reference.json``
next to this file.

This file is the port of the package-D characterization
(``swarm-pkg-d-characterization``, commit ``ce6e204``) into the
behavior-refactor worktree.  The ported ``replay_reference.json`` is
byte-identical to the package-D reference.  Differences from the package-D
tool, all deliberate:

* the controller code under test is loaded from the pinned 6ac3f0a temp
  harness (:mod:`make_harness` materialises it via ``git show``; the live
  worktree may carry later commits or uncommitted patches),
* captures are resolved from ``$ACORN_CAPTURES_DIR`` (env), the package-local
  ``test/results/diag_terrain`` directory, or the main workspace checkout
  derived from ``$HOME`` -- read-only, never copied,
* the ``D:/...`` Windows path from the package-D tool is gone.

Inputs are fed exactly like the live node (``scripts/racer.py``):

* one ``process()`` call per captured cloud frame (sensor-based stepping;
  the node's 20 Hz publish timer is deliberately not modelled -- the command
  sequence IS the ``process()`` return sequence),
* frame sim timestamp ``t`` (absolute, as the node gets it from the stamp),
* pose = the frame's odom snapshot; a non-finite odom snapshot means "no
  /odom yet" (the node's pose keeps its previous value, initially (0, 0, 0)),
* cumulative ``path_distance`` accumulated with the node's literal
  ``_odom_callback`` rule (planar step added only when ``step < 1.0``),
* ``ControllerParams``/``LidarMount`` extracted from the
  ``declare_parameter`` defaults in ``scripts/racer.py`` (AST, so the values
  are mirrored in exactly this one place and no ROS import is needed); the
  launch file passes nothing else.

The captures' own ``cmd`` column is the live node's published command and is
IGNORED: it is gated by the publish timer / stale brake and is therefore not
bit-equal to the ``process()`` sequence by design. No ground-truth data is
used anywhere.

Determinism: the harness forces ``OMP_NUM_THREADS=1`` /
``OPENBLAS_NUM_THREADS=1`` (plus MKL/veclib/numexpr) before numpy is
imported; the generator environment is recorded in the reference and any
difference in captures (SHA-256), frame counts or controller parameters is a
hard check failure.

Usage (plain python3 + numpy, no ROS, no Gazebo):

    # check (default): replays everything and demands bit-exact equality
    # with the committed reference; FAILS if the reference is missing:
    python3 test/characterization/replay_reference.py

    # regenerate the reference (explicit only, after an intentional change):
    python3 test/characterization/replay_reference.py --write-reference

    # optional: alternative capture directory:
    python3 test/characterization/replay_reference.py --captures-dir DIR

    # live check: replay the WORKTREE core (the refactored code) instead of
    # the pinned harness core; the issued commands must still be bit-exact
    python3 test/characterization/replay_reference.py --live
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import types
import unittest
import warnings
from pathlib import Path

# Determinism: single-threaded BLAS/LAPACK. Must be set before numpy loads.
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _k in _THREAD_ENV:
    os.environ[_k] = "1"

import numpy as np  # noqa: E402  (deliberately after the thread env setup)

_HERE = Path(__file__).resolve().parent
_PKG = _HERE.parents[1]       # acorn_racer_swarm/
_REPO_ROOT = _PKG.parents[1]  # worktree root (for git metadata)

CAPTURE_ORDER = (
    "clouds_900.npz",
    "clouds_1000.npz",
    "clouds_run07.npz",
    "clouds_run11.npz",
)


def _capture_dir_candidates() -> list:
    cands: list = []
    env = os.environ.get("ACORN_CAPTURES_DIR")
    if env:
        cands.append(Path(env).expanduser())
    cands.append(_PKG / "test" / "results" / "diag_terrain")
    # Main workspace checkout (read-only captures live there; this repo keeps
    # only the small reference JSONs).  Derived from $HOME, not hardcoded.
    cands.append(Path.home() / "osnabotics/christmas_2026/osnabotics_hack_ws"
                 / "src/acorn_racer_swarm/test/results/diag_terrain")
    return cands


#: Read-only captures recorded in the main workspace (gitignored there; no
#: 100+ MB copies are kept in this repo).  Overridable via --captures-dir or
#: $ACORN_CAPTURES_DIR.
_DEFAULT_CAPTURE_DIRS = _capture_dir_candidates()
REFERENCE = _HERE / "replay_reference.json"
_SCHEMA = 1


def _load_module(name: str, path: Path):
    """Load a package module straight from the source tree (no install)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _harness_root() -> Path:
    """Materialise (or verify) the pinned 6ac3f0a temp harness."""
    mh = _load_module("acorn_char_make_harness", _HERE / "make_harness.py")
    return mh.materialize()


_HARNESS = _harness_root()
# The controller under test is the PINNED 6ac3f0a code, not the live
# worktree (which may carry later commits or uncommitted patches).  That
# core is POST-refactor (it does ``from . import behavior``), so load it
# through a synthetic package binding (__path__ = harness scripts/) -- the
# same trick replay_reference_v2.py uses for the live core -- which lets the
# relative import resolve to the pinned scripts/behavior.py.
if "acorn_char_pinned_pkg" not in sys.modules:
    _pkg = types.ModuleType("acorn_char_pinned_pkg")
    _pkg.__path__ = [str(_HARNESS / "scripts")]
    sys.modules["acorn_char_pinned_pkg"] = _pkg
_CORE = importlib.import_module("acorn_char_pinned_pkg.core")
# Capture loader hints: reuse the package's established npz frame reader
# (test/debug/replay_capture.py stays the single source for the format).
_CAPTURE_LOADER = _load_module(
    "acorn_char_replay_capture",
    _HARNESS / "test" / "debug" / "replay_capture.py")


# ---------------------------------------------------------------------------
# Node configuration (params/mount) from scripts/racer.py, ROS-free
# ---------------------------------------------------------------------------

def _declare_defaults(call: ast.Call, what: str) -> dict:
    """Map keyword -> literal default for calls of the form

    ``X(..., kw=float|int|bool(self.declare_parameter("kw", LIT).value), ...)``
    as used by SwarmRacer.__init__ for every parameter.
    """
    out: dict = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("positional argument in %s" % what)
        val = kw.value
        if not (isinstance(val, ast.Call)
                and isinstance(val.func, ast.Name)
                and val.func.id in ("float", "int", "bool")
                and len(val.args) == 1):
            raise ValueError("non declare_parameter default for %r in %s"
                              % (kw.arg, what))
        inner = val.args[0]
        dp = getattr(inner, "value", None)
        if not (isinstance(inner, ast.Attribute) and inner.attr == "value"
                and isinstance(dp, ast.Call)
                and isinstance(dp.func, ast.Attribute)
                and dp.func.attr == "declare_parameter"
                and len(dp.args) == 2):
            raise ValueError("unexpected default expression for %r in %s"
                              % (kw.arg, what))
        out[kw.arg] = ast.literal_eval(dp.args[1])
    return out


def extract_node_config(core) -> tuple:
    """ControllerParams/LidarMount exactly as the node launches them.

    Reads the pinned harness copy of ``scripts/racer.py``.
    """
    tree = ast.parse((_HARNESS / "scripts" / "racer.py").read_text())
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
        raise ValueError(
            "could not extract declare_parameter defaults from "
            "scripts/racer.py (mount=%r params=%r)"
            % (bool(mount_kw), bool(params_kw)))
    return core.LidarMount(**mount_kw), core.ControllerParams(**params_kw)


# ---------------------------------------------------------------------------
# Capture discovery + hashing
# ---------------------------------------------------------------------------

def find_captures_dir(override: str | None = None) -> Path:
    candidates = ([Path(override).expanduser().resolve()] if override
                 else list(_DEFAULT_CAPTURE_DIRS))
    for d in candidates:
        if d.is_dir() and all((d / n).is_file() for n in CAPTURE_ORDER):
            return d
    raise FileNotFoundError(
        "captures %s not found in any of: %s (override with --captures-dir "
        "or $ACORN_CAPTURES_DIR)"
        % (list(CAPTURE_ORDER), candidates))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        r = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse",
                            "--short=12", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------

def replay(captures_dir: Path, core, mount, params, say=print):
    """Replay ONE fresh controller over all captures in CAPTURE_ORDER.

    Returns ``(commands, per_capture, warning_lines)`` where ``commands``
    is the per-frame ``(linear_x, angular_z)`` float sequence.
    """
    ctrl = core.ControllerCore(mount, params)
    pose = np.zeros(3)          # node: np.zeros(3), updated on /odom
    path_distance = 0.0        # node: accumulated in _odom_callback
    last_odom = None
    commands: list[tuple[float, float]] = []
    per_capture: list[dict] = []
    warn_lines: list[str] = []
    for name in CAPTURE_ORDER:
        t_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            frames = _CAPTURE_LOADER.load_capture(captures_dir / name)
            n = len(frames)
            if n == 0:
                raise ValueError("capture %s contains no frames" % name)
            t0 = float(frames[0]["t"])
            for fr in frames:
                odom = fr["odom"]
                if np.isfinite(odom).all():
                    if last_odom is not None:
                        step = math.hypot(odom[0] - last_odom[0],
                                          odom[1] - last_odom[1])
                        if step < 1.0:
                            path_distance += step   # node's literal rule
                    last_odom = (float(odom[0]), float(odom[1]))
                    pose = odom
                v, w = ctrl.process(fr["xyz"], float(fr["t"]),
                                     pose=pose, path_distance=path_distance)
                commands.append((float(v), float(w)))
            t1 = float(frames[-1]["t"])
        for w in wrec:
            warn_lines.append(
                "%s: %s" % (type(w.message).__name__,
                            str(w.message).splitlines()[0]))
        per_capture.append({
            "name": name,
            "n_frames": n,
            "t0": t0,
            "t1": t1,
            "path_distance_end": path_distance,
        })
        say("  %-18s %4d frames  t=%.3f..%.3f s  path_end=%.2f m  %.1f s"
            % (name, n, t0, t1, path_distance,
               time.perf_counter() - t_start), flush=True)
    return commands, per_capture, warn_lines


def _captures_block(captures_dir: Path, per_capture: list[dict]) -> list:
    block = []
    for pc in per_capture:
        block.append({
            "name": pc["name"],
            "sha256": _sha256(captures_dir / pc["name"]),
            "n_frames": pc["n_frames"],
            "t0": pc["t0"],
            "t1": pc["t1"],
            "path_distance_end": pc["path_distance_end"],
        })
    return block


def _controller_block(mount, params) -> dict:
    return {
        "mount": dataclasses.asdict(mount),
        "params": dataclasses.asdict(params),
    }


def _capture_bounds(per_capture: list[dict]) -> list:
    bounds, start = [], 0
    for pc in per_capture:
        bounds.append((pc["name"], start, start + pc["n_frames"]))
        start += pc["n_frames"]
    return bounds


def _frame_label(bounds: list, i: int) -> str:
    for name, a, b in bounds:
        if a <= i < b:
            return "%s:%d" % (name, i - a)
    return "??"


# ---------------------------------------------------------------------------
# Reference write / check
# ---------------------------------------------------------------------------

def run_write(captures_dir: str | None = None, say=print) -> int:
    """Explicit reference regeneration (--write-reference only).

    Replays twice and requires both passes to be bit-identical before
    writing, so a nondeterministic environment can never poison the
    reference silently.
    """
    try:
        cdir = find_captures_dir(captures_dir)
    except FileNotFoundError as exc:
        say(str(exc))
        return 1
    mount, params = extract_node_config(_CORE)
    say("characterization reference: WRITE")
    say("  captures dir : %s" % cdir)
    say("  threads      : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _THREAD_ENV))
    t0 = time.perf_counter()
    commands_a, per_a, warn = replay(cdir, _CORE, mount, params, say=say)
    wall_a = time.perf_counter() - t0
    say("  replaying again for the intra-process determinism self-check ...")
    t1 = time.perf_counter()
    commands_b, per_b, _ = replay(cdir, _CORE, mount, params, say=say)
    wall_b = time.perf_counter() - t1
    if ([c.hex() for pair in commands_a for c in pair]
            != [c.hex() for pair in commands_b for c in pair]):
        say("FAIL: the two replays diverged -- the environment is not "
            "deterministic (single-threaded BLAS, same numpy); do NOT "
            "write the reference.")
        return 2
    if per_a != per_b:
        say("FAIL: per-capture stats diverged between the two replays.")
        return 2
    ref = {
        "schema": _SCHEMA,
        "generated": {
            "tool": "test/characterization/replay_reference.py",
            "git_head": _git_head(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "thread_env": {k: os.environ[k] for k in _THREAD_ENV},
        },
        "controller": _controller_block(mount, params),
        "captures": _captures_block(cdir, per_a),
        "n_commands": len(commands_a),
        "commands": [[v.hex(), w.hex()] for v, w in commands_a],
    }
    REFERENCE.write_text(json.dumps(ref, indent=1) + "\n")
    say("  %d commands, replay A %.1f s, replay B %.1f s, "
        "self-check: bit-identical" % (len(commands_a), wall_a, wall_b))
    say("  wrote %s (%.1f KB)" % (REFERENCE,
                                   REFERENCE.stat().st_size / 1024.0))
    if warn:
        say("  warnings seen during replay: %d (first: %s)"
            % (len(warn), warn[0]))
    return 0


def run_check(captures_dir: str | None = None, say=print,
              live: bool = False) -> tuple[bool, str]:
    """Direct check: replay everything and demand bit-exact equality.

    Pinned mode (default): replays the 6ac3f0a harness core.
    Live mode (--live): replays the WORKTREE core; the issued commands
    must still match the reference bit-for-bit (the command-level
    refactor proof; v2 --live is the full per-frame proof).
    """
    lines: list[str] = []

    def say2(s: str, **_kw) -> None:
        lines.append(s)
        say(s, flush=True)

    try:
        cdir = find_captures_dir(captures_dir)
    except FileNotFoundError as exc:
        return False, str(exc)
    try:
        if live:
            import replay_reference_v2 as _V2  # lazy: v2 imports this module
            core = _V2._load_live_core()
            mount, params = _V2._extract_live_config(core)
            core_desc = "live worktree core"
        else:
            core = _CORE
            mount, params = extract_node_config(core)
            core_desc = "pinned 6ac3f0a harness core"
    except ValueError as exc:
        return False, "config extraction failed: %s" % exc
    say2("characterization reference: CHECK (%s)" % core_desc)
    say2("  captures dir : %s" % cdir)
    say2("  threads      : %s" % " ".join(
        "%s=%s" % (k, os.environ[k]) for k in _THREAD_ENV))
    if not REFERENCE.is_file():
        say2("FAIL: reference missing: %s" % REFERENCE)
        say2("  generate it explicitly with:")
        say2("  python3 %s --write-reference" % (_HERE / "replay_reference.py"))
        return False, "\n".join(lines)
    t0 = time.perf_counter()
    commands, per_capture, warn = replay(cdir, core, mount, params, say=say2)
    wall = time.perf_counter() - t0
    ref = json.loads(REFERENCE.read_text())
    problems: list[str] = []
    if ref.get("schema") != _SCHEMA:
        problems.append("reference schema %r != %d"
                        % (ref.get("schema"), _SCHEMA))
    if ref.get("captures") != _captures_block(cdir, per_capture):
        problems.append("capture inputs differ (SHA-256/frame counts changed)"
                        " -> regenerate with --write-reference")
    if ref.get("controller") != _controller_block(mount, params):
        problems.append("ControllerParams/LidarMount differ from the "
                        "reference (scripts/racer.py defaults changed?)"
                        " -> regenerate with --write-reference")
    if ref.get("n_commands") != len(commands):
        problems.append("command count changed: %s != %s"
                        % (ref.get("n_commands"), len(commands)))
    mismatches: list[str] = []
    ref_cmds = ref.get("commands", [])
    bounds = _capture_bounds(per_capture)
    for i, (pair, entry) in enumerate(zip(commands, ref_cmds)):
        if pair[0].hex() != entry[0] or pair[1].hex() != entry[1]:
            mismatches.append(
                "    #%d %s  ref=(%s, %s)  got=(%s, %s)"
                % (i, _frame_label(bounds, i),
                   entry[0], entry[1], pair[0].hex(), pair[1].hex()))
    gen = ref.get("generated", {})
    say2("  %d commands replayed in %.1f s; numpy %s (reference: %s); "
         "warnings: %d"
         % (len(commands), wall, np.__version__, gen.get("numpy", "?"),
            len(warn)))
    if warn:
        seen = sorted(set(warn))
        say2("  first warnings: %s" % "; ".join(seen[:3]))
    if problems or len(mismatches):
        for p in problems:
            say2("  PROBLEM: %s" % p)
        say2("  first divergences (global frame index -> capture:frame):")
        say2("\n".join(mismatches[:10]) or "    (none listed)")
        return False, ("\n".join(lines) + "\nFAIL: %d/%d commands differ or "
                      "inputs are stale" % (len(mismatches), len(commands)))
    say2("PASS: %d/%d commands bit-exact vs %s"
         % (len(commands), len(commands), REFERENCE))
    return True, "\n".join(lines)


class ReplayReferenceTests(unittest.TestCase):
    """Tooling hook (``python3 -m unittest``); direct invocation is main()."""

    def test_commands_bit_exact(self):
        ok, report = run_check()
        self.assertTrue(ok, report)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--captures-dir" in argv:
        capdir = argv[argv.index("--captures-dir") + 1]
    else:
        capdir = None
    if "--write-reference" in argv:
        return run_write(capdir)
    ok, _report = run_check(capdir, live="--live" in argv)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
