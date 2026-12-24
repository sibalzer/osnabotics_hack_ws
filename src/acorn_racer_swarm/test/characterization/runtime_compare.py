#!/usr/bin/env python3
"""process() runtime: pinned d3aeda6 core vs refactored worktree core.

Per-call ``perf_counter`` wall time over the four read-only captures
(identical frames, identical config, identical feed rule as the
characterization replays), single-threaded; reports the MEDIAN per call
per capture. The refactor must not be slower (median). The live core is
loaded in package mode (synthetic package with ``__path__`` = scripts/,
exactly the ``--live`` check path) so the measured import path matches
the install layout.

As a guard, the issued (v, w) commands of both cores are compared
bit-exactly over every frame; any divergence is a hard FAIL (the
--live characterization checks are the full proof, this is a cheap
sanity net on the runtime path).
"""

import importlib
import importlib.util
import math
import os
import statistics
import sys
import time
import types
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import replay_reference as _V1  # noqa: E402  (pinned core, loader, config)
import replay_reference_v2 as _V2  # noqa: E402  (live loader, live config)

_PKG = _HERE.parent.parent


def _load_live() -> types.ModuleType:
    """Import the LIVE package core under a synthetic package name
    (same mechanism as replay_reference_v2._load_live_core)."""
    pkg_name = "acorn_char_runtime_pkg"
    if pkg_name in sys.modules:
        return importlib.import_module(pkg_name + ".core")
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(_PKG / "scripts")]
    sys.modules[pkg_name] = pkg
    return importlib.import_module(pkg_name + ".core")


def run_one(core_mod, mount, params, cdir, names):
    """Feed one core the captures; return {name: [per-call us, ...]}
    and {name: [(v_hex, w_hex), ...]}."""
    times, cmds = {}, {}
    for name in names:
        ctrl = core_mod.ControllerCore(mount, params)
        pose = np.zeros(3)
        path_distance = 0.0
        last_odom = None
        t_list, c_list = [], []
        frames = _V1._CAPTURE_LOADER.load_capture(cdir / name)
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
            t = float(fr["t"])
            t0 = time.perf_counter()
            v, w = ctrl.process(fr["xyz"], t, pose, path_distance)
            t_list.append((time.perf_counter() - t0) * 1e6)
            c_list.append((float(v).hex(), float(w).hex()))
        times[name] = t_list
        cmds[name] = c_list
    return times, cmds


def main() -> int:
    say = lambda s: print(s, flush=True)
    cdir = _V1.find_captures_dir(None)
    say("process() runtime: pinned d3aeda6 core vs live worktree core")
    say("  captures dir : %s" % cdir)
    say("  threads      : %s" % " ".join(
        "%s=%s" % (k, os.environ[k])
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
    pinned = _V1._CORE
    live = _load_live()
    mount, params = _V1.extract_node_config(pinned)
    lm, lp = _V2._extract_live_config(live)
    if (lm.__dict__ != mount.__dict__ or lp.__dict__ != params.__dict__):
        say("FAIL: live racer.py config differs from the pinned harness "
            "(regenerate the references first)")
        return 2
    names = list(_V1.CAPTURE_ORDER)
    say("  config check : live == pinned (racer.py defaults identical)")

    say("  running PINNED core ...")
    t0 = time.perf_counter()
    old_t, old_c = run_one(pinned, mount, params, cdir, names)
    wall_old = time.perf_counter() - t0
    say("  running LIVE core ...")
    t1 = time.perf_counter()
    new_t, new_c = run_one(live, mount, params, cdir, names)
    wall_new = time.perf_counter() - t1

    # bit-exact command guard over every frame
    bad = 0
    for name in names:
        if len(old_c[name]) != len(new_c[name]):
            say("FAIL: %s frame count differs" % name)
            return 1
        for i, (a, b) in enumerate(zip(old_c[name], new_c[name])):
            if a != b:
                bad += 1
                if bad <= 5:
                    say("  %s frame %d: cmd %r != %r"
                        % (name, i, a, b))
    if bad:
        say("FAIL: %d frame commands diverged between old and new core" % bad)
        return 1
    n = sum(len(v) for v in old_t.values())
    say("  command guard: %d/%d frames bit-identical (old vs new)"
        % (n, n))

    hdr = "  %-18s %14s %14s %8s" % (
        "capture", "old median us", "new median us", "new/old")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    all_old, all_new = [], []
    for name in names:
        mo = statistics.median(old_t[name])
        mn = statistics.median(new_t[name])
        all_old += old_t[name]
        all_new += new_t[name]
        print("  %-18s %14.2f %14.2f %8.3f"
              % (name, mo, mn, mn / mo if mo else float("nan")))
    mo, mn = statistics.median(all_old), statistics.median(all_new)
    print("  %-18s %14.2f %14.2f %8.3f" % ("overall", mo, mn, mn / mo))
    print("  (wall: old %.1f s, new %.1f s, %d frames)"
          % (wall_old, wall_new, n))
    if mn > mo:
        say("FAIL: live core median %.2f us > pinned %.2f us (regression)"
            % (mn, mo))
        return 1
    say("PASS: live core runtime not worse "
        "(median %.2f us vs %.2f us per process() call)" % (mn, mo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
