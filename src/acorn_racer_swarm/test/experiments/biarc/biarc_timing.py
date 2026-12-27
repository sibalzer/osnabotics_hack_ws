#!/usr/bin/env python3
"""Full-chain timing on the 2564 diag_terrain capture frames (scratch).

Baseline = the v0.7 worktree controller as-is (single-arc planner);
candidate = the same controller with the bi-arc planner (29x9) injected
through the ``planner=`` constructor seam (perception and behaviour
untouched).  Each timed pass replays the four captures sequentially
through ONE fresh controller, exactly like the package characterization
harness (test/characterization/replay_reference.py): same frame order,
same pose/path_distance rules, one process() call per captured frame.
Timing = wall time around the whole process() call (perception +
planner + behaviour), single-threaded, CPU pinned by the launcher.

Frame 0 of each pass (cold caches) is excluded from the distribution
(documented warmup rule).  Passes interleave A/B to cancel machine
drift: A1 B1 A2 B2 A3 B3 after one untimed warmup pass per variant.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import biarc_core
import biarc_harness as H

PASS_N = 3


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def load_capture_frames(name):
    return H.load_capture(H.DIAG / name)[0]


def time_pass(pkgname, name, captures, warm=False):
    core, planner_mod, mount, params = H.load_variant(pkgname)
    ctrl = H.make_controller(core, mount, params)
    if name == "biarc":
        planner_cls = biarc_core.make_biarc_planner(planner_mod)
        ctrl._planner = planner_cls(ctrl)
    ts = []
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    first_frame = True
    for cap in captures:
        frames = load_capture_frames(cap)
        for i, fr in enumerate(frames):
            odom = fr["odom"]
            if np.isfinite(odom).all():
                if last_odom is not None:
                    step = float(np.hypot(odom[0] - last_odom[0],
                                          odom[1] - last_odom[1]))
                    if step < 1.0:
                        path_distance += step
                last_odom = (float(odom[0]), float(odom[1]))
                pose = odom
            # Frame 0 of each pass: cold caches (perception plane init,
            # BLAS/import residue) -- untimed, excluded from the
            # distribution (documented warmup rule).
            measured = not first_frame
            first_frame = False
            t0 = time.perf_counter()
            ctrl.process(fr["xyz"], float(fr["t"]), pose=pose,
                         path_distance=path_distance)
            if not warm and measured:
                ts.append((time.perf_counter() - t0) * 1e3)
            del fr
        del frames
        gc.collect()
    return np.array(ts)


def dist_stats(ts):
    return {
        "n": int(ts.size),
        "median_ms": round(float(np.median(ts)), 3),
        "p95_ms": round(float(np.percentile(ts, 95)), 3),
        "p99_ms": round(float(np.percentile(ts, 99)), 3),
        "mean_ms": round(float(ts.mean()), 3),
        "max_ms": round(float(ts.max()), 3),
        "share_gt_100ms": round(float((ts > 100).mean()), 4),
    }


def main():
    outd = H.OUT / "timing"
    outd.mkdir(parents=True, exist_ok=True)
    captures = list(H.CAPTURE_ORDER)
    counts = {}
    for cap in captures:
        counts[cap] = len(load_capture_frames(cap))
    n_total = sum(counts.values())
    log("captures: %s (total %d frames)" % (counts, n_total))

    # load state snapshot for the report (shared-core contention check)
    top = Path("biarc_timing_top.txt")
    os.system("top -bn1 > %s" % top)

    res = {"counts": counts, "n_total": n_total, "passes": {},
           "warmup_rule": "frame 0 of each pass excluded (cold caches)"}
    # untimed warmup pass per variant (import/code-cache warm)
    for name in ("baseline", "biarc"):
        log("warmup %s ..." % name)
        t0 = time.time()
        time_pass(name + "_wu", "biarc" if name == "biarc" else "base",
                  captures, warm=True)
        log("warmup %s done in %.0f s" % (name, time.time() - t0))
        gc.collect()

    for p in range(1, PASS_N + 1):
        for name in ("baseline", "biarc"):
            variant = "base" if name == "baseline" else "biarc"
            log("pass %d %s ..." % (p, name))
            t0 = time.time()
            ts = time_pass("%s_p%d" % (variant, p), variant, captures)
            wall = time.time() - t0
            stat = dist_stats(ts)
            res["passes"]["%d_%s" % (p, name)] = {
                **stat, "wall_s": round(wall, 1)}
            log("pass %d %s: median %.2f ms p95 %.2f ms (wall %.0f s, "
                "%d frames)" % (p, name, stat["median_ms"],
                                 stat["p95_ms"], wall, stat["n"]))
            del ts
            gc.collect()
    for name in ("baseline", "biarc"):
        meds = [res["passes"]["%d_%s" % (p, name)]["median_ms"]
                for p in range(1, PASS_N + 1)]
        p95s = [res["passes"]["%d_%s" % (p, name)]["p95_ms"]
                for p in range(1, PASS_N + 1)]
        res["summary_%s" % name] = {
            "median_of_medians_ms": round(float(np.median(meds)), 3),
            "p95_of_medians_ms": round(float(np.median(p95s)), 3),
            "min_median_ms": round(float(min(meds)), 3),
            "max_median_ms": round(float(max(meds)), 3),
        }
        log("summary %s: %s" % (name, res["summary_%s" % name]))
    (outd / "timing.json").write_text(json.dumps(res, indent=1))
    os.system("top -bn1 > %s" % top)
    log("timing DONE -> %s" % (outd / "timing.json"))


if __name__ == "__main__":
    main()
