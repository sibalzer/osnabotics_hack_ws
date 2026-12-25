#!/usr/bin/env python3
"""MPPI runtime benchmark (offline; no Gazebo, no ROS, numpy only).

Measures the per-cloud runtime of the ported MPPI planner:

* the four real captures (2564 lidar frames) through one fresh
  ``core.ControllerCore(planner_name="mppi")`` with the LIVE node params (the
  scripts/racer.py ``declare_parameter`` defaults, AST-extracted); the
  per-cloud elapsed time is the controller's ``last_mppi["elapsed_ms"]``
  trace hook -- the planner's own wall time inside ``plan()``;
* the synthetic corridor scenes (n=240 / n=480 candidates) through the
  raw planner, the same per-frame call the core makes (``plan(obs,
  vel=last_command)``; on a fallback the arc takeover
  ``_command_from_obstacles`` is timed too, so the per-cloud number is
  the full command-issuing cost).

Writes ``runtime.json`` + ``runtime.txt`` under the results dir
(``$ACORN_MPII_RESULTS_DIR``; default
``mppi_port``; fallback
``test/results/mppi_runtime`` when the default is not writable).

Exit code: 0 when the overall per-cloud p95 is below 60 ms (the 10 Hz
lidar-period contract), 1 when it is not.

Run (the single-threaded env is set inside, as in the characterization
tools):
    python3 test/benchmark_mppi_runtime.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

# Determinism / comparability: single-threaded BLAS, set before numpy
# loads (the same contract the characterization tools make).
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _k in _THREAD_ENV:
    os.environ[_k] = "1"

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import mppi_planner as M  # noqa: E402

import offline_compare as OC  # noqa: E402
from offline_scenes import (  # noqa: E402
    all_scene_names,
    build,
    robot_frame_obstacles,
)

_CHAR_DIR = REPO / "test" / "characterization"


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_V2 = _load_char("acorn_mppi_int_v2",
                 _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER

THRESHOLD_MS = 60.0
DT = 0.1
MAX_STEPS = 400
SCENE_CANDIDATES = (240, 480)


def _results_dir() -> Path:
    env = os.environ.get("ACORN_MPII_RESULTS_DIR")
    if env:
        p = Path(env).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    default = Path.home() / "acorn" / "results" / "mppi_port"
    try:
        default.mkdir(parents=True, exist_ok=True)
        probe = default / ".write_probe"
        probe.touch()
        probe.unlink()
        return default
    except OSError:
        fb = REPO / "test" / "results" / "mppi_runtime"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def _percentiles(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "max_ms": float(a.max()),
    }


def _capture_bench(mount, params, cdir: Path, say=print) -> dict:
    """All four captures through one fresh mppi core; per-cloud elapsed."""
    ctrl = core.ControllerCore(mount, params, planner_name="mppi")
    per: dict = {name: [] for name in _CAPTURE_ORDER}
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    for name in _CAPTURE_ORDER:
        t_start = time.perf_counter()
        frames = _CAPTURE_LOADER.load_capture(cdir / name)
        for fr in frames:
            odom = fr["odom"]
            if np.isfinite(odom).all():
                if last_odom is not None:
                    step = math.hypot(odom[0] - last_odom[0],
                                      odom[1] - last_odom[1])
                    if step < 1.0:
                        path_distance += step
                last_odom = (float(odom[0]), float(odom[1]))
                pose = odom
            ctrl.process(fr["xyz"], float(fr["t"]),
                         pose=pose, path_distance=path_distance)
            lm = ctrl.last_mppi
            if isinstance(lm, dict):
                per[name].append(float(lm["elapsed_ms"]))
        say("  %-18s %4d frames  %.1f s"
            % (name, len(frames), time.perf_counter() - t_start),
            flush=True)
    return per


def _scene_bench(scene_name: str, n: int, mount, params) -> dict:
    """One scene at n candidates; per-plan wall time, arc on fallback."""
    scene = build(scene_name)
    mp = M.MppiParams(n_candidates=n, n_keep=n // 2)
    planner = M.MppiPlanner(params, mp)
    planner.reset()
    scratch = core.ControllerCore(mount, params)
    sim = OC.SkidSim(scene.start_pose, scene.slip)
    bounds = OC.CommandBounds(max_speed=params.max_speed,
                              max_turn_rate=params.max_turn_rate)
    obs_w = scene.obstacle_points
    obs_r = scene.obstacle_r
    cl = scene.centerline
    arcs = scene.arc_s
    last_idx = 0
    prog = 0.0
    prev_clear = float("inf")
    collided = 0
    ms: list = []
    last_cmd = (0.0, 0.0)
    steps = 0
    for i in range(1, MAX_STEPS + 1):
        t = (i - 1) * DT
        xy, _h = robot_frame_obstacles(scene, sim.pose)
        t0 = time.perf_counter()
        res = planner.plan(xy, vel=last_cmd, now=t)
        t_plan = (time.perf_counter() - t0) * 1000.0
        if res["fallback"]:
            t0 = time.perf_counter()
            cmd = scratch._command_from_obstacles(xy, t)
            t_plan += (time.perf_counter() - t0) * 1000.0
            v, w = float(cmd[0]), float(cmd[1])
        else:
            v, w = float(res["v"]), float(res["omega"])
        last_cmd = (v, w)
        v, w = bounds.clip(v, w)
        sim.step(v, w, DT)
        ms.append(t_plan)
        d2 = ((obs_w[:, :2] - sim.pose[:2]) ** 2).sum(axis=1)
        clear = float((np.sqrt(d2) - obs_r).min())
        if clear < 0.0 and prev_clear >= 0.0:
            collided += 1
            break
        prev_clear = clear
        prog, last_idx = OC._progress(cl, arcs, sim.pose[:2], last_idx)
        steps = i
    return {
        "steps": steps,
        "progress_m": round(prog, 3),
        "collisions": collided,
        **_percentiles(ms),
    }


def main() -> int:
    t0 = time.perf_counter()
    out_dir = _results_dir()
    mount, params = _V2._extract_live_config(core)
    cdir = _V2._V1.find_captures_dir()

    print(f"MPPI runtime benchmark (results -> {out_dir})", flush=True)
    print(f"  captures dir: {cdir}", flush=True)
    print("  captures (one fresh mppi core, live node params):",
          flush=True)
    per = _capture_bench(mount, params, cdir)
    overall: list = [x for xs in per.values() for x in xs]
    overall_pct = _percentiles(overall)

    scenes: dict = {}
    for n in SCENE_CANDIDATES:
        key = f"n{n}"
        scenes[key] = {}
        for scene_name in all_scene_names():
            t_s = time.perf_counter()
            r = _scene_bench(scene_name, n, mount, params)
            scenes[key][scene_name] = r
            print(f"  n={n:<3d} {scene_name:<18s} steps={r['steps']:<4d} "
                  f"prog={r['progress_m']:6.2f} m coll={r['collisions']} "
                  f"med={r['median_ms']:6.2f} p95={r['p95_ms']:6.2f} "
                  f"max={r['max_ms']:6.2f} ms  ({time.perf_counter() - t_s:.0f} s)",
                  flush=True)

    report = {
        "package": "acorn_racer_swarm",
        "commit": _V2._V1._git_head(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "n_cpu": os.cpu_count(),
        "env": {k: os.environ.get(k) for k in _THREAD_ENV},
        "threshold_ms": THRESHOLD_MS,
        "captures": {
            name: {"frames": len(frames), **_percentiles(frames)}
            for name, frames in per.items()
        },
        "overall_capture": {"n": len(overall), **overall_pct},
        "scenes": scenes,
        "pass": overall_pct["p95_ms"] < THRESHOLD_MS,
        "total_s": round(time.perf_counter() - t0, 1),
    }

    def _row(label: str, r: dict) -> str:
        return "  ".join((
            f"{label:<36s}",
            f"{r.get('frames', r.get('steps', '')):<7d}",
            f"{r.get('progress_m', '-')!s:<10}",
            f"{r.get('collisions', '-')!s:<5}",
            f"{r['median_ms']:<8.2f}",
            f"{r['p95_ms']:<8.2f}",
            f"{r['max_ms']:<8.2f}"))

    header = ("name", "frames", "progress_m", "coll",
              "med_ms", "p95_ms", "max_ms")
    cap_table = "\n".join([
        "  ".join(f"{h:<{w}s}" for h, w in
                 [(header[0], 36), (header[1], 7), (header[2], 10),
                  (header[3], 5), (header[4], 8), (header[5], 8),
                  (header[6], 8)]),
        "-" * 80,
    ] + [_row(name, {"frames": len(fr), **_percentiles(fr)})
          for name, fr in per.items()])

    scene_table = "\n".join(
        ["  ".join(f"{h:<{w}s}" for h, w in
                   [(header[0], 36), (header[1], 7), (header[2], 10),
                    (header[3], 5), (header[4], 8), (header[5], 8),
                    (header[6], 8)]),
         "-" * 80]
        + [_row(f"n={key[1:]} {scene_name}", r)
           for key, by_scene in scenes.items()
           for scene_name, r in by_scene.items()])

    txt = (
        "MPPI runtime benchmark (per-cloud planner wall time)\n"
        "=====================================================\n"
        f"commit {report['commit']}  python {report['python']}  "
        f"numpy {report['numpy']}  n_cpu {report['n_cpu']}\n"
        f"env: {', '.join(f'{k}={v}' for k, v in report['env'].items() if v)}\n"
        f"threshold: p95 < {THRESHOLD_MS:.0f} ms per cloud "
        "(10 Hz lidar period)\n\n"
        "captures (one fresh ControllerCore(planner_name='mppi'), "
        "live node params)\n\n"
        f"{cap_table}\n\n"
        f"overall: n={len(overall)} "
        f"median={report['overall_capture']['median_ms']:.2f} ms "
        f"p95={report['overall_capture']['p95_ms']:.2f} ms "
        f"max={report['overall_capture']['max_ms']:.2f} ms\n\n"
        "scenes (raw planner, same per-frame call as the core; "
        "arc takeover timed on fallback)\n\n"
        f"{scene_table}\n\n"
        f"PASS/FAIL: overall capture p95 = "
        f"{overall_pct['p95_ms']:.2f} ms "
        f"({'PASS' if report['pass'] else 'FAIL'}, "
        f"threshold {THRESHOLD_MS:.0f} ms)\n"
        f"total: {report['total_s']} s\n"
    )

    json_path = out_dir / "runtime.json"
    json_path.write_text(json.dumps(report, indent=2))
    txt_path = out_dir / "runtime.txt"
    txt_path.write_text(txt)
    print()
    print(txt)
    print(f"wrote {json_path} and {txt_path}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
