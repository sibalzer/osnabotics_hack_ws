#!/usr/bin/env python3
"""Phase-level profile of the full ``process()`` chain (read-only).

Plan ``mppi_fast_profile.md`` §3: cProfile around the capture replay PLUS
``perf_counter`` phase wrappers installed by monkeypatch in THIS script
(production code stays untouched; all patches are restored on exit).

Phases wrapped:

* shared ``process()``: ``transform_lidar_points``, ``estimate_ground_plane``,
  ``plane_terrain_misfit``, ``estimate_local_ground``,
  ``local_ground_heights``, ``extract_obstacles``, ``plan_corridor_arcs``,
  ``behavior.behavior_step``;
* planner (``mppi_planner`` / ``mppi_fast_planner`` module namespace):
  ``build_distance_field``, ``query_distance_field``, ``build_exact_grid``,
  ``query_exact_grid``, ``_min_dist2_grid``, ``corridor_guide``;
* planner instance: ``plan``, ``_rollout``, ``_store``, ``_diag``,
  ``_budget``, ``_project``.

Per capture the report gives median/p95/max and the share of frame-total
time per phase, the TOP-5 slowest single frames (index, t, wall, plan,
reason, n_valid, degraded), the wrapper-overhead calibration, and the
residuals ``plan - sum(plan internals)`` and ``process - sum(all phases)``.
cProfile adds per-call overhead (profiling run only -- never for gating);
the uninstrumented numbers come from the runtime benchmark.

Writes ``profile_baseline.json`` (planner=mppi) or ``profile_fast.json``
(planner=mppi_fast) plus ``.txt`` under the results dir
(``$ACORN_MPPI_FAST_RESULTS_DIR``; default
``mppi_fast``; fallback
``test/results/mppi_fast``).

Run (single-thread env set inside; pin externally as
``nice -n 19 taskset -c 4-11``; pause only, never under 4-sim load):

    python3 test/profile_mppi_fast_process.py --planner mppi --all
    python3 test/profile_mppi_fast_process.py --planner mppi_fast \
        --capture clouds_run11.npz
"""

from __future__ import annotations

import cProfile
import importlib.util
import json
import math
import os
import pstats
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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import mppi_planner as M  # noqa: E402

_CHAR_DIR = REPO / "test" / "characterization"


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_V2 = _load_char("acorn_mppi_fast_prof_v2",
                _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER


def _results_dir() -> Path:
    env = os.environ.get("ACORN_MPPI_FAST_RESULTS_DIR")
    if env:
        p = Path(env).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    default = Path.home() / "acorn" / "results" / "mppi_fast"
    try:
        default.mkdir(parents=True, exist_ok=True)
        probe = default / ".write_probe"
        probe.touch()
        probe.unlink()
        return default
    except OSError:
        fb = REPO / "test" / "results" / "mppi_fast"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


CORE_FUNCS = (
    "transform_lidar_points",
    "estimate_ground_plane",
    "plane_terrain_misfit",
    "estimate_local_ground",
    "local_ground_heights",
    "extract_obstacles",
    "plan_corridor_arcs",
)
PLANNER_MOD_FUNCS = (
    "build_distance_field",
    "query_distance_field",
    "build_exact_grid",
    "query_exact_grid",      # old arm / pre-commit-5 fast module
    "_query_exact_d2",       # fast module since commit 5 (squared form)
    "_min_dist2_grid",
    "corridor_guide",
)
PLANNER_INST_FUNCS = (
    "plan",
    "_rollout",
    "_store",
    "_diag",
    "_budget",
    "_project",
)


class _PhaseAccumulator:
    """Per-phase call-time accumulation (us), resettable per frame."""

    def __init__(self, names) -> None:
        self.names = list(names)
        self.t = {n: 0.0 for n in self.names}
        self.n = {n: 0 for n in self.names}
        self.frame_t = {n: 0.0 for n in self.names}
        self.frame_n = {n: 0 for n in self.names}

    def reset_frame(self) -> None:
        for n in self.names:
            self.frame_t[n] = 0.0
            self.frame_n[n] = 0

    def note(self, name: str, dt_us: float) -> None:
        self.t[name] += dt_us
        self.n[name] += 1
        self.frame_t[name] += dt_us
        self.frame_n[name] += 1


class _Instruments:
    """All monkeypatches + the accumulator; .close() restores everything."""

    def __init__(self, acc: _PhaseAccumulator, pm, inst) -> None:
        self.acc = acc
        self._saved = []

    def _wrap(self, obj, name, patch_target) -> None:
        orig = getattr(obj, name, None)
        if orig is None:
            return

        def wrapper(*a, **k):
            t0 = time.perf_counter()
            r = orig(*a, **k)
            self.acc.note(name, (time.perf_counter() - t0) * 1e6)
            return r

        setattr(patch_target, name, wrapper)
        self._saved.append((patch_target, name, orig))

    def close(self) -> None:
        for target, name, orig in reversed(self._saved):
            setattr(target, name, orig)


def _overhead_us() -> float:
    """Wrapper overhead: time one no-op call through the same wrapper."""
    def noop():
        return 42
    acc = _PhaseAccumulator(["noop"])
    t0 = time.perf_counter()
    calls = 20000

    def wrapped():
        t1 = time.perf_counter()
        r = noop()
        acc.note("noop", (time.perf_counter() - t1) * 1e6)
        return r
    for _ in range(calls):
        wrapped()
    return (time.perf_counter() - t0) * 1e6 / calls


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--planner", default="mppi",
                    choices=("mppi", "mppi_fast"))
    ap.add_argument("--capture", default="clouds_run11.npz",
                    help="one capture name (default: the worst-p95 "
                         "capture) or pass --all")
    ap.add_argument("--all", action="store_true",
                    help="profile every capture, one block each")
    args = ap.parse_args()

    if args.planner == "mppi_fast":
        try:
            MF = importlib.import_module("mppi_fast_planner")
        except ImportError:
            print("RED PHASE: scripts/mppi_fast_planner.py is missing; "
                  "cannot profile planner='mppi_fast' (exit 2).",
                  file=sys.stderr, flush=True)
            return 2
        pm, inst_cls = MF, MF.MppiFastPlanner
    else:
        MF = None
        pm, inst_cls = M, M.MppiPlanner

    out_dir = _results_dir()
    mount, params = _V2._extract_live_config(core)
    cdir = _V2._V1.find_captures_dir()
    caps = list(_CAPTURE_ORDER) if args.all else [args.capture]

    ctrl = core.ControllerCore(mount, params, planner_name=args.planner)
    names = (CORE_FUNCS + ("behavior_step",) + PLANNER_MOD_FUNCS
             + PLANNER_INST_FUNCS)
    acc = _PhaseAccumulator(names)
    inst = _Instruments(acc, pm, ctrl._mppi_planner)
    # v0.5 seam layout: the perception/planner functions live in their own
    # modules (core only re-exports them), and the intra-module call sites
    # resolve through the defining module's globals, so the wrappers must
    # land on perception/planner/behavior, not on the core re-exports.
    for fn in CORE_FUNCS:
        mod = core.planner if fn == "plan_corridor_arcs" else core.perception
        inst._wrap(mod, fn, mod)
    inst._wrap(core.behavior, "behavior_step", core.behavior)
    for fn in PLANNER_MOD_FUNCS:
        inst._wrap(pm, fn, pm)
    pl = ctrl._mppi_planner
    for fn in PLANNER_INST_FUNCS:
        inst._wrap(pl, fn, pl)

    oh = _overhead_us()
    print(f"wrapper overhead: {oh:.2f} us/call", flush=True)

    blocks = []
    for cap in caps:
        profiler2 = cProfile.Profile()
        profiler2.enable()
        frames = []
        pose = np.zeros(3)
        path_distance = 0.0
        last_odom = None
        frame_recs = []
        t_cap = time.perf_counter()
        for fr in _CAPTURE_LOADER.load_capture(cdir / cap):
            odom = fr["odom"]
            if np.isfinite(odom).all():
                if last_odom is not None:
                    step = math.hypot(odom[0] - last_odom[0],
                                       odom[1] - last_odom[1])
                    if step < 1.0:
                        path_distance += step
                last_odom = (float(odom[0]), float(odom[1]))
                pose = odom
            acc.reset_frame()
            t0 = time.perf_counter()
            v, w = ctrl.process(fr["xyz"], float(fr["t"]),
                                 pose=pose, path_distance=path_distance)
            wall_us = (time.perf_counter() - t0) * 1e6
            lm = ctrl.last_mppi
            rec = {
                "idx": len(frame_recs),
                "t": float(fr["t"]),
                "wall_ms": wall_us / 1e3,
                "plan_ms": (float(lm["elapsed_ms"])
                            if isinstance(lm, dict) else 0.0),
                "reason": str(lm["reason"]) if isinstance(lm, dict) else
                          "no_cloud",
                "n_valid": int(lm["n_valid"]) if isinstance(lm, dict)
                          else 0,
                "degraded": bool(lm["degraded"])
                          if isinstance(lm, dict) else False,
                "phases_us": dict(acc.frame_t),
            }
            frame_recs.append(rec)
        cap_s = time.perf_counter() - t_cap
        profiler2.disable()
        top20 = []
        for fn, (cc, nc, tt, ct, _cl) in \
                pstats.Stats(profiler2).stats.items():
            top20.append([cc, tt, ct,
                          fn[2] if len(fn) >= 3 else str(fn)])
        top20.sort(key=lambda r: -r[1])
        top20 = top20[:20]

        wall = np.array([r["wall_ms"] for r in frame_recs])
        plan = np.array([r["plan_ms"] for r in frame_recs])
        n_cloud = int(sum(1 for r in frame_recs
                          if r["reason"] != "no_cloud"))
        ph = {}
        for name in names:
            per = np.array(
                [r["phases_us"][name] for r in frame_recs]) / 1e3
            ph[name] = {
                "n": int(np.count_nonzero(per)),
                "total_ms": float(per.sum()),
                "median_ms": float(np.median(per)),
                "p95_ms": float(np.percentile(per, 95)),
                "max_ms": float(per.max()),
                "share_pct": float(100.0 * per.sum() / wall.sum())
                             if wall.sum() > 0 else 0.0,
            }
        def _res(a, b):
            r = a - b
            return {"median_ms": float(np.median(r)),
                    "p95_ms": float(np.percentile(r, 95)),
                    "max_ms": float(r.max())}
        inner = tuple(k for k in (PLANNER_MOD_FUNCS + PLANNER_INST_FUNCS)
                      if k != "plan")
        plan_inner = np.array(
            [sum(r["phases_us"][k] for k in inner)
             for r in frame_recs]) / 1e3
        # The inner planner phases are nested inside the plan() span: the
        # process-level total counts shared phases + the plan span ONCE.
        proc_phases = tuple(CORE_FUNCS + ("behavior_step", "plan"))
        all_ph = np.array(
            [sum(r["phases_us"][k] for k in proc_phases)
             for r in frame_recs]) / 1e3
        blk = {
            "planner": args.planner,
            "capture": cap,
            "n_frames": len(frame_recs),
            "n_cloud_frames": n_cloud,
            "wall_s": round(cap_s, 1),
            "wall_ms": {
                "median_ms": float(np.median(wall)),
                "p95_ms": float(np.percentile(wall, 95)),
                "p99_ms": float(np.percentile(wall, 99)),
                "max_ms": float(wall.max()),
                "mean_ms": float(wall.mean()),
            },
            "plan_ms": {
                "median_ms": float(np.median(plan)),
                "p95_ms": float(np.percentile(plan, 95)),
                "max_ms": float(plan.max()),
            },
            "shared_ms": _res(wall, plan),
            "phases": ph,
            "residual_plan_minus_internals_ms": _res(plan, plan_inner),
            "residual_process_minus_phases_ms": _res(wall, all_ph),
            "top5_frames": [
                {k: r[k] for k in ("idx", "t", "wall_ms", "plan_ms",
                                   "reason", "n_valid", "degraded")}
                for r in sorted(frame_recs, key=lambda r: -r["wall_ms"])
                [:5]
            ],
            "wrapper_overhead_us_per_call": oh,
            "cprofile_top20": top20,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }
        blocks.append(blk)
        print(f"  {cap:<20s} {len(frame_recs)} frames  wall med "
              f"{blk['wall_ms']['median_ms']:.2f} / p95 "
              f"{blk['wall_ms']['p95_ms']:.2f} ms  ({cap_s:.0f} s)",
              flush=True)
    inst.close()

    report = {
        "package": "acorn_racer_swarm",
        "planner": args.planner,
        "captures": caps,
        "commit": _V2._V1._git_head(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "env": {k: os.environ.get(k) for k in _THREAD_ENV},
        "note": "cProfile + wrapper overhead active (profiling only); "
                "gate numbers come from benchmark_mppi_fast_runtime.py",
        "blocks": blocks,
    }

    def _phase_table(blk: dict) -> str:
        rows = sorted(blk["phases"].items(),
                      key=lambda kv: -kv[1]["total_ms"])
        out = []
        for name, r in rows:
            out.append("  ".join((
                f"{name:<24s}",
                f"{r['n']:<7d}",
                f"{r['total_ms']:<10.1f}",
                f"{r['median_ms']:<9.3f}",
                f"{r['p95_ms']:<9.3f}",
                f"{r['max_ms']:<9.2f}",
                f"{r['share_pct']:<7.2f}%")))
        return "\n".join(out)

    txt_parts = []
    for blk in blocks:
        txt_parts.append(
            f"=== {blk['capture']}  planner={blk['planner']}  "
            f"{blk['n_frames']} frames ===\n"
            f"wall med/p95/max: {blk['wall_ms']['median_ms']:.2f} / "
            f"{blk['wall_ms']['p95_ms']:.2f} / "
            f"{blk['wall_ms']['max_ms']:.2f} ms\n"
            f"plan (internal) med/p95/max: "
            f"{blk['plan_ms']['median_ms']:.2f} / "
            f"{blk['plan_ms']['p95_ms']:.2f} / "
            f"{blk['plan_ms']['max_ms']:.2f} ms\n"
            f"shared = wall - plan: med {blk['shared_ms']['median_ms']:.2f}"
            f" / p95 {blk['shared_ms']['p95_ms']:.2f} ms\n"
            f"residual plan - internals: "
            f"{blk['residual_plan_minus_internals_ms']['median_ms']:.3f} "
            f"(med), {blk['residual_plan_minus_internals_ms']['p95_ms']:.3f} "
            f"(p95) ms\n"
            f"residual process - phases: "
            f"{blk['residual_process_minus_phases_ms']['median_ms']:.3f} "
            f"(med), "
            f"{blk['residual_process_minus_phases_ms']['p95_ms']:.3f} "
            f"(p95) ms\n\n"
            f"{'phase':<24s}{'n':<7s}{'total_ms':<10s}{'med_ms':<9s}"
            f"{'p95_ms':<9s}{'max_ms':<9s}{'share'}\n"
            f"{'-' * 96}\n"
            f"{_phase_table(blk)}\n\n"
            "top-5 slowest frames:\n"
            + "\n".join(
                "  idx %5d  t=%.3f  wall=%8.2f ms  plan=%8.2f ms  "
                "reason=%-15s n_valid=%-5d degraded=%s"
                % (r["idx"], r["t"], r["wall_ms"], r["plan_ms"],
                   r["reason"], r["n_valid"], r["degraded"])
                for r in blk["top5_frames"])
            + "\n\ncProfile top-20 by tottime (ncalls, tottime_s, "
              "cumtime_s, func):\n"
            + "\n".join(
                f"  {r[0]:>9d}  {r[1]:>10.6f}  {r[2]:>10.6f}  {r[3]}"
                for r in blk["cprofile_top20"])
            + "\n"
        )
    txt = (
        f"process() phase profile  planner={report['planner']}  "
        f"commit {report['commit']}  {report['date']}\n"
        f"python {report['python']}  numpy {report['numpy']}  "
        f"env {report['env']}\n\n" + "\n\n".join(txt_parts)
    )

    stem = ("profile_baseline" if args.planner == "mppi"
            else "profile_fast")
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(report, indent=2))
    txt_path = out_dir / f"{stem}.txt"
    txt_path.write_text(txt)
    print()
    print(txt)
    print(f"wrote {json_path} and {txt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
