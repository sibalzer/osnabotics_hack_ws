#!/usr/bin/env python3
"""Canonical full-``process()`` wall-time gate for the fast MPPI planner.

Measures the complete per-cloud controller chain
(``transform_lidar_points`` -> ground plane / local ground ->
``extract_obstacles`` -> planner selection -> behavior layer) for the four
real captures (2564 lidar frames) through ONE fresh
``core.ControllerCore(planner_name="mppi_fast")`` with the LIVE node params, and
gates the per-frame ``process()`` WALL time:

* per capture AND pooled: **median < 25.0 ms and p95 < 40.0 ms**, with the
  default ``time_budget_ms = 40.0`` ACTIVE (never disabled, never lowered);
* all 2564 frames count (no frame filtering, no exclusion of outliers);
* the planner-internal ``last_mppi["elapsed_ms"]`` is reported only as a
  diagnostic split -- it is NOT the gate (plan §2, non-negotiable).

Load condition (plan §2, binding): the LAST gate runs in a coordinated
4-simulation window; this benchmark records the load evidence in the JSON:

* ``--load-mode four_sims``       the official 4-sim series must be active
  (>= 4 ``gz-sim-main`` PIDs); PIDs and ``/proc/loadavg`` are recorded at
  start and per capture.  Exits 1 when the window is not available.
* ``--load-mode synthetic_equiv``  four CPU-bound worker processes pinned to
  cores 0-3 stand in for the 4-sim load; PIDs, loadavg and per-worker
  CPU-busy % are recorded per capture.
* ``--load-mode pause``            no self-generated concurrent load;
  background load (loadavg, sim PID count) is recorded.  Secondary
  comparison only -- the LAST gate (``four_sims``) is the acceptance
  condition, and ``pause`` must be green as well.
* ``--load-mode auto`` (default)   ``four_sims`` when >= 4 ``gz-sim-main``
  PIDs are visible, else ``synthetic_equiv``.

The single-threaded BLAS env is set inside, before numpy loads (same
contract as the characterization tools).  The process self-applies
``nice 19`` + affinity cores 4-11 when not already constrained there
(``--no-self-pin`` / ``--no-self-nice`` to disable); an operator may also
pin externally via ``nice -n 19 taskset -c 4-11``.

Writes ``runtime_fast.json`` + ``runtime_fast.txt`` under the results dir
(``$ACORN_MPPI_FAST_RESULTS_DIR``; default
``mppi_fast``; fallback
``test/results/mppi_fast`` when the default is not writable).  Existing
``mppi_port`` logs are never touched.

Exit codes: 0 = gate green, 1 = gate red (report written),
2 = cannot run (fast module missing in the red phase, or the required
load window is unavailable).

Run:
    python3 test/benchmark_mppi_fast_runtime.py --load-mode auto
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import resource
import subprocess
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

_CHAR_DIR = REPO / "test" / "characterization"


def _load_char(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_V2 = _load_char("acorn_mppi_fast_bench_v2",
                _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER

GATE_MEDIAN_MS = 25.0
GATE_P95_MS = 40.0
N_FRAMES_EXPECTED = 2564
PIN_CORES = range(4, 12)   # the operator convention: cores 4-11, max 8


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


def _percentiles(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "median_ms": 0.0, "p95_ms": 0.0,
                "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "n": int(a.size),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def _gzsim_pids() -> list:
    try:
        r = subprocess.run(["pgrep", "-f", "gz-sim-main"],
                           capture_output=True, text=True, timeout=10)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _loadavg() -> list:
    try:
        return [float(x) for x in os.getloadavg()]
    except OSError:
        return []


def _affinity_mask() -> set:
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set()


def _ensure_nice(min_nice: int = 19) -> int:
    """Raise our nice value to at least ``min_nice`` (never lower it)."""
    try:
        with open("/proc/self/stat", "r") as fh:
            nice = int(fh.read().rsplit(")", 1)[1].split()[15])
    except (OSError, IndexError, ValueError):
        return -1
    if nice < min_nice:
        try:
            os.nice(min_nice - nice)
            return min_nice
        except (OSError, PermissionError):
            return nice
    return nice


def _ensure_pin(cores) -> set:
    """Pin to ``cores`` unless already pinned to a subset of them."""
    mask = _affinity_mask()
    if mask and mask <= set(cores):
        return mask
    try:
        os.sched_setaffinity(0, set(cores))
        return set(cores)
    except (OSError, AttributeError):
        return mask or set(cores)


# ---------------------------------------------------------------------------
# synthetic 4-sim equivalent load: four CPU-bound single-core workers
# ---------------------------------------------------------------------------

_WORKER_SRC = (
    "import os\n"
    "for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
    "'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):\n"
    "    os.environ[k] = '1'\n"
    "import numpy as np\n"
    "a = np.random.default_rng(0).standard_normal((512, 512))\n"
    "b = np.random.default_rng(1).standard_normal((512, 512))\n"
    "x = a\n"
    "while True:\n"
    "    x = (x @ b * 1e-6 + 1.0) % 997.0\n"
)


class _SyntheticLoad:
    """Four CPU-bound workers on cores 0-3 (complement of the 4-11 gate
    set); CPU-busy % sampled between captures for the report."""

    def __init__(self) -> None:
        self.procs: list = []
        self.pids: list = []
        self._last_cpu: dict = {}
        self._last_t: float = 0.0
        self._busy: list = []
        self.per_capture: list = []

    def _worker_cpu_ms(self, pid: int) -> float:
        try:
            with open(f"/proc/{pid}/stat", "r") as fh:
                return (float(fh.read().rsplit(")", 1)[1].split()[13])
                        + float(fh.read().rsplit(")", 1)[1].split()[14]))
        except (OSError, IndexError, ValueError):
            return -1.0

    def start(self) -> None:
        for i in range(4):
            p = subprocess.Popen(
                ["taskset", "-c", str(i), "nice", "-n", "19",
                 sys.executable, "-c", _WORKER_SRC],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.procs.append(p)
            self.pids.append(p.pid)
        time.sleep(0.5)   # let them spin up
        self._sample()

    def _sample(self) -> None:
        now = time.perf_counter()
        busy = []
        for pid in self.pids:
            c = self._worker_cpu_ms(pid)
            prev = self._last_cpu.get(pid)
            if c < 0 or prev is None or self._last_t <= 0:
                busy.append(None)
                continue
            dt_ms = (now - self._last_t) * 1000.0
            busy.append(round(max(0.0, min(100.0,
                                            100.0 * (c - prev) / dt_ms))
                              if dt_ms > 0 else None))
        self._last_cpu = {pid: self._worker_cpu_ms(pid) for pid in self.pids}
        self._last_t = now
        self._busy = busy

    def record(self, label: str) -> dict:
        self._sample()
        entry = {"label": label, "loadavg": _loadavg(),
                 "gzsim_pids": _gzsim_pids(), "worker_pids": self.pids,
                 "worker_busy_pct": list(getattr(self, "_busy",
                                                 [None] * 4))}
        self.per_capture.append(entry)
        return entry

    def stop(self) -> None:
        for p in self.procs:
            try:
                p.terminate()
                p.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                pass


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------

def _replay(planner_name: str, mount, params, cdir: Path,
            say=print) -> dict:
    """All four captures through one fresh core; per-frame full-process
    wall time + the planner-internal elapsed diagnostic + bookkeeping."""
    ctrl = core.ControllerCore(mount, params, planner_name=planner_name)
    wall: dict = {name: [] for name in _CAPTURE_ORDER}
    mp_ms: dict = {name: [] for name in _CAPTURE_ORDER}
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    counters = {"issued": 0, "fallback": 0, "open": 0, "no_cloud": 0,
                 "degraded_frames": 0, "mp_fb_total": 0}
    frames = 0
    rss_samples = []
    for name in _CAPTURE_ORDER:
        t_start = time.perf_counter()
        for fr in _CAPTURE_LOADER.load_capture(cdir / name):
            odom = fr["odom"]
            if np.isfinite(odom).all():
                if last_odom is not None:
                    step = math.hypot(odom[0] - last_odom[0],
                                       odom[1] - last_odom[1])
                    if step < 1.0:
                        path_distance += step
                last_odom = (float(odom[0]), float(odom[1]))
                pose = odom
            t0 = time.perf_counter()
            v, w = ctrl.process(fr["xyz"], float(fr["t"]),
                                 pose=pose, path_distance=path_distance)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            wall[name].append(wall_ms)
            lm = ctrl.last_mppi
            if isinstance(lm, dict):
                mp_ms[name].append(float(lm["elapsed_ms"]))
                if lm["reason"] == "open":
                    counters["open"] += 1
                elif lm["issued"]:
                    counters["issued"] += 1
                elif lm["fallback"]:
                    counters["fallback"] += 1
                if lm["degraded"]:
                    counters["degraded_frames"] += 1
            else:
                counters["no_cloud"] += 1
            frames += 1
            if frames % 100 == 0:
                rss_samples.append(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        counters["mp_fb_total"] = int(ctrl.last_debug.get("mp_fb", 0))
        say("  %-18s %4d frames  %.1f s"
            % (name, len(wall[name]), time.perf_counter() - t_start),
            flush=True)
    rss_samples.append(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    counters["n_frames"] = frames
    counters["rss_kb_max"] = int(max(rss_samples)) if rss_samples else 0
    return {"wall": wall, "mp_ms": mp_ms, "counters": counters,
            "budget_ms": ctrl._mppi_planner.mp.time_budget_ms,
            "rss_kb_max": counters["rss_kb_max"], "ctrl": ctrl}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--load-mode", default="auto",
                    choices=("auto", "four_sims", "synthetic_equiv", "pause"))
    ap.add_argument("--compare-mppi", action="store_true",
                    help="also replay the old planner_name='mppi' arm under "
                         "the same load (informational, not gated)")
    ap.add_argument("--no-self-pin", action="store_true",
                    help="do not self-apply affinity cores 4-11")
    ap.add_argument("--no-self-nice", action="store_true",
                    help="do not self-apply nice 19")
    ap.add_argument("--out", default=None,
                    help="results dir (default: env/ACORN_MPPI_FAST_RESULTS_"
                         "DIR or mppi_fast)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = (Path(args.out).expanduser() if args.out else _results_dir())
    out_dir.mkdir(parents=True, exist_ok=True)

    # Red phase: the fast module does not exist yet -> clear exit 2.
    try:
        import mppi_fast_planner  # noqa: F401
    except ImportError:
        print("RED PHASE: scripts/mppi_fast_planner.py is missing; "
              "planner_name='mppi_fast' is not implemented yet. This benchmark "
              "is the red gate of plan mppi_fast_profile.md (exit 2).",
              file=sys.stderr, flush=True)
        return 2

    mount, params = _V2._extract_live_config(core)
    cdir = _V2._V1.find_captures_dir()
    print(f"MPPI-fast full-process() runtime gate "
          f"(results -> {out_dir})", flush=True)
    print(f"  captures dir: {cdir}", flush=True)
    print(f"  gate: median < {GATE_MEDIAN_MS} ms and p95 < {GATE_P95_MS} ms "
          f"per capture AND pooled; time_budget_ms 40.0 active",
          flush=True)

    if not args.no_self_pin:
        print(f"  self-pin: {sorted(_ensure_pin(PIN_CORES))}", flush=True)
    if not args.no_self_nice:
        print(f"  self-nice: {_ensure_nice()}", flush=True)

    # ---- load condition ----------------------------------------------------
    synth = _SyntheticLoad() if args.load_mode in (
        "synthetic_equiv", "auto") else None
    load_mode = args.load_mode
    if load_mode == "auto":
        pids = _gzsim_pids()
        load_mode = "four_sims" if len(pids) >= 4 else "synthetic_equiv"
        print(f"  auto: {len(pids)} gz-sim-main PIDs visible -> "
              f"{load_mode}", flush=True)
    if load_mode == "four_sims":
        pids = _gzsim_pids()
        if len(pids) < 4:
            print(f"load_mode=four_sims requires >= 4 gz-sim-main PIDs; "
                  f"only {len(pids)} visible ({pids}). Start the official "
                  f"4-sim measurement window or use --load-mode "
                  f"synthetic_equiv / pause.", file=sys.stderr, flush=True)
            return 2
    if synth is not None and load_mode == "synthetic_equiv":
        synth.start()
        print(f"  synthetic workers: {synth.pids}", flush=True)
    load_entries: list = []
    if load_mode in ("four_sims", "synthetic_equiv"):
        load_entries.append(synth.record("start") if synth
                              else {"label": "start", "loadavg": _loadavg(),
                                     "gzsim_pids": _gzsim_pids(),
                                     "worker_pids": None,
                                     "worker_busy_pct": None})

    # ---- replay (gated arm, paired arm under the SAME load window) ----------
    print("  captures (one fresh ControllerCore(planner_name='mppi_fast'), "
          "live node params):", flush=True)
    res = _replay("mppi_fast", mount, params, cdir)
    res2 = None
    if args.compare_mppi:
        print("  paired replay (planner_name='mppi', same load window):",
              flush=True)
        res2 = _replay("mppi", mount, params, cdir)
    if synth is not None:
        load_entries.append(synth.record("after_captures"))
        synth.stop()

    # ---- optional paired old arm --------------------------------------------
    compare = None
    if res2 is not None:
        compare = {
            name: _percentiles(v) for name, v in res2["wall"].items()
        }
        compare["overall"] = _percentiles(
            [x for xs in res2["wall"].values() for x in xs])
        compare["counters"] = res2["counters"]

    # ---- gate ---------------------------------------------------------------
    captures: dict = {}
    overall_wall: list = []
    overall_mp: list = []
    for name in _CAPTURE_ORDER:
        overall_wall += res["wall"][name]
        overall_mp += res["mp_ms"][name]
        captures[name] = {
            "process_wall_ms": _percentiles(res["wall"][name]),
            "planner_internal_ms": _percentiles(res["mp_ms"][name]),
        }
    captures["overall"] = {
        "process_wall_ms": _percentiles(overall_wall),
        "planner_internal_ms": _percentiles(overall_mp),
    }
    # The test re-checks these exact keys (plan §7 gate constants):
    for blk in captures.values():
        blk["n"] = blk["process_wall_ms"]["n"]
        blk["median_ms"] = blk["process_wall_ms"]["median_ms"]
        blk["p95_ms"] = blk["process_wall_ms"]["p95_ms"]
        blk["p99_ms"] = blk["process_wall_ms"]["p99_ms"]
        blk["max_ms"] = blk["process_wall_ms"]["max_ms"]

    problems = []
    for name in _CAPTURE_ORDER + ("overall",):
        blk = captures[name]
        if blk["n"] == 0:
            problems.append(f"{name}: no frames")
            continue
        if blk["median_ms"] >= GATE_MEDIAN_MS:
            problems.append(f"{name} median {blk['median_ms']:.3f} "
                             f">= {GATE_MEDIAN_MS}")
        if blk["p95_ms"] >= GATE_P95_MS:
            problems.append(f"{name} p95 {blk['p95_ms']:.3f} "
                             f">= {GATE_P95_MS}")
    n_total = int(sum(blk["n"] for blk in
                       (captures[n] for n in _CAPTURE_ORDER)))
    if n_total != N_FRAMES_EXPECTED:
        problems.append(f"n_frames_total {n_total} != {N_FRAMES_EXPECTED}")
    budget_ms = float(res["budget_ms"])
    if budget_ms != 40.0:
        problems.append(f"time_budget_ms {budget_ms} != 40.0 (must stay "
                        f"active)")
    gate_green = not problems

    report = {
        "package": "acorn_racer_swarm",
        "gate": "mppi_fast full process() wall time",
        "gate_median_ms": GATE_MEDIAN_MS,
        "gate_p95_ms": GATE_P95_MS,
        "commit": _V2._V1._git_head(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "n_cpu": os.cpu_count(),
        "env": {k: os.environ.get(k) for k in _THREAD_ENV},
        "affinity": sorted(_affinity_mask()) or sorted(PIN_CORES),
        "nice": _ensure_nice() if not args.no_self_nice else None,
        "load_mode": load_mode,
        "load": load_entries,
        "captures": captures,
        "n_frames_total": n_total,
        "time_budget_ms": budget_ms,
        "counters": res["counters"],
        "mp_dg_share": (res["counters"]["degraded_frames"] /
                         max(1, n_total)),
        "rss_kb_max": res["rss_kb_max"],
        "compare_mppi": compare,
        "gate_problems": problems,
        "pass": gate_green,
        "total_s": round(time.perf_counter() - t0, 1),
    }

    def _row(label: str, blk: dict) -> str:
        w = blk["process_wall_ms"]
        m = blk["planner_internal_ms"]
        return "  ".join((
            f"{label:<36s}",
            f"{w['n']:<7d}",
            f"{w['median_ms']:<8.2f}",
            f"{w['p95_ms']:<8.2f}",
            f"{w['max_ms']:<8.2f}",
            f"{m['median_ms']:<8.2f}",
            f"{m['p95_ms']:<8.2f}",
            f"{m['max_ms']:<8.2f}"))

    header = ("name", "frames", "wall_med_ms", "wall_p95_ms", "wall_max_ms",
              "mp_med_ms", "mp_p95_ms", "mp_max_ms")
    table = "\n".join(
        ["  ".join(f"{h:<{w}s}" for h, w in
                   [(header[0], 36), (header[1], 7), (header[2], 8),
                    (header[3], 8), (header[4], 8), (header[5], 8),
                    (header[6], 8), (header[7], 8)]),
         "-" * 96]
        + [_row(name, captures[name]) for name in _CAPTURE_ORDER +
           ("overall",)])
    txt = (
        "MPPI-fast full-process() runtime gate\n"
        "====================================\n"
        f"commit {report['commit']}  python {report['python']}  "
        f"numpy {report['numpy']}  cpu {report['cpu']}  "
        f"n_cpu {report['n_cpu']}\n"
        f"env: {', '.join(f'{k}={v}' for k, v in report['env'].items() if v)}"
        f"  affinity {report['affinity']}  nice {report['nice']}\n"
        f"load_mode: {load_mode}  load entries: "
        f"{len(load_entries)}\n"
        + "\n".join(f"  {e['label']}: loadavg {e.get('loadavg')} "
                   f"gzsim {len(e.get('gzsim_pids') or [])} "
                   f"worker_busy {e.get('worker_busy_pct')}"
                   for e in load_entries) + "\n\n"
        f"gate: per capture AND pooled median < {GATE_MEDIAN_MS} ms and "
        f"p95 < {GATE_P95_MS} ms; full process() wall time, "
        f"{n_total} frames, budget 40 ms active\n\n"
        f"{table}\n\n"
        f"counters: {report['counters']}\n"
        f"mp_dg share: {report['mp_dg_share']:.4f}   "
        f"rss_kb_max: {report['rss_kb_max']}\n\n"
        f"PASS/FAIL: {'PASS' if gate_green else 'FAIL'}"
        + (f"  problems: {problems}" if problems else "")
        + f"\ntotal: {report['total_s']} s\n"
    )

    json_path = out_dir / "runtime_fast.json"
    json_path.write_text(json.dumps(report, indent=2))
    txt_path = out_dir / "runtime_fast.txt"
    txt_path.write_text(txt)
    print()
    print(txt)
    print(f"wrote {json_path} and {txt_path}")
    return 0 if gate_green else 1


if __name__ == "__main__":
    raise SystemExit(main())
