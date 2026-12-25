#!/usr/bin/env python3
"""Fallback / open / degraded breakdown of the MPPI arms over the captures.

Plan ``mppi_fast_profile.md`` §5: every cloud frame of the four real
captures (2564 total) is partitioned exactly once per planner:

    no_cloud + open + issued + fallback == 2564

* ``open``    -- empty cloud, fast path (the arc open-space path issues);
* ``issued``  -- MPPI solution issued (reason ``ok`` / ``partial_horizon``);
* ``fallback``-- MPPI fell back to the RAW arc takeover (reason
  ``no_valid`` / ``too_few_valid``);
* ``no_cloud``-- behavior NO_CLOUD (``last_mppi is None``).

Reported per planner (``mppi`` and ``mppi_fast``):

* the partition above (``partition_ok``), the reason histogram (all
  known reasons, ``too_few_valid`` expected 0 at ``min_valid=1``);
* ``timeout_cause`` = fallback frames whose reason is NOT
  ``no_valid``/``too_few_valid`` (there is no timeout fallback in the
  code; expected 0);
* ``mp_fb`` cumulative-counter delta consistency vs the per-frame hook
  (delta == 1 exactly on fallback frames, 0 elsewhere);
* ``degraded`` frames, the ``degraded & fallback`` overlap, ``mp_ms``
  percentiles, the behavior-path (safety regime) table and the
  ``fallback & override`` count -- safety is reported separately and is
  NOT a cause of the arc takeovers;
* optional dense probe (``--probe``): each ``no_valid`` frame is
  classified against an exact executed-window (0.1 s + 1 step) test:

  - ``warmstart_faehig``    -- a stored pre-frame warm-start candidate is
    body-clear in the window without re-noise, but the re-noised/selected
    population rejected it;
  - ``behebbar``            -- the dense probe (``--probe-n`` fresh draws,
    same distribution as the planner, plus the deterministic arcs/pivots)
    finds a body-clear candidate: 480 samples were too thin there;
  - ``not_proven_behebbar``  -- the dense probe lands within 1 mm of the
    margin (listed with its numbers, not guessed);
  - ``notwendig``            -- nothing in the dense probe is body-clear:
    the arc takeover is physically required (corridor/heading entry).

  Clearance is the brute-force TRUE point distance (chunked), never a
  grid lower bound; margin = ``path_half_width - 1e-9``.  The probe is
  read-only (a transient read wrapper on ``plan`` captures the pre-frame
  warm population; production code is untouched) and runs with the
  PRODUCTION budget on (the classification is about the candidates, not
  the budget).

Read-only: nothing is written into the controller, ``behavior.py`` is not
touched, no Gazebo/ROS.  Writes ``fallback_breakdown.json`` + ``.txt``
under the results dir (``$ACORN_MPPI_FAST_RESULTS_DIR``; default
``mppi_fast``; fallback
``test/results/mppi_fast``).

Exit 0 (report written), 2 when the fast module is missing (red phase --
the ``mppi`` block is still reported, ``mppi_fast`` is marked
``module_missing``).

Run (single-thread env set inside; pin externally as
``nice -n 19 taskset -c 4-11``):

    python3 test/diag_mppi_fallback_breakdown.py            # partition only
    python3 test/diag_mppi_fallback_breakdown.py --probe --probe-n 2400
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


_V2 = _load_char("acorn_mppi_fast_diag_v2",
                _CHAR_DIR / "replay_reference_v2.py")
_CAPTURE_LOADER = _V2._V1._CAPTURE_LOADER
_CAPTURE_ORDER = _V2.CAPTURE_ORDER

N_FRAMES_EXPECTED = 2564
KNOWN_REASONS = ("open", "ok", "partial_horizon", "no_valid",
                 "too_few_valid")
NEAR_MARGIN_M = 1e-3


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


def _pct(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {"n": int(a.size), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(a.max())}


def _true_clearances_exec(planner, ctrls: np.ndarray, obs: np.ndarray,
                          exec_steps: int) -> np.ndarray:
    """Brute-force TRUE min clearance (m) per candidate (N, K, 2) over the
    EXECUTED window of the planner's own rollout (chunked, exact point
    distance; never a grid lower bound)."""
    mp = planner.mp
    vp, wp = planner._project(np.asarray(ctrls[:, :, 0]),
                              np.asarray(ctrls[:, :, 1]))
    ctrl_p = np.stack((vp, wp), axis=2)
    pos, yaw = planner._rollout(ctrl_p)
    cos_t = np.cos(yaw[:, :exec_steps])
    sin_t = np.sin(yaw[:, :exec_steps])
    bx = pos[:, :exec_steps, 0]
    by = pos[:, :exec_steps, 1]
    px = np.stack((bx, bx + mp.nose_m * cos_t,
                   bx - mp.rear_m * cos_t), axis=2)     # (N, S, 3)
    py = np.stack((by, by + mp.nose_m * sin_t,
                   by - mp.rear_m * sin_t), axis=2)
    pts = np.stack((px, py), axis=2).reshape(-1, 2)
    obs = np.asarray(obs, dtype=np.float64)
    d2 = np.full(len(pts), np.inf)
    for i in range(0, obs.shape[0], 64):
        ch = obs[i:i + 64]
        d2 = np.minimum(d2, ((pts[:, None, :] - ch[None, :, :]) ** 2
                             ).sum(axis=2).min(axis=1))
    return np.sqrt(d2).reshape(ctrls.shape[0], -1).min(axis=1)


def _dense_probe_candidates(planner, ref_w: float, n_probe: int) -> np.ndarray:
    """n_probe fresh candidates (the planner's own fresh distribution:
    v uniform over [0, v_max], two-scale omega noise) plus the deterministic
    curvature arcs and in-place pivots -- same construction as plan()."""
    mp = planner.mp
    p = planner.p
    ctrl = np.empty((n_probe, mp.n_ctrl, 2))
    rng = np.random.default_rng(mp.rng_seed + 99999)  # probe-only stream
    sc = np.asarray(mp.fresh_seg_scale, dtype=np.float64)
    sc = np.concatenate(
        (sc, np.ones(max(0, mp.n_ctrl - sc.shape[0]))))[:mp.n_ctrl]
    sc = np.maximum(sc, 1.0)
    ctrl[:, :, 0] = rng.uniform(0.0, mp.v_max, size=(n_probe, mp.n_ctrl))
    ctrl[:, :, 1] = rng.normal(ref_w, mp.noise_sigma_omega * sc[None, :],
                               size=(n_probe, mp.n_ctrl))
    # deterministic arcs (max-speed and low-speed variants)
    for j, k in enumerate(planner._arc_kappas):
        if j >= n_probe:
            break
        vw = max(0.0, min(mp.v_max,
                          mp.v_max - p.k_outer_wheel * abs(k * mp.v_max)))
        ctrl[j, :, 0] = vw
        ctrl[j, :, 1] = k * vw
    for j, k in enumerate(planner._arc_kappas):
        jj = n_probe // 2 + j
        if jj >= n_probe:
            break
        ctrl[jj, :, 0] = mp.low_arc_speed
        ctrl[jj, :, 1] = k * mp.low_arc_speed
    # in-place pivots
    for j, pv in enumerate((0.0, mp.pivot_speed)):
        for sgn in (1.0, -1.0):
            jj = n_probe - 8 + j * 2 + (0 if sgn > 0 else 1)
            if jj < 0 or jj >= n_probe:
                continue
            ctrl[jj, :, 0] = pv
            ctrl[jj, :, 1] = sgn * mp.omega_max
    vp, wp = planner._project(ctrl[:, :, 0], ctrl[:, :, 1])
    ctrl[:, :, 0] = vp
    ctrl[:, :, 1] = wp
    return ctrl


def _replay_planner(planner_name: str, mount, params, cdir: Path,
                    probe: bool, probe_n: int, say=print) -> dict:
    """One fresh core of ``planner_name`` over all four captures with
    per-frame bookkeeping; on fallback frames, capture the pre-frame warm
    population (transient read wrapper on plan) for the dense probe."""
    if planner_name == "mppi":
        ctrl = core.ControllerCore(mount, params, planner_name="mppi")
        mod = "mppi"
    else:
        ctrl = core.ControllerCore(mount, params, planner_name="mppi_fast")
        mod = "mppi_fast"
    pl = ctrl._mppi_planner
    exec_steps = max(1, int(round(0.1 / pl.mp.dt_s))) + 1
    margin = params.path_half_width - 1e-9

    frames = []
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
    cap_probe = None
    if probe:
        orig_plan = pl.plan

        def cap_plan(obstacles, *a, **k):
            nonlocal cap_probe
            pre_pop = pl._pop
            res = orig_plan(obstacles, *a, **k)
            if res["fallback"]:
                cap_probe = {"pre_pop": pre_pop, "res": res}
            return res
        pl.plan = cap_plan

    try:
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
                t = float(fr["t"])
                pre = {"ground_coeff": (ctrl.ground_coeff.copy()
                                        if ctrl.ground_coeff is not None
                                        else None),
                       "good_ground_streak": ctrl.good_ground_streak,
                       "prev_kappa": ctrl.prev_kappa,
                       "last_command": ctrl.last_command}
                v, w = ctrl.process(fr["xyz"], t, pose=pose,
                                     path_distance=path_distance)
                lm = ctrl.last_mppi
                rec = {"name": name, "t": t, "pre": pre,
                       "no_cloud": not isinstance(lm, dict)}
                if rec["no_cloud"]:
                    frames.append(rec)
                    continue
                rec.update({
                    "reason": str(lm["reason"]),
                    "issued": bool(lm["issued"]),
                    "fallback": bool(lm["fallback"]),
                    "n_valid": int(lm["n_valid"]),
                    "degraded": bool(lm["degraded"]),
                    "mp_ms": float(lm["elapsed_ms"]),
                    "mp_fb": int(ctrl.last_debug.get("mp_fb", 0)),
                    "behavior_path": ctrl.last_behavior_path,
                })
                if rec["fallback"] and probe:
                    per = _V2._perception_mirror(core, ctrl, fr["xyz"], pre)
                    obs = per["obstacles"]
                    pb = cap_probe
                    n_warm = int(pb["res"]["diag"].get("n_warm", 0)) \
                        if pb else 0
                    best_warm = float("-inf")
                    if pb is not None and pb["pre_pop"] is not None \
                            and pb["pre_pop"].shape[0] > 0:
                        best_warm = float(_true_clearances_exec(
                            pl, np.asarray(pb["pre_pop"]), obs,
                            exec_steps).max())
                    dense = _dense_probe_candidates(pl,
                                                    pre["last_command"][1],
                                                    probe_n)
                    best_dense = float("-inf")
                    for i in range(0, dense.shape[0], 240):
                        best_dense = max(
                            best_dense,
                            float(_true_clearances_exec(
                                pl, dense[i:i + 240], obs,
                                exec_steps).max()))
                    if best_warm >= margin:
                        cls = "warmstart_faehig"
                    elif best_dense >= margin:
                        cls = "behebbar"
                    elif best_dense >= margin - NEAR_MARGIN_M:
                        cls = "not_proven_behebbar"
                    else:
                        cls = "notwendig"
                    rec["probe"] = {
                        "classification": cls,
                        "warmstart_candidate_clearance":
                            round(best_warm, 6),
                        "dense_probe_clearance": round(best_dense, 6),
                        "n_warm": n_warm,
                        "n_obs": int(obs.shape[0]),
                        "guide_angle":
                            round(float(pb["res"]["diag"]
                                        .get("guide_angle", 0.0)), 4)
                            if pb else 0.0,
                        "bounded": bool(pb["res"]["diag"]
                                        .get("bounded", False))
                        if pb else False,
                    }
                    cap_probe = None
                frames.append(rec)
            say("  %-18s frames ok  %.1f s"
                % (name, time.perf_counter() - t_start), flush=True)
    finally:
        if probe:
            pl.plan = orig_plan
    return {"frames": frames, "planner": mod}


def _summarize(rep: dict) -> dict:
    frames = rep["frames"]
    out = {
        "planner": rep["planner"],
        "frames": len(frames),
        "open": 0, "issued": 0, "fallback": 0, "no_cloud": 0,
        "reasons": {r: 0 for r in KNOWN_REASONS},
        "degraded_frames": 0,
        "fallback_and_degraded": 0,
        "mp_ms": _pct([f["mp_ms"] for f in frames if "mp_ms" in f]),
        "behavior_regimes": {},
        "fallback_and_override": 0,
    }
    last_fb = 0
    fb_delta_bad = []
    for i, f in enumerate(frames):
        if f["no_cloud"]:
            out["no_cloud"] += 1
            continue
        r = f["reason"]
        out["reasons"][r] = out["reasons"].get(r, 0) + 1
        if f.get("degraded"):
            out["degraded_frames"] += 1
        if f.get("fallback"):
            out["fallback"] += 1
            if f.get("degraded"):
                out["fallback_and_degraded"] += 1
        elif f.get("issued"):
            out["issued"] += 1
        elif r == "open":
            out["open"] += 1
        else:
            out.setdefault("unclassified", 0)
            out["unclassified"] += 1
        d = f["mp_fb"] - last_fb
        last_fb = f["mp_fb"]
        if bool(f.get("fallback")) != (d == 1):
            fb_delta_bad.append((f["name"], f["t"], d))
        bp = f.get("behavior_path")
        if bp is not None:
            key = f"{bp[0]}/{bp[1]}"
            out["behavior_regimes"][key] = \
                out["behavior_regimes"].get(key, 0) + 1
            if f.get("fallback") and bp[1] not in (
                    "planner_open", "planner_stop", "planner_drive",
                    "hold_cancel"):
                out["fallback_and_override"] += 1
    out["partition_ok"] = (
        out["no_cloud"] + out["open"] + out["issued"] + out["fallback"]
        == len(frames) == N_FRAMES_EXPECTED)
    out["mp_fb_delta_consistent"] = not fb_delta_bad
    out["mp_fb_delta_bad_examples"] = fb_delta_bad[:5]
    out["timeout_cause"] = out["fallback"] \
        - out["reasons"].get("no_valid", 0) \
        - out["reasons"].get("too_few_valid", 0)
    cls_count = {}
    probe_rows = []
    for f in frames:
        pb = f.get("probe")
        if pb is None:
            continue
        cls_count[pb["classification"]] = \
            cls_count.get(pb["classification"], 0) + 1
        probe_rows.append({
            "capture": f["name"], "t": f["t"],
            "reason": f["reason"], "degraded": f["degraded"],
            "mp_ms": round(f["mp_ms"], 3), "n_valid": f["n_valid"],
            "n_obs": pb["n_obs"], "n_warm": pb["n_warm"],
            "guide_angle": pb["guide_angle"], "bounded": pb["bounded"],
            "classification": pb["classification"],
            "warmstart_candidate_clearance":
                pb["warmstart_candidate_clearance"],
            "dense_probe_clearance": pb["dense_probe_clearance"],
        })
    out["probe_classifications"] = cls_count
    out["probe_frames"] = probe_rows
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--probe", dest="probe", action="store_true",
                   help="run the dense probe on every fallback frame")
    g.add_argument("--no-probe", dest="probe", action="store_false")
    ap.add_argument("--probe-n", type=int, default=2400,
                    help="fresh candidates of the dense probe "
                         "(default 2400)")
    ap.add_argument("--planners", default="mppi,mppi_fast",
                    help="comma list (default both arms)")
    ap.add_argument("--out", default=None, help="results dir override")
    args = ap.parse_args()

    out_dir = (Path(args.out).expanduser() if args.out else _results_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    mount, params = _V2._extract_live_config(core)
    cdir = _V2._V1.find_captures_dir()
    print(f"fallback breakdown (results -> {out_dir})  "
          f"captures: {cdir}  probe: {args.probe} "
          f"(n={args.probe_n})", flush=True)

    have_fast = importlib.util.find_spec("mppi_fast_planner") is not None
    planners = [p for p in args.planners.split(",") if p
                in ("mppi", "mppi_fast")]
    blocks = {}
    for pname in planners:
        if pname == "mppi_fast" and not have_fast:
            print("  mppi_fast: MODULE MISSING (red phase) -- block "
                  "marked module_missing", flush=True)
            blocks["mppi_fast"] = {"module_missing": True}
            continue
        print(f"  replaying planner={pname} (2564 frames):", flush=True)
        t0 = time.perf_counter()
        rep = _replay_planner(pname, mount, params, cdir, args.probe,
                              args.probe_n)
        blocks[pname] = _summarize(rep)
        print(f"    {rep['planner']}: {time.perf_counter() - t0:.0f} s -> "
              f"open {blocks[pname]['open']} / issued "
              f"{blocks[pname]['issued']} / fallback "
              f"{blocks[pname]['fallback']} / no_cloud "
              f"{blocks[pname]['no_cloud']}  "
              f"partition_ok={blocks[pname]['partition_ok']}",
              flush=True)

    report = {
        "package": "acorn_racer_swarm",
        "commit": _V2._V1._git_head(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "env": {k: os.environ.get(k) for k in _THREAD_ENV},
        "probe": bool(args.probe),
        "probe_n": args.probe_n if args.probe else None,
        "margin_m": params.path_half_width,
        "loadavg": [round(x, 2) for x in os.getloadavg()],
        "planners": blocks,
    }

    def _blk_txt(name: str, b: dict) -> str:
        if b.get("module_missing"):
            return f"=== {name}: module missing (red phase) ===\n"
        lines = [
            f"=== {name} ===",
            f"frames {b['frames']}  open {b['open']}  issued "
            f"{b['issued']}  fallback {b['fallback']}  no_cloud "
            f"{b['no_cloud']}  partition_ok {b['partition_ok']}",
            "reasons: " + "  ".join(f"{k}={v}"
                                     for k, v in b["reasons"].items()),
            f"timeout_cause {b['timeout_cause']}  "
            f"mp_fb_delta_consistent {b['mp_fb_delta_consistent']}",
            f"degraded {b['degraded_frames']}  "
            f"fallback&degraded {b['fallback_and_degraded']}  "
            f"mp_ms med/p95/max {b['mp_ms']['median_ms']:.2f}/"
            f"{b['mp_ms']['p95_ms']:.2f}/{b['mp_ms']['max_ms']:.2f}",
            f"fallback&override {b['fallback_and_override']}  "
            "regimes: " + "  ".join(f"{k}={v}"
                                     for k, v in
                                     sorted(b["behavior_regimes"].items(),
                                            key=lambda kv: -kv[1])),
        ]
        if b["probe_classifications"]:
            lines.append("probe: " + "  ".join(f"{k}={v}"
                                                for k, v in
                                                b["probe_classifications"]
                                                .items()))
            lines.append("probe frames (capture t classification "
                         "clearances):")
            for r in b["probe_frames"]:
                lines.append(
                    "  %s %.3f %s warm=%8.4f dense=%8.4f  %s"
                    % (r["capture"], r["t"], r["classification"],
                       r["warmstart_candidate_clearance"],
                       r["dense_probe_clearance"],
                       "deg" if r["degraded"] else "   "))
        return "\n".join(lines) + "\n"

    txt = (
        f"fallback breakdown  commit {report['commit']}  "
        f"{report['date']}\n"
        f"python {report['python']}  numpy {report['numpy']}  "
        f"loadavg {report['loadavg']}\n\n"
        + "\n\n".join(_blk_txt(k, v) for k, v in blocks.items())
    )

    json_path = out_dir / "fallback_breakdown.json"
    json_path.write_text(json.dumps(report, indent=2))
    txt_path = out_dir / "fallback_breakdown.txt"
    txt_path.write_text(txt)
    print()
    print(txt)
    print(f"wrote {json_path} and {txt_path}")
    return 2 if not have_fast and "mppi_fast" in planners else 0


if __name__ == "__main__":
    raise SystemExit(main())
