#!/usr/bin/env python3
"""Smoke test: diagonal identity between the baseline single-arc scorer
and the bi-arc scorer, plus gate-mask and choice comparison.  Offline,
pinned CPU (nice -n19 taskset -c 4-11, single-threaded BLAS).

Identity contract (see biarc_experiment.md):
* free distance: bit-exact (1e-12) on every diagonal entry (k1=k2=k) and
  for the straight candidate (gate input);
* scores: bit-exact on every NON-flat diagonal;
* flat row (k1 = arange "zero" 3.33e-16, k2 its zero): the two-arc
  composition deviates from the baseline straight shortcut by ~1e-15 m,
  which can flip one 0.1 m balance cell per checkpoint; bounded
  knife-edge tolerated up to w*0.15 (w = plan_balance_weight), counted;
* start-gate flag sg from choose_biarc must equal the sg the baseline
  planner actually used on the same frame (state sampled at the same
  point: inside the command_from_obstacles wrapper, before the behavior
  step latches _seg_start_done);
* choice comparison: bi-arc chosen k1 vs baseline chosen k (informational;
  the candidate sets differ, 29 vs 29x9, so mismatches are expected).

Choice arrays are saved to biarc_out/smoke.npz for the breakdown.
"""
from __future__ import annotations

import gc
import sys
import time

import numpy as np

import biarc_core
import biarc_harness as H


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def main(n_frames: int = 150, which: str = "clouds_900.npz"):
    core, planner_mod, mount, params = H.load_variant("biarc_smoke")
    ctrl = H.make_controller(core, mount, params)
    k1s, k2s = biarc_core.biarc_grids(params.plan_k_max,
                                      params.plan_k_step)
    diag_i = [int(np.argmin(np.abs(k1s - v))) for v in k2s]
    i0 = int(np.argmin(np.abs(k1s)))
    j0 = int(np.argmin(np.abs(k2s)))

    frames = H.load_capture(H.DIAG / which)[0]
    frames = frames[:n_frames]

    # --- seam capture: wrap the exact functions the baseline ArcPlanner
    # calls, at the exact point the chain pass uses (inside
    # command_from_obstacles, before behavior.step mutates seg state).
    scored: list = []
    orig_score = planner_mod.plan_corridor_arcs
    t_base = 0.0

    def score_wrap(obstacles, p):
        nonlocal t_base
        t0 = time.perf_counter()
        r = orig_score(obstacles, p)
        t_base += time.perf_counter() - t0
        scored.append(r)
        return r

    planner_mod.plan_corridor_arcs = score_wrap
    captured: list = []
    orig_cmd = planner_mod.command_from_obstacles

    def cmd_wrap(c, obstacles, now, path_distance: float = 0.0):
        res = orig_cmd(c, obstacles, now, path_distance=path_distance)
        sg = c.last_debug.get("sg", 0)
        if obstacles.size and obstacles.shape[0]:
            k1, k2, fb, sg2 = biarc_core.choose_biarc(
                obstacles, params, c=c, path_distance=path_distance)
            choice = (k1, k2, fb, sg2)
        else:
            choice = None
        captured.append((obstacles, path_distance, res, sg, choice))
        return res

    planner_mod.command_from_obstacles = cmd_wrap
    pose = np.zeros(3)
    path_distance = 0.0
    last_odom = None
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
        ctrl.process(fr["xyz"], float(fr["t"]), pose=pose,
                     path_distance=path_distance)
        del fr
    gc.collect()
    log("chained %d frames, captured %d obstacle sets"
        % (n_frames, len(captured)))

    w = params.plan_balance_weight
    flat_bound = w * 0.15  # all-three-checkpoint worst case
    worst = 0
    worst_i = -1
    n_gates = 0
    n_empty = 0
    n_diag_exact = 0
    n_diag_checked = 0
    n_flat_flip = 0
    max_flat_ds = 0.0
    max_diff_free = 0.0
    n_choice_total = 0
    n_choice_match = 0
    n_match_diag = 0
    n_match_off = 0
    t_biarc = 0.0
    k1c = np.zeros(len(captured))
    k2c = np.zeros(len(captured))
    kbc = np.zeros(len(captured))
    sgc = np.zeros(len(captured), dtype=np.int8)
    sg2c = np.zeros(len(captured), dtype=np.int8)
    si = 0
    for fi, (obs, pdist, res, sg, choice) in enumerate(captured):
        if obs.size == 0 or obs.shape[0] == 0:
            n_empty += 1
            continue
        curv, free, scores = scored[si]
        si += 1
        if choice is None:
            log("CAPTURE BUG frame %d" % fi)
            sys.exit(1)
        k1, k2, fb, sg2 = choice
        if obs.shape[0] > worst:
            worst = obs.shape[0]
            worst_i = fi
        t0 = time.perf_counter()
        free2d, scores2d, bal = biarc_core.plan_biarcs(obs, params, k1s, k2s)
        t_biarc += time.perf_counter() - t0
        for d, i in enumerate(diag_i):
            j = d
            df = abs(free2d[i, j] - free[i])
            ds = abs(scores2d[i, j] - scores[i])
            max_diff_free = max(max_diff_free, df)
            n_diag_checked += 1
            if df > 1e-12:
                log("MISMATCH free frame %d k=%.4f: df %.3e"
                    % (fi, curv[i], df))
                sys.exit(1)
            if i == i0:
                # flat row: bounded knife-edge tolerated
                if ds > flat_bound + 1e-9:
                    log("MISMATCH flat-row score frame %d k=%.4f: "
                        "ds %.3e" % (fi, curv[i], ds))
                    sys.exit(1)
                if ds > 1e-12:
                    n_flat_flip += 1
                    max_flat_ds = max(max_flat_ds, ds)
            else:
                if ds > 1e-12:
                    log("MISMATCH score frame %d k=%.4f: ds %.3e"
                        % (fi, curv[i], ds))
                    sys.exit(1)
                n_diag_exact += 1
        # straight-free gate input identity (gate uses the middle
        # candidate: baseline free[14] vs bi-arc free[i0, j0])
        if abs(free2d[i0, j0] - free[i0]) > 1e-12:
            log("MISMATCH straight free frame %d" % fi)
            sys.exit(1)
        # gate flag identity at the same state point
        if sg2 != sg:
            log("GATE MISMATCH frame %d sg=%r sg2=%r k1=%.4f"
                % (fi, sg, sg2, k1))
            sys.exit(1)
        if sg:
            n_gates += 1
        g = ctrl.start_escape_guard
        if sg:
            mask = np.abs(curv) <= g.start_gate_max_curv
            base_i = int(np.argmax(np.where(mask, scores, -np.inf)))
        else:
            base_i = int(np.argmax(scores))
        n_choice_total += 1
        k1c[fi] = k1
        k2c[fi] = k2
        kbc[fi] = curv[base_i]
        sgc[fi] = sg
        sg2c[fi] = sg2
        if abs(k1 - curv[base_i]) < 1e-9:
            n_choice_match += 1
            if abs(k1 - k2) < 1e-9:
                n_match_diag += 1
            else:
                n_match_off += 1
        del obs
    out = H.OUT / "smoke.npz"
    np.savez(out, k1=k1c, k2=k2c, kb=kbc, sg=sgc, sg2=sg2c)
    log("smoke: diagonal: %d/%d non-flat entries bit-exact; flat row %d "
        "knife-edge flips, max|ds|=%.3e (bound %.3e); max|dfree|=%.3e"
        % (n_diag_exact, n_diag_checked, n_flat_flip,
           max_flat_ds, flat_bound, max_diff_free))
    log("smoke: choice k1 match baseline: %d/%d (gates %d); of matches "
        "diag %d / off-diag %d -> %s"
        % (n_choice_match, n_choice_total, n_gates, n_match_diag,
           n_match_off, out))
    log("smoke: worst frame %d obstacles; plan_biarcs wall %d x %.1f us; "
        "plan_corridor_arcs wall %d x %.1f us"
        % (worst, n_frames - n_empty, 1e6 * t_biarc / max(1, n_frames),
           n_frames - n_empty, 1e6 * t_base / max(1, n_frames)))
    log("smoke OK")


if __name__ == "__main__":
    main()
