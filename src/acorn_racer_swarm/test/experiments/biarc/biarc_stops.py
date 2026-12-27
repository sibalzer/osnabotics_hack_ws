#!/usr/bin/env python3
"""Bi-arc stop analysis (scratch, outside the repo).

Phases:
  detect  parse the 1 Hz run logs of the 20 recordings, apply the
          analysis/onset.py stop definition, estimate the log->recording
          time offset, dump stops.json
  chain   run ONE full-chain pass per recording through the v0.7
          controller (bit-exact baseline), with a side-car that scores
          the same frame's obstacle set with the bi-arc planner; keeps
          per-frame records for stop-window frames (0.3-1.5 s before
          each stop) and for the non-stop pool (|k_base| >= 0.03)
  stats   aggregate the gate statistics and write the result tables
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

import biarc_core
import biarc_harness as H


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------

def detect_phase():
    out = {}
    for rec, tag in H.RECORDINGS:
        key = H.key_of(rec, tag)
        logpath = H.REC / rec / "logs" / ("run_%s.log" % tag)
        if not logpath.is_file():
            log("%s: NO LOG at %s" % (key, logpath))
            out[key] = {"rec": rec, "tag": tag, "missing_log": True}
            continue
        P = H.parse_1hz_log(logpath)
        frames, man = H.load_rec_frames(rec, tag)
        stops = H.detect_stops(P)
        offset = P[0][0] - float(frames[0]["t"])
        ft = np.array([float(fr["t"]) for fr in frames])
        segs = H.seg_intervals(frames)
        gaps = [(round(float(a1), 2), round(float(b0), 2))
                for (a1, b0) in zip(ft[:-1], ft[1:]) if b0 - a1 > 1.0]
        out[key] = {
            "rec": rec, "tag": tag,
            "log": str(logpath.relative_to(H.REC)),
            "n_cmd": len(P),
            "n_frames": len(frames),
            "t_rec_span": [float(ft[0]), float(ft[-1])],
            "t_log_span": [float(P[0][0]), float(P[-1][0])],
            "offset_s": offset,
            "segments": [[round(a, 3), round(b, 3)] for a, b in segs],
            "gaps_gt_1s": gaps,
            "stops": [
                {"t_stop": t, "k_onset": k, "free_stop": fr, "lat_off": lat}
                for (t, k, fr, lat) in stops],
            "n_stops": len(stops),
        }
        log("%s: %d frames %.1f..%.1f s, %d stops, offset %.2f s, gaps %s"
            % (key, len(frames), float(ft[0]), float(ft[-1]), len(stops),
               offset, gaps))
        del frames
        gc.collect()
    (H.OUT / "stops.json").write_text(json.dumps(out, indent=1))
    log("detect DONE -> %s" % (H.OUT / "stops.json"))
    return out


# ---------------------------------------------------------------------------
# chain
# ---------------------------------------------------------------------------

def make_wrapper(planner_mod, rec_state):
    """Wrap the planner's command_from_obstacles: run the bit-exact
    baseline decision, then side-score the same obstacle set with the
    bi-arc planner and record the comparison.  The wrapper never touches
    any controller state the baseline did not already write, so the
    pass stays the bit-exact baseline run."""
    orig = planner_mod.command_from_obstacles
    p = biarc_core

    def wrapped(c, obstacles, now, path_distance=0.0):
        d = orig(c, obstacles, now, path_distance=path_distance)
        st = rec_state
        try:
            k1, k2, free_bi, sg = p.choose_biarc(
                obstacles, c.params, c=c, path_distance=path_distance)
        except Exception as exc:  # never break the baseline pass
            st["errors"] += 1
            if st["errors"] <= 3:
                log("side-car error: %r" % (exc,))
            k1 = k2 = free_bi = float("nan")
            sg = -1
        st["n_scored"] += 1
        t = float(now)
        in_win, sidx = st["window_of"](t)
        kb = float(d.best_kappa)
        if in_win:
            # The planner grid's "zero" curvature is the arange
            # accumulation 3.33e-16, not 0.0: treat |kb| < 1e-9 as
            # straight (operationalisation of the k_base == 0 bucket).
            kb_flag = 1 if abs(kb) >= 0.03 else 0
            if kb > 1e-9:
                inward = 1 if k1 >= kb + 0.05 else 0
            elif kb < -1e-9:
                inward = 1 if k1 <= kb - 0.05 else 0
            else:
                inward = 0
            straight_turn = 1 if (abs(kb) < 1e-9 and abs(k1) >= 0.05) \
                else 0
            st["stop_rows"].append((
                t, sidx, kb, k1, k2, float(d.best_free), free_bi,
                sg, abs(k1 - kb), kb_flag, inward, straight_turn))
        elif abs(kb) >= 0.03:
            st["pool_rows"].append((t, kb, k1, k2, sg, abs(k1 - kb)))
        return d

    return wrapped


def run_recording(rec, tag, stop_times, offset):
    key = H.key_of(rec, tag)
    core, planner_mod, mount, params = H.load_variant("biarc_chain_%s" % key)
    ctrl = H.make_controller(core, mount, params)

    frames, man = H.load_rec_frames(rec, tag)
    pd = H.path_prefix(frames)

    windows = [(ts - offset - H.STOP_WIN_BEFORE,
                ts - offset - H.STOP_WIN_AFTER) for ts in stop_times]

    def window_of(t):
        for i, (a, b) in enumerate(windows):
            if a <= t <= b:
                return True, i
        return False, -1

    st = {"errors": 0, "n_scored": 0,
          "stop_rows": [], "pool_rows": [], "window_of": window_of}

    planner_mod.command_from_obstacles = make_wrapper(planner_mod, st)
    pose = np.zeros(3)
    t0 = time.time()
    t_rec0 = t_recN = None
    for i, fr in enumerate(frames):
        odom = np.asarray(fr["odom"], dtype=float)
        if np.isfinite(odom).all():
            pose[0], pose[1], pose[2] = odom[0], odom[1], odom[2]
        if t_rec0 is None:
            t_rec0 = float(fr["t"])
        t_recN = float(fr["t"])
        ctrl.process(fr["xyz"], float(fr["t"]), pose=pose.copy(),
                     path_distance=float(pd[i]))
        if i % 400 == 0:
            gc.collect()
    n_frames = len(frames)
    wall = time.time() - t0
    del frames, pd
    gc.collect()

    stop_rows = np.array(st["stop_rows"], dtype=np.float64).reshape(-1, 12)
    pool_rows = np.array(st["pool_rows"], dtype=np.float64).reshape(-1, 6)
    outd = H.OUT / key
    outd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outd / "stop_rows.npz", **{
        "t": stop_rows[:, 0], "sidx": stop_rows[:, 1].astype(np.int64),
        "k_base": stop_rows[:, 2], "k_bi": stop_rows[:, 3],
        "k2_bi": stop_rows[:, 4], "free_base": stop_rows[:, 5],
        "free_bi": stop_rows[:, 6], "sg": stop_rows[:, 7].astype(np.int64),
        "jump": stop_rows[:, 8], "k003": stop_rows[:, 9].astype(np.int64),
        "inward": stop_rows[:, 10].astype(np.int64),
        "straight_turn": stop_rows[:, 11].astype(np.int64)})
    np.savez_compressed(outd / "pool_rows.npz", **{
        "t": pool_rows[:, 0], "k_base": pool_rows[:, 1],
        "k_bi": pool_rows[:, 2], "k2_bi": pool_rows[:, 3],
        "sg": pool_rows[:, 4].astype(np.int64), "jump": pool_rows[:, 5]})
    (outd / "summary.json").write_text(json.dumps({
        "rec": rec, "tag": tag, "key": key,
        "n_frames": n_frames, "n_scored": st["n_scored"],
        "n_stop_frames": int(stop_rows.shape[0]),
        "n_pool_frames": int(pool_rows.shape[0]),
        "side_car_errors": st["errors"],
        "t_rec_span": [t_rec0, t_recN],
        "wall_s": wall,
    }, indent=1))
    log("%s: %d frames, %d scored, %d stop-frames, %d pool-frames, "
        "%d side-car errors, %.0f s"
        % (key, n_frames, st["n_scored"], int(stop_rows.shape[0]),
           int(pool_rows.shape[0]), st["errors"], wall))


def chain_phase():
    stops_all = json.loads((H.OUT / "stops.json").read_text())
    n_done = 0
    for rec, tag in H.RECORDINGS:
        key = H.key_of(rec, tag)
        s = stops_all.get(key, {})
        if s.get("missing_log"):
            continue
        run_recording(rec, tag, [d["t_stop"] for d in s["stops"]],
                      s["offset_s"])
        n_done += 1
    log("chain DONE (%d recordings)" % n_done)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def window_coverage(win_a, win_b, segments):
    """'full' when the whole window lies inside one coverage segment,
    'none' when no segment overlaps it, else 'partial'."""
    if not segments:
        return "none"
    covers = [a <= win_a and win_b <= b for (a, b) in segments]
    if any(covers):
        return "full"
    touches = [a < win_b and win_a < b for (a, b) in segments]
    return "partial" if any(touches) else "none"


def stats_phase():
    stops_all = json.loads((H.OUT / "stops.json").read_text())
    per_rec = []
    tot = {
        "n_stops": 0, "n_stops_full": 0, "n_stops_partial": 0,
        "n_stops_none": 0,
        "n_stop_frames": 0, "n_stop_frames_knonzero": 0,
        "n_stop_frames_incurve": 0,
        "n_inward": 0, "n_inward_incurve": 0,
        "n_straight_turn": 0,
        "n_pool": 0, "n_pool_jump": 0, "n_sub": 0, "n_sub_jump": 0,
    }
    sub_by_key = {}
    for rec, tag in H.RECORDINGS:
        key = H.key_of(rec, tag)
        d = H.OUT / key
        sp = d / "stop_rows.npz"
        po = d / "pool_rows.npz"
        s = stops_all.get(key, {})
        if s.get("missing_log") or not sp.is_file():
            continue
        z = np.load(sp)
        t = z["t"]; sidx = z["sidx"]; k_base = z["k_base"]
        k_bi = z["k_bi"]; k003 = z["k003"]; inward = z["inward"]
        straight = z["straight_turn"]
        pz = np.load(po)
        segs = [tuple(x) for x in s["segments"]]
        off = s["offset_s"]
        row = {
            "key": key, "rec": rec, "tag": tag,
            "n_stops": int(s.get("n_stops", 0)),
            "n_stop_frames": int(t.size),
            "n_pool": int(pz["t"].size),
        }
        per_stop = []
        for i in range(int(s.get("n_stops", 0))):
            ts = s["stops"][i]["t_stop"]
            w_a = ts - off - H.STOP_WIN_BEFORE
            w_b = ts - off - H.STOP_WIN_AFTER
            cov = window_coverage(w_a, w_b, segs)
            m = sidx == i
            n = int(m.sum())
            entry = {"i": i, "t_stop": ts,
                     "k_onset": s["stops"][i]["k_onset"],
                     "free_stop": s["stops"][i]["free_stop"],
                     "coverage": cov, "n_frames": n}
            if n:
                kb = k_base[m]
                entry.update({
                    "k_base_med": round(float(np.median(kb)), 4),
                    "k_bi_med": round(float(np.median(k_bi[m])), 4),
                    "n_inward": int(inward[m].sum()),
                    "inward_rate": round(float(inward[m].mean()), 4),
                    "n_incurve": int(k003[m].sum()),
                    "n_inward_incurve": int(((inward[m] > 0)
                                             & (k003[m] > 0)).sum()),
                })
            per_stop.append(entry)
        row["stops"] = per_stop
        row["n_stops_full"] = sum(1 for p in per_stop if p["coverage"] == "full")
        row["n_stops_partial"] = sum(1 for p in per_stop
                                    if p["coverage"] == "partial")
        row["n_stops_none"] = sum(1 for p in per_stop
                                  if p["coverage"] == "none")
        # pooled stats over all recorded stop-window frames; "k != 0"
        # means |k_base| >= 1e-9 (grid "zero" is the arange 3.33e-16)
        m_nonzero = np.abs(k_base) >= 1e-9
        row["pooled_inward_rate_knonzero"] = (
            round(float(inward[m_nonzero].mean()), 4)
            if m_nonzero.sum() else None)
        # mask arithmetic must stay bool (bool & int64 yields an int
        # index array, not a mask)
        m_coh = m_nonzero & (k003 > 0)
        row["pooled_inward_rate_incurve"] = (
            round(float(inward[m_coh].mean()), 4) if m_coh.sum() else None)
        row["pooled_inward_rate_incurve_n"] = int(m_coh.sum())
        row["n_straight_turn"] = int(straight.sum())
        # pool jump statistics (non-stop frames with |k_base| >= 0.03)
        pool_jump = pz["jump"]
        row["pool_jump_rate_all"] = (
            round(float((pool_jump > 0.1).mean()), 4)
            if pool_jump.size else None)
        n_sub = int(m_coh.sum())
        row["n_sub"] = int(min(n_sub, pool_jump.size))
        if pool_jump.size and row["n_sub"] > 0 \
                and pool_jump.size > row["n_sub"]:
            rng = np.random.default_rng(H.SEED)
            sub = rng.choice(pool_jump.size, size=row["n_sub"],
                            replace=False)
            row["sub_jump_rate"] = round(
                float((pool_jump[sub] > 0.1).mean()), 4)
            sub_by_key[key] = sub
        else:
            row["sub_jump_rate"] = (
                round(float((pool_jump > 0.1).mean()), 4)
                if pool_jump.size else None)
            sub_by_key[key] = np.arange(pool_jump.size)
        per_rec.append(row)
        tot["n_stops"] += int(s.get("n_stops", 0))
        tot["n_stops_full"] += row["n_stops_full"]
        tot["n_stops_partial"] += row["n_stops_partial"]
        tot["n_stops_none"] += row["n_stops_none"]
        tot["n_stop_frames"] += int(t.size)
        tot["n_stop_frames_knonzero"] += int(m_nonzero.sum())
        tot["n_stop_frames_incurve"] += int(m_coh.sum())
        tot["n_inward"] += int(inward[m_nonzero].sum())
        tot["n_inward_incurve"] += int(inward[m_coh].sum())
        tot["n_straight_turn"] += int(straight.sum())
        tot["n_pool"] += int(pool_jump.size)
        tot["n_pool_jump"] += int((pool_jump > 0.1).sum())
        tot["n_sub"] += int(row["n_sub"])
        sub = sub_by_key[key][:row["n_sub"]]
        if sub.size:
            tot["n_sub_jump"] += int((pool_jump[sub] > 0.1).sum())

    res = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": H.SEED,
        "window_s_before_stop": H.STOP_WIN_BEFORE,
        "window_s_after_stop_window_edge": H.STOP_WIN_AFTER,
        "total": tot,
        "records": per_rec,
    }
    (H.OUT / "stats.json").write_text(json.dumps(res, indent=1))
    log("stats: %s" % json.dumps(tot))
    for r in per_rec:
        log("%s: stops=%d(full %d/partial %d/none %d) stopframes=%d "
            "incurve=%d inwardAll=%s inwardIncurve=%s pool=%d jumpAll=%s "
            "sub=%d subJump=%s"
            % (r["key"], r["n_stops"], r["n_stops_full"],
               r["n_stops_partial"], r["n_stops_none"], r["n_stop_frames"],
               r["pooled_inward_rate_incurve_n"],
               r["pooled_inward_rate_knonzero"],
               r["pooled_inward_rate_incurve"], r["n_pool"],
               r["pool_jump_rate_all"], r["n_sub"], r["sub_jump_rate"]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["detect", "chain", "stats"])
    a = ap.parse_args()
    if a.phase == "detect":
        detect_phase()
    elif a.phase == "chain":
        chain_phase()
    else:
        stats_phase()
