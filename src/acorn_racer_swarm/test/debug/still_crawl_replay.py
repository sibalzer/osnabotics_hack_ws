#!/usr/bin/env python3
"""Hebel1 (short hold + hold re-arm) and Hebel2 (through-crawl) 29-window
replay gate -- port onto the refactored architecture (wip/still-crawl-arch).

Port of the 6104bfc harness (wip/still-crawl) onto the refactored
architecture; the adaptations are the output names (still_arch_*), the
controller stamps, the docstring and the re-based H2-1 trigger check
(the 8 s net-odometry window trigger replaced "two failed reverses at
the same place", so H2-1 is now a post-hoc odom chord over the
trigger window instead of a cwr >= 2 requirement).  The replay feeds the same real
``rec_stall_targets2/3`` stall windows (1 Hz dbg lines of the base
controller: consecutive ``cmd_v == 0`` for >= 2 s) through the *current*
``ControllerCore`` in two open-loop passes (only the recorded sensor
clouds -- sensor frame, as in the .npz v2 recordings -- and the recorded
odometry are fed into ``ControllerCore.process``; the controller issues
its own commands; ground truth is used post-hoc only, window metadata /
per-window frame JSON from ``still_diag``, never inside the
controller):

  hold1: hold_short_enable=True, crawl_enable=False.
        The Hebel1 contract, re-confirmed on the refactored arch.
  crawl: hold_short_enable=True, crawl_enable=True.
        The Hebel2 contract (through-crawl supervisor, 8 s
        net-odometry window trigger).

Per-window checks, hold1 pass: C1 short hold (<= 1.75 s), C2 no idle
re-arm, C3 reverse follows, C4 no crawl (no ``cw`` debug key), C5 long
hold kept (>= 8.5 s under sheep suspicion), C_HRA (every re-arm denial
coincides with a reverse start or rear abort).

Per-window checks, crawl pass: C1/C2/C3/C5/C_HRA carry over; C4 is
replaced by the Hebel2 contract H2-1..H2-5 (trigger on the 8 s
gate-open net-odometry window -- post-hoc recorded-odometry chord across
the window below max_crawl_m, arc choice in {o30,o24,d}, bounded 4 s /
2 m / 0.5 m/s, no crawl under suspicion, end evidence with cwp/cwd/cwr)
plus the forbidden-frame count (cw=3 must never issue a command).  The
window trigger replaced the old "two failed reverses at the same place"
counter (run_06 evidence: the 0.20 m spot-kill structurally caps cwr at
1 while the robot creeps/rotates in place), so H2-1 is now a post-hoc
odometry-chord check rather than a cwr >= 2 requirement.

The controller params reconstruct the recorded run's actual ROS param
set (racer.py declare_parameter defaults; the launch file passes no
overrides): max_turn_rate 2.5, steering_gain 1.6, steering_filter 0.55,
side_weight 0.80, continuity_weight 0.50, side_bias_deg 30.0,
recovery_stuck_time 1.2; the rest are the ControllerParams defaults
(recovery_early_path 100.0, sheep_min_path 85.0, ...).  The odometry
path distance is integrated from the first recorded frame, so it lags
the logged ``dist`` by the first ~1.4 s of driving; no window sits
within +/- 2 m of the 85/100 m boundaries.

Usage (single-threaded; heavy: 29 windows x ~150 frames of ~16k-point
clouds through extract_obstacles/ground/planner, per pass):
  nice -n19 taskset -c4-11 OMP_NUM_THREADS=1 ... python3 \
      test/debug/still_crawl_replay.py [--window t2r1_W0] [--out DIR]
      [--mode hold1|crawl|both]      (default: both)

Output: still_arch_hold1_replay.log +
still_arch_hold1_replay_summary.json (hold1 pass) and
still_arch_crawl_replay.log +
still_arch_crawl_replay_summary.json (crawl pass).  Exit
code 0 only if every window passes every requested pass.
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "scripts"))
# Read-only NPZ v2 loader from the failure-recorder worktree.
sys.path.insert(0, "worktree"
                "e374a6/swarm-failure-recorder/src/acorn_racer_swarm/"
                "test/tools")

import core  # noqa: E402
import rec_common  # noqa: E402
import stillstand_crawl  # noqa: E402

REC = Path.home() / "acorn" / "results"
DIAG = Path("still_diag")
OUT = Path("local")

# racer.py ROS defaults that differ from the ControllerParams dataclass
# defaults (the recorded runs used launch/racer.launch.py, which passes
# no parameter overrides at all).
PARAM_OVERRIDES = dict(
    max_turn_rate=2.5,
    steering_gain=1.6,
    steering_filter=0.55,
    side_weight=0.80,
    continuity_weight=0.50,
    side_bias_deg=30.0,
    recovery_stuck_time=1.2,
)

RUNS = [
    ("rec_stall_targets2", "01"),
    ("rec_stall_targets2", "02"),
    ("rec_stall_targets2", "03"),
    ("rec_stall_targets2", "04"),
    ("rec_stall_targets3", "01"),
    ("rec_stall_targets3", "02"),
]

PRE_S = 0.5      # frames before the window start (stall context)
TAIL_S = 12.0    # frames after the window end (9 s sheep hold + reverse)
SHORT_MAX_S = 1.75
LONG_MIN_S = 8.5
CHORD_TOL_M = 0.19  # HOLD_REARM_MIN_PROGRESS_M minus one frame of slack

# The 1 Hz dbg line of the base controller (copied from
# stall_windows.py).
LINE = re.compile(
    r"cmd=\(([-\d.]+), ([-\d.]+)\) pose=\(([-\d.]+), ([-\d.]+), ([-\d.]+)\) "
    r"dbg n=(\S+) L=(\S+) R=(\S+) k=(\S+) kc=(\S+) free=(\S+) v=(\S+) w=(\S+) "
    r"gs=(\S+) shw=(\S+) shsw=(\S+) shc=(\S+) shb=(\S+) rec=(\S+) rn=(\S+) "
    r"rhold=(\S+) rb=(\S+) rc=(\S+) roy=(\S+) esc=(\S+) escx=(\S+) shd=(\S+) "
    r"(?:lr=(\S+) lrf=(\S+) lrt=(\S+) lrp=(\S+) lrr=(\S+) )?dist=([-\d.]+)")
TS = re.compile(r"^\[[^\]]*\] \[INFO\] \[(\d+\.\d+)\]")


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def log_key(rec_name, run_id):
    """rec_stall_targets2 + 01 -> t2r1 (the aggregate.json frame keys)."""
    return "t%sr%s" % (rec_name.split("_")[-1][-1], run_id[1:])


def load_windows_t0(rec_name, run_id):
    f = DIAG / ("windows_%s_run%s.json" % (rec_name, run_id))
    d = json.loads(f.read_text())
    return {int(k.split("_W")[1]): float(v) for k, v in d.items()}


def load_clock(rec_dir, run_id):
    p = Path(rec_dir) / "gt" / ("run_%s" % run_id) / "clock.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    ts = np.array([r["t_sim"] for r in rows])
    tw = np.array([r["t_wall"] for r in rows])
    return ts, tw


def parse_log(rec_name, run_id):
    """1 Hz dbg lines of the BASE controller with sim-time mapping."""
    rec_dir = REC / rec_name
    base = rec_dir / "recordings" / ("rec-%s-%s" % (rec_name, run_id))
    ts, tw = load_clock(rec_dir, run_id)
    rows = []
    for line in (base / ("rec-%s-%s_controller.log" % (rec_name, run_id))
                 ).read_text().splitlines():
        m = LINE.search(line)
        if not m:
            continue
        mt = TS.match(line)
        wall = float(mt.group(1)) if mt else None
        d = dict(zip(
            ["cmd_v", "cmd_w", "px", "py", "pyaw", "n", "L", "R", "k", "kc",
             "free", "v", "w", "gs", "shw", "shsw", "shc", "shb", "rec", "rn",
             "rhold", "rb", "rc", "roy", "esc", "escx", "shd",
             "lr", "lrf", "lrt", "lrp", "lrr", "dist"], m.groups()))
        if d["lr"] is None:
            for k2 in ("lr", "lrf", "lrt", "lrp", "lrr"):
                d[k2] = "-"
        t = None
        if wall is not None and tw.min() < wall < tw.max():
            t = float(np.interp(wall, tw, ts))
        rows.append(dict(cmd_v=fnum(d["cmd_v"]), t=t,
                         dist=fnum(d["dist"]), free=fnum(d["free"]),
                         shw=fnum(d["shw"]), shc=fnum(d["shc"]),
                         shb=fnum(d["shb"]), shsw=fnum(d["shsw"]),
                         rec=fnum(d["rec"]), rb=fnum(d["rb"]),
                         rhold=fnum(d["rhold"]), shd=d["shd"]))
    return rows


def windows_from_log(rows, t0s):
    """Re-derive [t0, t1] windows: consecutive 1 Hz lines, cmd_v == 0,
    >= 2 s long (identical logic to stall_windows.py).  Returns {W#:
    (t0, t1)} cross-checked against the windows_*.json t0s."""
    wins = {}
    i = 0
    while i < len(rows):
        if rows[i]["cmd_v"] == 0.0 and rows[i]["t"] is not None:
            j = i
            while j + 1 < len(rows) and rows[j + 1]["cmd_v"] == 0.0:
                j += 1
            t0, t1 = rows[i]["t"], rows[j]["t"]
            if t1 - t0 >= 2.0:
                wins[len(wins)] = (t0, t1)
            i = j + 1
        else:
            i += 1
    ok = len(wins) == len(t0s)
    for k, (t0, _t1) in wins.items():
        ok = ok and abs(t0 - t0s[k]) < 0.1
    return wins, ok


def load_run_frames(rec_name, run_id):
    """All recorded frames of one run, sorted by sim t (all segments)."""
    base = REC / rec_name / "recordings" / ("rec-%s-%s" % (rec_name, run_id))
    man = json.loads((base / "manifest.json").read_text())
    segs = sorted(man["storage"]["segments"], key=lambda s: s["segment"])
    frames = []
    for s in segs:
        f, _meta, _extra = rec_common.load_capture(base / s["file"])
        frames.extend(f)
    frames.sort(key=lambda fr: fr["t"])
    return frames


def path_prefix(frames):
    """Integrated odom (xy) chord from the run's first frame (= 0)."""
    n = len(frames)
    out = np.zeros(n)
    d = 0.0
    px = py = None
    for i, fr in enumerate(frames):
        o = fr["odom"]
        if px is not None:
            d += float(np.hypot(o[0] - px, o[1] - py))
        px, py = o[0], o[1]
        out[i] = d
    return out


def base_facts(rows, t0, t1):
    """Base-controller facts from the 1 Hz log lines inside the window."""
    sel = [r for r in rows if r["t"] is not None and t0 <= r["t"] <= t1]
    if not sel:
        return {}
    streak = best = 0
    for r in sel:
        streak = streak + 1.0 if r["rhold"] == 1.0 else 0.0
        best = max(best, streak)
    return dict(
        n=len(sel),
        rhold_max_s=round(best, 1),
        rec=sum(1 for r in sel if r["rec"] == 1.0),
        rb=sum(1 for r in sel if r["rb"] == 1.0),
        dist0=sel[0]["dist"], dist1=sel[-1]["dist"],
        free_min=round(min(r["free"] for r in sel if r["free"] is not None), 2),
        free_max=round(max(r["free"] for r in sel if r["free"] is not None), 2),
        sheep_lines=sum(1 for r in sel
                        if (r["shc"] or 0) >= 1.0 or (r["shb"] or 0) >= 1.0
                        or r["shw"] == 1.0),
        shd_last=sel[-1]["shd"],
    )


def posthoc(key):
    """Per-window frame JSON (frame, obstacle, base cmd facts) -- GT
    post-hoc only, never read by the controller."""
    f = DIAG / (key + ".json")
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    hs = [pt.get("h") for pt in d.get("hit_points", [])
          if isinstance(pt, dict) and pt.get("h") is not None]
    return dict(
        frame=d.get("frame"),
        n_obstacles=d.get("n_obstacles"),
        n_hard=d.get("n_hard"), n_leaf=d.get("n_leaf"),
        base=d.get("base"),
        hit_h_max=round(max(hs), 3) if hs else None,
        hit_h_min=round(min(hs), 3) if hs else None,
    )


def replay_window(ctrl, frames, pd, i0, i1):
    """Stream the frame slice through ctrl.process; per-frame record."""
    out_t, out_dbg, out_v, out_w, out_path = [], [], [], [], []
    for i in range(i0, i1 + 1):
        fr = frames[i]
        v, w = ctrl.process(
            fr["xyz"], fr["t"],
            pose=np.array(fr["odom"], dtype=float), path_distance=pd[i])
        out_t.append(fr["t"])
        out_dbg.append(dict(ctrl.last_debug))
        out_v.append(v)
        out_w.append(w)
        out_path.append(ctrl.last_behavior_path)
    return out_t, out_dbg, out_v, out_w, out_path


def streaks(t, vals):
    """Contiguous runs where vals == 1 -> [(t0, t1, i0, i1)]."""
    eps = []
    i = 0
    while i < len(vals):
        if vals[i] == 1:
            j = i
            while j + 1 < len(vals) and vals[j + 1] == 1:
                j += 1
            eps.append((t[i], t[j], i, j))
            i = j + 1
        else:
            i += 1
    return eps


def _crawl_checks(T, dbg, V, odom):
    """H2-1..H2-5: the Hebel2 through-crawl contract on one window.

    ``odom`` is the recorded odometry positions (x, y) aligned to ``T``.
    The replay is open-loop (the controller issues its own commands,
    the odom is the recorded one), so for the H2-1 trigger check the
    recorded-odometry chord across the 8 s trigger window is the
    post-hoc evidence of the net displacement the supervisor's window
    saw; ground truth is used here only post-hoc, never inside the
    controller."""
    dt = float(np.median(np.diff(T))) if len(T) > 1 else 0.1
    eps = streaks(T, [1 if d.get("cw") == 1 else 0 for d in dbg])
    h2 = {}
    # H2-1: the trigger needs 8 s of gate-open odometry samples
    # (TRIGGER_WINDOW_S) with the net displacement (chord from the
    # oldest in-window sample to now) below max_crawl_m (2 m).  Post-
    # hoc on the recorded odom: the chord from the recorded frame
    # closest to T[i0] - 8 s to the first active frame i0.  +dt + 0.2 m
    # slack covers the frame-grid alignment and the gate-open sampling
    # subset (a robot that moved >= 2.3 m over the window could never
    # have the window armed).
    win_s = stillstand_crawl.TRIGGER_WINDOW_S
    max_crawl_m = stillstand_crawl.StillstandConfig().max_crawl_m
    Tarr = np.asarray(T)
    trig = []
    for _t0, _t1, i0, _i1 in eps:
        j = int(np.argmin(np.abs(Tarr - (Tarr[i0] - win_s))))
        chord = float(np.hypot(odom[i0, 0] - odom[j, 0],
                                odom[i0, 1] - odom[j, 1]))
        trig.append(dict(t=round(T[i0], 2),
                         chord_m=round(chord, 3),
                         ok=chord < max_crawl_m + dt + 0.2))
    h2["H2-1_trigger_window"] = dict(ok=all(e["ok"] for e in trig),
                                     episodes=trig)
    # H2-2: every active frame's arc comes from the clearance sweep
    # (o30/o24) or the density choice (d); a forbidden/fail-closed
    # decision (cw=3) never issues a command.
    modes = {}
    bad_modes = []
    for _t0, _t1, i0, i1 in eps:
        for i in range(i0, i1 + 1):
            m = dbg[i].get("cwb")
            modes[m] = modes.get(m, 0) + 1
            if m not in ("o30", "o24", "d"):
                bad_modes.append((round(T[i], 2), m))
    h2["H2-2_arc_choice"] = dict(ok=not bad_modes, modes=modes,
                                bad=bad_modes)
    # H2-3: bounded episode (4 s / 2 m / 0.5 m/s) + one frame of slack.
    viol = []
    for k, (t0, t1, i0, i1) in enumerate(eps):
        dur = t1 - t0
        if dur > 4.0 + dt + 1e-9:
            viol.append(dict(episode=k, kind="time", val=round(dur, 2)))
        cwd_max = max((float(dbg[i].get("cwd") or 0.0)
                      for i in range(i0, i1 + 1)), default=0.0)
        if cwd_max > 2.0 + dt + 1e-9:
            viol.append(dict(episode=k, kind="distance",
                             val=round(cwd_max, 2)))
        vmax = float(max(V[i0:i1 + 1]))
        if vmax > 0.5 + 1e-9:
            viol.append(dict(episode=k, kind="speed", val=round(vmax, 3)))
    h2["H2-3_bounded"] = dict(ok=not viol, violations=viol)
    # H2-4: no crawl frame under fresh sheep suspicion.
    susp = [round(T[i], 2) for i in range(len(dbg))
            if dbg[i].get("cw") == 1
            and ((dbg[i].get("shc") or 0) >= 1
                 or (dbg[i].get("shb") or 0) >= 1)]
    h2["H2-4_no_suspicion"] = dict(ok=not susp, frames=susp)
    # H2-5: end evidence -- end kind + progress flag + distance/counter.
    ends = []
    for k, (t0, t1, i0, i1) in enumerate(eps):
        nxt = i1 + 1
        kind = "end_of_frames"
        if nxt < len(dbg):
            dn = dbg[nxt]
            if dn.get("rec") == 1 or dn.get("rb") == 1:
                kind = "abort_reverse"
            elif V[nxt] > 0.08:
                kind = "reopen"
        ends.append(dict(
            episode=k, t=round(t0, 2), t_end=round(t1, 2),
            end=kind,
            cwp=int(dbg[i1].get("cwp") or 0),
            cwd_end=round(float(dbg[i1].get("cwd") or 0.0), 3),
            cwr=int(dbg[i0].get("cwr", 0))))
    h2["H2-5_end_evidence"] = dict(episodes=ends)
    h2["forbidden_frames"] = sum(1 for d in dbg if d.get("cw") == 3)
    failed = [n for n in ("H2-1_trigger_window", "H2-2_arc_choice",
                          "H2-3_bounded", "H2-4_no_suspicion")
              if not h2[n]["ok"]]
    return dict(ok=not failed, failed=failed, **h2)


def analyze(key, t0, t1, T, dbg, V, Pth, frames, dist_t0, base, post,
            crawl_pass: bool = False):
    rhold_v = [1 if d.get("rhold") == 1 else 0 for d in dbg]
    shw_v = [1 if d.get("shw") == 1 else 0 for d in dbg]
    eps = streaks(T, rhold_v)
    shw_eps = streaks(T, shw_v)
    rec_starts = [(T[i], Pth[i][1]) for i in range(len(dbg))
                  if Pth[i] is not None and Pth[i][0] == "REVERSE"
                  and Pth[i][1].startswith("reverse_start")]
    cancels = sum(1 for pth in Pth if pth is not None
                  and pth == ("DRIVE", "hold_cancel"))
    cw_frames = sum(1 for d in dbg if "cw" in d)
    cw1_frames = sum(1 for d in dbg if d.get("cw") == 1)
    hra = [(T[i], i) for i, d in enumerate(dbg) if d.get("hra") == 1]

    checks = {}
    holds = []
    for k, (e0, e1, i0, i1) in enumerate(eps):
        d0 = dbg[i0]
        suspicion = bool(d0.get("shw") or (d0.get("shc") or 0)
                        or (d0.get("shb") or 0))
        dur = e1 - e0
        nxt = i1 + 1
        end_kind = "end_of_frames"
        if nxt < len(dbg):
            dn, vn = dbg[nxt], V[nxt]
            if dn.get("rec") == 1 or dn.get("rb") == 1:
                end_kind = "reverse_or_abort"
            elif dn.get("cw") == 1:
                # Crawl pass: a hold may also end by the crawl taking
                # over (Hebel2) -- a legitimate resolution.
                end_kind = "crawl_start"
            elif vn > 0.08:
                end_kind = "cancel_forward_gap"
        holds.append(dict(t=round(e0, 2), t_end=round(e1, 2),
                          dur_s=round(dur, 2), suspicion=suspicion,
                          end=end_kind))
        if suspicion:
            checks.setdefault("C5", []).append(
                dict(episode=k, ok=(dur >= LONG_MIN_S
                                    and end_kind != "cancel_forward_gap"),
                     dur_s=round(dur, 2), end=end_kind))
        else:
            # C3 is only assessed for episodes that START inside the
            # recorded window: after t1 the base robot resumed driving,
            # the replayed world diverges from the recorded frames and
            # tail holds are informational only (C1 still applies: the
            # hold duration is time-driven).
            tail = e0 > t1 + 0.1
            checks.setdefault("C1", []).append(
                dict(episode=k, ok=dur <= SHORT_MAX_S, dur_s=round(dur, 2)))
            ok_ends = ("reverse_or_abort", "cancel_forward_gap",
                       "end_of_frames")
            if crawl_pass:
                ok_ends = ok_ends + ("crawl_start",)
            checks.setdefault("C3", []).append(
                dict(episode=k,
                     ok=(end_kind in ok_ends) or tail,
                     end=end_kind,
                     tail_divergent=tail))
    # C2 -- no idle re-arm (the run_09 pathology: a re-hold after a
    # cancelled or expired hold with NO recovery action and NO odom
    # progress in between).  A re-arm is legitimate only if the gap
    # since the previous episode carries a recovery action (a bounded
    # reverse rec/rb -- every abort and every spin frame carries rb --
    # or a re-arm denial hra, which always falls through to a reverse)
    # or >= 0.20 m of odom progress (the anchor was cleared).  An open
    # loop replay of the recorded (stationary) robot cannot move the
    # odom anchor, so the recovery-action witness is the primary check.
    pairs = []
    for k in range(1, len(eps)):
        _s0, _e0, _a, i1a = eps[k - 1]
        _s1, _e1, i0b, _b = eps[k]
        acted = any(dbg[i].get("rec") == 1 or dbg[i].get("rb") == 1
                    or dbg[i].get("hra") == 1
                    for i in range(i1a + 1, i0b))
        chord = float(np.hypot(frames[i0b]["odom"][0]
                               - frames[i1a]["odom"][0],
                               frames[i0b]["odom"][1]
                               - frames[i1a]["odom"][1]))
        pairs.append(dict(episode=k, ok=acted or chord >= CHORD_TOL_M,
                         acted=acted, chord_m=round(chord, 3)))
    checks["C2"] = dict(ok=all(p["ok"] for p in pairs),
                       n_episodes=len(eps), pairs=pairs)
    if crawl_pass:
        odom_xy = np.asarray([[fr["odom"][0], fr["odom"][1]]
                              for fr in frames], dtype=float)
        checks["H2"] = _crawl_checks(T, dbg, V, odom_xy)
    else:
        checks["C4"] = dict(ok=cw_frames == 0, cw_frames=cw_frames)
    checks["C_HRA"] = dict(
        ok=all((dbg[i].get("rec") == 1 or dbg[i].get("rb") == 1)
               for _t, i in hra),
        n=len(hra),
        times=[round(t, 2) for t, _i in hra])
    failed = [name for name, c in checks.items()
              if not (c["ok"] if isinstance(c, dict)
                       else all(x["ok"] for x in c))]
    if "H2" in failed:
        # Expand the H2 bundle into its individual checks for the
        # per-window line; the full detail stays in checks["H2"].
        failed = [n for n in failed if n != "H2"] + checks["H2"]["failed"]
    if crawl_pass:
        h2 = checks["H2"]
        cw1_idx = [i for i, d in enumerate(dbg) if d.get("cw") == 1]
        extra = dict(
            n_crawl_episodes=len(h2["H2-1_trigger_window"]["episodes"]),
            crawl_frames=cw1_frames,
            forbidden_frames=h2["forbidden_frames"],
            modes=h2["H2-2_arc_choice"]["modes"],
            episode_ends=h2["H2-5_end_evidence"]["episodes"],
            max_crawl_v=round(max([V[i] for i in cw1_idx], default=0.0), 3),
        )
    else:
        extra = {}
    return dict(
        window=[round(t0, 2), round(t1, 2)],
        path_dist_t0=round(dist_t0, 2),
        n_frames=len(T),
        holds=holds,
        n_holds=len(eps),
        rec_starts=rec_starts,
        n_cancels=cancels,
        n_shw_episodes=len(shw_eps),
        shw_max_s=round(max([e1 - e0 for e0, e1, _i, _j in shw_eps],
                            default=0.0), 2),
        base=base,
        posthoc=post,
        checks=checks,
        ok=not failed,
        failed=failed,
        **extra,
    )


PASS_NAMES = {"hold1": "still_arch_hold1_replay",
              "crawl": "still_arch_crawl_replay"}


def _git_head():
    """Worktree HEAD (short) for the summary stamps."""
    try:
        import subprocess
        root = Path(__file__).resolve().parents[4]
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _window_line(mode, wkey, res, t0_ok):
    """Per-window report line (hold1 keeps its historical format)."""
    verdict = res["ok"] and "OK" or "FAILED " + ",".join(res["failed"])
    if mode == "hold1":
        return ("  %s: %s holds=%d dur=[%s] rec_starts=%d hra=%d "
                "cancels=%d cw=%d base_rhold=%ss base_rec=%d -> %s%s"
                % (wkey, "PASS" if res["ok"] else "FAIL",
                   res["n_holds"],
                   ",".join(str(h["dur_s"]) for h in res["holds"]) or "-",
                   len(res["rec_starts"]),
                   res["checks"]["C_HRA"]["n"],
                   res["n_cancels"],
                   res["checks"]["C4"]["cw_frames"],
                   res["base"].get("rhold_max_s", "-"),
                   res["base"].get("rec", "-"),
                   verdict,
                   "" if t0_ok else " [t0 MISMATCH]"))
    h2 = res["checks"]["H2"]
    ends = h2["H2-5_end_evidence"]["episodes"]
    end_s = ",".join("%s(cwp=%d)" % (e["end"], e["cwp"]) for e in ends)
    modes = h2["H2-2_arc_choice"]["modes"]
    mode_s = (",".join("%s:%d" % (m, n)
                       for m, n in sorted(modes.items())) or "-")
    return ("  %s: %s holds=%d cw_eps=%d cw_frames=%d forbidden=%d "
            "modes=[%s] max_v=%.3f ends=[%s] base_rhold=%ss base_rec=%d -> %s%s"
            % (wkey, "PASS" if res["ok"] else "FAIL",
               res["n_holds"], res["n_crawl_episodes"],
               res["crawl_frames"], res["forbidden_frames"],
               mode_s, res["max_crawl_v"], end_s,
               res["base"].get("rhold_max_s", "-"),
               res["base"].get("rec", "-"),
               verdict,
               "" if t0_ok else " [t0 MISMATCH]"))


def _summary_for(mode, results, wall):
    res = results
    n_pass = sum(1 for r in res.values() if r["ok"])
    all_holds = [h for r in res.values() for h in r["holds"]]
    short = [h for h in all_holds if not h["suspicion"]]
    long = [h for h in all_holds if h["suspicion"]]
    tall = [k for k, r in res.items()
            if (r.get("posthoc") or {}).get("hit_h_max") is not None
            and r["posthoc"]["hit_h_max"] > 1.0]
    aggr = dict(
        n_windows_with_hold=sum(1 for r in res.values() if r["n_holds"]),
        short_holds=dict(n=len(short),
                         min_s=min([h["dur_s"] for h in short],
                                   default=0.0) if short else None,
                         max_s=max([h["dur_s"] for h in short],
                                   default=0.0) if short else None),
        long_holds=dict(n=len(long),
                        min_s=min([h["dur_s"] for h in long],
                                  default=0.0) if long else None,
                        max_s=max([h["dur_s"] for h in long],
                                  default=0.0) if long else None),
        hra_frames=sum(r["checks"]["C_HRA"]["n"] for r in res.values()),
        spin_rearms=sum(
            1 for r in res.values()
            for p in r["checks"]["C2"]["pairs"]
            if p["ok"] and p["acted"]
            and p["chord_m"] < CHORD_TOL_M),
        rec_starts=sum(len(r["rec_starts"]) for r in res.values()),
        cancels=sum(r["n_cancels"] for r in res.values()),
        tail_holds=sum(1 for r in res.values()
                        for c in r["checks"]["C3"]
                        if c.get("tail_divergent")),
        sheep_suspicion_windows=sum(
            1 for r in res.values() if r["base"].get("sheep_lines")),
        no_hold_windows=sum(1 for r in res.values() if "note" in r),
        tall_return_windows=tall,
    )
    if mode == "hold1":
        aggr["cw_frames"] = sum(r["checks"]["C4"]["cw_frames"]
                                 for r in res.values())
        controller = ("acorn_racer_swarm @ %s (Hebel1 on the refactored "
                      "arch; Hebel2 OFF)" % _git_head())
        flags = {"hold_short_enable": True, "crawl_enable": False}
    else:
        aggr.update(
            n_windows_with_crawl=sum(
                1 for r in res.values() if r["n_crawl_episodes"]),
            n_crawl_episodes=sum(r["n_crawl_episodes"]
                                  for r in res.values()),
            crawl_frames=sum(r["crawl_frames"] for r in res.values()),
            forbidden_frames=sum(r["forbidden_frames"]
                                  for r in res.values()),
            modes={kk: sum(r["modes"].get(kk, 0) for r in res.values())
                   for kk in ("o30", "o24", "d")},
            max_crawl_v=round(max([r["max_crawl_v"] for r in res.values()],
                                  default=0.0), 3),
            episode_ends={
                kk: sum(1 for r in res.values()
                        for e in r["episode_ends"] if e["end"] == kk)
                for kk in ("reopen", "abort_reverse", "end_of_frames")},
            progress_ends=sum(1 for r in res.values()
                               for e in r["episode_ends"] if e["cwp"]),
        )
        controller = ("acorn_racer_swarm @ %s (Hebel1+Hebel2 on the "
                      "refactored arch)" % _git_head())
        flags = {"hold_short_enable": True, "crawl_enable": True}
    return dict(
        controller=controller,
        flags=flags,
        params_override=PARAM_OVERRIDES,
        n_windows=len(res),
        n_pass=n_pass,
        n_failed=len(res) - n_pass,
        failed=[k for k, r in res.items() if not r["ok"]],
        aggregates=dict(aggr, wall_s=round(wall, 1)),
        windows=res,
    )


def main():
    single = None
    outdir = OUT
    modes = []
    for a in sys.argv[1:]:
        if a.startswith("--window="):
            single = a.split("=", 1)[1]
        elif a.startswith("--out="):
            outdir = Path(a.split("=", 1)[1])
        elif a.startswith("--mode="):
            m = a.split("=", 1)[1]
            if m == "both":
                modes.extend(("hold1", "crawl"))
            elif m in ("hold1", "crawl") and m not in modes:
                modes.append(m)
    if not modes:
        modes = ["hold1", "crawl"]

    params = core.ControllerParams(**PARAM_OVERRIDES)
    mount = core.LidarMount()

    t_start = time.monotonic()
    results = {m: {} for m in modes}
    lines = {m: [] for m in modes}
    for rec_name, run_id in RUNS:
        key = log_key(rec_name, run_id)
        rows = parse_log(rec_name, run_id)
        t0s = load_windows_t0(rec_name, run_id)
        wins, t0_ok = windows_from_log(rows, t0s)
        head = ("== %s: %d log lines, %d windows (t0 cross-check %s), "
                "loading frames..." % (key, len(rows), len(wins),
                                        "OK" if t0_ok else "MISMATCH!"))
        for m in modes:
            lines[m].append(head)
        print(head, flush=True)
        frames = load_run_frames(rec_name, run_id)
        ft = np.array([fr["t"] for fr in frames])
        pd = path_prefix(frames)
        for wn, (t0, t1) in sorted(wins.items()):
            wkey = "%s_W%d" % (key, wn)
            if single and wkey != single:
                continue
            i0 = int(np.searchsorted(ft, t0 - PRE_S))
            i1 = int(np.searchsorted(ft, t1 + TAIL_S))
            i1 = min(i1, len(frames) - 1)
            sl = frames[i0:i1 + 1]
            slpd = pd[i0:i1 + 1]
            # cross-check the integrated path distance against the log
            dist_log = None
            for r in rows:
                if r["t"] is not None and abs(r["t"] - t0) < 0.06:
                    dist_log = r["dist"]
                    break
            base = base_facts(rows, t0, t1)
            post = posthoc(wkey)
            for m in modes:
                ctrl = core.ControllerCore(
                    mount, params, hold_short_enable=True,
                    crawl_enable=(m == "crawl"))
                T, dbg, V, W, P = replay_window(
                    ctrl, sl, slpd, 0, len(sl) - 1)
                res = analyze(wkey, t0, t1, T, dbg, V, P, sl,
                              float(slpd[0]), base, post,
                              crawl_pass=(m == "crawl"))
                res["path_dist_crosscheck"] = dict(
                    log=dist_log,
                    integrated_t0=round(float(pd[i0]), 2),
                    delta=round(float(pd[i0]) - dist_log, 2)
                    if dist_log is not None else None)
                if (res["n_holds"] == 0
                        and (res["base"].get("rhold_max_s") or 0.0) >= 3.0):
                    res["note"] = ("no hold in replay (planner re-opened at "
                                    "window start); base rhold %.1f s"
                                    % res["base"]["rhold_max_s"])
                results[m][wkey] = res
                lines[m].append(_window_line(m, wkey, res, t0_ok))
                del T, dbg, V, W, P
        del frames, ft, pd, rows
        gc.collect()

    wall = time.monotonic() - t_start
    exit_code = 0
    for m in modes:
        summary = _summary_for(m, results[m], wall)
        outf = outdir / (PASS_NAMES[m] + "_summary.json")
        (outdir / (PASS_NAMES[m] + ".log")).write_text(
            "\n".join(lines[m]) + "\n")
        outf.write_text(json.dumps(summary, indent=1))
        a = summary["aggregates"]
        if m == "hold1":
            tail = ("holds short n=%s dur=[%s], long n=%s, hra=%d, "
                    "rec_starts=%d, cw=%d") % (
                        a["short_holds"]["n"], a["short_holds"],
                        a["long_holds"]["n"], a["hra_frames"],
                        a["rec_starts"], a["cw_frames"])
        else:
            tail = ("cw_eps=%s windows=%s forbidden=%s max_v=%s modes=%s "
                    "ends=%s") % (
                        a["n_crawl_episodes"], a["n_windows_with_crawl"],
                        a["forbidden_frames"], a["max_crawl_v"],
                        a["modes"], a["episode_ends"])
        print("== %s: %d/%d windows PASS, %s, %ds -> %s"
              % (m, summary["n_pass"], summary["n_windows"], tail,
                 a["wall_s"], outf), flush=True)
        if summary["n_pass"] != summary["n_windows"]:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
