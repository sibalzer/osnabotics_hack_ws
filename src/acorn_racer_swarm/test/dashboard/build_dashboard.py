#!/usr/bin/env python3
"""Build live dashboard data, graphs and screenshots for controller testing.

Dev-only tooling under test/dashboard; not installed or used by the racer.
Scans only local run reports/logs and sensor captures created by our own
tests; it never reads generated track geometry for controller input.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation  # noqa: F401  (kept for Agg backend init)
from matplotlib.collections import LineCollection

PKG = Path(__file__).resolve().parents[2]
DASH = Path(__file__).resolve().parent
ASSETS = DASH / "assets"
SCREENSHOTS = DASH / "screenshots"
RESULTS = PKG / "test" / "results"
SHELL_LOG_DIRS = [
    Path(r"C:\Users\Balzer\.local\share\opencode\shell\5d14bf5c4871f64f226f09a45c46bbf13b8ec677"),
]

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#2dd4bf"
ORANGE = "#f97316"
RED = "#f85149"
YELLOW = "#e3b341"
BLUE = "#58a6ff"
PURPLE = "#bc8cff"
GREEN = "#3fb950"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "font.size": 9,
        "axes.titlesize": 11,
        "figure.dpi": 140,
    })


def _safe_float(v, default=None):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Run reports
# --------------------------------------------------------------------------- #
@dataclass
class RunInfo:
    id: str
    path: str
    mtime: float
    time_label: str
    score: float
    progress: float
    track_length: float
    penalty: float
    elapsed: float
    time_limit: float
    end_reason: str
    maize_touched: int
    maize_damaged: int
    other_touched: int
    sheep_touched: int
    seed: float | None = None
    width: float | None = None
    sheep_configured: int | None = None
    curves_density: float | None = None
    touched_names: list[str] = field(default_factory=list)
    touched_other: list[str] = field(default_factory=list)


def _sim_params(sim_yaml: Path) -> dict:
    out = {}
    if not sim_yaml.exists():
        return out
    try:
        text = sim_yaml.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for key in ("seed", "track_width", "track_length", "track_curve_density",
                "terrain_amplitude", "num_sheep", "border_rows", "eval_time_limit"):
        m = re.search(rf"^\s*{re.escape(key)}\s*:\s*([-+]?\d+(?:\.\d+)?)", text, re.M)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def scan_runs() -> list[RunInfo]:
    runs: list[RunInfo] = []
    if not RESULTS.exists():
        return runs
    for p in RESULTS.rglob("run_*.json"):
        if p.name == "summary.json":
            continue
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(j, dict) or "score" not in j or "progress_m" not in j:
                continue
        except Exception:
            continue
        mtime = p.stat().st_mtime
        sim = _sim_params(p.with_name("run_1_sim.yaml"))
        run_id = f"{p.parent.name}/{p.stem}"
        score = _safe_float(j.get("score"), 0.0) or 0.0
        progress = _safe_float(j.get("progress_m"), 0.0) or 0.0
        track = _safe_float(j.get("track_length"), 0.0) or 0.0
        penalty = _safe_float(j.get("penalty"), 0.0) or 0.0
        elapsed = _safe_float(j.get("elapsed_time"), 0.0) or 0.0
        limit = _safe_float(j.get("time_limit"), 0.0) or 0.0
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))
        runs.append(RunInfo(
            id=run_id, path=str(p), mtime=mtime, time_label=ts,
            score=score, progress=progress, track_length=track,
            penalty=penalty, elapsed=elapsed, time_limit=limit,
            end_reason=str(j.get("end_reason", "")),
            maize_touched=int(_safe_float(j.get("maize_touched"), 0) or 0),
            maize_damaged=int(_safe_float(j.get("maize_damaged"), 0) or 0),
            other_touched=int(_safe_float(j.get("other_objects_touched"), 0) or 0),
            sheep_touched=int(_safe_float(j.get("sheep_touched"), 0) or 0),
            seed=sim.get("seed"), width=sim.get("track_width"),
            sheep_configured=int(sim["num_sheep"]) if sim.get("num_sheep") is not None else None,
            curves_density=sim.get("track_curve_density"),
            touched_names=list(j.get("touched_maize_plants") or []),
            touched_other=list(j.get("touched_other_objects") or []),
        ))
    runs.sort(key=lambda r: r.mtime)
    return runs


# --------------------------------------------------------------------------- #
# Shell log parsing (Racer telemetry)
# --------------------------------------------------------------------------- #
CMD_RE = re.compile(
    r"\[racer\.py-\d+\].*?\[acorn_racer_swarm\]:\s*cmd=\(([-+0-9.]+),\s*([-+0-9.]+)\)\s*"
    r"pose=\(([-+0-9.]+),\s*([-+0-9.]+),\s*([-+0-9.]+)\)(?:\s*dbg\s*(.*))?"
)
FINAL_RE = re.compile(
    r"RaceEvaluator finished \([^)]+\):\s*elapsed=([-0-9.]+)\s*s,\s*progress=([-0-9.]+)\s*/"
    r"\s*([-0-9.]+)\s*m,\s*score=([-0-9.]+),\s*penalty=([-0-9.]+),\s*maize_touched=(\d+),"
    r"\s*maize_damaged=(\d+),\s*other_objects_touched=(\d+),\s*sheep_touched=(\d+)"
)
TRACK_RE = re.compile(r"Race track:\s*([-+0-9.]+)\s*m x\s*([-+0-9.]+)\s*m,\s*seed\s*(\d+)")
STAMP_RE = re.compile(r"\[(\d+\.\d+)\]")
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([-+]?\d+(?:\.\d+)?|True|False|None|-?nan|inf)")


@dataclass
class LogInfo:
    file: str
    mtime: float
    time_label: str
    n_cmd: int
    last_mtime: float = 0.0
    track_length: float | None = None
    track_width: float | None = None
    seed: int | None = None
    finished: bool = False
    final: dict | None = None
    containers: list[str] = field(default_factory=list)
    collisions: list[str] = field(default_factory=list)
    trajectory: list[list] = field(default_factory=list)  # rows: t,x,y,yaw,v,w,dist
    telemetry: list[dict] = field(default_factory=list)


def _parse_debug(s: str | None) -> dict:
    out: dict = {}
    if not s:
        return out
    out["_raw"] = s.strip()
    for k, v in KV_RE.findall(s):
        if v in ("True", "False"):
            out[k] = v == "True"
        elif v in ("None", "-nan", "nan", "inf", "-inf"):
            continue
        else:
            try:
                out[k] = float(v)
            except ValueError:
                continue
    return out


def parse_log(path: Path) -> LogInfo | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "acorn_racer_swarm" not in text and "RaceEvaluator" not in text:
        return None
    mtime = path.stat().st_mtime
    info = LogInfo(file=str(path), mtime=mtime,
                   time_label=time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
                   n_cmd=0)
    m = TRACK_RE.search(text)
    if m:
        info.track_length = float(m.group(1))
        info.track_width = float(m.group(2))
        info.seed = int(m.group(3))
    for cm in CMD_RE.finditer(text):
        v, w, x, y, yaw = (float(cm.group(i)) for i in range(1, 6))
        dbg = _parse_debug(cm.group(6))
        # timestamp from nearest ROS log prefix (wall epoch seconds)
        prefix = text[max(0, cm.start() - 240):cm.start()]
        stamps = STAMP_RE.findall(prefix)
        ts = float(stamps[-1]) if stamps else info.mtime + info.n_cmd * 0.1
        info.trajectory.append([ts, x, y, yaw, v, w])
        info.telemetry.append({
            "t": ts, "x": x, "y": y, "yaw": yaw, "v": v, "w": w,
            "dbg": {k: val for k, val in dbg.items() if k != "_raw"},
        })
        info.n_cmd += 1
        if ts > info.last_mtime:
            info.last_mtime = ts
    for m in FINAL_RE.finditer(text):
        info.finished = True
        info.final = {
            "elapsed": float(m.group(1)), "progress": float(m.group(2)),
            "track_length": float(m.group(3)), "score": float(m.group(4)),
            "penalty": float(m.group(5)), "maize_touched": int(m.group(6)),
            "maize_damaged": int(m.group(7)), "other_objects_touched": int(m.group(8)),
            "sheep_touched": int(m.group(9)),
        }
    for m in re.finditer(r"RaceEvaluator: touched (?:object |sheep )?([A-Za-z0-9_]+)", text):
        info.collisions.append(m.group(1))
    for m in re.finditer(r"Container ([A-Za-z0-9_.-]+) (?:Creating|Created)", text):
        name = m.group(1)
        if name not in info.containers:
            info.containers.append(name)
    if info.n_cmd == 0 and not info.finished and "RaceEvaluator" not in text:
        return None
    return info


def sync_log_archive() -> None:
    """Preserve full evaluation logs before the shell log directory prunes them."""
    archive_dir = RESULTS / "logs" / "auto"
    try:
        archive_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for d in SHELL_LOG_DIRS:
        if not d.exists():
            continue
        for p in d.glob("*.out"):
            try:
                st = p.stat()
                if st.st_size < 800:
                    continue
                txt_head = p.read_text(encoding="utf-8", errors="replace")[:50000]
            except OSError:
                continue
            if "acorn_racer_swarm" not in txt_head and "RaceEvaluator" not in txt_head:
                continue
            dst = archive_dir / (p.stem + ".log")
            try:
                if not dst.exists() or st.st_size > dst.stat().st_size:
                    # only preserve recognizable run logs
                    info = parse_log(p)
                    if info is not None and (info.n_cmd >= 3 or info.finished):
                        dst.write_bytes(p.read_bytes())
            except OSError:
                continue


def scan_logs(limit: int = 60) -> list[LogInfo]:
    files: list[tuple[float, Path]] = []
    seen = set()
    # Archived full logs kept with the package test results (persistent).
    if RESULTS.exists():
        for pat in ("*.log", "*.out"):
            for p in RESULTS.rglob(pat):
                try:
                    st = p.stat()
                    if st.st_size >= 600:
                        rp = p.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            files.append((st.st_mtime, p))
                except OSError:
                    continue
    for d in SHELL_LOG_DIRS:
        if not d.exists():
            continue
        for p in d.glob("*.out"):
            try:
                st = p.stat()
                if st.st_size < 600:
                    continue
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append((st.st_mtime, p))
            except OSError:
                continue
    files.sort(reverse=True)
    logs: list[LogInfo] = []
    for mtime, p in files:
        info = parse_log(p)
        if info is not None:
            logs.append(info)
        if len(logs) >= limit:
            break
    logs.sort(key=lambda x: x.mtime, reverse=True)
    return logs


# --------------------------------------------------------------------------- #
# Captures
# --------------------------------------------------------------------------- #
def find_latest_capture() -> tuple[Path, list[Path]] | None:
    cands = []
    for d in RESULTS.iterdir() if RESULTS.exists() else []:
        if not d.is_dir():
            continue
        frames = sorted(d.glob("frame_*.npz"))
        if frames:
            cands.append((frames[-1].stat().st_mtime, frames))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1][-1], cands[0][1]


# --------------------------------------------------------------------------- #
# Graph helpers
# --------------------------------------------------------------------------- #
def _save(fig, name: str) -> Path:
    path = ASSETS / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def plot_leaderboard(runs: list[RunInfo]) -> Path:
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.30 * min(len(runs), 30) + 1.5)))
    shown = runs[-30:]
    labels, scores = [], []
    for r in shown:
        labels.append(f"{r.id}")
        scores.append(r.score)
    y = np.arange(len(shown))
    colors = [GREEN if r.penalty == 0 else (YELLOW if r.penalty < 25 else RED) for r in shown]
    ax.barh(y, scores, color=colors, alpha=0.88, height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("score = max(0, progress - penalty), points")
    ax.set_title("Latest 30 recorded runs: score")
    ax.grid(axis="x", alpha=0.5)
    for yi, r in zip(y, shown):
        ax.text(r.score + 1.5, yi, f"{r.score:.1f}  ({r.progress:.0f}/{r.track_length:.0f} m, -{r.penalty:.0f})",
                va="center", color=TEXT, fontsize=7.3)
    ax.set_xlim(0, max(20.0, max(scores) * 1.22))
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    fig.tight_layout()
    return _save(fig, "leaderboard.png")


def plot_score_history(runs: list[RunInfo]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.0))
    if runs:
        x = np.arange(len(runs))
        sx = [r.score for r in runs]
        px = [r.progress for r in runs]
        ax.plot(x, sx, marker="o", markersize=3.5, color=CYAN, label="score", linewidth=1.6)
        ax.plot(x, px, marker="s", markersize=2.5, color=ORANGE, label="progress (m)",
                linewidth=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([r.id.split("/")[0] for r in runs], rotation=65, ha="right", fontsize=7)
        best_i = int(np.argmax(sx))
        ax.annotate(f"best {sx[best_i]:.1f}", (best_i, sx[best_i]),
                    textcoords="offset points", xytext=(0, 10), color=GREEN, fontsize=8,
                    ha="center")
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
        ax.grid(alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No run reports yet", ha="center", va="center", color=MUTED, transform=ax.transAxes)
    ax.set_title("All recorded runs over time")
    ax.set_ylabel("score / progress")
    fig.tight_layout()
    return _save(fig, "score_history.png")


def plot_penalties(runs: list[RunInfo]) -> Path:
    latest = runs[-18:]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(latest))
    names = [r.id.split("/")[0] for r in latest]
    undamaged = [max(0, r.maize_touched - r.maize_damaged) for r in latest]
    damaged = [r.maize_damaged for r in latest]
    other = [r.other_touched for r in latest]
    sheep = [r.sheep_touched for r in latest]
    # penalty points by class
    p_und, p_dam, p_oth, p_sh = [u * 1 for u in undamaged], [d * 5 for d in damaged], \
        [o * 5 for o in other], [s * 25 for s in sheep]
    stacks = [p_und, p_dam, p_oth, p_sh]
    labels = ["maize touched (1pt)", "maize damaged (5pt)", "other objects (5pt)", "sheep (25pt)"]
    colors = [YELLOW, RED, ORANGE, PURPLE]
    bottom = np.zeros(len(latest))
    any_h = False
    for s, lab, col in zip(stacks, labels, colors):
        if sum(s) > 0:
            any_h = True
            ax.bar(x, s, bottom=bottom, label=lab, color=col, alpha=0.88, width=0.72)
            bottom += np.asarray(s, dtype=float)
    if not any_h:
        ax.text(0.5, 0.5, "No penalty points in latest runs", ha="center", va="center",
                color=GREEN, transform=ax.transAxes)
    else:
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7.5, loc="upper right")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("penalty points")
    ax.set_title("Penalty breakdown (latest 18 runs)")
    ax.grid(axis="y", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "penalties.png")


def plot_trajectories(logs: list[LogInfo]) -> Path:
    selected = [l for l in logs if len(l.trajectory) >= 6][:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), squeeze=False)
    for i in range(6):
        ax = axes[i // 3][i % 3]
        if i >= len(selected):
            ax.text(0.5, 0.5, "No more logs", ha="center", va="center", color=MUTED, transform=ax.transAxes)
            ax.set_axis_off()
            continue
        log = selected[i]
        tr = np.asarray(log.trajectory, dtype=float)
        # include final pose from telemetry; trajectory stores [t,x,y,yaw,v,w]
        pts = tr[:, 1:3]
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            vels = tr[:, 4]
            lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(0, 3.0), linewidth=2.2)
            lc.set_array(vels[:-1])
            ax.add_collection(lc)
            ax.scatter(pts[0, 0], pts[0, 1], marker="^", s=55, color=GREEN, zorder=5)
            ax.scatter(pts[-1, 0], pts[-1, 1], marker="s", s=35, color=ORANGE, zorder=5)
            pad = max(1.0, 0.18 * (pts.max(0) - pts.min(0)).max())
            ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
            ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
            ax.set_aspect("equal", adjustable="box")
        title = f"{log.time_label} | cmds={log.n_cmd}"
        if log.final:
            title += f" | score={log.final['score']:.1f} pen={log.final['penalty']:.0f}"
        elif log.n_cmd:
            title += " | (running / unfinished)"
        ax.set_title(title, fontsize=8.2)
        ax.grid(alpha=0.35)
        ax.tick_params(labelsize=6.5)
    fig.suptitle("Trajectory replay (colored by forward speed; ▲ start, ■ latest pose)", color=TEXT, y=1.01)
    fig.tight_layout()
    return _save(fig, "trajectories.png")


def _debug_key(tele: dict, names):
    for n in names:
        if n in tele.get("dbg", {}):
            return tele["dbg"][n]
    return None


def plot_telemetry(logs: list[LogInfo]) -> Path:
    selected = None
    for l in logs:
        if len(l.telemetry) >= 8:
            selected = l
            break
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
    if selected is None:
        for ax in axes:
            ax.text(0.5, 0.5, "No telemetry logs yet", ha="center", va="center",
                    color=MUTED, transform=ax.transAxes)
            ax.set_axis_off()
    else:
        tele = selected.telemetry
        ts = np.array([t["t"] for t in tele], dtype=float)
        ts = ts - ts[0]
        v = np.array([t["v"] for t in tele], dtype=float)
        w = np.array([t["w"] for t in tele], dtype=float)
        d = np.array([math.hypot(t["x"], t["y"]) for t in tele], dtype=float)
        ax = axes[0]
        ax.plot(ts, v, color=CYAN, linewidth=1.6, label="cmd v (m/s)")
        ax.plot(ts, w, color=ORANGE, linewidth=1.4, label="cmd w (rad/s)")
        ax.set_ylabel("command")
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7.5, ncol=2)
        ax.set_title(f"Latest telemetry log — {selected.time_label}  ({selected.n_cmd} commands, file {Path(selected.file).name})")

        ax = axes[1]
        ax.plot(ts, np.abs(w), color=YELLOW, linewidth=1.2, label="|cmd w|")
        ax.set_ylabel("|angular| (rad/s)")
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7)

        ax = axes[2]
        y0 = np.array([_debug_key(t, ["y0"]) or np.nan for t in tele], dtype=float)
        y3 = np.array([_debug_key(t, ["y3"]) or np.nan for t in tele], dtype=float)
        fit = np.array([_debug_key(t, ["fit"]) or np.nan for t in tele], dtype=float)
        if np.any(np.isfinite(y0)):
            ax.plot(ts, y0, color=PURPLE, linewidth=1.2, label="wall-centre estimate y0 (m)")
            ax.plot(ts, y3, color=BLUE, linewidth=1.0, alpha=0.8, label="lookahead y3 (m)")
            # validity markers if present
            if np.any(np.isfinite(fit)):
                good = fit >= 1
                ax.fill_between(ts, -3.3, 3.3, where=good, color=CYAN, alpha=0.07)
                ax.fill_between(ts, -3.3, 3.3, where=~good & np.isfinite(fit), color=RED, alpha=0.08)
            ax.set_ylim(-3.4, 3.4)
            ax.set_ylabel("lateral estimate (m)")
        else:
            L = np.array([_debug_key(t, ["L", "Lr"]) or np.nan for t in tele], dtype=float)
            R = np.array([_debug_key(t, ["R"]) or np.nan for t in tele], dtype=float)
            if np.any(np.isfinite(L)) or np.any(np.isfinite(R)):
                ax.plot(ts, L, color=PURPLE, linewidth=1.1, label="left clearance L")
                ax.plot(ts, R, color=BLUE, linewidth=1.1, label="right clearance R")
                ax.set_ylabel("clearance (m)")
            else:
                ax.plot(ts, d, color=BLUE, linewidth=1.1, label="odometry distance from origin (m)")
                ax.set_ylabel("odometry (m)")
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7.5, loc="upper right")
        ax.set_xlabel("time since first command (s)")
    fig.tight_layout()
    return _save(fig, "telemetry.png")


def plot_lidar_capture() -> tuple[Path | None, dict | None]:
    found = find_latest_capture()
    if not found:
        return None, None
    frame, frames = found
    try:
        d = np.load(frame)
        raw = d["pts"].astype(np.float64)
        odom = d["odom"] if "odom" in d else np.zeros(3)
        stamp = _safe_float(d["stamp"], 0.0) if "stamp" in d else 0.0
        sys.path.insert(0, str(PKG / "scripts"))
        import core  # noqa: E402
        mount = core.LidarMount()
        robot = core.transform_lidar_points(raw, mount)
        plane = core.estimate_ground_plane(robot, 9.0, 0.5)
        obs = core.extract_obstacles(robot, plane, 12.0, 0.25, 3.0)
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        if len(obs):
            xx = obs[:, 0]
            yy = obs[:, 1]
            zz = xx * 0 + 0  # placeholder
            if plane is not None:
                # height above local ground for coloring
                # raw heights not kept, recompute from robot points via nearest? just color by lateral
                pass
            sel = (xx >= -1.0) & (xx <= 10.0) & (np.abs(yy) <= 5.0)
            ox, oy = xx[sel], yy[sel]
            if len(ox):
                ax.scatter(ox, oy, s=2.5, alpha=0.45, c=YELLOW, label=f"obstacle returns (n={len(ox)})", rasterized=True)
            # obstacles inside nominal corridor
            inner = sel & (np.abs(yy) < 0.7)
            if np.count_nonzero(inner):
                ax.scatter(xx[inner], yy[inner], s=5.0, alpha=0.9, c=RED, label="inside center lane (<0.7 m)")
        # robot marker at origin + heading
        ax.annotate("", xy=(0.65, 0.0), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="->", color=CYAN, lw=2.2))
        ax.scatter([0], [0], marker="o", s=45, color=CYAN, zorder=6)
        ax.axvline(3.0, color=BLUE, linestyle=":", alpha=0.5)
        ax.text(3.05, 4.3, "pursuit lookahead", color=BLUE, fontsize=7)
        ax.set_xlim(-1.0, 10.0)
        ax.set_ylim(-5.0, 5.0)
        ax.set_xlabel("forward x in robot frame (m)")
        ax.set_ylabel("left y in robot frame (m)")
        ax.grid(alpha=0.35)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7, loc="upper right")
        title = f"Latest lidar capture: {frame.name}  (stamp {stamp:.1f}s, {len(raw)} raw points)"
        if len(odom) >= 3:
            title += f"\nodom=({odom[0]:.1f},{odom[1]:.1f},{odom[2]:+.2f} rad)"
        ax.set_title(title, fontsize=8.5)
        fig.tight_layout()
        out = _save(fig, "lidar_latest.png")
        meta = {"frame": str(frame), "n_frames": len(frames), "stamp": stamp,
                "raw_points": int(len(raw)), "odom": [float(x) for x in odom[:3]]}
        return out, meta
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Status JSON assembly
# --------------------------------------------------------------------------- #
def _run_dict(r: RunInfo) -> dict:
    return {
        "id": r.id, "time": r.time_label, "score": round(r.score, 2),
        "progress": round(r.progress, 2), "track_length": r.track_length,
        "penalty": r.penalty, "elapsed": r.elapsed, "time_limit": r.time_limit,
        "end_reason": r.end_reason, "maize_touched": r.maize_touched,
        "maize_damaged": r.maize_damaged, "other_objects_touched": r.other_touched,
        "sheep_touched": r.sheep_touched,
        "touched_maize": r.touched_names[:6], "touched_other": r.touched_other[:6],
        "seed": r.seed, "width": r.width, "sheep_configured": r.sheep_configured,
        "curves_density": r.curves_density, "path": r.path,
    }


def _log_dict(l: LogInfo, max_tel: int = 900) -> dict:
    return {
        "file": l.file, "time": l.time_label, "n_cmd": l.n_cmd,
        "finished": l.finished, "final": l.final,
        "track_length": l.track_length, "track_width": l.track_width, "seed": l.seed,
        "containers": l.containers, "collisions": l.collisions[:12],
        "telemetry": l.telemetry[-max_tel:],
    }


def build() -> dict:
    _style()
    ASSETS.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    try:
        sync_log_archive()
    except Exception:
        pass
    runs = scan_runs()
    logs = scan_logs(limit=40)
    generated = time.time()
    graphs = {}
    errors = {}
    try:
        graphs["leaderboard"] = plot_leaderboard(runs[-30:] if runs else [])
    except Exception as exc:
        errors["leaderboard"] = repr(exc)
    try:
        graphs["score_history"] = plot_score_history(runs)
    except Exception as exc:
        errors["score_history"] = repr(exc)
    try:
        graphs["penalties"] = plot_penalties(runs)
    except Exception as exc:
        errors["penalties"] = repr(exc)
    try:
        graphs["trajectories"] = plot_trajectories(logs)
    except Exception as exc:
        errors["trajectories"] = repr(exc)
    try:
        graphs["telemetry"] = plot_telemetry(logs)
    except Exception as exc:
        errors["telemetry"] = repr(exc)
    lidar_path, lidar_meta = None, None
    try:
        lidar_path, lidar_meta = plot_lidar_capture()
    except Exception as exc:
        errors["lidar"] = repr(exc)

    best = max(runs, key=lambda r: r.score) if runs else None
    latest_run = runs[-1] if runs else None
    latest_log = logs[0] if logs else None
    active_logs = [l for l in logs if not l.finished and (time.time() - l.mtime) < 8 * 3600]
    # Also consider fresh logs (recently modified) as active.
    active_logs = [l for l in logs if (time.time() - l.mtime) < max(15 * 60, (l.last_mtime - l.mtime) + 20 * 60)
                   and not l.finished]
    recent_runs = [_run_dict(r) for r in runs[-15:]]
    status = {
        "generated_at": generated,
        "generated_label": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(generated)),
        "package": "acorn_racer_swarm",
        "issue_url": "https://github.com/sibalzer/osnabotics_hack_ws/issues/1",
        "counts": {
            "runs": len(runs), "logs": len(logs),
            "active_logs": len(active_logs), "penalized_runs": sum(1 for r in runs if r.penalty > 0),
            "sheep_hits": sum(r.sheep_touched for r in runs),
            "best_score": round(best.score, 2) if best else 0.0,
            "latest_score": round(latest_run.score, 2) if latest_run else 0.0,
        },
        "best_run": _run_dict(best) if best else None,
        "latest_run": _run_dict(latest_run) if latest_run else None,
        "recent_runs": recent_runs,
        "latest_log": _log_dict(latest_log) if latest_log else None,
        "active_logs": [_log_dict(l, max_tel=40) for l in active_logs[-3:]],
        "graphs": {k: f"assets/{v.name}?t={int(generated)}" for k, v in graphs.items()},
        "lidar": {**(lidar_meta or {}), "graph": (f"assets/{lidar_path.name}?t={int(generated)}" if lidar_path else None)},
        "screenshots": {
            "dashboard": "screenshots/dashboard_latest.png" + "?t=" + str(int(generated)),
            "lidar": ("assets/lidar_latest.png?t=" + str(int(generated))) if lidar_path else None,
        },
        "errors": errors,
    }
    status_path = DASH / "status.json"
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    tmp.replace(status_path)
    return status


if __name__ == "__main__":
    st = build()
    print(json.dumps({
        "generated": st["generated_label"], "runs": st["counts"]["runs"],
        "logs": st["counts"]["logs"], "active_logs": st["counts"]["active_logs"],
        "best": st["counts"]["best_score"], "latest": st["counts"]["latest_score"],
        "graphs": sorted(st["graphs"].keys()), "errors": st["errors"],
    }, indent=2))
