#!/usr/bin/env python3
"""Build live dashboard data, graphs, animation payloads and screenshots.

Dev-only tooling under test/dashboard; not installed or used by the racer.
Scans only local run reports, curated evaluation logs and sensor captures
created by our own tests; it never reads generated track geometry for
controller input.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

PKG = Path(__file__).resolve().parents[2]
DASH = Path(__file__).resolve().parent
ASSETS = DASH / "assets"
SCREENSHOTS = DASH / "screenshots"
LIVE_DIR = DASH / "live"
RESULTS = PKG / "test" / "results"
_SHELL_ROOT = Path(os.environ.get(
    "ACORN_DASH_LOG_ROOT",
    str(Path.home() / ".local" / "share" / "opencode" / "shell"),
))
SHELL_LOG_DIRS = (
    [p for p in _SHELL_ROOT.glob("*") if p.is_dir()]
    if _SHELL_ROOT.exists() else []
)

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

# Curated evidence for the frozen production baseline (controller commit 481d556).
CURATED_RUNS = [
    ("A_practice180_v6b/run_1", "Final clean 180 s practice",
     "500 m x 1.0 m practice, seed 42, terrain 5 m, 1 sheep, 180 s"),
    ("stress_narrow30_v6/run_1", "Narrow hairpin stress",
     "600 m x 0.8 m, seed 424242, dense hairpins, terrain 5 m, 30 s"),
    ("A_paramA30_single/run_1", "Clean 30 s baseline",
     "500 m x 1.0 m practice, seed 42, 30 s"),
]
CURATED_BY_ID = {rid: (title, desc) for rid, title, desc in CURATED_RUNS}

# Production parameter summary shown by the dashboard baseline panel.
BASELINE = {
    "controller": "heading-fan clearance search",
    "commit": "481d556",
    "max_speed": 2.5,
    "max_turn_rate": 2.5,
    "lookahead": 6.0,
    "max_range": 12.0,
    "path_half_width": 0.32,
    "steering_gain": 1.6,
    "steering_filter": 0.55,
    "side_weight": 0.80,
    "continuity_weight": 0.50,
    "side_bias_deg": 30.0,
    "heading_step_deg": 2.5,
    "max_heading_deg": 90.0,
    "stop_distance": 0.90,
    "slow_distance": 3.5,
    "sensor": "Ouster OS1-32, 32 lines, 20 deg pitch, +-90 deg fan, 10 Hz",
    "tests": "15/15 offline tests (test/test_core.py)",
}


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


def _dbg_float(dbg: dict, key: str, default: float) -> float:
    v = _safe_float(dbg.get(key), default)
    return default if v is None else v


def _short_id(run_id: str) -> str:
    return run_id.split("/")[0]


def _penalty_color(penalty: float, sheep: int = 0) -> str:
    if penalty <= 0:
        return GREEN
    if penalty >= 25 or sheep > 0:
        return RED
    return YELLOW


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
    terrain_amplitude: float | None = None
    dynamic_spectators: float | None = None
    touched_names: list[str] = field(default_factory=list)
    touched_other: list[str] = field(default_factory=list)
    touched_sheep: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.penalty <= 0 and not (
            self.maize_touched or self.other_touched or self.sheep_touched
        )

    @property
    def avg_speed(self) -> float:
        return self.progress / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def contact_count(self) -> int:
        return self.maize_touched + self.other_touched + self.sheep_touched

    @property
    def curated(self) -> bool:
        return self.id in CURATED_BY_ID

    @property
    def title(self) -> str | None:
        return CURATED_BY_ID[self.id][0] if self.curated else None

    @property
    def description(self) -> str | None:
        return CURATED_BY_ID[self.id][1] if self.curated else None


def _sim_params(run_json: Path) -> dict:
    candidates = [
        run_json.with_name("run_1_sim.yaml"),
        run_json.with_name(f"{run_json.stem}_sim.yaml"),
        run_json.parent / "sim.yaml",
    ]
    sim_yaml = next((p for p in candidates if p.exists()), None)
    out = {}
    if sim_yaml is None:
        return out
    try:
        text = sim_yaml.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for key in ("seed", "track_width", "track_length", "track_curve_density",
                "terrain_amplitude", "num_dynamic_spectators", "num_sheep",
                "border_rows", "eval_time_limit"):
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
        sim = _sim_params(p)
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
            terrain_amplitude=sim.get("terrain_amplitude"),
            dynamic_spectators=sim.get("num_dynamic_spectators"),
            touched_names=list(j.get("touched_maize_plants") or []),
            touched_other=list(j.get("touched_other_objects") or []),
            touched_sheep=list(j.get("touched_sheep") or []),
        ))
    runs.sort(key=lambda r: r.mtime)
    return runs


# --------------------------------------------------------------------------- #
# Evaluation log parsing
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
    collisions: list[str] = field(default_factory=list)
    trajectory: list[list] = field(default_factory=list)  # rows: t,x,y,yaw,v,w
    telemetry: list[dict] = field(default_factory=list)


def _parse_debug(s: str | None) -> dict:
    out: dict = {}
    if not s:
        return out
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
        prefix = text[max(0, cm.start() - 240):cm.start()]
        stamps = STAMP_RE.findall(prefix)
        ts = float(stamps[-1]) if stamps else info.mtime + info.n_cmd * 0.1
        info.trajectory.append([ts, x, y, yaw, v, w])
        info.telemetry.append({
            "t": ts, "x": x, "y": y, "yaw": yaw, "v": v, "w": w,
            "dbg": dbg,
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
    if info.n_cmd == 0 and not info.finished:
        return None
    return info


def scan_logs(limit: int = 40) -> list[LogInfo]:
    """Read curated evaluation logs retained under test/results/logs (not auto fragments)."""
    logs: list[LogInfo] = []
    log_dir = RESULTS / "logs"
    if not log_dir.exists():
        return logs
    files = sorted(
        [p for p in log_dir.glob("*.log") if p.is_file()],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    for p in files:
        try:
            if p.stat().st_size < 600:
                continue
            info = parse_log(p)
        except OSError:
            continue
        if info is None:
            continue
        if info.n_cmd < 4 and not info.finished:
            continue
        logs.append(info)
        if len(logs) >= limit:
            break
    logs.sort(key=lambda l: l.mtime, reverse=True)
    return logs


LIVE_WINDOW_S = 45.0


def scan_live_logs() -> list[LogInfo]:
    """Detect genuinely fresh live evaluation logs; ignore stray shell printouts."""
    now = time.time()
    found: list[LogInfo] = []
    for d in SHELL_LOG_DIRS:
        if not d.exists():
            continue
        for p in d.glob("*.out"):
            try:
                st = p.stat()
                if st.st_size < 600 or (now - st.st_mtime) > LIVE_WINDOW_S:
                    continue
                info = parse_log(p)
            except OSError:
                continue
            if info is None or info.finished or info.n_cmd < 5:
                continue
            # A real live evaluation log includes the track header; plain shell
            # printouts of old cmd lines are not active simulations.
            if info.track_length is None:
                continue
            found.append(info)
    found.sort(key=lambda l: l.mtime, reverse=True)
    return found[:3]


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


def _no_data(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED,
            transform=ax.transAxes, fontsize=10)
    ax.set_axis_off()


def plot_top_runs(runs: list[RunInfo]) -> Path:
    """Top retained runs by score; replaces the noisy latest-30-only chart."""
    top = sorted(runs, key=lambda r: r.score, reverse=True)[:12]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not top:
        _no_data(ax, "No run reports yet")
    else:
        labels = [_short_id(r.id) for r in top]
        scores = [r.score for r in top]
        y = np.arange(len(top))
        colors = [_penalty_color(r.penalty, r.sheep_touched) for r in top]
        ax.barh(y, scores, color=colors, alpha=0.90, height=0.70)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("score = max(0, progress - penalty), points")
        ax.set_title("Top retained runs by score (green = clean, red/yellow = penalized)")
        ax.grid(axis="x", alpha=0.5)
        for yi, r in zip(y, top):
            label = f"{r.score:.1f}  ({r.progress:.0f}/{r.track_length:.0f} m, -{r.penalty:.0f})"
            if r.curated:
                label += "  [curated]"
            ax.text(r.score + max(2.0, max(scores) * 0.012), yi, label,
                    va="center", color=TEXT, fontsize=7.3)
        ax.set_xlim(0, max(25.0, max(scores) * 1.42))
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_color(GRID)
    fig.tight_layout()
    return _save(fig, "leaderboard.png")


def plot_throughput(runs: list[RunInfo]) -> Path:
    """Progress vs elapsed time scatter with average-speed guide rays."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    valid = [r for r in runs if r.elapsed > 1.0 and r.progress >= 0]
    if not valid:
        _no_data(ax, "No timing data yet")
    else:
        for r in valid:
            col = _penalty_color(r.penalty, r.sheep_touched)
            marker = "*" if r.curated else "o"
            size = 170 if r.curated else 46
            edge = "white" if r.curated else col
            ax.scatter(r.elapsed, r.progress, s=size, marker=marker,
                       color=col, edgecolors=edge, linewidths=0.9,
                       alpha=0.88, zorder=5 if r.curated else 3)
        # average-speed reference rays
        max_x = max(200.0, max(r.elapsed for r in valid) * 1.05)
        max_y = max(120.0, max(r.progress for r in valid) * 1.14)
        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)
        for sp, col in ((1.5, MUTED), (2.0, BLUE), (2.5, CYAN)):
            xx = np.array([0.0, min(max_x, max_y / sp)])
            ax.plot(xx, sp * xx, linestyle=":", linewidth=1.0, color=col, alpha=0.65)
            if max_y / sp >= max_x * 0.92:
                ax.text(max_x * 0.94, sp * max_x * 0.94, f"{sp:.1f} m/s",
                        rotation=math.degrees(math.atan2(sp, 1.0)),
                        color=col, fontsize=7, alpha=0.9, ha="center", va="center")
        # label curated runs; offset labels to reduce overlap
        for r in valid:
            if not r.curated:
                continue
            ax.annotate(f"{_short_id(r.id)} · {r.score:.1f}",
                        (r.elapsed, r.progress), textcoords="offset points",
                        xytext=(7, -11), color=TEXT, fontsize=7.2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GREEN,
                   markersize=8, label="clean run"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=YELLOW,
                   markersize=8, label="penalty < 25"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=RED,
                   markersize=8, label="penalty >= 25 / sheep"),
            Line2D([0], [0], marker="*", color="none", markerfacecolor="white",
                   markeredgecolor=GRID, markersize=11, label="curated validation"),
        ]
        ax.legend(handles=handles, facecolor=PANEL, edgecolor=GRID,
                  labelcolor=TEXT, fontsize=7.5, loc="upper left")
        ax.set_xlabel("elapsed time (s)")
        ax.set_ylabel("progress along track (m)")
        ax.set_title("Throughput scatter: progress vs elapsed time (all retained runs)")
        ax.grid(alpha=0.45)
    fig.tight_layout()
    return _save(fig, "progress_scatter.png")


def plot_penalties(runs: list[RunInfo]) -> Path:
    """Penalty cost breakdown across the most recent penalized runs only."""
    penalized = [r for r in runs if r.penalty > 0][-12:]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not penalized:
        _no_data(ax, "No penalized runs in retained reports")
    else:
        x = np.arange(len(penalized))
        names = [_short_id(r.id) for r in penalized]
        p_und = [max(0, r.maize_touched - r.maize_damaged) * 1 for r in penalized]
        p_dam = [r.maize_damaged * 5 for r in penalized]
        p_oth = [r.other_touched * 5 for r in penalized]
        p_sh = [r.sheep_touched * 25 for r in penalized]
        stacks = [p_und, p_dam, p_oth, p_sh]
        labels = ["maize touched (1 pt)", "maize damaged (5 pt)",
                  "other objects (5 pt)", "sheep (25 pt)"]
        colors = [YELLOW, RED, ORANGE, PURPLE]
        bottom = np.zeros(len(penalized), dtype=float)
        for stack, lab, col in zip(stacks, labels, colors):
            if sum(stack) > 0:
                ax.bar(x, stack, bottom=bottom, label=lab, color=col,
                       alpha=0.88, width=0.72)
                bottom += np.asarray(stack, dtype=float)
        for xi, total in zip(x, bottom):
            ax.text(xi, total + max(0.4, max(bottom) * 0.02), f"{total:.0f}",
                    ha="center", va="bottom", color=TEXT, fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7.5)
        ax.set_ylabel("penalty points")
        ax.set_title("Penalty breakdown — latest 12 penalized runs")
        ax.set_ylim(0, max(bottom) * 1.18 + 1)
        ax.grid(axis="y", alpha=0.5)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                  fontsize=7.5, loc="upper right")
    fig.tight_layout()
    return _save(fig, "penalties.png")


def _telemetry_xy(tele: list[dict]) -> tuple[np.ndarray, str]:
    """Return a monotonic x-axis for telemetry, falling back to sample index."""
    ts = np.array([t["t"] for t in tele], dtype=float)
    n = len(ts)
    if n >= 2:
        d = np.diff(ts)
        span = ts[-1] - ts[0]
        if np.all(d >= -1e-4) and 0.0 < span < 600.0 and np.all(d < 30.0):
            return ts - ts[0], "time since first command (s)"
    return np.arange(n, dtype=float), "command sample #"


def _event_onsets(values: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=int)
    active = values >= threshold
    prev = np.concatenate(([False], active[:-1]))
    return np.flatnonzero(active & ~prev)


def _event_markers(tele: list[dict], key: str) -> list[tuple[float, float]]:
    vals = np.array([_safe_float(t.get("dbg", {}).get(key), 0.0) or 0.0 for t in tele])
    idxs = _event_onsets(vals)
    return [(float(tele[i]["x"]), float(tele[i]["y"])) for i in idxs]


def plot_trajectories(logs: list[LogInfo]) -> Path:
    """Six-panel trajectory replay for the latest finished curated logs."""
    finished = [l for l in logs if l.final and len(l.trajectory) >= 4]
    if len(finished) < 6:
        extra = [l for l in logs if l not in finished and len(l.trajectory) >= 4]
        finished = finished + extra
    selected = finished[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), squeeze=False)
    for i in range(6):
        ax = axes[i // 3][i % 3]
        if i >= len(selected):
            _no_data(ax, "No more logs")
            continue
        log = selected[i]
        tr = np.asarray(log.trajectory, dtype=float)
        pts = tr[:, 1:3]
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            vels = np.clip(tr[:, 4], 0.0, 3.0)
            lc = LineCollection(segs, cmap="viridis",
                                norm=plt.Normalize(-1.5, 3.0), linewidth=2.3)
            lc.set_array(vels[:-1])
            ax.add_collection(lc)
            ax.scatter(pts[0, 0], pts[0, 1], marker="^", s=60, color=GREEN, zorder=6)
            ax.scatter(pts[-1, 0], pts[-1, 1], marker="s", s=40, color=ORANGE, zorder=6)
            # Mark reverse-recovery and sheep-wait onsets on the path.
            for xi, yi in _event_markers(log.telemetry, "rec"):
                ax.scatter([xi], [yi], marker="x", s=34, color=RED, linewidths=1.6, zorder=7)
            for xi, yi in _event_markers(log.telemetry, "shw"):
                ax.scatter([xi], [yi], marker="o", s=42, facecolors="none",
                           edgecolors=CYAN, linewidths=1.4, zorder=7)
            pad = max(1.0, 0.18 * (pts.max(0) - pts.min(0)).max())
            ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
            ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
            ax.set_aspect("equal", adjustable="box")
        title = f"{Path(log.file).stem} | {log.time_label} | cmds={log.n_cmd}"
        if log.final:
            title += f" | score={log.final['score']:.1f} pen={log.final['penalty']:.0f}"
        elif log.n_cmd:
            title += " | unfinished"
        ax.set_title(title, fontsize=8.0)
        ax.grid(alpha=0.35)
        ax.tick_params(labelsize=6.5)
    fig.suptitle("Trajectory replay — odometry path colored by forward speed", color=TEXT, y=0.995)
    fig.text(0.5, 0.005,
             "▲ start   ■ end   × reverse-recovery onset   ○ sheep-wait onset; "
             "curated evaluation logs only",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=[0, 0.025, 1, 0.97])
    return _save(fig, "trajectories.png")


def _debug_array(tele: list[dict], keys: list[str]) -> np.ndarray:
    out = np.full(len(tele), np.nan, dtype=float)
    for i, t in enumerate(tele):
        dbg = t.get("dbg", {})
        for k in keys:
            if k in dbg and dbg[k] is not None:
                val = _safe_float(dbg[k])
                if val is not None:
                    out[i] = val
                    break
    return out


def plot_telemetry(logs: list[LogInfo]) -> tuple[Path, LogInfo | None]:
    """Four-row telemetry: commands, clearances, heading fan terms, safety states."""
    candidates = [l for l in logs if l.final and len(l.telemetry) >= 8]
    if not candidates:
        candidates = [l for l in logs if len(l.telemetry) >= 8]
    selected = candidates[0] if candidates else None
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.8), sharex=True)
    if selected is None:
        for ax in axes:
            _no_data(ax, "No telemetry logs yet")
    else:
        tele = selected.telemetry
        x, x_label = _telemetry_xy(tele)
        v = np.array([t["v"] for t in tele], dtype=float)
        w = np.array([t["w"] for t in tele], dtype=float)

        ax = axes[0]
        ax.plot(x, v, color=CYAN, linewidth=1.8, label="cmd v (m/s)")
        ax.plot(x, w, color=ORANGE, linewidth=1.4, alpha=0.9, label="cmd w (rad/s)")
        ax.axhline(0.0, color=MUTED, linewidth=0.7, alpha=0.6)
        ax.set_ylabel("command")
        ax.set_ylim(-2.7, 3.1)
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                  fontsize=7.5, ncol=2, loc="upper left")
        score_txt = (f"  score={selected.final['score']:.1f}, penalty={selected.final['penalty']:.0f}"
                     if selected.final else "")
        ax.set_title(
            f"Latest finished telemetry — {Path(selected.file).stem} | {selected.time_label} | "
            f"{selected.n_cmd} commands{score_txt}",
            fontsize=9.5,
        )

        ax = axes[1]
        L = _debug_array(tele, ["L", "Lr"])
        R = _debug_array(tele, ["R"])
        c0 = _debug_array(tele, ["c0"])
        bc = _debug_array(tele, ["bc"])
        for arr, col, lab in ((L, PURPLE, "left side distance L"),
                              (R, BLUE, "right side distance R"),
                              (c0, CYAN, "forward corridor clearance c0"),
                              (bc, ORANGE, "chosen-heading clearance bc")):
            if np.any(np.isfinite(arr)):
                ax.plot(x, arr, color=col, linewidth=1.15 if lab.startswith(("left", "right")) else 1.6,
                        alpha=0.82 if lab.startswith(("left", "right")) else 0.95, label=lab)
        ax.axhline(BASELINE["stop_distance"], color=RED, linestyle="--", linewidth=1.0,
                   label=f"stop {BASELINE['stop_distance']:.2f} m")
        ax.axhline(BASELINE["slow_distance"], color=YELLOW, linestyle=":", linewidth=1.0,
                   label=f"slow {BASELINE['slow_distance']:.1f} m")
        ax.set_ylim(0, 12.6)
        ax.set_ylabel("clearance (m)")
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                  fontsize=7.2, ncol=3, loc="upper right")

        ax = axes[2]
        bh = _debug_array(tele, ["bh"])
        dh = _debug_array(tele, ["dh"])
        ch = _debug_array(tele, ["ch"])
        for arr, col, lab in ((bh, CYAN, "chosen heading bh"),
                              (dh, ORANGE, "desired heading dh"),
                              (ch, PURPLE, "continuity heading ch")):
            if np.any(np.isfinite(arr)):
                ax.plot(x, arr, color=col, linewidth=1.3 if lab.startswith("chosen") else 1.0,
                        alpha=0.95 if lab.startswith("chosen") else 0.75, label=lab)
        ax.axhline(0.0, color=MUTED, linewidth=0.7, alpha=0.5)
        ax.set_ylim(-100, 100)
        ax.set_ylabel("heading (deg)")
        ax.grid(alpha=0.45)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                  fontsize=7.5, ncol=3, loc="upper right")

        ax = axes[3]
        shw = _debug_array(tele, ["shw"])
        rec = _debug_array(tele, ["rec"])
        shsw = _debug_array(tele, ["shsw"])
        for arr, col, lab in ((shw, PURPLE, "sheep wait active (shw)"),
                              (rec, RED, "reverse recovery active (rec)"),
                              (shsw, CYAN, "sheep noticed/sustained (shsw)")):
            if np.any(np.isfinite(arr)):
                vals = np.nan_to_num(arr, nan=0.0) >= 0.5
                ax.fill_between(x, 0, 0.38 if lab.startswith("sheep wait") else (0.66 if lab.startswith("reverse") else 0.20),
                                where=vals, step="post", color=col, alpha=0.35, linewidth=0)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 1])
        ax.set_ylabel("state")
        ax.grid(alpha=0.45)
        handles = [
            Line2D([0], [0], color=PURPLE, lw=5, alpha=0.55, label="sheep wait"),
            Line2D([0], [0], color=RED, lw=5, alpha=0.55, label="reverse recovery"),
            Line2D([0], [0], color=CYAN, lw=5, alpha=0.45, label="sheep noticed"),
        ]
        ax.legend(handles=handles, facecolor=PANEL, edgecolor=GRID,
                  labelcolor=TEXT, fontsize=7.5, ncol=3, loc="upper right")
        ax.set_xlabel(x_label)

    fig.tight_layout()
    return _save(fig, "telemetry.png"), selected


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
        params = core.ControllerParams(
            max_speed=BASELINE["max_speed"],
            max_turn_rate=BASELINE["max_turn_rate"],
            path_half_width=BASELINE["path_half_width"],
            steering_gain=BASELINE["steering_gain"],
            steering_filter=BASELINE["steering_filter"],
            stop_distance=BASELINE["stop_distance"],
            slow_distance=BASELINE["slow_distance"],
            side_weight=BASELINE["side_weight"],
            continuity_weight=BASELINE["continuity_weight"],
            side_bias_deg=BASELINE["side_bias_deg"],
            heading_step_deg=BASELINE["heading_step_deg"],
            max_heading_deg=BASELINE["max_heading_deg"],
        )
        plane = core.estimate_ground_plane(robot, params.ground_range, params.ground_cell_size)
        obs = core.extract_obstacles(robot, plane, params.max_range,
                                     params.min_height, params.max_height)
        # Reconstruct masked obstacle heights for coloring.
        xr, yr, zr = robot[:, 0], robot[:, 1], robot[:, 2]
        dr = np.hypot(xr, yr)
        if plane is None:
            gr = np.zeros_like(zr)
        else:
            gr = plane[0] * xr + plane[1] * yr + plane[2]
        hr = zr - gr
        omask = (
            (dr >= 0.25) & (dr <= params.max_range)
            & (hr >= params.min_height) & (hr <= params.max_height)
        )
        oh = hr[omask]

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.4, 5.9),
            gridspec_kw={"width_ratios": [1.30, 1.0]},
        )
        # Left: top-down obstacle map in robot frame.
        if len(obs):
            ox, oy = obs[:, 0], obs[:, 1]
            sel = (ox >= -1.0) & (ox <= params.max_range + 0.2) & (np.abs(oy) <= 6.0)
            ox, oy = ox[sel], oy[sel]
            ohs = oh[sel] if len(oh) == len(obs) else None
            if len(ox):
                if ohs is not None and len(ohs) == len(ox):
                    sc = ax1.scatter(ox, oy, s=4.2, alpha=0.62, c=ohs,
                                     cmap="viridis", vmin=0.3, vmax=3.0,
                                     label=f"obstacle returns (n={len(ox)})",
                                     rasterized=True)
                    cbar = fig.colorbar(sc, ax=ax1, fraction=0.045, pad=0.02)
                    cbar.set_label("height above local ground (m)", fontsize=8)
                else:
                    ax1.scatter(ox, oy, s=4.2, alpha=0.55, c=YELLOW,
                                label=f"obstacle returns (n={len(ox)})", rasterized=True)
        # nominal planned corridor edges
        for side in (-1.0, 1.0):
            ax1.plot([0.0, params.max_range], [side * params.path_half_width] * 2,
                     color=CYAN, linestyle="--", linewidth=0.9, alpha=0.65)
        ax1.plot([], [], color=CYAN, linestyle="--", linewidth=0.9,
                 label=f"corridor edges ±{params.path_half_width:.2f} m")
        # robot arrow
        ax1.annotate("", xy=(0.8, 0.0), xytext=(0.0, 0.0),
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.2))
        ax1.scatter([0], [0], marker="o", s=48, color=GREEN, zorder=6)

        # heading fan and single-frame scorer (continuity prior 0).
        if len(obs):
            headings = core.corridor_headings(obs, params)
            clear = core.heading_clearances(obs, headings, params)
            left, right = core.side_distances(obs, params)
            denom = max(left, right, 1e-6)
            side_error = float(np.clip((left - right) / denom, -1.0, 1.0))
            dh = side_error * math.radians(params.side_bias_deg)
        else:
            headings = core.corridor_headings(np.empty((0, 2)), params)
            clear = np.full(headings.shape, params.max_range, dtype=float)
            left = right = params.max_range
            side_error = 0.0
            dh = 0.0
        score = clear - params.side_weight * np.abs(headings - dh) - params.continuity_weight * np.abs(headings)
        best_idx = int(np.argmax(score))
        best_heading = float(headings[best_idx])
        best_clear = float(clear[best_idx])
        length = max(0.6, min(best_clear, params.max_range))
        ax1.plot([0.0, length * math.cos(best_heading)],
                 [0.0, length * math.sin(best_heading)],
                 color=ORANGE, linewidth=2.0, label="chosen heading ray")
        ax1.annotate(f"chosen {math.degrees(best_heading):+.1f}°  clear {best_clear:.2f} m",
                     xy=(0.9 * length * math.cos(best_heading), 0.9 * length * math.sin(best_heading)),
                     xytext=(0.5, 5.2), textcoords="data", color=ORANGE, fontsize=7.5)
        ax1.set_xlim(-1.0, params.max_range + 0.5)
        ax1.set_ylim(-6.2, 6.2)
        ax1.set_xlabel("forward x in robot frame (m)")
        ax1.set_ylabel("left y in robot frame (m)")
        ax1.set_aspect("equal", adjustable="box")
        ax1.grid(alpha=0.35)
        ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                   fontsize=7, loc="lower right")
        title = (f"Latest lidar capture: {frame.name} (stamp {stamp:.1f}s, "
                 f"{len(raw)} raw points, {len(obs)} obstacle points)")
        if len(odom) >= 3:
            title += f"\nodom=({odom[0]:.1f}, {odom[1]:.1f}, {odom[2]:+.2f} rad)"
        ax1.set_title(title, fontsize=8.4)

        # Right: heading-fan clearance and score argmax.
        deg = np.degrees(headings)
        ax2.plot(deg, clear, color=CYAN, linewidth=1.6, label="forward clearance")
        ax2.plot(deg, score, color=PURPLE, linewidth=1.2, alpha=0.8,
                 label="single-frame score (continuity prior 0)")
        ax2.axvline(math.degrees(dh), color=ORANGE, linestyle="--", linewidth=1.1,
                    label=f"desired heading {math.degrees(dh):+.1f}°")
        ax2.axvline(math.degrees(best_heading), color=GREEN, linestyle="-", linewidth=1.2,
                    label=f"chosen {math.degrees(best_heading):+.1f}°")
        ax2.axhline(params.stop_distance, color=RED, linestyle=":", linewidth=1.0)
        ax2.axhline(params.slow_distance, color=YELLOW, linestyle=":", linewidth=1.0)
        ax2.set_xlim(-90, 90)
        ax2.set_ylim(0, 12.5)
        ax2.set_xlabel("candidate heading in robot frame (deg)")
        ax2.set_ylabel("clearance / score (m)")
        ax2.set_title("Heading-fan clearance and single-frame argmax", fontsize=8.8)
        ax2.grid(alpha=0.4)
        ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                   fontsize=7.2, loc="lower center")
        fig.tight_layout()
        out = _save(fig, "lidar_latest.png")
        meta = {
            "frame": str(frame), "n_frames": len(frames), "stamp": stamp,
            "raw_points": int(len(raw)), "obstacle_points": int(len(obs)),
            "odom": [float(x) for x in odom[:3]],
            "chosen_heading_deg": round(math.degrees(best_heading), 1),
            "chosen_clearance": round(best_clear, 2),
            "desired_heading_deg": round(math.degrees(dh), 1),
            "left": round(float(left), 2), "right": round(float(right), 2),
            "side_error": round(side_error, 3),
        }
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
        "touched_maize": r.touched_names[:6],
        "touched_other": r.touched_other[:6],
        "touched_sheep": r.touched_sheep[:4],
        "clean": r.clean, "contact_count": r.contact_count,
        "avg_speed": round(r.avg_speed, 2),
        "seed": r.seed, "width": r.width, "sheep_configured": r.sheep_configured,
        "curves_density": r.curves_density,
        "terrain_amplitude": r.terrain_amplitude,
        "dynamic_spectators": r.dynamic_spectators,
        "curated": r.curated, "title": r.title, "description": r.description,
        "path": r.path,
    }


def _log_summary(l: LogInfo) -> dict:
    return {
        "file": l.file, "name": Path(l.file).stem, "time": l.time_label,
        "n_cmd": l.n_cmd, "finished": l.finished, "final": l.final,
        "track_length": l.track_length, "track_width": l.track_width,
        "seed": l.seed, "collisions": l.collisions[:12],
    }


def _live_dict(l: LogInfo, max_tel: int = 8) -> dict:
    d = _log_summary(l)
    tail = l.telemetry[-max_tel:]
    d["telemetry"] = [
        {"t": t["t"], "x": t["x"], "y": t["y"], "yaw": t["yaw"],
         "v": t["v"], "w": t["w"], "dbg": t["dbg"]}
        for t in tail
    ]
    return d


def _anim_record(l: LogInfo, max_points: int = 260) -> dict:
    tele = l.telemetry
    if not tele:
        return {}
    step = max(1, int(math.ceil(len(tele) / max_points)))
    pts = []
    for i in range(0, len(tele), step):
        t = tele[i]
        dbg = t.get("dbg", {})
        flags = 0
        if (_safe_float(dbg.get("shw"), 0.0) or 0.0) >= 0.5:
            flags |= 1
        if (_safe_float(dbg.get("rec"), 0.0) or 0.0) >= 0.5:
            flags |= 2
        if (_safe_float(dbg.get("shsw"), 0.0) or 0.0) >= 0.5:
            flags |= 4
        pts.append([
            round(float(t["x"]), 3), round(float(t["y"]), 3),
            round(float(t["yaw"]), 4), round(float(t["v"]), 2),
            round(float(t["w"]), 2), flags,
            round(_dbg_float(dbg, "c0", 12.0), 2),
            round(_dbg_float(dbg, "L", 12.0), 2),
            round(_dbg_float(dbg, "R", 12.0), 2),
            round(_dbg_float(dbg, "dist", 0.0), 1),
        ])
    return {
        "name": Path(l.file).stem,
        "time": l.time_label,
        "n_cmd": l.n_cmd,
        "finished": l.finished,
        "score": l.final["score"] if l.final else None,
        "penalty": l.final["penalty"] if l.final else None,
        "progress": l.final["progress"] if l.final else None,
        "track_length": l.track_length,
        "track_width": l.track_width,
        "seed": l.seed,
        "points": pts,
    }


def _select_animation_logs(logs: list[LogInfo], limit: int = 6) -> list[LogInfo]:
    by_name = {Path(l.file).name: l for l in logs}
    out: list[LogInfo] = []
    for name in ("A_practice180_v6b.log", "stress_narrow30_v6.log", "A_paramA30_single.log"):
        l = by_name.get(name)
        if l is not None and len(l.telemetry) >= 6 and l not in out:
            out.append(l)
    for l in logs:
        if len(out) >= limit:
            break
        if len(l.telemetry) >= 6 and l not in out:
            out.append(l)
    return out[:limit]


def build() -> dict:
    _style()
    ASSETS.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    runs = scan_runs()
    logs = scan_logs(limit=40)
    live_logs = scan_live_logs()
    generated = time.time()
    graphs = {}
    errors = {}
    try:
        graphs["leaderboard"] = plot_top_runs(runs)
    except Exception as exc:
        errors["leaderboard"] = repr(exc)
    try:
        graphs["progress_scatter"] = plot_throughput(runs)
    except Exception as exc:
        errors["progress_scatter"] = repr(exc)
    try:
        graphs["penalties"] = plot_penalties(runs)
    except Exception as exc:
        errors["penalties"] = repr(exc)
    try:
        graphs["trajectories"] = plot_trajectories(logs)
    except Exception as exc:
        errors["trajectories"] = repr(exc)
    telemetry_log = None
    try:
        graphs["telemetry"], telemetry_log = plot_telemetry(logs)
    except Exception as exc:
        errors["telemetry"] = repr(exc)
    lidar_path, lidar_meta = None, None
    try:
        lidar_path, lidar_meta = plot_lidar_capture()
        if lidar_path is not None:
            graphs["lidar"] = lidar_path
    except Exception as exc:
        errors["lidar"] = repr(exc)

    clean_runs = [r for r in runs if r.clean]
    best = max(runs, key=lambda r: r.score) if runs else None
    best_clean = max(clean_runs, key=lambda r: r.score) if clean_runs else None
    latest_run = max(runs, key=lambda r: r.mtime) if runs else None
    curated_rows = []
    for rid, title, desc in CURATED_RUNS:
        match = next((r for r in runs if r.id == rid), None)
        if match is None:
            continue
        d = _run_dict(match)
        d["title"] = title
        d["description"] = desc
        d["curated"] = True
        curated_rows.append(d)
    contacts = {
        "maize_touched": sum(r.maize_touched for r in runs),
        "maize_damaged": sum(r.maize_damaged for r in runs),
        "other_objects": sum(r.other_touched for r in runs),
        "sheep": sum(r.sheep_touched for r in runs),
    }
    contacts["total"] = contacts["maize_touched"] + contacts["other_objects"] + contacts["sheep"]
    latest_log = telemetry_log or (logs[0] if logs else None)
    stream_info = LIVE_DIR / "gazebo_stream.info"
    gazebo_stream = {
        "exists": False, "active": False, "age_s": None,
        "url": "http://127.0.0.1:8778/stream.mjpg",
        "snapshot": "http://127.0.0.1:8778/snapshot.jpg",
        "port": 8778, "fps": 10,
    }
    if stream_info.exists():
        try:
            st = stream_info.stat()
            age = max(0.0, time.time() - st.st_mtime)
            text = stream_info.read_text(encoding="utf-8", errors="replace")[:200]
            gazebo_stream.update(
                exists=True, age_s=round(age, 1),
                active=(age < 15.0 and "active=1" in text),
                mtime=st.st_mtime,
            )
        except OSError:
            pass
    status = {
        "generated_at": generated,
        "generated_label": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(generated)),
        "package": "acorn_racer_swarm",
        "issue_url": "https://github.com/sibalzer/osnabotics_hack_ws/issues/1",
        "baseline": BASELINE,
        "counts": {
            "runs": len(runs),
            "clean_runs": len(clean_runs),
            "penalized_runs": sum(1 for r in runs if r.penalty > 0),
            "curated_runs": len(curated_rows),
            "logs": len(logs),
            "best_score": round(best.score, 2) if best else 0.0,
            "latest_score": round(latest_run.score, 2) if latest_run else 0.0,
            "contacts": contacts,
        },
        "best_run": _run_dict(best) if best else None,
        "best_clean_run": _run_dict(best_clean) if best_clean else None,
        "latest_run": _run_dict(latest_run) if latest_run else None,
        "validation_runs": curated_rows,
        "runs": [_run_dict(r) for r in runs],
        "latest_log": _log_summary(latest_log) if latest_log else None,
        "live": {
            "active": bool(live_logs),
            "logs": [_live_dict(l, max_tel=8) for l in live_logs],
            "window_s": int(LIVE_WINDOW_S),
        },
        "animations": [
            _anim_record(l) for l in _select_animation_logs(logs, limit=6)
            if l.telemetry
        ],
        "graphs": {k: f"assets/{v.name}?t={int(generated)}" for k, v in graphs.items()},
        "lidar": {**(lidar_meta or {}),
                  "graph": (f"assets/{lidar_path.name}?t={int(generated)}"
                            if lidar_path else None)},
        "gazebo_stream": gazebo_stream,
        "screenshots": {
            "dashboard": "screenshots/dashboard_latest.png" + "?t=" + str(int(generated)),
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
        "clean": st["counts"]["clean_runs"], "logs": st["counts"]["logs"],
        "active_live": len(st["live"]["logs"]), "best": st["counts"]["best_score"],
        "latest": st["counts"]["latest_score"], "animations": len(st["animations"]),
        "graphs": sorted(st["graphs"].keys()), "errors": st["errors"],
    }, indent=2))
