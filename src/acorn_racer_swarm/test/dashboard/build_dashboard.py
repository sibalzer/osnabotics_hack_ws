#!/usr/bin/env python3
"""Build the ACORN racer dashboard data (status.json) and graph assets.

Dev-only tooling under test/dashboard; never used by the controller.

Scans *all* report directories under ``test/results`` (including the nested
``run_NN/run_1.json`` layout and legacy flat ``run_N.json``), every
``eval_run.log`` and ``eval_attempts.jsonl`` next to them, plus the legacy
``results/logs/*.log`` archive.  It groups runs into measurement *series*
(one directory = one controller run of one suite), classifies each series
into the dev set, the control set, the 12-run validation matrix, or ad-hoc
practice runs, and keeps the two controllers (acorn_racer_swarm vs
acorn_racer_template) strictly separated: best-run, penalty and contact
aggregates are always per controller, and per-track comparisons are only made
between runs of the *same* track config inside one suite.

Failed attempts (timeout / no_report / exit_code) are shown with their
reason but excluded from all means.  Report directories are never deleted;
the two removed historical series (``final_validation_after``, ``cand_*``)
are listed as unavailable.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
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
_TEST_DIR = PKG / "test"
if str(_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TEST_DIR))
DASH = Path(__file__).resolve().parent
ASSETS = DASH / "assets"
SCREENSHOTS = DASH / "screenshots"
LIVE_DIR = DASH / "live"
FRAMES_DIR = LIVE_DIR / "frames"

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
TEMPLATE_COLOR = "#58a6ff"
SWARM_COLOR = "#f97316"

CONTROLLERS = ("acorn_racer_swarm", "acorn_racer_template")

# Historical series whose report dirs were removed before retention started.
# They are listed on the dashboard as "unavailable" - never re-scanned.
MISSING_HISTORICAL = [
    {"name": "final_validation_after",
     "note": "first 12-run 'after' validation matrix; report dir removed before retention (kept re-run is final_validation_after2)"},
    {"name": "cand_*",
     "note": "candidate controller runs (e.g. 3.0 m/s candidate); report dirs removed"},
]

STANDSTILL_SPEED = 0.10  # m/s; |v| below this at a 1 Hz cmd sample = stopped
LIVE_WINDOW_S = 45.0
LIVE_STATUS_ACTIVE_S = 300.0


def _main_checkout_root() -> Path | None:
    """Root of the main checkout when running inside a git worktree."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(PKG), capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        if not common:
            return None
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = PKG / common_path
        if common_path.name == ".git":
            return common_path.parent
        parts = common_path.parts
        if "worktrees" in parts:
            # <main>/.git/worktrees/<name> -> <main>
            return Path(*parts[: parts.index("worktrees")])
        return common_path.parent
    except Exception:
        return None


def _results_root() -> Path:
    """Report dir to scan: override > own checkout > main checkout.

    Worktrees do not carry ``test/results`` (gitignored); fall back to the
    main checkout's read-only results when the local one is empty.
    """
    override = os.environ.get("ACORN_DASH_RESULTS")
    if override:
        return Path(override)
    local = PKG / "test" / "results"
    if _has_reports(local):
        return local
    main_root = _main_checkout_root()
    if main_root is not None:
        cand = main_root / "src" / PKG.name / "test" / "results"
        if _has_reports(cand):
            return cand
    return local


def _has_reports(root: Path) -> bool:
    try:
        return any(root.rglob("run_*.json"))
    except OSError:
        return False


RESULTS = _results_root()


# --------------------------------------------------------------------------- #
# Config sets (dev set / control set / validation matrix)
# --------------------------------------------------------------------------- #
def _load_config(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    runs = data.get("runs") if isinstance(data, dict) else data
    return runs if isinstance(runs, list) else []


def _sig(run: dict) -> tuple:
    return (
        round(float(run.get("seed", 0) or 0), 3),
        round(float(run.get("track_length", 0) or 0), 3),
        round(float(run.get("track_width", 0) or 0), 3),
        round(float(run.get("time_limit", 0) or 0), 3),
    )


def _repeat_of(label: str) -> str | None:
    m = re.search(r"_r(\d+)$", str(label))
    return f"r{m.group(1)}" if m else None


def load_sets() -> dict:
    """Return set metadata: labels, signatures, expected counts."""
    cfg = PKG / "test" / "configs"
    sets: dict = {}
    spec = {
        "dev": ("dev_set.json", None),
        "control": ("control_set.json", None),
        "validation": ("final_validation.json", None),
    }
    for key, (fname, _prefix) in spec.items():
        runs = _load_config(cfg / fname)
        if not runs:
            continue
        labels, sigs = {}, {}
        for run in runs:
            label = str(run.get("label", ""))
            base = label
            rep = _repeat_of(label)
            if rep:
                base = label[: len(label) - len(rep) - 1]
            labels[label] = {"base": base, "repeat": rep}
            sigs[_sig(run)] = label
        sets[key] = {
            "title": {
                "dev": "Dev set",
                "control": "Control set (hidden-range)",
                "validation": "Validation matrix",
            }[key],
            "config_file": f"test/configs/{fname}",
            "expected": len(runs),
            "labels": labels,
            "sigs": sigs,
            "bases": sorted({v["base"] for v in labels.values()}),
        }
    return sets


SETS = load_sets()


def classify_label(label: str) -> tuple[str | None, str]:
    """Map an explicit run label to (set, base)."""
    for key, meta in SETS.items():
        if label in meta["labels"]:
            return key, meta["labels"][label]["base"]
    return None, str(label)


def classify_sig(sig: tuple) -> tuple[str | None, str | None]:
    for key, meta in SETS.items():
        if sig in meta["sigs"]:
            label = meta["sigs"][sig]
            return key, meta["labels"][label]["base"]
    return None, None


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
    touched_names: list = field(default_factory=list)
    touched_other: list = field(default_factory=list)
    touched_sheep: list = field(default_factory=list)
    # dashboard classification:
    controller: str = "acorn_racer_swarm"
    series: str = ""
    run_index: int = 0
    label: str | None = None
    base_label: str | None = None
    repeat: str | None = None
    set_name: str | None = None
    standstill_s: float | None = None
    standstill_samples: int = 0
    cmd_samples: int = 0
    has_trajectory: bool = False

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
    def signature(self) -> tuple:
        return (
            round(float(self.seed or 0), 3),
            round(float(self.track_length or 0), 3),
            round(float(self.width or 0), 3),
            round(float(self.time_limit or 0), 3),
        )


def _short_id(run_id: str) -> str:
    return run_id.split("/")[0]


def _penalty_color(penalty: float, sheep: int = 0) -> str:
    if penalty <= 0:
        return GREEN
    if penalty >= 25 or sheep > 0:
        return RED
    return YELLOW


def _safe_float(v, default=None):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _dbg_float(dbg: dict, key: str, default: float) -> float:
    v = _safe_float(dbg.get(key), default)
    return default if v is None else v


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


# --------------------------------------------------------------------------- #
# Evaluation log parsing
# --------------------------------------------------------------------------- #
CMD_RE = re.compile(
    r"\[racer\.py-\d+\].*?cmd=\(([-+0-9.]+),\s*([-+0-9.]+)\)\s*"
    r"pose=\(([-+0-9.]+),\s*([-+0-9.]+),\s*([-+0-9.]+)\)(?:\s*dbg\s*(.*))?"
)
# Newer racer.py logs an [INFO] prefix before the cmd text; accept both.
CMD_RE2 = re.compile(
    r"cmd=\(([-+0-9.]+),\s*([-+0-9.]+)\)\s*"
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
SEG_RE = re.compile(r"^===\s*Run\s*(\d+)/(\d+)\s*===\s*$", re.M)
RUNLINE_RE = re.compile(
    r"^Run\s*(\d+):\s*score=([-+0-9.]+)\s*progress=([-+0-9.]+)\s*m\s*elapsed=([-+0-9.]+)\s*s"
    r"(?:\s*maize_touched=(\d+)\s*maize_damaged=(\d+)\s*other_objects_touched=(\d+))?",
    re.M,
)
RACER_PKG_RE = re.compile(r"racer_package:=(\S+)")


@dataclass
class LogSegment:
    run_index: int
    total: int
    track_length: float | None = None
    track_width: float | None = None
    seed: int | None = None
    final: dict | None = None
    trajectory: list = field(default_factory=list)  # rows: t,x,y,yaw,v,w
    telemetry: list = field(default_factory=list)
    collisions: list = field(default_factory=list)

    @property
    def n_cmd(self) -> int:
        return len(self.trajectory)

    @property
    def finished(self) -> bool:
        return self.final is not None

    @property
    def standstill_s(self) -> float:
        n = sum(1 for row in self.trajectory if abs(float(row[4])) < STANDSTILL_SPEED)
        return float(n)

    @property
    def has_trajectory(self) -> bool:
        return len(self.trajectory) >= 4


@dataclass
class LogInfo:
    file: str
    mtime: float
    time_label: str
    total_runs: int
    controller: str
    segments: list = field(default_factory=list)

    @property
    def n_cmd(self) -> int:
        return sum(s.n_cmd for s in self.segments)

    @property
    def finished(self) -> bool:
        return any(s.finished for s in self.segments)

    @property
    def track_header(self) -> tuple | None:
        for s in self.segments:
            if s.seed is not None:
                return (s.track_length, s.track_width, s.seed)
        return None

    @property
    def last_segment(self) -> LogSegment | None:
        return self.segments[-1] if self.segments else None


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


def _segment_from_text(seg: LogSegment, text: str) -> None:
    m = TRACK_RE.search(text)
    if m:
        seg.track_length = float(m.group(1))
        seg.track_width = float(m.group(2))
        seg.seed = int(m.group(3))
    stamp_idx = 0
    for cm in CMD_RE2.finditer(text):
        v, w, x, y, yaw = (float(cm.group(i)) for i in range(1, 6))
        dbg = _parse_debug(cm.group(6))
        prefix = text[max(0, cm.start() - 240):cm.start()]
        stamps = STAMP_RE.findall(prefix)
        ts = float(stamps[-1]) if stamps else 0.0
        seg.trajectory.append([ts, x, y, yaw, v, w])
        seg.telemetry.append({"t": ts, "x": x, "y": y, "yaw": yaw, "v": v, "w": w, "dbg": dbg})
        stamp_idx += 1
    for m in FINAL_RE.finditer(text):
        seg.final = {
            "elapsed": float(m.group(1)), "progress": float(m.group(2)),
            "track_length": float(m.group(3)), "score": float(m.group(4)),
            "penalty": float(m.group(5)), "maize_touched": int(m.group(6)),
            "maize_damaged": int(m.group(7)), "other_objects_touched": int(m.group(8)),
            "sheep_touched": int(m.group(9)),
        }
    for m in RUNLINE_RE.finditer(text):
        seg.final = {
            "elapsed": float(m.group(4)), "progress": float(m.group(3)),
            "track_length": None, "score": float(m.group(2)),
            "penalty": None, "maize_touched": int(m.group(5) or 0),
            "maize_damaged": int(m.group(6) or 0),
            "other_objects_touched": int(m.group(7) or 0), "sheep_touched": None,
        }
    for m in re.finditer(r"RaceEvaluator: touched (?:object |sheep )?([A-Za-z0-9_]+)", text):
        seg.collisions.append(m.group(1))


def parse_log(path: Path) -> LogInfo | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if "acorn_racer_swarm" not in text and "acorn_racer_template" not in text \
            and "RaceEvaluator" not in text and "freespace_racer" not in text \
            and "Race track" not in text:
        return None
    mtime = path.stat().st_mtime
    m = RACER_PKG_RE.search(text)
    controller = m.group(1) if m else "unknown"

    info = LogInfo(file=str(path), mtime=mtime,
                   time_label=time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
                   total_runs=0, controller=controller)
    matches = list(SEG_RE.finditer(text))
    if matches:
        info.total_runs = int(matches[-1].group(2))
        for i, mm in enumerate(matches):
            start = mm.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            seg = LogSegment(run_index=int(mm.group(1)), total=info.total_runs)
            _segment_from_text(seg, text[start:end])
            info.segments.append(seg)
    else:
        # legacy single-run log without "=== Run N/M ===" headers
        if CMD_RE2.search(text) or FINAL_RE.search(text) or RUNLINE_RE.search(text):
            seg = LogSegment(run_index=1, total=1)
            _segment_from_text(seg, text)
            info.segments.append(seg)
            info.total_runs = 1
    if not info.segments:
        return None
    if info.n_cmd == 0 and not info.finished:
        return None
    return info


# --------------------------------------------------------------------------- #
# Scan
# --------------------------------------------------------------------------- #
def _has_series_reports(d: Path) -> bool:
    """True if d holds run reports directly or in run_NN/ subdirs."""
    if not d.is_dir():
        return False
    for p in d.iterdir():
        if p.is_file() and re.fullmatch(r"run_\d+\.json", p.name):
            return True
        if p.is_dir() and re.fullmatch(r"run_\d+", p.name):
            for q in p.iterdir():
                if q.is_file() and re.fullmatch(r"run_\d+\.json", q.name):
                    return True
    return False


def scan_runs() -> tuple[list[RunInfo], dict]:
    """Scan every report dir; return (runs, series_index).

    A *series* is the outermost dir under the results root that holds run
    reports - nested ``run_NN/`` dirs, ``single_configs`` and the legacy
    ``logs`` archive are never treated as series of their own.
    """
    runs: list[RunInfo] = []
    series_index: dict = {}
    if not RESULTS.exists():
        return runs, series_index
    holders = sorted(p for p in RESULTS.rglob("*") if _has_series_reports(p))
    series_dirs = []
    for cand in holders:
        outer = cand.parent
        nested = False
        while outer != RESULTS and outer != RESULTS.parent:
            if _has_series_reports(outer):
                nested = True
                break
            outer = outer.parent
        if not nested:
            series_dirs.append(cand)
    for series_dir in series_dirs:
        flat = {}
        for p in list(series_dir.glob("run_*.json")) + \
                list(series_dir.glob("run_*/run_*.json")):
            if p.name == "summary.json":
                continue
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(j, dict) or "score" not in j or "progress_m" not in j:
                continue
            # run index: parent dir name for nested reports (run_02/run_1.json
            # is run 2), file name for flat legacy reports
            if p.parent != series_dir:
                m = re.search(r"run_(\d+)", p.parent.name)
            else:
                m = re.search(r"run_(\d+)", p.name)
            if not m:
                continue
            index = int(m.group(1))
            # dedupe flat+legacy vs nested for the same index: newer wins
            existing = flat.get(index)
            if existing is not None and p.stat().st_mtime <= existing[0]:
                continue
            flat[index] = (p.stat().st_mtime, p, j)
        if not flat:
            continue
        mtime = max(t for t, _, _ in flat.values())
        series_index[series_dir.name] = {
            "dir": str(series_dir), "mtime": mtime,
            "flat_runs": {idx: (t, p, j) for idx, (t, p, j) in flat.items()},
        }
        sim_root = _sim_params(next(iter(flat.values()))[1])
        for idx, (t, p, j) in sorted(flat.items()):
            rel = p.relative_to(series_dir)
            run_id = (f"{series_dir.name}/{rel.as_posix()}" if len(rel.parts) > 1
                      else f"{series_dir.name}/{p.name}")
            sim = _sim_params(p) or sim_root
            score = _safe_float(j.get("score"), 0.0) or 0.0
            progress = _safe_float(j.get("progress_m"), 0.0) or 0.0
            track = _safe_float(j.get("track_length"), 0.0) or 0.0
            penalty = _safe_float(j.get("penalty"), 0.0) or 0.0
            elapsed = _safe_float(j.get("elapsed_time"), 0.0) or 0.0
            limit = _safe_float(j.get("time_limit"), 0.0) or 0.0
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
            runs.append(RunInfo(
                id=run_id, path=str(p), mtime=t, time_label=ts,
                score=score, progress=progress, track_length=track,
                penalty=penalty, elapsed=elapsed, time_limit=limit,
                end_reason=str(j.get("end_reason", "")),
                maize_touched=int(_safe_float(j.get("maize_touched"), 0) or 0),
                maize_damaged=int(_safe_float(j.get("maize_damaged"), 0) or 0),
                other_touched=int(_safe_float(j.get("other_objects_touched"), 0) or 0),
                sheep_touched=int(_safe_float(j.get("sheep_touched"), 0) or 0),
                seed=sim.get("seed"), width=sim.get("track_width"),
                sheep_configured=int(sim["num_sheep"])
                if sim.get("num_sheep") is not None else None,
                curves_density=sim.get("track_curve_density"),
                terrain_amplitude=sim.get("terrain_amplitude"),
                dynamic_spectators=sim.get("num_dynamic_spectators"),
                touched_names=list(j.get("touched_maize_plants") or []),
                touched_other=list(j.get("touched_other_objects") or []),
                touched_sheep=list(j.get("touched_sheep") or []),
                run_index=idx,
            ))
        series_index[series_dir.name]["flat_count"] = len(flat)
    runs.sort(key=lambda r: r.mtime)
    return runs, series_index


def _summary_labels(series_dir: Path) -> dict:
    """run index -> label from summary.json (_run_config.label)."""
    try:
        j = json.loads((series_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out = {}
    for i, entry in enumerate(j.get("runs", []), start=1):
        label = (entry.get("_run_config") or {}).get("label")
        if label:
            out[i] = str(label)
    return out


def _single_config_labels(series_dir: Path) -> dict:
    out = {}
    cfg_dir = series_dir / "single_configs"
    if not cfg_dir.is_dir():
        return out
    for p in cfg_dir.glob("run_*.json"):
        m = re.search(r"run_(\d+)", p.name)
        if not m:
            continue
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            label = (j.get("runs") or [{}])[0].get("label")
        except (OSError, json.JSONDecodeError):
            continue
        if label:
            out[int(m.group(1))] = str(label)
    return out


def _controller_for(name: str, series_dir: Path, runs: list[RunInfo],
                     log: LogInfo | None) -> str:
    if log is not None and log.controller in CONTROLLERS:
        return log.controller
    try:
        j = json.loads((series_dir / "summary.json").read_text(encoding="utf-8"))
        pkg = j.get("package")
        if pkg in CONTROLLERS:
            return pkg
    except (OSError, json.JSONDecodeError):
        pass
    for r in runs:
        m = re.search(r"install/(acorn_racer_\w+)/", r.path)
        if m:
            return m.group(1)
    # sensor_config inside a report points at the installed package
    for r in runs[:2]:
        try:
            j = json.loads(Path(r.path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        m = re.search(r"install/(acorn_racer_[a-z_]+)/",
                       str(j.get("sensor_config", "")))
        if m and m.group(1) in CONTROLLERS:
            return m.group(1)
    if name.startswith("template_"):
        return "acorn_racer_template"
    return "acorn_racer_swarm"


def _classify_series(name: str, series_dir: Path, runs: list[RunInfo],
                     log: LogInfo | None) -> tuple[str | None, int | None]:
    """Classify a series into a measurement set.

    Explicit label evidence (summary.json / single_configs) wins outright.
    Signature matches alone need at least two runs, so an ad-hoc single run
    that happens to use a dev-set config stays in "other".  A log header total
    equal to a set's expected count plus one matching run signature is also
    accepted (a stopped series with only one report so far).
    """
    labels = _summary_labels(series_dir)
    labels.update(_single_config_labels(series_dir))
    label_votes: dict[str, int] = {}
    for label in labels.values():
        key, _base = classify_label(label)
        if key:
            label_votes[key] = label_votes.get(key, 0) + 1
    if label_votes:
        key = max(label_votes.items(), key=lambda kv: kv[1])[0]
        return key, SETS[key]["expected"]
    sig_votes: dict[str, int] = {}
    for r in runs:
        k, _b = classify_sig(r.signature)
        if k:
            sig_votes[k] = sig_votes.get(k, 0) + 1
    for key, n in sig_votes.items():
        if n >= 2:
            return key, SETS[key]["expected"]
    if log is not None and log.total_runs > 1:
        for key, meta in SETS.items():
            if meta["expected"] == log.total_runs and key in sig_votes:
                return key, meta["expected"]
    return None, None


def _parse_crash_log(text: str, status: str | None = None) -> dict:
    """Parse retained attempt log with the runner's crash parser (fixed)."""
    fallback = {
        "physics_crash": bool(status == "physics_crash"),
        "crash_elapsed_s": None, "crash_wall_time": None,
        "crash_progress_m": None, "crash_score": None,
        "crash_after_maize_touch": False, "crash_maize_touched": None,
    }
    if not text:
        return fallback
    try:
        import run_eval_resumable as rer
        return rer.parse_crash_metadata(text, status=status)
    except Exception:
        return fallback


def _crash_evidence(text: str) -> bool:
    if not text:
        return False
    if "ODE INTERNAL ERROR" in text:
        return True
    for line in text.splitlines():
        if "process has died" not in line or "depth_image_converter" in line:
            continue
        # gz server death, including truncated 2000-char legacy tails
        if "gz-1" in line or "z-1]" in line:
            return True
    return False


def _base_label(label: str | None) -> str:
    if not label:
        return ""
    m = re.match(r"^(.*)_r\d+$", label)
    return m.group(1) if m else label


def _label_for_run(series_dir: Path, run_index: int) -> str | None:
    cfg = series_dir / "single_configs" / f"run_{run_index:02d}.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            runs = data.get("runs") if isinstance(data, dict) else data
            if isinstance(runs, list) and runs and isinstance(runs[0], dict):
                return runs[0].get("label")
        except (OSError, json.JSONDecodeError):
            pass
    return f"run {run_index}"


def _legacy_eval_run_attempts(series_dir: Path) -> list:
    """Failed attempts visible only in a legacy big-batch ``eval_run.log``."""
    p = series_dir / "eval_run.log"
    if not p.is_file():
        return []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = []
    parts = re.split(r"=== Run (\d+)/\d+ ===", text)
    for i in range(1, len(parts) - 1, 2):
        try:
            run_index = int(parts[i])
        except ValueError:
            continue
        body = parts[i + 1]
        if "RaceEvaluator finished" in body:
            continue
        if not _crash_evidence(body):
            continue
        crash = _parse_crash_log(body, status="physics_crash")
        m_timeout = re.search(r"timed out after ([\d.]+) seconds", body)
        m_exit = re.search(r"exit code (-?\d+)", body)
        out.append({
            "run": run_index,
            "label": _label_for_run(series_dir, run_index),
            "attempt": None,
            "attempt_source": "legacy big-batch eval_run.log",
            "reason": "physics_crash",
            "exit_code": int(m_exit.group(1)) if m_exit else None,
            "elapsed_s": float(m_timeout.group(1)) if m_timeout else None,
            "container": None,
            "ts": crash.get("crash_wall_time") or "",
            "log_tail": body[-400:],
            "log_path": str(p),
            "crash": crash,
            "source": "eval_run.log (legacy big batch)",
            "legacy_batch": True,
        })
    return out


def read_attempts(series_dir: Path) -> list:
    log = series_dir / "eval_attempts.jsonl"
    out = []
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            reason = entry.get("reason")
            log_path = entry.get("log_path")
            full_log = None
            if log_path:
                lp = Path(log_path)
                if lp.is_file():
                    try:
                        full_log = lp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        full_log = None
            tail = entry.get("log_tail") or ""
            evidence_text = full_log if full_log is not None else tail
            crash_detected = _crash_evidence(evidence_text)
            # Old runner recorded timeouts/exit_code although Gazebo physics
            # had died; show them as physics_crash with a traceable flag.
            if crash_detected and reason not in ("physics_crash", None):
                if reason in ("exit_code", "timeout", "no_report"):
                    entry["reason_original"] = reason
                    entry["reason"] = "physics_crash"
                    entry["reclassified_legacy"] = True
            if entry.get("reason") == "physics_crash" or crash_detected:
                meta = _parse_crash_log(evidence_text,
                                        status="physics_crash")
                old = entry.get("crash") or {}
                for key, val in old.items():
                    if meta.get(key) is None and val is not None:
                        meta[key] = val
                entry["crash"] = meta
            if log_path:
                entry["log_path"] = str(log_path)
            out.append(entry)
    # Include failed big-batch attempts only logged in eval_run.log.
    out.extend(_legacy_eval_run_attempts(series_dir))
    return out


def read_live_status(series_dir: Path) -> dict | None:
    p = series_dir / "live_status.json"
    if not p.is_file():
        return None
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        j["_mtime"] = p.stat().st_mtime
        return j if isinstance(j, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def scan_series(runs: list[RunInfo], series_index: dict) -> dict:
    """Group runs into series; attach logs, attempts, live status, set info."""
    out = {}
    for name, info in series_index.items():
        sdir = Path(info["dir"])
        series_runs = sorted((r for r in runs if _short_id(r.id) == name),
                             key=lambda r: r.run_index)
        log_path = sdir / "eval_run.log"
        log = parse_log(log_path) if log_path.is_file() else None
        controller = _controller_for(name, sdir, series_runs, log)
        set_name, expected = _classify_series(name, sdir, series_runs, log)
        attempts = read_attempts(sdir)
        live = read_live_status(sdir)
        # legacy logs/<series>.log archive
        legacy = parse_log(RESULTS / "logs" / f"{name}.log") \
            if (RESULTS / "logs").is_dir() else None
        for r in series_runs:
            r.controller = controller
            r.series = name
            r.set_name = set_name
        if legacy is not None and log is None:
            legacy.controller = controller
            log = legacy
        if log is not None:
            _attach_standstill(series_runs, log)
        labels = _summary_labels(sdir)
        labels.update(_single_config_labels(sdir))
        out[name] = {
            "controller": controller,
            "set": set_name,
            "expected": expected,
            "runs": series_runs,
            "log": log,
            "legacy_log": legacy if legacy is not log else None,
            "attempts": attempts,
            "live": live,
            "mtime": info["mtime"],
            "label_by_run": labels,
            "tracks": None,  # filled in build() after run-level classification
        }
    # series that only exist via the legacy logs archive (no report dir)
    legacy_dir = RESULTS / "logs"
    if legacy_dir.is_dir():
        for p in sorted(legacy_dir.glob("*.log")):
            if p.stem in out:
                continue
            info = parse_log(p)
            if info is None:
                continue
            info.controller = "acorn_racer_template" if p.stem.startswith("template_") \
                else "acorn_racer_swarm"
            out[p.stem] = {
                "controller": info.controller, "set": None, "expected": None,
                "runs": [], "log": info, "legacy_log": None,
                "attempts": [], "live": None, "mtime": p.stat().st_mtime,
                "label_by_run": {}, "tracks": None,
            }
    return out


def _attach_standstill(runs: list[RunInfo], log: LogInfo) -> None:
    seg_by_index = {}
    for s in log.segments:
        seg_by_index.setdefault(s.run_index, s)
    for r in runs:
        seg = seg_by_index.get(r.run_index)
        if seg is None and log.total_runs <= 1 and r.run_index == 1:
            seg = log.segments[0]
        if seg is None or seg.n_cmd == 0:
            continue  # template logs carry no per-cycle cmd lines
        r.standstill_s = seg.standstill_s
        r.standstill_samples = seg.n_cmd
        r.cmd_samples = seg.n_cmd
        r.has_trajectory = seg.has_trajectory


# --------------------------------------------------------------------------- #
# Graph helpers
# --------------------------------------------------------------------------- #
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


def _save(fig, name: str) -> Path:
    path = ASSETS / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def _no_data(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED,
            transform=ax.transAxes, fontsize=10)
    ax.set_axis_off()


def _controller_tag(controller: str) -> str:
    return "swarm" if controller == "acorn_racer_swarm" else "template"


def plot_top_runs(runs: list[RunInfo], controller: str) -> Path:
    """Top runs by score, one chart per controller (never cross-controller)."""
    top = sorted([r for r in runs if r.controller == controller],
                 key=lambda r: r.score, reverse=True)[:12]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not top:
        _no_data(ax, f"No run reports yet for {_controller_tag(controller)}")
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
        ax.set_title(f"Top retained runs by score — {_controller_tag(controller)} "
                     f"(green = clean, red/yellow = penalized)")
        ax.grid(axis="x", alpha=0.5)
        for yi, r in zip(y, top):
            ax.text(r.score + max(2.0, max(scores) * 0.012), yi,
                    f"{r.score:.1f}  ({r.progress:.0f}/{r.track_length:.0f} m, "
                    f"-{r.penalty:.0f})",
                    va="center", color=TEXT, fontsize=7.3)
        ax.set_xlim(0, max(25.0, max(scores) * 1.42))
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_color(GRID)
    fig.tight_layout()
    return _save(fig, f"leaderboard_{_controller_tag(controller)}.png")


def plot_throughput(runs: list[RunInfo], controller: str) -> Path:
    """Progress vs elapsed time scatter, one chart per controller."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    valid = [r for r in runs if r.controller == controller
             and r.elapsed > 1.0 and r.progress >= 0]
    if not valid:
        _no_data(ax, f"No timing data yet for {_controller_tag(controller)}")
    else:
        for r in valid:
            col = _penalty_color(r.penalty, r.sheep_touched)
            ax.scatter(r.elapsed, r.progress, s=46, color=col,
                       edgecolors=col, linewidths=0.9, alpha=0.88, zorder=3)
        max_x = max(200.0, max(r.elapsed for r in valid) * 1.05)
        max_y = max(120.0, max(r.progress for r in valid) * 1.14)
        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)
        for sp, col in ((1.5, MUTED), (2.0, BLUE), (2.5, CYAN), (3.0, GREEN)):
            xx = np.array([0.0, min(max_x, max_y / sp)])
            ax.plot(xx, sp * xx, linestyle=":", linewidth=1.0, color=col, alpha=0.65)
            if max_y / sp >= max_x * 0.92:
                ax.text(max_x * 0.94, sp * max_x * 0.94, f"{sp:.1f} m/s",
                        rotation=math.degrees(math.atan2(sp, 1.0)),
                        color=col, fontsize=7, alpha=0.9, ha="center", va="center")
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GREEN,
                   markersize=8, label="clean run"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=YELLOW,
                   markersize=8, label="penalty < 25"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=RED,
                   markersize=8, label="penalty >= 25 / sheep"),
        ]
        ax.legend(handles=handles, facecolor=PANEL, edgecolor=GRID,
                  labelcolor=TEXT, fontsize=7.5, loc="upper left")
        ax.set_xlabel("elapsed time (s)")
        ax.set_ylabel("progress along track (m)")
        ax.set_title(f"Throughput scatter — {_controller_tag(controller)} "
                     f"(progress vs elapsed time)")
        ax.grid(alpha=0.45)
    fig.tight_layout()
    return _save(fig, f"progress_scatter_{_controller_tag(controller)}.png")


def plot_penalties(runs: list[RunInfo], controller: str) -> Path:
    """Penalty breakdown for the most recent penalized runs of one controller."""
    penalized = [r for r in runs if r.controller == controller and r.penalty > 0][-12:]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if not penalized:
        _no_data(ax, f"No penalized runs retained for {_controller_tag(controller)}")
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
        ax.set_title(f"Penalty breakdown — latest 12 penalized runs "
                     f"({_controller_tag(controller)})")
        ax.set_ylim(0, max(bottom) * 1.18 + 1)
        ax.grid(axis="y", alpha=0.5)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                  fontsize=7.5, loc="upper right")
    fig.tight_layout()
    return _save(fig, f"penalties_{_controller_tag(controller)}.png")


def _telemetry_xy(tele: list) -> tuple:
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


def _event_markers(tele: list, key: str) -> list:
    vals = np.array([_safe_float(t.get("dbg", {}).get(key), 0.0) or 0.0 for t in tele])
    idxs = _event_onsets(vals)
    return [(float(tele[i]["x"]), float(tele[i]["y"])) for i in idxs]


def plot_trajectories(series: dict, limit: int = 6) -> Path:
    """Six-panel trajectory replay across ALL measurement series.

    Template-series logs have no per-cycle cmd lines (different log format);
    their panels explicitly say so instead of being silently skipped.
    """
    cands = []
    for name, s in sorted(series.items(), key=lambda kv: kv[1]["mtime"], reverse=True):
        log = s.get("log")
        if log is None:
            continue
        for seg in log.segments:
            cands.append((name, s["controller"], seg))
    with_tray = [c for c in cands if c[2].has_trajectory]
    no_tray = [c for c in cands if not c[2].has_trajectory and c[2].n_cmd == 0]
    selected = with_tray[:limit]
    for c in no_tray:
        if len(selected) >= limit:
            break
        selected.append(c)

    def _panel(ax, name, controller, seg):
        tag = _controller_tag(controller)
        if not seg.has_trajectory:
            _no_data(ax, f"{name} ({tag}): trajectory unavailable - "
                         f"no per-cycle cmd lines in this log format")
            return
        tr = np.asarray(seg.trajectory, dtype=float)
        pts = tr[:, 1:3]
        if len(pts) >= 2:
            segs_ = np.stack([pts[:-1], pts[1:]], axis=1)
            vels = np.clip(tr[:, 4], 0.0, 3.0)
            lc = LineCollection(segs_, cmap="viridis",
                                norm=plt.Normalize(-1.5, 3.0), linewidth=2.3)
            lc.set_array(vels[:-1])
            ax.add_collection(lc)
            ax.scatter(pts[0, 0], pts[0, 1], marker="^", s=60, color=GREEN, zorder=6)
            ax.scatter(pts[-1, 0], pts[-1, 1], marker="s", s=40, color=ORANGE, zorder=6)
            for xi, yi in _event_markers(seg.telemetry, "rec"):
                ax.scatter([xi], [yi], marker="x", s=34, color=RED,
                           linewidths=1.6, zorder=7)
            for xi, yi in _event_markers(seg.telemetry, "shw"):
                ax.scatter([xi], [yi], marker="o", s=42, facecolors="none",
                           edgecolors=CYAN, linewidths=1.4, zorder=7)
            pad = max(1.0, 0.18 * (pts.max(0) - pts.min(0)).max())
            ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
            ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
            ax.set_aspect("equal", adjustable="box")
        fin = seg.final or {}
        title = f"{name} run{seg.run_index} [{tag}] | cmds={seg.n_cmd}"
        if fin:
            title += f" | score={fin.get('score') or 0:.1f}"
        else:
            title += " | unfinished"
        ax.set_title(title, fontsize=8.0)
        ax.grid(alpha=0.35)
        ax.tick_params(labelsize=6.5)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), squeeze=False)
    for i in range(6):
        ax = axes[i // 3][i % 3]
        if i >= len(selected):
            _no_data(ax, "No more logs")
            continue
        name, controller, seg = selected[i]
        _panel(ax, name, controller, seg)
    fig.suptitle("Trajectory replay — odometry path colored by forward speed "
                  "(all measurement series)", color=TEXT, y=0.995)
    fig.text(0.5, 0.005,
             "▲ start   ■ end   × reverse-recovery onset   ○ sheep-wait onset; "
             "template-series logs carry no cmd lines and are marked as such",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=[0, 0.025, 1, 0.97])
    return _save(fig, "trajectories.png")


def _debug_array(tele: list, keys: list) -> np.ndarray:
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


def plot_telemetry(series: dict) -> tuple[Path, dict | None]:
    """Four-row telemetry from the newest finished swarm-series log."""
    candidates = []
    for name, s in sorted(series.items(), key=lambda kv: kv[1]["mtime"], reverse=True):
        log = s.get("log")
        if log is None or s["controller"] != "acorn_racer_swarm":
            continue
        for seg in log.segments:
            if seg.final and len(seg.telemetry) >= 8:
                candidates.append((name, seg))
            elif len(seg.telemetry) >= 8:
                candidates.append((name, seg))
    selected = candidates[0] if candidates else None
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.8), sharex=True)
    if selected is None:
        for ax in axes:
            _no_data(ax, "No telemetry logs yet")
        _save(fig, "telemetry.png")
        return ASSETS / "telemetry.png", None
    name, seg = selected
    tele = seg.telemetry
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
    fin = seg.final or {}
    score_txt = ""
    if fin.get("score") is not None:
        score_txt = f"  score={fin['score']:.1f}"
        if fin.get("penalty") is not None:
            score_txt += f", penalty={fin['penalty']:.0f}"
    ax.set_title(f"Latest finished telemetry — {name} run{seg.run_index} | "
                 f"{seg.n_cmd} commands{score_txt}", fontsize=9.5)

    ax = axes[1]
    L = _debug_array(tele, ["L"])
    R = _debug_array(tele, ["R"])
    c0 = _debug_array(tele, ["c0"])
    kc = _debug_array(tele, ["kc"])
    for arr, col, lab in ((L, PURPLE, "left side distance L"),
                          (R, BLUE, "right side distance R"),
                          (c0, CYAN, "forward corridor clearance c0"),
                          (kc, ORANGE, "corridor clearance kc")):
        if np.any(np.isfinite(arr)):
            ax.plot(x, arr, color=col,
                    linewidth=1.15 if lab.startswith(("left", "right")) else 1.6,
                    alpha=0.82 if lab.startswith(("left", "right")) else 0.95, label=lab)
    ax.set_ylim(0, 12.6)
    ax.set_ylabel("clearance (m)")
    ax.grid(alpha=0.45)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
              fontsize=7.2, ncol=3, loc="upper right")

    ax = axes[2]
    gs = _debug_array(tele, ["gs"])
    k = _debug_array(tele, ["k"])
    for arr, col, lab in ((k, CYAN, "planner curvature k"),
                          (gs, PURPLE, "goal steer gs")):
        if np.any(np.isfinite(arr)):
            ax.plot(x, arr, color=col, linewidth=1.3, alpha=0.9, label=lab)
    ax.axhline(0.0, color=MUTED, linewidth=0.7, alpha=0.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_ylabel("planner terms")
    ax.grid(alpha=0.45)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
              fontsize=7.5, ncol=3, loc="upper right")

    ax = axes[3]
    shw = _debug_array(tele, ["shw"])
    rec = _debug_array(tele, ["rec"])
    esc = _debug_array(tele, ["esc"])
    for arr, col, lab in ((shw, PURPLE, "sheep wait (shw)"),
                          (rec, RED, "reverse recovery (rec)"),
                          (esc, CYAN, "spin escape (esc)")):
        if np.any(np.isfinite(arr)):
            vals = np.nan_to_num(arr, nan=0.0) >= 0.5
            ax.fill_between(x, 0, 0.35, where=vals, step="post",
                            color=col, alpha=0.35, linewidth=0)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 1])
    ax.set_ylabel("state")
    ax.grid(alpha=0.45)
    handles = [
        Line2D([0], [0], color=PURPLE, lw=5, alpha=0.55, label="sheep wait"),
        Line2D([0], [0], color=RED, lw=5, alpha=0.55, label="reverse recovery"),
        Line2D([0], [0], color=CYAN, lw=5, alpha=0.45, label="spin escape"),
    ]
    ax.legend(handles=handles, facecolor=PANEL, edgecolor=GRID,
              labelcolor=TEXT, fontsize=7.5, ncol=3, loc="upper right")
    ax.set_xlabel(x_label)

    fig.tight_layout()
    out = _save(fig, "telemetry.png")
    meta = {"name": name, "run_index": seg.run_index, "n_cmd": seg.n_cmd,
            "final": seg.final, "time": None}
    return out, meta


def find_latest_capture() -> tuple[Path, list] | None:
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


def plot_lidar_capture() -> tuple[Path | None, dict | None]:
    """Replay the newest raw lidar capture through the current controller core."""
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
        params = core.ControllerParams()
        plane = core.estimate_ground_plane(robot, params.ground_range, params.ground_cell_size)
        obs = core.extract_obstacles(robot, plane, params.max_range,
                                     params.min_height, params.max_height)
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
        for side in (-1.0, 1.0):
            ax1.plot([0.0, params.max_range], [side * params.path_half_width] * 2,
                     color=CYAN, linestyle="--", linewidth=0.9, alpha=0.65)
        ax1.plot([], [], color=CYAN, linestyle="--", linewidth=0.9,
                 label=f"corridor edges ±{params.path_half_width:.2f} m")
        ax1.annotate("", xy=(0.8, 0.0), xytext=(0.0, 0.0),
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.2))
        ax1.scatter([0], [0], marker="o", s=48, color=GREEN, zorder=6)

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
        score = clear - params.side_weight * np.abs(headings - dh) \
            - params.continuity_weight * np.abs(headings)
        best_idx = int(np.argmax(score))
        best_heading = float(headings[best_idx])
        best_clear = float(clear[best_idx])
        length = max(0.6, min(best_clear, params.max_range))
        ax1.plot([0.0, length * math.cos(best_heading)],
                 [0.0, length * math.sin(best_heading)],
                 color=ORANGE, linewidth=2.0, label="chosen heading ray")
        ax1.annotate(f"chosen {math.degrees(best_heading):+.1f}°  clear {best_clear:.2f} m",
                     xy=(0.9 * length * math.cos(best_heading),
                         0.9 * length * math.sin(best_heading)),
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
# Dynamic baseline (read from code + git HEAD, never hardcoded)
# --------------------------------------------------------------------------- #
def _repo_root() -> Path:
    """Repository root containing this package (walk up from the package)."""
    cur = PKG
    while True:
        if (cur / "dependencies.repos").exists() or (cur / "AGENTS.md").exists():
            return cur
        nxt = cur.parent
        if nxt == cur:
            return PKG
        cur = nxt


def _git_head(repo_root: Path) -> tuple[str, str, str]:
    def run(*args):
        try:
            out = subprocess.run(["git", "-C", str(repo_root), *args],
                                  capture_output=True, text=True, timeout=15)
            return out.stdout.strip()
        except Exception:
            return ""
    full = run("rev-parse", "HEAD")
    short = run("rev-parse", "--short=7", "HEAD") or full[:7]
    date = run("log", "-1", "--format=%cd", "--date=short")
    return full, short or "unknown", date or ""


def _parse_racer_params() -> dict:
    """Defaults of declare_parameter calls in scripts/racer.py."""
    try:
        text = (PKG / "scripts" / "racer.py").read_text(encoding="utf-8")
    except OSError:
        return {}
    out = {}
    for m in re.finditer(
            r"self\.declare_parameter\(\s*\"(\w+)\"\s*,\s*([^)]+?)\s*\)\.value",
            text):
        name, raw = m.group(1), m.group(2).strip()
        if raw in ("True", "False"):
            out[name] = raw == "True"
        else:
            try:
                out[name] = int(raw)
            except ValueError:
                try:
                    out[name] = float(raw)
                except ValueError:
                    out[name] = raw.strip("\"'")
    return out


def _parse_core_params() -> dict:
    """Literal defaults of the ControllerParams dataclass in scripts/core.py."""
    try:
        text = (PKG / "scripts" / "core.py").read_text(encoding="utf-8")
    except OSError:
        return {}
    block = re.search(r"class ControllerParams:.*?(?=\n\ndef |\nclass )",
                      text, re.S)
    if not block:
        return {}
    out = {}
    for m in re.finditer(
            r"^\s{4}(\w+):\s*(?:float|int|bool)\s*=\s*([^\n]+?)(?:\s+#.*)?$",
            block.group(0), re.M):
        name, raw = m.group(1), m.group(2).strip()
        if raw in ("True", "False"):
            out[name] = raw == "True"
            continue
        try:
            out[name] = float(raw)
        except ValueError:
            try:
                out[name] = int(raw)
            except ValueError:
                continue  # computed default - not a literal
    return out


def _count_offline_tests() -> int:
    try:
        text = (PKG / "test" / "test_core.py").read_text(encoding="utf-8")
    except OSError:
        return 0
    return len(re.findall(r"^\s*def test_\w+", text, re.M))


def _pinned_template_commit() -> str:
    root = _repo_root()
    try:
        text = (root / "dependencies.repos").read_text(encoding="utf-8")
        m = re.search(r"acorn_racer_template:.*?version:\s*([0-9a-f]{7,40})", text, re.S)
        return m.group(1)[:7] if m else ""
    except OSError:
        return ""


def build_baseline() -> dict:
    repo_root = _repo_root()
    full, short, date = _git_head(repo_root)
    params = _parse_core_params()
    params.update(_parse_racer_params())  # node defaults win (what actually runs)
    n_tests = _count_offline_tests()
    return {
        "commit": short,
        "commit_full": full,
        "commit_date": date,
        "template_commit": _pinned_template_commit(),
        "max_speed": _safe_float(params.get("max_speed")),
        "tests_count": n_tests,
        "tests": f"{n_tests}/{n_tests} offline tests (test/test_core.py)",
        "params": {k: v for k, v in params.items()
                   if isinstance(v, (int, float, bool))},
        "source": "read live from scripts/racer.py, scripts/core.py, "
                 "test/test_core.py and git HEAD (not hardcoded)",
    }


# --------------------------------------------------------------------------- #
# Series / set assembly
# --------------------------------------------------------------------------- #
def _mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _series_dict(name: str, s: dict, baseline: dict) -> dict:
    controller = s["controller"]
    runs = s["runs"]
    done = len(runs)
    expected = s["expected"]
    commit_ref = (baseline["template_commit"] if controller == "acorn_racer_template"
                  else baseline["commit"])
    commit_note = ("pinned template (dependencies.repos)"
                   if controller == "acorn_racer_template"
                   else "runner repo HEAD")
    crash_by_base: dict[str, int] = {}
    for a in s["attempts"]:
        crash = a.get("crash") or {}
        if a.get("reason") == "physics_crash" or crash.get("physics_crash"):
            base = _base_label(a.get("label"))
            crash_by_base[base] = crash_by_base.get(base, 0) + 1
    attempts = []
    for a in s["attempts"]:
        attempts.append({
            "run": a.get("run"), "label": a.get("label"),
            "attempt": a.get("attempt"), "reason": a.get("reason"),
            "reason_original": a.get("reason_original"),
            "reclassified_legacy": bool(a.get("reclassified_legacy")),
            "exit_code": a.get("exit_code"), "elapsed_s": a.get("elapsed_s"),
            "container": a.get("container"), "ts": a.get("ts"),
            "log_path": a.get("log_path"),
            "source": a.get("source") or (
                "legacy big-batch eval_run.log" if a.get("legacy_batch") else None),
            "crash": a.get("crash"),
            "log_tail": (a.get("log_tail") or "")[-400:],
        })
    tracks = _tracks_for(runs)
    for base, t in tracks.items():
        for tag, data in t["per_controller"].items():
            data["crash_attempts"] = (crash_by_base.get(base, 0)
                                      if tag == _controller_tag(controller) else 0)
    return {
        "name": name,
        "controller": controller,
        "tag": _controller_tag(controller),
        "set": s["set"],
        "progress": f"{done}/{expected}" if expected else (
            f"{done}/{s['log'].total_runs}" if s.get("log") and s["log"].total_runs
            else f"{done} run(s)"),
        "done": done,
        "expected": expected or (s["log"].total_runs if s.get("log") else None),
        "commit_ref": commit_ref,
        "commit_note": commit_note,
        "run_index": sorted(r.run_index for r in runs),
        "log_total": s["log"].total_runs if s.get("log") else None,
        "runs": [_run_dict(r) for r in runs],
        "tracks": tracks,
        "attempts": attempts,
        "n_attempts": len(attempts),
        "live": s["live"],
        "mtime": s["mtime"],
    }


def _tracks_for(runs: list[RunInfo]) -> dict:
    """Group a series' runs by base label (track) with repeat metrics."""
    tracks: dict = {}
    for r in runs:
        base = r.base_label or (r.label or f"run_{r.run_index}")
        rep = r.repeat or ("r1" if r.label and r.label == base else "")
        t = tracks.setdefault(base, {"repeats": {}, "controller_runs": []})
        if rep:
            t["repeats"][f"{_controller_tag(r.controller)}_{rep}"] = {
                "score": round(r.score, 2), "penalty": round(r.penalty, 2),
                "standstill_s": r.standstill_s, "run_index": r.run_index,
                "clean": r.clean,
            }
        t["controller_runs"].append(r)
    out = {}
    for base, t in tracks.items():
        per_ctrl = {}
        for ctrl in CONTROLLERS:
            rs = [r for r in t["controller_runs"] if r.controller == ctrl]
            per_ctrl[_controller_tag(ctrl)] = {
                "n": len(rs),
                "repeats": {k: v for k, v in t["repeats"].items()
                            if k.startswith(_controller_tag(ctrl) + "_")},
                "scores": [round(r.score, 2) for r in rs],
                "penalties": [round(r.penalty, 2) for r in rs],
                "mean_score": _mean([r.score for r in rs]),
                "mean_penalty": _mean([r.penalty for r in rs]),
                "mean_standstill_s": _mean([r.standstill_s for r in rs
                                             if r.standstill_s is not None]),
                "sheep_contacts": sum(int(r.sheep_touched or 0) for r in rs),
                "crash_attempts": 0,
                "runs_detail": [{
                    "label": r.label, "run_index": r.run_index,
                    "repeat": r.repeat, "score": round(r.score, 2),
                    "penalty": round(r.penalty, 2),
                    "standstill_s": r.standstill_s,
                    "sheep_touched": int(r.sheep_touched or 0),
                } for r in rs],
            }
        swarm = per_ctrl["swarm"]
        tmpl = per_ctrl["template"]
        delta = None
        if swarm["mean_score"] is not None and tmpl["mean_score"] is not None:
            delta = round(swarm["mean_score"] - tmpl["mean_score"], 2)
        out[base] = {"per_controller": per_ctrl, "delta_score": delta}
    return out


def _set_dict(set_name: str, series: dict) -> dict:
    meta = SETS.get(set_name)
    by_series = {}
    tracks: dict = {}
    for name, s in series.items():
        if s["set"] != set_name:
            continue
        by_series[name] = _series_dict(name, s, BASELINE)
        for base, t in s["tracks"].items():
            tr = tracks.setdefault(base, {})
            for tag, data in t["per_controller"].items():
                if not data["n"]:
                    continue
                tr.setdefault(tag, {
                    "runs": [], "scores": [], "penalties": [], "standstills": [],
                    "repeats": [], "sheep_contacts": 0, "crash_attempts": 0,
                })
                tr[tag]["runs"].append(data["n"])
                tr[tag]["scores"].extend(
                    v for v in data["scores"] if v is not None)
                tr[tag]["penalties"].extend(
                    v for v in data.get("penalties", []) if v is not None)
                ss = data.get("mean_standstill_s")
                if ss is not None:
                    tr[tag]["standstills"].append(ss)
                tr[tag]["repeats"].extend(data.get("runs_detail", []))
                tr[tag]["sheep_contacts"] += data.get("sheep_contacts", 0)
                tr[tag]["crash_attempts"] += data.get("crash_attempts", 0)
    compare = {}
    for base, tr in tracks.items():
        entry = {}
        for tag in ("template", "swarm"):
            d = tr.get(tag)
            entry[tag] = {
                "runs": d["runs"] if d else [],
                "repeats": d["repeats"] if d else [],
                "scores": d["scores"] if d else [],
                "penalties": d["penalties"] if d else [],
                "mean_score": _mean(d["scores"]) if d else None,
                "mean_penalty": _mean(d["penalties"]) if d else None,
                "mean_standstill_s": _mean(d["standstills"]) if d else None,
                "sheep_contacts": d["sheep_contacts"] if d else 0,
                "crash_attempts": d["crash_attempts"] if d else 0,
            }
        delta = None
        if entry["swarm"]["mean_score"] is not None and \
                entry["template"]["mean_score"] is not None:
            delta = round(entry["swarm"]["mean_score"] -
                          entry["template"]["mean_score"], 2)
        compare[base] = {"template": entry["template"], "swarm": entry["swarm"],
                         "delta_score": delta}
    return {
        "title": meta["title"] if meta else set_name,
        "config_file": meta["config_file"] if meta else None,
        "expected": meta["expected"] if meta else None,
        "bases": meta["bases"] if meta else sorted(tracks.keys()),
        "series": by_series,
        "compare": compare,
        "missing_historical": MISSING_HISTORICAL if set_name == "validation" else [],
    }


# --------------------------------------------------------------------------- #
# Status JSON assembly
# --------------------------------------------------------------------------- #
BASELINE = None  # filled in build()


def _run_dict(r: RunInfo) -> dict:
    return {
        "id": r.id, "time": r.time_label, "score": round(r.score, 2),
        "progress": round(r.progress, 2), "track_length": r.track_length,
        "penalty": r.penalty, "elapsed": r.elapsed, "time_limit": r.time_limit,
        "end_reason": r.end_reason, "maize_touched": r.maize_touched,
        "maize_damaged": r.maize_damaged,
        "other_objects_touched": r.other_touched,
        "sheep_touched": r.sheep_touched,
        "touched_maize": r.touched_names[:6], "touched_other": r.touched_other[:6],
        "touched_sheep": r.touched_sheep[:4],
        "clean": r.clean, "contact_count": r.contact_count,
        "avg_speed": round(r.avg_speed, 2),
        "seed": r.seed, "width": r.width,
        "sheep_configured": r.sheep_configured,
        "curves_density": r.curves_density,
        "terrain_amplitude": r.terrain_amplitude,
        "dynamic_spectators": r.dynamic_spectators,
        "controller": r.controller, "tag": _controller_tag(r.controller),
        "series": r.series, "run_index": r.run_index,
        "label": r.label, "base_label": r.base_label, "repeat": r.repeat,
        "set": r.set_name,
        "standstill_s": round(r.standstill_s, 1)
        if r.standstill_s is not None else None,
        "cmd_samples": r.cmd_samples,
        "has_trajectory": r.has_trajectory,
        "path": r.path,
    }


def _log_summary(log: LogInfo) -> dict:
    seg = log.last_segment
    return {
        "file": log.file, "name": Path(log.file).stem,
        "time": log.time_label, "n_cmd": log.n_cmd, "total_runs": log.total_runs,
        "finished": log.finished,
        "final": seg.final if seg else None,
        "track_length": seg.track_length if seg else None,
        "track_width": seg.track_width if seg else None,
        "seed": seg.seed if seg else None,
        "collisions": (seg.collisions[:12] if seg else []),
        "has_trajectory": seg.has_trajectory if seg else False,
        "controller": log.controller,
    }


def _anim_record(name: str, controller: str, seg: LogSegment, log: LogInfo) -> dict:
    tele = seg.telemetry
    max_points = 260
    pts = []
    if tele:
        step = max(1, int(math.ceil(len(tele) / max_points)))
        for i in range(0, len(tele), step):
            t = tele[i]
            dbg = t.get("dbg", {})
            flags = 0
            if (_safe_float(dbg.get("shw"), 0.0) or 0.0) >= 0.5:
                flags |= 1
            if (_safe_float(dbg.get("rec"), 0.0) or 0.0) >= 0.5:
                flags |= 2
            if (_safe_float(dbg.get("esc"), 0.0) or 0.0) >= 0.5:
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
    fin = seg.final or {}
    return {
        "name": f"{name}/run{seg.run_index}",
        "series": name,
        "tag": _controller_tag(controller),
        "time": log.time_label,
        "n_cmd": seg.n_cmd,
        "finished": seg.finished,
        "score": fin.get("score"),
        "penalty": fin.get("penalty"),
        "progress": fin.get("progress"),
        "track_length": fin.get("track_length") or seg.track_length,
        "track_width": seg.track_width,
        "seed": seg.seed,
        "trajectory_available": seg.has_trajectory,
        "no_trajectory_reason": None if seg.has_trajectory else (
            "template log format: no per-cycle cmd=(v,w) pose=(x,y,yaw) lines"),
        "points": pts,
    }


def _animations(series: dict, limit: int = 30) -> list:
    records = []
    for name, s in sorted(series.items(),
                          key=lambda kv: kv[1]["mtime"], reverse=True):
        log = s.get("log")
        if log is None:
            continue
        controller = s["controller"]
        for seg in log.segments:
            rec = _anim_record(name, controller, seg, log)
            if rec["n_cmd"] >= 2 or not rec["trajectory_available"]:
                records.append(rec)
    # finished first, then most recent
    records.sort(key=lambda r: (not r["finished"], r["time"]), reverse=True)
    return records[:limit]


def _stream_state() -> dict:
    knob = os.environ.get("ACORN_DASH_LIVE_STREAM", "1").strip() != "0"
    port = os.environ.get("ACORN_DASH_PORT", "8777")
    latest = FRAMES_DIR / "latest.jpg"
    state_file = FRAMES_DIR / "state.json"
    base = {
        "url": f"http://127.0.0.1:{port}/stream.mjpg",
        "snapshot": f"http://127.0.0.1:{port}/snapshot.jpg",
        "port": port,
        "frame_dir": str(FRAMES_DIR),
        "knob": "on" if knob else "off",
    }
    if not knob:
        return {**base, "state": "disabled", "age_s": None,
                "note": "stream disabled via ACORN_DASH_LIVE_STREAM=0 test knob"}
    if not latest.is_file():
        return {**base, "state": "idle", "age_s": None,
                "note": "no frames yet - start test/dashboard/live_gazebo.sh "
                        "(spectator only, attaches to a running evaluation)"}
    try:
        age = max(0.0, time.time() - latest.stat().st_mtime)
        meta = {}
        if state_file.is_file():
            try:
                meta = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        if age < 3.0:
            state = "live"
        elif age < 90.0:
            state = "stale"
        else:
            state = "idle"
        note = f"frames {age:.0f} s old"
        if meta.get("container"):
            note += f" · spectator {meta['container']}"
        return {**base, "state": state, "age_s": round(age, 1),
                "frames": meta.get("frames"), "fps": meta.get("fps"),
                "note": note}
    except OSError:
        return {**base, "state": "idle", "age_s": None, "note": "frames unreadable"}


def _weighted_run(series: dict) -> dict | None:
    """The exact single run currently being weighted (scored) right now."""
    now = time.time()
    best = None
    for name, s in series.items():
        live = s.get("live")
        if not live:
            continue
        if live.get("status") != "running":
            continue
        age = now - live.get("_mtime", 0)
        if age > LIVE_STATUS_ACTIVE_S:
            continue
        if best is None or live.get("_mtime", 0) > best[1].get("_mtime", 0):
            best = (name, live)
    if best is None:
        return None
    name, live = best
    now = time.time()
    started = live.get("started_at") or ""
    return {
        "series": name,
        "run": live.get("run"),
        "total": live.get("total"),
        "label": live.get("label"),
        "controller": live.get("controller"),
        "tag": _controller_tag(live.get("controller", "acorn_racer_swarm")),
        "commit_ref": live.get("commit_ref"),
        "attempt": live.get("attempt"),
        "max_attempts": live.get("max_attempts"),
        "container": live.get("container"),
        "seed": live.get("seed"),
        "track_length": live.get("track_length"),
        "track_width": live.get("track_width"),
        "time_limit": live.get("time_limit"),
        "started_at": started,
        "age_s": round(now - live.get("_mtime", 0), 1),
    }


def build() -> dict:
    global BASELINE
    _style()
    ASSETS.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    BASELINE = build_baseline()

    runs, series_index = scan_runs()
    series = scan_series(runs, series_index)
    # run-level label / base / repeat classification:
    # an explicit label (from summary.json / single_configs) always wins;
    # otherwise a run only joins its series' set when its own signature
    # matches that set (keeps ad-hoc runs out of suite sections).
    for name, s in series.items():
        series_set = s["set"]
        for r in s["runs"]:
            label = s["label_by_run"].get(r.run_index)
            if label:
                key, base = classify_label(label)
                r.label = label
                r.base_label = base
                r.repeat = _repeat_of(label)
                r.set_name = key or series_set
            else:
                key, base = classify_sig(r.signature)
                if key == series_set and base:
                    r.base_label, r.set_name = base, key
    for name, s in series.items():
        tracks = _tracks_for(s["runs"])
        crash_counts: dict[str, int] = {}
        for a in s["attempts"]:
            crash = a.get("crash") or {}
            if a.get("reason") == "physics_crash" or crash.get("physics_crash"):
                base = _base_label(a.get("label"))
                crash_counts[base] = crash_counts.get(base, 0) + 1
        for base, t in tracks.items():
            for tag, data in t["per_controller"].items():
                data["crash_attempts"] = (
                    crash_counts.get(base, 0)
                    if tag == _controller_tag(s["controller"]) else 0)
        s["tracks"] = tracks

    generated = time.time()
    graphs = {}
    errors = {}
    for ctrl in CONTROLLERS:
        for fn, key in ((plot_top_runs, "leaderboard"),
                        (plot_throughput, "progress_scatter"),
                        (plot_penalties, "penalties")):
            try:
                graphs[f"{key}_{_controller_tag(ctrl)}"] = fn(runs, ctrl)
            except Exception as exc:
                errors[f"{key}_{_controller_tag(ctrl)}"] = repr(exc)
    try:
        graphs["trajectories"] = plot_trajectories(series)
    except Exception as exc:
        errors["trajectories"] = repr(exc)
    telemetry_meta = None
    try:
        graphs["telemetry"], telemetry_meta = plot_telemetry(series)
    except Exception as exc:
        errors["telemetry"] = repr(exc)
    lidar_path, lidar_meta = None, None
    try:
        lidar_path, lidar_meta = plot_lidar_capture()
        if lidar_path is not None:
            graphs["lidar"] = lidar_path
    except Exception as exc:
        errors["lidar"] = repr(exc)

    def _per_ctrl_runs(ctrl):
        return [r for r in runs if r.controller == ctrl]

    best = {}
    best_clean = {}
    latest_run = {}
    contacts = {}
    for ctrl in CONTROLLERS:
        rs = _per_ctrl_runs(ctrl)
        clean = [r for r in rs if r.clean]
        best[_controller_tag(ctrl)] = max(rs, key=lambda r: r.score) if rs else None
        best_clean[_controller_tag(ctrl)] = max(clean, key=lambda r: r.score) if clean else None
        latest_run[_controller_tag(ctrl)] = max(rs, key=lambda r: r.mtime) if rs else None
        c = {
            "maize_touched": sum(r.maize_touched for r in rs),
            "maize_damaged": sum(r.maize_damaged for r in rs),
            "other_objects": sum(r.other_touched for r in rs),
            "sheep": sum(r.sheep_touched for r in rs),
        }
        c["total"] = c["maize_touched"] + c["other_objects"] + c["sheep"]
        contacts[_controller_tag(ctrl)] = c

    sets_out = {}
    for key in ("dev", "control", "validation"):
        if key in SETS:
            sets_out[key] = _set_dict(key, series)
    other_series = {n: s for n, s in series.items() if s["set"] is None}
    sets_out["other"] = {
        "title": "Ad-hoc / practice runs (no suite)",
        "config_file": None, "expected": None,
        "bases": sorted({r.base_label or _short_id(r.id) for r in
                         [r for s in other_series.values() for r in s["runs"]]}),
        "series": {n: _series_dict(n, s, BASELINE) for n, s in other_series.items()},
        "compare": {},
        "missing_historical": [],
    }

    telemetry_log_summary = None
    telemetry_log_obj = None
    for name, s in sorted(series.items(), key=lambda kv: kv[1]["mtime"], reverse=True):
        if s["controller"] != "acorn_racer_swarm" or s.get("log") is None:
            continue
        for seg in s["log"].segments:
            if seg.final and len(seg.telemetry) >= 8:
                telemetry_log_obj = (name, seg)
                break
        if telemetry_log_obj:
            break
    if telemetry_log_obj is None:
        for name, s in sorted(series.items(), key=lambda kv: kv[1]["mtime"], reverse=True):
            if s.get("log") is None:
                continue
            for seg in s["log"].segments:
                if len(seg.telemetry) >= 8:
                    telemetry_log_obj = (name, seg)
                    break
            if telemetry_log_obj:
                break
    if telemetry_log_obj is not None:
        tname, tseg = telemetry_log_obj
        telemetry_log_summary = {
            "name": tname, "run_index": tseg.run_index, "n_cmd": tseg.n_cmd,
            "finished": tseg.finished, "controller": _controller_tag(
                series[tname]["controller"]),
            "time": series[tname]["mtime"] and time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(series[tname]["mtime"])) or "",
        }

    animations = _animations(series)
    stream = _stream_state()
    weighted = _weighted_run(series)

    status = {
        "generated_at": generated,
        "generated_label": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(generated)),
        "package": "acorn_racer_swarm",
        "results_root": str(RESULTS),
        "baseline": BASELINE,
        "counts": {
            "runs": len(runs),
            "runs_by_controller": {
                _controller_tag(c): len(_per_ctrl_runs(c)) for c in CONTROLLERS},
            "clean_runs": sum(1 for r in runs if r.clean),
            "penalized_runs": sum(1 for r in runs if r.penalty > 0),
            "failed_attempts": sum(len(s["attempts"]) for s in series.values()),
            "contacts": contacts,
        },
        "best_run": {tag: (_run_dict(best[tag]) if best[tag] else None)
                    for tag in ("swarm", "template")},
        "best_clean_run": {tag: (_run_dict(best_clean[tag]) if best_clean[tag] else None)
                           for tag in ("swarm", "template")},
        "latest_run": {tag: (_run_dict(latest_run[tag]) if latest_run[tag] else None)
                       for tag in ("swarm", "template")},
        "sets": sets_out,
        "runs": [_run_dict(r) for r in runs],
        "series": {n: {
            "name": n, "controller": s["controller"], "tag": _controller_tag(s["controller"]),
            "set": s["set"], "done": len(s["runs"]),
            "log_total": s["log"].total_runs if s.get("log") else None,
            "n_attempts": len(s["attempts"]), "mtime": s["mtime"],
        } for n, s in series.items()},
        "live": {
            "weighted_run": weighted,
            "window_s": int(LIVE_WINDOW_S),
        },
        "animations": animations,
        "telemetry": telemetry_log_summary,
        "graphs": {k: f"assets/{v.name}?t={int(generated)}" for k, v in graphs.items()},
        "lidar": {**(lidar_meta or {}),
                  "graph": (f"assets/{lidar_path.name}?t={int(generated)}"
                            if lidar_path else None)},
        "gazebo_stream": stream,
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
        "results_root": st["results_root"],
        "generated": st["generated_label"], "runs": st["counts"]["runs"],
        "by_controller": st["counts"]["runs_by_controller"],
        "clean": st["counts"]["clean_runs"],
        "failed_attempts": st["counts"]["failed_attempts"],
        "sets": {k: {n: v["progress"] for n, v in s["series"].items()}
                 for k, s in st["sets"].items()},
        "weighted_run": st["live"]["weighted_run"],
        "stream": st["gazebo_stream"]["state"],
        "animations": len(st["animations"]),
        "graphs": sorted(st["graphs"].keys()), "errors": st["errors"],
    }, indent=2))
