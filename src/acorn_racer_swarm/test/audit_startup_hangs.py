#!/usr/bin/env python3
"""Offline startup-hang audit for ACORN race logs (pure Python, no ROS, no docker).

Scans every ``*.log`` under a results tree (default: this package's
``test/results``), splits multi-run ``eval_run.log``-style files on their
``=== Run N/M ===`` markers, and classifies each run segment per controller.

Controller identification
-------------------------
* swarm    : a ``[acorn_racer_swarm]: ... racer ready`` line
            (acorn_racer_swarm/scripts/racer.py; covers both the current
            "Swarm racer ready" and the older "Wall-centreline racer ready").
* template : a line containing ``Freespace racer started``
            (acorn_racer_template/scripts/freespace_racer.py).

Per segment the tool counts
------------------------------
* ``cmd_lines``   : racer.py telemetry lines ``[acorn_racer_swarm]: cmd=(...)``.
                    Only the swarm controller emits these; the template
                    controller emits no cmd telemetry, so a low count is NOT
                    evidence of a hang for template runs (the template is
                    classified on the evaluator's ``first /cmd_vel received``
                    line instead).
* physics crash   : ``ODE INTERNAL ERROR`` or a death of the Gazebo *server*
                    process (``[ERROR] [gz-1]: process has died``).  Other
                    "process has died" lines (e.g. ``depth_image_converter.py``
                    exit 127) are environment noise, not crashes; detection is
                    reused from ``run_eval_resumable.is_physics_crash_line``.
* ``evaluator_started`` : ``first /cmd_vel received``.
* ``evaluator_finished``: ``RaceEvaluator finished``.
* ``harness_timeout``   : ``timed out after`` (launch wrapper giving up).
* ``controller_died``   : the racer node process itself died.

Startup-hang definition (2026-12-23 incident review, /clock loss):
------------------------------------------------------------------
* swarm    : controller ready, at most ``--max-cmd`` (default 2) cmd lines,
             no physics crash, and no evaluator finish.  A healthy run that
             got a valid ``/cmd_vel`` and ran to the time limit has many cmd
             lines and cannot match.
* template : controller started, no ``first /cmd_vel received``, no physics
             crash, no evaluator finish.

The whole-file scan used to miss hangs because the single cmd line was
flushed after the run already looked "dead"; the per-run segmentation and
the cmd-line cap below are what make this detection reliable.

Usage
-----
    python3 test/audit_startup_hangs.py [RESULTS_ROOT] [--report JSON_PATH]
                                       [--max-cmd N] [--verbose]

Exit status: 0 = audit ran (hangs found are findings, not errors),
2 = usage/root error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

try:  # reuse the battle-tested crash classifier from the eval harness
    import run_eval_resumable as rer

    is_physics_crash_line = rer.is_physics_crash_line
except Exception:  # pragma: no cover - fallback keeps the audit standalone
    def is_physics_crash_line(line: str) -> bool:
        if "ODE INTERNAL ERROR" in line:
            return True
        match = re.search(r"\[ERROR\]\s*\[([^\]]+)\]:\s*process has died", line)
        return bool(match) and match.group(1).strip() == "gz-1"


SEGMENT_RE = re.compile(r"^=== Run (\d+)/(\d+) ===")
EPOCH_RE = re.compile(r"\[(\d{9,11}(?:\.\d+)?)\]")
# Swarm controller node ready line.  The current variant logs
# "Swarm racer ready"; the older wall-centreline variant (same node
# ``racer.py-8`` / ``acorn_racer_swarm``) logged "Wall-centreline racer
# ready", so match on "racer ready".
SWARM_READY_RE = re.compile(r"\[acorn_racer_swarm\]: .*racer ready")
TEMPLATE_STARTED = "Freespace racer started"
EVAL_STARTED = "first /cmd_vel received"
EVAL_FINISHED = "RaceEvaluator finished"
HARNESS_TIMEOUT = "timed out after"
# Racer telemetry is anchored on the swarm node name so that status lines of
# other diagnostic nodes (e.g. ``standstill_capture ... cmd=(0.00, 0.00)``)
# cannot inflate the count.
CMD_RE = re.compile(r"\[acorn_racer_swarm\]: cmd=\(")
_CONTROLLER_DIED_RE = re.compile(
    r"\[ERROR\]\s*\[(?:racer\.py|freespace_racer\.py)-\d+\]:\s*process has died"
)


@dataclass
class Segment:
    """One classified run inside one log file (or one marker-free file)."""

    file: str
    label: str  # "1/1", "2/3", "preamble", "whole-file"
    controller: str = "none"  # swarm | template | none
    cmd_lines: int = 0
    physics_crash: bool = False
    crash_evidence: list = field(default_factory=list)
    evaluator_started: bool = False
    evaluator_finished: bool = False
    harness_timeout: bool = False
    controller_died: bool = False
    first_cmd_epoch: float = 0.0
    last_cmd_epoch: float = 0.0
    first_line: str = ""
    last_line: str = ""
    n_lines: int = 0

    def classify(self, max_cmd: int) -> None:
        """Set end_reason / startup_hang for this segment (mutates in place)."""
        if not getattr(self, "_ready", False):  # no controller line at all
            self.end_reason = "no_controller"
            self.startup_hang = False
            return
        if self.physics_crash:
            self.end_reason = "physics_crash"
            self.startup_hang = False
        elif self.evaluator_finished:
            self.end_reason = "finished"
            self.startup_hang = False
        elif self.harness_timeout:
            self.end_reason = "timeout"
            self.startup_hang = (
                self.controller == "swarm"
                and self.cmd_lines <= max_cmd
            ) or (
                self.controller == "template"
                and not self.evaluator_started
            )
        elif self.controller_died:
            self.end_reason = "node_died"
            self.startup_hang = (
                self.controller == "swarm"
                and self.cmd_lines <= max_cmd
            ) or (
                self.controller == "template"
                and not self.evaluator_started
            )
        else:
            self.end_reason = "open"
            self.startup_hang = (
                self.controller == "swarm"
                and self.cmd_lines <= max_cmd
            ) or (
                self.controller == "template"
                and not self.evaluator_started
            )


def segment_lines(text: str):
    """Split a log on '=== Run N/M ===' markers.

    Returns a list of (label, [lines]).  Files without markers yield a single
    "whole-file" segment; non-empty lines before the first marker (rare) form
    a "preamble" segment.
    """
    raw = []  # (marker or None, [lines])
    current = None
    for line in text.splitlines():
        match = SEGMENT_RE.match(line)
        if match:
            if current is not None:
                raw.append(current)
            current = (f"{int(match.group(1))}/{int(match.group(2))}", [line])
            continue
        if current is None:
            current = (None, [])  # lines before the first marker (if any)
        current[1].append(line)
    if current is not None:
        raw.append(current)
    has_markers = any(label is not None for label, _ in raw)
    segments = []
    for label, lines in raw:
        if label is None:
            # Pre-marker lines: a real preamble when the file uses markers,
            # otherwise the single marker-free run in this file.
            label = "preamble" if has_markers else "whole-file"
        segments.append((label, lines))
    return [(label, lines) for label, lines in segments if lines]


def analyze_segment(file_rel: str, label: str, lines: list, max_cmd: int) -> Segment:
    seg = Segment(file=file_rel, label=label)
    seg.n_lines = len(lines)
    if lines:
        seg.first_line = lines[0].strip()
        seg.last_line = lines[-1].strip()

    saw_swarm = False
    saw_template = False
    for line in lines:
        if SWARM_READY_RE.search(line):
            saw_swarm = True
        if TEMPLATE_STARTED in line:
            saw_template = True
        if CMD_RE.search(line):
            seg.cmd_lines += 1
            match = EPOCH_RE.search(line)
            if match:
                epoch = float(match.group(1))
                if seg.first_cmd_epoch == 0.0:
                    seg.first_cmd_epoch = epoch
                seg.last_cmd_epoch = epoch
        if not seg.physics_crash and is_physics_crash_line(line):
            seg.physics_crash = True
            if len(seg.crash_evidence) < 3:
                seg.crash_evidence.append(line.strip()[:300])
        if not seg.evaluator_started and EVAL_STARTED in line:
            seg.evaluator_started = True
        if not seg.evaluator_finished and EVAL_FINISHED in line:
            seg.evaluator_finished = True
        if not seg.harness_timeout and HARNESS_TIMEOUT in line:
            seg.harness_timeout = True
        if not seg.controller_died and _CONTROLLER_DIED_RE.search(line):
            seg.controller_died = True

    seg.controller = (
        "swarm" if saw_swarm else "template" if saw_template else "none"
    )
    seg._ready = (  # noqa: SLF001 - internal flag consumed by classify()
        saw_swarm if seg.controller == "swarm" else saw_template
    )
    seg.classify(max_cmd)
    return seg


def audit_tree(root: Path, max_cmd: int = 2) -> list:
    """Audit every *.log under root; return the list of Segments."""
    if not root.is_dir():
        raise FileNotFoundError(f"results root not found: {root}")
    segments = []
    for path in sorted(root.rglob("*.log")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - unreadable file
            print(f"warn: cannot read {path}: {exc}", file=sys.stderr)
            continue
        for label, lines in segment_lines(text):
            rel = str(path.relative_to(root)).replace("\\", "/")
            segments.append(analyze_segment(rel, label, lines, max_cmd))
    return segments


def summarize(segments: list) -> dict:
    """Per-controller frequency table + hang list (JSON-serialisable).

    ``preamble`` segments (container-creation lines before the first
    ``=== Run N/M ===`` marker) are not runs and are excluded from the
    controller table; they are only reported as ``preambles``.
    """
    by_controller: dict = {}
    preambles = 0
    for seg in segments:
        if seg.label == "preamble":
            preambles += 1
            continue
        bucket = by_controller.setdefault(
            seg.controller,
            {
                "runs": 0,
                "startup_hang": 0,
                "physics_crash": 0,
                "finished": 0,
                "timeout": 0,
                "node_died": 0,
                "open": 0,
                "no_controller": 0,
                "cmd_lines_total": 0,
            },
        )
        bucket["runs"] += 1
        bucket["cmd_lines_total"] += seg.cmd_lines
        if seg.startup_hang:
            bucket["startup_hang"] += 1
        if seg.physics_crash:
            bucket["physics_crash"] += 1
        reason = getattr(seg, "end_reason", "no_controller")
        # The physics_crash counter already counts crash segments; do not
        # add them a second time through the end_reason key.
        if reason in bucket and not seg.startup_hang and \
                reason != "physics_crash":
            bucket[reason] += 1
    return {
        "by_controller": by_controller,
        "total_runs": sum(b["runs"] for b in by_controller.values()),
        "preambles_excluded": preambles,
        "hangs": [
            {
                "file": s.file,
                "run": s.label,
                "controller": s.controller,
                "cmd_lines": s.cmd_lines,
                "end_reason": s.end_reason,
                "first_cmd_epoch": s.first_cmd_epoch,
                "last_cmd_epoch": s.last_cmd_epoch,
            }
            for s in segments
            if s.startup_hang
        ],
    }


def print_table(summary: dict, verbose: bool = False) -> None:
    print("Per-controller startup-hang frequency")
    print("=" * 62)
    header = (
        f"{'controller':<10} {'runs':>5} {'hang':>5} {'crash':>6} "
        f"{'fin':>4} {'tout':>5} {'died':>5} {'open':>5}"
    )
    print(header)
    print("-" * len(header))
    for controller, bucket in sorted(summary["by_controller"].items()):
        print(
            f"{controller:<10} {bucket['runs']:>5} {bucket['startup_hang']:>5} "
            f"{bucket['physics_crash']:>6} {bucket['finished']:>4} "
            f"{bucket['timeout']:>5} {bucket['node_died']:>5} "
            f"{bucket['open']:>5}"
        )
    print("-" * len(header))
    print(f"{'TOTAL':<10} {summary['total_runs']:>5} "
          f"{len(summary['hangs']):>5} "
          f"{sum(b['physics_crash'] for b in summary['by_controller'].values()):>6}")
    if summary["hangs"]:
        print(f"\nStartup hangs ({len(summary['hangs'])}):")
        for hang in summary["hangs"]:
            span = ""
            if verbose and hang["first_cmd_epoch"]:
                span = (
                    f" cmd@{hang['first_cmd_epoch']:.1f}..{hang['last_cmd_epoch']:.1f}"
                )
            print(
                f"  [{hang['controller']}] {hang['file']} run {hang['run']}"
                f"  cmd={hang['cmd_lines']}/{hang['end_reason']}{span}"
            )
    else:
        print("\nStartup hangs: none")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=str(HERE.parents[1] / "test" / "results"),
        help="results tree to audit (default: this package's test/results)",
    )
    parser.add_argument("--report", default=None, help="write JSON report here")
    parser.add_argument(
        "--max-cmd", type=int, default=2,
        help="max cmd= lines for a swarm run to still count as a hang (default 2)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root)
    try:
        segments = audit_tree(root, max_cmd=args.max_cmd)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = summarize(segments)
    print_table(summary, verbose=args.verbose)
    if args.report:
        report = {
            "root": str(root),
            "max_cmd": args.max_cmd,
            **summary,
        }
        Path(args.report).write_text(json.dumps(report, indent=2))
        print(f"\nJSON report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
