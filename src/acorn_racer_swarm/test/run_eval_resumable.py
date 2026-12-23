#!/usr/bin/env python3
"""Resumable sequential dev-evaluation runner (single-run configs).

Runs the existing ``tools/evaluate_submission.py`` (always with
``--skip-build``) one single-run config at a time.  Each attempt executes in
a fresh ``docker compose run --rm sim`` container with a unique container
name and a wall-clock timeout; the container is force-removed (``docker rm -f``)
as cleanup on timeout (and best-effort afterwards in all cases).

Report layout (own per-run report dirs under the requested report dir):

    <report-dir>/run_<NN>/run_1.json          evaluator report for run <N>
    <report-dir>/run_<NN>/run_1_sim.yaml      evaluator-generated sim config
    <report-dir>/single_configs/run_<NN>.json materialized 1-run configs
    <report-dir>/eval_attempts.jsonl          one JSON line per FAILED attempt
    <report-dir>/logs/run_<NN>_attempt_<A>_<timestamp>.log
                                              full log of EVERY attempt
                                              (success and failure), kept
                                              on disk (unique across
                                              invocations)

Legacy series are also recognized (read-only): a valid flat
``<report-dir>/run_<N>.json`` (default layout of an earlier
``tools/evaluate_submission.py`` run against the same report dir, e.g.
``template_dev/run_1.json``) counts as the existing valid report for run
``<N>`` and is skipped, and the final count accepts either the new nested or
the legacy flat path.  New results are always written to the nested layout.

Crash monitoring: each attempt's container output is read live, line by
line.  If a line is an ODE crash (``ODE INTERNAL ERROR``) or a Gazebo
server death (``[ERROR] [gz-1]: process has died``) and no valid report
exists yet for that run (re-checked at abort time), the attempt is fast-
aborted: only this attempt's own container is force-removed, the local
docker client is stopped, and the attempt is recorded with status/reason
``physics_crash``.  Other "process has died" lines (e.g. from
``depth_image_converter.py``) do NOT count as crashes.  Failure entries in
``eval_attempts.jsonl`` additionally record ``log_path``, ``status`` and
parsed crash metadata (``crash``): ``physics_crash``, ``crash_elapsed_s``
(evaluator "first /cmd_vel received, timing started" -> last timestamped
event before the crash, when parseable), ``crash_wall_time``,
``crash_progress_m`` (last swarm ``dist=NN.N`` debug value before the
crash, else None), ``crash_score`` (only from the evaluator "finished"
line, usually None) and ``crash_after_maize_touch`` /
``crash_maize_touched``.  Nothing is invented when the log does not
provide it.

Guarantees:
  * An existing valid run report is skipped - the new nested
    ``run_<NN>/run_1.json`` or a legacy flat ``run_<N>.json`` (containing a
    ``"score"`` key) - so the runner resumes after interruption by missing
    indices: re-run the same command to pick up where it stopped.
  * Missing/invalid reports are retried in place, at most 2 retries
    (3 attempts per run per invocation, ``--max-attempts``).
  * Every failed attempt is logged to ``eval_attempts.jsonl`` with its
    reason (``timeout`` / ``no_report`` / ``exit_code`` / ``physics_crash``),
    exit code, elapsed seconds, a tail of the container log, the path of the
    retained full log and the parsed crash metadata.
  * Final check compares the expected report count (valid nested or legacy
    flat report per run) with the config and lists missing indices; the
    process exit code is 0 only when every run has a valid report (1 when any
    are missing, 130 on Ctrl-C).
  * The evaluator, simulator and sim configs are never modified; only files
    under the requested report dir are created.

The workspace must already be populated and built (``vcs import``,
``rosdep``, ``colcon build --packages-select <package>``) because
``--skip-build`` is forced; point ``--config`` / ``--report-dir`` at the
populated workspace (e.g. the main checkout).  Host paths are translated to
the container mount ``/workspaces/osnabotics_hack_ws`` (see docker-compose.yml).

Usage:
    python3 src/acorn_racer_swarm/test/run_eval_resumable.py \
        --package acorn_racer_swarm \
        --config src/acorn_racer_swarm/test/configs/dev_set.json \
        --report-dir src/acorn_racer_swarm/test/results/dev_set \
        [--timeout 2400] [--max-attempts 3] [--dry-run]
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

CONTAINER_ROOT = PurePosixPath("/workspaces/osnabotics_hack_ws")
ROS_SETUP_SCRIPT = "/opt/ros/lyrical/setup.bash"
EVALUATOR = "tools/evaluate_submission.py"
LOG_TAIL_CHARS = 2000
DEFAULT_MAX_ATTEMPTS = 3
ATTEMPT_TIMEOUT_FLOOR_S = 1500.0
ATTEMPT_TIMEOUT_MARGIN_S = 300.0
LIVE_STATUS_FILE = "live_status.json"


def git_head_short(workspace):
    """Short commit of the workspace HEAD (for dashboard metadata), or None."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=str(workspace), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def write_live_status(report_dir, payload):
    """Atomically write <report-dir>/live_status.json (dashboard live metadata).

    The dashboard reads the newest file whose mtime is fresh; the payload is
    ``{"status": "running"|"done"|"failed"|"idle", ...}`` (see the test
    suite).  Dry runs never call this.
    """
    path = Path(report_dir) / LIVE_STATUS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(LIVE_STATUS_FILE + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class AttemptResult:
    """Outcome of one docker-containerized evaluator attempt."""

    def __init__(self, status, exit_code=None, elapsed_s=0.0,
                 container="", log_tail="", log_path=""):
        self.status = status         # ok | error | timeout | physics_crash
        self.exit_code = exit_code   # int or None (timeout / unknown)
        self.elapsed_s = elapsed_s
        self.container = container
        self.log_tail = log_tail
        self.log_path = log_path     # retained full-log file, "" when absent


def load_runs(path):
    """Load run definitions (evaluator config format) from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(runs, list) or not runs:
        raise ValueError("config must contain a non-empty 'runs' list")
    for i, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise ValueError(f"run {i} must be a JSON object")
    return runs


def run_report_path(report_dir, index):
    """New-layout per-run evaluator report: <report-dir>/run_<NN>/run_1.json."""
    return Path(report_dir) / f"run_{index:02d}" / "run_1.json"


def run_report_paths(report_dir, index):
    """Candidate report paths for run <index>: nested, then legacy flat."""
    return (
        run_report_path(report_dir, index),
        Path(report_dir) / f"run_{index}.json",
    )


def valid_run_report(report_dir, index):
    """First existing valid report path for run <index>, or None."""
    for path in run_report_paths(report_dir, index):
        if report_is_valid(path):
            return path
    return None


def report_is_valid(path):
    """A report is valid when it parses as a JSON object with a score."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and "score" in data


def write_single_run_config(report_dir, index, run):
    """Materialize the 1-run config the evaluator consumes for run <index>."""
    cfg_dir = Path(report_dir) / "single_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / f"run_{index:02d}.json"
    path.write_text(json.dumps({"runs": [run]}, indent=2) + "\n",
                    encoding="utf-8")
    return path


def sanitize_name(name):
    return re.sub(r"[^a-z0-9_-]", "-", str(name).lower())[:40].strip("-") or "package"


def container_name_for(package, index, attempt):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"acorn-eval-{sanitize_name(package)}-r{index:02d}-a{attempt}-{stamp}"


def default_attempt_timeout(run):
    """Per-attempt wall timeout: evaluator default + container margin, floored."""
    time_limit = float(run.get("time_limit", 180.0))
    wall = run.get("wall_timeout")
    base = float(wall) if wall else time_limit * 3.0 + 120.0
    return max(ATTEMPT_TIMEOUT_FLOOR_S, base + ATTEMPT_TIMEOUT_MARGIN_S)


def container_path(workspace, host_path):
    """Translate a host path (inside the workspace) to its container path."""
    rel = Path(host_path).relative_to(Path(workspace)).as_posix()
    parts = [part for part in rel.split("/") if part not in (".", "")]
    return CONTAINER_ROOT.joinpath(*parts)


def build_inner_script(package, cfg_container, report_container_dir):
    """Shell executed inside the container (cwd = CONTAINER_ROOT)."""
    parts = [
        "set -o pipefail",
        f"source {ROS_SETUP_SCRIPT}",
        "if [ -f install/setup.bash ]; then source install/setup.bash; fi",
        " ".join(shlex.quote(a) for a in (
            "python3", EVALUATOR,
            "--skip-build",
            "--package", package,
            "--config", str(cfg_container),
            "--workspace", str(CONTAINER_ROOT),
            "--report-dir", str(report_container_dir),
        )),
    ]
    return "\n".join(parts)


def build_docker_command(compose_file, project_name, container, package,
                         cfg_container, report_container_dir):
    """Fresh ``docker compose run --rm sim`` command for one attempt."""
    script = build_inner_script(package, cfg_container, report_container_dir)
    return [
        "docker", "compose",
        "-f", str(compose_file),
        "--project-name", project_name,
        "run", "--rm", "--no-TTY",
        "--name", container,
        "sim", "bash", "-lc", script,
    ]


def cleanup_container(container):
    """Best-effort force-removal; idempotent (no-op once --rm removed it)."""
    try:
        subprocess.run(["docker", "rm", "-f", container],
                       capture_output=True, timeout=120)
    except Exception:
        pass


# -- crash detection / log diagnostics -----------------------------------------

_PROCESS_DIED_RE = re.compile(
    r"\[ERROR\]\s*\[([^\]]+)\]:\s*process has died")
_GZ_SERVER_COMPONENTS = ("gz-1",)


def is_physics_crash_line(line):
    """True for ODE crash or Gazebo *server* death lines.

    Other components dying (e.g. ``depth_image_converter.py``) are NOT
    physics crashes.
    """
    if "ODE INTERNAL ERROR" in line:
        return True
    match = _PROCESS_DIED_RE.search(line)
    return bool(match) and match.group(1).strip() in _GZ_SERVER_COMPONENTS


def _line_timestamp(line):
    """Timestamp of a log line as ``(kind, seconds)`` or None.

    kind is ``"epoch"`` (unix seconds, ROS 2 ``[LEVEL] [epoch] [node]:`` or
    gz ``[epoch.mmm] ...``) or ``"wall"`` (seconds within the day, gz
    ``[HH:MM:SS.mmm] ...``).  Only used to compute *differences* of lines
    with the same kind, so day/year ambiguity does not matter.
    """
    # Gazebo server logs prefix lines with ``[gz-1] (2026-12-22 20:04:15.240)``.
    match = re.search(
        r"\((\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?\)", line)
    if match:
        h, m, s = (int(match.group(i)) for i in (2, 3, 4))
        frac = (match.group(5) or "0").ljust(6, "0")[:6]
        return "wall", h * 3600 + m * 60 + s + int(frac) / 1e6
    match = re.match(r"^\[(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?\]", line)
    if match:
        h, m, s = (int(match.group(i)) for i in (1, 2, 3))
        frac = (match.group(4) or "0").ljust(6, "0")[:6]
        return "wall", h * 3600 + m * 60 + s + int(frac) / 1e6
    match = re.search(r"\[(\d{9,11}(?:\.\d+)?)\]", line)
    if match:
        return "epoch", float(match.group(1))
    return None


def _format_timestamp(kind, seconds):
    if kind == "wall":
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        whole, frac = divmod(secs, 1)
        millis = int(round(frac * 1000))
        if millis == 1000:
            millis = 0
            whole += 1
        return (f"{int(hours):02d}:{int(minutes):02d}:{int(whole):02d}."
                f"{millis:03d}")
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(
        timespec="milliseconds")


def _utc_log_stamp():
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond // 1000:03d}Z"


def parse_crash_metadata(log_text, status=None):
    """Parse crash diagnostics from a full attempt log (soweit das Log es
    hergibt).  Fields stay None/False when the log does not provide them."""
    lines = log_text.splitlines()
    meta = {
        "physics_crash": bool(status == "physics_crash")
        or any(is_physics_crash_line(line) for line in lines),
        "crash_elapsed_s": None,
        "crash_wall_time": None,
        "crash_progress_m": None,
        "crash_score": None,
        "crash_after_maize_touch": False,
        "crash_maize_touched": None,
    }
    if not meta["physics_crash"]:
        return meta
    crash_idx = next(i for i, line in enumerate(lines)
                     if is_physics_crash_line(line))
    head = lines[:crash_idx + 1]

    start = None
    for line in head:
        if "first /cmd_vel received, timing started" in line:
            start = _line_timestamp(line)
            if start:
                break
    last_ts = None
    last_by_kind = {}
    for line in head:
        ts = _line_timestamp(line)
        if ts:
            last_ts = ts
            last_by_kind[ts[0]] = ts
    # ROS launch prefixes (e.g. acorn_drive_node start) can carry epoch
    # timestamps after the Gazebo evaluator's wall-clock "timing started"
    # line. Compare only timestamps of the same kind instead of letting an
    # unrelated epoch line erase the last Gazebo event before the crash.
    ref_ts = last_by_kind.get(start[0]) if start else None
    if start and ref_ts and start[0] == ref_ts[0]:
        meta["crash_elapsed_s"] = round(
            max(0.0, ref_ts[1] - start[1]), 3)
    wall_ts = ref_ts or last_ts
    if wall_ts:
        meta["crash_wall_time"] = _format_timestamp(*wall_ts)

    progress = None
    for line in head:
        match = re.search(r"dist=(\d+(?:\.\d+)?)", line)
        if match:
            progress = float(match.group(1))
    meta["crash_progress_m"] = progress

    score = None
    for line in head:
        match = re.search(r"RaceEvaluator finished \(.*?\).*?score=([0-9.]+)",
                          line)
        if match:
            score = float(match.group(1))
    meta["crash_score"] = score

    for line in head:
        match = re.search(r"RaceEvaluator: touched maize\s+(\S+)", line)
        if match:
            meta["crash_after_maize_touch"] = True
            meta["crash_maize_touched"] = match.group(1)
            break
    return meta


def run_docker_attempt(cmd, timeout, container, *, index, attempt,
                       report_dir, report_ok, cleanup_fn=None):
    """Run one attempt with live streaming, crash fast-abort and full log.

    The container output is read line-by-line as it arrives; the FULL log is
    retained at ``<report-dir>/logs/run_<NN>_attempt_<A>_<timestamp>.log``.
    On a physics-crash line (and only if ``report_ok()`` still reports no
    valid report), this attempt's own container is force-removed, the local
    docker client is stopped, and the attempt is returned as
    ``physics_crash``.  On timeout the client is killed and the attempt is
    ``timeout``.  Only the own container is ever cleaned up.
    """
    if cleanup_fn is None:
        cleanup_fn = cleanup_container
    log_dir = Path(report_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{index:02d}_attempt_{attempt}_{_utc_log_stamp()}.log"
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    state = {"crashed": False, "timed_out": False, "crash_seen": False}
    lines = []

    def _reader(log_fh):
        try:
            for line in proc.stdout:
                lines.append(line)
                if not state["crashed"] and is_physics_crash_line(line):
                    state["crash_seen"] = True
                log_fh.write(line)
        except (OSError, ValueError):
            pass  # pipe closed after kill

    log_fh = open(log_path, "w", encoding="utf-8")
    reader = threading.Thread(target=_reader, args=(log_fh,), daemon=True)
    reader.start()
    deadline = started + timeout
    while True:
        time.sleep(0.1)
        if state["crash_seen"]:
            state["crash_seen"] = False
            if not report_ok():  # race-safe re-check before aborting
                state["crashed"] = True
                cleanup_fn(container)   # force-remove ONLY this attempt's container
                proc.kill()            # stop the local docker client
                break
            # valid report exists -> ignore the crash line and keep waiting
        if time.monotonic() >= deadline:
            state["timed_out"] = True
            proc.kill()
            break
        if proc.poll() is not None:
            reader.join(timeout=10)  # let the reader drain buffered output
            break
    try:
        rest, _ = proc.communicate(timeout=10)
    except Exception:
        rest = ""
    if rest:
        lines.append(rest)
        log_fh.write(rest)
    log_fh.flush()
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    except Exception:
        pass
    log_fh.close()
    cleanup_fn(container)  # idempotent safety net (own container only)
    output = "".join(lines)
    if state["crashed"]:
        status, exit_code = "physics_crash", proc.returncode
    elif state["timed_out"]:
        status, exit_code = "timeout", None
    else:
        exit_code = proc.returncode
        status = "ok" if exit_code == 0 else "error"
    elapsed = time.monotonic() - started
    return AttemptResult(status, exit_code, round(elapsed, 2), container,
                          output[-LOG_TAIL_CHARS:], log_path=str(log_path))


def record_failed_attempt(attempts_log, run, label, attempt, result, reason,
                          crash=None):
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run,
        "label": label,
        "attempt": attempt,
        "reason": reason,
        "status": result.status,
        "exit_code": result.exit_code,
        "elapsed_s": result.elapsed_s,
        "container": result.container,
        "log_path": result.log_path or None,
        "log_tail": result.log_tail,
        "crash": crash,
    }
    with open(attempts_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _live_payload(runs, index, run, label, attempt_no,
                 max_attempts, name, package, commit_ref, status, **extra):
    return {
        "status": status,
        "run": index,
        "total": len(runs),
        "label": label,
        "controller": package,
        "commit_ref": commit_ref,
        "attempt": attempt_no,
        "max_attempts": max_attempts,
        "container": name,
        "seed": run.get("seed"),
        "track_length": run.get("track_length"),
        "track_width": run.get("track_width"),
        "time_limit": run.get("time_limit"),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }


def run_batch(runs, report_dir, *, package, workspace, compose_file,
              project_name, max_attempts=DEFAULT_MAX_ATTEMPTS, timeout=None,
              retry_delay=0.0, dry_run=False, attempt_fn=None,
              live_status=False, commit_ref=None):
    """Evaluate all runs sequentially; skip existing valid reports.

    Returns ``(valid, missing, planned, interrupted)`` where ``planned``
    holds the docker commands that ``--dry-run`` would have executed.

    With ``live_status=True`` a ``live_status.json`` metadata file is kept
    fresh in the report dir for the dashboard (running per attempt, done with
    score, failed when a run exhausts its attempts or the batch is
    interrupted, idle at batch end).  Dry runs write nothing.
    """
    if attempt_fn is None:
        attempt_fn = run_docker_attempt
    report_dir = Path(report_dir)
    workspace = Path(workspace)
    if not dry_run:
        report_dir.mkdir(parents=True, exist_ok=True)
    attempts_log = report_dir / "eval_attempts.jsonl"
    planned = []
    interrupted = False
    try:
        for index, run in enumerate(runs, start=1):
            label = run.get("label")
            report = run_report_path(report_dir, index)
            existing = valid_run_report(report_dir, index)
            if existing is not None:
                print(f"[run {index:02d}] skip: existing valid report "
                      f"{existing} (label={label})", flush=True)
                continue
            attempt_timeout = (float(timeout) if timeout is not None
                               else default_attempt_timeout(run))
            run_dir_container = container_path(
                workspace, report_dir / f"run_{index:02d}")
            if dry_run:
                cfg_container = container_path(
                    workspace, report_dir / "single_configs" /
                    f"run_{index:02d}.json")
                name = container_name_for(package, index, 1)
                cmd = build_docker_command(
                    compose_file, project_name, name, package,
                    cfg_container, run_dir_container)
                planned.append(cmd)
                print(f"[run {index:02d}] dry-run: would attempt {name} "
                      f"(timeout {attempt_timeout:.0f}s)\n    "
                      + " ".join(cmd), flush=True)
                continue
            cfg_path = write_single_run_config(report_dir, index, run)
            cfg_container = container_path(workspace, cfg_path)
            attempt_no = 0
            success = False
            while not success and attempt_no < max_attempts:
                attempt_no += 1
                name = container_name_for(package, index, attempt_no)
                cmd = build_docker_command(
                    compose_file, project_name, name, package,
                    cfg_container, run_dir_container)
                if live_status:
                    write_live_status(report_dir, _live_payload(
                        runs, index, run, label, attempt_no,
                        max_attempts, name, package, commit_ref, "running",
                        started_at=datetime.now(timezone.utc).isoformat(
                            timespec="seconds")))
                result = attempt_fn(
                    cmd, attempt_timeout, name, index=index,
                    attempt=attempt_no, report_dir=report_dir,
                    report_ok=lambda: report_is_valid(report))
                success = report_is_valid(report)
                if success:
                    print(f"[run {index:02d}] OK on attempt {attempt_no}/"
                          f"{max_attempts} ({result.elapsed_s}s; "
                          f"container {name})", flush=True)
                    if live_status:
                        score = None
                        try:
                            score = json.loads(
                                report.read_text(encoding="utf-8")).get("score")
                        except (OSError, json.JSONDecodeError):
                            score = None
                        write_live_status(report_dir, _live_payload(
                            runs, index, run, label, attempt_no,
                            max_attempts, name, package, commit_ref, "done",
                            score=score))
                    break
                if result.status == "timeout":
                    reason = "timeout"
                elif result.status == "physics_crash":
                    reason = "physics_crash"
                elif result.status == "ok":
                    reason = "no_report"
                else:
                    reason = "exit_code"
                crash = None
                if result.log_path:
                    try:
                        crash = parse_crash_metadata(
                            Path(result.log_path).read_text(
                                encoding="utf-8", errors="replace"))
                    except OSError:
                        crash = None
                record_failed_attempt(attempts_log, index, label, attempt_no,
                                      result, reason, crash)
                print(f"[run {index:02d}] attempt {attempt_no}/{max_attempts} "
                      f"failed: {reason} (exit_code={result.exit_code}, "
                      f"elapsed={result.elapsed_s}s, container={name})",
                      flush=True)
                if attempt_no < max_attempts and retry_delay > 0:
                    time.sleep(retry_delay)
            if not success:
                print(f"[run {index:02d}] still missing/invalid after "
                      f"{attempt_no} attempts; retried on next invocation",
                      flush=True)
                if live_status:
                    write_live_status(report_dir, _live_payload(
                        runs, index, run, label, attempt_no,
                        max_attempts, name, package, commit_ref, "failed",
                        reason="run_exhausted"))
        if live_status and not dry_run:
            write_live_status(report_dir, {
                "status": "idle",
                "total": len(runs),
                "controller": package,
                "commit_ref": commit_ref,
                "updated_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"),
            })
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; progress kept in the report dirs "
              "(re-run the same command to resume)", flush=True)
        if live_status:
            try:
                write_live_status(report_dir, {
                    "status": "failed",
                    "reason": "interrupted",
                    "total": len(runs),
                    "controller": package,
                    "commit_ref": commit_ref,
                    "updated_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"),
                })
            except OSError:
                pass
    final_valid = [i for i in range(1, len(runs) + 1)
                   if valid_run_report(report_dir, i) is not None]
    missing = [i for i in range(1, len(runs) + 1) if i not in final_valid]
    print(f"\nFinal check: {len(final_valid)}/{len(runs)} run reports present "
          f"and valid (expected {len(runs)} from config)", flush=True)
    if missing:
        print(f"Missing/invalid run indices: {missing}", flush=True)
    return final_valid, missing, planned, interrupted


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True,
                        help="Submitted ROS package name, e.g. acorn_racer_swarm")
    parser.add_argument("--config", required=True,
                        help="Run-config JSON (tools/evaluate_submission.py format)")
    parser.add_argument("--report-dir", required=True,
                        help="Report dir (inside the workspace); per-run "
                             "report dirs are created under it")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[3]),
                        help="Populated, built workspace root (default: repo root)")
    parser.add_argument("--compose-file", default="",
                        help="Compose file (default: <workspace>/docker-compose.yml)")
    parser.add_argument("--project-name", default="",
                        help="Compose project name (default: sanitized dir name)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Override per-attempt wall timeout in seconds")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help="Attempts per run (default 3 = 2 retries)")
    parser.add_argument("--retry-delay", type=float, default=10.0,
                        help="Seconds to wait between attempts (default 10)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned docker commands without executing")
    parser.add_argument("--live-status", action="store_true",
                        help="Keep a live_status.json per attempt in the report "
                             "dir (dashboard live metadata; dry runs write nothing)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        raise ValueError(f"workspace not found: {workspace}")
    compose_file = Path(
        args.compose_file or (workspace / "docker-compose.yml")).resolve()
    if not compose_file.is_file():
        raise ValueError(f"compose file not found: {compose_file}")
    report_dir = Path(args.report_dir).resolve()
    try:
        report_dir.relative_to(workspace)
    except ValueError:
        raise ValueError(
            f"--report-dir must be inside the workspace: {workspace}")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1")
    runs = load_runs(args.config)
    project_name = args.project_name or re.sub(
        r"[^A-Za-z0-9_-]", "_", compose_file.parent.name)
    commit_ref = git_head_short(workspace) if args.live_status else None
    print(f"resumable dev eval: package={args.package} runs={len(runs)} "
          f"report_dir={report_dir} dry_run={args.dry_run} "
          f"live_status={args.live_status} commit_ref={commit_ref}", flush=True)
    valid, missing, _planned, interrupted = run_batch(
        runs, report_dir, package=args.package, workspace=workspace,
        compose_file=compose_file, project_name=project_name,
        max_attempts=args.max_attempts, timeout=args.timeout,
        retry_delay=args.retry_delay, dry_run=args.dry_run,
        live_status=args.live_status, commit_ref=commit_ref)
    if interrupted:
        return 130
    return 0 if not missing else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError,
            subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
