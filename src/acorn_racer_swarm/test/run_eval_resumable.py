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

Legacy series are also recognized (read-only): a valid flat
``<report-dir>/run_<N>.json`` (default layout of an earlier
``tools/evaluate_submission.py`` run against the same report dir, e.g.
``template_dev/run_1.json``) counts as the existing valid report for run
``<N>`` and is skipped, and the final count accepts either the new nested or
the legacy flat path.  New results are always written to the nested layout.

Guarantees:
  * An existing valid run report is skipped - the new nested
    ``run_<NN>/run_1.json`` or a legacy flat ``run_<N>.json`` (containing a
    ``"score"`` key) - so the runner resumes after interruption by missing
    indices: re-run the same command to pick up where it stopped.
  * Missing/invalid reports are retried in place, at most 2 retries
    (3 attempts per run per invocation, ``--max-attempts``).
  * Every failed attempt is logged to ``eval_attempts.jsonl`` with its
    reason (``timeout`` / ``no_report`` / ``exit_code``), exit code, elapsed
    seconds and a tail of the container log.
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


class AttemptResult:
    """Outcome of one docker-containerized evaluator attempt."""

    def __init__(self, status, exit_code=None, elapsed_s=0.0,
                 container="", log_tail=""):
        self.status = status         # "ok" | "error" | "timeout"
        self.exit_code = exit_code   # int or None (timeout / unknown)
        self.elapsed_s = elapsed_s
        self.container = container
        self.log_tail = log_tail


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


def run_docker_attempt(cmd, timeout, container):
    """Run one attempt; on timeout kill the client and force-remove the container."""
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
    status, exit_code, output = "ok", 0, ""
    try:
        output, _ = proc.communicate(timeout=timeout)
        exit_code = proc.returncode
        status = "ok" if exit_code == 0 else "error"
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        try:
            extra, _ = proc.communicate(timeout=10)
            output = (exc.output or "") + (extra or "")
        except Exception:
            pass
        status, exit_code = "timeout", None
    finally:
        cleanup_container(container)
    elapsed = time.monotonic() - started
    return AttemptResult(status, exit_code, round(elapsed, 2), container,
                          (output or "")[-LOG_TAIL_CHARS:])


def record_failed_attempt(attempts_log, run, label, attempt, result, reason):
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run,
        "label": label,
        "attempt": attempt,
        "reason": reason,
        "exit_code": result.exit_code,
        "elapsed_s": result.elapsed_s,
        "container": result.container,
        "log_tail": result.log_tail,
    }
    with open(attempts_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def run_batch(runs, report_dir, *, package, workspace, compose_file,
              project_name, max_attempts=DEFAULT_MAX_ATTEMPTS, timeout=None,
              retry_delay=0.0, dry_run=False, attempt_fn=None):
    """Evaluate all runs sequentially; skip existing valid reports.

    Returns ``(valid, missing, planned, interrupted)`` where ``planned``
    holds the docker commands that ``--dry-run`` would have executed.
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
                result = attempt_fn(cmd, attempt_timeout, name)
                success = report_is_valid(report)
                if success:
                    print(f"[run {index:02d}] OK on attempt {attempt_no}/"
                          f"{max_attempts} ({result.elapsed_s}s; "
                          f"container {name})", flush=True)
                    break
                if result.status == "timeout":
                    reason = "timeout"
                elif result.status == "ok":
                    reason = "no_report"
                else:
                    reason = "exit_code"
                record_failed_attempt(attempts_log, index, label, attempt_no,
                                      result, reason)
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
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; progress kept in the report dirs "
              "(re-run the same command to resume)", flush=True)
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
    print(f"resumable dev eval: package={args.package} runs={len(runs)} "
          f"report_dir={report_dir} dry_run={args.dry_run}", flush=True)
    valid, missing, _planned, interrupted = run_batch(
        runs, report_dir, package=args.package, workspace=workspace,
        compose_file=compose_file, project_name=project_name,
        max_attempts=args.max_attempts, timeout=args.timeout,
        retry_delay=args.retry_delay, dry_run=args.dry_run)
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
