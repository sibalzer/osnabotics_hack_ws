#!/usr/bin/env python3
"""Run a JSON matrix of hidden-like race configs for acorn_racer_swarm.

Execution modes
===============
1) Sequential inside the container (default, --jobs 1).
   Launch from the Dockerized workspace (the script sources
   /opt/ros/<distro>/setup.bash and install/setup.bash itself, then calls
   `ros2 launch` directly for every run):

     docker compose run --rm sim bash -lc \\
       "cd /workspaces/osnabotics_hack_ws && \\
        python3 src/acorn_racer_swarm/test/run_matrix.py \\
          --config src/acorn_racer_swarm/test/configs/hidden_matrix.json"

2) Parallel across docker containers (--jobs N, N > 1).
   Launch from a docker-enabled host (e.g. the Windows host):

     python3 src/acorn_racer_swarm/test/run_matrix.py \\
       --config src/acorn_racer_swarm/test/configs/hidden_matrix.json \\
       --jobs 3 --build

   The package is built once (unless --skip-build), then up to N
   `docker compose run` workers execute in parallel. Every worker gets a
   unique ROS_DOMAIN_ID and GZ_PARTITION (parallel runs must never share a
   ROS/GZ domain: the compose service uses network_mode: host) and its own
   report files under test/results/<label>/.

Config format (same keys as tools/evaluate_submission.py):
    {"runs": [{"seed": ..., "track_length": ..., ...}, ...]}
  * keys are merged onto acorn_maize_racer_gazebo config/sim.yaml
  * "time_limit" -> eval_time_limit, "report_file" -> eval_report (aliases)
  * per-run "wall_timeout" overrides the kill timeout (default:
    max(120, time_limit * 3 + 120) s)
  * gui/rviz are always forced false (headless)

Per-run output (printed live and in summary.json):
    status, progress (progress_m / track_length), penalty, score,
    end_reason, wall_time, domain/partition.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - friendly error below
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[2]
PKG_NAME = PKG_DIR.name
RACE_PACKAGE = "acorn_maize_racer_gazebo"
WS_IN_CONTAINER = "/workspaces/osnabotics_hack_ws"
RESULTS_ROOT = PKG_DIR / "test" / "results"
BASE_SIM_CONFIG = REPO_ROOT / "src" / RACE_PACKAGE / "config" / "sim.yaml"
ROS_DISTROS = ("lyrical", "jazzy", "rolling", "humble", "iron")
SKIP_CONFIG_KEYS = {"wall_timeout", "label", "racer_package"}
CONFIG_ALIASES = {"time_limit": "eval_time_limit", "report_file": "eval_report"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def detect_ros_distro() -> str:
    for distro in ROS_DISTROS:
        if (Path("/opt/ros") / distro / "setup.bash").exists():
            return distro
    return "lyrical"  # Dockerfile of this workspace installs Lyrical


def load_base_sim_config() -> dict:
    """Return the default sim.yaml (installed share if visible, else source)."""
    if yaml is None:
        raise RuntimeError(
            "python3-yaml is required (installed in the Docker image); "
            "re-run inside the container or install PyYAML")
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory(RACE_PACKAGE)) / "config" / "sim.yaml"
    except Exception:
        path = BASE_SIM_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise RuntimeError("default simulation config is not a mapping")
    return cfg


def sanitize_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "matrix"


def resolve(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def load_runs(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(runs, list) or not runs:
        raise ValueError("config must contain a non-empty 'runs' list")
    return runs


def write_run_config(results_dir: Path, index: int, run: dict,
                     report_file: Path) -> Path:
    """Merge run overrides onto the base sim.yaml and force headless mode."""
    cfg = load_base_sim_config()
    for key, value in run.items():
        if key in SKIP_CONFIG_KEYS or str(key).startswith("_"):
            continue
        cfg[CONFIG_ALIASES.get(str(key), str(key))] = value
    cfg["gui"] = False
    cfg["rviz"] = False
    cfg["eval_report"] = str(report_file)
    path = results_dir / f"run_{index}_sim.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def wall_timeout_for(run: dict, base_cfg: dict) -> float:
    if run.get("wall_timeout"):
        return float(run["wall_timeout"])
    time_limit = float(run.get("time_limit",
                               base_cfg.get("eval_time_limit", 180.0)))
    return max(120.0, time_limit * 3.0 + 120.0)


def domain_partition(label: str, index: int, base: int) -> tuple:
    return base + (index - 1), f"acorn_matrix_{label}_{index}"


def bash_login(distro: str, body: str) -> list:
    """Command list for a login shell that sources the ROS distro first."""
    return ["bash", "-lc", f"source /opt/ros/{distro}/setup.bash && {body}"]


def _source_ws_install(ws: str) -> str:
    return f"(source {shlex.quote(os.path.join(ws, 'install', 'setup.bash'))} || true)"


def build_package(package: str, distro: str) -> None:
    ws = str(REPO_ROOT)
    inner = (f"{_source_ws_install(ws)} && "
             f"colcon build --packages-select {shlex.quote(package)}")
    print(f"+ colcon build --packages-select {package}", flush=True)
    subprocess.run(bash_login(distro, inner), cwd=REPO_ROOT, check=True)


def _kill_process_group(proc) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            break
        time.sleep(3)


def run_single(index: int, sim_yaml: Path, report_file: Path,
               wall_timeout: float, domain_id: int, gz_partition: str,
               package: str, distro: str, heartbeat: float = 30.0) -> dict:
    """Run one `ros2 launch` evaluation and wait for its report file."""
    ws = str(REPO_ROOT)
    inner = (
        f"{_source_ws_install(ws)} && "
        f"export ROS_DOMAIN_ID={int(domain_id)} "
        f"GZ_PARTITION={shlex.quote(str(gz_partition))} && "
        f"ros2 launch {RACE_PACKAGE} acorn_race_eval.launch.py "
        f"sim_config:={shlex.quote(str(sim_yaml))} "
        f"racer_package:={shlex.quote(package)}"
    )
    print(f"[run {index}] ROS_DOMAIN_ID={domain_id} GZ_PARTITION={gz_partition}",
          flush=True)
    print(f"[run {index}] + ros2 launch {RACE_PACKAGE} "
          f"acorn_race_eval.launch.py sim_config:={sim_yaml} "
          f"racer_package:={package} (kill after {wall_timeout:.0f} s)",
          flush=True)
    started = time.monotonic()
    status = "ok"
    error = None
    returncode = 0
    try:
        proc = subprocess.Popen(
            bash_login(distro, inner), cwd=ws,
            start_new_session=(os.name == "posix"))
        last_beat = 0.0
        while proc.poll() is None:
            elapsed = time.monotonic() - started
            if elapsed > wall_timeout:
                status = "timeout"
                print(f"[run {index}] wall timeout {wall_timeout:.0f} s "
                      f"reached - killing launch process tree", flush=True)
                _kill_process_group(proc)
                break
            if elapsed - last_beat >= heartbeat:
                last_beat = elapsed
                print(f"[run {index}] {elapsed:.0f} s elapsed "
                      f"(limit {wall_timeout:.0f} s) ...", flush=True)
            time.sleep(5)
        returncode = proc.wait()
    except OSError as exc:
        status = "error"
        error = str(exc)
    wall_time = round(time.monotonic() - started, 1)

    report = None
    if report_file.is_file():
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            status = "error"
            error = f"unreadable report: {exc}"
    if report is None and status == "ok":
        status = "no_report" if returncode == 0 else "error"
        if error is None:
            error = (f"launch exited with code {returncode} and no report "
                     f"was written to {report_file}")
    return {"status": status, "wall_time": wall_time, "report": report,
            "returncode": returncode, "error": error}


def make_entry(index: int, run: dict, result: dict, domain_id: int,
               gz_partition: str, report_file: Path) -> dict:
    entry = {
        "run": index,
        "label": run.get("label", ""),
        "status": result["status"],
        "wall_time": result["wall_time"],
        "domain_id": domain_id,
        "gz_partition": gz_partition,
        "report_path": str(report_file),
        "run_config": {k: v for k, v in run.items()},
    }
    report = result.get("report")
    if isinstance(report, dict):
        entry.update(report)
    if result.get("error"):
        entry["error"] = result["error"]
    return entry


def print_run_line(entry: dict) -> None:
    if entry["status"] != "ok":
        print(f"Run {entry['run']}: FAILED ({entry['status']}) "
              f"wall={entry['wall_time']} s "
              f"{entry.get('error', '')}".rstrip(), flush=True)
        return
    print(
        f"Run {entry['run']} [{entry['label']}]: "
        f"score={entry.get('score', 0.0):.3f} "
        f"progress={entry.get('progress_m', 0.0):.2f}/"
        f"{entry.get('track_length', float('nan')):.1f} m "
        f"penalty={entry.get('penalty', 0.0):.1f} "
        f"end_reason={entry.get('end_reason', '?')} "
        f"maize_touched={entry.get('maize_touched', 0)} "
        f"maize_damaged={entry.get('maize_damaged', 0)} "
        f"sheep_touched={entry.get('sheep_touched', 0)} "
        f"wall={entry['wall_time']} s", flush=True)


def print_table(entries: list) -> None:
    width = 104
    print("\n" + "=" * width)
    header = (f"{'run':>3} {'label':<20} {'status':<11} {'progress (m)':>17} "
              f"{'penalty':>8} {'score':>8} {'end_reason':<13} {'wall (s)':>9}")
    print(header)
    print("-" * width)
    for entry in entries:
        progress = (f"{entry.get('progress_m', 0.0):.1f}/"
                    f"{entry.get('track_length', float('nan')):.0f}")
        print(f"{entry['run']:>3} {entry['label'][:20]:<20} "
              f"{entry['status']:<11} {progress:>17} "
              f"{entry.get('penalty', 0.0):>8.1f} "
              f"{entry.get('score', 0.0):>8.1f} "
              f"{str(entry.get('end_reason', '-'))[:13]:<13} "
              f"{entry['wall_time']:>9.1f}")
    print("=" * width)


def average_score(scores: list) -> float:
    return sum(scores) / len(scores) if scores else 0.0


def write_summary(path: Path, package: str, label: str, config_path: Path,
                  results_dir: Path, jobs: int, entries: list) -> None:
    scores = [float(e.get("score", 0.0)) for e in entries
              if e["status"] == "ok" and isinstance(e.get("score"), (int, float))]
    summary = {
        "package": package,
        "label": label,
        "config": str(config_path),
        "results_dir": str(results_dir),
        "jobs": jobs,
        "total_runs": len(entries),
        "completed_runs": len(scores),
        "failed_runs": len(entries) - len(scores),
        "final_score": average_score(scores),
        "run_scores": scores,
        "runs": entries,
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# docker orchestration (--jobs > 1)
# ---------------------------------------------------------------------------

def docker_available() -> bool:
    try:
        result = subprocess.run(
            ["docker", "compose", "version"], capture_output=True, timeout=60)
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _docker_force_rm(name: str) -> None:
    try:
        subprocess.run(["docker", "rm", "-f", name],
                       capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        pass


def docker_worker_command(label: str, index: int, domain_id: int,
                          gz_partition: str, package: str,
                          config_path: Path, results_dir: Path,
                          distro: str) -> tuple:
    """Return (container_name, bash -lc command body) for one worker run."""
    name = f"acorn-mx-{label}-r{index}"
    rel_script = (SCRIPT_DIR / "run_matrix.py").relative_to(REPO_ROOT).as_posix()
    rel_config = config_path.relative_to(REPO_ROOT).as_posix()
    rel_results = results_dir.relative_to(REPO_ROOT).as_posix()
    body = (
        f"cd {shlex.quote(WS_IN_CONTAINER)} && "
        f"python3 {shlex.quote(rel_script)} "
        f"--config {shlex.quote(rel_config)} "
        f"--label {shlex.quote(label)} "
        f"--worker-index {index} "
        f"--domain-id {int(domain_id)} "
        f"--gz-partition {shlex.quote(str(gz_partition))} "
        f"--package {shlex.quote(package)} "
        f"--results-dir {shlex.quote(rel_results)} "
        f"--ros-distro {shlex.quote(distro)} "
        f"--skip-build"
    )
    return name, body


def run_docker_build(package: str, distro: str) -> None:
    body = (
        f"cd {shlex.quote(WS_IN_CONTAINER)} && "
        f"{_source_ws_install(WS_IN_CONTAINER)} && "
        f"colcon build --packages-select {shlex.quote(package)}"
    )
    name = "acorn-mx-build"
    _docker_force_rm(name)
    cmd = ["docker", "compose", "--project-directory", str(REPO_ROOT),
           "run", "--rm", "--name", name, "sim", "bash", "-lc", body]
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run_docker_worker(args, label: str, index: int, domain_id: int,
                      gz_partition: str, package: str, config_path: Path,
                      results_dir: Path, report_file: Path,
                      wall_timeout: float, distro: str) -> dict:
    name, body = docker_worker_command(
        label, index, domain_id, gz_partition, package, config_path,
        results_dir, distro)
    _docker_force_rm(name)
    cmd = ["docker", "compose", "--project-directory", str(REPO_ROOT),
           "run", "--rm", "--name", name, "sim", "bash", "-lc", body]
    print(f"[run {index}] + " + " ".join(shlex.quote(c) for c in cmd),
          flush=True)
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT,
                              timeout=wall_timeout + 60.0)
        status = "ok" if proc.returncode == 0 else "error"
        error = None if status == "ok" else f"worker exited with {proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        error = f"worker exceeded {wall_timeout + 60.0:.0f} s"
        _docker_force_rm(name)
    except (OSError, subprocess.SubprocessError) as exc:
        status = "error"
        error = str(exc)
        _docker_force_rm(name)
    wall_time = round(time.monotonic() - started, 1)

    report = None
    if report_file.is_file():
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            status = "error"
            error = f"unreadable report: {exc}"
    if report is None and status == "ok":
        status = "no_report"
        error = f"worker finished but no report at {report_file}"
    return {"status": status, "wall_time": wall_time, "report": report,
            "error": error}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True,
                        help="JSON file with hidden-like run definitions "
                             "(same format as tools/evaluate_submission.py)")
    parser.add_argument("--label", default="",
                        help="Matrix label for the results subdir "
                             "(default: config file stem)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="1 = sequential in-container runs (default); "
                             "N > 1 = one docker container per run, up to "
                             "N in parallel (requires docker compose)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true",
                       help="Build the package before running (default when "
                            "neither --build nor --skip-build is given)")
    group.add_argument("--skip-build", action="store_true",
                       help="Do not run colcon build before evaluating")
    parser.add_argument("--package", default=PKG_NAME,
                        help=f"Racer package name (default: {PKG_NAME})")
    parser.add_argument("--results-dir", default="",
                        help="Results directory for per-run sim yaml / "
                             "report / summary (default: "
                             "src/acorn_racer_swarm/test/results/<label>)")
    parser.add_argument("--domain-base", type=int, default=200,
                        help="ROS_DOMAIN_ID assigned to run 1; run i gets "
                             "base + i - 1 (default: 200)")
    parser.add_argument("--ros-distro", default="",
                        help="ROS distro whose setup.bash to source "
                             "(default: auto-detect, else 'lyrical')")
    parser.add_argument("--heartbeat", type=float, default=30.0,
                        help="Seconds between progress heartbeats per run")
    parser.add_argument("--worker-index", type=int, default=0,
                        help="Internal: run only this run index (container "
                             "worker mode)")
    parser.add_argument("--domain-id", type=int, default=0,
                        help="Internal: ROS_DOMAIN_ID for worker mode")
    parser.add_argument("--gz-partition", default="",
                        help="Internal: GZ_PARTITION for worker mode")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if yaml is None:
        raise RuntimeError(
            "python3-yaml is required (installed in the Docker image)")
    config_path = resolve(Path(args.config))
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {args.config}")
    runs = load_runs(config_path)
    label = sanitize_label(args.label or config_path.stem)
    results_dir = (resolve(Path(args.results_dir)) if args.results_dir
                  else RESULTS_ROOT / label)
    results_dir.mkdir(parents=True, exist_ok=True)
    distro = args.ros_distro or detect_ros_distro()
    base_cfg = load_base_sim_config()

    # --- worker mode: exactly one run, inside one container ---------------
    if args.worker_index:
        if not 1 <= args.worker_index <= len(runs):
            raise ValueError(f"--worker-index out of range: {args.worker_index}")
        index = args.worker_index
        run = runs[index - 1]
        report_file = results_dir / f"run_{index}.json"
        if report_file.exists():
            report_file.unlink()
        sim_yaml = write_run_config(results_dir, index, run, report_file)
        domain_id = args.domain_id or args.domain_base + index - 1
        gz_partition = args.gz_partition or f"acorn_matrix_{label}_{index}"
        result = run_single(
            index, sim_yaml, report_file,
            wall_timeout_for(run, base_cfg), domain_id, gz_partition,
            args.package, distro, args.heartbeat)
        entry = make_entry(index, run, result, domain_id, gz_partition,
                           report_file)
        print_run_line(entry)
        return 0 if entry["status"] == "ok" else 1

    # --- build (once, shared by every run) ---------------------------------
    do_build = not args.skip_build
    if do_build:
        if args.jobs > 1:
            run_docker_build(args.package, distro)
        else:
            build_package(args.package, distro)

    # --- parallel docker workers -------------------------------------------
    if args.jobs > 1:
        if not docker_available():
            raise RuntimeError(
                "--jobs > 1 needs 'docker compose' on PATH; run this script "
                "from a docker-enabled host, or use --jobs 1 inside the "
                "container (docker compose run --rm sim ...)")
        if REPO_ROOT not in results_dir.parents:
            raise ValueError(
                "docker mode needs --results-dir inside the workspace "
                f"(got {results_dir}); the containers see the mounted "
                "workspace at " + WS_IN_CONTAINER)
        if REPO_ROOT not in config_path.parents:
            raise ValueError(
                f"docker mode needs --config inside the workspace "
                f"(got {config_path})")

        def worker(index: int) -> dict:
            run = runs[index - 1]
            report_file = results_dir / f"run_{index}.json"
            if report_file.exists():
                report_file.unlink()
            write_run_config(results_dir, index, run, report_file)
            domain_id, gz_partition = domain_partition(
                label, index, args.domain_base)
            result = run_docker_worker(
                args, label, index, domain_id, gz_partition, args.package,
                config_path, results_dir, report_file,
                wall_timeout_for(run, base_cfg), distro)
            entry = make_entry(index, run, result, domain_id, gz_partition,
                               report_file)
            print_run_line(entry)
            return entry

        print(f"\n=== {len(runs)} runs in parallel docker containers "
              f"(max {args.jobs} at a time) ===", flush=True)
        entries = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(worker, i): i for i in range(1, len(runs) + 1)}
            for future in as_completed(futures):
                entries.append(future.result())
        entries.sort(key=lambda e: e["run"])
    else:
        # --- sequential in-container runs ----------------------------------
        entries = []
        for index in range(1, len(runs) + 1):
            run = runs[index - 1]
            report_file = results_dir / f"run_{index}.json"
            if report_file.exists():
                report_file.unlink()
            sim_yaml = write_run_config(results_dir, index, run, report_file)
            domain_id, gz_partition = domain_partition(
                label, index, args.domain_base)
            print(f"\n=== Run {index}/{len(runs)} "
                  f"[{run.get('label', '')}] ===", flush=True)
            result = run_single(
                index, sim_yaml, report_file,
                wall_timeout_for(run, base_cfg), domain_id, gz_partition,
                args.package, distro, args.heartbeat)
            entry = make_entry(index, run, result, domain_id, gz_partition,
                               report_file)
            entries.append(entry)
            print_run_line(entry)

    summary_path = results_dir / "summary.json"
    write_summary(summary_path, args.package, label, config_path,
                  results_dir, args.jobs, entries)
    print_table(entries)
    completed = [e for e in entries if e["status"] == "ok"]
    failed = len(entries) - len(completed)
    print(f"\nPackage: {args.package}  label: {label}")
    print(f"Runs: {len(entries)} total, {len(completed)} ok, {failed} failed")
    if completed:
        print("Run scores: " + ", ".join(
            f"{e.get('score', 0.0):.3f}" for e in completed))
        print(f"Final average score (completed runs): "
              f"{average_score([float(e.get('score', 0.0)) for e in completed]):.3f}")
    else:
        print("Final average score: 0.0 (no completed runs)")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, FileNotFoundError,
            subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
