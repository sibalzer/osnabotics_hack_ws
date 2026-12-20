#!/usr/bin/env python3
"""Run a submitted acorn_racer_<team> package on hidden evaluation configs.

The hidden run definitions are supplied by the organizer as a JSON file:

    {
      "runs": [
        {"seed": 101, "track_length": 650, "track_width": 1.1, ...},
        {"seed": 202, "track_length": 800, "track_width": 1.4, ...},
        {"seed": 303, "track_length": 950, "track_width": 0.9, ...}
      ]
    }

This script builds the team package, runs each configuration through
acorn_race_eval.launch.py, reads the evaluator JSON report, and averages the
per-run scores.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

WORKSPACE = Path(__file__).resolve().parents[1]
SKIP_CONFIG_KEYS = {"wall_timeout", "label", "racer_package"}
CONFIG_ALIASES = {
    "time_limit": "eval_time_limit",
    "report_file": "eval_report",
}


def load_runs(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(runs, list) or not runs:
        raise ValueError("config must contain a non-empty 'runs' list")
    return runs


def average_score(scores):
    return sum(scores) / len(scores) if scores else 0.0


def load_sim_config(workspace):
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory("acorn_maize_racer_gazebo")) / "config" / "sim.yaml"
    except Exception:
        path = workspace / "src" / "acorn_maize_racer_gazebo" / "config" / "sim.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def write_run_config(workspace, report_dir, index, package, report_file, run):
    cfg = load_sim_config(workspace)
    if not isinstance(cfg, dict):
        raise RuntimeError("default simulation config is not a mapping")
    for key, value in run.items():
        if key in SKIP_CONFIG_KEYS or str(key).startswith("_"):
            continue
        cfg[CONFIG_ALIASES.get(str(key), str(key))] = value
    cfg["gui"] = False
    cfg["rviz"] = False
    cfg["eval_report"] = str(report_file)
    path = report_dir / f"run_{index}_sim.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def build_package(workspace, package):
    if shutil.which("colcon") is None:
        raise RuntimeError(
            "colcon not found; source the ROS 2 setup script first")
    cmd = [
        "colcon", "build", "--symlink-install",
        "--packages-select", package,
    ]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=workspace, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True,
                        help="Submitted ROS package name")
    parser.add_argument("--config", required=True,
                        help="JSON file with hidden run definitions")
    parser.add_argument("--workspace", default=str(WORKSPACE),
                        help="Workspace root (default: repository root)")
    parser.add_argument("--report-dir", default="",
                        help="Directory for per-run JSON reports")
    parser.add_argument("--output", default="",
                        help="Optional summary JSON output path")
    parser.add_argument("--skip-build", action="store_true",
                        help="Do not run colcon build before evaluating")
    args = parser.parse_args()

    if shutil.which("ros2") is None:
        raise RuntimeError(
            "ros2 not found; source the ROS 2 setup script first")
    workspace = Path(args.workspace).resolve()
    package = args.package.strip()
    if not package:
        raise ValueError("package name must not be empty")
    runs = load_runs(args.config)
    report_dir = Path(
        args.report_dir or f"/tmp/acorn_competition/{package}").resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        build_package(workspace, package)

    reports = []
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise ValueError(f"run {index} must be a JSON object")
        report_file = report_dir / f"run_{index}.json"
        if report_file.exists():
            report_file.unlink()
        sim_config = write_run_config(
            workspace, report_dir, index, package, report_file, run)
        cmd = [
            "ros2", "launch", "acorn_maize_racer_gazebo",
            "acorn_race_eval.launch.py",
            f"sim_config:={sim_config}",
            f"racer_package:={package}",
        ]
        env = os.environ.copy()
        env["ROS_DOMAIN_ID"] = str(180 + (os.getpid() + index) % 40)
        env["GZ_PARTITION"] = f"acorn_competition_{os.getpid()}_{index}"
        cfg_for_run = load_sim_config(workspace)
        time_limit = float(run.get(
            "time_limit", cfg_for_run.get("eval_time_limit", 180.0)))
        wall_timeout = float(run.get(
            "wall_timeout", max(120.0, time_limit * 3.0 + 120.0)))
        print(f"\n=== Run {index}/{len(runs)} ===", flush=True)
        print("+", " ".join(cmd), flush=True)
        started = time.monotonic()
        subprocess.run(
            cmd, cwd=workspace, env=env, check=True, timeout=wall_timeout)
        if not report_file.is_file():
            raise RuntimeError(
                f"run {index} exited without producing {report_file}")
        report = json.loads(report_file.read_text(encoding="utf-8"))
        report["_report_path"] = str(report_file)
        report["_run_config"] = run
        report["_wall_time"] = round(time.monotonic() - started, 2)
        reports.append(report)
        print(
            f"Run {index}: score={report.get('score', 0.0):.3f} "
            f"progress={report.get('progress_m', 0.0):.2f} m "
            f"elapsed={report.get('elapsed_time', 0.0):.2f} s "
            f"maize_touched={report.get('maize_touched', 0)} "
            f"maize_damaged={report.get('maize_damaged', 0)} "
            f"other_objects_touched={report.get('other_objects_touched', 0)}",
            flush=True,
        )

    scores = [float(report.get("score", 0.0)) for report in reports]
    final_score = average_score(scores)
    summary = {
        "package": package,
        "final_score": final_score,
        "run_scores": scores,
        "runs": reports,
    }
    output_path = Path(
        args.output or (report_dir / "summary.json")).resolve()
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPackage: {package}")
    print("Run scores: " + ", ".join(f"{score:.3f}" for score in scores))
    print(f"Final average score: {final_score:.3f}")
    print(f"Summary: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
