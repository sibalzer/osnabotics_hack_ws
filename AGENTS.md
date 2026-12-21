# AGENTS.md

ROS 2 / Gazebo hackathon workspace for the ACORN maize racer. `README.md` is the authoritative rulebook for scoring, robot topics, sensor config, and submission — read it before changing a controller.

## Environment

- Everything runs on Linux with ROS 2 (Jazzy/Humble/Lyrical) + Gazebo; this repo provides a Docker image (`Dockerfile` → Ubuntu 26.04, ROS 2 Lyrical, `python3-colcon-common-extensions`, `vcstool`, `rosdep`) and a devcontainer. On a Windows host, run builds/launches inside Docker (`docker compose run --rm sim`) or the devcontainer, not natively. Workspace is mounted at `/workspaces/osnabotics_hack_ws`.
- Always `source /opt/ros/<distro>/setup.bash` before any `colcon`, `ros2`, `rosdep`, or `vcs` command, and `source install/setup.bash` after builds. ROS tools do not run natively on a Windows host shell (as in this session); use the Docker/devcontainer shell instead.

## Getting the packages

- `src/` is empty in git on purpose: `src/*` and `submissions/*` are gitignored. Packages come from pinned git repos in `dependencies.repos` and must be fetched:
  ```bash
  vcs import --recursive src < dependencies.repos
  ```
  The devcontainer's `postCreateCommand` does this plus `rosdep install`; the Docker service does not — run it manually in the container.
- `dependencies.repos` pins the simulator (`acorn_maize_racer_gazebo`), template (`acorn_racer_template`), and `rmagine`/`rmagine_gazebo_plugins` at exact commits. Do not bump or edit these or any package outside your own controller package.
- `colcon_defaults.yaml` is auto-loaded from the repo root and forces `symlink-install` + `-DCMAKE_BUILD_TYPE=Release`; build from the workspace root.

## Controller workflow

- Start by copying the template to a team package (it is gitignored, so this is fine):
  ```bash
  cp -r src/acorn_racer_template src/acorn_racer_<team_name>
  ```
  Rename the package consistently in `package.xml`, `CMakeLists.txt`, and `launch/racer.launch.py`. Folder name must equal the ROS package name.
- Build/score your package:
  ```bash
  colcon build --packages-select acorn_racer_<team_name>
  source install/setup.bash
  ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
    racer_package:=acorn_racer_<team_name>
  ```
  The run ends after 180 s of simulated time (clock starts at your first `/cmd_vel`) and writes `/tmp/acorn_race_evaluation.json`. Only `/cmd_vel` (`geometry_msgs/Twist`; `linear.x` clamped to ±3.0 m/s) moves the robot.
- To iterate on the controller without restarting Gazebo, run the two halves separately:
  ```bash
  ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
  ros2 launch acorn_racer_<team_name> racer.launch.py
  ```
- Practice simulation settings (seed, curves, sheep, GUI/RViz, time limit) live in `src/acorn_maize_racer_gazebo/config/sim.yaml`. Never edit it for a submission — copy it and pass `sim_config:=/path/to/sim.yaml` to the launch.
- Sensor enable/pose changes belong only in your package's `config/sensors.yaml`; positions must stay inside `x ∈ [-0.39, 0.39]`, `y ∈ [-0.30, 0.30]`, `z ∈ [0.05, 0.50]` m or launch fails. Cameras are disabled by default.

## Batch evaluation tool

`tools/evaluate_submission.py` builds the package, runs each run config through `acorn_race_eval.launch.py` headless (`gui/rviz` forced false), and writes reports:

```bash
python3 tools/evaluate_submission.py --package acorn_racer_<team_name> --config runs.json
```

- `runs.json` is `{"runs": [{"seed": ..., "track_length": ..., ...}, ...]}`; keys are merged onto `sim.yaml`, with `time_limit`→`eval_time_limit` and `report_file`→`eval_report` aliased.
- Default reports: `/tmp/acorn_competition/<package>/run_<n>.json` and `summary.json`; override with `--report-dir` / `--output`.
- Use `--skip-build` to run without rebuilding. Requires `ros2` on PATH (sourced shell); the script sets unique `ROS_DOMAIN_ID`/`GZ_PARTITION` per run.

## Hard rules (violations score 0)

- Controller must use only robot sensors/odometry/IMU/cameras/`/cmd_vel` and must not read ground truth: Gazebo pose/state topics, Gazebo Transport, generated track files (`track_layout.json`, `track_centerline.txt`, …), or evaluator reports.
- No hardcoded track geometry, waypoints, or seeds — scored tracks (600–1000 m, 0.8–1.8 m wide, varied curves, 1–3 sheep, moving obstacles) are hidden and randomly generated.
- Never edit files outside your own `acorn_racer_<team_name>/` package, never publish to Gazebo topics or teleport/reset/push the robot or world, and no network access during a run.
- Declare all dependencies in `package.xml` (installed via `rosdep`); all nodes must start from `launch/racer.launch.py`.
- Submission is only the source folder `acorn_racer_<team_name>/`, with no `build/`, `install/`, `log/`, or `.git/`, verified headless (`gui: false`, `rviz: false`).

## Agent skills

### Issue tracker

Issues live in GitHub Issues at `sibalzer/osnabotics_hack_ws`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

### Subagent capacity

Up to 60 subagents may run concurrently; prefer background subagents for independent work.
