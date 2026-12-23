# acorn_racer_swarm

Sensor-driven corridor, curve and hazard controller for the ACORN maize race
track. It reacts only to the robot's lidar, odometry and IMU; it never reads
ground-truth tracks, generated files or evaluator reports.

See the workspace root `README.md` for the competition rules, allowed topics,
scoring and submission checklist.

## Layout

- `scripts/core.py` - pure, ROS-independent controller core (numpy only).
- `scripts/racer.py` - thin ROS 2 node `acorn_racer_swarm` that feeds lidar
  frames and planar odometry into the core and publishes the resulting Twist.
- `config/sensors.yaml` - team sensor pose configuration (auto-discovered).
- `launch/racer.launch.py` - standard entrypoint; the evaluation launch
  includes it with `racer_package:=acorn_racer_swarm`.
- `test/test_core.py` - offline unit tests for the core.
- `test/configs/*.json` - run configs for the batch evaluation tool.
- `test/dashboard/` - development-only live dashboard and screenshot tooling;
  not installed and not used during a race.

## Controller overview

Per lidar frame (`ControllerCore.process`):

1. **Frame transform** - sensor-frame points are rotated into the robot's
   `base_footprint` frame using the configured lidar mount (20 deg downward
   tilt, matching `config/sensors.yaml`); non-finite points dropped.
2. **Ground plane** - `z = a*x + b*y + c` is fitted to the lowest returns of
   horizontal cells within 0.35-9 m, then trimmed twice to reject high
   residuals. Sloped terrain is removed instead of becoming fake obstacles;
   the last good plane is retained briefly through occlusions.
3. **Obstacles** - returns 0.30-3.0 m above local ground within 0.25-12 m are
   treated as obstacle points.
4. **Curvature corridor planner** - obstacle returns are rasterised on a
   0.10 m grid and inflated by `path_half_width + plan_margin_m` (0.32 + 0.02
   m). Constant-curvature arcs from k=-0.35..+0.35 rad/m are followed from 0.5
   to 10.0 m (0.25 m steps); each arc is scored by collision-free travel minus
   a small curvature penalty plus lateral-centring reward when both side probes
   hit walls. A missing row gap leaves that centring term neutral so the robot
   does not swerve through breaks in a maize row.
5. **Speed & steering** - speed is linearly reduced from `max_speed` when the
   chosen corridor free length falls below 3.5 m and is zero at 0.9 m. Steering
   is curvature-matched (omega = kappa * v) with alpha=0.55 blending between
   frames and obeys the skid-steer outer-wheel clamp
   `v + k_outer_wheel*|omega| <= max_speed`.
6. **Crossing-sheep hold** - lidar-only clustering of low, dense, side-on
   objects confirms a crossing sheep; the robot stops while a blocking body is
   in the lane and resumes as soon as the lane is clear for 0.6 s (no fixed
   minimum hold: `sheep_min_hold=0.0`). Only clusters near the lane centre
   (|cy| <= sheep_trigger_y=0.65 m) trigger, rejecting the y=1.31-1.34 m side
   wall/hay clusters logged as false alarms; candidate width is bounded above
   (1.35 m) to reject wall/foliage strips. A 15 s timeout with 8 s cooldown
   handles static look-alikes without permanent stalls.
7. **Blocked hold & reverse recovery** - if zero speed persists for 1.0-1.2 s
   in a blocked corridor, the robot first holds still; the hold is shorter on
   the first 100 m (`recovery_hold_time_early=1.5 s`, where no sheep spawn)
   and up to 9.0 s afterwards, and cancels as soon as a forward gap opens.
   Before starting or continuing a reverse it checks lidar returns in the rear
   corridor band and caps/aborts reverse to the seen rear clearance. After
   repeated hold→reverse-abort cycles with the front still blocked and rear
   budget zero, the controller performs a bounded in-place spin escape
   (0.8 s, 1.6 rad/s toward the side with the larger *full* side clearance —
   the 15–180 deg sweep sectors, so rear-sector obstacles at 101–180 deg
   count too — alternating on ties, and, after `escape_max_repeats=3`
   consecutive spins in a true hard deadlock, alternating every cycle instead
   of repeating the identical freer-side spin; it cancels immediately if the
   planner sees a forward gap) instead of an endless hold loop. The same
   abort→spin path applies to orbit-stuck reverses, where the
   aborted-reverse streak only accumulates while the orbit persists (a
   forward-driving command resets it, so a completed orbit reverse prevents
   an escape). Odometry orbit detection combines the 3 s chord test (radius 1.3 m) with a
   6 s yaw-sweep detector for full-speed orbits of 1.2-4.0 m radius; reversing
   goes straight for 1.4 s, resets heading memory and repeats reverse cycles
   promptly (0.5 s cooldown).
8. **Fallbacks** - empty/stale input stops the robot; the node withholds
   `/cmd_vel` until the first lidar clouds arrive and stops publishing motion
   if the lidar stream stalls for over ~0.8 s.

Declared node parameters (`declare_parameter` defaults; run-time overrides
via `--ros-args -p name:=value`): `max_speed=3.0`, `max_turn_rate=2.5`,
`steering_filter=0.55`, `path_half_width=0.32`, `max_range=12.0`,
`stop_distance=0.90`, `slow_distance=3.5`, `sheep_wait_enable=True`,
`sheep_min_path=85.0`, `sheep_confirm_frames=2`, `sheep_clear_time=0.6`,
`sheep_min_hold=0.0`, `sheep_min_x=1.2`, `sheep_min_height=0.55`,
`sheep_trigger_cooldown=8.0`, `sheep_max_y_span=1.35`,
`recovery_orbit_window=3.0`, `recovery_orbit_radius=1.3`,
`recovery_stuck_time=1.2`, `recovery_cooldown=0.5`, `recovery_hold_time=9.0`,
`warmup_clouds=3`, plus the lidar mount values
`lidar_x/lidar_y/lidar_z/lidar_roll/lidar_pitch/lidar_yaw`.

The following constants are fixed `ControllerParams` defaults in `core.py`,
**not** declared ROS node parameters: they cannot be overridden with
`--ros-args` (change them in code and rebuild). Curvature-planner constants:
`plan_k_max=0.35`, `plan_k_step=0.025`, `plan_range_m=10.0`,
`plan_step_m=0.25`, `plan_first_m=0.5`, `plan_cell_m=0.10`,
`plan_margin_m=0.02`, `plan_curvature_penalty=0.15`, `plan_balance_weight=0.5`.
Recovery uses the declared `recovery_hold_time=9.0` above plus fixed core
constants `recovery_hold_time_early=1.5`,
`recovery_early_path=100.0`, `recovery_reverse_speed=1.2`,
`recovery_reverse_time=1.4`, `recovery_rear_check=True`,
`recovery_rear_extent_m=0.29`, `recovery_rear_margin_m=0.15`,
`recovery_rear_half_width_m=0.25`, `recovery_rear_min_move_m=0.15`
(reverse distance is capped to the seen rear clearance; less than 0.15 m
available aborts it), escape constants `escape_enable=True`,
`escape_after_rb=2`, `escape_spin_time=0.8`, `escape_spin_rate=1.6`,
`escape_max_repeats=3`, and
the yaw orbit
band 1.2-4.0 m over 6 s. Legacy heading-grid parameters (`side_weight`,
`continuity_weight`, `side_bias_deg`, `heading_step_deg`, `max_heading_deg`,
`steering_gain`) remain declared for compatibility and offline helpers; the
active curvature planner does not use them.

The node tracks planar odometry in `pose` and accumulated odometry path
distance for the crossing hold and recovery; it subscribes to `/imu/data` as a
reserved safety input. It republishes the latest command at 20 Hz and stops on
shutdown.

## Topics

| Topic | Type | Direction |
|---|---|---|
| `/ouster/points` | `sensor_msgs/PointCloud2` | subscribe (sensor QoS) |
| `/odom` | `nav_msgs/Odometry` | subscribe (sensor QoS) |
| `/imu/data` | `sensor_msgs/Imu` | subscribe (sensor QoS), reserved |
| `/cmd_vel` | `geometry_msgs/Twist` | publish (`linear.x`, `angular.z`) |

No Gazebo pose/state topics, Gazebo Transport, generated track files,
evaluator reports, `/ouster/scan`, `/ouster/imu` or camera topics are used.
Cameras remain disabled in `config/sensors.yaml`.

## Sensor configuration

`config/sensors.yaml` is auto-discovered from
`share/acorn_racer_swarm/config/sensors.yaml`:

- **lidar**: `vertical_lines` in {8, 16, 32, 64, 128} (32 here, chosen for
  simulation throughput while keeping ground/wall coverage); `position` in
  metres relative to `base_footprint`; `rpy` in radians. Keep the node's
  `lidar_*` parameters in sync if the pose changes.
- **cameras**: left/right RealSense D435, both disabled (`enabled: false`);
  not used by this controller.

Simulator-enforced bounds: `x in [-0.39, 0.39]`, `y in [-0.30, 0.30]`,
`z in [0.05, 0.50]` m. Sensor type, FOV, range, noise, resolution and robot
physics are fixed.

## Build and run

Everything runs on Linux with ROS 2 + Gazebo; on Windows use the provided
Docker image/devcontainer (workspace mounted at `/workspaces/osnabotics_hack_ws`).

```bash
# inside the container, once:
vcs import --recursive src < dependencies.repos
rosdep install --from-paths src --ignore-src -y --skip-keys ament_python

# build and score (180 s sim, report /tmp/acorn_race_evaluation.json):
colcon build --packages-select acorn_racer_swarm
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
  racer_package:=acorn_racer_swarm
```

Iterate without restarting Gazebo by running the track and controller in two
terminals (`acorn_race_track.launch.py` and `ros2 launch acorn_racer_swarm
racer.launch.py`). Simulation settings live in
`src/acorn_maize_racer_gazebo/config/sim.yaml`; copy it and pass
`sim_config:=...` rather than editing it.

## Offline tests

`python3 test/test_core.py` (numpy + unittest only; 31 tests) checks mount
rotation, flat/sloped ground removal, obstacle detection on slopes, corridor
centring/steering, blocked-corridor stop, curved corridor steering, command and
outer-wheel bounds, left/right 4.5 m-radius hairpins, maize-row gap handling,
crossing-sheep clustering/dynamic release/timeout/false-alarm rejection, sheep
in a curve, rear-lidar reverse clearance capping/abort, front+rear static
deadlock spin escape with planner-gap cancellation, freer-side direction from
the full 15–180 deg sweep sectors (rear-sector 101–180 deg obstacles count),
hard-deadlock repeat-escape alternation, sheep-wait rb-streak reset,
orbit-path reverse reset/aborted-reverse escape accumulation,
early-path hold shortening, and both
in-place (3 s chord) and 2 m full-speed (6 s yaw sweep) orbit recovery, plus
the 3.0 m/s straight cap with curvature/free-sight reduction and outer-wheel bound.

## Batch evaluation

`tools/evaluate_submission.py` builds and runs headless configs, writing reports
under `/tmp/acorn_competition/<package>/`. Example:

```bash
python3 tools/evaluate_submission.py --package acorn_racer_swarm \
  --config src/acorn_racer_swarm/test/configs/practice.json
```

`test/configs/smoke_30s.json` / `smoke_100s.json` shorten the sim time with
`time_limit`; `hidden_matrix.json` covers hidden-range stress cases (lengths
600-1000 m, widths 0.8-1.8 m, curve densities 0.5-8, up to 180 deg hairpins,
terrain 0-5 m, 1-2 border rows, 1-3 sheep, 1-3 moving spectators).

`test/run_eval_resumable.py` wraps the batch tool for resumable dev loops: it
evaluates the config's runs one single-run config at a time via
`tools/evaluate_submission.py --skip-build`, each attempt in a fresh
`docker compose run --rm sim` container (unique `--name`, wall timeout,
`docker rm -f` cleanup on timeout) into its own `<report-dir>/run_<NN>/` dir,
with the FULL log of every attempt (success and failure) retained under
`<report-dir>/logs/run_<NN>_attempt_<A>_<timestamp>.log`. Container output is
watched live: an ODE crash (`ODE INTERNAL ERROR`) or Gazebo server death
(`[ERROR] [gz-1]: process has died`) fast-aborts the attempt (only its own
container force-removed, client stopped, status/reason `physics_crash`)
unless a valid report already exists (race-safe re-check); other "process has
died" lines (e.g. from `depth_image_converter.py`) do not count. Existing
valid reports are skipped - new nested `run_<NN>/run_1.json` or
legacy flat `run_<N>.json` from earlier `evaluate_submission.py` series (re-run
to resume after interruption); missing/invalid reports get up to 3 attempts,
and every failed attempt is appended to `<report-dir>/eval_attempts.jsonl`
(reason timeout/no_report/exit_code/physics_crash, exit code, elapsed, log
tail, log_path, status, parsed crash metadata: physics_crash, crash_elapsed_s
from the evaluator "first /cmd_vel received, timing started" line,
crash_wall_time, crash_progress_m from swarm `dist=NN.N` when present,
crash_score only from the evaluator "finished" line,
crash_after_maize_touch/crash_maize_touched). Exit 0 only when all runs have
valid reports. Workspace must be populated and built (`--skip-build` is
forced). Offline tests: `test/test_run_eval_resumable.py`.

```bash
python3 src/acorn_racer_swarm/test/run_eval_resumable.py \
  --package acorn_racer_swarm \
  --config src/acorn_racer_swarm/test/configs/dev_set.json \
  --report-dir src/acorn_racer_swarm/test/results/dev_set
```

## Validation matrix

`test/configs/final_validation.json` defines a 12-run matrix (9 base configs
plus repeats of narrow-30, hairpin-30 and full-hidden-180) shared before/after
comparisons; runs are sequential headless evaluations, never parallel. On
On the 481d556 baseline controller the 12 runs averaged 131.46 (base-9
115.30), worst 40.09, 6/12 penalized (50 total penalties), with 2 maize
touches, 8 other-object touches and 0 sheep touches. The stage-1
planner/wait/recovery candidate averaged 123.18 (base-9 104.09), worst 44.53,
0 penalties/contacts, but long rear-blocked holds; not adopted alone. The
final 3.0 m/s curvature-planner candidate averaged **151.50** (base-9 148.75),
worst **61.00**, 3/12 penalized (15 total), contacts 0 maize / 3 other / 0
sheep, adopting 3.0 m/s because it beat the baseline on mean, worst score,
penalties and contacts (stage-1 wall/speed-guard changes retained). Results
vary strongly run-to-run (full-hidden repeats 354/350 m vs baseline 124/416 m),
so conclusions use the full matrix, not single runs. Evidence reports are in
`test/results/final_validation_{before,after2,speed2}/`.

## Development dashboard

Dev-only tooling; never installed, imported or launched by the controller,
`launch/racer.launch.py`, the evaluator or the simulator.

`python3 src/acorn_racer_swarm/test/dashboard/build_dashboard.py` scans **all**
report directories under `test/results` (nested `run_NN/run_1.json`, legacy
flat `run_N.json`, every `eval_run.log` and `eval_attempts.jsonl`, plus the
legacy `results/logs` archive) and writes `test/dashboard/status.json`.
`test/dashboard/live_server.py` serves it at `http://127.0.0.1:8777/` and
rebuilds periodically. Features:

- Template and swarm are strictly separated; per-track tables show every
  repeat, mean score, penalties, standstill time, score delta to template,
  sheep contacts and physics-crash attempts side by side. Best-run and
  penalty aggregates are never combined across controllers.
- Dev set (`test/configs/dev_set.json`) and control set
  (`test/configs/control_set.json`) have progress counters and the controller
  commit per series; validation and ad-hoc series are shown separately.
- Baseline values (commit, max speed, test count, pinned template commit) are
  read live from git HEAD, `scripts/racer.py`, `scripts/core.py` and
  `test/test_core.py`; nothing is hardcoded.
- Failed attempts (timeout, no report, exit code, physics crash) are shown
  with reason, original legacy reason if reclassified, crash time/progress
  (when the log provides it) and full-log path; they are excluded from means.
  Legacy big-batch crashes in `eval_run.log` are included too. Old pre-runner
  attempts may lack a retained full log (shown explicitly).
- Template logs have no per-cycle `cmd=` telemetry, so standstill/trajectory is
  marked unavailable for template runs instead of invented.
- Report directories are never deleted; the two removed historical series
  (`final_validation_after`, `cand_*`) are noted as unavailable.
- Test knob: `live_server.py --stream on|off|auto` (or
  `ACORN_DASH_LIVE_STREAM=0|1`). A separate Edge headless screenshot loop is
  disabled with `ACORN_DASH_SCREENSHOT=0`.

Live spectator stream (optional, off during scored measurements):

1. Build the viewer image once:
   `docker build -f src/acorn_racer_swarm/test/dashboard/Dockerfile.gzlive2 -t osnabotics_hack_ws:lyrical-gzlive2 .`
2. Start `test/dashboard/live_gazebo.sh`, which watches for the **already
   running** evaluation container, copies the generated world SDF out and
   starts only a read-only Gazebo **GUI client** (`gz sim -g`) in a separate
   spectator container on the same DDS partition. It never starts a second
   simulation server, never changes the simulator/evaluator/template, never
   publishes robot topics and never touches the controller. The GUI-only
   `/gui/track` message is sent inside that spectator container solely to aim
   its camera at the robot.
3. `frame_writer.py` writes received GUI frames to `live/frames/latest.jpg`;
   `live_server.py` serves multipart MJPEG at `/stream.mjpg`. The overlay shows
   run/track/controller and idle state; the spectator re-attaches when the
   evaluation container changes to the next run. Because the runner creates a
   fresh container per attempt, the stream continues seamlessly across runs
   and shows a clear idle state when no evaluation container exists.
4. Run the perturbation test before using the stream in scored runs: the same
   config must be measured several times with the stream on and off in a
   measurement pause, comparing real-time factor, lidar rate/counts, points,
   wall time and hangs. If the stream measurably perturbs results, keep it off
   for scored runs; if harmless, template and swarm use the same setting and
   previously valid unstreamed runs remain valid.

## Rules compliance

- Uses only robot sensors/odometry/IMU; publishes only `/cmd_vel`.
- No ground truth: never reads Gazebo pose/state topics, Gazebo Transport,
  generated track files or evaluator reports at runtime.
- No hardcoded track geometry, waypoints or seeds.
- Runtime controller does no Gazebo topic publishing, teleporting, resetting,
  pushing or network access (dev-only dashboard spectator GUI is separate and
  not launched during scored runs).
- Dependencies declared in `package.xml`; all nodes started from
  `launch/racer.launch.py`.

## Submission

Hand in only the source folder `acorn_racer_swarm/` with no `build/`,
`install/`, `log/` or `.git/` directories. The package's `.gitignore` excludes
`__pycache__/` and `*.pyc`. Runtime needs only `config/`, `launch/`, `scripts/`,
`package.xml` and `CMakeLists.txt`; `test/` contains offline tests, sample run
configs and the optional development dashboard with the final curated run
reports/logs, lidar capture and screenshot evidence. Unused trial prototypes
and the raw 64-line captures have been removed; a single 32-line sensor capture
is retained for the dashboard's lidar panel. Python bytecode caches are
stripped before packaging.
