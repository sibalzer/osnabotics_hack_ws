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
4. **Heading scoring** - candidate headings from -90 deg to +90 deg in 2.5 deg
   steps are scored by the nearest corridor-blocking distance along each ray
   (robot corridor half-width 0.32 m), with penalties for side imbalance and
   deviation from the previous heading. Side bias steers toward the more open
   side and continuity damping suppresses oscillation. This tracks straights,
   curves and hairpins while staying centred in the drivable gap.
5. **Speed & steering** - speed is linearly reduced from `max_speed` when the
   chosen corridor clear distance falls below 3.5 m and is zero at 0.9 m.
   Steering is proportional to the chosen heading, low-pass filtered (alpha
   0.55), and obeys the skid-steer outer-wheel clamp.
6. **Crossing-sheep hold** - lidar-only clustering of low, dense, side-on
   objects confirms a crossing sheep; the robot stops for a latched minimum
   hold (9.5 s) so the body can finish walking through the lane, then resumes
   once the lane has stayed clear for 0.6 s. Candidate width is bounded above
   (1.35 m) to reject wall/foliage strips; a 15 s timeout with cooldown handles
   static look-alikes (hay/foliage) without permanent stalls.
7. **Blocked hold & reverse recovery** - if zero speed persists for 1.2 s in a
   blocked corridor, the robot first holds still for up to 9 s; a crossing
   sheep or moving obstacle clears and the hold cancels as soon as a forward
   gap opens. If still blocked, or if odometry shows the robot circling in
   place for 3.0 s while commanding motion, it backs straight for 1.4 s,
   resets heading memory and repeats reverse cycles promptly (0.5 s cooldown)
   until a gap opens in dead-end pockets and sharp apexes.
8. **Fallbacks** - empty/stale input stops the robot; the node withholds
   `/cmd_vel` until the first lidar clouds arrive and stops publishing motion
   if the lidar stream stalls for over ~0.8 s.

Production racer parameters (via `declare_parameter` defaults; all can be
overridden with `--ros-args -p name:=value`):

`max_speed=2.5`, `max_turn_rate=2.5`, `steering_gain=1.6`,
`steering_filter=0.55`, `side_weight=0.80`, `continuity_weight=0.50`,
`side_bias_deg=30.0`, `path_half_width=0.32`, `max_range=12.0`,
`max_heading_deg=90.0`, `heading_step_deg=2.5`, `stop_distance=0.90`,
`slow_distance=3.5`.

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

`python3 test/test_core.py` (numpy + unittest only; 15 tests) checks mount
rotation, flat/sloped ground removal, obstacle detection on slopes, corridor
centring/steering, blocked-corridor stop, curved corridor steering, command and
outer-wheel bounds, crossing-sheep clustering/latch/timeout, and in-place
orbit recovery.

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

## Development dashboard

`test/dashboard/live_server.py` serves a self-refreshing local dashboard
(`http://127.0.0.1:8777/`) assembled from saved test reports, Racer logs, raw
lidar captures and headless Edge screenshots. It is a host-side development
tool only and is never launched by the controller. See `test/dashboard/`.

## Rules compliance

- Uses only robot sensors/odometry/IMU; publishes only `/cmd_vel`.
- No ground truth: never reads Gazebo pose/state topics, Gazebo Transport,
  generated track files or evaluator reports at runtime.
- No hardcoded track geometry, waypoints or seeds.
- No Gazebo publishing, teleporting, resetting, pushing or network access.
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
