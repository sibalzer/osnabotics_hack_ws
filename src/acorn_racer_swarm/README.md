# acorn_racer_template

Reference starter package for the Osnabotics navigation hackathon. It contains
a very small, easy-to-read Python example that drives the ACORN robot through
the race track using forward-looking freespace from the 3D lidar.

See the workspace root `README.md` for the complete competition rules,
allowed interfaces, parameter ranges, scoring, and submission checklist.

## Use it as a team package

Copy this folder and rename the package:

```bash
cp -r src/acorn_racer_template src/acorn_racer_<team_name>
```

Update the package name in:

- `package.xml`
- `CMakeLists.txt` (or `setup.py`)
- `launch/racer.launch.py` (`package="acorn_racer_<team_name>"`)

Declare any dependencies you add in `package.xml`. Keep `launch/racer.launch.py`
as the standard entrypoint — the evaluation launch includes it when run with
`racer_package:=acorn_racer_<team_name>`. If you add Python modules or custom
resources, make sure they are installed in your `CMakeLists.txt`/`setup.py`.

### Sensor configuration

`config/sensors.yaml` configures the lidar and cameras for your team package.
The evaluation launch auto-discovers it from
`share/<racer_package>/config/sensors.yaml`.

- Lidar: choose `vertical_lines` from `8, 16, 32, 64, 128`; position is in
  metres relative to `base_footprint` with `z <= 0.50`; `rpy` is in radians and
  can be any orientation.
- Cameras: up to two RealSense D435 units (`left`/`right`), each independently
  enabled and **disabled by default** (`enabled: false`). Set `enabled: true`
  to load a camera; disabled cameras are not spawned in Gazebo. Position/rpy
  can be changed subject to the documented bounds.
- Sensor FOV, range, noise, resolution, type, and other robot properties are
  fixed and validated by the simulator.

See the workspace root `README.md` for the complete position bounds and rules.

Build and test locally:

```bash
colcon build --symlink-install --packages-select acorn_racer_<team_name>
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
  racer_package:=acorn_racer_<team_name>
```

## How the reference freespace example works

1. Subscribe to `/ouster/points`.
2. Rotate the tilted lidar points into the level robot frame, estimate the
   local ground plane from the lowest forward points so uphill/downhill
   terrain is not mistaken for obstacles, and ignore points near that ground
   plane.
3. Split the forward view into **left**, **center**, and **right** sectors and
   find the nearest obstacle in each sector. Also evaluate candidate headings
   with a corridor about as wide as the robot, ignoring foliage that overhangs
   beside a narrow track.
4. Publish `/cmd_vel`: stay centered between the side obstacles, slow down for
   an obstacle ahead, and make proportional heading corrections toward the
   most open corridor instead of alternating between hard left/right turns.

The whole controller is in `scripts/freespace_racer.py`.

The reference racer starts after `start_delay` (default 5 s) from
`config/sim.yaml`, timing starts on the first `/cmd_vel`, the default
simulated time limit is 180 seconds (`eval_time_limit`), and the JSON report
is written to `/tmp/acorn_race_evaluation.json` (`eval_report`). When the
report is written, the launch exits and shuts down the racer, ROS nodes, and
Gazebo.
