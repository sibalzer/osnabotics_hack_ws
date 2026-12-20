# Osnabotics Hack Workspace

ROS 2 workspace for the ACORN field-robot Gazebo race simulation and the
Osnabotics navigation hackathon.

This document is the complete competition handbook: setup, participant
package contract, rules, allowed interfaces, submission format, parameter
ranges, scoring, and organizer evaluation instructions.

The workspace is a thin meta-repository: package sources are pinned in
`dependencies.repos` and fetched by `vcstool`, while all build artifacts stay
out of git. Teams create their own package in `src/acorn_racer_<team_name>/`.

## Repository layout

| Path | Purpose |
|---|---|
| `src/acorn_maize_racer_gazebo/` | Race-track simulator, robot model, drive node, evaluator plugin, evaluation launch |
| `src/acorn_racer_template/` | Reference starter package; copy it to create a team package |
| `src/rmagine/`, `src/rmagine_gazebo_plugins/` | Lidar simulation dependencies |
| `tools/evaluate_submission.py` | Organizer helper: build a submitted package, run hidden configs, average scores |
| `submissions/` | Local staging directory for packages copied from USB (ignored by git) |

### Included package repositories

| Path in `src/` | Repository | Revision |
|---|---|---|
| `acorn_maize_racer_gazebo` | [`unklar/acorn_maize_racer_gazebo`](https://github.com/unklar/acorn_maize_racer_gazebo) | `2d39248` |
| `acorn_racer_template` | [`unklar/acorn_racer_template`](https://github.com/unklar/acorn_racer_template) | `4512a81` |
| `rmagine` | [`uos/rmagine`](https://github.com/uos/rmagine) | `6c90cb8` |
| `rmagine_gazebo_plugins` | [`unklar/rmagine_gazebo_plugins`](https://github.com/unklar/rmagine_gazebo_plugins) | `0722e2b` |

## Competition handbook

### Goal

Write an autonomous navigation stack that moves the ACORN robot as far as
possible along a hidden, procedurally generated race track in a fixed
simulated time limit. The robot drives through maize borders and a scenic
field using onboard sensors; participants write their own package starting
from `acorn_racer_template`.

### Team package contract

1. Copy the reference template to a new package:

   ```bash
   cp -r src/acorn_racer_template src/acorn_racer_<team_name>
   ```

2. Rename the package everywhere from `acorn_racer_template` to
   `acorn_racer_<team_name>`:
   - folder name: `src/acorn_racer_<team_name>/`
   - `package.xml`: `<name>acorn_racer_<team_name></name>`
   - `CMakeLists.txt` or `setup.py`: package/project name
   - `launch/racer.launch.py`: `package="acorn_racer_<team_name>"`

3. Keep the standard entrypoint `launch/racer.launch.py`. It may start one or
   more nodes, include parameters, and use Python or C++ internally.

4. Optionally edit `config/sensors.yaml` to choose your lidar/camera setup
   (see [Configurable robot sensors](#configurable-robot-sensors)).

5. Declare every dependency in `package.xml` (ROS packages and rosdep keys) so
   organizers can install them with `rosdep` in the evaluation environment.

6. Build the package in the workspace:

   ```bash
   colcon build --packages-select acorn_racer_<team_name>
   source install/setup.bash
   ```

7. Submit the package source directory only (valid `package.xml`, build files,
   launch file, source code, resources). Do not submit `build/`, `install/`,
   `log/`, `.git/`, caches, or generated files. USB delivery is used by the
   organizers.

### Run a local practice evaluation

Once the workspace is built:

```bash
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
  racer_package:=acorn_racer_<team_name>
```

All simulation parameters live in
`src/acorn_maize_racer_gazebo/config/sim.yaml` (track, terrain, border,
scenery, lidar/camera settings, drive limits, evaluator settings, GUI/RViz
flags). Launch arguments are intentionally minimal:

| Argument | Default | Description |
|---|---|---|
| `racer_package` | `acorn_racer_template` | Package containing `launch/racer.launch.py` |
| `sim_config` | package `config/sim.yaml` | Simulation parameter YAML config |
| `sensor_config` | auto-detected | Optional team sensor YAML override |

The evaluator starts timing on the first `/cmd_vel` message, writes the JSON
report when the run ends, and then the launch shuts down the racer, ROS nodes,
and Gazebo automatically. Settings such as `start_delay`, `eval_time_limit`,
`eval_report`, `gui`, and `rviz` are in `sim.yaml`.

For headless practice or custom settings, copy and edit the config, then pass
it explicitly:

```bash
cp src/acorn_maize_racer_gazebo/config/sim.yaml ~/sim.yaml
# edit ~/sim.yaml, e.g. set gui: false and rviz: false
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py \
  sim_config:=$HOME/sim.yaml
```

For development you can also launch the simulator and your node separately:

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
# in another terminal
ros2 launch acorn_racer_template racer.launch.py
```

### Allowed robot interfaces

Participants may use normal robot ROS interfaces:

- `/cmd_vel` (`geometry_msgs/msg/Twist`) to command the robot
- `/odom`, `/tf`, `/tf_static`, `/joint_states`
- `/ouster/points`, `/ouster/scan`, `/ouster/imu`
- `/imu/data`
- camera topic streams under `/camera/`
- `/clock`, standard ROS 2 libraries, and simulator-independent algorithm code

Robot maximum linear speed is fixed at **3.0 m/s** (the drive node clamps
`/cmd_vel.linear.x` to `[-3.0, 3.0]`).

### Configurable robot sensors

Each team package may provide `config/sensors.yaml`. The evaluation launch
auto-detects `share/<racer_package>/config/sensors.yaml`; if the file is
missing, the default robot sensor setup is used. RealSense cameras are
**disabled by default**; set `enabled: true` for a camera to load it. Disabled
cameras are completely omitted from the generated robot and Gazebo sensors.
For local development an explicit `sensor_config:=/path/to/sensors.yaml`
override is also supported.

Example:

```yaml
lidar:
  vertical_lines: 32          # allowed: 8, 16, 32, 64, 128
  position:                   # metres, relative to base_footprint
    x: 0.04
    y: 0.0
    z: 0.49                   # z max 0.50 m
  rpy:                        # radians, any finite orientation
    roll: 0.0
    pitch: 0.349066
    yaw: 0.0

cameras:
  left:
    enabled: false            # default; set true to load camera
    position:
      x: 0.0
      y: 0.20
      z: 0.386
    rpy:
      roll: 0.0
      pitch: 0.6
      yaw: 1.570796
  right:
    enabled: false            # default; set true to load camera
    position:
      x: 0.0
      y: -0.20
      z: 0.381
    rpy:
      roll: 0.0
      pitch: 0.6
      yaw: -1.570796
```

Limits and validation:

| Sensor | Allowed configuration |
|---|---|
| Lidar scan lines | `8`, `16`, `32`, `64`, or `128` vertical lines |
| Lidar position | `x ∈ [-0.39, 0.39]`, `y ∈ [-0.30, 0.30]`, `z ∈ [0.05, 0.50]` m relative to `base_footprint` |
| Lidar orientation | Any finite `roll`, `pitch`, `yaw` in radians |
| Cameras | Up to two RealSense D435 units, IDs `left` and `right`, each independently enabled; **disabled by default** |
| Camera position | `x ∈ [-0.39, 0.39]`, `y ∈ [-0.30, 0.30]`, `z ∈ [0.05, 0.50]` m relative to `base_footprint` |
| Camera orientation | Any finite `roll`, `pitch`, `yaw` in radians |

The following remain fixed to keep evaluation fair: lidar type, horizontal
resolution/FOV, vertical FOV, range, noise; camera type/FOV/resolution/range/
noise; robot drive/physics. Invalid configs (unsupported line counts,
out-of-bounds positions, unknown keys, extra cameras) fail launch with a clear
validation error. The effective config path is logged and included in the
evaluation report. Omitting `position` or `rpy` fields keeps the stock defaults.

### Forbidden actions and fairness rules

The following are not allowed during evaluation and can result in a
disqualified/zero run at organizer discretion:

- Reading ground-truth robot/world state, including Gazebo pose/state topics,
  `/world/*/pose*`, `/model/acorn/pose*`, Gazebo Transport, or introspection
  APIs.
- Reading generated hidden metadata or evaluator files: `track_layout.json`,
  `track_centerline.txt`, `race_objects.txt`, `border_plants.txt`,
  `manifest.json`, evaluation reports, or cache files.
- Modifying the simulator, evaluator, drive node, bridge config, URDF/world
  generator, launch files, or any package outside `acorn_racer_<team_name>`.
  Sensor changes must be expressed only through the validated
  `config/sensors.yaml` interface.
- Publishing directly to Gazebo topics or wheel `JointController` topics.
- Spawning, teleporting, resetting, or applying forces to the robot/world.
- Writing to evaluator reports/state or altering another process's files.
- Network access or external data at evaluation time.
- Hardcoding track geometry, centerline points, waypoints, or hidden seeds.

All navigation logic must live in the team package and respond to the
simulated sensors and normal ROS interfaces.

### Official evaluation procedure

- **3 runs per team**, one per hidden seed.
- Hidden seeds and hidden track/scenery parameters are selected by the
  organizers within the published ranges below.
- Fixed for every team and run:
  - robot model and drive calibration (`wheel_radius`, `axis_length`,
    `turning_adaptation`, drive node)
  - physics step, lidar backend (`embree`), and fixed sensor properties
    (sensor types, FOV, resolution, range, noise)
  - maximum linear speed: `3.0 m/s`
  - startup delay before racer launch: `5.0 s`
  - simulated time limit: `180 s`, starting on the first `/cmd_vel`
  - scoring formula and evaluator behavior
- Team-specific lidar/camera setup is allowed only through validated
  `config/sensors.yaml`.
- If no `/cmd_vel` is received after the racer starts, the organizers may end
  the run; it scores `0`.
- After each report is written the evaluation launch shuts down all nodes and
  Gazebo automatically.
- Final score is the **average of the 3 run scores**.

### Hidden parameter ranges

| Parameter | Practice/default | Hidden evaluation range |
|---|---:|---:|
| `track_length` | `500.0` m | `600–1000` m |
| `track_width` | `1.0` m | `0.8–1.8` m |
| `track_curve_amplitude` | `90.0` m | `15–90` m |
| `track_curve_harmonics` | `4` | `2–5` |
| `terrain_amplitude` | `5.0` m | `0–5` m |
| `terrain_wavelength` | `70.0` m | `50–100` m |
| `terrain_roughness` | `3` | `2–3` |
| `terrain_resolution` | `2.0` m | `1.0–2.5` m |
| `border_rows` | `2` | `1–2` |
| `border_spacing` | `1.0` m | `0.8–1.25` m |
| `border_offset` | `1.15` m | `1.0–1.4` m |
| `border_height_min/max` | `1.3 / 2.0` m | `1.2–2.2` m |
| `num_hay_bales` | `32` | `20–40` |
| `num_trees` | `45` | `30–60` |
| `num_bushes` | `50` | `30–70` |
| `num_rocks` | `25` | `15–35` |
| `num_spectators` | `16` | `10–24` |
| `num_dynamic_spectators` | `2` | `1–3` |

The track generator internally caps effective curve amplitude relative to
track length. Hidden values are not published in the workspace.

### Dynamic obstacles (planned rule — not yet implemented)

Official runs may include dynamic obstacles that temporarily block part of the
track. Each blockage lasts up to **5 seconds**. Teams must handle temporary
obstructions (for example by waiting or driving around them) and must not
assume an always-static, unobstructed track. The exact obstacle placement,
timing, and implementation are hidden evaluation settings and will be added to
the simulator/evaluator later.

### Scoring

The evaluator uses absolute progress in meters — no normalization by track
length. Finish/time bonuses are not used.

Per run:

```text
penalty = 1 * (maize_touched - maize_damaged)
        + 5 * maize_damaged
        + 5 * other_objects_touched

run_score = max(0, progress_m - penalty)
```

- `maize_touched`: plants whose stems were touched. Leaf-only visual contact
  does not count.
- `maize_damaged`: touched plants whose stems are flattened/broken over.
- `other_objects_touched`: unique named non-maize objects touched (hay bales,
  gantries, flags, spectators, trees, bushes, rocks, grass, etc.), counted once
  per object.
- Scores are floored at `0`; negative scores are not possible.
- Final score:

  ```text
  final_score = (run_score_1 + run_score_2 + run_score_3) / 3
  ```

- Equal scores share the same rank; there are no tie-breakers.

The evaluator writes a JSON report containing `progress_m`, `score`,
`penalty`, `elapsed_time`, `time_limit`, `track_length`, `maize_touched`,
`maize_damaged`, `undamaged_maize_touches`, `other_objects_touched`, lists of
touched/damaged names, `sensor_config`, `finished`, and `end_reason`.

### Submission format (USB)

Submit only the source package directory `acorn_racer_<team_name>/`:

- Folder and package names match: `acorn_racer_<team_name>`
- Valid `package.xml` declaring all dependencies
- Source builds with `colcon build`
- `launch/racer.launch.py` starts the navigation stack
- If used, `config/sensors.yaml` is valid and installed into
  `share/<package>/config/`
- No `build/`, `install/`, `log/`, `.git/`, caches, or generated files
- Works headless with `gui: false` and `rviz: false` in the simulation config
- All navigation logic contained in the package; no forbidden ground-truth,
  metadata, or simulator access

### Organizer evaluation helper

`tools/evaluate_submission.py` builds a submitted package, runs a hidden JSON
configuration containing the three official runs, reads each evaluator report,
and computes the average score. The hidden run file is kept outside the public
workspace, for example:

```json
{
  "runs": [
    {
      "seed": 101,
      "track_length": 700,
      "track_width": 1.0,
      "track_curve_amplitude": 60,
      "terrain_amplitude": 3.0,
      "terrain_wavelength": 70,
      "border_rows": 2,
      "border_spacing": 1.0,
      "num_hay_bales": 32
    },
    {
      "seed": 202,
      "track_length": 850,
      "track_width": 1.2,
      "terrain_amplitude": 5.0
    },
    {
      "seed": 303,
      "track_length": 1000,
      "track_width": 1.4,
      "terrain_amplitude": 4.0
    }
  ]
}
```

Run from a shell with ROS 2 sourced:

```bash
python3 tools/evaluate_submission.py \
  --package acorn_racer_<team_name> \
  --config /path/to/hidden_runs.json \
  --report-dir /tmp/acorn_competition/<team_name>
```

The helper builds the package unless `--skip-build` is passed, runs each
configuration with `gui` and `rviz` disabled, prints each run score and the
final average, and writes `summary.json` in the report directory (or `--output`).

## Requirements

- Ubuntu 26.04 (Resolute) with ROS 2 Lyrical and Gazebo Sim 10, Ubuntu 24.04
  (Noble) with ROS 2 Jazzy and Gazebo Sim 8, or Ubuntu 22.04 (Jammy) with
  ROS 2 Humble and Gazebo Sim 6/Fortress (see the Ubuntu installation section
  below)
- RViz2 and the matching ROS 2 Gazebo packages
- **No NVIDIA GPU or other dedicated GPU is required**: the default lidar
  backend is CPU-only Embree, and Gazebo/RViz use OpenGL/EGL (Mesa software
  rendering is sufficient). An NVIDIA/AMD/Intel GPU is optional for faster
  graphics or optional GPU lidar backends.
- X11 display for the Gazebo GUI and RViz (XWayland works)
- Docker Engine with the Compose plugin for the Docker workflow (no
  GPU-specific container runtime or toolkit is required; see the Docker
  installation section below)

Compatibility notes:

- `acorn_maize_racer_gazebo` also builds and runs on ROS 2 Jazzy (Gazebo Sim 8)
  and ROS 2 Humble (Gazebo Sim 6/Fortress). The launch and SDF helpers
  automatically select `gz` or `ign`, and both Gazebo GUI and RViz2 were
  validated with GUI launches on Humble, Jazzy, and Lyrical.

## Installation

There are two supported ways to install the workspace: natively on Ubuntu or
inside the provided Docker container. Choose one.

### Ubuntu (native)

Choose the subsection matching your Ubuntu release. Each subsection installs
the matching ROS 2 distribution, Gazebo Sim, RViz2, and the system
build/runtime dependencies. Then follow
[Workspace setup (all Ubuntu versions)](#workspace-setup-all-ubuntu-versions)
to clone, import, build, and launch the workspace.

**Already have the matching ROS 2 distribution and Gazebo packages installed?**
Skip the ROS 2 installation step in your subsection (marked optional) and only
run the system dependency installation step, then continue to workspace setup.

| Ubuntu release | ROS 2 distribution | Gazebo Sim | Gazebo CLI |
|---|---|---|---|
| 26.04 (Resolute) | Lyrical | 10 | `gz` |
| 24.04 (Noble) | Jazzy | 8 | `gz` |
| 22.04 (Jammy) | Humble | 6 (Fortress) | `ign` |

All releases require a working X11 display for the Gazebo GUI and RViz2.

#### Ubuntu 26.04 (Resolute) — ROS 2 Lyrical / Gazebo Sim 10

This matches the provided Docker image and is the primary workspace target.

1. **Optional — only if ROS 2 Lyrical is not already installed:** install ROS 2
   Lyrical and the required ROS/Gazebo/RViz packages:

```bash
sudo apt update
sudo apt install -y curl gnupg2 lsb-release ca-certificates

# ROS 2 apt repository (Ubuntu 26.04 "resolute")
sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu resolute main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt update

sudo apt install -y \
  ros-lyrical-ros-base \
  ros-lyrical-ros-gz-sim \
  ros-lyrical-ros-gz-bridge \
  ros-lyrical-rviz2 \
  ros-lyrical-robot-state-publisher \
  ros-lyrical-xacro \
  ros-lyrical-tf2 \
  ros-lyrical-tf2-ros \
  ros-lyrical-tf2-msgs \
  ros-lyrical-tf2-geometry-msgs \
  ros-lyrical-nav-msgs \
  ros-lyrical-sensor-msgs-py \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

2. Install the system build and runtime dependencies (required even if ROS 2
   is already installed):

```bash
sudo apt install -y \
  build-essential cmake git curl pkg-config patchelf \
  python3 python3-pip python3-numpy python3-yaml \
  libassimp-dev libyaml-cpp-dev libomp-dev libtbb-dev \
  libeigen3-dev libjsoncpp-dev libboost-all-dev \
  libgl1-mesa-dri libegl1 libgles2 libglu1-mesa mesa-utils \
  libvulkan-dev vulkan-tools vulkan-validationlayers \
  glslang-tools spirv-tools \
  libx11-6 libxext6 libxrender1 libxcb-xinerama0 \
  libxkbcommon-x11-0 libqt5x11extras5 libnss3 libasound2t64 \
  libglfw3-dev xauth x11-apps x11-utils
```

`libassimp-dev`, `libomp-dev`, `libtbb-dev`, and `libboost-all-dev` are needed
to build `rmagine`; `libgl1-mesa-dri`, `libegl1`, `libgles2`, Mesa utilities,
and the X11/Qt packages are needed for Gazebo GUI and RViz2. The Vulkan
packages are optional for GPU lidar backends; CPU Embree needs no GPU.

#### Ubuntu 24.04 (Noble) — ROS 2 Jazzy / Gazebo Sim 8

1. **Optional — only if ROS 2 Jazzy is not already installed:** install ROS 2
   Jazzy and the required ROS/Gazebo/RViz packages:

```bash
sudo apt update
sudo apt install -y curl gnupg2 lsb-release ca-certificates

# ROS 2 apt repository (Ubuntu 24.04 "noble")
sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt update

sudo apt install -y \
  ros-jazzy-ros-base \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-rviz2 \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro \
  ros-jazzy-tf2 \
  ros-jazzy-tf2-ros \
  ros-jazzy-tf2-msgs \
  ros-jazzy-tf2-geometry-msgs \
  ros-jazzy-nav-msgs \
  ros-jazzy-sensor-msgs-py \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

2. Install the system build and runtime dependencies (required even if ROS 2
   is already installed):

```bash
sudo apt install -y \
  build-essential cmake git curl pkg-config patchelf \
  python3 python3-pip python3-numpy python3-yaml \
  libassimp-dev libyaml-cpp-dev libomp-dev libtbb-dev \
  libeigen3-dev libjsoncpp-dev libboost-all-dev \
  libgl1-mesa-dri libegl1 libgles2 libglu1-mesa mesa-utils \
  libvulkan-dev vulkan-tools vulkan-validationlayers \
  glslang-tools spirv-tools \
  libx11-6 libxext6 libxrender1 libxcb-xinerama0 \
  libxkbcommon-x11-0 libqt5x11extras5 libnss3 libasound2t64 \
  libglfw3-dev xauth x11-apps x11-utils
```

Gazebo Sim 8 uses the `gz` CLI (`gz sim`, `gz service`, `gz sdf`). The
simulation launch and SDF helper select the Gazebo generation automatically.

#### Ubuntu 22.04 (Jammy) — ROS 2 Humble / Gazebo Sim 6 (Fortress)

1. **Optional — only if ROS 2 Humble is not already installed:** install ROS 2
   Humble and the required ROS/Gazebo/RViz packages:

```bash
sudo apt update
sudo apt install -y curl gnupg2 lsb-release ca-certificates

# ROS 2 apt repository (Ubuntu 22.04 "jammy")
sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt update

sudo apt install -y \
  ros-humble-ros-base \
  ros-humble-ros-gz-sim \
  ros-humble-ros-gz-bridge \
  ros-humble-rviz2 \
  ros-humble-robot-state-publisher \
  ros-humble-xacro \
  ros-humble-tf2 \
  ros-humble-tf2-ros \
  ros-humble-tf2-msgs \
  ros-humble-tf2-geometry-msgs \
  ros-humble-nav-msgs \
  ros-humble-sensor-msgs-py \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

2. Install the system build and runtime dependencies (required even if ROS 2
   is already installed):

```bash
sudo apt install -y \
  build-essential cmake git curl pkg-config patchelf \
  python3 python3-pip python3-numpy python3-yaml \
  libassimp-dev libyaml-cpp-dev libomp-dev libtbb-dev \
  libeigen3-dev libjsoncpp-dev libboost-all-dev \
  libgl1-mesa-dri libegl1 libgles2 libglu1-mesa mesa-utils \
  libvulkan-dev vulkan-tools vulkan-validationlayers \
  glslang-tools spirv-tools \
  libx11-6 libxext6 libxrender1 libxcb-xinerama0 \
  libxkbcommon-x11-0 libqt5x11extras5 libnss3 libasound2 \
  libglfw3-dev xauth x11-apps x11-utils
```

Note that Ubuntu 22.04 provides `libasound2` rather than `libasound2t64`.
Gazebo Sim 6 (Fortress) uses the `ign` CLI (`ign gazebo`, `ign service`,
`ign sdf`). The simulation launch and SDF helper detect this automatically.

#### Workspace setup (all Ubuntu versions)

After completing the subsection for your Ubuntu release, clone the workspace,
import the pinned repositories, install any remaining package dependencies,
build, and source it.

1. Clone the workspace:

```bash
git clone git@github.com:unklar/osnabotics_hack_ws.git
cd osnabotics_hack_ws
```

2. Source ROS 2, import the pinned dependencies, and install remaining
   dependencies with rosdep. Use the commands for your Ubuntu release:

```bash
sudo apt update && sudo apt upgrade -y
```

**Ubuntu 26.04 (ROS 2 Lyrical):**

```bash
source /opt/ros/lyrical/setup.bash

# Fetch the repositories pinned in dependencies.repos into src/
vcs import --skip-existing --recursive src < dependencies.repos

# Initialize/update rosdep (init can be skipped if already done)
sudo rosdep init || true
rosdep update

# Install any remaining ROS/system dependencies declared by the packages
rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro lyrical \
  --skip-keys ament_python \
  -y
```

**Ubuntu 24.04 (ROS 2 Jazzy):**

```bash
source /opt/ros/jazzy/setup.bash

vcs import --skip-existing --recursive src < dependencies.repos

sudo rosdep init || true
rosdep update

rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro jazzy \
  --skip-keys ament_python \
  -y
```

**Ubuntu 22.04 (ROS 2 Humble):**

```bash
source /opt/ros/humble/setup.bash

vcs import --skip-existing --recursive src < dependencies.repos

sudo rosdep init || true
rosdep update

rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro humble \
  --skip-keys ament_python \
  -y
```

3. Build and source the workspace:

```bash
colcon build
source install/setup.bash
```

`vcs import --skip-existing` leaves existing local checkouts intact.

4. Launch the simulation:

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

### Docker

The provided Docker image contains the complete development environment: ROS 2
Lyrical, Gazebo Sim 10, RViz2, Embree, Mesa/OpenGL, optional Vulkan libraries,
X11 utilities, and the workspace build and runtime dependencies. The source
workspace is bind-mounted into the container, so you only need Docker and an
X11 display on the host. No dedicated GPU, NVIDIA driver, or GPU container
runtime is required; Mesa software rendering and the CPU Embree lidar backend
work out of the box.

GPU acceleration (NVIDIA/AMD/Intel) is optional. If you want hardware
rendering, configure Docker GPU passthrough separately using your distribution
and GPU vendor instructions; it is not needed for the default setup.

1. Install the host prerequisites.

   Docker Engine and the Compose plugin (the package names can vary slightly
   by Ubuntu release):

   ```bash
   sudo apt update
   sudo apt install -y docker.io docker-compose-v2 x11-xserver-utils
   sudo usermod -aG docker "$USER"   # log out/in, or use sudo docker below
   ```

   You also need an X11 display; `x11-xserver-utils` provides `xhost`.

2. Clone the workspace:

```bash
git clone git@github.com:unklar/osnabotics_hack_ws.git
cd osnabotics_hack_ws
```

3. Allow the container to use the host X11 display, build the image, and
   start an interactive container:

```bash
xhost +local:docker

docker compose build
docker compose run --rm sim
```

If your host UID/GID are not `1000`, build with matching values:

```bash
USER_UID=$(id -u) USER_GID=$(id -g) docker compose build
```

4. Inside the container, import the pinned repositories, install any
   remaining ROS package dependencies, build, and launch (the image already
   has ROS 2, Gazebo, RViz2, and all system libraries):

```bash
vcs import --skip-existing --recursive src < dependencies.repos
sudo rosdep init || true
rosdep update
rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro lyrical \
  --skip-keys ament_python \
  -y

colcon build
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

5. After closing the container, restore X11 access control:

```bash
xhost -local:docker
```

#### VS Code dev container

Open the repository in VS Code and select **Reopen in Container**. The
`.devcontainer` configuration uses the same root `Dockerfile`, mounts the
workspace, and automatically imports the pinned repositories with
`vcs import` and installs their `rosdep` dependencies after creation. Build
from the integrated terminal with the `colcon build` command shown above.

## Build details

The workspace packages link against exported CMake targets, so the standard
`colcon build` command works on ROS 2 Humble, Jazzy, and Lyrical without extra
CMake flags.

To rebuild only one package after editing it, use e.g.:

```bash
colcon build --packages-select acorn_maize_racer_gazebo
```

## Running

Source the workspace first:

```bash
source install/setup.bash
```

Default race-track simulation (GUI + RViz):

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

Headless:

```bash
cp src/acorn_maize_racer_gazebo/config/sim.yaml ~/sim_headless.yaml
# In ~/sim_headless.yaml set gui: false and rviz: false
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py \
  sim_config:=$HOME/sim_headless.yaml
```

See `src/acorn_maize_racer_gazebo/config/sim.yaml` and
`src/acorn_maize_racer_gazebo/README.md` for all parameters and defaults.

To run the reference template in a second terminal:

```bash
source install/setup.bash
ros2 launch acorn_racer_template racer.launch.py
```

To run a full evaluated race for a team package (simulation + team racer after
the 5 s startup delay):

```bash
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
  racer_package:=acorn_racer_<team_name>
```

The evaluator starts timing on the first `/cmd_vel` message. The time limit
(`eval_time_limit`), report path (`eval_report`), start delay (`start_delay`),
and all other simulation settings are in
`src/acorn_maize_racer_gazebo/config/sim.yaml`. Once the report is written, the
launch shuts down the racer, ROS nodes, and Gazebo automatically. See the
competition handbook above and `src/acorn_maize_racer_gazebo/README.md` for
report details.

For finer terrain or higher sensor fidelity, copy and edit `sim.yaml` (for
example set `physics_step: 0.002`, `terrain_resolution: 1.0`,
`camera_rate: 30`, `camera_scale: 1.0`, `lidar_map_rate: 20`,
`rviz_profile: full`) and launch with `sim_config:=$HOME/sim.yaml`.

## Diagnostics

Useful commands to check the OpenGL, ROS, and Gazebo setup:

```bash
glxinfo -B                  # OpenGL renderer/version
LIBGL_ALWAYS_SOFTWARE=1 glxinfo -B  # verify Mesa software rendering fallback
vulkaninfo --summary        # optional, if Vulkan is installed

# Source the setup script matching your Ubuntu release:
source /opt/ros/lyrical/setup.bash   # Ubuntu 26.04 / Lyrical
# source /opt/ros/jazzy/setup.bash   # Ubuntu 24.04 / Jazzy
# source /opt/ros/humble/setup.bash  # Ubuntu 22.04 / Humble

source install/setup.bash
ros2 pkg prefix ros_gz_sim
gz sim --versions           # Lyrical/Jazzy; on Humble use: ign gazebo --versions
```

`glxinfo -B` verifies the X11/OpenGL context used by Gazebo GUI and RViz2, and
`gz sim --versions` (or `ign gazebo --versions` on Humble) checks the Gazebo
Sim version. If you have an NVIDIA GPU and driver installed, `nvidia-smi` is
still useful, but it is not required for the workspace.

Quick GUI check using an empty world:

```bash
# Terminal 1 — Lyrical/Jazzy:
gz sim
# Terminal 1 — Humble:
# ign gazebo

# Terminal 2:
rviz2
```

## Repository policy

- `src/` is intentionally ignored by git; it is populated from
  `dependencies.repos`. Team packages are copied under `src/` as well and are
  not committed to this meta-repository.
- `submissions/` is ignored by git except `.gitkeep`; use it as local staging
  for packages copied from USB.
- `tools/evaluate_submission.py` is tracked by this repository for organizers.
- `build/`, `install/`, and `log/` are ignored.
- The package repositories are independent; update their pins in
  `dependencies.repos` when a specific commit should be rolled out.
- For an existing checkout, `vcs import --skip-existing` preserves local
  changes rather than overwriting them.
- The root `README.md` is the authoritative source for competition rules,
  scoring, allowed interfaces, parameter ranges, and submission instructions.
