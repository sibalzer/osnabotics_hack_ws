# Osnabotics Hackathon: ACORN Maize Racer

## Your goal

The ACORN field robot stands at the start of a race track between rows of
maize. Your team writes a ROS 2 controller that gets it towards the end of the
track:

- **Read the sensors:** lidar, IMU, odometry and, if you enable them,
  cameras.
- **Publish velocity commands** on `/cmd_vel` (`geometry_msgs/Twist`): forward
  speed in `linear.x`, turn rate in `angular.z`. This is the only way to move
  the robot.
- **Get as far along the track as possible in 180 s** of simulated time.
  Every metre counts, whether or not you reach the end.
- **Avoid collisions:** touching maize plants or other objects costs points.
- **Watch out for sheep:** a sheep can walk out of the maize onto the track
  right in front of the robot. Stop or drive around it.

The scored tracks are generated randomly and kept hidden. Your controller must
therefore steer by what it senses, not follow a memorised route. You hand in
one ROS 2 package; see [Scoring](#scoring) and [Submission](#submission-usb-stick).

## Setup

You need ROS 2 **Jazzy**, **Lyrical** or **Humble** with Gazebo. No dedicated
GPU is needed.

### 1. Install ROS 2

| Ubuntu | ROS 2 |
|---|---|
| 24.04 | [Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) |
| 26.04 | [Lyrical](https://docs.ros.org/en/lyrical/Get-Started/Installation/Ubuntu-Install-Debs.html) |
| 22.04 | [Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) |

Install the `desktop` variant and `ros-dev-tools` by following the linked
guide, then load ROS in your shell (replace `jazzy` with your version):

```bash
source /opt/ros/jazzy/setup.bash
```

Step 2 installs Gazebo and the other dependencies with `rosdep`.

**Other operating systems:** [ros_sandboxes](https://github.com/amock/ros_sandboxes)
runs ROS 2 in a [distrobox](https://distrobox.it) container that works like a
native install. Follow its README to create and enter a box, then continue
with step 2 inside the box.

### 2. Build the workspace

```bash
git clone https://github.com/unklar/osnabotics_hack_ws.git
cd osnabotics_hack_ws
vcs import --recursive src < dependencies.repos
sudo apt update
sudo rosdep init || true   # only needed once per machine
rosdep update
rosdep install --from-paths src --ignore-src -y --skip-keys ament_python
colcon build
source install/setup.bash
```

### 3. Check that it runs

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py
```

Gazebo and RViz open, and after 5 s the example controller
(`acorn_racer_template`) starts driving. When the run ends, the score is
written to `/tmp/acorn_race_evaluation.json` and everything shuts down.

## Your package

1. Copy the template and rename it:

   ```bash
   cp -r src/acorn_racer_template src/acorn_racer_<team_name>
   ```

   Replace `acorn_racer_template` with `acorn_racer_<team_name>` in
   `package.xml`, `CMakeLists.txt` and `launch/racer.launch.py`.

2. Write your controller. The example in `scripts/freespace_racer.py` is a
   simple lidar-based starting point. You may use Python or C++ and start any
   number of nodes, as long as `launch/racer.launch.py` launches them.

3. Declare every dependency in `package.xml` so the organizers can install it
   with `rosdep`.

4. Build and run a scored race:

   ```bash
   colcon build --packages-select acorn_racer_<team_name>
   source install/setup.bash
   ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
     racer_package:=acorn_racer_<team_name>
   ```

   To restart your controller without restarting the simulator, launch the
   two parts in separate terminals:

   ```bash
   ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
   ros2 launch acorn_racer_<team_name> racer.launch.py
   ```

Simulation settings (track seed, curves, sheep, GUI/RViz on or off, time
limit, …) are in `src/acorn_maize_racer_gazebo/config/sim.yaml`. To change
them, copy the file and pass the copy with `sim_config:=/path/to/sim.yaml`.
Try several seeds and track parameters: the scored runs use tracks you have
not seen.

## Robot interface

| Topic | Type | Use |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | Your command output. `linear.x` is clamped to ±3.0 m/s |
| `/ouster/points` | `sensor_msgs/PointCloud2` | 3D lidar |
| `/ouster/scan`, `/ouster/imu` | `LaserScan`, `Imu` | Lidar scan and lidar IMU |
| `/imu/data` | `sensor_msgs/Imu` | Robot IMU |
| `/odom`, `/tf`, `/tf_static`, `/joint_states` | | Wheel odometry and transforms |
| `/camera/...` | | RealSense D435 cameras, if enabled |

### Sensor configuration

You can configure the sensors in `config/sensors.yaml` in your package:

```yaml
lidar:
  vertical_lines: 32        # 8, 16, 32, 64 or 128
  position: {x: 0.04, y: 0.0, z: 0.49}            # metres, relative to base_footprint
  rpy: {roll: 0.0, pitch: 0.349066, yaw: 0.0}     # radians, any orientation

cameras:
  left:
    enabled: false          # cameras are off by default
    position: {x: 0.0, y: 0.20, z: 0.386}
    rpy: {roll: 0.0, pitch: 0.6, yaw: 1.570796}
  right:
    enabled: false
    position: {x: 0.0, y: -0.20, z: 0.381}
    rpy: {roll: 0.0, pitch: 0.6, yaw: -1.570796}
```

Positions must stay within `x ∈ [-0.39, 0.39]`, `y ∈ [-0.30, 0.30]` and
`z ∈ [0.05, 0.50]` m. Everything else (sensor type, field of view, range,
noise, robot physics) is fixed. An invalid file stops the launch with an
error.

## Scoring

Each team gets **3 runs** on hidden tracks. Each run lasts 180 s of simulated
time, starting with your first `/cmd_vel` message.

```text
run_score   = max(0, progress_m - penalty)
penalty     = 1 × maize plants touched (stem)
            + 5 × maize plants knocked over
            + 5 × other objects touched (hay bales, trees, rocks, spectators, …)
            + 25 × sheep touched
final_score = average of the 3 run scores
```

`progress_m` is the distance travelled along the track, in metres. It only
grows while the robot is on the track between the maize rows: taking a
shortcut across the field to a later part of the track does not count. There
is no bonus for finishing, and equal scores share a rank.

The hidden tracks are within these ranges:

| Parameter | Practice default | Hidden runs |
|---|---:|---:|
| Track length | 500 m | 600–1000 m |
| Track width | 1.0 m | 0.8–1.8 m |
| Curves per 100 m | 4 | 0.5–8 |
| Turn angle of one curve | 30–120° | 10–180° (180° = hairpin) |
| Curve radius | 6–20 m | 4.5–60 m |
| Terrain height variation | 5 m | 0–5 m |
| Maize border rows | 2 | 1–2 |
| Sheep crossing the track | 1 | 1–3 |
| Obstacles (hay bales, trees, bushes, rocks, spectators) | | varying, including 1–3 moving spectators |

The runs range from an almost straight track with a few gentle bends to dense
hairpins. Parts of the track never overlap or touch each other.

**Sheep.** Sheep hide in the maize next to the track, never in the first
100 m. When your robot comes close, a sheep walks out and reaches the middle
of the track when the robot is about 6 m away. It stands there for 5 s and
then walks on into the maize on the other side. You can wait for it or drive
around it; touching it costs 25 points. In `sim.yaml` you can change the sheep
settings for practice (`num_sheep`, `sheep_min_distance`,
`sheep_trigger_distance`, `sheep_block_time`).

## Rules

Not allowed (the run can be scored as 0):

- Reading ground truth: Gazebo pose or state topics, Gazebo Transport,
  generated track files (`track_layout.json`, `track_centerline.txt`, …) or
  evaluator reports.
- Hardcoding track geometry, waypoints or seeds.
- Modifying anything outside your own package. Change the sensors only
  through `config/sensors.yaml`.
- Publishing to Gazebo topics, or teleporting, resetting or pushing the robot
  or the world.
- Network access during the run.

## Submission (USB stick)

Hand in only the source folder `acorn_racer_<team_name>/`. Check that:

- the folder name matches the package name
- it builds with `colcon build`, and every dependency is in `package.xml`
- `launch/racer.launch.py` starts your controller
- it works headless (`gui: false`, `rviz: false` in `sim.yaml`)
- it contains no `build/`, `install/`, `log/` or `.git/` folder
