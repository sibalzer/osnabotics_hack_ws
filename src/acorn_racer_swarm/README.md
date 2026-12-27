# acorn_racer_swarm

Autonomous corridor, curve and hazard controller for the ACORN maize race.
It uses only robot sensors (LiDAR, odometry and reserved IMU) and never reads
ground truth, generated track files or evaluator reports.

## Build and run

```bash
# inside the container, from the workspace root:
vcs import --recursive src < dependencies.repos
rosdep install --from-paths src --ignore-src -y --skip-keys ament_python
colcon build --packages-select acorn_racer_swarm
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
  racer_package:=acorn_racer_swarm
```

## Sensors and topics

Sensors: 32-line LiDAR on `/ouster/points` (reliable, depth 1, with best-effort fallback), odometry `/odom`,
reserved IMU `/imu/data`; cameras are disabled in `config/sensors.yaml`.
The controller subscribes only to robot sensors and publishes `/cmd_vel`
(`geometry_msgs/Twist`). It does not use Gazebo pose/state topics, Gazebo
Transport, generated track files or evaluator reports.

## Versions

| Tag | Change | Preview |
|---|---|---|
| `swarm-v0.6-startguard` | Start guard and short recovery hold | <img src="docs/screenshots/swarm-v0.6-startguard_gazebo_1.jpg" width="140" alt="Gazebo view"> <img src="docs/screenshots/swarm-v0.6-startguard_rviz_1.jpg" width="140" alt="RViz view"><br><img src="docs/screenshots/swarm-v0.6-startguard_sheep.gif" width="180" alt="Sheep wait and release"> |

Technical details: [docs/details.md](docs/details.md) · [CHANGELOG](docs/CHANGELOG.md) · [GLOSSARY](docs/GLOSSARY.md) · [Decisions](docs/adr/)

Behavior states and transitions: [docs/state_machine.md](docs/state_machine.md).
