# Osnabotics Hack Workspace

ROS 2 workspace for the ACORN field-robot Gazebo simulation and the generic
`ultimate_keyboard_teleop` package.

The workspace is a thin meta-repository: package sources are pinned in
`dependencies.repos` and fetched by `vcstool`, while all build artifacts stay
out of git.

## Included package repositories

| Path in `src/` | Repository | Revision |
|---|---|---|
| `acorn_maize_racer_gazebo` | `unklar/acorn_maize_racer_gazebo` | `bd24766` |
| `ultimate_keyboard_teleop` | `unklar/ultimate_keyboard_teleop` | `8ec4425` |
| `fre-acorn-differential-drive` | `osnabotics/fre-acorn-differential-drive` | `4a19ef3` |
| `fre-roboteq` | `osnabotics/fre-roboteq` | `2c34a48` |
| `rmagine` | `uos/rmagine` | `6c90cb8` |
| `rmagine_gazebo_plugins` | `unklar/rmagine_gazebo_plugins` | `0722e2b` |
| `serial` | `jinmenglei/serial` | `def526d` |

The private `osnabotics` and `unklar` repositories require GitHub access.

## Requirements

- Ubuntu 26.04 (Resolute)
- ROS 2 Lyrical
- Gazebo Sim 10
- `ultimate_keyboard_teleop` is distro-agnostic and has also been built and
  tested on ROS 2 Humble (Python 3.10) and Jazzy (Python 3.12)
- `acorn_maize_racer_gazebo` also builds and runs on ROS 2 Jazzy (Gazebo Sim
  8) and ROS 2 Humble (Gazebo Sim 6/Fortress); launch and SDF helpers
  automatically select `gz` or `ign`, and both Gazebo GUI and RViz2 were
  validated with GUI launches
- NVIDIA driver and NVIDIA Container Toolkit for the Docker workflow
- X11 display for the Gazebo GUI and RViz (XWayland works)
- SSH access to the private repositories

## Docker workflow

The Docker image contains the complete development environment: ROS 2 Lyrical,
Gazebo 10, CUDA 13.3, Vulkan, Embree, RViz, X11 utilities, and workspace build
dependencies. The source workspace is bind-mounted into the container.

From the repository root:

```bash
# Allow the container to use the host display
xhost +local:docker

# Forward your SSH agent for the private repositories
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

docker compose build
docker compose run --rm sim
```

If your host UID/GID are not `1000`, build with matching values:

```bash
USER_UID=$(id -u) USER_GID=$(id -g) docker compose build
```

Inside the container:

```bash
./scripts/setup.sh
./scripts/build.sh
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

A convenience wrapper is also available:

```bash
./scripts/docker_run.sh
```

After closing the container:

```bash
xhost -local:docker
```

### VS Code dev container

Open the repository in VS Code and select **Reopen in Container**. The
`.devcontainer` configuration uses the same root `Dockerfile`, mounts the
workspace, and runs `scripts/setup.sh` after creation. It mounts `~/.ssh`
read-only for the private repositories.

## Native host workflow

If ROS 2 Lyrical and the system dependencies are already installed:

```bash
./scripts/setup.sh
./scripts/build.sh
source install/setup.bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

`setup.sh` is idempotent. It installs build/system dependencies, imports the
pinned repositories, and runs `rosdep install`.

## Build details

`scripts/build.sh` builds the entire workspace in Release mode with:

```bash
-DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG
-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG
-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG
```

It also applies
`src/acorn_maize_racer_gazebo/cmake/ament_target_dependencies_compat.cmake`,
which is required on ROS 2 Lyrical because the upstream Roboteq packages
still use the removed `ament_target_dependencies()` macro.

## Running

Default race-track simulation (GUI + RViz):

```bash
./scripts/run_sim.sh
```

Headless:

```bash
./scripts/run_sim.sh gui:=false rviz:=false
```

`run_sim.sh` launches `acorn_maize_racer_gazebo`'s
`acorn_race_track.launch.py`; see `src/acorn_maize_racer_gazebo/README.md`
for the track arguments and defaults.

For finer terrain or higher sensor fidelity:

```bash
./scripts/run_sim.sh \
  physics_step:=0.002 terrain_resolution:=1.0 \
  camera_rate:=30 camera_scale:=1.0 \
  lidar_map_rate:=20 rviz_profile:=full
```

## Diagnostics

```bash
./scripts/check_gpu.sh
```

This reports NVIDIA driver status, CUDA, OptiX runtime, Vulkan, ROS, and
Gazebo versions.

## Repository policy

- `src/` is intentionally ignored by git; it is populated from
  `dependencies.repos`.
- `build/`, `install/`, and `log/` are ignored.
- The package repositories are independent; update their pins in
  `dependencies.repos` when a specific commit should be rolled out.
- For an existing checkout, `vcs import --skip-existing` preserves local
  changes rather than overwriting them.
