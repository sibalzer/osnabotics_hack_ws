# Osnabotics Hack Workspace

ROS 2 workspace for the ACORN field-robot Gazebo simulation and the generic
`ultimate_keyboard_teleop` package.

The workspace is a thin meta-repository: package sources are pinned in
`dependencies.repos` and fetched by `vcstool`, while all build artifacts stay
out of git.

## Included package repositories

| Path in `src/` | Repository | Revision |
|---|---|---|
| `fre-acorn-task-maize-gazebo` | `unklar/fre-acorn-task-maize-gazebo` | `33cc187` |
| `acorn_maize_racer_gazebo` | `unklar/acorn_maize_racer_gazebo` | `a7855d1` |
| `ultimate_keyboard_teleop` | `unklar/ultimate_keyboard_teleop` | `c1f66d1` |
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
ros2 launch fre-acorn-task-maize-gazebo acorn_gazebo.launch.py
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
ros2 launch fre-acorn-task-maize-gazebo acorn_gazebo.launch.py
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
`src/fre-acorn-task-maize-gazebo/cmake/ament_target_dependencies_compat.cmake`,
which is required on ROS 2 Lyrical because the upstream Roboteq packages
still use the removed `ament_target_dependencies()` macro.

## Running

Default simulation (GUI + RViz, all plants breakable, real-time profile):

```bash
./scripts/run_sim.sh
```

Headless:

```bash
./scripts/run_sim.sh gui:=false rviz:=false
```

Race-track simulation (separate package):

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

The default `fre-acorn-task-maize-gazebo` profile uses plant-physics LOD,
10 Hz camera updates at half resolution, a 10 Hz rmagine map update, and an
8 ms physics step. It reaches approximately real-time factor `1.0` with GUI
and RViz on the RTX 3090 development machine.

For maximum visual/sensor fidelity, use the lower-level arguments:

```bash
./scripts/run_sim.sh \
  physics_step:=0.002 plant_lod:=false \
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
