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

- Ubuntu 26.04 (Resolute) for the native ROS 2 Lyrical setup
- ROS 2 Lyrical with Gazebo Sim 10 and RViz2 (see the Ubuntu installation
  section below)
- NVIDIA GPU and driver for the Gazebo GUI, RViz OpenGL rendering, and the
  OptiX lidar backend; the Embree backend can run on CPU, but Gazebo/RViz
  still need working OpenGL/EGL
- X11 display for the Gazebo GUI and RViz (XWayland works)
- SSH access to the private `osnabotics` and `unklar` GitHub repositories
- Docker Engine with the Compose plugin and the NVIDIA Container Toolkit for
  the Docker workflow (see the Docker installation section below)

Compatibility notes:

- `ultimate_keyboard_teleop` is distro-agnostic and has been built and tested
  on ROS 2 Humble (Python 3.10), Jazzy (Python 3.12), and Lyrical (Python 3.14).
- `acorn_maize_racer_gazebo` also builds and runs on ROS 2 Jazzy (Gazebo Sim 8)
  and ROS 2 Humble (Gazebo Sim 6/Fortress). The launch and SDF helpers
  automatically select `gz` or `ign`, and both Gazebo GUI and RViz2 were
  validated with GUI launches on Humble, Jazzy, and Lyrical.

## Installation

There are two supported ways to install the workspace: natively on Ubuntu or
inside the provided Docker container. Choose one.

### Ubuntu (native)

This section installs ROS 2 Lyrical, Gazebo Sim 10, RViz2, the build/runtime
dependencies, and the pinned package repositories from `dependencies.repos`.

1. Install ROS 2 Lyrical and the required ROS packages on Ubuntu 26.04
   (Resolute):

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
  ros-lyrical-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

For ROS 2 Jazzy or Humble, install the matching `ros-jazzy-*` or
`ros-humble-*` packages instead (Gazebo Sim 8 on Jazzy; Gazebo Sim 6/Fortress
on Humble). The simulation package selects the matching Gazebo API and CLI.

2. Install the remaining system build and runtime dependencies. Run the
   command below yourself, or continue to step 4 and let `scripts/setup.sh`
   install them for you:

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
  libglfw3-dev xauth x11-apps x11-utils openssh-client
```

`libassimp-dev`, `libomp-dev`, `libtbb-dev`, and `libboost-all-dev` are needed
to build `rmagine`; `libgl1-mesa-dri`, `libegl1`, `libgles2`, Mesa utilities,
and the X11/Qt packages are needed for Gazebo GUI and RViz2. `openssh-client`
and an SSH agent are needed to fetch the private repositories.

3. Clone the workspace and make your SSH key available for the private
   repositories:

```bash
git clone git@github.com:unklar/osnabotics_hack_ws.git ~/acorn_ws
cd ~/acorn_ws

eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
```

4. Install workspace dependencies, build, and source the workspace:

```bash
./scripts/setup.sh
./scripts/build.sh
source install/setup.bash
```

`scripts/setup.sh` is idempotent. It installs the system packages listed
above, initializes/updates rosdep, imports the pinned repositories from
`dependencies.repos` into `src/`, and runs `rosdep install` for any remaining
ROS package dependencies. It requires ROS 2 to be installed already (step 1)
and `sudo` access.

5. Launch the simulation:

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py
```

### Docker

The provided Docker image contains the complete development environment: ROS 2
Lyrical, Gazebo Sim 10, RViz2, CUDA 13.3, Vulkan, Embree, X11 utilities, and
the workspace build and runtime dependencies. The source workspace is
bind-mounted into the container, so you only need Docker and the NVIDIA
runtime on the host.

1. Install the host prerequisites.

   Docker Engine and the Compose plugin (the package names can vary slightly
   by Ubuntu release):

   ```bash
   sudo apt update
   sudo apt install -y docker.io docker-compose-v2 x11-xserver-utils openssh-client
   sudo usermod -aG docker "$USER"   # log out/in, or use sudo docker below
   ```

   NVIDIA Container Toolkit (required for GPU and GUI rendering):

   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
     sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt update
   sudo apt install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

   You also need a working NVIDIA driver and an X11 display; `x11-xserver-utils`
   provides `xhost`.

2. Clone the workspace and forward your SSH agent:

```bash
git clone git@github.com:unklar/osnabotics_hack_ws.git ~/acorn_ws
cd ~/acorn_ws

eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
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

A convenience wrapper is also available. It builds the
`osnabotics_hack_ws:lyrical` image automatically if it does not exist, and
starts the same container with GPU, X11, and SSH-agent forwarding:

```bash
./scripts/docker_run.sh
```

4. Inside the container, install the pinned repositories (the image already
   has ROS 2, Gazebo, RViz2, and all system libraries), build, and launch:

```bash
./scripts/setup.sh
./scripts/build.sh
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
workspace, and runs `scripts/setup.sh` after creation. It mounts `~/.ssh`
read-only for the private repositories.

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
