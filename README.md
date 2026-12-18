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

- Ubuntu 26.04 (Resolute) with ROS 2 Lyrical and Gazebo Sim 10, Ubuntu 24.04
  (Noble) with ROS 2 Jazzy and Gazebo Sim 8, or Ubuntu 22.04 (Jammy) with
  ROS 2 Humble and Gazebo Sim 6/Fortress (see the Ubuntu installation section
  below)
- RViz2 and the matching ROS 2 Gazebo packages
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

Choose the subsection matching your Ubuntu release. Each subsection installs
the matching ROS 2 distribution, Gazebo Sim, RViz2, and the system
build/runtime dependencies. Then follow
[Workspace setup (all Ubuntu versions)](#workspace-setup-all-ubuntu-versions)
to clone, import, build, and launch the workspace.

| Ubuntu release | ROS 2 distribution | Gazebo Sim | Gazebo CLI |
|---|---|---|---|
| 26.04 (Resolute) | Lyrical | 10 | `gz` |
| 24.04 (Noble) | Jazzy | 8 | `gz` |
| 22.04 (Jammy) | Humble | 6 (Fortress) | `ign` |

All releases require SSH access to the private repositories and a working X11
display for the Gazebo GUI and RViz2.

#### Ubuntu 26.04 (Resolute) — ROS 2 Lyrical / Gazebo Sim 10

This matches the provided Docker image and is the primary workspace target.

1. Install ROS 2 Lyrical and the required ROS/Gazebo/RViz packages:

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

2. Install the system build and runtime dependencies:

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

#### Ubuntu 24.04 (Noble) — ROS 2 Jazzy / Gazebo Sim 8

1. Install ROS 2 Jazzy and the required ROS/Gazebo/RViz packages:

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
  ros-jazzy-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

2. Install the system build and runtime dependencies:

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

Gazebo Sim 8 uses the `gz` CLI (`gz sim`, `gz service`, `gz sdf`). The
simulation launch and SDF helper select the Gazebo generation automatically.

#### Ubuntu 22.04 (Jammy) — ROS 2 Humble / Gazebo Sim 6 (Fortress)

1. Install ROS 2 Humble and the required ROS/Gazebo/RViz packages:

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
  ros-humble-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions \
  python3-vcstool \
  python3-rosdep
```

2. Install the system build and runtime dependencies:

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
  libglfw3-dev xauth x11-apps x11-utils openssh-client
```

Note that Ubuntu 22.04 provides `libasound2` rather than `libasound2t64`.
Gazebo Sim 6 (Fortress) uses the `ign` CLI (`ign gazebo`, `ign service`,
`ign sdf`). The simulation launch and SDF helper detect this automatically.

#### Workspace setup (all Ubuntu versions)

After completing the subsection for your Ubuntu release, clone the workspace,
import the pinned repositories, install any remaining package dependencies,
build, and source it.

1. Clone the workspace and make your SSH key available for the private
   repositories:

```bash
git clone git@github.com:unklar/osnabotics_hack_ws.git ~/acorn_ws
cd ~/acorn_ws

eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
```

2. Select and source the ROS 2 distribution matching your Ubuntu release,
   enter the workspace dependencies, and install any remaining rosdep
   packages:

```bash
# Ubuntu 26.04: lyrical, Ubuntu 24.04: jazzy, Ubuntu 22.04: humble
export ROS_DISTRO=lyrical

source "/opt/ros/${ROS_DISTRO}/setup.bash"

# Fetch the repositories pinned in dependencies.repos into src/
vcs import --skip-existing --recursive src < dependencies.repos

# Initialize/update rosdep (init can be skipped if already done)
sudo rosdep init || true
rosdep update

# Install any remaining ROS/system dependencies declared by the packages
rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro "${ROS_DISTRO}" \
  --skip-keys ament_python \
  -y
```

3. Build and source the workspace:

```bash
colcon build --symlink-install \
  --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG' \
    -DCMAKE_PROJECT_INCLUDE="$(pwd)/src/acorn_maize_racer_gazebo/cmake/ament_target_dependencies_compat.cmake"

source install/setup.bash
```

`vcs import --skip-existing` leaves existing local checkouts intact. The
compatibility include is required on ROS 2 Lyrical and is a no-op on Jazzy
and Humble; see [Build details](#build-details).

4. Launch the simulation:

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

colcon build --symlink-install \
  --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG' \
    -DCMAKE_PROJECT_INCLUDE="$(pwd)/src/acorn_maize_racer_gazebo/cmake/ament_target_dependencies_compat.cmake"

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
`vcs import` and installs their `rosdep` dependencies after creation. It
mounts `~/.ssh` read-only for the private repositories. Build from the
integrated terminal with the `colcon build` command shown above.

## Build details

The standard workspace build command is:

```bash
# ROS_DISTRO: lyrical on Ubuntu 26.04, jazzy on 24.04, humble on 22.04
source "/opt/ros/${ROS_DISTRO}/setup.bash"
colcon build --symlink-install \
  --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG' \
    -DCMAKE_PROJECT_INCLUDE="$(pwd)/src/acorn_maize_racer_gazebo/cmake/ament_target_dependencies_compat.cmake"
source install/setup.bash
```

The CMake flags build in Release mode. `CMAKE_PROJECT_INCLUDE` points at
`src/acorn_maize_racer_gazebo/cmake/ament_target_dependencies_compat.cmake`,
which is required on ROS 2 Lyrical because the upstream Roboteq packages
still use the removed `ament_target_dependencies()` macro. On distributions
that still provide that macro the file is a no-op.

To rebuild only one package after editing it, use e.g.:

```bash
colcon build --symlink-install --packages-select acorn_maize_racer_gazebo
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
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py \
  gui:=false rviz:=false
```

See `src/acorn_maize_racer_gazebo/README.md` for all track arguments and
defaults.

For finer terrain or higher sensor fidelity:

```bash
ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py \
  physics_step:=0.002 terrain_resolution:=1.0 \
  camera_rate:=30 camera_scale:=1.0 \
  lidar_map_rate:=20 rviz_profile:=full
```

## Diagnostics

Useful commands to check the GPU, OpenGL, ROS, and Gazebo setup:

```bash
nvidia-smi
nvcc --version              # if the CUDA toolkit is installed
glxinfo -B                  # OpenGL renderer/version
vulkaninfo --summary        # Vulkan devices, if Vulkan is installed

source "/opt/ros/${ROS_DISTRO}/setup.bash"   # lyrical, jazzy, or humble
source install/setup.bash
ros2 pkg prefix ros_gz_sim
gz sim --versions           # Lyrical/Jazzy; on Humble use: ign gazebo --versions
```

`nvidia-smi` verifies the NVIDIA driver, `glxinfo -B` verifies the X11/OpenGL
context used by Gazebo GUI and RViz2, and `gz sim --versions` (or
`ign gazebo --versions` on Humble) checks the Gazebo Sim version.

## Repository policy

- `src/` is intentionally ignored by git; it is populated from
  `dependencies.repos`.
- `build/`, `install/`, and `log/` are ignored.
- The package repositories are independent; update their pins in
  `dependencies.repos` when a specific commit should be rolled out.
- For an existing checkout, `vcs import --skip-existing` preserves local
  changes rather than overwriting them.
