#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-lyrical}"

if [ ! -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  echo "ROS 2 ${ROS_DISTRO} is not installed."
  echo "Use the provided Docker workflow, or install ROS 2 first."
  exit 1
fi

# shellcheck disable=SC1091
source "/opt/ros/${ROS_DISTRO}/setup.bash"

if ! command -v vcs >/dev/null 2>&1; then
  echo "vcstool is missing. Installing build tooling..."
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    python3-vcstool python3-rosdep python3-colcon-common-extensions
fi

echo "Installing workspace system dependencies..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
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

if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update

mkdir -p "${ROOT_DIR}/src"
touch "${ROOT_DIR}/src/.gitkeep"

echo "Importing pinned repositories..."
vcs import --skip-existing --recursive "${ROOT_DIR}/src" \
  < "${ROOT_DIR}/dependencies.repos"

echo "Installing ROS package dependencies..."
rosdep install \
  --from-paths "${ROOT_DIR}/src" \
  --ignore-src \
  --rosdistro "${ROS_DISTRO}" \
  --skip-keys ament_python \
  -y

echo
echo "Dependencies are ready."
echo "Next: ./scripts/build.sh"
