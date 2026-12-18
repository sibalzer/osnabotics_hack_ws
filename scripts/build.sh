#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-lyrical}"
TASK_PKG_DIR="${ROOT_DIR}/src/fre-acorn-task-maize-gazebo"
RACER_PKG_DIR="${ROOT_DIR}/src/acorn_maize_racer_gazebo"
COMPAT_INCLUDE="${TASK_PKG_DIR}/cmake/ament_target_dependencies_compat.cmake"

if [ ! -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  echo "ROS 2 ${ROS_DISTRO} is not installed."
  exit 1
fi
if [ ! -d "${TASK_PKG_DIR}" ] || [ ! -d "${RACER_PKG_DIR}" ]; then
  echo "Workspace sources are missing. Run ./scripts/setup.sh first."
  exit 1
fi
if [ ! -f "${COMPAT_INCLUDE}" ]; then
  echo "Missing ${COMPAT_INCLUDE}."
  exit 1
fi

# shellcheck disable=SC1091
source "/opt/ros/${ROS_DISTRO}/setup.bash"
cd "${ROOT_DIR}"

colcon build \
  --symlink-install \
  --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG' \
    '-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG' \
    -DCMAKE_PROJECT_INCLUDE="${COMPAT_INCLUDE}"

echo
echo "Build complete."
echo "Run: source install/setup.bash"
