#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-lyrical}"

# shellcheck disable=SC1091
source "/opt/ros/${ROS_DISTRO}/setup.bash"
if [ ! -f "${ROOT_DIR}/install/setup.bash" ]; then
  echo "Workspace is not built. Run ./scripts/build.sh first."
  exit 1
fi
# shellcheck disable=SC1091
source "${ROOT_DIR}/install/setup.bash"

exec ros2 launch acorn_maize_racer_gazebo acorn_race_track.launch.py "$@"
