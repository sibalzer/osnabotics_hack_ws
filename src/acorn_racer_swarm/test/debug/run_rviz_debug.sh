#!/usr/bin/env bash
# Open the RViz debug display for the acorn_racer_swarm package and replay
# a recorded lidar capture next to it, inside the sim container.
#
# Windows host (WSLg, Docker Desktop) - run FROM WSL, DISPLAY is passed
# through and docker-compose.yml already mounts /tmp/.X11-unix:
#
#   wsl -e bash -lc 'cd osnabotics_hack_ws \
#     && DISPLAY=$DISPLAY docker compose run --rm -it -e DISPLAY sim \
#     bash -lc "source /opt/ros/lyrical/setup.bash && cd /workspaces/osnabotics_hack_ws \
#     && source install/setup.bash \
#     && python3 src/acorn_racer_swarm/test/debug/replay_capture.py \
#         --capture src/acorn_racer_swarm/test/results/diag_terrain/clouds_900.npz \
#         --frame-start 40 --every 2 --rate 0.25 & \
#     ros2 run rviz2 rviz2 -d /workspaces/osnabotics_hack_ws/install/acorn_racer_swarm/share/acorn_racer_swarm/config/debug.rviz"'
#
# UNVERIFIED on this host - main validates in a measurement pause (see the
# README "Container GUI" note) and captures the proof screenshot. Fallbacks
# (no X forwarding at all):
#   1) VNC:  docker compose run --rm -it -p 5901:5901 sim \
#               bash -lc 'x11vnc -display :0 -rfbport 5901 &'
#      then point a VNC client at 127.0.0.1:5901.
#   2) Native WSL rviz2: the compose service uses network_mode: host, so a
#      plain WSL (no container) rviz2 sees the container's topics:
#         wsl -e bash -lc 'source /opt/ros/lyrical/setup.bash 2>/dev/null || true;
#           ros2 run rviz2 rviz2 -d .../config/debug.rviz'
#
ROOT=/workspaces/osnabotics_hack_ws
PKG_SRC="$ROOT/src/acorn_racer_swarm"
CAPTURE="${CAPTURE:-$PKG_SRC/test/results/diag_terrain/clouds_900.npz}"
FRAME_START="${FRAME_START:-40}"
EVERY="${EVERY:-2}"
RATE="${RATE:-0.25}"

# ROS setup scripts reference unset vars (AMENT_TRACE_*), so source before -u.
source /opt/ros/lyrical/setup.bash
if [ -f "$ROOT/install/setup.bash" ]; then
  source "$ROOT/install/setup.bash"
fi
set -euo pipefail
RVIZ_CFG="$ROOT/install/acorn_racer_swarm/share/acorn_racer_swarm/config/debug.rviz"
[ -f "$RVIZ_CFG" ] || RVIZ_CFG="$PKG_SRC/config/debug.rviz"

# 1) replay node (offline; no Gazebo, no network, no ground truth)
python3 "$PKG_SRC/test/debug/replay_capture.py" \
  --capture "$CAPTURE" \
  --frame-start "$FRAME_START" \
  --every "$EVERY" \
  --rate "$RATE" &
REPLAY_PID=$!

# 2) RViz with the ready-made debug config
ros2 run rviz2 rviz2 -d "$RVIZ_CFG" &
RVIZ_PID=$!

cleanup() {
  kill "$REPLAY_PID" 2>/dev/null || true
  kill "$RVIZ_PID" 2>/dev/null || true
}
trap cleanup INT TERM EXIT
wait
