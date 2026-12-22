#!/bin/bash
# Dev-only live Gazebo MJPEG feeder for the dashboard.
# Runs inside osnabotics_hack_ws:gzlive2 (base image + xvfb + imagemagick + ffmpeg)
# with port 8778 published to the host. Runs headless evaluations in a loop:
# each loop starts the track/evaluator server, a GUI camera tracking "acorn"
# under Xvfb, and streams the GUI at 30 fps via mjpeg_hub.py ->
# http://127.0.0.1:8778/stream.mjpg for the dashboard <img>.
source /opt/ros/lyrical/setup.bash
cd /workspaces/osnabotics_hack_ws
colcon build --packages-select acorn_racer_swarm >/tmp/acorn_live_build.log 2>&1 || true
source install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-222}
export GZ_PARTITION=${GZ_PARTITION:-acorn_live}
export DISPLAY=:99

DASH=/workspaces/osnabotics_hack_ws/src/acorn_racer_swarm/test/dashboard
LIVE_DIR="$DASH/live"
STREAM_INFO="$LIVE_DIR/gazebo_stream.info"
mkdir -p "$LIVE_DIR"
sudo chmod -R a+rwX "$LIVE_DIR" 2>/dev/null || true
rm -f "$STREAM_INFO"

pkill -f 'Xvfb :99' 2>/dev/null || true
pkill -f 'gz-sim-gui-client' 2>/dev/null || true
pkill -f 'gz-sim-main -g' 2>/dev/null || true
Xvfb :99 -screen 0 1280x800x24 -nolisten tcp >/tmp/acorn_live_xvfb.log 2>&1 &
XVFB=$!
sleep 1

# Continuous 30 fps MJPEG of the Xvfb root window; stays alive across runs.
python3 "$DASH/mjpeg_hub.py" --port 8778 --display :99 \
  --size 1280x800 --scale 1024x640 --fps 30 \
  --status-file "$STREAM_INFO" >/tmp/acorn_live_hub.log 2>&1 &
HUB=$!
sleep 1

SIMCFG="$DASH/live_sim.yaml"
GUI_CFG="$DASH/gazebo_follow.config"
MSG_FILE="$DASH/track_msg.txt"

cleanup() {
  rm -f "$STREAM_INFO"
  kill "${HUB:-}" "${GUI:-}" "${XVFB:-}" "${EVAL:-}" "${PUB:-}" 2>/dev/null || true
}
trap cleanup EXIT TERM INT

while true; do
  rm -f /tmp/acorn_live_eval.log /tmp/acorn_live_gui.log /tmp/acorn_live_follow.log
  ros2 launch acorn_maize_racer_gazebo acorn_race_eval.launch.py \
    racer_package:=acorn_racer_swarm sim_config:=$SIMCFG >/tmp/acorn_live_eval.log 2>&1 &
  EVAL=$!

  WORLD=""
  for i in $(seq 1 120); do
    WORLD=$(ps -eo args | grep -E 'gz-sim-main.* -s ' | grep -oE '/[^ ]+\.sdf' | head -1 || true)
    if [ -n "$WORLD" ] && grep -qE 'first /cmd_vel received|racer\.py-[0-9]+.*cmd=\(' /tmp/acorn_live_eval.log 2>/dev/null; then
      break
    fi
    sleep 1
  done
  echo "world=$WORLD"
  sleep 2

  if [ -n "$WORLD" ]; then
    gz sim -g -v 3 --gui-config "$GUI_CFG" "$WORLD" >/tmp/acorn_live_gui.log 2>&1 &
  else
    gz gui -c "$GUI_CFG" >/tmp/acorn_live_gui.log 2>&1 &
  fi
  GUI=$!
  sleep 4

  # Ask the dev-only Gazebo GUI camera to follow the robot; retry while the
  # GUI scene/robot finishes loading. This only drives CameraTracking in the
  # GUI, never simulator/world control, and the controller never reads it.
  (
    for i in $(seq 1 24); do
      gz topic -t /gui/track -m gz.msgs.CameraTrack -p "$(cat "$MSG_FILE")" \
        >>/tmp/acorn_live_follow.log 2>&1 || true
      sleep 1.5
    done
  ) &
  PUB=$!

  START=$(date +%s)
  while kill -0 "$EVAL" 2>/dev/null; do
    NOW=$(date +%s)
    if [ $((NOW - START)) -ge 290 ]; then break; fi
    sleep 2
  done

  kill "$PUB" "$GUI" 2>/dev/null || true
  pkill -f 'gz-sim-gui-client' 2>/dev/null || true
  pkill -f 'gz-sim-main -g' 2>/dev/null || true
  wait "$EVAL" 2>/dev/null || true
  sleep 3
done
